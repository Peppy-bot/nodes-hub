//! The node: the readers of hand_targets' and drive_targets' targets and of
//! the bases' drive_states, and the drain that follows the slots' pairs, the
//! arms' measured poses and the robot leases, publishes the robots paired
//! into the arm slots and the base slot with each base and why it cannot
//! drive each one at each change, and at each tick of the node streams each
//! hand and each base whose claim the leases admit toward the robot its
//! targets name. The stick steps on the node's clock, read at each tick; a
//! tick at which the clock gives no time steps the hands alone.

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashMap};
use std::hash::BuildHasher;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::deflection::Deflection;
use control_core::fault::Fault;
use control_core::geometry::Pose;
use control_core::latched_log::LatchedLog;
use control_core::node_clock::Timeline;
use control_core::receiving;
use control_core::twist::PlanarTwist;
use peppygen::consumed_topics::{drive_targets, hand_targets};
use peppygen::emitted_topics::robots;
use peppygen::paired_topics::base::{drive_setpoints, drive_states};
use peppygen::paired_topics::{left_arm, left_gripper, right_arm, right_gripper};
use peppygen::{NodeRunner, Parameters, PeerInfo, PeerMember, PeerPublisher};
use peppylib::runtime::CancellationToken;
use peppylib::{Payload, TopicPublisher};
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;

use crate::claims::Claims;
use crate::fleet::{self, Calls};
use crate::leases::{Ask, Effect, Event, Leases, Want, with_want};
use crate::robots::{Hand, PairedRobot, Slot, paired_robots};
use crate::stick::bases::Count;
use crate::stick::{OfferedBase, Stick};
use crate::stream::Setpoints;
use crate::targets::{self as parsing, Arrival, Fields, Opening};

/// The node's name, which leads its log lines.
pub(crate) const NODE: &str = "waldo_commander";

/// The stream's tick, in wall time: 100 Hz, the rate the stack's headset
/// streams its pose at (launchers-hub teleop/fragments/xr_commander.json5),
/// far inside the 250 ms after which a backbone drops a silent leader.
const TICK: Duration = Duration::from_millis(10);

/// Starts the node's clock, the reader of the targets and the drain. A
/// drain that cannot declare or follow its slots raises `fault`, which ends
/// the node with the reason.
pub async fn setup(
    _params: Parameters,
    runner: Arc<NodeRunner>,
    fault: Fault,
) -> peppygen::Result<()> {
    peppygen::clock::init(&runner).await?;
    let subscription = hand_targets::targets::subscribe(&runner).await?;
    let drive_subscription = drive_targets::targets::subscribe(&runner).await?;
    let states = drive_states::subscribe(&runner).await?;
    let (arrivals, arrived) = mpsc::unbounded_channel();
    let (stick_arrivals, stick_arrived) = mpsc::unbounded_channel();
    let stopping = runner.cancellation_token().clone();
    tokio::spawn(read_targets(stopping.clone(), arrivals, subscription));
    tokio::spawn(read_drive_targets(
        stopping.clone(),
        stick_arrivals.clone(),
        drive_subscription,
    ));
    tokio::spawn(read_drive_states(stopping.clone(), stick_arrivals, states));
    tokio::spawn(async move {
        if let Err(reason) = drain(runner, arrived, stick_arrived).await {
            fault.raise(reason, || stopping.cancel());
        }
    });
    Ok(())
}

/// Reads the targets until the node stops, each parsed and handed to the
/// drain; a refused one is logged once per run of refusals and dropped.
async fn read_targets(
    cancelled: CancellationToken,
    arrivals: mpsc::UnboundedSender<Arrival>,
    mut subscription: hand_targets::targets::Subscription,
) {
    let refused = LatchedLog::warn(format!("{NODE}: taking hand_targets' targets"));
    receiving::receive(
        &format!("{NODE}: hand_targets' targets"),
        cancelled.cancelled(),
        async move || subscription.next().await,
        async move |(_, message): (_, hand_targets::targets::Message)| {
            let fields = Fields {
                robot: message.robot,
                hand: message.hand,
                position: message.position,
                orientation: message.orientation,
                opening: message.opening,
            };
            match parsing::parse(fields, Instant::now()) {
                Ok(arrival) => {
                    refused.success();
                    match arrivals.send(arrival) {
                        Ok(()) => ControlFlow::Continue(()),
                        Err(_) => ControlFlow::Break(()),
                    }
                }
                Err(e) => {
                    refused.failure(e);
                    ControlFlow::Continue(())
                }
            }
        },
    )
    .await;
}

/// What arrives for the stick, in arrival order.
enum StickArrival {
    /// A target of `robot`'s base, carrying `count`.
    Target {
        robot: String,
        count: Count,
        deflection: Deflection,
    },
    /// A drive_states of the pair `pair`.
    States {
        pair: PeerInfo,
        message: Box<drive_states::Message>,
    },
}

/// Reads drive_targets' targets until the node stops, each parsed and
/// handed to the drain; a refused one is logged once per run of refusals
/// and dropped.
async fn read_drive_targets(
    cancelled: CancellationToken,
    arrivals: mpsc::UnboundedSender<StickArrival>,
    mut subscription: drive_targets::targets::Subscription,
) {
    let refused = LatchedLog::warn(format!("{NODE}: taking drive_targets' targets"));
    receiving::receive(
        &format!("{NODE}: drive_targets' targets"),
        cancelled.cancelled(),
        async move || subscription.next().await,
        async move |(_, message): (_, drive_targets::targets::Message)| {
            let deflection = match Deflection::parse(message.x, message.y, message.turn) {
                Ok(deflection) => {
                    refused.success();
                    deflection
                }
                Err(e) => {
                    refused.failure(format!("a target of {}: {e}", message.robot));
                    return ControlFlow::Continue(());
                }
            };
            let arrival = StickArrival::Target {
                robot: message.robot,
                count: message.count,
                deflection,
            };
            match arrivals.send(arrival) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        },
    )
    .await;
}

/// Reads the bases' drive_states until the node stops, each handed to the
/// drain with its pair.
async fn read_drive_states(
    cancelled: CancellationToken,
    arrivals: mpsc::UnboundedSender<StickArrival>,
    mut subscription: drive_states::Subscription,
) {
    receiving::receive(
        &format!("{NODE}: drive_states"),
        cancelled.cancelled(),
        async move || subscription.next().await,
        async move |(pair, message): (PeerInfo, drive_states::Message)| {
            let arrival = StickArrival::States {
                pair,
                message: Box::new(message),
            };
            match arrivals.send(arrival) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            }
        },
    )
    .await;
}

/// The node's clock in ns, none while it gives no time, as a simulation
/// clock before its first tick; a reading that fails for another cause is
/// logged on `unreadable` and gives none.
fn clock_ns(unreadable: &LatchedLog) -> Option<i64> {
    let now_ns = match peppygen::clock::now_ns() {
        Ok(now_ns) => now_ns,
        Err(peppygen::Error::ClockNotReady) => return None,
        Err(e) => {
            unreadable.failure(e);
            return None;
        }
    };
    unreadable.success();
    i64::try_from(now_ns).ok()
}

/// The seed of this life's counts: a random 64-bit number drawn at the
/// node's start, so a target of an earlier life matches a count only by a
/// 1-in-2^64 chance.
fn count_seed() -> Count {
    RandomState::new().hash_one(std::process::id())
}

/// The publishers of the four hand slots and the base slot.
struct Publishers {
    arms: [PeerPublisher; 2],
    grippers: [PeerPublisher; 2],
    base: PeerPublisher,
}

/// One robot as the surface offers it: its name, the hands it takes, its
/// base while the stick leads one, and why it cannot be driven now (none
/// while it can).
#[derive(Debug, PartialEq)]
struct Offered {
    name: String,
    hands: Vec<Hand>,
    base: Option<OfferedBase>,
    reason: Option<String>,
}

/// The logs of the drain, each latched per run of failures.
struct DrainLogs {
    pairs: LatchedLog,
    base_pairs: LatchedLog,
    robots: LatchedLog,
    drive_states: LatchedLog,
    base_sends: LatchedLog,
    clock: LatchedLog,
}

impl DrainLogs {
    fn new() -> Self {
        Self {
            pairs: LatchedLog::warn(format!("{NODE}: reading the slots' pairs")),
            base_pairs: LatchedLog::warn(format!("{NODE}: reading the base slot's pairs")),
            robots: LatchedLog::warn(format!("{NODE}: publishing the robots it drives")),
            drive_states: LatchedLog::warn(format!("{NODE}: reading drive_states")),
            base_sends: LatchedLog::warn(format!("{NODE}: sending drive_setpoints")),
            clock: LatchedLog::warn(format!("{NODE}: reading the node's clock")),
        }
    }
}

/// Follows the slots, the measured poses, the robot leases and `arrivals`
/// until the node stops.
async fn drain(
    runner: Arc<NodeRunner>,
    mut arrivals: mpsc::UnboundedReceiver<Arrival>,
    mut stick_arrivals: mpsc::UnboundedReceiver<StickArrival>,
) -> Result<(), String> {
    let publishers = declare_publishers(&runner).await?;
    let robots_out = robots::robots::declare_publisher(&runner)
        .await
        .map_err(|e| format!("{NODE}: declaring drivable_robots' robots: {e}"))?;
    let mut arrived_poses = follow_measured_poses(&runner).await?;
    let (fleet_events, mut heard) = mpsc::unbounded_channel();
    tokio::spawn(fleet::follow(Arc::clone(&runner), fleet_events.clone()));
    let calls = Calls::new(Arc::clone(&runner), fleet_events);
    let mut leases = Leases::new(fleet::holder(&runner));
    let mut claims = Claims::default();
    let mut stick = Stick::seeded(count_seed());
    let mut timeline = Timeline::default();
    let mut paired_now: Vec<PairedRobot> = Vec::new();
    let mut measured: HashMap<PeerInfo, Pose> = HashMap::new();
    let mut offered: Option<Vec<Offered>> = None;
    let logs = DrainLogs::new();
    let mut sends = StreamLogs::default();
    let mut ticks = tokio::time::interval(TICK);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let token = runner.cancellation_token().clone();
    loop {
        tokio::select! {
            () = token.cancelled() => return Ok(()),
            _ = ticks.tick() => {}
        }
        match paired(&runner) {
            Ok(robots) => {
                logs.pairs.success();
                paired_now = robots;
            }
            Err(e) => logs.pairs.failure(e),
        }
        match drive_setpoints::peers(&runner) {
            Ok(members) => {
                logs.base_pairs.success();
                stick.follow_pairs(&members);
            }
            Err(e) => logs.base_pairs.failure(e),
        }
        let stick_now_ns = timeline.at(clock_ns(&logs.clock));
        while let Ok(arrival) = stick_arrivals.try_recv() {
            if let Some(now_ns) = stick_now_ns {
                take_stick_arrival(&mut stick, &logs, arrival, now_ns);
            }
        }
        while let Ok((peer, pose)) = arrived_poses.try_recv() {
            measured.insert(peer, pose);
        }
        while let Ok(event) = heard.try_recv() {
            run_calls(&calls, step(&mut leases, &mut claims, &mut stick, event));
        }
        while let Ok(arrival) = arrivals.try_recv() {
            claims.receive(arrival);
        }
        let now = Instant::now();
        claims.update(
            now,
            |name, hand| {
                paired_now
                    .iter()
                    .any(|robot| robot.name() == name && robot.pair(Slot::Arm(hand)).is_some())
            },
            |name, beside| leases.joins_at_once(name, beside || stick.drives(name)),
            |name| leases.view(name),
        );
        if let Some(now_ns) = stick_now_ns {
            let setpoints = stick.step(now_ns, |name| {
                leases.joins_at_once(name, claims.drives(name, now))
            });
            for (pair, setpoint) in setpoints {
                match send_drive(&publishers.base, &pair, setpoint).await {
                    Ok(()) => logs.base_sends.success(),
                    Err(e) => logs.base_sends.failure(e),
                }
            }
        }
        for ((name, hand), stream) in claims.sending() {
            let robot = paired_now.iter().find(|robot| robot.name() == name);
            let arm = robot.and_then(|robot| robot.pair(Slot::Arm(*hand)));
            let latest = arm.and_then(|peer| measured.get(peer).copied());
            let Some(setpoints) = stream.tick(now, latest, arm.is_some()) else {
                continue;
            };
            let Some(robot) = robot else {
                continue;
            };
            let sent = send(&publishers, robot, *hand, setpoints).await;
            sends.record(name, *hand, sent);
        }
        claims.prune(now);
        sends.keep_only(|key| claims.holds(key));
        let wanted = wanted_by_both(claims.wanted(), stick.wanted());
        run_calls(
            &calls,
            step(&mut leases, &mut claims, &mut stick, Event::Wanted(wanted)),
        );
        let offering = offer(&paired_now, &stick, stick_now_ns, &leases, &claims);
        if offered.as_ref() != Some(&offering) {
            match publish_robots(&robots_out, &offering).await {
                Ok(()) => {
                    logs.robots.success();
                    offered = Some(offering);
                }
                Err(e) => logs.robots.failure(e),
            }
        }
    }
}

/// Hands `arrival`, read at `now_ns`, to the stick; a drive_states it drops
/// is logged.
fn take_stick_arrival(stick: &mut Stick, logs: &DrainLogs, arrival: StickArrival, now_ns: i64) {
    match arrival {
        StickArrival::Target {
            robot,
            count,
            deflection,
        } => stick.target(robot, count, deflection, now_ns),
        StickArrival::States { pair, message } => match stick.report(&pair, &message, now_ns) {
            Ok(()) => logs.drive_states.success(),
            Err(e) => logs.drive_states.failure(e),
        },
    }
}

/// The robots the hands or the stick want: each robot either wants, to
/// drive while either waits to drive it, else to keep.
fn wanted_by_both(
    hands: BTreeMap<String, Want>,
    stick: BTreeMap<String, Want>,
) -> BTreeMap<String, Want> {
    stick.into_iter().fold(hands, |wanted, (robot, want)| {
        with_want(wanted, robot, want)
    })
}

/// Steps `leases` at `event` and hands each admission, refusal and let-go
/// to the claims of the hands and of the stick on its robot, the last two
/// logged: gives the calls and the retries the leases ask for.
fn step(leases: &mut Leases, claims: &mut Claims, stick: &mut Stick, event: Event) -> Vec<Ask> {
    leases
        .step(event)
        .into_iter()
        .filter_map(|effect| match effect {
            Effect::Admit { robot } => {
                claims.admit(&robot);
                stick.admit(&robot);
                None
            }
            Effect::Refuse { robot, why } => {
                tracing::info!("{NODE}: does not drive {robot}: {why}");
                claims.refuse(&robot, &why, &leases.view(&robot));
                stick.refuse(&robot, &why);
                None
            }
            Effect::LetGo { robot, why } => {
                tracing::info!("{NODE}: lets go of {robot}: {why}");
                claims.let_go(&robot, &why, &leases.view(&robot));
                stick.let_go(&robot, &why);
                None
            }
            Effect::Ask(ask) => Some(ask),
        })
        .collect()
}

/// Runs each call and each retry of `asks` on `calls`.
fn run_calls(calls: &Calls, asks: Vec<Ask>) {
    for ask in asks {
        match ask {
            Ask::Call {
                robot,
                call,
                request,
            } => calls.run(robot, call, request),
            Ask::StartRetry { robot, timer } => calls.retry(robot, timer),
        }
    }
}

/// The robots offered the surface: each robot of `paired_now` that holds an
/// arm pair, then each robot of the stick's bases not among them, by name,
/// with the hands whose arm slot it holds a pair in, its base at
/// `stick_now_ns` while the stick's slot holds one and the clock gives a
/// time, and why it cannot be driven now: the fleet's reason, else that a
/// hand's claim on it stood down, else why the stick could not drive it,
/// each with what the operator does to drive again.
fn offer(
    paired_now: &[PairedRobot],
    stick: &Stick,
    stick_now_ns: Option<i64>,
    leases: &Leases,
    claims: &Claims,
) -> Vec<Offered> {
    let with_arms: Vec<&PairedRobot> = paired_now
        .iter()
        .filter(|robot| !robot.hands().is_empty())
        .collect();
    let base_only = stick
        .robots()
        .into_iter()
        .filter(|name| !with_arms.iter().any(|robot| robot.name() == *name))
        .map(|name| (name, Vec::new()));
    with_arms
        .iter()
        .map(|robot| (robot.name(), robot.hands()))
        .chain(base_only)
        .map(|(name, hands)| Offered {
            name: name.to_owned(),
            hands,
            base: stick_now_ns.and_then(|now_ns| stick.offered(name, now_ns)),
            reason: leases
                .reason(name)
                .or_else(|| claims.reason(name))
                .or_else(|| stick.reason(name)),
        })
        .collect()
}

/// Publishes `offering` on drivable_robots' robots.
async fn publish_robots(out: &TopicPublisher, offering: &[Offered]) -> Result<(), String> {
    let robots = offering
        .iter()
        .map(|offered| robots::robots::MessageRobotsItem {
            name: offered.name.clone(),
            hands: offered
                .hands
                .iter()
                .map(|hand| hand.as_str().to_owned())
                .collect(),
            base: offered.base.as_ref().map(base_item),
            reason: offered.reason.clone(),
        })
        .collect();
    let payload = robots::robots::build_message(robots).map_err(|e| e.to_string())?;
    out.publish(payload).await.map_err(|e| e.to_string())
}

/// The drivable_robots entry of `base`.
fn base_item(base: &OfferedBase) -> robots::robots::MessageRobotsItemBase {
    robots::robots::MessageRobotsItemBase {
        axes: base
            .axes
            .iter()
            .map(|axis| axis.as_str().to_owned())
            .collect(),
        mode: base.mode.clone(),
        count: base.count,
        state: base.state.as_str().to_owned(),
        reason: base.state.reason().map(str::to_owned),
    }
}

/// Declares the five slots' setpoint publishers.
async fn declare_publishers(runner: &NodeRunner) -> Result<Publishers, String> {
    let declare = |what: &str, e: peppygen::Error| {
        format!("{NODE}: declaring the {what} slot's setpoints: {e}")
    };
    Ok(Publishers {
        arms: [
            left_arm::pose_setpoints::declare_publisher(runner)
                .await
                .map_err(|e| declare("left_arm", e))?,
            right_arm::pose_setpoints::declare_publisher(runner)
                .await
                .map_err(|e| declare("right_arm", e))?,
        ],
        grippers: [
            left_gripper::gripper_setpoints::declare_publisher(runner)
                .await
                .map_err(|e| declare("left_gripper", e))?,
            right_gripper::gripper_setpoints::declare_publisher(runner)
                .await
                .map_err(|e| declare("right_gripper", e))?,
        ],
        base: drive_setpoints::declare_publisher(runner)
            .await
            .map_err(|e| declare("base", e))?,
    })
}

/// The robots paired into the four slots, each with the pairs it holds.
fn paired(runner: &NodeRunner) -> Result<Vec<PairedRobot>, String> {
    let members = |slot: Slot| -> peppygen::Result<Vec<PeerMember>> {
        match slot {
            Slot::Arm(Hand::Left) => left_arm::pose_setpoints::peers(runner),
            Slot::Arm(Hand::Right) => right_arm::pose_setpoints::peers(runner),
            Slot::Gripper(Hand::Left) => left_gripper::gripper_setpoints::peers(runner),
            Slot::Gripper(Hand::Right) => right_gripper::gripper_setpoints::peers(runner),
        }
    };
    let pairs = Slot::ALL
        .into_iter()
        .map(|slot| Ok(members(slot)?.into_iter().map(move |member| (slot, member))))
        .collect::<peppygen::Result<Vec<_>>>()
        .map_err(|e| e.to_string())?;
    Ok(paired_robots(pairs.into_iter().flatten()))
}

/// Sends `setpoints` of `hand` to `robot`'s pairs as pose_link's and
/// gripper_link's leader: the pose in the robot frame as it stands, with no
/// frame and no timestamp; the opening at the time of the node's clock, with
/// no effort of its own, so the gripper applies its configured ceiling. The
/// opening waits for the clock's first time, before which it has no time
/// to go at.
async fn send(
    publishers: &Publishers,
    robot: &PairedRobot,
    hand: Hand,
    setpoints: Setpoints,
) -> Result<(), String> {
    let side = side_of(hand);
    if let Some(peer) = robot.pair(Slot::Arm(hand)) {
        let payload = pose_setpoint(hand, setpoints.pose).map_err(|e| e.to_string())?;
        sent_to(peer, publishers.arms[side].publish_to(peer, payload).await)?;
    }
    if let (Some(opening), Some(peer)) = (setpoints.opening, robot.pair(Slot::Gripper(hand))) {
        let now_ns = match peppygen::clock::now_ns() {
            Ok(now_ns) => now_ns,
            Err(peppygen::Error::ClockNotReady) => return Ok(()),
            Err(e) => return Err(format!("reading the node's clock: {e}")),
        };
        let at = SystemTime::UNIX_EPOCH + Duration::from_nanos(now_ns);
        let payload = gripper_setpoint(hand, at, opening).map_err(|e| e.to_string())?;
        sent_to(
            peer,
            publishers.grippers[side].publish_to(peer, payload).await,
        )?;
    }
    Ok(())
}

/// Sends `setpoint` to `pair` as drive_link's leader: in the robot frame at
/// the latest time, a setpoint with no frame and no timestamp, its linear
/// velocity [x, y, 0] and its angular velocity [0, 0, turn].
async fn send_drive(
    publisher: &PeerPublisher,
    pair: &PeerInfo,
    setpoint: PlanarTwist,
) -> Result<(), String> {
    let [x, y, turn] = setpoint.axes();
    let payload = drive_setpoints::build_message(None, None, [x, y, 0.0], [0.0, 0.0, turn])
        .map_err(|e| e.to_string())?;
    sent_to(pair, publisher.publish_to(pair, payload).await)
}

/// The outcome of a publish to `peer`: a pair that left the slots after the
/// drain read them (`PeerNotPaired`) is sent nothing and is no failure, as
/// openarm_backbone's `to_each_pair` treats it; any other error names the
/// peer.
fn sent_to(peer: &PeerInfo, published: peppygen::Result<()>) -> Result<(), String> {
    match published {
        Ok(()) | Err(peppygen::Error::PeerNotPaired { .. }) => Ok(()),
        Err(e) => Err(format!("to {}: {e}", peer.producer.instance_id)),
    }
}

/// One failure log per stream, so a stream that keeps failing logs once per
/// run of failures however the other streams fare.
#[derive(Default)]
struct StreamLogs(HashMap<(String, Hand), LatchedLog>);

impl StreamLogs {
    /// Records the outcome of a send of `hand`'s setpoints to `robot`.
    fn record(&mut self, robot: &str, hand: Hand, sent: Result<(), String>) {
        let log = self.0.entry((robot.to_owned(), hand)).or_insert_with(|| {
            LatchedLog::warn(format!(
                "{NODE}: sending the {} hand's setpoints to {robot}",
                hand.as_str()
            ))
        });
        match sent {
            Ok(()) => log.success(),
            Err(e) => log.failure(e),
        }
    }

    /// Drops the logs of the streams `kept` no longer holds.
    fn keep_only(&mut self, kept: impl Fn(&(String, Hand)) -> bool) {
        self.0.retain(|key, _| kept(key));
    }
}

/// The place of `hand`'s publishers: left first.
fn side_of(hand: Hand) -> usize {
    match hand {
        Hand::Left => 0,
        Hand::Right => 1,
    }
}

/// The pose_setpoints of `hand`'s arm slot: `pose`, its orientation
/// [x, y, z, w], with no frame and no timestamp.
fn pose_setpoint(hand: Hand, pose: Pose) -> peppygen::Result<Payload> {
    let (position, orientation) = (pose.position().position(), pose.orientation().to_xyzw());
    match hand {
        Hand::Left => left_arm::pose_setpoints::build_message(None, None, position, orientation),
        Hand::Right => right_arm::pose_setpoints::build_message(None, None, position, orientation),
    }
}

/// The gripper_setpoints of `hand`'s gripper slot: `opening` at `at`, with
/// no effort of its own.
fn gripper_setpoint(hand: Hand, at: SystemTime, opening: Opening) -> peppygen::Result<Payload> {
    let opening = opening.fraction();
    match hand {
        Hand::Left => left_gripper::gripper_setpoints::build_message(at, opening, 0.0),
        Hand::Right => right_gripper::gripper_setpoints::build_message(at, opening, 0.0),
    }
}

/// Follows both arm slots' pose_states: each measured pose of each pair as
/// it arrives, the newest of which a burst latches.
async fn follow_measured_poses(
    runner: &Arc<NodeRunner>,
) -> Result<mpsc::UnboundedReceiver<(PeerInfo, Pose)>, String> {
    let subscribing = |what: &str, e: peppygen::Error| {
        format!("{NODE}: subscribing to the {what} slot's pose_states: {e}")
    };
    let left = left_arm::pose_states::subscribe(runner)
        .await
        .map_err(|e| subscribing("left_arm", e))?;
    let right = right_arm::pose_states::subscribe(runner)
        .await
        .map_err(|e| subscribing("right_arm", e))?;
    let (arrivals, arrived) = mpsc::unbounded_channel();
    let cancelled = runner.cancellation_token();
    tokio::spawn(read_pose_states(
        "left_arm",
        cancelled.clone(),
        arrivals.clone(),
        left,
    ));
    tokio::spawn(read_pose_states(
        "right_arm",
        cancelled.clone(),
        arrivals,
        right,
    ));
    Ok(arrived)
}

/// One pose_states reading: its peer, its position and its orientation
/// ([x, y, z, w]).
type Reading = (PeerInfo, [f64; 3], [f64; 4]);

/// One arm slot's pose_states, reading by reading.
trait PoseStates: Send + 'static {
    fn next_reading(&mut self) -> impl Future<Output = peppygen::Result<Option<Reading>>> + Send;
}

impl PoseStates for left_arm::pose_states::Subscription {
    async fn next_reading(&mut self) -> peppygen::Result<Option<Reading>> {
        Ok(self
            .next()
            .await?
            .map(|(peer, message)| (peer, message.position, message.orientation)))
    }
}

impl PoseStates for right_arm::pose_states::Subscription {
    async fn next_reading(&mut self) -> peppygen::Result<Option<Reading>> {
        Ok(self
            .next()
            .await?
            .map(|(peer, message)| (peer, message.position, message.orientation)))
    }
}

/// Reads the pose_states of the arm slot `slot` until the node stops, each
/// reading handed to the drain through [`forward`].
async fn read_pose_states(
    slot: &'static str,
    cancelled: CancellationToken,
    arrivals: mpsc::UnboundedSender<(PeerInfo, Pose)>,
    mut states: impl PoseStates,
) {
    let unreadable = LatchedLog::warn(format!("{NODE}: reading {slot} pose_states"));
    receiving::receive(
        &format!("{NODE}: {slot} pose_states"),
        cancelled.cancelled(),
        async move || states.next_reading().await,
        async move |(peer, position, orientation)| {
            forward(&arrivals, &unreadable, peer, position, orientation)
        },
    )
    .await;
}

/// Hands the pose_states of `peer` to the drain, its orientation
/// normalized as control_core's geometry takes a pose. A reading with a number
/// that is not finite, or an orientation whose squared norm lies tf2's
/// tolerance or more from 1, is no pose by pose_link's conventions
/// (pairings-hub robot/pose_link.json5:9): `unreadable` logs it and the
/// drain keeps the last good pose, as xr_commander's drain_pose_states keeps
/// its (publish.py:262-275).
fn forward(
    arrivals: &mpsc::UnboundedSender<(PeerInfo, Pose)>,
    unreadable: &LatchedLog,
    peer: PeerInfo,
    position: [f64; 3],
    orientation: [f64; 4],
) -> ControlFlow<()> {
    let pose = match Pose::parse(position, orientation) {
        Ok(pose) => {
            unreadable.success();
            pose
        }
        Err(e) => {
            unreadable.failure(e);
            return ControlFlow::Continue(());
        }
    };
    match arrivals.send((peer, pose)) {
        Ok(()) => ControlFlow::Continue(()),
        Err(_) => ControlFlow::Break(()),
    }
}

#[cfg(test)]
mod tests {
    use control_core::test_support::{keep_the_log, logged_with};
    use peppygen::ProducerRef;
    use tracing::Level;

    use super::*;

    fn peer(instance: &str) -> PeerInfo {
        PeerInfo {
            producer: ProducerRef::new("cn-1", instance),
            peer_link_id: "leader_left_arm_pose".into(),
        }
    }

    #[test]
    fn a_pair_that_left_the_slots_is_no_failure() {
        let alpha = peer("alpha_backbone");
        let left = peppygen::Error::PeerNotPaired {
            link_id: "left_arm".into(),
            peer: "alpha_backbone".into(),
        };
        assert_eq!(sent_to(&alpha, Err(left)), Ok(()));
        let refused = sent_to(
            &alpha,
            Err(peppygen::Error::Node("the router is gone".into())),
        );
        assert!(refused.unwrap_err().starts_with("to alpha_backbone: "));
    }

    /// The pair of `robot`'s base, its backbone in the copy `robot`.
    fn base_of(robot: &str) -> PeerMember {
        PeerMember {
            info: PeerInfo {
                producer: ProducerRef::new("cn-1", format!("{robot}_backbone")),
                peer_link_id: "leader_base".into(),
            },
            copy: Some(robot.into()),
        }
    }

    // A robot paired into the base slot alone is offered with no hand, its
    // base read at the clock's time, and none before the clock gives one.
    #[test]
    fn a_robot_with_a_base_alone_is_offered_with_no_hand() {
        let leases = Leases::new(crate::leases::Holder {
            instance: "waldo_commander_inst".into(),
            core_node: "cn-1".into(),
        });
        let mut stick = Stick::default();
        stick.follow_pairs(&[base_of("alpha")]);
        let offering = offer(&[], &stick, Some(0), &leases, &Claims::default());
        assert_eq!(offering.len(), 1);
        assert_eq!(offering[0].name, "alpha");
        assert_eq!(offering[0].hands, []);
        assert_eq!(offering[0].base, stick.offered("alpha", 0));
        assert!(offering[0].base.is_some());
        assert_eq!(
            offering[0].reason.as_deref(),
            Some("waiting for the fleet listing")
        );
        let before_the_clock = offer(&[], &stick, None, &leases, &Claims::default());
        assert_eq!(before_the_clock[0].base, None);
    }

    // A stack reset that ends the lease the stick took while the stick's stop
    // runs: the stick streams nothing, the lease end is confirmed, and the
    // daemon's refusal lets go of alpha, which changes the base's count.
    #[test]
    fn a_reset_during_the_sticks_stop_streams_nothing_and_changes_the_count() {
        use control_core::drive_link::FollowState;

        use crate::leases::testing::the_call;
        use crate::leases::{Checked, Holder, Listing, Outcome, Request};
        use crate::stick::testing::{differential, member, states};

        let mut leases = Leases::new(Holder {
            instance: "waldo_commander_inst".into(),
            core_node: "cn-1".into(),
        });
        let mut claims = Claims::default();
        let mut stick = Stick::default();
        let alpha = member("alpha");
        let listing = |revision| Listing {
            revision,
            robots: ["alpha".to_owned()].into(),
            leases: BTreeMap::new(),
            halted_by: None,
        };
        let mut step_on = |leases: &mut Leases, stick: &mut Stick, event| -> Vec<Effect> {
            step(leases, &mut claims, stick, event)
                .into_iter()
                .map(Effect::Ask)
                .collect()
        };
        step_on(
            &mut leases,
            &mut stick,
            Event::GoalsStarted { generation: 1 },
        );
        step_on(&mut leases, &mut stick, Event::Listing(listing(1)));
        stick.follow_pairs(std::slice::from_ref(&alpha));
        stick
            .report(
                &alpha.info,
                &states(FollowState::Following, &differential()),
                0,
            )
            .unwrap();
        let count = stick.offered("alpha", 0).unwrap().count;
        let forward = Deflection::parse(1.0, 0.0, 0.0).unwrap();
        stick.target("alpha".into(), count, forward, 0);

        assert_eq!(
            stick.step(0, |robot| leases.joins_at_once(robot, false)),
            [],
            "nothing before the take"
        );
        let wanted = stick.wanted();
        let take = step_on(&mut leases, &mut stick, Event::Wanted(wanted));
        let stop = step_on(
            &mut leases,
            &mut stick,
            Event::Called {
                robot: "alpha".into(),
                call: the_call(&take, Request::Take),
                outcome: Outcome::Answered,
            },
        );
        let stopping = the_call(&stop, Request::Stop);
        step_on(
            &mut leases,
            &mut stick,
            Event::LeaseEnded {
                robot: "alpha".into(),
                why: "a stack reset".into(),
            },
        );
        step_on(&mut leases, &mut stick, Event::Listing(listing(2)));
        let stopped = step_on(
            &mut leases,
            &mut stick,
            Event::Called {
                robot: "alpha".into(),
                call: stopping,
                outcome: Outcome::Answered,
            },
        );
        assert_eq!(
            stick.step(0, |robot| leases.joins_at_once(robot, false)),
            [],
            "no stream past the reset"
        );

        step_on(
            &mut leases,
            &mut stick,
            Event::Checked {
                robot: "alpha".into(),
                call: the_call(&stopped, Request::CheckMove),
                checked: Checked::Refused("the hands hold no lease of alpha".into()),
            },
        );
        assert_eq!(stick.offered("alpha", 0).unwrap().count, count + 1);
        assert_eq!(
            stick.step(0, |robot| leases.joins_at_once(robot, false)),
            [],
            "the held target's count went"
        );
        assert!(
            stick
                .reason("alpha")
                .is_some_and(|why| why.starts_with("a stack reset; "))
        );
    }

    // A robot is one to drive while the hands or the stick wait to drive it,
    // else one to keep.
    #[test]
    fn a_robot_either_waits_to_drive_is_one_to_drive() {
        let hands = [
            ("alpha".to_owned(), Want::Keep),
            ("bravo".to_owned(), Want::Drive),
        ];
        let stick = [
            ("alpha".to_owned(), Want::Drive),
            ("charlie".to_owned(), Want::Keep),
        ];
        assert_eq!(
            wanted_by_both(hands.into(), stick.into()),
            [
                ("alpha".to_owned(), Want::Drive),
                ("bravo".to_owned(), Want::Drive),
                ("charlie".to_owned(), Want::Keep),
            ]
            .into()
        );
        let both_keep = [("alpha".to_owned(), Want::Keep)];
        assert_eq!(
            wanted_by_both(both_keep.clone().into(), both_keep.clone().into()),
            both_keep.into()
        );
    }

    #[test]
    fn a_failing_stream_logs_once_while_another_succeeds() {
        keep_the_log("control_core", Level::WARN);
        let mut logs = StreamLogs::default();
        for _ in 0..3 {
            logs.record("zulu", Hand::Left, Err("the wire is down".into()));
            logs.record("yankee", Hand::Right, Ok(()));
        }
        let lines = logged_with(&["sending the left hand's setpoints to zulu"]);
        assert_eq!(lines.len(), 1, "{lines:?}");
        logs.keep_only(|(robot, _)| robot == "yankee");
        assert_eq!(logs.0.len(), 1);
    }
}
