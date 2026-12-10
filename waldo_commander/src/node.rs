//! The node: the reader of hand_targets' targets, and the drain that follows
//! the four slots' pairs, the arms' measured poses and the robot leases,
//! publishes the robots paired into the arm slots with why the hands cannot
//! drive each one at each change, and at each tick of the node streams each
//! hand whose claim the leases admit toward the robot its targets name.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::fault::Fault;
use control_core::geometry::Pose;
use control_core::latched_log::LatchedLog;
use control_core::receiving;
use peppygen::consumed_topics::hand_targets;
use peppygen::emitted_topics::robots;
use peppygen::paired_topics::{left_arm, left_gripper, right_arm, right_gripper};
use peppygen::{NodeRunner, Parameters, PeerInfo, PeerMember, PeerPublisher};
use peppylib::runtime::CancellationToken;
use peppylib::{Payload, TopicPublisher};
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;

use crate::claims::Claims;
use crate::fleet::{self, Calls};
use crate::leases::{Effect, Event, Leases};
use crate::robots::{Hand, PairedRobot, Slot, paired_robots};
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
    let (arrivals, arrived) = mpsc::unbounded_channel();
    let stopping = runner.cancellation_token().clone();
    tokio::spawn(read_targets(stopping.clone(), arrivals, subscription));
    tokio::spawn(async move {
        if let Err(reason) = drain(runner, arrived).await {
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

/// The publishers of the four slots.
struct Publishers {
    arms: [PeerPublisher; 2],
    grippers: [PeerPublisher; 2],
}

/// One robot as the surface offers it: its name, the hands it takes, and
/// why the hands cannot drive it now (none while they can).
#[derive(Debug, PartialEq)]
struct Offered {
    name: String,
    hands: Vec<Hand>,
    reason: Option<String>,
}

/// Follows the slots, the measured poses, the robot leases and `arrivals`
/// until the node stops.
async fn drain(
    runner: Arc<NodeRunner>,
    mut arrivals: mpsc::UnboundedReceiver<Arrival>,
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
    let mut measured: HashMap<PeerInfo, Pose> = HashMap::new();
    let mut offered: Option<Vec<Offered>> = None;
    let pairs_log = LatchedLog::warn(format!("{NODE}: reading the slots' pairs"));
    let robots_log = LatchedLog::warn(format!("{NODE}: publishing the robots it drives"));
    let mut sends = StreamLogs::default();
    let mut ticks = tokio::time::interval(TICK);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let token = runner.cancellation_token().clone();
    loop {
        tokio::select! {
            () = token.cancelled() => return Ok(()),
            _ = ticks.tick() => {}
        }
        let paired_now = match paired(&runner) {
            Ok(robots) => {
                pairs_log.success();
                robots
            }
            Err(e) => {
                pairs_log.failure(e);
                continue;
            }
        };
        while let Ok((peer, pose)) = arrived_poses.try_recv() {
            measured.insert(peer, pose);
        }
        while let Ok(event) = heard.try_recv() {
            step(&mut leases, &mut claims, &calls, event);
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
            |name, beside| leases.joins_at_once(name, beside),
            |name| leases.view(name),
        );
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
        let wanted = claims.wanted();
        step(&mut leases, &mut claims, &calls, Event::Wanted(wanted));
        let offering = offer(&paired_now, &leases, &claims);
        if offered.as_ref() != Some(&offering) {
            match publish_robots(&robots_out, &offering).await {
                Ok(()) => {
                    robots_log.success();
                    offered = Some(offering);
                }
                Err(e) => robots_log.failure(e),
            }
        }
    }
}

/// Steps `leases` at `event` and runs each of its effects: a call or a retry
/// on `calls`, and an admission, a refusal or a let-go on the claims of its
/// robot, the last two logged.
fn step(leases: &mut Leases, claims: &mut Claims, calls: &Calls, event: Event) {
    for effect in leases.step(event) {
        match effect {
            Effect::Call {
                robot,
                call,
                request,
            } => calls.run(robot, call, request),
            Effect::StartRetry { robot, timer } => calls.retry(robot, timer),
            Effect::Admit { robot } => claims.admit(&robot),
            Effect::Refuse { robot, why } => {
                tracing::info!("{NODE}: the hands do not drive {robot}: {why}");
                claims.refuse(&robot, &why, &leases.view(&robot));
            }
            Effect::LetGo { robot, why } => {
                tracing::info!("{NODE}: the hands let go of {robot}: {why}");
                claims.let_go(&robot, &why, &leases.view(&robot));
            }
        }
    }
}

/// The robots `paired_now` offers the surface: each robot that holds an arm
/// pair, by name, with the hands whose arm slot it holds a pair in, and why
/// the hands cannot drive it now: the fleet's reason, else that a claim on
/// it stood down, with what the operator does to drive again.
fn offer(paired_now: &[PairedRobot], leases: &Leases, claims: &Claims) -> Vec<Offered> {
    paired_now
        .iter()
        .filter(|robot| !robot.hands().is_empty())
        .map(|robot| {
            let name = robot.name();
            let reason = leases.reason(name).or_else(|| claims.reason(name));
            Offered {
                name: name.to_owned(),
                hands: robot.hands(),
                reason,
            }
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
            reason: offered.reason.clone(),
        })
        .collect();
    let payload = robots::robots::build_message(robots).map_err(|e| e.to_string())?;
    out.publish(payload).await.map_err(|e| e.to_string())
}

/// Declares the four slots' setpoint publishers.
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
