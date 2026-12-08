//! Every subscription the backbone holds. (Peppy vocabulary throughout: a
//! pairing *slot* holds one pair, or any number for the pose and gripper
//! leader slots, and delivers one direction of each pair's two one-way
//! *streams* from that pair's *peer*; a *subscription* receives the streams of
//! every pair the slot holds, live and never replayed, and delivers nothing
//! while the slot holds none.)
//!
//! The streams: the leaders' per-limb setpoints (the upstream pairings'
//! command direction), both paired arms' measured joint state, both paired
//! grippers' measured aperture, and the runtime governor controls. Each
//! listener holds one subscription and keeps the latest well-formed message in
//! a watch channel the coordinator reads every tick. One held subscription per
//! stream means no re-subscribe gap, so a message is never dropped between
//! receives.
//!
//! The robot follows one leader at a time on every arm, pose and gripper
//! leader slot, on one hold ([`kept_setpoints`]): a leader's setpoint is kept
//! only while its producer holds them, and one kept writes its limb's latest
//! command and leader activity ([`KeptSetpoints::keep`]).

use std::fmt::{self, Display};
use std::future::{Future, ready};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use control_core::geometry::{Pose, Stamped};
use control_core::leader_hold::LeaderHold;
use control_core::receiving::{Tagged, receive, tagged};
use control_core::robot_tree::Placer;
use control_core::stream_window::StreamWindow;
use control_core::throttle::{LOG_WINDOW, Throttle};
use peppygen::NodeRunner;
use peppygen::consumed_topics::collision_ctrl::governor_control as collision_ctrl_governor_control;
use peppygen::paired_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};
use peppylib::messaging::{PeerInfo, ProducerRef};
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use tokio::sync::watch;
use tracing::{error, warn};

use crate::robot::{ARMS, LIMBS};
use crate::upstream::Upstream;

/// The latest commanded opening for one gripper, fed by the upstream
/// pairing's `gripper_setpoints`: the raw wire opening fraction, clamped into
/// `[0, 1]` by the coordinator as it applies it, plus the commanded effort
/// cap (`None` when the wire carried no preference).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperCommand {
    pub opening: f64,
    pub max_effort: Option<f64>,
}

/// The latest measured joint state for one arm, fed by the joint_link
/// pairing's `joint_states` back-channel. The backbone anchors trajectories and
/// governor queries on position; the velocities ride along for the upstream
/// state relay only. `timestamp` is the time of the measurement, as its
/// follower stamps it on the clock of transforms: the time of each pose the
/// backbone reports from these joints.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmState {
    pub positions: JointVec,
    pub velocities: JointVec,
    pub timestamp: SystemTime,
}

/// The latest measured state of one gripper: the opening clamped at ingestion
/// into `[0, 1]` (0 = closed, 1 = fully open), so downstream consumers never
/// see an out-of-range placement, plus the measured effort and the follower's
/// effort ceiling, which ride along for the upstream state relay only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GripperState {
    pub fraction: f64,
    pub effort: f64,
    pub max_effort: f64,
}

/// Parses one paired arm's inbound joint_states payload. This backbone drives
/// fixed 7-joint arms whose followers always measure velocity, so a message
/// must carry exactly [`ARM_DOF`] positions with matching velocities,
/// all finite; the generic contract's empty-velocities form is deliberately
/// rejected here rather than half-accepted.
fn parse_joint_state(
    timestamp: SystemTime,
    positions: Vec<f64>,
    velocities: Vec<f64>,
) -> Result<ArmState, &'static str> {
    let finite = positions
        .iter()
        .chain(velocities.iter())
        .all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    let Ok(velocities) = JointVec::try_from(velocities) else {
        return Err("a velocity count that does not match its joints");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(ArmState {
        positions,
        velocities,
        timestamp,
    })
}

/// Parses one commanded arm setpoint: exactly [`ARM_DOF`] finite
/// positions. The wire's velocities and efforts are not parsed: the backbone
/// plans its own velocity shaping over the governed position stream.
fn parse_joint_command(positions: Vec<f64>) -> Result<Upstream, &'static str> {
    let finite = positions.iter().all(|v| v.is_finite());
    let Ok(positions) = JointVec::try_from(positions) else {
        return Err("a non-arm joint count");
    };
    if !finite {
        return Err("non-finite values");
    }
    Ok(Upstream::Joints(positions))
}

/// One commanded end-effector pose of pose_link, field for field.
struct PoseSetpoint {
    frame: Option<String>,
    timestamp: Option<SystemTime>,
    position: [f64; 3],
    orientation: [f64; 4],
}

/// Parses one commanded end-effector pose into the geometry types, in its
/// frame or, with none, in the robot frame; a pose no contract takes, as one
/// whose orientation is no unit quaternion, is refused.
fn parse_pose_command(placer: &Placer, setpoint: PoseSetpoint) -> Result<Stamped<Pose>, String> {
    Pose::parse(setpoint.position, setpoint.orientation)
        .and_then(|pose| {
            let frame = placer.frame_of(setpoint.frame.as_deref());
            Stamped::parse(frame, setpoint.timestamp, pose)
        })
        .map_err(|e| format!("a pose no contract takes: {e}"))
}

/// Places a parsed pose in the robot frame by the robot's tree, as pose_link
/// places a setpoint; a pose the tree cannot place is refused.
async fn place_pose_command(
    placer: Arc<Placer>,
    stamped: Stamped<Pose>,
) -> Result<Upstream, String> {
    let placed = placer
        .place(&stamped)
        .await
        .map_err(|e| format!("a pose the robot's tree cannot place: {e}"))?;
    Ok(Upstream::Pose(placed.value.into()))
}

/// Parses one commanded gripper setpoint: finite fields, a non-negative effort
/// cap, with the wire's 0 (no preference) parsed to `None`. The opening is
/// clamped later by the coordinator, matching the arm command path.
fn parse_gripper_command(opening: f64, max_effort: f64) -> Result<GripperCommand, &'static str> {
    if !opening.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative max_effort");
    }
    Ok(GripperCommand {
        opening,
        max_effort: (max_effort > 0.0).then_some(max_effort),
    })
}

/// Parses one paired gripper's inbound measured state: finite fields, the
/// fraction clamped into the contract's `[0, 1]`, the ceiling non-negative.
fn parse_gripper_state(
    opening: f64,
    effort: f64,
    max_effort: f64,
) -> Result<GripperState, &'static str> {
    if !opening.is_finite() || !effort.is_finite() || !max_effort.is_finite() {
        return Err("non-finite values");
    }
    if max_effort < 0.0 {
        return Err("a negative effort ceiling");
    }
    Ok(GripperState {
        fraction: opening.clamp(0.0, 1.0),
        effort,
        max_effort,
    })
}

/// The arms the `left_*` and the `right_*` pairing slots serve, in that order:
/// the first and the second arm, as the robot's limb names place `left_arm`
/// and `right_arm`.
fn slot_arms() -> [ArmId; ARMS] {
    PerArm::from_fn(|arm| arm).into_array()
}

/// Subscribe both of a pairing's slots, naming the stream if either fails.
/// `None` ends the listener: a stream that cannot be subscribed never delivers.
async fn subscribe_pair<L, R>(
    what: &'static str,
    left: impl Future<Output = peppygen::Result<L>>,
    right: impl Future<Output = peppygen::Result<R>>,
) -> Option<(L, R)> {
    match tokio::join!(left, right) {
        (Ok(l), Ok(r)) => Some((l, r)),
        (l, r) => {
            error!("{what} subscribe: left {:?}, right {:?}", l.err(), r.err());
            None
        }
    }
}

/// A leader command younger than this means a leader is streaming the limb:
/// the limb is the leader's, and a goal on it is refused until the stream
/// stops; a limb whose leader has stopped streaming holds its setpoint, its
/// last command dropped. The leader that holds the robot holds it until it
/// has been silent this long on every leader slot. The window is the SO-101
/// backbone's leader deadman and the headset's release burst, both a quarter
/// second: a refusal lasts as long as a follower would still follow the
/// stream, and the burst after a grip is released reads as one unbroken
/// stream. It covers the gaps of a stream at 4 Hz or faster.
pub const LEADER_STREAMING_WINDOW: Duration = Duration::from_millis(250);

/// The longest a placement may wait for the robot's tree: half the leader
/// window. Each arm's pose setpoints are placed one after another and count
/// from their arrival, so a holder whose every pose takes this long to place
/// is noted again within the window and keeps its stream live.
pub const LONGEST_PLACEMENT_WAIT: Duration = LEADER_STREAMING_WINDOW
    .checked_div(2)
    .expect("the leader window halves");

/// A leader's stream of one limb, on the monotonic clock: live within
/// [`LEADER_STREAMING_WINDOW`] of its newest command.
const LEADER_STREAM: StreamWindow<Duration> = StreamWindow::new(LEADER_STREAMING_WINDOW);

/// When the leader that holds the robot last streamed a well-formed command
/// for one limb, on the monotonic clock. Written by the limb's listeners as
/// each kept command arrives, read by the goal handlers, which refuse a goal
/// on a limb a leader is streaming, and by the coordinator, which follows a
/// command only while its leader is streaming.
#[derive(Clone, Default)]
pub struct LeaderActivity {
    last: Arc<Mutex<Option<Instant>>>,
}

impl LeaderActivity {
    /// A leader command of the limb arrived at `at`. The stamp keeps the
    /// newest arrival, so a command noted after a newer one moves it back by
    /// nothing.
    pub fn note(&self, at: Instant) {
        let mut last = self.last.lock().expect("stamp lock poisoned");
        *last = Some(last.map_or(at, |last| last.max(at)));
    }

    /// Whether a leader command arrived within [`LEADER_STREAMING_WINDOW`]
    /// of `now`.
    pub fn streaming(&self, now: Instant) -> bool {
        let last = *self.last.lock().expect("stamp lock poisoned");
        LEADER_STREAM.streams(last, now)
    }
}

/// A limb's latest command from the leader that holds the robot, and when it
/// arrived, on the monotonic clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatestCommand<C> {
    pub at: Instant,
    pub command: C,
}

/// The robot's one leader hold, shared by the listeners of every arm, pose
/// and gripper leader slot: the producer of the first well-formed setpoint on
/// any of them holds them all until it has been silent on every one for
/// [`LEADER_STREAMING_WINDOW`], and another leader's setpoints are dropped
/// meanwhile.
#[derive(Clone)]
struct SharedLeaderHold(Arc<Mutex<LeaderHold<ProducerRef, Instant, Duration>>>);

impl Default for SharedLeaderHold {
    fn default() -> Self {
        let hold = LeaderHold::new(LEADER_STREAMING_WINDOW)
            .expect("the leader window is a quarter second, above zero");
        Self(Arc::new(Mutex::new(hold)))
    }
}

impl SharedLeaderHold {
    fn held(&self) -> MutexGuard<'_, LeaderHold<ProducerRef, Instant, Duration>> {
        self.0.lock().expect("hold lock poisoned")
    }
}

/// A leader's setpoint of one limb as it arrived: the producer that
/// published it, when, on the monotonic clock, and its fields.
struct LeaderSetpoint<Raw> {
    leader: ProducerRef,
    at: Instant,
    fields: Raw,
}

impl<Raw> LeaderSetpoint<Raw> {
    /// The setpoint of `fields`, which the peer `peer` published, arriving
    /// now.
    fn now(peer: PeerInfo, fields: Raw) -> Self {
        Self {
            leader: peer.producer,
            at: Instant::now(),
            fields,
        }
    }
}

/// Why a leader's setpoint moves no limb.
#[derive(Debug, PartialEq)]
enum Dropped<Reason> {
    /// Its fields form no setpoint the pairing takes, or the robot's tree
    /// cannot place its pose.
    Refused(Reason),
    /// Another leader holds the robot.
    OtherLeader,
    /// Its leader lost the hold while its pose was placed.
    HoldLost,
}

impl<Reason: Display> Display for Dropped<Reason> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refused(reason) => write!(f, "with {reason}"),
            Self::OtherLeader => f.write_str("while another leader holds the robot"),
            Self::HoldLost => f.write_str("after its leader lost the hold while it was placed"),
        }
    }
}

/// Where the kept setpoints of one kind of limb go: the robot's one leader
/// hold, which decides which are kept, and each limb's latest command and
/// leader activity, which a kept one writes. The arm's latest command is one
/// watch for both its joint and its pose setpoints.
#[derive(Clone)]
pub struct KeptSetpoints<C> {
    hold: SharedLeaderHold,
    latest: PerArm<watch::Sender<Option<LatestCommand<C>>>, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
}

/// Where the robot's kept arm setpoints and kept gripper setpoints go, on its
/// one leader hold: each arm's joint and pose setpoints to its latest command
/// in `arm_commands` and its activity in `arm_activity`, each gripper's to
/// `gripper_commands` and `gripper_activity`.
pub fn kept_setpoints(
    arm_commands: PerArm<watch::Sender<Option<LatestCommand<Upstream>>>, ARMS>,
    arm_activity: PerArm<LeaderActivity, ARMS>,
    gripper_commands: PerArm<watch::Sender<Option<LatestCommand<GripperCommand>>>, ARMS>,
    gripper_activity: PerArm<LeaderActivity, ARMS>,
) -> (KeptSetpoints<Upstream>, KeptSetpoints<GripperCommand>) {
    let hold = SharedLeaderHold::default();
    let arms = KeptSetpoints {
        hold: hold.clone(),
        latest: arm_commands,
        activity: arm_activity,
    };
    let grippers = KeptSetpoints {
        hold,
        latest: gripper_commands,
        activity: gripper_activity,
    };
    (arms, grippers)
}

impl<C> KeptSetpoints<C> {
    /// The keep step of one setpoint of `arm`'s limb, which `leader`
    /// published and which arrived at `at`, in its order: its shape parsed
    /// (`shape`), the hold asked whether it keeps the leader's setpoint, a
    /// kept one placed (`place`), then noted on the hold, on the limb's leader
    /// activity and as the limb's latest command. A malformed setpoint and a
    /// pose the tree cannot place count as no setpoint, and a dropped one is
    /// never placed. The note asks the hold again: a setpoint whose leader
    /// lost the hold while it was placed is dropped then. The hold, the
    /// activity and the latest command each keep the newest arrival, so a
    /// setpoint noted after a newer one moves no time back and replaces no
    /// newer command.
    async fn keep<Shape, Reason, Placing>(
        &self,
        arm: ArmId,
        leader: &ProducerRef,
        at: Instant,
        shape: Result<Shape, Reason>,
        place: impl FnOnce(Shape) -> Placing,
    ) -> Result<(), Dropped<Reason>>
    where
        Placing: Future<Output = Result<C, Reason>>,
    {
        let shape = shape.map_err(Dropped::Refused)?;
        if !self.hold.held().keeps(leader, at) {
            return Err(Dropped::OtherLeader);
        }
        let command = place(shape).await.map_err(Dropped::Refused)?;
        if !self.hold.held().note(leader, at) {
            return Err(Dropped::HoldLost);
        }
        self.activity[arm].note(at);
        self.latest[arm].send_if_modified(|latest| {
            let newest = latest.as_ref().is_none_or(|latest| latest.at <= at);
            if newest {
                *latest = Some(LatestCommand { at, command });
            }
            newest
        });
        Ok(())
    }
}

/// A receive error of a paired stream, naming the arm whose subscription
/// gave it.
fn arm_named(error: Tagged<ArmId, peppygen::Error>) -> Tagged<&'static str, peppygen::Error> {
    Tagged {
        tag: LIMBS.arm_name(error.tag),
        error: error.error,
    }
}

/// Logs that a message of `arm` on the stream `what` was dropped, and `why`.
fn warn_dropped(what: &str, arm: ArmId, why: impl Display) {
    warn!("{what}: dropping {} message {why}", LIMBS.arm_name(arm));
}

/// The throttles of one leader stream's drop log: one for the setpoints it
/// refuses (malformed, or a pose the tree cannot place) and one for another
/// leader's, so each kind keeps its line a window while the other recurs.
struct DropLog {
    refused: Throttle,
    other_leader: Throttle,
}

impl DropLog {
    fn new() -> Self {
        Self {
            refused: Throttle::new(LOG_WINDOW),
            other_leader: Throttle::new(LOG_WINDOW),
        }
    }

    /// Whether a drop of the kind of `dropped` at `at` is logged: the first of
    /// its kind in each window.
    fn admits<Reason>(&mut self, dropped: &Dropped<Reason>, at: Instant) -> bool {
        match dropped {
            Dropped::Refused(_) => self.refused.admit_at(at),
            Dropped::OtherLeader | Dropped::HoldLost => self.other_leader.admit_at(at),
        }
    }
}

/// Receive a paired stream of measured state until `cancelled` resolves or a
/// subscription `next_message` receives closes, keeping the latest
/// well-formed message per arm: `next_message` gives the next message tagged
/// with its arm, by a select over both arms' subscriptions, so whichever arm
/// delivers next wins and the other stays queued in its own subscription.
///
/// This is the whole receive policy of a state stream, in one place: a
/// well-formed message replaces that arm's latest, and a malformed one is
/// dropped with a throttled reason and drives no arm. Receive errors take
/// control_core's receive policy. Each generated slot has its own message
/// type and the subscriptions share no trait, so the select stays with its
/// listener; everything after it is here.
async fn follow_states<Raw, State>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    mut next_message: impl AsyncFnMut() -> Result<Option<(ArmId, Raw)>, Tagged<ArmId, peppygen::Error>>,
    parse: impl Fn(Raw) -> Result<State, &'static str>,
    latest: PerArm<watch::Sender<Option<State>>, ARMS>,
) {
    let mut drop_warn = Throttle::new(LOG_WINDOW);
    let stream = what.to_owned();
    let named_errors = async move || next_message().await.map_err(arm_named);
    receive(what, cancelled, named_errors, async move |(arm, raw)| {
        match parse(raw) {
            Ok(state) => {
                latest[arm].send_replace(Some(state));
            }
            Err(reason) => {
                if drop_warn.admit() {
                    warn_dropped(&stream, arm, format_args!("with {reason}"));
                }
            }
        }
        ControlFlow::Continue(())
    })
    .await;
}

/// Receive one kind of leader setpoint of both arms as [`follow_states`]
/// receives a stream, `next_message` giving each with its arm and its
/// arrival, or giving one arm's alone ([`follow_pose_setpoints`]). Each goes
/// through the keep step ([`KeptSetpoints::keep`]): its fields parsed to its
/// shape by `parse`, and a kept shape placed by `place`. A dropped setpoint is
/// logged naming its leader and why, one line a window of each kind
/// ([`DropLog`]).
///
/// The receive handler borrows nothing of its own across the keep step's
/// wait: it takes copies of `kept` and `place` for each setpoint, so the
/// listener's task stays `Send`.
async fn follow_leaders<Raw, Shape, C: Clone, Reason: Display, Placing>(
    what: &'static str,
    cancelled: impl Future<Output = ()>,
    mut next_message: impl AsyncFnMut() -> Result<
        Option<(ArmId, LeaderSetpoint<Raw>)>,
        Tagged<ArmId, peppygen::Error>,
    >,
    parse: impl Fn(Raw) -> Result<Shape, Reason>,
    place: impl Fn(Shape) -> Placing + Clone,
    kept: KeptSetpoints<C>,
) where
    Placing: Future<Output = Result<C, Reason>>,
{
    let mut drop_log = DropLog::new();
    let stream = what.to_owned();
    let named_errors = async move || next_message().await.map_err(arm_named);
    receive(
        what,
        cancelled,
        named_errors,
        async move |(arm, received)| {
            let LeaderSetpoint { leader, at, fields } = received;
            let shape = parse(fields);
            let (kept, place) = (kept.clone(), place.clone());
            if let Err(dropped) = kept.keep(arm, &leader, at, shape, place).await
                && drop_log.admits(&dropped, at)
            {
                let why = format_args!("of {}/{} {dropped}", leader.core_node, leader.instance_id);
                warn_dropped(&stream, arm, why);
            }
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Receive both arms' upstream pose streams forever, keeping the latest pose
/// per arm that the leader holding the robot streams, placed in the robot
/// frame by `placer`. The Cartesian mirror of [`run_joint_command_listener`];
/// both run, and an arm follows whichever kind its holder streams.
pub async fn run_pose_command_listener(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    kept: KeptSetpoints<Upstream>,
) {
    const WHAT: &str = "upstream pose_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_arm_pose::pose_setpoints::subscribe(&runner),
        leader_right_arm_pose::pose_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_pose_setpoints(
        WHAT,
        runner.cancellation_token(),
        async move || {
            tagged(
                left_arm,
                left.next().await.map(|m| {
                    m.map(|(peer, msg)| {
                        LeaderSetpoint::now(
                            peer,
                            PoseSetpoint {
                                frame: msg.frame,
                                timestamp: msg.timestamp,
                                position: msg.position,
                                orientation: msg.orientation,
                            },
                        )
                    })
                }),
            )
        },
        async move || {
            tagged(
                right_arm,
                right.next().await.map(|m| {
                    m.map(|(peer, msg)| {
                        LeaderSetpoint::now(
                            peer,
                            PoseSetpoint {
                                frame: msg.frame,
                                timestamp: msg.timestamp,
                                position: msg.position,
                                orientation: msg.orientation,
                            },
                        )
                    })
                }),
            )
        },
        placer,
        kept,
    )
    .await;
}

/// Follow both arms' pose setpoints as [`follow_leaders`] follows a stream,
/// each arm's on a loop of its own, until `stopped` cancels or either arm's
/// subscription closes: `next_left` and `next_right` receive the next
/// setpoint of each arm, and `placer` places a kept one, waiting up to its
/// lookup timeout for the tree, which holds back only the setpoints of that
/// arm.
async fn follow_pose_setpoints(
    what: &'static str,
    stopped: &CancellationToken,
    next_left: impl AsyncFnMut() -> Result<
        Option<(ArmId, LeaderSetpoint<PoseSetpoint>)>,
        Tagged<ArmId, peppygen::Error>,
    >,
    next_right: impl AsyncFnMut() -> Result<
        Option<(ArmId, LeaderSetpoint<PoseSetpoint>)>,
        Tagged<ArmId, peppygen::Error>,
    >,
    placer: Arc<Placer>,
    kept: KeptSetpoints<Upstream>,
) {
    let parse = {
        let placer = placer.clone();
        move |setpoint| parse_pose_command(&placer, setpoint)
    };
    let place = move |stamped| place_pose_command(placer.clone(), stamped);
    tokio::select! {
        () = follow_leaders(what, stopped.cancelled(), next_left, parse.clone(), place.clone(), kept.clone()) => {}
        () = follow_leaders(what, stopped.cancelled(), next_right, parse, place, kept) => {}
    }
}

/// Receive both upstream arm setpoint streams forever (the leaders'
/// joint_link command direction), keeping the latest setpoint per arm that
/// the leader holding the robot streams. The slot IS the arm (a pairing
/// delivers only its one peer), so there is no id demux. Whichever slot
/// delivers next wins the select; the other stays queued in its own
/// subscription, so neither arm can starve the other.
pub async fn run_joint_command_listener(runner: Arc<NodeRunner>, kept: KeptSetpoints<Upstream>) {
    const WHAT: &str = "upstream joint_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_arm::joint_setpoints::subscribe(&runner),
        leader_right_arm::joint_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_leaders(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || {
            tokio::select! {
                r = left.next() => tagged(left_arm, r.map(|m| m.map(|(peer, msg)| LeaderSetpoint::now(peer, msg.positions)))),
                r = right.next() => tagged(right_arm, r.map(|m| m.map(|(peer, msg)| LeaderSetpoint::now(peer, msg.positions)))),
            }
        },
        parse_joint_command,
        |command| ready(Ok(command)),
        kept,
    )
    .await;
}

/// Receive both upstream gripper setpoint streams forever, keeping the latest
/// command per gripper that the leader holding the robot streams. The 1-DOF
/// mirror of [`run_joint_command_listener`].
pub async fn run_gripper_command_listener(
    runner: Arc<NodeRunner>,
    kept: KeptSetpoints<GripperCommand>,
) {
    const WHAT: &str = "upstream gripper_setpoints";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        leader_left_gripper::gripper_setpoints::subscribe(&runner),
        leader_right_gripper::gripper_setpoints::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_leaders(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(peer, msg)| LeaderSetpoint::now(peer, (msg.opening, msg.max_effort))))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(peer, msg)| LeaderSetpoint::now(peer, (msg.opening, msg.max_effort))))),
        },
        |(opening, max_effort)| parse_gripper_command(opening, max_effort),
        |command| ready(Ok(command)),
        kept,
    )
    .await;
}

/// Receive both paired arms' measured state forever (the joint_link
/// back-channel), keeping the latest per arm. The governor anchors only on its
/// exclusive command-loop peers: a stray broadcast producer cannot pose as an
/// arm. Non-finite states are dropped so the coordinator never anchors a
/// trajectory or a governor query on a bad measurement.
pub async fn run_joint_state_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<ArmState>>, ARMS>,
) {
    const WHAT: &str = "joint_states";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        left_arm::joint_states::subscribe(&runner),
        right_arm::joint_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_states(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities)))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.timestamp, msg.positions, msg.velocities)))),
        },
        |(timestamp, positions, velocities)| parse_joint_state(timestamp, positions, velocities),
        latest,
    )
    .await;
}

/// Receive both paired grippers' measured aperture forever (the gripper_link
/// back-channel), keeping the latest opening fraction per arm. The collision
/// model reads finger positions only from these exclusive command-loop peers,
/// so a stray broadcast producer cannot spoof the modeled fingers.
pub async fn run_gripper_state_listener(
    runner: Arc<NodeRunner>,
    latest: PerArm<watch::Sender<Option<GripperState>>, ARMS>,
) {
    const WHAT: &str = "gripper_states";
    let [left_arm, right_arm] = slot_arms();
    let Some((mut left, mut right)) = subscribe_pair(
        WHAT,
        left_gripper::gripper_states::subscribe(&runner),
        right_gripper::gripper_states::subscribe(&runner),
    )
    .await
    else {
        return;
    };
    follow_states(
        WHAT,
        runner.cancellation_token().cancelled(),
        async move || tokio::select! {
            r = left.next() => tagged(left_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort)))),
            r = right.next() => tagged(right_arm, r.map(|m| m.map(|(_, msg)| (msg.opening, msg.effort, msg.max_effort)))),
        },
        |(opening, effort, max_effort)| parse_gripper_state(opening, effort, max_effort),
        latest,
    )
    .await;
}

/// The backbone's runtime governor controls from the commander: the on/off toggle plus
/// the live-tunable band and stream speed cap. Raw values; the governor and
/// planners validate them as they apply (an invalid band or speed is ignored,
/// keeping the last good one), so the toggle still takes effect regardless.
#[derive(Clone, Copy)]
pub struct GovernorConfig {
    pub enabled: bool,
    pub d_stop: f64,
    pub d_safe: f64,
    pub max_stream_ee_velocity_m_s: f64,
    pub max_gripper_rate_frac_s: f64,
}

/// Receive the `governor_control` stream forever, mirroring the latest governor
/// config into `config`. The producer re-publishes periodically, so the lossy QoS
/// cannot strand the backbone in a stale state.
pub async fn run_governor_config_listener(
    runner: Arc<NodeRunner>,
    config: watch::Sender<GovernorConfig>,
) {
    let mut subscription = match collision_ctrl_governor_control::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("governor_control subscribe: {e}"),
    };
    receive(
        "governor_control",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_, msg)| {
            config.send_replace(GovernorConfig {
                enabled: msg.collision_governor_enabled,
                d_stop: msg.d_stop,
                d_safe: msg.d_safe,
                max_stream_ee_velocity_m_s: msg.max_stream_ee_velocity_m_s,
                max_gripper_rate_frac_s: msg.max_gripper_rate_frac_s,
            });
            ControlFlow::Continue(())
        },
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::geometry::pose_arrays;
    use control_core::node_clock::NodeClock;
    use control_core::robot_tree::RobotTree;
    use frame_tree::{FrameName, MovingMessage, Publisher, StaticMessage, TransformRecord};
    use srs_model::ARM_DOF;
    use srs_model::nalgebra::{Isometry3, Vector3};

    use crate::test_support::{LEFT, RIGHT, measured_at};

    // A leader streams a limb through the window after its newest command, at
    // its edge too, and a command noted after a newer one moves the window
    // back by nothing.
    #[test]
    fn a_leader_streams_a_limb_for_the_window_after_its_newest_command() {
        let start = Instant::now();
        let activity = LeaderActivity::default();
        assert!(!activity.streaming(start));
        activity.note(start);
        assert!(activity.streaming(start + LEADER_STREAMING_WINDOW));
        assert!(!activity.streaming(start + LEADER_STREAMING_WINDOW + NANOSECOND));
        activity.note(start - Duration::from_secs(1));
        assert!(activity.streaming(start + LEADER_STREAMING_WINDOW));
    }

    #[test]
    fn joint_state_requires_arm_dof_positions_with_matching_velocities() {
        let state =
            parse_joint_state(measured_at(), vec![0.1; ARM_DOF], vec![0.0; ARM_DOF]).unwrap();
        assert_eq!(state.positions, [0.1; ARM_DOF]);
        assert_eq!(state.timestamp, measured_at());
        assert!(
            parse_joint_state(
                measured_at(),
                vec![0.1; ARM_DOF - 1],
                vec![0.0; ARM_DOF - 1]
            )
            .is_err()
        );
        assert!(
            parse_joint_state(
                measured_at(),
                vec![0.1; ARM_DOF + 1],
                vec![0.0; ARM_DOF + 1]
            )
            .is_err()
        );
        assert!(parse_joint_state(measured_at(), vec![], vec![]).is_err());
        assert!(
            parse_joint_state(measured_at(), vec![0.1; ARM_DOF], vec![0.0; ARM_DOF - 1]).is_err()
        );
    }

    #[test]
    fn joint_state_rejects_the_contracts_empty_velocities_form() {
        // Deliberate strictness: this backbone's followers always measure
        // velocity, so the generic contract's unmeasured (empty) form is
        // treated as malformed instead of half-accepted.
        assert_eq!(
            parse_joint_state(measured_at(), vec![0.1; ARM_DOF], vec![]),
            Err("a velocity count that does not match its joints")
        );
    }

    #[test]
    fn joint_state_rejects_non_finite_values() {
        let mut positions = vec![0.1; ARM_DOF];
        positions[3] = f64::NAN;
        assert_eq!(
            parse_joint_state(measured_at(), positions, vec![0.0; ARM_DOF]),
            Err("non-finite values")
        );
        let mut velocities = vec![0.0; ARM_DOF];
        velocities[6] = f64::INFINITY;
        assert_eq!(
            parse_joint_state(measured_at(), vec![0.1; ARM_DOF], velocities),
            Err("non-finite values")
        );
    }

    fn frame(name: &str) -> FrameName {
        FrameName::parse(name).expect("a frame name")
    }

    /// A placer whose tree holds the frame `mount` fixed 1 m above the robot
    /// frame, `base_link`, and that waits `wait` for the tree.
    fn placer_waiting(wait: Duration) -> Placer {
        let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window");
        let fixed = StaticMessage {
            transforms: vec![TransformRecord {
                frame: "base_link".to_string(),
                child_frame: "mount".to_string(),
                position: [0.0, 0.0, 1.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }],
        };
        let initializer = Publisher {
            core_node: "core".to_string(),
            instance_id: "init_inst".to_string(),
        };
        tree.take_static(&initializer, &fixed)
            .expect("a fixed transform");
        Placer::new(Arc::new(tree), frame("base_link"), wait)
    }

    /// A placer whose tree holds the frame `mount` fixed 1 m above the robot
    /// frame, `base_link`, and that waits for nothing.
    fn placer() -> Placer {
        placer_waiting(Duration::ZERO)
    }

    /// The robot frame of the tests' base standing at `x, y` (m) on the floor
    /// of odom, turned by `yaw` (rad) about +z.
    fn base_in_odom(x: f64, y: f64, yaw: f64) -> Isometry3<f64> {
        Isometry3::new(Vector3::new(x, y, 0.0), Vector3::new(0.0, 0.0, yaw))
    }

    /// A placer whose tree holds the robot frame, `base_link`, on a base that
    /// odom places at `base_then` at `then` and at `base_now` at `now`, the
    /// latest time it holds, on a clock that reads `now`, and that waits for
    /// nothing.
    fn placer_on_a_moving_base(
        then: SystemTime,
        base_then: &Isometry3<f64>,
        now: SystemTime,
        base_now: &Isometry3<f64>,
    ) -> Placer {
        let (clock, feed) = NodeClock::simulation();
        let now_ns = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .expect("a time after the epoch")
            .as_nanos();
        feed.tick(u64::try_from(now_ns).expect("a time within u64 nanoseconds"));
        let tree = RobotTree::new(Duration::from_secs(10), clock).expect("a window");
        let odometry = Publisher {
            core_node: "core".to_string(),
            instance_id: "base_inst".to_string(),
        };
        for (timestamp, base) in [(then, base_then), (now, base_now)] {
            let (position, orientation) = pose_arrays(base);
            let measured = MovingMessage {
                timestamp,
                transforms: vec![TransformRecord {
                    frame: "odom".to_string(),
                    child_frame: "base_link".to_string(),
                    position,
                    orientation,
                }],
                start_timestamp: then,
            };
            tree.take_moving(&odometry, &measured)
                .expect("a transform of the base");
        }
        Placer::new(Arc::new(tree), frame("base_link"), Duration::ZERO)
    }

    /// A setpoint in `frame` at `timestamp`, or at the latest time for none, at
    /// `position` with `orientation`.
    fn setpoint(
        frame: &str,
        timestamp: Option<SystemTime>,
        position: [f64; 3],
        orientation: [f64; 4],
    ) -> PoseSetpoint {
        PoseSetpoint {
            frame: Some(frame.to_string()),
            timestamp,
            position,
            orientation,
        }
    }

    /// The pose `placer` places a setpoint at.
    async fn placed_by(
        placer: &Arc<Placer>,
        setpoint: PoseSetpoint,
    ) -> Result<Isometry3<f64>, String> {
        let stamped = parse_pose_command(placer, setpoint)?;
        match place_pose_command(placer.clone(), stamped).await? {
            Upstream::Pose(pose) => Ok(pose),
            Upstream::Joints(_) => panic!("the pose placement produced a joint command"),
        }
    }

    /// The pose a setpoint the placer takes is placed at.
    async fn placed(setpoint: PoseSetpoint) -> Result<Isometry3<f64>, String> {
        placed_by(&Arc::new(placer()), setpoint).await
    }

    // A setpoint in the robot frame of a robot whose robot frame is the root of
    // its tree is placed as it comes at any time; one in a frame of the tree is
    // placed by that frame.
    #[tokio::test]
    async fn a_pose_setpoint_is_placed_in_the_robot_frame_by_its_frame() {
        let identity = [0.0, 0.0, 0.0, 1.0];
        let long_ago = Some(SystemTime::now() - Duration::from_secs(3600));
        let in_robot = placed(setpoint("base_link", long_ago, [0.4, -0.1, 0.3], identity))
            .await
            .expect("a robot-frame setpoint");
        assert_eq!(in_robot.translation.vector, Vector3::new(0.4, -0.1, 0.3));
        let on_mount = placed(setpoint("mount", None, [0.4, -0.1, 0.3], identity))
            .await
            .expect("a setpoint in a frame of the tree");
        assert_eq!(on_mount.translation.vector, Vector3::new(0.4, -0.1, 1.3));
    }

    // A setpoint in the robot frame at a time names where the robot frame
    // stood then, as pose_link places one: on a base that moved since, it is
    // placed where that place stands in the robot frame now. One with no
    // timestamp names where the robot frame stands at the latest time. A
    // setpoint with no frame lies in the robot frame.
    #[tokio::test]
    async fn a_robot_frame_setpoint_at_a_time_is_placed_where_the_robot_frame_stood_then() {
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
        let then = now - Duration::from_secs(2);
        let base_then = base_in_odom(-0.05, 0.02, -0.1);
        let base_now = base_in_odom(0.10, 0.05, 0.2);
        let placer = Arc::new(placer_on_a_moving_base(then, &base_then, now, &base_now));
        let pose = Isometry3::new(Vector3::new(0.4, -0.1, 0.3), Vector3::new(0.0, 0.0, 0.3));
        let (position, orientation) = pose_arrays(&pose);

        let stood_then = placed_by(
            &placer,
            setpoint("base_link", Some(then), position, orientation),
        )
        .await
        .expect("a robot-frame setpoint at a time the tree holds");
        let expected = base_now.inverse() * base_then * pose;
        assert!(
            (stood_then.translation.vector - expected.translation.vector).norm() < 1e-12,
            "{stood_then} placed, {expected} expected"
        );
        assert!(stood_then.rotation.angle_to(&expected.rotation) < 1e-12);
        assert!(
            (stood_then.translation.vector - pose.translation.vector).norm() > 0.05,
            "the base moves far enough between the two times to tell the places apart"
        );
        let no_frame = PoseSetpoint {
            frame: None,
            ..setpoint("", Some(then), position, orientation)
        };
        assert_eq!(placed_by(&placer, no_frame).await, Ok(stood_then));

        let stands_now = placed_by(&placer, setpoint("base_link", None, position, orientation))
            .await
            .expect("a robot-frame setpoint at the latest time");
        assert!((stands_now.translation.vector - pose.translation.vector).norm() < 1e-12);
        assert!(stands_now.rotation.angle_to(&pose.rotation) < 1e-12);
    }

    // A setpoint that waits for the tree holds back only its own arm: the
    // other arm's setpoint, which comes after it, is placed while it waits.
    // Tokio's clock is paused and moves only while every task waits, so the
    // left arm's wait and the bound on the right arm's placement end on it
    // alone, the bound first.
    #[tokio::test(start_paused = true)]
    async fn a_setpoint_that_waits_for_the_tree_holds_back_only_its_own_arm() {
        type Received =
            Result<Option<(ArmId, LeaderSetpoint<PoseSetpoint>)>, Tagged<ArmId, peppygen::Error>>;
        let identity = [0.0, 0.0, 0.0, 1.0];
        let placer = Arc::new(placer_waiting(Duration::from_secs(3600)));
        let (arms, _) = robot();
        let mut right_latest = arms.latest[RIGHT].subscribe();
        let start = Instant::now();
        let left_taken = tokio::sync::Notify::new();
        let mut left_sent = false;
        let next_left = async || -> Received {
            if left_sent {
                return std::future::pending().await;
            }
            left_sent = true;
            left_taken.notify_one();
            let waits = setpoint("nowhere", None, [0.0; 3], identity);
            Ok(Some((LEFT, leader_setpoint(&first(), start, waits))))
        };
        let mut right_sent = false;
        let next_right = async || -> Received {
            if right_sent {
                return std::future::pending().await;
            }
            left_taken.notified().await;
            right_sent = true;
            let placed = setpoint("base_link", None, [0.4, -0.1, 0.3], identity);
            Ok(Some((RIGHT, leader_setpoint(&first(), start, placed))))
        };
        let stopped = CancellationToken::new();
        let following = follow_pose_setpoints(
            "pose_setpoints",
            &stopped,
            next_left,
            next_right,
            placer,
            arms.clone(),
        );
        tokio::select! {
            () = following => panic!("the setpoints stopped being followed"),
            changed = tokio::time::timeout(Duration::from_secs(10), right_latest.changed()) => {
                changed
                    .expect("the right arm's setpoint is placed while the left arm's waits")
                    .expect("the right arm's latest is open");
            }
        }
        assert!(matches!(latest(&arms, RIGHT), Some(Upstream::Pose(_))));
        assert_eq!(latest(&arms, LEFT), None);
    }

    #[tokio::test]
    #[expect(
        clippy::approx_constant,
        reason = "a quarter turn typed to four places, as a caller types one"
    )]
    async fn a_pose_setpoint_typed_near_unit_is_normalized() {
        let typed = setpoint("base_link", None, [0.0; 3], [0.0, 0.0, 0.7071, 0.7071]);
        let pose = placed(typed)
            .await
            .expect("an orientation within tf2's tolerance");
        assert!((pose.rotation.quaternion().norm() - 1.0).abs() < 1e-12);
        assert!((pose.rotation.angle() - std::f64::consts::FRAC_PI_2).abs() < 1e-3);
    }

    // A setpoint no contract takes and one the tree cannot place are dropped,
    // the reason naming why.
    #[tokio::test]
    async fn a_pose_setpoint_off_unit_or_in_a_frame_the_tree_lacks_is_dropped() {
        let latest = None;
        let refused = |orientation| placed(setpoint("base_link", latest, [0.0; 3], orientation));
        for orientation in [[0.0, 0.0, 0.0, 1.006], [0.0; 4], [0.0, f64::NAN, 0.0, 1.0]] {
            let reason = refused(orientation).await.expect_err("no unit quaternion");
            assert!(reason.starts_with("a pose no contract takes: "), "{reason}");
        }
        let reason = placed(setpoint("odom", latest, [0.0; 3], [0.0, 0.0, 0.0, 1.0]))
            .await
            .expect_err("a frame the tree does not hold");
        assert!(
            reason.starts_with("a pose the robot's tree cannot place: no transform of the tree names the frame odom"),
            "{reason}"
        );
        let reason = placed(setpoint("", latest, [0.0; 3], [0.0, 0.0, 0.0, 1.0]))
            .await
            .expect_err("no frame");
        assert!(reason.starts_with("a pose no contract takes: "), "{reason}");
    }

    #[test]
    fn gripper_state_clamps_into_the_contract_range() {
        assert_eq!(parse_gripper_state(0.5, 0.0, 0.0).unwrap().fraction, 0.5);
        assert_eq!(parse_gripper_state(-0.2, 0.0, 0.0).unwrap().fraction, 0.0);
        assert_eq!(parse_gripper_state(1.7, 0.0, 0.0).unwrap().fraction, 1.0);
        assert!(parse_gripper_state(f64::NAN, 0.0, 0.0).is_err());
    }

    #[test]
    fn gripper_state_retains_effort_and_ceiling() {
        let state = parse_gripper_state(0.5, -0.4, 1.5).unwrap();
        assert_eq!(state.effort, -0.4);
        assert_eq!(state.max_effort, 1.5);
        assert!(parse_gripper_state(0.5, f64::NAN, 1.5).is_err());
        assert_eq!(
            parse_gripper_state(0.5, 0.0, -1.0),
            Err("a negative effort ceiling")
        );
    }

    #[test]
    fn joint_command_requires_arm_dof_finite_positions() {
        assert_eq!(
            parse_joint_command(vec![0.2; ARM_DOF]),
            Ok(Upstream::Joints([0.2; ARM_DOF]))
        );
        assert!(parse_joint_command(vec![0.2; ARM_DOF - 1]).is_err());
        let mut positions = vec![0.2; ARM_DOF];
        positions[0] = f64::NAN;
        assert_eq!(parse_joint_command(positions), Err("non-finite values"));
    }

    #[test]
    fn gripper_command_parses_the_effort_cap() {
        let command = parse_gripper_command(0.5, 1.5).unwrap();
        assert_eq!(command.opening, 0.5);
        assert_eq!(command.max_effort, Some(1.5));
        // The wire's 0 means no preference, not a zero-force cap.
        assert_eq!(parse_gripper_command(0.5, 0.0).unwrap().max_effort, None);
    }

    #[test]
    fn gripper_command_rejects_malformed_fields() {
        assert_eq!(
            parse_gripper_command(f64::NAN, 0.0),
            Err("non-finite values")
        );
        assert_eq!(
            parse_gripper_command(0.5, f64::INFINITY),
            Err("non-finite values")
        );
        assert_eq!(
            parse_gripper_command(0.5, -1.0),
            Err("a negative max_effort")
        );
    }

    /// One nanosecond, the least a time can pass the leader window by.
    const NANOSECOND: Duration = Duration::from_nanos(1);

    /// The orientation of a pose that turns nothing.
    const IDENTITY: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

    /// The first leader of a test to stream.
    fn first() -> ProducerRef {
        ProducerRef::new("core", "first_leader")
    }

    /// A second leader, which streams while or after the first does.
    fn second() -> ProducerRef {
        ProducerRef::new("core", "second_leader")
    }

    /// Where a robot's kept arm and gripper setpoints go, on its one hold.
    fn robot() -> (KeptSetpoints<Upstream>, KeptSetpoints<GripperCommand>) {
        kept_setpoints(
            PerArm::from_fn(|_| watch::Sender::new(None)),
            PerArm::from_fn(|_| LeaderActivity::default()),
            PerArm::from_fn(|_| watch::Sender::new(None)),
            PerArm::from_fn(|_| LeaderActivity::default()),
        )
    }

    /// The setpoint of `fields`, which `leader` published, arriving at `at`.
    fn leader_setpoint<Raw>(leader: &ProducerRef, at: Instant, fields: Raw) -> LeaderSetpoint<Raw> {
        LeaderSetpoint {
            leader: leader.clone(),
            at,
            fields,
        }
    }

    /// The latest command of `arm`'s limb that `kept` holds.
    fn latest<C: Copy>(kept: &KeptSetpoints<C>, arm: ArmId) -> Option<C> {
        kept.latest[arm].borrow().map(|arrived| arrived.command)
    }

    /// The keep step of a joint setpoint of `arm` at `positions`.
    async fn keep_joints(
        arms: &KeptSetpoints<Upstream>,
        arm: ArmId,
        leader: &ProducerRef,
        at: Instant,
        positions: JointVec,
    ) -> Result<(), Dropped<&'static str>> {
        let shape = parse_joint_command(positions.to_vec());
        arms.keep(arm, leader, at, shape, |command| ready(Ok(command)))
            .await
    }

    /// The keep step of an opening of `arm`'s gripper.
    async fn keep_opening(
        grippers: &KeptSetpoints<GripperCommand>,
        arm: ArmId,
        leader: &ProducerRef,
        at: Instant,
        opening: f64,
    ) -> Result<(), Dropped<&'static str>> {
        let shape = parse_gripper_command(opening, 0.0);
        grippers
            .keep(arm, leader, at, shape, |command| ready(Ok(command)))
            .await
    }

    /// The keep step of a pose setpoint of `arm` at `position` in `frame`,
    /// placed by [`placer`].
    async fn keep_pose(
        arms: &KeptSetpoints<Upstream>,
        arm: ArmId,
        leader: &ProducerRef,
        at: Instant,
        frame: &str,
        position: [f64; 3],
    ) -> Result<(), Dropped<String>> {
        let placer = Arc::new(placer());
        let shape = parse_pose_command(&placer, setpoint(frame, None, position, IDENTITY));
        arms.keep(arm, leader, at, shape, |stamped| {
            place_pose_command(placer.clone(), stamped)
        })
        .await
    }

    // The leader of the first kept setpoint holds every leader slot: its
    // joints, its poses and its openings, of either arm, are kept and mark
    // their limbs streamed.
    #[tokio::test]
    async fn the_holder_keeps_every_slot() {
        let (arms, grippers) = robot();
        let start = Instant::now();
        let after = |ms| start + Duration::from_millis(ms);
        let joints = keep_joints(&arms, LEFT, &first(), start, [0.1; ARM_DOF]).await;
        assert_eq!(joints, Ok(()));
        let pose = keep_pose(
            &arms,
            RIGHT,
            &first(),
            after(10),
            "base_link",
            [0.4, -0.1, 0.3],
        )
        .await;
        assert_eq!(pose, Ok(()));
        let opening = keep_opening(&grippers, LEFT, &first(), after(20), 0.5).await;
        assert_eq!(opening, Ok(()));

        assert_eq!(latest(&arms, LEFT), Some(Upstream::Joints([0.1; ARM_DOF])));
        assert!(matches!(latest(&arms, RIGHT), Some(Upstream::Pose(_))));
        assert_eq!(latest(&grippers, LEFT).map(|c| c.opening), Some(0.5));
        assert!(arms.activity[LEFT].streaming(after(20)));
        assert!(arms.activity[RIGHT].streaming(after(20)));
        assert!(grippers.activity[LEFT].streaming(after(20)));
    }

    // While a leader holds the robot, a second leader's joints, pose and
    // opening are dropped, the pose never placed: they move no limb and mark
    // none streamed, so a goal on the limb is not refused.
    #[tokio::test]
    async fn another_leaders_setpoints_are_dropped_unplaced_and_mark_no_limb() {
        let (arms, grippers) = robot();
        let start = Instant::now();
        let at = start + Duration::from_millis(1);
        let held = keep_joints(&arms, LEFT, &first(), start, [0.1; ARM_DOF]).await;
        assert_eq!(held, Ok(()));

        let joints = keep_joints(&arms, RIGHT, &second(), at, [0.2; ARM_DOF]).await;
        assert_eq!(joints, Err(Dropped::OtherLeader));
        let pose = parse_pose_command(
            &placer(),
            setpoint("base_link", None, [0.4, -0.1, 0.3], IDENTITY),
        );
        let unplaced = |_| -> std::future::Ready<Result<Upstream, String>> {
            panic!("a dropped setpoint is placed")
        };
        let pose = arms.keep(RIGHT, &second(), at, pose, unplaced).await;
        assert_eq!(pose, Err(Dropped::OtherLeader));
        let opening = keep_opening(&grippers, RIGHT, &second(), at, 0.5).await;
        assert_eq!(opening, Err(Dropped::OtherLeader));

        assert_eq!(latest(&arms, RIGHT), None);
        assert_eq!(latest(&grippers, RIGHT), None);
        assert!(
            !arms.activity[RIGHT].streaming(at),
            "a goal on the right arm is not refused"
        );
        assert!(
            !grippers.activity[RIGHT].streaming(at),
            "a goal on the right gripper is not refused"
        );
    }

    // The hold passes only after its holder has been silent on every slot
    // for the window: the first leader's opening keeps it through the
    // silence of its joints, to the window's edge.
    #[tokio::test]
    async fn the_hold_passes_only_after_silence_on_every_slot() {
        let (arms, grippers) = robot();
        let start = Instant::now();
        let opened = start + Duration::from_millis(200);
        let joints = keep_joints(&arms, LEFT, &first(), start, [0.1; ARM_DOF]).await;
        assert_eq!(joints, Ok(()));
        let opening = keep_opening(&grippers, RIGHT, &first(), opened, 0.5).await;
        assert_eq!(opening, Ok(()));

        let joints_silent = start + LEADER_STREAMING_WINDOW + NANOSECOND;
        let early = keep_joints(&arms, LEFT, &second(), joints_silent, [0.2; ARM_DOF]).await;
        assert_eq!(early, Err(Dropped::OtherLeader));
        let edge = opened + LEADER_STREAMING_WINDOW;
        let at_edge = keep_joints(&arms, LEFT, &second(), edge, [0.2; ARM_DOF]).await;
        assert_eq!(at_edge, Err(Dropped::OtherLeader));
        let silent = edge + NANOSECOND;
        let taken = keep_joints(&arms, LEFT, &second(), silent, [0.2; ARM_DOF]).await;
        assert_eq!(taken, Ok(()));

        assert_eq!(latest(&arms, LEFT), Some(Upstream::Joints([0.2; ARM_DOF])));
        let first_again = keep_opening(&grippers, RIGHT, &first(), silent, 0.9).await;
        assert_eq!(
            first_again,
            Err(Dropped::OtherLeader),
            "the second leader holds the grippers too"
        );
    }

    // A leader streams joints, then poses, then joints again: the arm's latest
    // command follows each kind in arrival order, and a pose that arrived
    // before a joint setpoint and was placed after it replaces nothing and
    // moves the stream's newest arrival back by nothing.
    #[tokio::test]
    async fn joints_to_a_pose_and_back_follow_the_newest_arrival() {
        let (arms, _) = robot();
        let start = Instant::now();
        let after = |ms| start + Duration::from_millis(ms);
        let placer = Arc::new(placer());
        let joints = keep_joints(&arms, LEFT, &first(), start, [0.1; ARM_DOF]).await;
        assert_eq!(joints, Ok(()));

        let pose = parse_pose_command(
            &placer,
            setpoint("base_link", None, [0.4, -0.1, 0.3], IDENTITY),
        );
        let placed_late = arms
            .keep(LEFT, &first(), after(10), pose, |stamped| async {
                let newer = keep_joints(&arms, LEFT, &first(), after(20), [0.2; ARM_DOF]).await;
                assert_eq!(newer, Ok(()), "joints arrive while the pose is placed");
                place_pose_command(placer.clone(), stamped).await
            })
            .await;
        assert_eq!(placed_late, Ok(()));
        assert_eq!(
            latest(&arms, LEFT),
            Some(Upstream::Joints([0.2; ARM_DOF])),
            "the late pose replaces no newer joints"
        );
        assert!(arms.activity[LEFT].streaming(after(20) + LEADER_STREAMING_WINDOW));

        let pose = keep_pose(
            &arms,
            LEFT,
            &first(),
            after(30),
            "base_link",
            [0.5, -0.1, 0.3],
        )
        .await;
        assert_eq!(pose, Ok(()));
        let Some(Upstream::Pose(pose)) = latest(&arms, LEFT) else {
            panic!("the pose of the newest arrival is the arm's latest");
        };
        assert!((pose.translation.vector - Vector3::new(0.5, -0.1, 0.3)).norm() < 1e-12);
        let back = keep_joints(&arms, LEFT, &first(), after(40), [0.3; ARM_DOF]).await;
        assert_eq!(back, Ok(()));
        assert_eq!(latest(&arms, LEFT), Some(Upstream::Joints([0.3; ARM_DOF])));
    }

    // A pose the robot's tree cannot place counts as no setpoint: a holder
    // that streams only such poses loses the hold once the window passes
    // after its last kept setpoint, and its limb stops streaming then.
    #[tokio::test]
    async fn a_holder_whose_poses_the_tree_cannot_place_loses_the_hold_after_the_window() {
        let (arms, _) = robot();
        let start = Instant::now();
        let placed = keep_pose(&arms, LEFT, &first(), start, "base_link", [0.4, -0.1, 0.3]).await;
        assert_eq!(placed, Ok(()));
        for after in [100, 200, 250] {
            let at = start + Duration::from_millis(after);
            let unplaced = keep_pose(&arms, LEFT, &first(), at, "odom", [0.4, -0.1, 0.3]).await;
            assert!(
                matches!(&unplaced, Err(Dropped::Refused(reason))
                    if reason.starts_with("a pose the robot's tree cannot place")),
                "{unplaced:?}"
            );
        }

        let silent = start + LEADER_STREAMING_WINDOW + NANOSECOND;
        assert!(!arms.activity[LEFT].streaming(silent));
        let taken = keep_joints(&arms, LEFT, &second(), silent, [0.2; ARM_DOF]).await;
        assert_eq!(taken, Ok(()));
        assert_eq!(latest(&arms, LEFT), Some(Upstream::Joints([0.2; ARM_DOF])));
    }

    // A pose whose leader lost the hold while the tree placed it is dropped
    // at its note: a second leader took the hold after the first's silence,
    // and its joints stay the arm's latest.
    #[tokio::test]
    async fn a_setpoint_whose_leader_lost_the_hold_while_it_was_placed_is_dropped() {
        let (arms, _) = robot();
        let start = Instant::now();
        let placer = Arc::new(placer());
        let held = keep_joints(&arms, LEFT, &first(), start, [0.1; ARM_DOF]).await;
        assert_eq!(held, Ok(()));

        let pose = parse_pose_command(
            &placer,
            setpoint("base_link", None, [0.4, -0.1, 0.3], IDENTITY),
        );
        let taken = start + LEADER_STREAMING_WINDOW + NANOSECOND;
        let arrived = start + Duration::from_millis(100);
        let lost = arms
            .keep(LEFT, &first(), arrived, pose, |stamped| async {
                let take = keep_joints(&arms, LEFT, &second(), taken, [0.2; ARM_DOF]).await;
                assert_eq!(take, Ok(()), "the second leader takes the hold");
                place_pose_command(placer.clone(), stamped).await
            })
            .await;
        assert_eq!(lost, Err(Dropped::HoldLost));
        assert_eq!(latest(&arms, LEFT), Some(Upstream::Joints([0.2; ARM_DOF])));
    }

    // Each kind of drop keeps its own line a window: another leader's steady
    // drops leave the setpoints the stream refuses their line.
    #[test]
    fn another_leaders_drops_leave_the_refused_setpoints_their_log_line() {
        let mut drops = DropLog::new();
        let start = Instant::now();
        let refused = Dropped::Refused("non-finite values");
        assert!(drops.admits(&Dropped::<&str>::OtherLeader, start));
        assert!(drops.admits(&refused, start), "in another leader's window");
        assert!(!drops.admits(&Dropped::<&str>::HoldLost, start));
        assert!(!drops.admits(&refused, start + LOG_WINDOW - NANOSECOND));
        assert!(drops.admits(&refused, start + LOG_WINDOW));
    }
}
