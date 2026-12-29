//! Integration tests over the generated harness: the backbone in-process, the
//! robot initializer, the leading nodes and the four limb followers all played
//! by generated mocks over the real wire.
//!
//! Fixture notes, from what the node actually does:
//!
//! - `startup::wait_until_ready` gates the subscriptions, publishers, actions
//!   and the coordinator on `robot_init/is_ready` answering `ready: true`, so
//!   every test pumps that mock service. The `get_limb_names` and workspace
//!   services stand outside that gate and answer from bringup.
//! - `coordinator::seed_all` then gates streaming on a first measured state
//!   from BOTH arms and BOTH grippers, and `liveness` freezes a limb that goes
//!   silent for `follower_stale_timeout_s`. The harness links the node to a mock
//!   of every follower, so each test pumps the states of all four at a rate
//!   inside the stale limit, on a simulated clock that waits for them
//!   ([`helpers::pace`]). Every leader slot has no writer until the test links
//!   one ([`link_leader`]).
//! - Each test starts one node. The mocks live for as long as the test, and one
//!   that outlives its node dials the port of the node's router until then. It
//!   can join the node of another test that gets the port, and answer it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use control_core::geometry::pose_arrays;
use peppygen::exposed_actions::limb_motion::execute_joint_path::{
    GoalArmsItem, GoalArmsItemWaypointsItem,
};
use peppygen::exposed_actions::limb_motion::move_arm::GoalTarget as MoveArmTarget;
use peppygen::exposed_services::limb_motion::check_arm_move::CheckArmMoveTarget;
use peppygen::exposed_services::workspace::check_positions::{
    CheckPositionsPointsItem, RequestData as CheckPositionsRequest,
};
use peppygen::fixtures::exposed_actions::limb_motion::execute_joint_path;
use peppygen::fixtures::exposed_actions::limb_motion::{move_arm_joints, move_gripper};
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use peppygen::fixtures::harness::{Config, Harness};
use peppygen::mock::deps::perception_geometry::{get_color_intrinsics, get_depth_intrinsics};
use peppylib::testing::{HarnessClock, HarnessDevice, MockWriter};
use peppylib::write_access::WriteAccess;
use tokio::sync::{mpsc, oneshot, watch};

mod helpers;
use control_core::halt::NO_LISTING_REASON;
use control_core::test_support::fleet::{MoveAsk, ScriptedFleet};
use helpers::MODEL;
use helpers::fixtures::{contract_pose, description, posture, v1_left_arm};
use helpers::pace::{Pace, Paced, STATE_PUMP_PERIOD, Turn, nanos};
use helpers::params::params;
use robot_description::states;

/// The arms of the robot the tests launch, by the names the wire carries, in
/// the order of limb_state's arm names.
const ARM_NAMES: [&str; 2] = ["left_arm", "right_arm"];

/// The model of the v2 robot, whose design carries the cameras.
const V2: &str = "openarm_v2";

/// The robot frame of the tests' robots: the root link of each description,
/// one name for v1 and v2.
fn robot_frame() -> String {
    description(MODEL).root_link().to_owned()
}

/// Record the exact measurement times a follower sends to distinguish
/// capture from relay time.
#[derive(Clone, Default)]
struct Captures(Arc<Mutex<Vec<SystemTime>>>);

impl Captures {
    fn stamp(&self, at: SystemTime) -> SystemTime {
        self.0.lock().unwrap().push(at);
        at
    }

    fn includes(&self, stamp: SystemTime) -> bool {
        self.0.lock().unwrap().contains(&stamp)
    }
}

/// A check_positions request of `positions` in `frame`, or in the robot frame
/// for none, at `timestamp`, or at the latest time for none.
fn points_in(
    frame: Option<&str>,
    timestamp: Option<SystemTime>,
    positions: &[[f64; 3]],
) -> CheckPositionsRequest {
    CheckPositionsRequest {
        frame: frame.map(str::to_owned),
        timestamp,
        points: positions
            .iter()
            .map(|&position| CheckPositionsPointsItem { position })
            .collect(),
    }
}

/// A check_positions request of `positions` in the robot frame at the latest
/// time.
fn robot_frame_points(positions: &[[f64; 3]]) -> CheckPositionsRequest {
    points_in(Some(&robot_frame()), None, positions)
}

/// The grasp point of the arm at `index` of limb_state's arm order in
/// `snapshot`: its position and its orientation.
fn grasp_point_of(
    snapshot: &peppygen::fixtures::emitted_topics::limb_state::limb_states::Message,
    index: usize,
) -> ([f64; 3], [f64; 4]) {
    let point = &snapshot.grasp_points[index];
    (point.position, point.orientation)
}

/// Every grasp point of `snapshot`, in limb_state's arm order.
fn grasp_points_of(
    snapshot: &peppygen::fixtures::emitted_topics::limb_state::limb_states::Message,
) -> Vec<([f64; 3], [f64; 4])> {
    (0..snapshot.grasp_points.len())
        .map(|index| grasp_point_of(snapshot, index))
        .collect()
}

/// A target of `$target` (move_arm's or check_arm_move's) in the robot frame
/// at the latest time, at `$position` with `$orientation`, `None` for none.
macro_rules! robot_frame_target {
    ($target:path, $position:expr, $orientation:expr) => {{
        $target {
            frame: Some(robot_frame()),
            timestamp: None,
            position: $position,
            orientation: $orientation,
        }
    }};
}

/// How far the grasp point a completed posture reports may stand from where
/// the arm comes to rest on the posture: the node measures the arm as the
/// goal completes, between two steps of its loop, when the follower may not
/// yet have reported the last step of the trajectory, which comes to rest
/// there.
const ON_THE_LAST_STEP_M: f64 = 1e-3;

/// Assert that each grasp point of `got` stands within `tolerance` of its
/// counterpart in `expected`, position and orientation.
fn assert_grasp_points_close(
    got: &[([f64; 3], [f64; 4])],
    expected: &[([f64; 3], [f64; 4])],
    tolerance: f64,
) {
    assert_eq!(got.len(), expected.len(), "{got:?}");
    for (index, ((position, orientation), (want_position, want_orientation))) in
        got.iter().zip(expected).enumerate()
    {
        assert_all_close(
            &format!("grasp point {index} position"),
            position,
            want_position,
            tolerance,
        );
        assert_all_close(
            &format!("grasp point {index} orientation"),
            orientation,
            want_orientation,
            tolerance,
        );
    }
}

/// The posture `state` of the arm `arm_name` of the model the tests launch.
fn launched_posture(arm_name: &str, state: &str) -> [f64; 7] {
    posture(MODEL, arm_name, state)
}

/// How long a mock pump waits parked for the node's next poll or for the
/// node's subscription to appear; only expires once the harness is gone.
const PUMP_TIMEOUT: Duration = Duration::from_secs(120);

/// The Home posture of the arm `arm_name` of the launched model, where the
/// tests seed its follower: inside every joint's limits, so the planner's
/// limit clamp leaves it as it is and held setpoints echo it bit-exact. Its
/// nearest checked pair sits outside the validated band on v1 (the governor
/// test `far_apart_is_unthrottled`).
fn home_of(arm_name: &str) -> [f64; 7] {
    launched_posture(arm_name, states::HOME)
}

/// The Home posture of the left arm ([`home_of`]).
fn left_home() -> [f64; 7] {
    home_of("left_arm")
}

/// The Home posture of the right arm ([`home_of`]).
fn right_home() -> [f64; 7] {
    home_of("right_arm")
}

/// Outer deadline for every bounded convergence loop.
const DEADLINE: Duration = Duration::from_secs(90);

/// Per-read window inside a convergence loop: several coordinator readout /
/// stream periods, so an elapsed window means "nothing arrived", not jitter.
const READ_WINDOW: Duration = Duration::from_secs(2);

/// The names of the cameras openarm_v2's description carries, in its order.
fn v2_camera_names() -> Vec<String> {
    description(V2)
        .cameras()
        .iter()
        .map(|camera| camera.name.clone())
        .collect()
}

/// Answers the `robot_identity/get_identity` call the node makes at start with
/// `model` as the robot's model, and returns once it answered.
async fn answer_identity(mocks: &helpers::Mocks, model: &str) -> peppygen::Result<()> {
    use peppygen::mock::deps::robot_identity::get_identity::ResponseData;
    mocks
        .deps
        .robot_identity
        .get_identity
        .next_request(DEADLINE)
        .await?
        .respond(ResponseData {
            robot: "openarm".to_owned(),
            model: model.to_owned(),
            core_node: "core".to_owned(),
        })
        .await
}

/// Answers the `robot_identity/get_description` call the node makes at start
/// with the description of `model` as robot_description bundles it, or with
/// `digest` in place of its digest, and returns once it answered.
async fn answer_description(
    mocks: &helpers::Mocks,
    model: &str,
    digest: Option<&str>,
) -> peppygen::Result<()> {
    use peppygen::mock::deps::robot_identity::get_description::ResponseData;
    let bundled = robot_description::model(model).expect("a bundled model");
    mocks
        .deps
        .robot_identity
        .get_description
        .next_request(DEADLINE)
        .await?
        .respond(ResponseData {
            urdf: bundled.urdf().to_owned(),
            srdf: bundled.srdf().to_owned(),
            meshes: Vec::new(),
            digest: digest.unwrap_or(bundled.digest()).to_owned(),
        })
        .await
}

/// Answers the node's questions of robot_identity at start as the initializer of a
/// robot of the model `model` built with this backbone's libraries answers them.
async fn answer_robot_identity(mocks: &helpers::Mocks, model: &str) -> peppygen::Result<()> {
    answer_identity(mocks, model).await?;
    answer_description(mocks, model, None).await
}

/// Answers every `robot_init/is_ready` poll with the current value of `flag`,
/// until the mock's session closes (the node polls every 500 ms).
fn pump_is_ready(
    service: peppygen::mock::deps::robot_init::is_ready::Service,
    flag: Arc<AtomicBool>,
) {
    tokio::spawn(async move {
        use peppygen::mock::deps::robot_init::is_ready::ResponseData;
        while let Ok(responder) = service.next_request(PUMP_TIMEOUT).await {
            let ready = flag.load(Ordering::SeqCst);
            if responder.respond(ResponseData { ready }).await.is_err() {
                break;
            }
        }
    });
}

/// Publishes `$state`, a state of a follower, on `$states`, and waits until it
/// has reached the node: until `$arrivals`, a subscription of the node's
/// session to the same states, gives it. False once a session closed.
///
/// A follower and the clock each reach the node over a session of their own,
/// so without the wait a tick can overtake a state published before it.
macro_rules! report {
    ($states:ident, $arrivals:ident, $state:expr) => {
        $states.publish(&$state).await.is_ok() && matches!($arrivals.next().await, Ok(Some(_)))
    };
}

/// Plays one follower's state back-channel, whose messages are of `$message`:
/// waits for the node's subscription (opened only once the readiness
/// gate passes), then reports `$state_at` of the time of each of its turns
/// ([`helpers::pace`]). Publishing before the match would hit the publisher's
/// own 10 s readiness timeout while a test still holds the node not-ready, so
/// the wait is explicit and effectively unbounded.
macro_rules! pump_states {
    ($states:expr, $message:path, $state_at:expr $(,)?) => {{
        let Paced {
            publisher: states,
            pace,
        } = $states;
        tokio::spawn(async move {
            use $message as message;
            let state_at = $state_at;
            if !matches!(states.wait_for_subscriber(PUMP_TIMEOUT).await, Ok(true)) {
                return;
            }
            let Ok(mut arrivals) = message::subscribe(pace.node()).await else {
                return;
            };
            let mut turns = pace.join();
            while let Some(turn) = turns.recv().await {
                if !report!(states, arrivals, state_at(turn.at)) {
                    return;
                }
            }
        });
    }};
}

/// Static joint-state pump for one arm follower, parked at `$home`, its arm's
/// Home ([`home_of`]). The pump reads `$home` once, before its first state.
macro_rules! pump_arm_at_home {
    ($publisher:expr, $message:path, $home:expr $(,)?) => {{
        let home: [f64; 7] = $home;
        pump_states!($publisher, $message, |at| {
            use $message as message;
            message::Message {
                timestamp: at,
                positions: home.to_vec(),
                velocities: vec![0.0; 7],
                efforts: Vec::new(),
            }
        })
    }};
}

/// Static aperture pump for one gripper follower, half open.
macro_rules! pump_gripper_half_open {
    ($publisher:expr, $message:path) => {
        pump_states!($publisher, $message, |at| {
            use $message as message;
            message::Message {
                timestamp: at,
                opening: 0.5,
                effort: 0.0,
                max_effort: 1.0,
            }
        })
    };
}

/// The three static followers every test needs alongside whatever it does
/// with the left arm: right arm at [`home`], both grippers half open.
macro_rules! pump_right_arm_and_grippers {
    ($mocks:ident) => {
        pump_arm_at_home!(
            $mocks.deps.right_arm.joint_states,
            peppygen::consumed_topics::right_arm::joint_states,
            right_home(),
        );
        pump_gripper_half_open!(
            $mocks.deps.left_gripper.gripper_states,
            peppygen::consumed_topics::left_gripper::gripper_states
        );
        pump_gripper_half_open!(
            $mocks.deps.right_gripper.gripper_states,
            peppygen::consumed_topics::right_gripper::gripper_states
        );
    };
}

/// A leader of one limb: a controller that has the write access of the limb's
/// leader slot for as long as this is kept, and the publisher of its setpoints.
struct Leader<Setpoints> {
    _writer: MockWriter,
    setpoints: Setpoints,
}

/// Links a controller to the leader slot `$slot` of the node under `$harness`,
/// a [`Leader`] that sends `$topic`.
macro_rules! link_leader {
    ($harness:expr, $slot:ident :: $topic:ident) => {{
        let writer = $harness
            .devices
            .$slot
            .writer_as(
                concat!("mock-", stringify!($slot)),
                WriteAccess::WhileLinked,
            )
            .await?;
        let setpoints =
            peppygen::fixtures::consumed_topics::$slot::$topic::Publisher::declare(&writer).await?;
        Leader {
            _writer: writer,
            setpoints,
        }
    }};
}

type LeftArmLeader =
    Leader<peppygen::fixtures::consumed_topics::leader_left_arm::joint_setpoints::Publisher>;
type LeftGripperLeader =
    Leader<peppygen::fixtures::consumed_topics::leader_left_gripper::gripper_setpoints::Publisher>;

/// One leader `joint_setpoints` command at `positions` (velocities/efforts
/// ride empty: the backbone plans its own velocity shaping).
fn leader_command(
    positions: [f64; 7],
) -> peppygen::consumed_topics::leader_left_arm::joint_setpoints::Message {
    peppygen::consumed_topics::leader_left_arm::joint_setpoints::Message {
        timestamp: SystemTime::now(),
        positions: positions.to_vec(),
        velocities: Vec::new(),
        efforts: Vec::new(),
    }
}

/// An arm played by [`spawn_arm_follower`]: the latest position it adopted,
/// the last setpoint it received, every setpoint it received, in order,
/// with the velocities each came with, and its brake.
struct ArmFollower {
    followed: watch::Receiver<[f64; 7]>,
    commanded: watch::Receiver<[f64; 7]>,
    received: Arc<Mutex<Vec<[f64; 7]>>>,
    velocities: Arc<Mutex<Vec<Vec<f64>>>>,
    brake: mpsc::Sender<oneshot::Sender<[f64; 7]>>,
    pace: Pace,
}

impl ArmFollower {
    /// Every setpoint the node sent the arm so far.
    async fn received(&self) -> Vec<[f64; 7]> {
        self.catch_up().await;
        self.recorded()
    }

    /// Where the arm stands once it has every setpoint the node sent so far.
    async fn stands(&self) -> [f64; 7] {
        self.catch_up().await;
        *self.followed.borrow()
    }

    async fn catch_up(&self) {
        tokio::time::timeout(DEADLINE, self.pace.catch_up())
            .await
            .expect("a follower never took its turn");
    }

    /// Every setpoint the arm received so far.
    fn recorded(&self) -> Vec<[f64; 7]> {
        self.received
            .lock()
            .expect("no panic while recording")
            .clone()
    }

    /// The velocities that came with the setpoint the arm received at
    /// `index`, among every setpoint it received.
    fn velocities_received(&self, index: usize) -> Vec<f64> {
        self.velocities.lock().expect("no panic while recording")[index].clone()
    }

    /// Wait until the node holds the arm at `stood` again after a move that
    /// began once the arm had received `before` setpoints: the setpoints of
    /// the move left `stood`, and the last two the arm received stand on it.
    /// Gives the index, among every setpoint the arm received, of the one
    /// that brought the command back onto `stood`.
    async fn held_again_at(&self, stood: [f64; 7], before: usize) -> usize {
        let mut commanded = self.commanded.clone();
        let deadline = tokio::time::Instant::now() + DEADLINE;
        loop {
            let moved = self.recorded().split_off(before);
            let left = moved.iter().rposition(|q| *q != stood);
            if let Some(left) = left
                && matches!(moved[..], [.., last, next] if last == stood && next == stood)
            {
                return before + left + 1;
            }
            tokio::time::timeout_at(deadline, commanded.changed())
                .await
                .expect("the node never commanded the arm back to where it stands")
                .expect("the follower runs");
        }
    }

    /// Wait until the arm has received `count` setpoints in all: the ticks of
    /// the node's loop that stream to it.
    async fn received_up_to(&self, count: usize) {
        let mut commanded = self.commanded.clone();
        let deadline = tokio::time::Instant::now() + DEADLINE;
        while self.recorded().len() < count {
            tokio::time::timeout_at(deadline, commanded.changed())
                .await
                .expect("the node stopped streaming to the arm")
                .expect("the follower runs");
        }
    }

    /// Wait until the arm adopts its first setpoint: the backbone streams to
    /// an arm only while its follower delivers fresh states, so a goal sent
    /// then finds the arm's measurement fresh.
    async fn first_setpoint(&self) {
        let mut followed = self.followed.clone();
        tokio::time::timeout(DEADLINE, followed.changed())
            .await
            .expect("the backbone never streamed to the arm")
            .expect("the follower runs");
    }

    /// Stop the arm where it stands, as an object in its way does: from now
    /// on it adopts no setpoint and publishes the position this returns.
    async fn brake(&self) -> [f64; 7] {
        let (reply, held) = oneshot::channel();
        self.brake
            .send(reply)
            .await
            .expect("the follower takes the brake");
        held.await.expect("the follower answers the brake")
    }
}

/// Plays an arm as a follower that stands `$standing_error` off each
/// setpoint, as a servo held against gravity stands off its command,
/// starting at [`home`]:
/// - it reports its measured state, a `$message`, on `$states` at each of its
///   turns ([`helpers::pace`]), once it has the setpoint of every control step
///   that the node took by then;
/// - it adopts each governed setpoint that the node streams down
///   `$setpoints`, plus the standing error, as the new measurement, until
///   the test brakes it.
///
/// Its `followed` watch carries the latest adopted position, `commanded`
/// the last setpoint it received, and `received` every setpoint in order,
/// those that came after the brake too. Thus a test can assert what motion
/// the arm mock observed.
macro_rules! spawn_arm_follower {
    ($states:expr, $setpoints:expr, $message:path, $standing_error:expr, $home:expr $(,)?) => {{
        let Paced {
            publisher: states,
            pace,
        } = $states;
        let mut setpoints = $setpoints;
        let standing_error: [f64; 7] = $standing_error;
        let home: [f64; 7] = $home;
        let (tx, followed) = watch::channel(home);
        let (commanded_tx, commanded) = watch::channel(home);
        let (brake, mut brakes) = mpsc::channel::<oneshot::Sender<[f64; 7]>>(1);
        let received = Arc::new(Mutex::new(Vec::new()));
        let record = received.clone();
        let velocities = Arc::new(Mutex::new(Vec::new()));
        let velocity_record = velocities.clone();
        let paced = pace.clone();
        tokio::spawn(async move {
            if !matches!(states.wait_for_subscriber(PUMP_TIMEOUT).await, Ok(true)) {
                return;
            }
            use $message as message;
            let Ok(mut arrivals) = message::subscribe(pace.node()).await else {
                return;
            };
            let mut turns = pace.join();
            let mut waiting: Option<Turn> = None;
            let mut newest = None;
            let mut positions = home;
            let mut braked = false;
            loop {
                if let Some(turn) = waiting.take_if(|turn| !turn.awaits_a_setpoint_after(newest)) {
                    let state = message::Message {
                        timestamp: turn.at,
                        positions: positions.to_vec(),
                        velocities: vec![0.0; 7],
                        efforts: Vec::new(),
                    };
                    if !report!(states, arrivals, state) {
                        return;
                    }
                }
                tokio::select! {
                    Some(turn) = turns.recv(), if waiting.is_none() => waiting = Some(turn),
                    received = setpoints.next() => match received {
                        Ok(Some((_, m))) if m.positions.len() == 7 => {
                            newest = Some(m.timestamp);
                            let setpoint: [f64; 7] =
                                m.positions.try_into().expect("seven joint positions");
                            velocity_record
                                .lock()
                                .expect("no panic while recording")
                                .push(m.velocities);
                            record.lock().expect("no panic while recording").push(setpoint);
                            commanded_tx.send_replace(setpoint);
                            if !braked {
                                positions =
                                    std::array::from_fn(|i| setpoint[i] + standing_error[i]);
                                tx.send_replace(positions);
                            }
                        }
                        Ok(Some(_)) | Err(_) => {}
                        Ok(None) => return,
                    },
                    Some(reply) = brakes.recv(), if !braked => {
                        braked = true;
                        let _ = reply.send(positions);
                    }
                }
            }
        });
        ArmFollower {
            followed,
            commanded,
            received,
            velocities,
            brake,
            pace: paced,
        }
    }};
}

/// The standing error of a perfect follower: it stands at each setpoint.
const NO_STANDING_ERROR: [f64; 7] = [0.0; 7];

/// Plays the left arm as a perfect follower ([`spawn_arm_follower`]).
fn spawn_left_arm_follower(
    states: Paced<peppygen::mock::deps::left_arm::joint_states::Publisher>,
    setpoints: peppygen::mock::deps::left_arm::joint_setpoints::Subscription,
) -> ArmFollower {
    spawn_left_arm_follower_off_by(states, setpoints, NO_STANDING_ERROR)
}

/// Plays the left arm as a follower that stands `standing_error` off each
/// setpoint ([`spawn_arm_follower`]).
fn spawn_left_arm_follower_off_by(
    states: Paced<peppygen::mock::deps::left_arm::joint_states::Publisher>,
    setpoints: peppygen::mock::deps::left_arm::joint_setpoints::Subscription,
    standing_error: [f64; 7],
) -> ArmFollower {
    spawn_arm_follower!(
        states,
        setpoints,
        peppygen::consumed_topics::left_arm::joint_states,
        standing_error,
        left_home(),
    )
}

/// Plays the right arm as a perfect follower ([`spawn_arm_follower`]).
fn spawn_right_arm_follower(
    states: Paced<peppygen::mock::deps::right_arm::joint_states::Publisher>,
    setpoints: peppygen::mock::deps::right_arm::joint_setpoints::Subscription,
) -> ArmFollower {
    spawn_right_arm_follower_off_by(states, setpoints, NO_STANDING_ERROR)
}

/// Plays the right arm as a follower that stands `standing_error` off each
/// setpoint ([`spawn_arm_follower`]).
fn spawn_right_arm_follower_off_by(
    states: Paced<peppygen::mock::deps::right_arm::joint_states::Publisher>,
    setpoints: peppygen::mock::deps::right_arm::joint_setpoints::Subscription,
    standing_error: [f64; 7],
) -> ArmFollower {
    spawn_arm_follower!(
        states,
        setpoints,
        peppygen::consumed_topics::right_arm::joint_states,
        standing_error,
        right_home(),
    )
}

/// Jaw travel (opening fraction) the lagging gripper follower covers per
/// [`STATE_PUMP_PERIOD`]: 1.0 per second against the 6.0 per second the
/// backbone commands at, so the jaws arrive many state periods after the
/// commanded ramp has landed.
const LAGGING_GRIPPER_STEP: f64 = 0.01;

/// Jaw travel per [`STATE_PUMP_PERIOD`] of a gripper follower whose jaws
/// stand on the latest setpoint at each state it publishes: the whole jaw
/// travel. The jaws of such a gripper stand where the backbone commanded
/// them as its commanded travel ends, so where a close leaves them does not
/// depend on how fast the host runs.
const PROMPT_GRIPPER_STEP: f64 = 1.0;

/// One gripper setpoint as the follower receives it: the opening fraction
/// and the effort cap.
#[derive(Clone, Copy, Debug, PartialEq)]
struct GripperSetpoint {
    opening: f64,
    max_effort: f64,
}

/// A gripper played by [`spawn_gripper_follower`]: the opening it publishes,
/// the opening of the last setpoint it received, every setpoint it
/// received, in order, and whether it stopped reporting.
struct GripperFollower {
    jaws: watch::Receiver<f64>,
    commanded: watch::Receiver<f64>,
    received: Arc<Mutex<Vec<GripperSetpoint>>>,
    silent: Arc<AtomicBool>,
}

impl GripperFollower {
    /// Stop reporting: from now on the gripper publishes no state, as a
    /// gripper whose motor faulted. It still records the setpoints it gets.
    fn stop_reporting(&self) {
        self.silent.store(true, Ordering::SeqCst);
    }

    /// How many setpoints the gripper received so far.
    fn received_count(&self) -> usize {
        self.received
            .lock()
            .expect("no panic while recording")
            .len()
    }

    /// The setpoints the gripper received after the first `count`.
    fn received_since(&self, count: usize) -> Vec<GripperSetpoint> {
        self.received.lock().expect("no panic while recording")[count..].to_vec()
    }

    /// The last setpoint the gripper received: what drives it while the
    /// node sends nothing.
    fn last_received(&self) -> Option<GripperSetpoint> {
        self.received
            .lock()
            .expect("no panic while recording")
            .last()
            .copied()
    }

    /// Wait until the gripper receives a setpoint under `opening`.
    async fn commanded_under(&self, opening: f64) {
        let mut commanded = self.commanded.clone();
        tokio::time::timeout(DEADLINE, commanded.wait_for(|setpoint| *setpoint < opening))
            .await
            .unwrap_or_else(|_| panic!("the gripper never got a setpoint under {opening}"))
            .expect("the follower runs");
    }

    /// Wait until the jaws stand at `opening`.
    async fn jaws_at(&self, opening: f64) {
        let mut jaws = self.jaws.clone();
        tokio::time::timeout(DEADLINE, jaws.wait_for(|stand| *stand == opening))
            .await
            .unwrap_or_else(|_| panic!("the jaws never stood at {opening}"))
            .expect("the follower runs");
    }
}

/// Plays a gripper as a follower whose jaws lag their commands: at each of its
/// turns ([`helpers::pace`]), every [`STATE_PUMP_PERIOD`], the opening moves at
/// most `$step` toward the latest setpoint the node streamed down
/// `$setpoints`, landing on it exactly, and is reported on `$states` as the
/// measured state, a `$message`. An object
/// between the jaws stops them at `$object_at`, the opening they cannot
/// close past (0.0 for no object). It starts half open like the static
/// gripper pumps, and records every setpoint it receives. It publishes no
/// state once the test makes it stop reporting.
macro_rules! spawn_gripper_follower {
    ($states:expr, $setpoints:expr, $message:path, $step:expr, $object_at:expr) => {{
        let Paced {
            publisher: states,
            pace,
        } = $states;
        let mut setpoints = $setpoints;
        let step: f64 = $step;
        let object_at: f64 = $object_at;
        let mut opening = 0.5;
        let (tx, jaws) = watch::channel(opening);
        let (commanded_tx, commanded_opening) = watch::channel(opening);
        let received = Arc::new(Mutex::new(Vec::new()));
        let record = received.clone();
        let silent = Arc::new(AtomicBool::new(false));
        let silenced = silent.clone();
        tokio::spawn(async move {
            if !matches!(states.wait_for_subscriber(PUMP_TIMEOUT).await, Ok(true)) {
                return;
            }
            use $message as message;
            let Ok(mut arrivals) = message::subscribe(pace.node()).await else {
                return;
            };
            let mut turns = pace.join();
            let mut commanded = opening;
            loop {
                tokio::select! {
                    Some(turn) = turns.recv() => {
                        if silenced.load(Ordering::SeqCst) {
                            continue;
                        }
                        let remaining: f64 = commanded - opening;
                        let next = if remaining.abs() <= step {
                            commanded
                        } else {
                            opening + step.copysign(remaining)
                        };
                        opening = next.max(object_at);
                        let state = message::Message {
                            timestamp: turn.at,
                            opening,
                            effort: 0.0,
                            max_effort: 1.0,
                        };
                        if !report!(states, arrivals, state) {
                            return;
                        }
                        tx.send_replace(opening);
                    }
                    received = setpoints.next() => match received {
                        Ok(Some((_, m))) => {
                            commanded = m.opening;
                            record.lock().expect("no panic while recording").push(GripperSetpoint {
                                opening: m.opening,
                                max_effort: m.max_effort,
                            });
                            commanded_tx.send_replace(m.opening);
                        }
                        Err(_) => {}
                        Ok(None) => return,
                    }
                }
            }
        });
        GripperFollower {
            jaws,
            commanded: commanded_opening,
            received,
            silent,
        }
    }};
}

/// Plays the left gripper as a lagging follower whose jaws an object stops
/// at `object_at` ([`spawn_gripper_follower`]).
fn spawn_left_gripper_follower(
    states: Paced<peppygen::mock::deps::left_gripper::gripper_states::Publisher>,
    setpoints: peppygen::mock::deps::left_gripper::gripper_setpoints::Subscription,
    object_at: f64,
) -> GripperFollower {
    spawn_left_gripper_follower_at(states, setpoints, LAGGING_GRIPPER_STEP, object_at)
}

/// Plays the left gripper as a follower whose jaws cover `step` per
/// [`STATE_PUMP_PERIOD`] and that an object stops at `object_at`
/// ([`spawn_gripper_follower`]).
fn spawn_left_gripper_follower_at(
    states: Paced<peppygen::mock::deps::left_gripper::gripper_states::Publisher>,
    setpoints: peppygen::mock::deps::left_gripper::gripper_setpoints::Subscription,
    step: f64,
    object_at: f64,
) -> GripperFollower {
    spawn_gripper_follower!(
        states,
        setpoints,
        peppygen::consumed_topics::left_gripper::gripper_states,
        step,
        object_at
    )
}

/// Plays the right gripper as a follower whose jaws cover `step` per
/// [`STATE_PUMP_PERIOD`], with nothing between them
/// ([`spawn_gripper_follower`]).
fn spawn_right_gripper_follower_at(
    states: Paced<peppygen::mock::deps::right_gripper::gripper_states::Publisher>,
    setpoints: peppygen::mock::deps::right_gripper::gripper_setpoints::Subscription,
    step: f64,
) -> GripperFollower {
    spawn_gripper_follower!(
        states,
        setpoints,
        peppygen::consumed_topics::right_gripper::gripper_states,
        step,
        0.0
    )
}

/// Plays the left gripper with nothing between its jaws (see
/// [`spawn_left_gripper_follower`]). The returned watch carries the latest
/// published opening.
fn spawn_lagging_left_gripper_follower(
    states: Paced<peppygen::mock::deps::left_gripper::gripper_states::Publisher>,
    setpoints: peppygen::mock::deps::left_gripper::gripper_setpoints::Subscription,
) -> watch::Receiver<f64> {
    spawn_left_gripper_follower(states, setpoints, 0.0).jaws
}

/// The full boot of a robot of `model` with both dependency slots vacant (their
/// `zero_or_one` empty binding): the launch-time band stands, exactly the
/// branch the cardinality exists for, and the workspace answers leave the view
/// unchecked.
async fn start_ready_vacant(
    parameters: peppygen::Parameters,
    model: &str,
) -> peppygen::Result<(Harness, helpers::Mocks)> {
    let (harness, mocks, _fault) = helpers::start(vacant(parameters)).await?;
    assert!(
        mocks.deps.collision_ctrl.is_none(),
        "a vacant collision_ctrl slot must start no mock"
    );
    assert!(
        mocks.deps.perception_geometry.is_none(),
        "a vacant perception_geometry slot must start no mock"
    );
    answer_robot_identity(&mocks, model).await?;
    Ok((harness, mocks))
}

/// The harness's config of a node of `parameters` with both dependency
/// slots vacant, on a simulated clock.
fn vacant(parameters: peppygen::Parameters) -> Config {
    Config {
        parameters: Some(parameters),
        collision_ctrl_vacant: true,
        perception_geometry_vacant: true,
        clock: HarnessClock::Consumer,
        ..Default::default()
    }
}

/// Wait for the first governed setpoint on the right arm's wire. The
/// coordinator has then seeded every limb. Thus a goal sent from now on
/// runs, and the seed wait does not refuse it.
async fn await_streaming(
    mut right_wire: peppygen::mock::deps::right_arm::joint_setpoints::Subscription,
) -> peppygen::Result<()> {
    tokio::time::timeout(DEADLINE, right_wire.next())
        .await
        .expect("streaming never began")?
        .expect("right arm subscription open");
    Ok(())
}

/// The left arm and the left gripper of a node that
/// [`start_with_left_followers`] started.
struct LeftFollowers {
    /// The latest position the left arm adopted.
    arm: watch::Receiver<[f64; 7]>,
    gripper: GripperFollower,
}

/// A node that [`start_left_rig`] started: its left arm and left gripper,
/// the leaders of both, and the fleet of its stack.
struct LeftRig {
    arm: ArmFollower,
    gripper: GripperFollower,
    arm_leader: LeftArmLeader,
    gripper_leader: LeftGripperLeader,
    fleet: ScriptedFleet,
}

/// Start the node with the robot ready on a stack that is not halted, and
/// wait until streaming begins ([`left_rig_of`]), the left arm a perfect
/// follower.
async fn start_left_rig(object_at: f64) -> peppygen::Result<(Harness, LeftRig)> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    let rig = left_rig_of(&harness, mocks, object_at, NO_STANDING_ERROR).await?;
    Ok((harness, rig))
}

/// The robot of the node under `harness` that `mocks` serve, ready, once
/// streaming begins:
/// - The left arm is a follower that stands `standing_error` off each
///   setpoint (see [`spawn_left_arm_follower_off_by`]).
/// - The left gripper lags its commands, and an object stops its jaws at
///   `object_at` (see [`spawn_left_gripper_follower`]).
/// - The right arm stands at [`home`] and the right gripper is half open.
async fn left_rig_of(
    harness: &Harness,
    mocks: helpers::Mocks,
    object_at: f64,
    standing_error: [f64; 7],
) -> peppygen::Result<LeftRig> {
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm = spawn_left_arm_follower_off_by(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
        standing_error,
    );
    pump_arm_at_home!(
        mocks.deps.right_arm.joint_states,
        peppygen::consumed_topics::right_arm::joint_states,
        right_home(),
    );
    pump_gripper_half_open!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states
    );
    let gripper = spawn_left_gripper_follower(
        mocks.deps.left_gripper.gripper_states,
        mocks.deps.left_gripper.gripper_setpoints,
        object_at,
    );
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;
    Ok(LeftRig {
        arm,
        gripper,
        arm_leader: link_leader!(harness, leader_left_arm::joint_setpoints),
        gripper_leader: link_leader!(harness, leader_left_gripper::gripper_setpoints),
        fleet: mocks.fleet,
    })
}

/// The node of [`start_left_rig`], with the left arm's adopted position and
/// the left gripper.
async fn start_with_left_followers(object_at: f64) -> peppygen::Result<(Harness, LeftFollowers)> {
    let (harness, rig) = start_left_rig(object_at).await?;
    let followers = LeftFollowers {
        arm: rig.arm.followed,
        gripper: rig.gripper,
    };
    Ok((harness, followers))
}

/// The first limb_states snapshot the node emits with each arm at its posture
/// `state` of the launched model, within 1e-9 rad in every joint.
async fn snapshot_with_both_arms_at(
    harness: &mut Harness,
    state: &str,
) -> peppygen::Result<peppygen::fixtures::emitted_topics::limb_state::limb_states::Message> {
    let joints: Vec<f64> = ARM_NAMES
        .into_iter()
        .flat_map(|arm_name| launched_posture(arm_name, state))
        .collect();
    snapshot_measuring(harness, &joints).await
}

/// The first limb_states snapshot the node emits that measures the robot's
/// first joints at `joints`, within 1e-9 rad in each. The left arm's joints
/// come first, then the right arm's.
async fn snapshot_measuring(
    harness: &mut Harness,
    joints: &[f64],
) -> peppygen::Result<peppygen::fixtures::emitted_topics::limb_state::limb_states::Message> {
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        let snapshot = next_snapshot(harness).await?;
        let at_joints = snapshot
            .joint_positions
            .get(..joints.len())
            .is_some_and(|measured| {
                measured
                    .iter()
                    .zip(joints)
                    .all(|(measured, joint)| (measured - joint).abs() <= 1e-9)
            });
        if at_joints {
            return Ok(snapshot);
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the robot never measured its first joints at {joints:?}"
        );
    }
}

/// The next limb_states snapshot the node emits. The node emits one only
/// once it has seeded every limb, so the first one also says that streaming
/// began.
async fn next_snapshot(
    harness: &mut Harness,
) -> peppygen::Result<peppygen::fixtures::emitted_topics::limb_state::limb_states::Message> {
    Ok(
        tokio::time::timeout(DEADLINE, harness.emitted.limb_state_limb_states.next())
            .await
            .expect("no limb_states snapshot before the deadline")?
            .expect("limb_states subscription open"),
    )
}

/// Assert that `got` holds as many values as `expected`, each within
/// `tolerance` of its counterpart.
fn assert_all_close(what: &str, got: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(got.len(), expected.len(), "{what}: {got:?}");
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tolerance,
            "{what}[{i}] = {g}, expected {e} within {tolerance}: {got:?}"
        );
    }
}

/// The error reply that `answer` holds, read by `of`, the `Failure::of` of
/// the member. Fails the test on a response, or on an error that is not an
/// error reply of the member.
fn error_reply<T: std::fmt::Debug, F>(
    answer: peppygen::Result<T>,
    of: impl Fn(&peppygen::Error) -> Option<F>,
) -> F {
    match answer {
        Ok(response) => panic!("a response, not an error reply: {response:?}"),
        Err(e) => of(&e).unwrap_or_else(|| panic!("not an error reply of the member: {e}")),
    }
}

/// The result of a posture goal, as either postures action gives it.
#[derive(Debug)]
struct PostureResult {
    frame: String,
    timestamp: SystemTime,
    arm_names: Vec<String>,
    grasp_points: Vec<([f64; 3], [f64; 4])>,
}

/// Send one goal of `$action` (move_to_ready or move_to_home) with
/// `$duration_s`, and give the node's answer to it.
macro_rules! send_posture_goal {
    ($harness:expr, $action:ident, $duration_s:expr) => {{
        use peppygen::fixtures::exposed_actions::postures::$action;
        $action::send_goal(
            &$harness,
            &$action::GoalRequestData {
                duration_s: $duration_s,
            },
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?
    }};
}

/// Send one goal of `$action` with `$duration_s`, and assert that the node
/// refuses it with the failure kind `$kind` and the message `$reason`.
macro_rules! assert_posture_refused {
    ($harness:expr, $action:ident, $duration_s:expr, $kind:ident, $reason:expr) => {{
        use peppygen::fixtures::exposed_actions::postures::$action;
        let goal = send_posture_goal!($harness, $action, $duration_s);
        let refusal = goal.refusal.unwrap_or_else(|| {
            panic!(
                "a {} s {} must be refused",
                $duration_s,
                stringify!($action)
            )
        });
        assert_eq!(
            refusal,
            $action::Failure::new($action::FailureKind::$kind, $reason)
        );
    }};
}

/// Send one goal of `$action` with `$duration_s`, and wait for the result
/// it completes with.
macro_rules! complete_posture {
    ($harness:expr, $action:ident, $duration_s:expr) => {{
        use peppygen::fixtures::exposed_actions::postures::$action;
        let goal = send_posture_goal!($harness, $action, $duration_s);
        assert!(
            goal.accepted,
            "{} refused: {:?}",
            stringify!($action),
            goal.refusal
        );
        match goal.get_result(DEADLINE).await?.outcome {
            $action::ResultOutcome::Completed(data) => PostureResult {
                frame: data.frame,
                timestamp: data.timestamp,
                arm_names: data.arm_names,
                grasp_points: data
                    .grasp_points
                    .iter()
                    .map(|point| (point.position, point.orientation))
                    .collect(),
            },
            other => panic!("{} did not complete: {other:?}", stringify!($action)),
        }
    }};
}

/// Send one `move_arm_joints` goal for the left arm to `target` over
/// `duration_s`, and assert that it completes.
async fn complete_left_arm_joint_move(
    harness: &Harness,
    target: [f64; 7],
    duration_s: f64,
) -> peppygen::Result<move_arm_joints::ResultData> {
    match left_arm_joint_move(harness, target, duration_s).await? {
        move_arm_joints::ResultOutcome::Completed(data) => Ok(data),
        other => panic!("move_arm_joints did not complete: {other:?}"),
    }
}

/// Send one `move_arm_joints` goal for the left arm to `target` over
/// `duration_s`, assert that the node accepts it, and wait for how it ends.
async fn left_arm_joint_move(
    harness: &Harness,
    target: [f64; 7],
    duration_s: f64,
) -> peppygen::Result<move_arm_joints::ResultOutcome> {
    arm_joint_move(harness, "left_arm", target, duration_s).await
}

/// The right arm folded in front of the chest, its grasp point at about
/// [0.34, -0.195, 0.28] m, 0.39 m from the left arm's at its mirror image:
/// where the joint paths of the collision guard start, a small turn of a
/// shoulder from the other hand.
const FOLDED_IN_RIGHT: [f64; 7] = [0.15, 0.40, -0.48, 0.95, 0.0, 0.0, 0.0];

/// [`FOLDED_IN_RIGHT`]'s mirror image on the left arm: its first three
/// joints turned the other way.
const FOLDED_IN_LEFT: [f64; 7] = [-0.15, -0.40, 0.48, 0.95, 0.0, 0.0, 0.0];

/// Move the right arm to [`FOLDED_IN_RIGHT`] and the left arm to
/// [`FOLDED_IN_LEFT`], one `move_arm_joints` goal each, and assert that both
/// complete.
async fn fold_both_arms_in(harness: &Harness) -> peppygen::Result<()> {
    let folded_in = [("left_arm", FOLDED_IN_LEFT), ("right_arm", FOLDED_IN_RIGHT)];
    for (arm_name, target) in folded_in {
        match arm_joint_move(harness, arm_name, target, 0.0).await? {
            move_arm_joints::ResultOutcome::Completed(_) => {}
            other => panic!("move_arm_joints of {arm_name} did not complete: {other:?}"),
        }
    }
    Ok(())
}

/// Send one `move_arm_joints` goal for `arm_name` to `target` over
/// `duration_s` with no contact check, assert that the node accepts it, and
/// wait for how it ends.
async fn arm_joint_move(
    harness: &Harness,
    arm_name: &str,
    target: [f64; 7],
    duration_s: f64,
) -> peppygen::Result<move_arm_joints::ResultOutcome> {
    arm_joint_move_within(harness, arm_name, target, duration_s, None).await
}

/// Send one `move_arm_joints` goal for `arm_name` to `target` over
/// `duration_s` with the contact gap `contact_gap_m`, if any, assert that the
/// node accepts it, and wait for how it ends.
async fn arm_joint_move_within(
    harness: &Harness,
    arm_name: &str,
    target: [f64; 7],
    duration_s: f64,
    contact_gap_m: Option<f64>,
) -> peppygen::Result<move_arm_joints::ResultOutcome> {
    let goal = move_arm_joints::send_goal(
        harness,
        &move_arm_joints::GoalRequestData {
            arm_name: arm_name.to_string(),
            joint_positions: target,
            duration_s,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    Ok(goal.get_result(DEADLINE).await?.outcome)
}

/// The settle the moves of these tests ask for: a slack the followers'
/// tracking stays within, and a timeout that keeps a failed settle short.
const SETTLE_TOLERANCE_RAD: f64 = 0.05;
const SETTLE_POSITION_TOLERANCE_M: f64 = 0.005;
const SETTLE_ORIENTATION_TOLERANCE_RAD: f64 = 0.05;
const SETTLE_TIMEOUT_S: f64 = 0.5;
/// The refusal of a contact gap of the placeholder 0.
const CONTACT_GAP_REFUSAL: &str =
    "`contact_gap_m` must be above 0, got 0: leave it out for no contact check";

/// The seconds a settle timeout's message names after the planned end. The
/// node formats the time it measured, so a stalled test host reads higher
/// than the settle timeout, never lower.
fn seconds_after_planned_end(message: &str) -> f64 {
    let (_, tail) = message
        .rsplit_once(", ")
        .expect("a settle failure names the time since the planned end");
    tail.strip_suffix(" s after the planned end")
        .expect("the time ends the message")
        .parse()
        .expect("a number of seconds")
}

/// The settle timeout the gripper moves of these tests ask for: well past the
/// lagging follower's longest travel here, half open to closed at
/// [`LAGGING_GRIPPER_STEP`] per [`STATE_PUMP_PERIOD`] (0.5 s), plus the still
/// window, so every move completes on stillness.
const GRIPPER_SETTLE_TIMEOUT_S: f64 = 2.0;

/// Send one `move_gripper` goal for the left gripper to `opening` under
/// `max_effort`, if any, and wait for the result it completes with.
async fn complete_left_gripper_move(
    harness: &Harness,
    opening: f64,
    max_effort: Option<f64>,
) -> peppygen::Result<move_gripper::ResultData> {
    complete_left_gripper_move_within(harness, opening, max_effort, GRIPPER_SETTLE_TIMEOUT_S).await
}

/// Send one `move_gripper` goal for the left gripper to `opening` under
/// `max_effort`, if any, with `settle_timeout_s`, and wait for the result it
/// completes with.
async fn complete_left_gripper_move_within(
    harness: &Harness,
    opening: f64,
    max_effort: Option<f64>,
    settle_timeout_s: f64,
) -> peppygen::Result<move_gripper::ResultData> {
    complete_gripper_move_within(
        harness,
        "left_gripper",
        opening,
        max_effort,
        settle_timeout_s,
    )
    .await
}

/// Send one `move_gripper` goal for `gripper_name` to `opening` under
/// `max_effort`, if any, with `settle_timeout_s`, and wait for the result it
/// completes with.
async fn complete_gripper_move_within(
    harness: &Harness,
    gripper_name: &str,
    opening: f64,
    max_effort: Option<f64>,
    settle_timeout_s: f64,
) -> peppygen::Result<move_gripper::ResultData> {
    let goal = move_gripper::send_goal(
        harness,
        &move_gripper::GoalRequestData {
            gripper_name: gripper_name.to_string(),
            opening,
            max_effort,
            settle_timeout_s,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    match goal.get_result(DEADLINE).await?.outcome {
        move_gripper::ResultOutcome::Completed(data) => Ok(data),
        other => panic!("move_gripper of {gripper_name} did not complete: {other:?}"),
    }
}

/// Readiness gate + minimal fan-through: with the robot ready, `collision_ctrl`
/// vacant and only the left leader driving, the leading node's joint command
/// crosses the whole pipeline (listener -> chase -> governor -> arm wire)
/// to the left arm mock, while the uncommanded right arm holds its seeded pose
/// bit-exact. The node reads its machine's clock here, as on a real robot.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_command_fans_through_to_the_governed_arm_wire() -> peppygen::Result<()> {
    let (harness, mocks, _fault) = helpers::start(Config {
        clock: HarnessClock::Wall,
        ..vacant(params())
    })
    .await?;
    answer_robot_identity(&mocks, MODEL).await?;

    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);

    let mut left_wire = mocks.deps.left_arm.joint_setpoints;
    let mut right_wire = mocks.deps.right_arm.joint_setpoints;

    // Streaming begins (both arms + both grippers seeded): before any command,
    // every published setpoint is the held seed. The uncommanded right arm
    // holds it bit-exact through the whole governed pipeline.
    let (_, first_right) = tokio::time::timeout(DEADLINE, right_wire.next())
        .await
        .expect("the right arm wire must start streaming once all followers report")?
        .expect("right arm subscription open");
    assert_eq!(first_right.positions.len(), 7);
    for (published, seeded) in first_right.positions.iter().zip(right_home().iter()) {
        assert!(
            (published - seeded).abs() < 1e-9,
            "an uncommanded arm must hold its seeded pose, got {:?}",
            first_right.positions
        );
    }

    // The leading node commands an elbow bend on the left arm only. The watch
    // keeps the latest command, so one delivery suffices; the republish on an
    // empty read window covers a best-effort drop.
    let mut target = left_home();
    target[3] = 0.4;
    let leader = link_leader!(harness, leader_left_arm::joint_setpoints);
    let deadline = tokio::time::Instant::now() + DEADLINE;
    leader.setpoints.publish(&leader_command(target)).await?;
    loop {
        match tokio::time::timeout(READ_WINDOW, left_wire.next()).await {
            Ok(setpoint) => {
                let (_, setpoint) = setpoint?.expect("left arm subscription open");
                assert_eq!(setpoint.positions.len(), 7);
                if (setpoint.positions[3] - target[3]).abs() < 0.05 {
                    break;
                }
            }
            Err(_) => leader.setpoints.publish(&leader_command(target)).await?,
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "governed setpoints never converged on the leader's command"
        );
    }

    harness.shutdown().await
}

/// Admission end-to-end: a goal on a limb whose follower has not reported is
/// refused at the door with `resource_unavailable`, before the coordinator
/// has seeded, in the words the so101 backbone gives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_goal_on_a_limb_with_no_fresh_follower_state_is_refused_at_admission()
-> peppygen::Result<()> {
    let (harness, mocks, _fault) = helpers::start(Config {
        parameters: Some(params()),
        collision_ctrl_vacant: false,
        perception_geometry_vacant: true,
        ..Default::default()
    })
    .await?;
    answer_robot_identity(&mocks, MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    // The right arm and both grippers report; the left arm never does.
    pump_right_arm_and_grippers!(mocks);

    let goal = move_arm_joints::send_goal(
        &harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: left_home(),
            duration_s: 1.0,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        goal.refusal
            .expect("a goal on an unreported arm was accepted"),
        move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::ResourceUnavailable,
            "no fresh follower state to anchor the move from"
        )
    );
    harness.shutdown().await
}

/// Exposed action end-to-end: `move_arm_joints` through the real action
/// engine, with the left arm mock playing a perfect follower (it adopts every
/// governed setpoint as its measured state). The goal must be admitted, the
/// trajectory streamed down the arm's wire, and the goal must complete with
/// the measured (echoed) pose on the commanded target.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_arm_joints_streams_a_trajectory_the_arm_follows_to_the_target() -> peppygen::Result<()>
{
    // collision_ctrl bound to its (silent) mock this time: the listener runs
    // against a live producer that never publishes, and the launch band stands.
    let (harness, mocks, _fault) = helpers::start(Config {
        collision_ctrl_vacant: false,
        ..vacant(params())
    })
    .await?;
    answer_robot_identity(&mocks, MODEL).await?;
    assert!(mocks.deps.collision_ctrl.is_some());

    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let followed = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    )
    .followed;
    pump_right_arm_and_grippers!(mocks);

    // Gate the goal on streaming having begun: a goal sent before the
    // coordinator's first tick is refused at admission ("no fresh follower
    // state to anchor the move from"), so wait for the first governed
    // setpoint on the (uncommanded) right wire first.
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;

    // A known-good working posture (the coordinator's own unit tests hold it),
    // well clear of the other arm, so the tiny validated band never throttles.
    let target = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
    // The result parks until the trajectory completes. This action exposes no
    // feedback stream (peppy.json5 defines none), so the result is the whole
    // terminal protocol.
    let data = complete_left_arm_joint_move(&harness, target, 1.0).await?;
    assert!(data.action_time > 0.0);
    // `final_joint_positions` is the measured pose at the terminal, i.e. what
    // the arm mock echoed back: the follower observed the commanded motion
    // arrive at the target.
    for (joint, (reached, commanded)) in data
        .final_joint_positions
        .iter()
        .zip(target.iter())
        .enumerate()
    {
        assert!(
            (reached - commanded).abs() < 0.05,
            "joint {joint} ended at {reached}, commanded {commanded}"
        );
    }
    let observed = *followed.borrow();
    for (observed, commanded) in observed.iter().zip(target.iter()) {
        assert!((observed - commanded).abs() < 0.05);
    }

    harness.shutdown().await
}

/// A joint move that the collision governor holds short fails with
/// `timeout` when the settle timeout runs out after the planned end, naming
/// the held joint, and gives no result. Here the band is wide, so the rest
/// pose sits under d_stop. A left wrist sent toward the centerline never
/// gets there.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_move_the_governor_holds_fails_its_settle_with_timeout() -> peppygen::Result<()> {
    let mut wide = params();
    wide.d_stop_m = 0.8;
    wide.d_safe_m = 1.0;
    let (harness, mocks) = start_ready_vacant(wide, MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let followed = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    )
    .followed;
    pump_right_arm_and_grippers!(mocks);
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;

    let mut inward = left_home();
    inward[2] = 1.5;
    inward[3] = 0.4;
    let failure = match left_arm_joint_move(&harness, inward, 1.0).await? {
        move_arm_joints::ResultOutcome::Failed(failure) => failure,
        other => panic!("a held arm cannot have settled on its target: {other:?}"),
    };
    assert_eq!(failure.kind, move_arm_joints::FailureKind::Timeout);
    assert!(
        failure.message.starts_with("still ")
            && failure
                .message
                .contains(" rad from the target at joint 3, "),
        "the failure names the held joint: {}",
        failure.message
    );
    assert!(
        seconds_after_planned_end(&failure.message) >= SETTLE_TIMEOUT_S,
        "the failure came no sooner than the settle timeout: {}",
        failure.message
    );
    let observed = *followed.borrow();
    assert!(
        (observed[2] - inward[2]).abs() > 0.5,
        "the governor let the wrist reach its goal: {observed:?}"
    );
    harness.shutdown().await
}

/// A move_arm goal ends on the grasp point of the joints that the arm
/// measures. Here the left arm stands still at Ready:
/// - a plan check of a pose 5 cm up answers that a plan reaches it;
/// - a move there runs to its planned end and fails with `timeout`, naming
///   the 50 mm the grasp point still stands from the target, and gives no
///   result;
/// - the same move, cancelled by its caller, ends cancelled for that reason
///   with where the arm stands, as limb_state gives it, not the goal, at the
///   time of the joints it comes from.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pose_move_that_cannot_settle_fails_and_a_cancelled_one_reports_the_measured_grasp_point()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let ready = launched_posture("left_arm", states::READY);
    let arm_captures = Captures::default();
    let arm_clock = arm_captures.clone();
    let left_arm = mocks.deps.left_arm.joint_states;
    pump_states!(
        left_arm,
        peppygen::consumed_topics::left_arm::joint_states,
        |at| {
            peppygen::consumed_topics::left_arm::joint_states::Message {
                timestamp: arm_clock.stamp(at),
                positions: ready.to_vec(),
                velocities: vec![0.0; 7],
                efforts: Vec::new(),
            }
        }
    );
    pump_right_arm_and_grippers!(mocks);

    let snapshot = next_snapshot(&mut harness).await?;
    let (start, orientation) = grasp_point_of(&snapshot, 0);
    let raised = [start[0], start[1], start[2] + 0.05];
    let check = check_arm_move::poll(
        &harness,
        &check_arm_move::RequestData {
            arm_name: "left_arm".to_string(),
            target: robot_frame_target!(CheckArmMoveTarget, raised, Some(orientation)),
            duration_s: 1.0,
        },
        DEADLINE,
    )
    .await?;
    assert!(check.reachable, "{}", check.reason);
    assert!(check.reason.is_empty(), "{}", check.reason);

    let raise = |duration_s: f64| move_arm::GoalRequestData {
        arm_name: "left_arm".to_string(),
        target: robot_frame_target!(MoveArmTarget, raised, Some(orientation)),
        duration_s,
        settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
        settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
        settle_timeout_s: SETTLE_TIMEOUT_S,
        contact_gap_m: None,
    };
    let goal = move_arm::send_goal(
        &harness,
        &raise(1.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let failure = match goal.get_result(DEADLINE).await?.outcome {
        move_arm::ResultOutcome::Failed(failure) => failure,
        other => panic!("an arm that never moved cannot have settled: {other:?}"),
    };
    assert_eq!(failure.kind, move_arm::FailureKind::Timeout);
    assert!(
        failure
            .message
            .starts_with("still 50.0 mm / 0.00 rad from the target, "),
        "the failure names the remaining error: {}",
        failure.message
    );
    assert!(
        seconds_after_planned_end(&failure.message) >= SETTLE_TIMEOUT_S,
        "the failure came no sooner than the settle timeout: {}",
        failure.message
    );

    let goal = move_arm::send_goal(
        &harness,
        &raise(30.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    goal.cancel_goal(DEADLINE).await?;
    let (reason, data) = match goal.get_result(DEADLINE).await?.outcome {
        move_arm::ResultOutcome::Cancelled { reason, data } => (reason, data),
        other => panic!("the cancelled move did not end cancelled: {other:?}"),
    };
    assert_eq!(reason, "cancelled by its caller");
    assert_eq!(data.final_pose.frame, robot_frame());
    assert!(
        arm_captures.includes(data.final_pose.timestamp),
        "the final pose holds at the time of the joints it comes from"
    );
    assert_all_close(
        "final_pose position",
        &data.final_pose.position,
        &start,
        1e-9,
    );
    assert_all_close(
        "final_pose orientation",
        &data.final_pose.orientation,
        &orientation,
        1e-9,
    );
    harness.shutdown().await
}

/// The backbone reports each arm's measured grasp point on its pose_link slot,
/// with no leader linked: each pose_states names the robot frame and the time of
/// the joints it comes from, and stands where limb_states reports the grasp
/// point.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pose_states_name_the_robot_frame_and_the_time_of_the_measured_joints()
-> peppygen::Result<()> {
    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let ready = launched_posture("left_arm", states::READY);
    let arm_captures = Captures::default();
    let arm_clock = arm_captures.clone();
    let left_arm = mocks.deps.left_arm.joint_states;
    pump_states!(
        left_arm,
        peppygen::consumed_topics::left_arm::joint_states,
        |at| {
            peppygen::consumed_topics::left_arm::joint_states::Message {
                timestamp: arm_clock.stamp(at),
                positions: ready.to_vec(),
                velocities: vec![0.0; 7],
                efforts: Vec::new(),
            }
        }
    );
    pump_right_arm_and_grippers!(mocks);

    let snapshot = next_snapshot(&mut harness).await?;
    let (position, orientation) = grasp_point_of(&snapshot, 0);
    let pose_states = &mut harness.emitted.leader_left_arm_pose_pose_states;
    let state = tokio::time::timeout(DEADLINE, pose_states.next())
        .await
        .expect("no pose_states before the deadline")?
        .expect("pose_states subscription open");
    assert_eq!(
        state.frame,
        robot_frame(),
        "pose_states names the robot frame"
    );
    assert!(
        arm_captures.includes(state.timestamp),
        "pose_states holds at the time of the joints it comes from"
    );
    assert_all_close("pose_states position", &state.position, &position, 1e-9);
    assert_all_close(
        "pose_states orientation",
        &state.orientation,
        &orientation,
        1e-9,
    );
    harness.shutdown().await
}

/// The states that the backbone relays on an arm's and a gripper's leader
/// slots, with no leader linked, carry the time their followers measured them
/// at.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relayed_states_carry_the_time_of_their_measurement() -> peppygen::Result<()> {
    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm_captures = Captures::default();
    let arm_clock = arm_captures.clone();
    let left_arm = mocks.deps.left_arm.joint_states;
    pump_states!(
        left_arm,
        peppygen::consumed_topics::left_arm::joint_states,
        |at| {
            peppygen::consumed_topics::left_arm::joint_states::Message {
                timestamp: arm_clock.stamp(at),
                positions: left_home().to_vec(),
                velocities: vec![0.0; 7],
                efforts: Vec::new(),
            }
        }
    );
    let gripper_captures = Captures::default();
    let gripper_clock = gripper_captures.clone();
    let left_gripper = mocks.deps.left_gripper.gripper_states;
    pump_states!(
        left_gripper,
        peppygen::consumed_topics::left_gripper::gripper_states,
        |at| {
            peppygen::consumed_topics::left_gripper::gripper_states::Message {
                timestamp: gripper_clock.stamp(at),
                opening: 0.5,
                effort: 0.0,
                max_effort: 1.0,
            }
        }
    );
    pump_arm_at_home!(
        mocks.deps.right_arm.joint_states,
        peppygen::consumed_topics::right_arm::joint_states,
        right_home(),
    );
    pump_gripper_half_open!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states
    );

    let joint_states = &mut harness.emitted.leader_left_arm_joint_states;
    let gripper_states = &mut harness.emitted.leader_left_gripper_gripper_states;
    let relayed = tokio::time::timeout(DEADLINE, async {
        peppygen::Result::Ok((joint_states.next().await?, gripper_states.next().await?))
    })
    .await
    .expect("no relayed states before the deadline")?;
    let (Some(arm), Some(gripper)) = relayed else {
        panic!("a relay subscription closed");
    };
    assert!(arm_captures.includes(arm.timestamp));
    assert!(gripper_captures.includes(gripper.timestamp));
    harness.shutdown().await
}

/// A limb_states snapshot holds both arms under one timestamp: the newest of
/// their joint-state times, as MoveIt's CurrentStateMonitor stamps the robot
/// state with its latest joint update.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_snapshot_holds_at_the_newest_joint_state_time_of_its_arms() -> peppygen::Result<()> {
    let mut rig = SimRig::boot(simulated_params(), 0.5).await?;
    let right_at = rig.now;
    rig.left.deliver(right_at - STEP).await;
    rig.right.deliver(right_at).await;
    rig.left_gripper.deliver(right_at).await;
    rig.right_gripper.deliver(right_at).await;
    let deadline = tokio::time::Instant::now() + DEADLINE;
    let snapshot = loop {
        rig.tick(STEP, Deliveries::Nobodys).await?;
        if let Ok(snapshot) =
            tokio::time::timeout(BRING_UP_POLL, next_snapshot(&mut rig.harness)).await
        {
            break snapshot?;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no limb_states snapshot before the deadline"
        );
    };
    assert_eq!(
        snapshot.timestamp, right_at,
        "the snapshot holds at the right arm's joint time, the newer of the two"
    );
    rig.harness.shutdown().await
}

/// Exposed gripper action end-to-end: `move_gripper` with the left gripper
/// played by a follower whose jaws lag their commands. The commanded ramp
/// lands on the target while the jaws are still most of the way out; the
/// result comes once they have stood still on it, says they settled, and
/// reports the opening measured then.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_gripper_answers_with_the_opening_the_lagging_jaws_stopped_at() -> peppygen::Result<()>
{
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;

    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_arm_at_home!(
        mocks.deps.right_arm.joint_states,
        peppygen::consumed_topics::right_arm::joint_states,
        right_home(),
    );
    pump_gripper_half_open!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states
    );
    let followed = spawn_lagging_left_gripper_follower(
        mocks.deps.left_gripper.gripper_states,
        mocks.deps.left_gripper.gripper_setpoints,
    );

    // Gate the goal on streaming having begun, as the arm move above does: a
    // goal that reaches the coordinator during the seed wait is refused.
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;

    // Close from half open: the commanded ramp covers the 0.4 travel in about
    // 70 ms, the lagging jaws need 40 state periods and then stand still.
    let target = 0.1;
    let data = complete_left_gripper_move(&harness, target, None).await?;
    assert!(data.settled, "the jaws stood still on the target: {data:?}");
    assert_eq!(
        data.final_opening, target,
        "final_opening must be the opening the jaws arrived at"
    );
    assert_eq!(*followed.borrow(), target, "the jaws stand on the target");

    harness.shutdown().await
}

/// A gripper move whose jaws do not stand still by its settle timeout
/// completes where they stand, and says they did not settle. Here the
/// timeout is 0 s: the commanded ramp lands on the target long before the
/// lagging jaws, which cannot have stood still for the 0.25 s window on the
/// tick it lands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gripper_move_whose_jaws_are_not_still_by_its_timeout_completes_unsettled()
-> peppygen::Result<()> {
    let (harness, _) = start_with_left_followers(0.0).await?;

    let target = 0.1;
    let data = complete_left_gripper_move_within(&harness, target, None, 0.0).await?;
    assert!(!data.settled, "the jaws cannot have stood still: {data:?}");
    assert!(
        (target..=0.5).contains(&data.final_opening),
        "the jaws stand between where they were and the target: {data:?}"
    );
    harness.shutdown().await
}

/// After a move_gripper ends, the node sends that gripper nothing new. Thus
/// the gripper keeps the move's opening and effort cap, and keeps squeezing
/// what it holds. Here:
/// - an object stops the jaws at 0.3 on their way to 0.0;
/// - the move completes once the jaws stand still there and reports where
///   they stopped;
/// - through a later arm move, each setpoint that the gripper gets is still
///   0.0 at the effort cap of 1.5, which the node relays unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gripper_held_by_an_object_keeps_its_closing_command_after_the_move()
-> peppygen::Result<()> {
    let (harness, LeftFollowers { gripper, .. }) = start_with_left_followers(0.3).await?;

    let squeeze = GripperSetpoint {
        opening: 0.0,
        max_effort: 1.5,
    };
    let data =
        complete_left_gripper_move(&harness, squeeze.opening, Some(squeeze.max_effort)).await?;
    assert!(data.settled, "the held jaws stood still: {data:?}");
    assert_eq!(data.final_opening, 0.3);
    let during = gripper.received_since(0);
    assert!(!during.is_empty(), "the move commanded the gripper");
    for setpoint in &during {
        assert_eq!(setpoint.max_effort, squeeze.max_effort, "{during:?}");
    }

    let after_move = gripper.received_count();
    complete_left_arm_joint_move(&harness, [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0], 1.0).await?;
    for setpoint in gripper.received_since(after_move) {
        assert_eq!(setpoint, squeeze, "the gripper got a new command");
    }
    assert_eq!(gripper.last_received(), Some(squeeze));
    assert_eq!(*gripper.jaws.borrow(), 0.3, "the object stays held");
    harness.shutdown().await
}

/// The not-ready hold: while `robot_init` answers `ready: false` the backbone
/// must neither subscribe to the leading node nor stream a single setpoint;
/// flipping to ready opens the gate and governed streaming starts. The gate is
/// observed deterministically: the node cannot subscribe before the flip, so
/// the bounded windows measure observation cost, not luck.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_coordinator_holds_everything_until_robot_init_reports_ready() -> peppygen::Result<()> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;

    let ready = Arc::new(AtomicBool::new(false));
    pump_is_ready(mocks.deps.robot_init.is_ready, ready.clone());
    // The follower pumps park on wait_for_subscriber while the gate holds.
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);

    // Not ready: the leading node finds no subscriber (the listener is behind
    // the gate), so there is nothing a streamed command could even reach.
    let leader = link_leader!(harness, leader_left_arm::joint_setpoints);
    let command = leader_command(left_home());
    assert!(
        tokio::time::timeout(READ_WINDOW, leader.setpoints.publish(&command))
            .await
            .is_err(),
        "the backbone subscribed to the leader stream before the robot was ready"
    );
    // And the downstream wire stays silent: no publisher, no setpoints.
    let mut left_wire = mocks.deps.left_arm.joint_setpoints;
    assert!(
        tokio::time::timeout(READ_WINDOW, left_wire.next())
            .await
            .is_err(),
        "a governed setpoint escaped while the robot was not ready"
    );

    // Flip: the next 500 ms readiness poll passes, the listeners subscribe,
    // the pumps un-park and seed both arms and both grippers, and governed
    // streaming begins.
    ready.store(true, Ordering::SeqCst);
    let (_, first) = tokio::time::timeout(DEADLINE, left_wire.next())
        .await
        .expect("no governed setpoint streamed after the robot became ready")?
        .expect("left arm subscription open");
    assert_eq!(first.positions.len(), 7);
    leader.setpoints.publish(&command).await?;

    harness.shutdown().await
}

/// The collision governor as a black box: with a band widened until the rest
/// pose already sits under `d_stop`, a leading node driving both wrists toward
/// the centerline commands a closing motion the governor must fully deny, and
/// the emitted `collision_status` readout must report it `stopped`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_closing_command_inside_d_stop_reads_stopped_on_collision_status() -> peppygen::Result<()>
{
    // Widen the band: the rest-pose clearance (a few cm) is far under d_stop.
    // Thus the governor denies any closing candidate outright (Stopped, not
    // Throttling), and the measured-state tripwire is armed from the first tick.
    let mut wide = params();
    wide.d_stop_m = 0.8;
    wide.d_safe_m = 1.0;
    let d_stop_m = wide.d_stop_m;
    let (mut harness, mocks) = start_ready_vacant(wide, MODEL).await?;

    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);

    // Both wrists commanded toward the centerline (the governor unit tests'
    // own closing geometry: left j3 positive, right j3 negative), so the
    // candidate motion unambiguously closes the gap.
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;
    let left_leader = link_leader!(harness, leader_left_arm::joint_setpoints);
    let right_leader = link_leader!(harness, leader_right_arm::joint_setpoints);
    let mut inward_left = left_home();
    inward_left[2] = 1.5;
    inward_left[3] = 0.4;
    let mut inward_right = right_home();
    inward_right[2] = -1.5;
    inward_right[3] = 0.4;

    let publish_commands = || async {
        let command = leader_command(inward_left);
        left_leader.setpoints.publish(&command).await?;
        right_leader
            .setpoints
            .publish(
                &peppygen::consumed_topics::leader_right_arm::joint_setpoints::Message {
                    timestamp: SystemTime::now(),
                    positions: inward_right.to_vec(),
                    velocities: Vec::new(),
                    efforts: Vec::new(),
                },
            )
            .await
    };

    // The ~20 Hz readout publishes the guard continuously; drain it until the
    // commanded motion reads stopped (the first messages may predate the
    // command and read clear).
    let deadline = tokio::time::Instant::now() + DEADLINE;
    publish_commands().await?;
    loop {
        match tokio::time::timeout(
            READ_WINDOW,
            harness.emitted.collision_status_collision_status.next(),
        )
        .await
        {
            Ok(status) => {
                let status = status?.expect("collision_status subscription open");
                assert!(status.distance.is_finite());
                if status.stopped {
                    assert!(
                        status.distance < d_stop_m,
                        "stopped outside the stop floor: d={}",
                        status.distance
                    );
                    assert!(!status.link_a.is_empty() && !status.link_b.is_empty());
                    break;
                }
            }
            Err(_) => publish_commands().await?,
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "collision_status never reported the closing command stopped"
        );
    }

    harness.shutdown().await
}

/// The whole-robot limb_state readout: with every follower live (both arms at
/// [`home`], both grippers half open), the emitted snapshot names both limbs,
/// slices per the contract's rule, and carries the measured values.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn limb_states_snapshots_carry_names_counts_and_measured_state() -> peppygen::Result<()> {
    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);

    let snapshot = next_snapshot(&mut harness).await?;

    assert_eq!(snapshot.arm_names, ["left_arm", "right_arm"]);
    assert_eq!(snapshot.joints_per_arm, [7, 7]);
    assert_eq!(snapshot.joint_positions.len(), 14);
    // Both arms park at HOME, so each 7-entry slice echoes the pumps.
    for (i, v) in snapshot.joint_positions.iter().enumerate() {
        assert!(
            (v - home_of(ARM_NAMES[i / 7])[i % 7]).abs() < 1e-9,
            "joint_positions[{i}] = {v}, pumped {}",
            home_of(ARM_NAMES[i / 7])[i % 7]
        );
    }
    assert_eq!(snapshot.frame, robot_frame());
    assert_eq!(snapshot.grasp_points.len(), 2, "one per arm");
    for (arm, (_, quat)) in grasp_points_of(&snapshot).iter().enumerate() {
        let norm = quat.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "arm {arm} orientation is not a unit quaternion (norm {norm})"
        );
    }
    assert_eq!(snapshot.gripper_names, ["left_gripper", "right_gripper"]);
    assert_eq!(snapshot.gripper_openings, [0.5, 0.5]);
    Ok(())
}

/// The same name tables, answered on demand with the robot reporting
/// not-ready and every follower silent: the service is the source a consumer
/// reads a robot's limbs from, and it carries the joint counts that size the
/// snapshot's arrays.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn limb_names_are_answered_before_the_robot_is_ready() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::limb_state::get_limb_names;

    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(false)),
    );

    let names = get_limb_names::poll(&harness, DEADLINE).await?;

    assert_eq!(names.arm_names, ["left_arm", "right_arm"]);
    assert_eq!(names.joints_per_arm, [7, 7]);
    assert_eq!(names.gripper_names, ["left_gripper", "right_gripper"]);
    harness.shutdown().await
}

/// A goal naming no limb of this robot is refused at admission with
/// `rejected` and the name table quoted, for the arm and gripper moves
/// alike.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn goals_for_unknown_limb_names_are_refused() -> peppygen::Result<()> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);

    // Wait for streaming so the refusal below is the name check, not the
    // seed gate's blanket refusal.
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;

    let goal = move_arm_joints::send_goal(
        &harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "torso".to_string(),
            joint_positions: left_home(),
            duration_s: 1.0,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        goal.refusal.expect("a goal for \"torso\" must be refused"),
        move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::Rejected,
            r#"arm_name names "torso", no arm of this robot: its arms are "left_arm" and "right_arm""#
        )
    );

    // A gripper goal addressed with an ARM name is a mixup, not a gripper.
    let goal = move_gripper::send_goal(
        &harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_arm".to_string(),
            opening: 0.5,
            max_effort: None,
            settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        goal.refusal
            .expect("a gripper goal for \"left_arm\" must be refused"),
        move_gripper::Failure::new(
            move_gripper::FailureKind::Rejected,
            r#"gripper_name names "left_arm", no gripper of this robot: its grippers are "left_gripper" and "right_gripper""#
        )
    );
    Ok(())
}

/// robot_stop's stop, the robot stop the robot's MCP endpoint calls,
/// ends the moves in flight, whoever started them: an arm move and a gripper
/// move both end cancelled, for a reason that names the stop and the reason
/// of its request, the answer names both limbs in ascending byte order, a
/// stop with nothing moving names none, and a goal that arrives after the
/// stop runs to its end. Each stop, the one with nothing moving included, is
/// announced on `stops` with its reason and the instance that sent it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_ends_every_move_in_flight_and_a_later_goal_runs() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let (mut harness, LeftFollowers { arm, gripper }) = start_with_left_followers(0.0).await?;

    // Nothing moves: the stop stops nothing, and is announced all the same.
    let idle = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("nothing to stop".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert!(idle.stopped.is_empty(), "{:?}", idle.stopped);
    assert_announced(&mut harness, "nothing to stop").await?;

    // A long arm move and a gripper move whose jaws lag: both are in flight
    // when the stop arrives. The stop is gated on the jaws having moved,
    // so it ends moves that run, not ones that wait to be admitted.
    let target = [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0];
    let arm_goal = move_arm_joints::send_goal(
        &harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: target,
            duration_s: 30.0,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(arm_goal.accepted, "goal refused: {:?}", arm_goal.refusal);
    let gripper_goal = move_gripper::send_goal(
        &harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: None,
            settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(
        gripper_goal.accepted,
        "goal refused: {:?}",
        gripper_goal.refusal
    );
    let mut moving = gripper.jaws.clone();
    tokio::time::timeout(
        DEADLINE,
        moving.wait_for(|opening| (opening - 0.5).abs() > 0.05),
    )
    .await
    .expect("the jaws never started moving")
    .expect("follower watch open");

    let answer = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert_eq!(answer.stopped, ["left_arm", "left_gripper"]);
    assert_announced(&mut harness, "the operator asked").await?;

    match arm_goal.get_result(DEADLINE).await?.outcome {
        move_arm_joints::ResultOutcome::Cancelled { reason, .. } => {
            assert_eq!(reason, "stopped: the operator asked");
        }
        other => panic!("the stopped arm move did not end cancelled: {other:?}"),
    }
    match gripper_goal.get_result(DEADLINE).await?.outcome {
        move_gripper::ResultOutcome::Cancelled { reason, data } => {
            assert_eq!(reason, "stopped: the operator asked");
            assert!(!data.settled, "a stopped gripper move did not settle");
        }
        other => panic!("the stopped gripper move did not end cancelled: {other:?}"),
    }
    // The arm holds short of the target it was on its way to.
    let held = *arm.borrow();
    assert!(
        (held[1] - target[1]).abs() > 0.1,
        "the arm went on to the target after the stop: {held:?}"
    );

    // The stop does not latch: a goal that arrives after it runs to its end.
    complete_left_arm_joint_move(&harness, target, 1.0).await?;

    harness.shutdown().await
}

/// A stop request that gives no reason, and one whose reason is empty, both
/// run: each ends the arm move in flight with the reason `stopped`, and each
/// is announced on `stops` with an empty reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_with_no_reason_or_an_empty_one_runs_and_is_announced_with_an_empty_reason()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let (mut harness, LeftFollowers { arm, .. }) = start_with_left_followers(0.0).await?;
    for reason in [None, Some(String::new())] {
        let mut moving = arm.clone();
        let stood = *moving.borrow();
        let arm_goal = move_arm_joints::send_goal(
            &harness,
            &move_arm_joints::GoalRequestData {
                arm_name: "left_arm".to_string(),
                joint_positions: [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0],
                duration_s: 30.0,
                settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
                settle_timeout_s: SETTLE_TIMEOUT_S,
                contact_gap_m: None,
            },
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        assert!(arm_goal.accepted, "goal refused: {:?}", arm_goal.refusal);
        tokio::time::timeout(
            DEADLINE,
            moving.wait_for(|q| distance_between(q, &stood) > 0.01),
        )
        .await
        .expect("the arm never started moving")
        .expect("follower watch open");
        let answer = stop::poll(
            &harness,
            &stop::RequestData {
                reason: reason.clone(),
            },
            DEADLINE,
        )
        .await?;
        assert_eq!(answer.stopped, ["left_arm"], "reason {reason:?}");
        assert_announced(&mut harness, "").await?;
        match arm_goal.get_result(DEADLINE).await?.outcome {
            move_arm_joints::ResultOutcome::Cancelled { reason: cancel, .. } => {
                assert_eq!(cancel, "stopped", "reason {reason:?}");
            }
            other => panic!("the stopped arm move did not end cancelled: {other:?}"),
        }
    }
    harness.shutdown().await
}

/// The next announcement on robot_stop's `stops`: the stop of `reason`,
/// sent by the instance of the harness.
async fn assert_announced(harness: &mut Harness, reason: &str) -> peppygen::Result<()> {
    let announced = tokio::time::timeout(DEADLINE, harness.emitted.robot_stop_stops.next())
        .await
        .expect("the stop was not announced")?
        .expect("stops subscription open");
    assert_eq!(announced.reason, reason);
    assert_eq!(
        announced.sender_core_node,
        peppygen::fixtures::harness::FIXTURE_CORE_NODE
    );
    assert_eq!(
        announced.sender_instance,
        peppygen::fixtures::harness::FIXTURE_INSTANCE_ID
    );
    Ok(())
}

/// robot.stop opens no gripper. Here a settled move closed a gripper to
/// 0.1. A stop names no gripper. Through a later arm move, the last opening
/// that the gripper got is still 0.1, where its jaws stay.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_leaves_a_settled_gripper_closed() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let (harness, LeftFollowers { gripper, .. }) = start_with_left_followers(0.0).await?;

    let data = complete_left_gripper_move(&harness, 0.1, None).await?;
    assert!(data.settled, "{data:?}");
    assert_eq!(*gripper.jaws.borrow(), 0.1);

    let before_stop = gripper.received_count();
    let answer = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert!(
        !answer.stopped.iter().any(|limb| limb == "left_gripper"),
        "{:?}",
        answer.stopped
    );

    complete_left_arm_joint_move(&harness, [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0], 1.0).await?;
    for setpoint in gripper.received_since(before_stop) {
        assert_eq!(setpoint.opening, 0.1, "the gripper got a new opening");
    }
    assert_eq!(gripper.last_received().map(|s| s.opening), Some(0.1));
    assert_eq!(*gripper.jaws.borrow(), 0.1, "the jaws stay closed");
    harness.shutdown().await
}

// --- robot_stop's fleet hold ------------------------------------------------

/// The client that halts the stack in these tests.
const HALTED_BY: &str = "mcp_inst";

/// Why the node holds the robot while [`HALTED_BY`] halted the stack.
const HALT_REASON: &str = "the stack is halted by mcp_inst until peppy stack clear-halt";

/// The left arm at Home with its elbow at `elbow`.
fn left_elbow_at(elbow: f64) -> [f64; 7] {
    let mut bent = left_home();
    bent[3] = elbow;
    bent
}

/// Where the left arm's moves in these tests go: its elbow bent to 0.4 rad.
fn left_elbow_bent() -> [f64; 7] {
    left_elbow_at(0.4)
}

/// A plan check of the left arm, which moves nothing: a probe of whether the
/// node takes a move now.
fn probe() -> check_arm_move::RequestData {
    check_arm_move::RequestData {
        arm_name: "left_arm".to_string(),
        target: robot_frame_target!(CheckArmMoveTarget, [0.3, 0.2, 0.3], None),
        duration_s: 0.0,
    }
}

/// Probe the node ([`probe`]) until it gives an error reply of `kind`, the
/// node holding the robot, and give the reply.
async fn await_hold(
    harness: &Harness,
    kind: check_arm_move::FailureKind,
) -> check_arm_move::Failure {
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        let answer = check_arm_move::poll(harness, &probe(), DEADLINE).await;
        if let Some(reply) = answer.as_ref().err().and_then(check_arm_move::Failure::of)
            && reply.kind == kind
        {
            return reply;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the node never held the robot with {kind:?}: {answer:?}"
        );
    }
}

/// Probe the node ([`probe`]) until it answers: it takes moves again.
async fn await_no_hold(harness: &Harness) {
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        let answer = check_arm_move::poll(harness, &probe(), DEADLINE).await;
        if answer.is_ok() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the node never took a move again: {answer:?}"
        );
    }
}

/// Send a `move_arm_joints` goal that takes the left arm to `target` over
/// `duration_s`, and give the node's answer to it.
async fn send_left_arm_move(
    harness: &Harness,
    target: [f64; 7],
    duration_s: f64,
) -> peppygen::Result<move_arm_joints::GoalHandle> {
    move_arm_joints::send_goal(
        harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: target,
            duration_s,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await
}

/// Start a 30 s move of the left arm to [`left_elbow_bent`], and wait until
/// the arm has moved: a planned move in flight.
async fn start_long_left_arm_move(
    harness: &Harness,
    arm: &ArmFollower,
) -> peppygen::Result<move_arm_joints::GoalHandle> {
    let goal = send_left_arm_move(harness, left_elbow_bent(), 30.0).await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let mut followed = arm.followed.clone();
    tokio::time::timeout(
        DEADLINE,
        followed.wait_for(|q| q[3] - left_home()[3] > 0.01),
    )
    .await
    .expect("the arm never started moving")
    .expect("the follower runs");
    Ok(goal)
}

/// The reason a goal of `move_arm_joints` ended cancelled for.
async fn cancel_reason(goal: move_arm_joints::GoalHandle) -> peppygen::Result<String> {
    match goal.get_result(DEADLINE).await?.outcome {
        move_arm_joints::ResultOutcome::Cancelled { reason, .. } => Ok(reason),
        other => panic!("the move did not end cancelled: {other:?}"),
    }
}

/// Stream the left arm's leader command at the latest joints `target`
/// holds, every [`STATE_PUMP_PERIOD`], as a leader arm does, until the
/// returned sender fires or drops.
fn stream_left_arm(
    leader: LeftArmLeader,
    target: watch::Receiver<[f64; 7]>,
) -> oneshot::Sender<()> {
    let (let_go, mut released) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(STATE_PUMP_PERIOD);
        loop {
            tokio::select! {
                _ = &mut released => return,
                _ = ticker.tick() => {
                    let command = leader_command(*target.borrow());
                    if leader.setpoints.publish(&command).await.is_err() {
                        return;
                    }
                }
            }
        }
    });
    let_go
}

/// Stream the left gripper's leader command to `opening`, every
/// [`STATE_PUMP_PERIOD`], until the returned sender fires or drops.
fn stream_left_gripper(leader: LeftGripperLeader, opening: f64) -> oneshot::Sender<()> {
    use peppygen::consumed_topics::leader_left_gripper::gripper_setpoints::Message;
    let (let_go, mut released) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(STATE_PUMP_PERIOD);
        loop {
            tokio::select! {
                _ = &mut released => return,
                _ = ticker.tick() => {
                    let command = Message {
                        timestamp: SystemTime::now(),
                        opening,
                        max_effort: 0.0,
                    };
                    if leader.setpoints.publish(&command).await.is_err() {
                        return;
                    }
                }
            }
        }
    });
    let_go
}

/// A halt ends the planned move in flight, cancelled for a reason that
/// names the halt and who made it, and holds the arm where it stands: here
/// an object holds the arm partway while the move's command goes on, and
/// the command comes back onto the joints the arm measures.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_halt_ends_a_planned_move_and_holds_the_arm_where_it_stands() -> peppygen::Result<()> {
    let (harness, rig) = start_left_rig(0.0).await?;
    let before = rig.arm.received().await.len();
    let goal = start_long_left_arm_move(&harness, &rig.arm).await?;
    let stood = rig.arm.brake().await;
    let mut commanded = rig.arm.commanded.clone();
    tokio::time::timeout(DEADLINE, commanded.wait_for(|q| *q != stood))
        .await
        .expect("the move's command never went on past the held arm")
        .expect("the follower runs");

    rig.fleet.halt(HALTED_BY);
    assert_eq!(cancel_reason(goal).await?, HALT_REASON);
    rig.arm.held_again_at(stood, before).await;
    harness.shutdown().await
}

/// While the stack is halted, each move of limb_motion and postures is
/// refused with `halted`, and the plan check gives an error reply of that
/// kind, each naming who halted the stack.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_move_and_the_plan_check_are_refused_halted_while_the_stack_is_halted()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (harness, rig) = start_left_rig(0.0).await?;
    rig.fleet.halt(HALTED_BY);
    let reply = await_hold(&harness, check_arm_move::FailureKind::Halted).await;
    assert_eq!(reply.message, HALT_REASON);

    let goal = send_left_arm_move(&harness, left_elbow_bent(), 1.0).await?;
    assert_eq!(
        goal.refusal,
        Some(move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::Halted,
            HALT_REASON
        ))
    );
    let goal = move_arm::send_goal(
        &harness,
        &move_arm::GoalRequestData {
            arm_name: "left_arm".to_string(),
            target: robot_frame_target!(MoveArmTarget, [0.3, 0.2, 0.3], None),
            duration_s: 0.0,
            settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
            settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        goal.refusal,
        Some(move_arm::Failure::new(
            move_arm::FailureKind::Halted,
            HALT_REASON
        ))
    );
    let goal = send_path_goal(&harness, &left_joint_path(&[left_elbow_bent()], 1.0)).await?;
    assert_eq!(
        goal.refusal,
        Some(execute_joint_path::Failure::new(
            execute_joint_path::FailureKind::Halted,
            HALT_REASON
        ))
    );
    let goal = move_gripper::send_goal(
        &harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: None,
            settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        goal.refusal,
        Some(move_gripper::Failure::new(
            move_gripper::FailureKind::Halted,
            HALT_REASON
        ))
    );
    assert_posture_refused!(harness, move_to_ready, 1.0, Halted, HALT_REASON);
    assert_posture_refused!(harness, move_to_home, 1.0, Halted, HALT_REASON);
    harness.shutdown().await
}

/// An arm that settled on a goal's target keeps that command through a halt:
/// no leader streams it, so the start of the hold leaves it as the end of
/// its move did. Here the arm stands a little off each setpoint, as a servo
/// held against gravity does, and the node keeps commanding the target, not
/// where the arm stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arm_settled_on_a_target_keeps_that_command_through_a_halt() -> peppygen::Result<()> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    let mut sagging = NO_STANDING_ERROR;
    sagging[3] = 0.02;
    let rig = left_rig_of(&harness, mocks, 0.0, sagging).await?;
    let target = left_elbow_bent();
    complete_left_arm_joint_move(&harness, target, 1.0).await?;

    rig.fleet.halt(HALTED_BY);
    await_hold(&harness, check_arm_move::FailureKind::Halted).await;
    let held_from = rig.arm.received().await.len();
    rig.arm.received_up_to(held_from + 25).await;
    for setpoint in &rig.arm.received().await[held_from..] {
        assert_eq!(
            *setpoint, target,
            "the halt moved the settled arm's command"
        );
    }
    harness.shutdown().await
}

/// A halt holds an arm that a leader streams where it stands, and the node
/// follows none of the leader's commands while the stack is halted: here an
/// object holds the arm partway while the leader's command goes on, and a
/// goal is refused with `halted` ahead of `leader_streaming`. At the clear
/// the arm follows the leader again at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_halt_holds_a_streamed_arm_where_it_stands_and_the_clear_follows_the_leader_again()
-> peppygen::Result<()> {
    let (harness, rig) = start_left_rig(0.0).await?;
    let LeftRig {
        arm,
        arm_leader,
        fleet,
        ..
    } = rig;
    let (target, toward) = watch::channel(left_elbow_bent());
    let _streaming = stream_left_arm(arm_leader, toward);
    let mut followed = arm.followed.clone();
    tokio::time::timeout(
        DEADLINE,
        followed.wait_for(|q| q[3] - left_home()[3] > 0.01),
    )
    .await
    .expect("the arm never followed its leader")
    .expect("the follower runs");
    let before = arm.received().await.len();
    let stood = arm.brake().await;
    let mut commanded = arm.commanded.clone();
    tokio::time::timeout(DEADLINE, commanded.wait_for(|q| *q != stood))
        .await
        .expect("the leader's command never went on past the held arm")
        .expect("the follower runs");

    fleet.halt(HALTED_BY);
    arm.held_again_at(stood, before).await;

    // The leader streams farther through the halt: the arm holds.
    target.send_replace(left_elbow_at(0.8));
    let held_from = arm.received().await.len();
    arm.received_up_to(held_from + 25).await;
    for setpoint in &arm.received().await[held_from..] {
        assert_eq!(
            *setpoint, stood,
            "the node followed the leader through the halt"
        );
    }
    let goal = send_left_arm_move(&harness, left_elbow_bent(), 1.0).await?;
    assert_eq!(
        goal.refusal.map(|refusal| refusal.kind),
        Some(move_arm_joints::FailureKind::Halted)
    );

    fleet.clear_halt();
    tokio::time::timeout(DEADLINE, commanded.wait_for(|q| q[3] > stood[3] + 0.05))
        .await
        .expect("the arm never followed its leader after the clear")
        .expect("the follower runs");
    harness.shutdown().await
}

/// A goal sent after a clear of the halt that the node's follow has not
/// given yet goes through: the node asks the daemon, which reads the stack
/// clear, and the goal runs to its end, the clear that the follow gives
/// later ending nothing. So does a goal sent while another client, a lease
/// holder, holds the robot's lease after the clear, for which the daemon
/// answers the node, which holds no lease, with `leased`. The node asks on
/// the robot of its own instance.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_goal_after_a_clear_the_node_has_not_heard_runs_to_its_end() -> peppygen::Result<()> {
    let (harness, rig) = start_left_rig(0.0).await?;
    let leases = [None, Some(("director_inst", "run 7"))];
    for (lease, target) in leases.into_iter().zip([left_elbow_bent(), left_home()]) {
        rig.fleet.halt(HALTED_BY);
        await_hold(&harness, check_arm_move::FailureKind::Halted).await;
        rig.fleet.hold_feed();
        rig.fleet.clear_halt();
        if let Some((holder, name)) = lease {
            rig.fleet.start_lease(holder, name);
        }
        let goal = send_left_arm_move(&harness, target, 1.0).await?;
        assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
        rig.fleet.release_feed();
        match goal.get_result(DEADLINE).await?.outcome {
            move_arm_joints::ResultOutcome::Completed(_) => {}
            other => panic!("the goal after the clear did not run to its end: {other:?}"),
        }
    }
    let asked = rig.fleet.asked();
    assert!(!asked.is_empty(), "the node asks before it admits");
    for ask in asked {
        assert_eq!(ask, MoveAsk::Called(harness.instance_id().to_owned()));
    }
    harness.shutdown().await
}

/// A move check that the daemon does not answer keeps the halt: a goal sent
/// after a clear that the node's follow has not given yet is refused with
/// `halted`. Once the follow gives the clear, the node takes moves again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_halt_holds_while_the_daemon_gives_no_answer_to_a_move_check() -> peppygen::Result<()> {
    let (harness, mocks, _fault, fleet_mock) = helpers::start_unserved(vacant(params())).await?;
    control_core::serve_fleet_changes!(fleet_mock.changes, &mocks.fleet);
    let _unanswered = fleet_mock.check_move;
    answer_robot_identity(&mocks, MODEL).await?;
    let rig = left_rig_of(&harness, mocks, 0.0, NO_STANDING_ERROR).await?;
    rig.fleet.halt(HALTED_BY);
    await_hold(&harness, check_arm_move::FailureKind::Halted).await;
    rig.fleet.hold_feed();
    rig.fleet.clear_halt();

    let goal = send_left_arm_move(&harness, left_elbow_bent(), 1.0).await?;
    assert_eq!(
        goal.refusal,
        Some(move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::Halted,
            HALT_REASON
        ))
    );
    rig.fleet.release_feed();
    await_no_hold(&harness).await;
    complete_left_arm_joint_move(&harness, left_elbow_bent(), 1.0).await?;
    harness.shutdown().await
}

/// The node's setup returns while the fleet is silent, and once the fleet
/// answers, the node subscribes to its leaders and streams: it serves from
/// its first listing, which the startup gate waits for
/// (`control_core::halt::serve_once_listed`, whose unit tests prove that
/// nothing starts before it).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn setup_returns_while_the_fleet_is_silent_and_the_node_serves_from_its_first_listing()
-> peppygen::Result<()> {
    let (harness, mocks, _fault, fleet_mock) = helpers::start_unserved(vacant(params())).await?;
    mocks.fleet.silence();
    control_core::serve_fleet_changes!(fleet_mock.changes, &mocks.fleet);
    control_core::serve_fleet_check_move!(fleet_mock.check_move, &mocks.fleet);
    answer_robot_identity(&mocks, MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    helpers::await_setup_return(&harness).await;
    tokio::time::timeout(DEADLINE, mocks.fleet.followed(1))
        .await
        .expect("the node never followed the fleet");

    mocks.fleet.answer_again();
    arm.first_setpoint().await;
    let leader = link_leader!(harness, leader_left_arm::joint_setpoints);
    let command = leader_command(left_home());
    leader.setpoints.publish(&command).await?;
    harness.shutdown().await
}

/// A follow of the fleet that ends holds the robot: the move in flight ends
/// cancelled for the missing listing, and while the fleet stays silent each
/// goal is refused with `resource_unavailable`. The listing of the node's
/// next follow ends the hold: the node takes moves again, and the changes
/// after that listing count, a halt among them.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_follow_holds_the_robot_until_the_listing_of_the_next_follow() -> peppygen::Result<()>
{
    let (harness, rig) = start_left_rig(0.0).await?;
    let goal = start_long_left_arm_move(&harness, &rig.arm).await?;
    rig.fleet.silence();
    rig.fleet.lose_follow();
    assert_eq!(cancel_reason(goal).await?, NO_LISTING_REASON);

    let goal = send_left_arm_move(&harness, left_home(), 1.0).await?;
    assert_eq!(
        goal.refusal,
        Some(move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::ResourceUnavailable,
            NO_LISTING_REASON
        ))
    );
    let reply = await_hold(&harness, check_arm_move::FailureKind::ResourceUnavailable).await;
    assert_eq!(reply.message, NO_LISTING_REASON);

    rig.fleet.answer_again();
    await_no_hold(&harness).await;
    complete_left_arm_joint_move(&harness, left_home(), 1.0).await?;
    rig.fleet.halt(HALTED_BY);
    let reply = await_hold(&harness, check_arm_move::FailureKind::Halted).await;
    assert_eq!(reply.message, HALT_REASON);
    harness.shutdown().await
}

/// A gripper keeps its commanded opening through a halt: jaws that closed
/// on an object keep their grip, as the gripper gets no new opening while
/// its leader streams an open gripper. At the clear it follows the leader.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gripper_keeps_its_commanded_opening_through_a_halt() -> peppygen::Result<()> {
    let (harness, rig) = start_left_rig(0.3).await?;
    complete_left_gripper_move(&harness, 0.1, None).await?;
    assert_eq!(*rig.gripper.jaws.borrow(), 0.3, "an object stops the jaws");

    let before = rig.gripper.received_count();
    rig.fleet.halt(HALTED_BY);
    await_hold(&harness, check_arm_move::FailureKind::Halted).await;
    let _streaming = stream_left_gripper(rig.gripper_leader, 0.9);
    let ticks = rig.arm.received().await.len();
    rig.arm.received_up_to(ticks + 25).await;
    for setpoint in rig.gripper.received_since(before) {
        assert_eq!(setpoint.opening, 0.1, "the gripper got a new opening");
    }
    assert_eq!(rig.gripper.last_received().map(|s| s.opening), Some(0.1));
    assert_eq!(*rig.gripper.jaws.borrow(), 0.3, "the jaws keep their grip");

    rig.fleet.clear_halt();
    let mut commanded = rig.gripper.commanded.clone();
    tokio::time::timeout(DEADLINE, commanded.wait_for(|opening| *opening > 0.5))
        .await
        .expect("the gripper never followed its leader after the clear")
        .expect("the follower runs");
    harness.shutdown().await
}

/// A posture result gives arm_names and, in that order, the grasp pose of
/// each arm measured when the goal completes. limb_state gives the same
/// pose for the same joints. Here both arms follow their setpoints, so each
/// posture completes once both arms stand at it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_posture_result_reports_each_arms_measured_grasp_point() -> peppygen::Result<()> {
    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let _left = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    let _right = spawn_right_arm_follower(
        mocks.deps.right_arm.joint_states,
        mocks.deps.right_arm.joint_setpoints,
    );
    pump_gripper_half_open!(
        mocks.deps.left_gripper.gripper_states,
        peppygen::consumed_topics::left_gripper::gripper_states
    );
    pump_gripper_half_open!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states
    );
    next_snapshot(&mut harness).await?;

    let ready = complete_posture!(harness, move_to_ready, 0.0);
    let at_ready = snapshot_with_both_arms_at(&mut harness, states::READY).await?;
    let home = complete_posture!(harness, move_to_home, 0.0);
    let at_home = snapshot_with_both_arms_at(&mut harness, states::HOME).await?;
    for (result, snapshot) in [(ready, at_ready), (home, at_home)] {
        assert_eq!(result.frame, robot_frame());
        assert_ne!(
            result.timestamp,
            SystemTime::UNIX_EPOCH,
            "a measured pose has a time"
        );
        assert_eq!(result.arm_names, ["left_arm", "right_arm"]);
        assert_grasp_points_close(
            &result.grasp_points,
            &grasp_points_of(&snapshot),
            ON_THE_LAST_STEP_M,
        );
    }
    harness.shutdown().await
}

/// A posture that an arm does not reach fails with `timeout`, its message
/// led by the name of that arm and naming the joint and how far it stands,
/// no sooner than 2 s after the planned end. Here the right arm stands still
/// at HOME, as an arm that a bench in front of the robot stops does: the
/// robot does not see the bench. move_to_home, where both arms already
/// stand, completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_posture_an_arm_stops_short_of_fails_with_timeout() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::postures::move_to_ready;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let _left = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    next_snapshot(&mut harness).await?;

    let goal = send_posture_goal!(harness, move_to_ready, 0.0);
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let failure = match goal.get_result(DEADLINE).await?.outcome {
        move_to_ready::ResultOutcome::Failed(failure) => failure,
        other => panic!("a right arm held at HOME cannot reach Ready: {other:?}"),
    };
    assert_eq!(failure.kind, move_to_ready::FailureKind::Timeout);
    assert!(
        failure.message.starts_with("right_arm: still ")
            && failure.message.contains(" rad from the target at joint "),
        "the failure names the arm and its joint: {}",
        failure.message
    );
    assert!(
        seconds_after_planned_end(&failure.message) >= 2.0,
        "the failure came no sooner than the posture's settle timeout: {}",
        failure.message
    );
    complete_posture!(harness, move_to_home, 0.0);
    harness.shutdown().await
}

/// Before the arms report their first state, a posture goal is refused at
/// admission with `resource_unavailable`, in the words every arm goal gets
/// then.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_posture_goal_before_the_first_measurement_is_refused() -> peppygen::Result<()> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    // No follower reports, so the coordinator waits for the first states.
    let refusal = "no fresh follower state to anchor the move from";
    assert_posture_refused!(harness, move_to_ready, 1.0, ResourceUnavailable, refusal);
    assert_posture_refused!(harness, move_to_home, 1.0, ResourceUnavailable, refusal);
    harness.shutdown().await
}

/// A posture goal whose duration is above the robot's limit is refused at
/// admission with `rejected`, for both postures.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_posture_goal_above_the_duration_ceiling_is_refused() -> peppygen::Result<()> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;

    let ceiling = "duration_s must be a number of seconds from 0 to 60, got 61";
    assert_posture_refused!(harness, move_to_ready, 61.0, Rejected, ceiling);
    assert_posture_refused!(harness, move_to_home, 61.0, Rejected, ceiling);
    harness.shutdown().await
}

/// After robot.stop, a posture result gives where each arm stopped:
/// - the left arm, played by a follower that the test brakes on its way to
///   Ready;
/// - the right arm, which stands at HOME.
///
/// The test waits until the robot measures the braked left arm before the
/// stop. Thus each arm rests where the robot measured it. The goal ends
/// cancelled for the stop's reason, with the poses that limb_state gives
/// for those joints.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stopped_posture_reports_where_the_arms_stopped() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::postures::move_to_ready;
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let left = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    next_snapshot(&mut harness).await?;

    let goal = send_posture_goal!(harness, move_to_ready, 30.0);
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let mut moving = left.followed.clone();
    tokio::time::timeout(
        DEADLINE,
        moving.wait_for(|q| {
            q.iter()
                .zip(left_home())
                .any(|(q, home)| (q - home).abs() > 0.01)
        }),
    )
    .await
    .expect("the left arm never started moving")
    .expect("follower watch open");

    // The arm stops where it stands; the stop comes once the robot measures
    // it there.
    let stopped_at = left.brake().await;
    let snapshot = snapshot_measuring(&mut harness, &stopped_at).await?;
    let answer = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert_eq!(answer.stopped, ["left_arm", "right_arm"]);

    let data = match goal.get_result(DEADLINE).await?.outcome {
        move_to_ready::ResultOutcome::Cancelled { reason, data } => {
            assert_eq!(reason, "stopped: the operator asked");
            data
        }
        other => panic!("the stopped posture did not end cancelled: {other:?}"),
    };
    assert_eq!(data.frame, robot_frame());
    assert_eq!(data.arm_names, ["left_arm", "right_arm"]);
    let reported: Vec<_> = data
        .grasp_points
        .iter()
        .map(|point| (point.position, point.orientation))
        .collect();
    assert_grasp_points_close(&reported, &grasp_points_of(&snapshot), 1e-9);
    harness.shutdown().await
}

/// Every limb of a node that [`start_with_every_follower`] started: both
/// arms follow their setpoints, and the jaws of both grippers lag theirs.
struct EveryFollower {
    left_arm: ArmFollower,
    right_arm: ArmFollower,
    left_gripper: GripperFollower,
    right_gripper: GripperFollower,
}

impl EveryFollower {
    fn grippers(&self) -> [(&'static str, &GripperFollower); 2] {
        [
            ("left_gripper", &self.left_gripper),
            ("right_gripper", &self.right_gripper),
        ]
    }

    fn arms(&self) -> [&ArmFollower; 2] {
        [&self.left_arm, &self.right_arm]
    }
}

/// Start the node with `parameters` on a robot of `model` that is ready, and
/// wait until it has seeded every limb. Both arms are perfect followers. The jaws of each
/// gripper cover `gripper_step` per [`STATE_PUMP_PERIOD`], and an object
/// stops the left jaws at `left_object_at`.
async fn start_with_every_follower(
    parameters: peppygen::Parameters,
    model: &str,
    gripper_step: f64,
    left_object_at: f64,
) -> peppygen::Result<(Harness, EveryFollower)> {
    let (mut harness, mocks) = start_ready_vacant(parameters, model).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let followers = EveryFollower {
        left_arm: spawn_left_arm_follower(
            mocks.deps.left_arm.joint_states,
            mocks.deps.left_arm.joint_setpoints,
        ),
        right_arm: spawn_right_arm_follower(
            mocks.deps.right_arm.joint_states,
            mocks.deps.right_arm.joint_setpoints,
        ),
        left_gripper: spawn_left_gripper_follower_at(
            mocks.deps.left_gripper.gripper_states,
            mocks.deps.left_gripper.gripper_setpoints,
            gripper_step,
            left_object_at,
        ),
        right_gripper: spawn_right_gripper_follower_at(
            mocks.deps.right_gripper.gripper_states,
            mocks.deps.right_gripper.gripper_setpoints,
            gripper_step,
        ),
    };
    next_snapshot(&mut harness).await?;
    Ok((harness, followers))
}

/// move_to_ready sends no command to the grippers. A gripper that a
/// move_gripper left at 0.2 stays there through move_to_ready. It gets no
/// opening other than that one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_ready_sends_the_grippers_no_command() -> peppygen::Result<()> {
    let (harness, followers) =
        start_with_every_follower(params(), MODEL, LAGGING_GRIPPER_STEP, 0.0).await?;
    let gripper = &followers.left_gripper;

    let data = complete_left_gripper_move(&harness, 0.2, None).await?;
    assert!(data.settled, "{data:?}");
    assert_eq!(*gripper.jaws.borrow(), 0.2);
    let after_move = gripper.received_count();
    let right_before = followers.right_gripper.received_count();

    complete_posture!(harness, move_to_ready, 1.0);
    assert_eq!(*gripper.jaws.borrow(), 0.2, "move_to_ready moved the jaws");
    for setpoint in gripper.received_since(after_move) {
        assert_eq!(setpoint.opening, 0.2, "move_to_ready commanded the gripper");
    }
    assert_eq!(
        followers.right_gripper.received_since(right_before),
        [],
        "move_to_ready commanded a gripper that no move commanded"
    );
    harness.shutdown().await
}

/// From Ready with both grippers fully open, move_to_home closes both
/// grippers, then brings both arms to Home, on a robot of `model`: its result
/// gives both arms where they stand at Home, and the jaws of both grippers are
/// closed.
async fn home_closes_fully_open_grippers(model: &str) -> peppygen::Result<()> {
    let (mut harness, followers) =
        start_with_every_follower(params(), model, PROMPT_GRIPPER_STEP, 0.0).await?;

    complete_posture!(harness, move_to_ready, 0.0);
    for (gripper_name, gripper) in followers.grippers() {
        let opened = complete_gripper_move_within(
            &harness,
            gripper_name,
            1.0,
            None,
            GRIPPER_SETTLE_TIMEOUT_S,
        )
        .await?;
        assert!(opened.settled, "{gripper_name}: {opened:?}");
        assert_eq!(*gripper.jaws.borrow(), 1.0, "{gripper_name} is not open");
    }

    let home = complete_posture!(harness, move_to_home, 0.0);
    let at_home = snapshot_with_both_arms_at(&mut harness, states::HOME).await?;
    assert_eq!(home.arm_names, ["left_arm", "right_arm"]);
    let positions = |points: &[([f64; 3], [f64; 4])]| -> Vec<f64> {
        points.iter().flat_map(|(position, _)| *position).collect()
    };
    assert_all_close(
        "positions",
        &positions(&home.grasp_points),
        &positions(&grasp_points_of(&at_home)),
        ON_THE_LAST_STEP_M,
    );
    for (_, gripper) in followers.grippers() {
        gripper.jaws_at(0.0).await;
    }
    harness.shutdown().await
}

/// See [`home_closes_fully_open_grippers`], on an openarm_v1.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_home_closes_fully_open_grippers_and_the_arms_stand_at_left_home()
-> peppygen::Result<()> {
    home_closes_fully_open_grippers(MODEL).await
}

/// See [`home_closes_fully_open_grippers`], on an openarm_v2.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_home_closes_fully_open_grippers_on_an_openarm_v2() -> peppygen::Result<()> {
    home_closes_fully_open_grippers(V2).await
}

/// A gripper that holds an item closes on it, and the arms go home with it,
/// on a robot of `model`. Here a grasp under an effort cap of
/// 0.4 holds an object that stops the left jaws at 0.3:
/// - move_to_home completes with both arms at Home;
/// - the left jaws stand on the object, and the last setpoint that the
///   gripper got is closed under the cap of the grasp, so it keeps squeezing
///   the object as the grasp did;
/// - every setpoint of the close of the left gripper carries that cap.
async fn home_closes_on_an_item(model: &str) -> peppygen::Result<()> {
    const GRASP_EFFORT: f64 = 0.4;
    const OBJECT_AT: f64 = 0.3;
    let (mut harness, followers) =
        start_with_every_follower(params(), model, PROMPT_GRIPPER_STEP, OBJECT_AT).await?;
    let held = &followers.left_gripper;

    complete_posture!(harness, move_to_ready, 0.0);
    let grasp = complete_gripper_move_within(
        &harness,
        "left_gripper",
        0.0,
        Some(GRASP_EFFORT),
        GRIPPER_SETTLE_TIMEOUT_S,
    )
    .await?;
    assert!(grasp.settled, "{grasp:?}");
    assert_eq!(grasp.final_opening, OBJECT_AT);
    let after_grasp = held.received_count();

    complete_posture!(harness, move_to_home, 0.0);
    snapshot_with_both_arms_at(&mut harness, states::HOME).await?;
    followers.right_gripper.jaws_at(0.0).await;
    assert_eq!(*held.jaws.borrow(), OBJECT_AT);
    let close = held.received_since(after_grasp);
    assert!(!close.is_empty(), "the close sent the gripper no setpoint");
    for setpoint in &close {
        assert_eq!(setpoint.max_effort, GRASP_EFFORT, "{setpoint:?}");
    }
    assert_eq!(
        held.last_received(),
        Some(GripperSetpoint {
            opening: 0.0,
            max_effort: GRASP_EFFORT,
        })
    );
    harness.shutdown().await
}

/// See [`home_closes_on_an_item`], on an openarm_v1.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_home_closes_on_an_item_and_the_arms_go_home_with_it() -> peppygen::Result<()> {
    home_closes_on_an_item(MODEL).await
}

/// See [`home_closes_on_an_item`], on an openarm_v2.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_home_closes_on_an_item_on_an_openarm_v2() -> peppygen::Result<()> {
    home_closes_on_an_item(V2).await
}

/// move_to_home parks the arms of a robot whose gripper stopped reporting.
/// Here the right gripper goes silent, half open, with both arms at Ready:
/// - once the backbone refuses a move of that gripper for its missing
///   state, move_to_home completes with both arms at Home;
/// - the silent gripper gets no setpoint, and the left gripper is closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn move_to_home_parks_the_arms_of_a_robot_whose_gripper_stopped_reporting()
-> peppygen::Result<()> {
    let (harness, followers) =
        start_with_every_follower(params(), MODEL, PROMPT_GRIPPER_STEP, 0.0).await?;
    complete_posture!(harness, move_to_ready, 0.0);

    let silent = &followers.right_gripper;
    silent.stop_reporting();
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        let goal = move_gripper::send_goal(
            &harness,
            &move_gripper::GoalRequestData {
                gripper_name: "right_gripper".to_string(),
                opening: 0.5,
                max_effort: None,
                settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
            },
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        if let Some(refusal) = &goal.refusal {
            assert_eq!(
                refusal.message, "no fresh gripper state to anchor the move from",
                "{refusal:?}"
            );
            break;
        }
        goal.get_result(DEADLINE).await?;
        assert!(
            tokio::time::Instant::now() < deadline,
            "the backbone never missed the state of the silent gripper"
        );
    }
    let before_home = silent.received_count();

    let home = complete_posture!(harness, move_to_home, 0.0);
    assert_eq!(home.arm_names, ["left_arm", "right_arm"]);
    for (follower, arm_name) in followers.arms().into_iter().zip(ARM_NAMES) {
        let last = follower
            .received()
            .await
            .pop()
            .expect("the arm got a setpoint");
        assert_all_close(
            "the last arm setpoint",
            &last,
            &launched_posture(arm_name, states::HOME),
            1e-9,
        );
    }
    assert_eq!(
        silent.received_since(before_home),
        [],
        "the silent gripper got a setpoint"
    );
    followers.left_gripper.jaws_at(0.0).await;
    harness.shutdown().await
}

/// A stop during the close of a move_to_home ends the goal cancelled before
/// the arms move. Here both arms stand at Ready, and the backbone ramps a
/// gripper opening at 0.01 of the jaw travel per second, so each close
/// travels for 50 s from the half open jaws:
/// - the stop comes once both grippers got a setpoint that closes them, and
///   names both grippers, whose close it ended, and both arms, whose move it
///   ended before it started;
/// - the goal ends cancelled for the stop's reason;
/// - neither arm got a setpoint other than Ready.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_during_the_close_of_move_to_home_ends_it_before_the_arms_move()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::postures::move_to_home;
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let slow_grippers = peppygen::Parameters {
        max_gripper_rate_frac_s: 0.01,
        ..params()
    };
    let (harness, followers) =
        start_with_every_follower(slow_grippers, MODEL, LAGGING_GRIPPER_STEP, 0.0).await?;
    complete_posture!(harness, move_to_ready, 0.0);
    let at_ready = [
        followers.left_arm.received().await.len(),
        followers.right_arm.received().await.len(),
    ];

    let goal = send_posture_goal!(harness, move_to_home, 0.0);
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    for (_, gripper) in followers.grippers() {
        gripper.commanded_under(0.5).await;
    }
    let answer = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert_eq!(
        answer.stopped,
        ["left_arm", "left_gripper", "right_arm", "right_gripper"]
    );

    match goal.get_result(DEADLINE).await?.outcome {
        move_to_home::ResultOutcome::Cancelled { reason, data } => {
            assert_eq!(reason, "stopped: the operator asked");
            assert_eq!(data.arm_names, ["left_arm", "right_arm"]);
        }
        other => panic!("the stopped move_to_home did not end cancelled: {other:?}"),
    }
    for ((follower, arm_name), ready_count) in
        followers.arms().into_iter().zip(ARM_NAMES).zip(at_ready)
    {
        let ready = launched_posture(arm_name, states::READY);
        for setpoint in &follower.received().await[ready_count..] {
            assert_all_close("an arm setpoint after the stop", setpoint, &ready, 1e-9);
        }
    }
    harness.shutdown().await
}

/// The plan check answers whether a Cartesian goal has a plan and moves
/// nothing: a pose a little above the grasp point has one, with the time the
/// move would take; a pose two meters away has none, and a move_arm goal to
/// it fails with `unreachable` in the same words; an unknown arm gets an
/// error reply with `rejected`; and the arm mock observes no motion
/// throughout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_plan_check_answers_without_moving_the_arm() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let followed = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    )
    .followed;
    pump_right_arm_and_grippers!(mocks);

    // Where the left grasp point stands, from the robot's own snapshot.
    let snapshot = next_snapshot(&mut harness).await?;
    let (position, orientation) = grasp_point_of(&snapshot, 0);
    let check = |arm_name: &str, position: [f64; 3]| check_arm_move::RequestData {
        arm_name: arm_name.to_string(),
        target: robot_frame_target!(CheckArmMoveTarget, position, Some(orientation)),
        duration_s: 0.0,
    };

    let near = check("left_arm", [position[0], position[1], position[2] + 0.02]);
    let answer = check_arm_move::poll(&harness, &near, DEADLINE).await?;
    assert!(answer.reachable, "{}", answer.reason);
    assert!(answer.reason.is_empty(), "{}", answer.reason);
    assert!(answer.duration_s > 0.0, "{}", answer.duration_s);

    let far_position = [position[0] + 2.0, position[1], position[2]];
    let far = check("left_arm", far_position);
    let answer = check_arm_move::poll(&harness, &far, DEADLINE).await?;
    assert!(!answer.reachable);
    assert!(
        answer.reason.starts_with("goal pose not planned"),
        "{}",
        answer.reason
    );
    assert_eq!(answer.duration_s, 0.0);

    let goal = move_arm::send_goal(
        &harness,
        &move_arm::GoalRequestData {
            arm_name: "left_arm".to_string(),
            target: robot_frame_target!(MoveArmTarget, far_position, Some(orientation)),
            duration_s: 0.0,
            settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
            settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    match goal.get_result(DEADLINE).await?.outcome {
        move_arm::ResultOutcome::Failed(failure) => assert_eq!(
            failure,
            move_arm::Failure::new(move_arm::FailureKind::Unreachable, answer.reason)
        ),
        other => panic!("a move no plan reaches did not fail: {other:?}"),
    }

    let unknown = check("middle_arm", position);
    let reply = error_reply(
        check_arm_move::poll(&harness, &unknown, DEADLINE).await,
        check_arm_move::Failure::of,
    );
    assert_eq!(reply.kind, check_arm_move::FailureKind::Rejected);
    assert!(
        reply
            .message
            .starts_with("arm_name names \"middle_arm\", no arm of this robot"),
        "{}",
        reply.message
    );

    // Nothing moved: the follower still adopts HOME from every setpoint.
    let observed = *followed.borrow();
    for (joint, (observed, home)) in observed.iter().zip(left_home().iter()).enumerate() {
        assert!(
            (observed - home).abs() < 1e-9,
            "joint {joint} moved to {observed} during the checks"
        );
    }
    harness.shutdown().await
}

/// A goal with no orientation is a position alone: it completes there with the hand
/// at the turn it starts with.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_position_goal_completes_at_the_turn_the_hand_starts_with() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let _followed = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    )
    .followed;
    pump_right_arm_and_grippers!(mocks);

    let snapshot = next_snapshot(&mut harness).await?;
    let (start, orientation) = grasp_point_of(&snapshot, 0);
    let lifted = [start[0], start[1], start[2] + 0.02];
    let goal = move_arm::send_goal(
        &harness,
        &move_arm::GoalRequestData {
            arm_name: "left_arm".to_string(),
            target: robot_frame_target!(MoveArmTarget, lifted, None),
            duration_s: 0.0,
            settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
            settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let data = match goal.get_result(DEADLINE).await?.outcome {
        move_arm::ResultOutcome::Completed(data) => data,
        other => panic!("a position goal did not complete: {other:?}"),
    };
    assert_all_close(
        "final_pose position",
        &data.final_pose.position,
        &lifted,
        SETTLE_POSITION_TOLERANCE_M,
    );
    assert_all_close(
        "final_pose orientation",
        &data.final_pose.orientation,
        &orientation,
        SETTLE_ORIENTATION_TOLERANCE_RAD,
    );
    harness.shutdown().await
}

/// The next transforms message the node publishes under `timestamp`. The node
/// publishes one right after each limb_states snapshot, under its timestamp.
async fn transforms_at(
    harness: &mut Harness,
    timestamp: SystemTime,
) -> peppygen::Result<peppygen::fixtures::emitted_topics::transforms::transforms::Message> {
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        let message = tokio::time::timeout(DEADLINE, harness.emitted.transforms_transforms.next())
            .await
            .expect("no transforms before the deadline")?
            .expect("transforms subscription open");
        if message.timestamp == timestamp {
            return Ok(message);
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "no transforms under the snapshot's timestamp {timestamp:?}"
        );
    }
}

/// Where `link` stands in the robot frame: the published `transforms` and the
/// transforms of the fixed joints of `model`, which the robot's initializer
/// publishes, composed from the root down to it.
fn place_in_the_robot_frame(
    link: &str,
    transforms: &peppygen::fixtures::emitted_topics::transforms::transforms::Message,
    model: &str,
) -> srs_model::nalgebra::Isometry3<f64> {
    use srs_model::nalgebra::Isometry3;

    let published = transforms.transforms.iter().map(|record| {
        (
            record.child_frame.clone(),
            record.frame.clone(),
            contract_pose(record.position, record.orientation),
        )
    });
    let fixed = description(model)
        .fixed_transforms()
        .into_iter()
        .map(|t| (t.child.to_owned(), t.parent.to_owned(), t.pose));
    let tree: Vec<_> = published.chain(fixed).collect();
    let mut place = Isometry3::identity();
    let mut at = link.to_owned();
    while let Some((_, parent, pose)) = tree.iter().find(|(child, _, _)| *child == at) {
        place = pose * place;
        at = parent.clone();
    }
    place
}

/// At each limb_states snapshot the node publishes the transform of every arm
/// and finger joint under the snapshot's timestamp, and composed from the
/// robot frame with the model's fixed joints they place each arm's grasp link
/// at the grasp point the snapshot reports. Every message gives one start, the
/// wall-clock time of the node's bringup.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn transforms_at_each_snapshot_place_the_grasp_points_it_reports() -> peppygen::Result<()> {
    let launched = SystemTime::now();
    let (mut harness, mocks) = start_ready_vacant(params(), V2).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        posture(V2, "left_arm", states::READY),
    );
    pump_right_arm_and_grippers!(mocks);

    let snapshot = next_snapshot(&mut harness).await?;
    let transforms = transforms_at(&mut harness, snapshot.timestamp).await?;

    let count = transforms.transforms.len();
    let arms = description(V2).arms();
    let fingers: usize = arms.iter().map(|arm| arm.gripper.fingers.len()).sum();
    assert_eq!(count, 2 * 7 + fingers, "{:?}", transforms.transforms);
    for (index, arm) in arms.iter().enumerate() {
        let place = place_in_the_robot_frame(&arm.grasp_link, &transforms, V2);
        let (reported_position, reported_orientation) = grasp_point_of(&snapshot, index);
        let reported_rotation = contract_pose(reported_position, reported_orientation).rotation;
        let at = place.translation.vector;
        assert_all_close(
            &format!("{} grasp position", arm.name),
            &[at.x, at.y, at.z],
            &reported_position,
            1e-9,
        );
        let turn = place.rotation.angle_to(&reported_rotation);
        assert!(
            turn <= 1e-9,
            "{} grasp orientation off by {turn} rad",
            arm.name
        );
    }

    let started = transforms.start_timestamp;
    assert!(
        launched <= started && started <= SystemTime::now(),
        "the start {started:?} is the bringup's wall-clock time"
    );
    let later = next_snapshot(&mut harness).await?;
    let again = transforms_at(&mut harness, later.timestamp).await?;
    assert_eq!(
        again.start_timestamp, started,
        "the start holds while the node runs"
    );
    harness.shutdown().await
}

/// Answers every poll of a request-less mock service with `$answer`, until
/// the mock's session closes: `Ok` a response, `Err` an error reply with the
/// failure's kind and message.
macro_rules! pump_answers {
    ($service:expr, $answer:expr) => {{
        let service = $service;
        let answer = $answer;
        tokio::spawn(async move {
            while let Ok(responder) = service.next_request(PUMP_TIMEOUT).await {
                let answered = match answer.clone() {
                    Ok(response) => responder.respond(response).await,
                    Err(failure) => {
                        responder
                            .respond_failure(failure.kind, failure.message)
                            .await
                    }
                };
                if answered.is_err() {
                    break;
                }
            }
        });
    }};
}

/// Plays the mock bound to `perception_geometry` as the chest camera's
/// camera_geometry, answering `$colour` and `$depth` (each a response or an
/// error reply), and holds the robot not ready. The other mocks stay with
/// the test.
macro_rules! answer_as_the_chest_camera {
    ($mocks:ident, $colour:expr, $depth:expr) => {
        let geometry = $mocks
            .deps
            .perception_geometry
            .expect("a bound perception_geometry slot starts its mock");
        pump_answers!(geometry.get_color_intrinsics, $colour);
        pump_answers!(geometry.get_depth_intrinsics, $depth);
        pump_is_ready(
            $mocks.deps.robot_init.is_ready,
            Arc::new(AtomicBool::new(false)),
        );
    };
}

/// The v2 boot with the `perception_geometry` slot bound to its mock, which
/// a test plays as the chest camera's camera_geometry, and `collision_ctrl`
/// vacant.
async fn start_v2_with_camera_geometry() -> peppygen::Result<(Harness, helpers::Mocks)> {
    let (harness, mocks, _fault) = helpers::start(Config {
        parameters: Some(params()),
        collision_ctrl_vacant: true,
        perception_geometry_vacant: false,
        ..Default::default()
    })
    .await?;
    answer_robot_identity(&mocks, V2).await?;
    Ok((harness, mocks))
}

/// The chest camera's colour intrinsics as the simulated camera gives them:
/// 1280 by 720 pixels over a 52 degree vertical field of view, the optical
/// axis through the middle of the image.
fn chest_colour_intrinsics() -> get_color_intrinsics::ResponseData {
    let focal = 360.0 / 26f64.to_radians().tan();
    get_color_intrinsics::ResponseData {
        width: 1280,
        height: 720,
        fx: focal,
        fy: focal,
        cx: 639.5,
        cy: 359.5,
        distortion_model: "none".to_string(),
        distortion: Vec::new(),
    }
}

/// The chest camera's depth intrinsics, aligned to the colour stream and
/// measuring depths from 0.1 to 10 m.
fn chest_depth_intrinsics() -> get_depth_intrinsics::ResponseData {
    let colour = chest_colour_intrinsics();
    get_depth_intrinsics::ResponseData {
        width: colour.width,
        height: colour.height,
        fx: colour.fx,
        fy: colour.fy,
        cx: colour.cx,
        cy: colour.cy,
        distortion_model: colour.distortion_model,
        distortion: colour.distortion,
        depth_model: "z".to_string(),
        min_depth_m: 0.1,
        max_depth_m: 10.0,
        align_mode: "depth_to_color".to_string(),
    }
}

/// The error reply of a camera that gives colour alone, asked for its depth
/// intrinsics.
fn no_depth_intrinsics() -> get_depth_intrinsics::Failure {
    get_depth_intrinsics::Failure::new(
        get_depth_intrinsics::FailureKind::Rejected,
        "this camera has no depth stream",
    )
}

/// With no camera geometry linked, describe_workspace answers from the
/// design before the robot is ready: v2 still names one of its cameras as its
/// perception camera, reach alone decides, and no part is said to be seen.
/// A height that is not a number gets an error reply with `rejected`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_camera_geometry_the_workspace_is_described_without_a_view_check()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::describe_workspace;

    let (harness, mocks) = start_ready_vacant(params(), V2).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(false)),
    );

    let table = describe_workspace::RequestData {
        surface_height: 0.45,
    };
    let answer = describe_workspace::poll(&harness, &table, DEADLINE).await?;
    assert!(
        v2_camera_names().contains(&answer.perception_camera),
        "{answer:?}"
    );
    assert!(answer.workable && answer.area > 0.0, "{answer:?}");
    assert!(answer.rectangle.is_some() && answer.reach.is_some());
    assert_eq!(answer.view, None);
    assert_eq!(
        answer.frame,
        robot_frame(),
        "the bounds are in the robot frame"
    );

    let not_a_number = describe_workspace::RequestData {
        surface_height: f64::NAN,
    };
    let refused = error_reply(
        describe_workspace::poll(&harness, &not_a_number, DEADLINE).await,
        describe_workspace::Failure::of,
    );
    assert_eq!(
        refused,
        describe_workspace::Failure::new(
            describe_workspace::FailureKind::Rejected,
            "surface_height must be a finite number"
        )
    );
    harness.shutdown().await
}

/// With the chest camera's geometry linked, check_positions judges each
/// point by reach and by what the camera sees through its own intrinsics: a
/// point 0.30 m ahead at table height is workable, one a meter ahead is out
/// of reach by how far the closest arm stops. A request without a point gets
/// an error reply with `rejected`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn with_camera_geometry_linked_check_positions_reports_what_the_chest_camera_sees()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (harness, mocks) = start_v2_with_camera_geometry().await?;
    answer_as_the_chest_camera!(
        mocks,
        Ok::<_, get_color_intrinsics::Failure>(chest_colour_intrinsics()),
        Ok::<_, get_depth_intrinsics::Failure>(chest_depth_intrinsics())
    );

    let points = robot_frame_points(&[[0.30, 0.0, 0.45], [1.0, 0.0, 0.45]]);
    let answer = check_positions::poll(&harness, &points, DEADLINE).await?;
    assert!(
        v2_camera_names().contains(&answer.perception_camera),
        "{answer:?}"
    );
    let [near, far] = answer.results.as_slice() else {
        panic!("one result per point: {:?}", answer.results);
    };
    assert_eq!(near.position, [0.30, 0.0, 0.45]);
    assert_eq!(
        (near.frame.as_str(), near.timestamp),
        (robot_frame().as_str(), None),
        "a robot-frame point at the latest time on a robot whose frame stands in itself"
    );
    assert!(
        near.workable && near.reachable && near.in_view,
        "{}",
        near.message
    );
    assert_eq!((near.view.as_str(), near.short_by), ("seen", 0.0));
    assert_eq!(
        near.message,
        format!(
            "Workable: {} reaches it and the chest camera sees it.",
            near.arm
        )
    );
    assert_eq!(far.position, [1.0, 0.0, 0.45]);
    assert!(!far.workable && !far.reachable, "{}", far.message);
    assert!(
        far.arm.is_empty() && far.short_by > 0.01,
        "{}",
        far.short_by
    );
    assert!(!answer.all_workable);

    let none = robot_frame_points(&[]);
    let refused = error_reply(
        check_positions::poll(&harness, &none, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        refused,
        check_positions::Failure::new(
            check_positions::FailureKind::Rejected,
            "points must hold at least one point"
        )
    );
    harness.shutdown().await
}

/// A linked camera that gives no depth cannot be the chest camera, the
/// perception camera: the answer is an error reply with
/// `precondition_failed`, naming it and saying why.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_linked_camera_without_depth_is_refused_naming_the_chest_camera() -> peppygen::Result<()>
{
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (harness, mocks) = start_v2_with_camera_geometry().await?;
    answer_as_the_chest_camera!(
        mocks,
        Ok::<_, get_color_intrinsics::Failure>(chest_colour_intrinsics()),
        Err::<get_depth_intrinsics::ResponseData, _>(no_depth_intrinsics())
    );

    let point = robot_frame_points(&[[0.30, 0.0, 0.45]]);
    let refused = error_reply(
        check_positions::poll(&harness, &point, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        refused,
        check_positions::Failure::new(
            check_positions::FailureKind::PreconditionFailed,
            "the camera linked as the chest camera, the perception camera, gives no depth: \
             this camera has no depth stream"
        )
    );
    harness.shutdown().await
}

/// A linked camera whose depth stream gives a depth model camera_geometry:v1
/// does not name leaves the chest camera's depth range without a meaning:
/// the answer is an error reply with `precondition_failed`, naming the
/// model.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_linked_camera_of_an_unknown_depth_model_is_refused_naming_the_model()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (harness, mocks) = start_v2_with_camera_geometry().await?;
    answer_as_the_chest_camera!(
        mocks,
        Ok::<_, get_color_intrinsics::Failure>(chest_colour_intrinsics()),
        Ok::<_, get_depth_intrinsics::Failure>(get_depth_intrinsics::ResponseData {
            depth_model: "disparity".to_string(),
            ..chest_depth_intrinsics()
        })
    );

    let point = robot_frame_points(&[[0.30, 0.0, 0.45]]);
    let refused = error_reply(
        check_positions::poll(&harness, &point, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        refused,
        check_positions::Failure::new(
            check_positions::FailureKind::PreconditionFailed,
            "cannot read the depth intrinsics of the chest camera, the perception camera: \
             unknown depth_model 'disparity' (expected 'z' or 'range')"
        )
    );
    harness.shutdown().await
}

/// A linked camera whose colour stream gives a lens camera_geometry:v1 does
/// not name leaves the chest camera's image without a model: the answer is
/// an error reply with `precondition_failed`, naming the lens.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_linked_camera_of_an_unknown_colour_lens_is_refused_naming_the_lens()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (harness, mocks) = start_v2_with_camera_geometry().await?;
    answer_as_the_chest_camera!(
        mocks,
        Ok::<_, get_color_intrinsics::Failure>(get_color_intrinsics::ResponseData {
            distortion_model: "kannala_brandt".to_string(),
            distortion: vec![0.1, 0.0, 0.0, 0.0],
            ..chest_colour_intrinsics()
        }),
        Ok::<_, get_depth_intrinsics::Failure>(chest_depth_intrinsics())
    );

    let point = robot_frame_points(&[[0.30, 0.0, 0.45]]);
    let refused = error_reply(
        check_positions::poll(&harness, &point, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        refused,
        check_positions::Failure::new(
            check_positions::FailureKind::PreconditionFailed,
            "cannot read the colour intrinsics of the chest camera, the perception camera: \
             unknown distortion 'kannala_brandt' with coefficients [0.1, 0.0, 0.0, 0.0] \
             (expected 'none' with none, or 'plumb_bob' or 'inverse_plumb_bob' with the five \
             numbers k1, k2, p1, p2, k3)"
        )
    );
    harness.shutdown().await
}

/// The error reply of a simulated camera asked for its colour intrinsics
/// before it hears from the simulation.
fn unready_colour_intrinsics() -> get_color_intrinsics::Failure {
    get_color_intrinsics::Failure::new(
        get_color_intrinsics::FailureKind::PreconditionFailed,
        "no camera geometry has been received from the simulation",
    )
}

/// A linked camera that cannot give its colour intrinsics now leaves the
/// chest camera's view unknown: the answer is an error reply with
/// `precondition_failed` and the camera's reason, and says nothing of what
/// the robot reaches.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_linked_camera_without_its_colour_intrinsics_is_refused_with_its_reason()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::describe_workspace;

    let (harness, mocks) = start_v2_with_camera_geometry().await?;
    answer_as_the_chest_camera!(
        mocks,
        Err::<get_color_intrinsics::ResponseData, _>(unready_colour_intrinsics()),
        Err::<get_depth_intrinsics::ResponseData, _>(no_depth_intrinsics())
    );

    let table = describe_workspace::RequestData {
        surface_height: 0.45,
    };
    let refused = error_reply(
        describe_workspace::poll(&harness, &table, DEADLINE).await,
        describe_workspace::Failure::of,
    );
    assert_eq!(
        refused,
        describe_workspace::Failure::new(
            describe_workspace::FailureKind::PreconditionFailed,
            "cannot read the colour intrinsics of the chest camera, the perception camera: \
             no camera geometry has been received from the simulation"
        )
    );
    harness.shutdown().await
}

/// Static aperture pump for one gripper follower, standing at `$opening`.
macro_rules! pump_gripper_at {
    ($publisher:expr, $message:path, $opening:expr) => {
        pump_states!($publisher, $message, |at| {
            use $message as message;
            message::Message {
                timestamp: at,
                opening: $opening,
                effort: 0.0,
                max_effort: 1.0,
            }
        })
    };
}

/// One arm of an `execute_joint_path` goal: `arm_name` through `waypoints`,
/// with no expected start and these tests' settle tolerance on every joint.
fn path_arm(arm_name: &str, waypoints: &[[f64; 7]]) -> GoalArmsItem {
    GoalArmsItem {
        arm_name: arm_name.to_string(),
        waypoints: waypoints
            .iter()
            .map(|&joint_positions| GoalArmsItemWaypointsItem { joint_positions })
            .collect(),
        expected_start_joint_positions: None,
        settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
    }
}

/// An `execute_joint_path` goal of `arms`, in that order, over `duration_s`,
/// with these tests' settle timeout.
fn joint_path(arms: Vec<GoalArmsItem>, duration_s: f64) -> execute_joint_path::GoalRequestData {
    execute_joint_path::GoalRequestData {
        arms,
        duration_s,
        settle_timeout_s: SETTLE_TIMEOUT_S,
        contact_gap_m: None,
    }
}

/// An `execute_joint_path` goal of the left arm through `waypoints` over
/// `duration_s` (see [`joint_path`]).
fn left_joint_path(waypoints: &[[f64; 7]], duration_s: f64) -> execute_joint_path::GoalRequestData {
    joint_path(vec![path_arm("left_arm", waypoints)], duration_s)
}

/// Send `goal` and give the node's answer to it.
async fn send_path_goal(
    harness: &Harness,
    goal: &execute_joint_path::GoalRequestData,
) -> peppygen::Result<execute_joint_path::GoalHandle> {
    execute_joint_path::send_goal(harness, goal, peppygen::DEFAULT_FEEDBACK_BOUND, DEADLINE).await
}

/// Send `goal` and assert that the node accepts it.
async fn send_joint_path(
    harness: &Harness,
    goal: &execute_joint_path::GoalRequestData,
) -> peppygen::Result<execute_joint_path::GoalHandle> {
    let sent = send_path_goal(harness, goal).await?;
    assert!(sent.accepted, "goal refused: {:?}", sent.refusal);
    Ok(sent)
}

/// Send `goal`, assert that the node accepts it, and wait for how it ends.
async fn run_joint_path(
    harness: &Harness,
    goal: &execute_joint_path::GoalRequestData,
) -> peppygen::Result<execute_joint_path::ResultOutcome> {
    let sent = send_joint_path(harness, goal).await?;
    Ok(sent.get_result(DEADLINE).await?.outcome)
}

/// Send `goal`, and assert that it completes: the result it completes with.
async fn complete_joint_path(
    harness: &Harness,
    goal: &execute_joint_path::GoalRequestData,
) -> peppygen::Result<execute_joint_path::ResultData> {
    match run_joint_path(harness, goal).await? {
        execute_joint_path::ResultOutcome::Completed(data) => Ok(data),
        other => panic!("execute_joint_path did not complete: {other:?}"),
    }
}

/// Send `goal`, and assert that it fails: the failure it fails with.
async fn fail_joint_path(
    harness: &Harness,
    goal: &execute_joint_path::GoalRequestData,
) -> peppygen::Result<execute_joint_path::Failure> {
    match run_joint_path(harness, goal).await? {
        execute_joint_path::ResultOutcome::Failed(failure) => Ok(failure),
        other => panic!("execute_joint_path did not fail: {other:?}"),
    }
}

/// A move_arm_joints goal on an arm that executes another move is refused
/// with `precondition_failed` in the words of a busy arm, which name no arm:
/// the goal names its one arm itself.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_move_arm_joints_goal_on_a_busy_arm_is_refused_in_the_words_of_a_busy_arm()
-> peppygen::Result<()> {
    let (harness, _arm) = start_with_left_arm().await?;
    let goal = move_arm_joints::GoalRequestData {
        arm_name: "left_arm".to_string(),
        joint_positions: [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0],
        duration_s: 30.0,
        settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
        settle_timeout_s: SETTLE_TIMEOUT_S,
        contact_gap_m: None,
    };
    let send =
        || move_arm_joints::send_goal(&harness, &goal, peppygen::DEFAULT_FEEDBACK_BOUND, DEADLINE);
    let running = send().await?;
    assert!(running.accepted, "goal refused: {:?}", running.refusal);
    let refused = send().await?;
    assert_eq!(
        refused.refusal,
        Some(move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::PreconditionFailed,
            "arm is already executing a motion"
        ))
    );
    running.cancel_goal(DEADLINE).await?;
    assert!(matches!(
        running.get_result(DEADLINE).await?.outcome,
        move_arm_joints::ResultOutcome::Cancelled { .. }
    ));
    harness.shutdown().await
}

/// A joint path whose arm stops short of its last waypoint fails with
/// `timeout` when the settle timeout runs out after the planned end, naming
/// the joint farthest from its target, and gives no result. Here the arm is
/// braked at HOME before the path starts, so it never moves.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_whose_arm_stops_short_fails_its_settle_with_timeout() -> peppygen::Result<()>
{
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;
    assert_eq!(arm.brake().await, left_home());

    let mut out = left_home();
    out[2] = 0.3;
    out[3] = 0.4;
    let failure = fail_joint_path(&harness, &left_joint_path(&[out], 1.0)).await?;
    assert_eq!(failure.kind, execute_joint_path::FailureKind::Timeout);
    assert!(
        failure.message.starts_with("still ")
            && failure
                .message
                .contains(" rad from the target at joint 4, "),
        "the failure names the joint farthest from its target: {}",
        failure.message
    );
    assert!(
        seconds_after_planned_end(&failure.message) >= SETTLE_TIMEOUT_S,
        "the failure came no sooner than the settle timeout: {}",
        failure.message
    );
    harness.shutdown().await
}

// --- An arm that an object blocks -------------------------------------------

/// The contact gap of the goals of these tests that ask for a contact check
/// (m).
const CONTACT_GAP_M: f64 = 0.01;

/// How an arm move ended, in the words the three arm moves share.
#[derive(Debug, PartialEq)]
enum ArmMoveEnd {
    /// Completed, with what its result says of the left arm's contact.
    Completed { ended_on_contact: bool },
    /// Failed with `timeout`.
    TimedOut,
}

/// How the arm move `$action` ended from `$outcome`, `$ended_on_contact`
/// reading the left arm's contact off its result.
macro_rules! arm_move_end {
    ($action:ident, $outcome:expr, $ended_on_contact:expr $(,)?) => {
        match $outcome {
            $action::ResultOutcome::Completed(data) => ArmMoveEnd::Completed {
                ended_on_contact: $ended_on_contact(&data),
            },
            $action::ResultOutcome::Failed(failure)
                if failure.kind == $action::FailureKind::Timeout =>
            {
                ArmMoveEnd::TimedOut
            }
            other => panic!(
                "{} neither completed nor timed out: {other:?}",
                stringify!($action)
            ),
        }
    };
}

/// An arm move ends as its goal's contact gap says, and an arm that an
/// object blocks holds where it stands after it.
///
/// The left arm first follows its commands. A move_arm 8 mm up with a contact
/// gap of 1 cm completes with no contact: the whole line is shorter than the
/// gap.
///
/// The test then brakes the arm, as an object in its way does. On each of
/// move_arm_joints, execute_joint_path and move_arm:
/// - a goal with no contact gap fails with `timeout`;
/// - a goal with a contact gap completes, and its result says that the arm
///   ended it on contact.
///
/// After each of these moves the node commands the arm the joints it stands
/// at. The setpoint that brings the command back after a `timeout`, when the
/// command had stood at rest on its target, comes with no velocity: the arm
/// stands still where the command goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arm_move_ends_by_its_contact_gap_and_a_blocked_arm_holds_where_it_stands()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    next_snapshot(&mut harness).await?;
    let ready = launched_posture("left_arm", states::READY);
    complete_left_arm_joint_move(&harness, ready, 0.0).await?;

    let raise_by =
        async |harness: &mut Harness, from: [f64; 7], up_m: f64, contact_gap_m: Option<f64>| {
            let snapshot = snapshot_measuring(harness, &from).await?;
            let (mut position, orientation) = grasp_point_of(&snapshot, 0);
            position[2] += up_m;
            let goal = move_arm::send_goal(
                harness,
                &move_arm::GoalRequestData {
                    arm_name: "left_arm".to_string(),
                    target: robot_frame_target!(MoveArmTarget, position, Some(orientation)),
                    duration_s: 1.0,
                    settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
                    settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
                    settle_timeout_s: SETTLE_TIMEOUT_S,
                    contact_gap_m,
                },
                peppygen::DEFAULT_FEEDBACK_BOUND,
                DEADLINE,
            )
            .await?;
            assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
            let outcome = goal.get_result(DEADLINE).await?.outcome;
            peppygen::Result::Ok(arm_move_end!(
                move_arm,
                outcome,
                |data: &move_arm::ResultData| data.ended_on_contact
            ))
        };
    assert_eq!(
        raise_by(&mut harness, ready, 0.008, Some(CONTACT_GAP_M)).await?,
        ArmMoveEnd::Completed {
            ended_on_contact: false
        },
        "a free arm on a line shorter than the gap"
    );

    let stood = arm.brake().await;
    let held_again = async |before: usize, expected: &ArmMoveEnd, action: &str| {
        let back = arm.held_again_at(stood, before).await;
        if *expected != ArmMoveEnd::TimedOut {
            return;
        }
        let velocities = arm.velocities_received(back);
        assert!(
            velocities.iter().all(|v| v.abs() < 1e-3),
            "{action}: the setpoint that brings the command back asks the arm to move: \
             {velocities:?} rad/s"
        );
    };
    for (contact_gap_m, expected) in [
        (None, ArmMoveEnd::TimedOut),
        (
            Some(CONTACT_GAP_M),
            ArmMoveEnd::Completed {
                ended_on_contact: true,
            },
        ),
    ] {
        let before = arm.received().await.len();
        let outcome =
            arm_joint_move_within(&harness, "left_arm", left_home(), 0.0, contact_gap_m).await?;
        let ended = arm_move_end!(
            move_arm_joints,
            outcome,
            |data: &move_arm_joints::ResultData| data.ended_on_contact
        );
        assert_eq!(ended, expected, "move_arm_joints, gap {contact_gap_m:?} m");
        held_again(before, &expected, "move_arm_joints").await;

        let before = arm.received().await.len();
        let path = execute_joint_path::GoalRequestData {
            contact_gap_m,
            ..left_joint_path(&[left_home()], 0.0)
        };
        let ended = arm_move_end!(
            execute_joint_path,
            run_joint_path(&harness, &path).await?,
            |data: &execute_joint_path::ResultData| data.arms[0].ended_on_contact
        );
        assert_eq!(
            ended, expected,
            "execute_joint_path, gap {contact_gap_m:?} m"
        );
        held_again(before, &expected, "execute_joint_path").await;

        let before = arm.received().await.len();
        let ended = raise_by(&mut harness, stood, 0.05, contact_gap_m).await?;
        assert_eq!(ended, expected, "move_arm, gap {contact_gap_m:?} m");
        held_again(before, &expected, "move_arm").await;
    }
    harness.shutdown().await
}

// --- Joint paths (execute_joint_path) -------------------------------------

/// How far a commanded position may stand from the rounded path (rad), in
/// the path tests: a tick the guard slows lands on the chord between two
/// points of the path, a fraction of a milliradian off the arc it cuts.
const ON_PATH_RAD: f64 = 1e-3;

/// How far apart the points stand that the path tests draw a rounded path
/// with (rad): close enough that the polyline through them lies within a
/// micro-radian of the arcs.
const PATH_SPACING_RAD: f64 = 1e-3;

/// Five waypoints of the left arm out from [`home`] to the working posture
/// and back toward it, every corner turning, clear of the robot's body.
const FIVE_WAYPOINTS: [[f64; 7]; 5] = [
    [0.0, -0.3, 0.0, 0.6, 0.0, 0.0, 0.0],
    [0.3, -0.5, 0.0, 0.9, 0.0, 0.0, 0.0],
    [0.2, -0.8, 0.2, 1.2, 0.0, 0.0, 0.0],
    [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0],
    [0.0, -0.5, 0.0, 0.9, 0.0, 0.0, 0.0],
];

fn distance_between(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// The distance in joint space from `q` to the nearest of the straight
/// segments between consecutive `points`.
fn distance_to_segments(q: &[f64], points: &[Vec<f64>]) -> f64 {
    points
        .windows(2)
        .map(|w| {
            let run: Vec<f64> = w[1].iter().zip(&w[0]).map(|(b, a)| b - a).collect();
            let length_sq: f64 = run.iter().map(|r| r * r).sum();
            let along = q
                .iter()
                .zip(&w[0])
                .zip(&run)
                .map(|((q, a), r)| (q - a) * r)
                .sum::<f64>();
            let t = if length_sq > 0.0 {
                (along / length_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let nearest: Vec<f64> = w[0].iter().zip(&run).map(|(a, r)| a + t * r).collect();
            distance_between(q, &nearest)
        })
        .fold(f64::INFINITY, f64::min)
}

/// The rounded path a joint path takes from `start` through `waypoints`,
/// drawn as points [`PATH_SPACING_RAD`] apart along it.
fn rounded_path(start: &[f64], waypoints: &[Vec<f64>]) -> Vec<Vec<f64>> {
    use control_core::path_timing::RoundedPath;
    use control_core::positive_finite::PositiveFinite;
    let points: Vec<Vec<f64>> = std::iter::once(start.to_vec())
        .chain(waypoints.iter().cloned())
        .collect();
    let path = RoundedPath::joint_path(&points);
    path.arcs_every(PositiveFinite::parse(PATH_SPACING_RAD).expect("a positive spacing"))
        .iter()
        .map(|&s| path.at(s))
        .collect()
}

/// The left arm's waypoints as the arrays of a goal of the left arm.
fn left_waypoints(waypoints: &[[f64; 7]]) -> Vec<Vec<f64>> {
    waypoints.iter().map(|q| q.to_vec()).collect()
}

/// The trajectory of one arm through `points`, the first where the arm
/// stands, at the fastest the joint velocity and acceleration caps of
/// `parameters` allow, starting
/// now: the timing the node gives a path of that arm.
fn fastest_path(
    parameters: &peppygen::Parameters,
    points: &[[f64; 7]],
) -> control_core::path_timing::JointTrajectory<7> {
    let p = parameters;
    let velocity = [
        p.max_joint_velocity_rad_s_1,
        p.max_joint_velocity_rad_s_2,
        p.max_joint_velocity_rad_s_3,
        p.max_joint_velocity_rad_s_4,
        p.max_joint_velocity_rad_s_5,
        p.max_joint_velocity_rad_s_6,
        p.max_joint_velocity_rad_s_7,
    ];
    let acceleration = [
        p.max_joint_acceleration_rad_s2_1,
        p.max_joint_acceleration_rad_s2_2,
        p.max_joint_acceleration_rad_s2_3,
        p.max_joint_acceleration_rad_s2_4,
        p.max_joint_acceleration_rad_s2_5,
        p.max_joint_acceleration_rad_s2_6,
        p.max_joint_acceleration_rad_s2_7,
    ];
    control_core::path_timing::JointTrajectory::through(
        points,
        &velocity,
        &acceleration,
        Duration::ZERO,
        std::time::Instant::now(),
    )
}

/// The step `traj` takes each control tick of `parameters` when it plays at
/// full pace, each with the arc length, along the path, where it starts.
fn unslowed_steps(
    traj: &control_core::path_timing::JointTrajectory<7>,
    parameters: &peppygen::Parameters,
) -> Vec<(f64, f64)> {
    let period = Duration::from_secs(1) / parameters.control_rate_hz;
    let start = traj.clock().motion_start();
    let ticks = traj.clock().duration().div_duration_f64(period).ceil() as u32;
    let points: Vec<[f64; 7]> = (0..=ticks)
        .map(|k| traj.sample(start + period * k))
        .collect();
    steps_along(&points)
}

/// The steps between consecutive positions of `points`, each with the arc
/// length, along them, where it starts.
fn steps_along(points: &[[f64; 7]]) -> Vec<(f64, f64)> {
    points
        .windows(2)
        .scan(0.0, |arc, w| {
            let step = distance_between(&w[0], &w[1]);
            let from = *arc;
            *arc += step;
            Some((from, step))
        })
        .collect()
}

/// The steps between consecutive positions of `trail`.
fn steps(trail: &[[f64; 7]]) -> Vec<f64> {
    trail
        .windows(2)
        .map(|w| distance_between(&w[0], &w[1]))
        .collect()
}

/// The index of the position of `trail` nearest to `q`.
fn nearest_index(trail: &[[f64; 7]], q: &[f64; 7]) -> usize {
    (0..trail.len())
        .min_by(|&a, &b| distance_between(&trail[a], q).total_cmp(&distance_between(&trail[b], q)))
        .expect("the arm received setpoints")
}

/// The larger of the steps into and out of position `k` of a trail with
/// `steps`: how fast the arm passes there.
fn speed_at(steps: &[f64], k: usize) -> f64 {
    steps[k.saturating_sub(1)].max(steps[k.min(steps.len() - 1)])
}

/// Assert that every position of `trail` lies within [`ON_PATH_RAD`] of
/// `path`, and that some position cuts a corner of the straight segments
/// between `corners` by more than ten times that: the path is the rounded
/// one, not its segments.
fn assert_on_rounded_path(trail: &[Vec<f64>], path: &[Vec<f64>], corners: &[Vec<f64>]) {
    for (k, q) in trail.iter().enumerate() {
        let off = distance_to_segments(q, path);
        assert!(
            off <= ON_PATH_RAD,
            "setpoint {k} lies {off} rad off the rounded path: {q:?}"
        );
    }
    let cut = trail
        .iter()
        .map(|q| distance_to_segments(q, corners))
        .fold(0.0, f64::max);
    assert!(
        cut > 10.0 * ON_PATH_RAD,
        "no setpoint cuts a corner, so this case shows nothing: {cut} rad at most"
    );
}

/// Start the node with the robot ready, the left arm a perfect follower
/// (see [`spawn_left_arm_follower`]), the right arm at [`home`] and both
/// grippers half open, and wait until the backbone streams to both arms.
async fn start_with_left_arm() -> peppygen::Result<(Harness, ArmFollower)> {
    let (harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let arm = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    pump_right_arm_and_grippers!(mocks);
    await_streaming(mocks.deps.right_arm.joint_setpoints).await?;
    arm.first_setpoint().await;
    Ok((harness, arm))
}

/// A joint path of five waypoints keeps the arm moving through each inner
/// waypoint and settles at the last, and every position the governor
/// commands lies on the rounded path from where the arm stood.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_keeps_moving_through_its_inner_waypoints_on_its_rounded_path()
-> peppygen::Result<()> {
    let (harness, arm) = start_with_left_arm().await?;

    let data = complete_joint_path(&harness, &left_joint_path(&FIVE_WAYPOINTS, 0.0)).await?;
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &FIVE_WAYPOINTS[4],
        SETTLE_TOLERANCE_RAD,
    );
    let trail = arm.received().await;
    let corners: Vec<Vec<f64>> = std::iter::once(left_home().to_vec())
        .chain(left_waypoints(&FIVE_WAYPOINTS))
        .collect();
    assert_on_rounded_path(
        &left_waypoints(&trail),
        &rounded_path(&left_home(), &left_waypoints(&FIVE_WAYPOINTS)),
        &corners,
    );
    let steps = steps(&trail);
    let peak = steps.iter().copied().fold(0.0, f64::max);
    for waypoint in &FIVE_WAYPOINTS[..4] {
        let through = speed_at(&steps, nearest_index(&trail, waypoint));
        assert!(
            through > 0.1 * peak,
            "the arm slowed to {through} rad a tick at {waypoint:?}, against a peak of {peak}"
        );
    }
    harness.shutdown().await
}

/// A joint path whose expected start lies past the start tolerance of where
/// the arm measures fails with `precondition_failed` before the arm moves,
/// naming the arm and the joint. The same path with no expected start runs
/// from wherever the arm stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_expected_start_off_the_measured_arm_fails_the_path_before_it_moves()
-> peppygen::Result<()> {
    let (harness, arm) = start_with_left_arm().await?;

    let mut expected = left_home();
    expected[1] -= 0.2;
    let mut goal = left_joint_path(&FIVE_WAYPOINTS[..1], 0.0);
    goal.arms[0].expected_start_joint_positions = Some(expected.to_vec());
    let failure = fail_joint_path(&harness, &goal).await?;
    assert_eq!(
        failure,
        execute_joint_path::Failure::new(
            execute_joint_path::FailureKind::PreconditionFailed,
            "left_arm stands 0.200 rad from expected_start_joint_positions at joint 2, past the \
             0.010 rad start tolerance; plan the path from where the arm stands"
        )
    );
    assert!(
        arm.received().await.iter().all(|q| *q == left_home()),
        "the arm moved: {:?}",
        arm.received().await
    );

    goal.arms[0].expected_start_joint_positions = None;
    complete_joint_path(&harness, &goal).await?;
    harness.shutdown().await
}

/// A joint path whose straight legs keep the left hand clear of the right hand,
/// folded in toward it, but whose rounded corner cuts across the right hand
/// fails with `unreachable`, running none of the path, naming the stop
/// distance; the same path with its corner repeated stops there, runs its
/// straight legs and stays clear. The path runs in the plane of the left arm's
/// first two joints, around the right hand: out from under it and back up
/// beside it. Both grippers stand fully open, the widest fingers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_whose_rounded_corner_cuts_the_other_arm_fails_unreachable()
-> peppygen::Result<()> {
    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let left = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    let right = spawn_right_arm_follower(
        mocks.deps.right_arm.joint_states,
        mocks.deps.right_arm.joint_setpoints,
    );
    pump_gripper_at!(
        mocks.deps.left_gripper.gripper_states,
        peppygen::consumed_topics::left_gripper::gripper_states,
        1.0
    );
    pump_gripper_at!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states,
        1.0
    );
    // The first limb_states snapshot says that every limb reported, so a
    // joint move admits each arm.
    next_snapshot(&mut harness).await?;
    fold_both_arms_in(&harness).await?;
    let folded_left = left.stands().await;
    let shift = |by_j1: f64, by_j2: f64| {
        let mut to = folded_left;
        to[0] += by_j1;
        to[1] += by_j2;
        to
    };
    let mut right_in = right.stands().await;
    right_in[1] -= 0.42;
    complete_joint_path(
        &harness,
        &joint_path(vec![path_arm("right_arm", &[right_in])], 0.0),
    )
    .await?;
    let (start, corner, end) = (shift(-0.46, 0.51), shift(-0.09, 0.09), shift(0.33, 0.26));
    complete_joint_path(&harness, &left_joint_path(&[shift(-0.46, 0.0)], 0.0)).await?;
    complete_joint_path(&harness, &left_joint_path(&[start], 0.0)).await?;
    let before = left.received().await.len();
    let failure = fail_joint_path(&harness, &left_joint_path(&[corner, end], 0.0)).await?;
    assert_eq!(failure.kind, execute_joint_path::FailureKind::Unreachable);
    assert!(
        failure.message.contains("stop distance"),
        "{}",
        failure.message
    );
    let stood = left.received().await[before - 1];
    assert!(
        left.received().await[before..].iter().all(|q| *q == stood),
        "the arm moved before the path failed"
    );

    // The same path stopping at its corner runs its straight legs clear.
    complete_joint_path(&harness, &left_joint_path(&[corner, corner, end], 0.0)).await?;
    harness.shutdown().await
}

/// While the right arm moves in and the collision guard slows the left arm
/// on a joint path, every position the governor commands the left arm stays
/// on the rounded path, and the path still ends at its last waypoint. The
/// band is wide, 30 mm to 200 mm: with the right arm moving in alongside, the
/// guard holds some tick of the left arm, where the path runs at speed, to
/// under half the step the path takes there unslowed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_the_guard_slows_stays_on_its_rounded_path_and_ends_at_its_last_waypoint()
-> peppygen::Result<()> {
    let mut wide = params();
    wide.d_stop_m = 0.03;
    wide.d_safe_m = 0.2;
    let (mut harness, mocks) = start_ready_vacant(wide.clone(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let left = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    );
    let right = spawn_right_arm_follower(
        mocks.deps.right_arm.joint_states,
        mocks.deps.right_arm.joint_setpoints,
    );
    pump_gripper_at!(
        mocks.deps.left_gripper.gripper_states,
        peppygen::consumed_topics::left_gripper::gripper_states,
        0.5
    );
    pump_gripper_at!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states,
        0.5
    );
    // The first limb_states snapshot says that every limb reported, so a
    // joint move admits each arm.
    next_snapshot(&mut harness).await?;
    fold_both_arms_in(&harness).await?;

    let folded_left = left.stands().await;
    let mut right_in = right.stands().await;
    right_in[1] -= 0.3;
    let shift = |from: [f64; 7], joint: usize, by: f64| {
        let mut to = from;
        to[joint] += by;
        to
    };
    let w1 = shift(folded_left, 0, -0.3);
    let w2 = shift(w1, 1, 0.2);
    let w3 = shift(w2, 0, 0.3);
    let waypoints = [w1, w2, w3];

    let before = left.received().await.len();
    let mut right_goal = joint_path(vec![path_arm("right_arm", &[right_in])], 1.0);
    right_goal.settle_timeout_s = 30.0;
    let right_goal = send_joint_path(&harness, &right_goal).await?;
    let mut goal = left_joint_path(&waypoints, 0.0);
    goal.settle_timeout_s = 30.0;
    let left_goal = send_joint_path(&harness, &goal).await?;
    let data = match left_goal.get_result(DEADLINE).await?.outcome {
        execute_joint_path::ResultOutcome::Completed(data) => data,
        other => panic!("the slowed path did not end at its last waypoint: {other:?}"),
    };
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &w3,
        SETTLE_TOLERANCE_RAD,
    );
    let trail = &left.received().await[before..];
    let unslowed = unslowed_steps(&fastest_path(&wide, &[folded_left, w1, w2, w3]), &wide);
    let peak = unslowed.iter().map(|&(_, step)| step).fold(0.0, f64::max);
    let unslowed_at = |arc: f64| {
        unslowed
            .iter()
            .take_while(|&&(from, _)| from <= arc)
            .last()
            .map_or(0.0, |&(_, step)| step)
    };
    let slowed = steps_along(trail)
        .into_iter()
        .filter(|&(from, _)| unslowed_at(from) >= 0.5 * peak)
        .map(|(from, step)| step / unslowed_at(from))
        .fold(f64::INFINITY, f64::min);
    assert!(
        slowed < 0.5,
        "the guard never held the left arm under half its unslowed step where the path \
         runs at speed: {slowed} of it at the least"
    );
    let corners: Vec<Vec<f64>> = std::iter::once(folded_left.to_vec())
        .chain(left_waypoints(&waypoints))
        .collect();
    assert_on_rounded_path(
        &left_waypoints(trail),
        &rounded_path(&folded_left, &left_waypoints(&waypoints)),
        &corners,
    );
    assert!(matches!(
        right_goal.get_result(DEADLINE).await?.outcome,
        execute_joint_path::ResultOutcome::Completed(_)
    ));
    harness.shutdown().await
}

/// A joint path that turns back at a waypoint stops there and turns back,
/// and a waypoint within 0.001 rad of the one before it is a stop: the arm
/// comes to rest at it before it goes on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_stops_where_it_turns_back_and_at_a_repeated_waypoint() -> peppygen::Result<()>
{
    let (harness, arm) = start_with_left_arm().await?;

    let rests_at = |trail: &[[f64; 7]], waypoint: &[f64; 7], what: &str| {
        let k = nearest_index(trail, waypoint);
        assert!(
            distance_between(&trail[k], waypoint) <= 1e-3,
            "the arm {what} {} rad short of the waypoint",
            distance_between(&trail[k], waypoint)
        );
        let steps = steps(trail);
        let peak = steps.iter().copied().fold(0.0, f64::max);
        let at = steps[k.saturating_sub(1)].min(steps[k.min(steps.len() - 1)]);
        assert!(
            at <= 0.1 * peak,
            "the arm {what} at {at} rad a tick, against a peak of {peak}"
        );
    };

    let out = FIVE_WAYPOINTS[0];
    complete_joint_path(&harness, &left_joint_path(&[out, left_home()], 0.0)).await?;
    rests_at(&arm.received().await, &out, "turned back");

    let corner = FIVE_WAYPOINTS[1];
    let mut repeat = corner;
    repeat[0] += 0.0005;
    let before = arm.received().await.len();
    complete_joint_path(
        &harness,
        &left_joint_path(&[FIVE_WAYPOINTS[0], corner, repeat, FIVE_WAYPOINTS[2]], 0.0),
    )
    .await?;
    rests_at(
        &arm.received().await[before..],
        &corner,
        "stopped at the repeat",
    );
    harness.shutdown().await
}

/// A cancel and a stop each end a joint path, the result giving where the
/// arm stood; a second goal on the arm while one runs is refused; and a path
/// of 4 s at full speed asked to take 10 s ends no earlier than 10 s after
/// the test sends it, on the test's own clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_ends_on_a_cancel_or_a_stop_and_takes_the_duration_asked()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let (harness, LeftFollowers { arm, .. }) = start_with_left_followers(0.0).await?;
    let mut moving = arm.clone();

    let goal = send_joint_path(&harness, &left_joint_path(&FIVE_WAYPOINTS, 30.0)).await?;
    tokio::time::timeout(
        DEADLINE,
        moving.wait_for(|q| distance_between(q, &left_home()) > 0.01),
    )
    .await
    .expect("the arm never started moving")
    .expect("follower watch open");
    for second in [
        left_joint_path(&FIVE_WAYPOINTS, 0.0),
        joint_path(
            vec![
                path_arm("right_arm", &[right_home()]),
                path_arm("left_arm", &[left_home()]),
            ],
            0.0,
        ),
    ] {
        let refused = send_path_goal(&harness, &second).await?;
        assert!(!refused.accepted, "a second goal on a busy arm ran");
        assert_eq!(
            refused.refusal.as_ref().map(|r| r.kind),
            Some(execute_joint_path::FailureKind::PreconditionFailed),
            "{:?}",
            refused.refusal
        );
    }
    goal.cancel_goal(DEADLINE).await?;
    let (reason, data) = match goal.get_result(DEADLINE).await?.outcome {
        execute_joint_path::ResultOutcome::Cancelled { reason, data } => (reason, data),
        other => panic!("the cancelled path did not end cancelled: {other:?}"),
    };
    assert_eq!(reason, "cancelled by its caller");
    let stood = *arm.borrow();
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &stood,
        0.05,
    );
    assert!(
        distance_between(&stood, &left_home()) > 0.01,
        "the arm never moved"
    );

    let goal = send_joint_path(&harness, &left_joint_path(&[left_home()], 30.0)).await?;
    tokio::time::timeout(
        DEADLINE,
        moving.wait_for(|q| distance_between(q, &stood) > 0.01),
    )
    .await
    .expect("the arm never started back")
    .expect("follower watch open");
    let answer = stop::poll(
        &harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert_eq!(answer.stopped, ["left_arm"]);
    let (reason, data) = match goal.get_result(DEADLINE).await?.outcome {
        execute_joint_path::ResultOutcome::Cancelled { reason, data } => (reason, data),
        other => panic!("the stopped path did not end cancelled: {other:?}"),
    };
    assert_eq!(reason, "stopped: the operator asked");
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &*arm.borrow(),
        0.05,
    );

    // Back and forth over 0.8 rad of the second joint, stopping at each
    // turn: five runs of 0.8 s each at the arm's acceleration limit.
    let here = *arm.borrow();
    let mut out = here;
    out[1] -= 0.8;
    let shuttle = [out, here, out, here, out];
    let fastest = fastest_path(&params(), &[here, out, here, out, here, out])
        .clock()
        .duration()
        .as_secs_f64();
    assert!(
        (3.9..4.1).contains(&fastest),
        "the shuttle takes {fastest} s at full speed"
    );
    let asked_s = 10.0;
    let sent = std::time::Instant::now();
    complete_joint_path(&harness, &left_joint_path(&shuttle, asked_s)).await?;
    let took_s = sent.elapsed().as_secs_f64();
    assert!(
        took_s >= asked_s,
        "a path asked to take {asked_s} s ended {took_s} s after it was sent"
    );
    harness.shutdown().await
}

/// The placeholder of an optional field of an arm or gripper goal is refused
/// at admission with `rejected`, the message saying to leave the field out:
/// a contact gap of 0 on move_arm_joints and move_arm, and an effort cap of 0
/// on move_gripper.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_placeholder_of_an_arm_or_gripper_goal_is_refused_at_admission() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let (harness, _followers) = start_with_left_followers(0.0).await?;

    let joint_move = move_arm_joints::send_goal(
        &harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: [0.0, -0.8, 0.0, 1.2, 0.0, 0.0, 0.0],
            duration_s: 1.0,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: Some(0.0),
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        joint_move.refusal,
        Some(move_arm_joints::Failure::new(
            move_arm_joints::FailureKind::Rejected,
            CONTACT_GAP_REFUSAL
        ))
    );

    let pose_move = move_arm::send_goal(
        &harness,
        &move_arm::GoalRequestData {
            contact_gap_m: Some(0.0),
            ..left_arm_goal_to(robot_frame_target!(MoveArmTarget, [0.3, 0.2, 0.3], None))
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        pose_move.refusal,
        Some(move_arm::Failure::new(
            move_arm::FailureKind::Rejected,
            CONTACT_GAP_REFUSAL
        ))
    );

    let gripper_move = move_gripper::send_goal(
        &harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: Some(0.0),
            settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert_eq!(
        gripper_move.refusal,
        Some(move_gripper::Failure::new(
            move_gripper::FailureKind::Rejected,
            "`max_effort` must be above 0, got 0: leave it out for the configured ceiling"
        ))
    );
    harness.shutdown().await
}

/// A goal the backbone does not take is refused at admission with
/// `rejected`, before any arm moves: an arm named twice, arms through
/// different numbers of waypoints, an expected start of the wrong length, the
/// empty placeholder of an expected start, a non-finite expected start, the
/// placeholder 0 of a contact gap, and a waypoint outside the joint limits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_goal_the_backbone_does_not_take_is_refused_at_admission()
-> peppygen::Result<()> {
    let (harness, arm) = start_with_left_arm().await?;

    let twice = joint_path(
        vec![
            path_arm("left_arm", &[left_home()]),
            path_arm("left_arm", &[left_home()]),
        ],
        0.0,
    );
    let uneven = joint_path(
        vec![
            path_arm("right_arm", &[right_home()]),
            path_arm("left_arm", &[left_home(), left_home()]),
        ],
        0.0,
    );
    let mut short_start = left_joint_path(&[left_home()], 0.0);
    short_start.arms[0].expected_start_joint_positions = Some(left_home()[..6].to_vec());
    let mut placeholder_start = left_joint_path(&[left_home()], 0.0);
    placeholder_start.arms[0].expected_start_joint_positions = Some(Vec::new());
    let mut not_finite = left_joint_path(&[left_home()], 0.0);
    not_finite.arms[0].expected_start_joint_positions = Some(vec![f64::NAN; 7]);
    let placeholder_gap = execute_joint_path::GoalRequestData {
        contact_gap_m: Some(0.0),
        ..left_joint_path(&[left_home()], 0.0)
    };
    let mut beyond = left_home();
    beyond[1] = 1.0;
    let past_limits = left_joint_path(&[beyond], 0.0);
    let refusals = [
        (twice, "arms names \"left_arm\" twice: name each arm once"),
        (
            uneven,
            "left_arm holds 2 waypoints, where right_arm holds 1: every arm passes through as \
             many",
        ),
        (
            short_start,
            "expected_start_joint_positions of left_arm holds 6 values, where the arm has 7 \
             joints: give one per joint, or leave it out for no start check",
        ),
        (
            placeholder_start,
            "expected_start_joint_positions of left_arm holds 0 values, where the arm has 7 \
             joints: give one per joint, or leave it out for no start check",
        ),
        (
            not_finite,
            "expected_start_joint_positions of left_arm holds a non-finite value",
        ),
        (placeholder_gap, CONTACT_GAP_REFUSAL),
    ];
    for (goal, reason) in refusals {
        let refused = send_path_goal(&harness, &goal).await?;
        assert_eq!(
            refused.refusal,
            Some(execute_joint_path::Failure::new(
                execute_joint_path::FailureKind::Rejected,
                reason
            ))
        );
    }
    let refused = send_path_goal(&harness, &past_limits).await?;
    let refusal = refused.refusal.expect("a waypoint past the limits");
    assert_eq!(refusal.kind, execute_joint_path::FailureKind::Rejected);
    assert!(
        refusal
            .message
            .starts_with("waypoint 1 of left_arm puts joint 2 at 1 rad, outside its limits ["),
        "{}",
        refusal.message
    );
    assert!(
        arm.received().await.iter().all(|q| *q == left_home()),
        "an arm moved"
    );
    harness.shutdown().await
}

/// A joint path the joint velocity and acceleration caps cannot run within 60 s
/// fails with `rejected`, running none of the path, the message giving the time
/// they take: a hundred runs of 0.8 rad of the second joint, the arm stopping
/// at each turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_the_caps_cannot_run_within_60_s_fails_rejected() -> peppygen::Result<()> {
    let (harness, arm) = start_with_left_arm().await?;

    let mut out = left_home();
    out[1] -= 0.8;
    let shuttle: Vec<[f64; 7]> = (0..100)
        .map(|run| if run % 2 == 0 { out } else { left_home() })
        .collect();
    let points: Vec<[f64; 7]> = std::iter::once(left_home())
        .chain(shuttle.iter().copied())
        .collect();
    let time_s = fastest_path(&params(), &points)
        .clock()
        .duration()
        .as_secs_f64();
    assert!(time_s > 60.0, "the shuttle takes {time_s} s at full speed");
    let failure = fail_joint_path(&harness, &left_joint_path(&shuttle, 0.0)).await?;
    assert_eq!(
        failure,
        execute_joint_path::Failure::new(
            execute_joint_path::FailureKind::Rejected,
            format!(
                "the joint velocity and acceleration caps take {time_s:.1} s to run this path, \
                 past the 60 s a move may take; split it into paths of fewer waypoints"
            )
        )
    );
    assert!(
        arm.received().await.iter().all(|q| *q == left_home()),
        "the arm moved: {:?}",
        arm.received().await
    );
    harness.shutdown().await
}

/// Where the paths of both arms take the arms from [`home`], each clear of
/// the robot's body: through the first waypoint of [`FIVE_WAYPOINTS`] and
/// the second, the right arm the mirror of half the left arm's travel.
const BOTH_ARMS_WAYPOINTS: [([f64; 7], [f64; 7]); 2] = [
    (
        [0.0, -0.3, 0.0, 0.6, 0.0, 0.0, 0.0],
        [0.0, 0.15, 0.0, 0.325, 0.0, 0.0, 0.0],
    ),
    (
        [0.3, -0.5, 0.0, 0.9, 0.0, 0.0, 0.0],
        [-0.15, 0.25, 0.0, 0.475, 0.0, 0.0, 0.0],
    ),
];

/// Start the node with the robot ready, both arms perfect followers (see
/// [`spawn_arm_follower`]) and both grippers half open, and wait for the
/// first limb_states snapshot, which says that streaming began.
async fn start_with_arm_followers() -> peppygen::Result<(Harness, ArmFollower, ArmFollower)> {
    start_with_arm_followers_off_by(MODEL, NO_STANDING_ERROR, NO_STANDING_ERROR).await
}

/// Start the node on a robot of `model` as [`start_with_arm_followers`] does,
/// the left arm standing `left_error` off each setpoint and the right arm
/// `right_error`.
async fn start_with_arm_followers_off_by(
    model: &str,
    left_error: [f64; 7],
    right_error: [f64; 7],
) -> peppygen::Result<(Harness, ArmFollower, ArmFollower)> {
    let (mut harness, mocks) = start_ready_vacant(params(), model).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let left = spawn_left_arm_follower_off_by(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
        left_error,
    );
    let right = spawn_right_arm_follower_off_by(
        mocks.deps.right_arm.joint_states,
        mocks.deps.right_arm.joint_setpoints,
        right_error,
    );
    pump_gripper_at!(
        mocks.deps.left_gripper.gripper_states,
        peppygen::consumed_topics::left_gripper::gripper_states,
        0.5
    );
    pump_gripper_at!(
        mocks.deps.right_gripper.gripper_states,
        peppygen::consumed_topics::right_gripper::gripper_states,
        0.5
    );
    next_snapshot(&mut harness).await?;
    Ok((harness, left, right))
}

/// The arrays of the path through [`BOTH_ARMS_WAYPOINTS`] through both
/// arms' joints, the right arm's first.
fn right_first(waypoints: &[([f64; 7], [f64; 7])]) -> Vec<Vec<f64>> {
    waypoints
        .iter()
        .map(|(left, right)| [*right, *left].concat())
        .collect()
}

/// A goal of both arms through [`BOTH_ARMS_WAYPOINTS`], naming the right arm
/// first.
fn both_arms_path() -> execute_joint_path::GoalRequestData {
    let (left, right): (Vec<[f64; 7]>, Vec<[f64; 7]>) = BOTH_ARMS_WAYPOINTS.into_iter().unzip();
    joint_path(
        vec![path_arm("right_arm", &right), path_arm("left_arm", &left)],
        0.0,
    )
}

/// Both arms through one path of two waypoints: from the tick they leave
/// HOME, every tick the two arms' governed setpoints, together, lie on the
/// rounded path through both arms' joints, so the arms pass each waypoint
/// together; they reach the last waypoint on the same tick; and the result
/// gives both arms' joints in the order of the goal's arms.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_arms_move_along_one_path_and_reach_each_waypoint_together() -> peppygen::Result<()> {
    let (harness, left, right) = start_with_arm_followers().await?;

    let data = complete_joint_path(&harness, &both_arms_path()).await?;
    let (left_end, right_end) = BOTH_ARMS_WAYPOINTS[1];
    let names: Vec<&str> = data.arms.iter().map(|arm| arm.arm_name.as_str()).collect();
    assert_eq!(names, ["right_arm", "left_arm"]);
    for (arm, end) in data.arms.iter().zip([right_end, left_end]) {
        assert_all_close(
            "final_joint_positions",
            &arm.final_joint_positions,
            &end,
            SETTLE_TOLERANCE_RAD,
        );
    }
    // From the tick the arms leave HOME, which both do on the path's first
    // step: each follower's trail starts at the first setpoint it received.
    let moving = |received: Vec<[f64; 7]>, home: [f64; 7]| -> Vec<[f64; 7]> {
        received.into_iter().skip_while(|q| *q == home).collect()
    };
    let left_trail = moving(left.received().await, left_home());
    let right_trail = moving(right.received().await, right_home());
    let together: Vec<Vec<f64>> = right_trail
        .iter()
        .zip(&left_trail)
        .map(|(right, left)| [*right, *left].concat())
        .collect();
    let start = [right_home(), left_home()].concat();
    let corners: Vec<Vec<f64>> = std::iter::once(start.clone())
        .chain(right_first(&BOTH_ARMS_WAYPOINTS))
        .collect();
    assert_on_rounded_path(
        &together,
        &rounded_path(&start, &right_first(&BOTH_ARMS_WAYPOINTS)),
        &corners,
    );
    let arrived = |trail: &[[f64; 7]], end: &[f64; 7]| {
        trail.iter().position(|q| distance_between(q, end) < 1e-9)
    };
    assert_eq!(
        arrived(&left_trail, &left_end),
        arrived(&right_trail, &right_end)
    );
    assert!(
        arrived(&left_trail, &left_end).is_some(),
        "the arms reach the end"
    );
    harness.shutdown().await
}

/// A path of both arms whose expected start lies past the start tolerance of
/// either arm fails with `precondition_failed` before either arm moves,
/// naming the arm and its joint.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_expected_start_of_either_arm_off_its_tolerance_fails_the_path_before_either_moves()
-> peppygen::Result<()> {
    let (harness, left, right) = start_with_arm_followers().await?;

    // The second joints run the other way on the two arms, so each start
    // stays inside its arm's limits.
    let shoulder_by = |home: [f64; 7], by: f64| {
        let mut q = home;
        q[1] += by;
        q
    };
    let off_starts = [
        ((shoulder_by(left_home(), -0.2), right_home()), "left_arm"),
        ((left_home(), shoulder_by(right_home(), 0.2)), "right_arm"),
    ];
    for ((left_start, right_start), arm) in off_starts {
        let mut goal = both_arms_path();
        goal.arms[0].expected_start_joint_positions = Some(right_start.to_vec());
        goal.arms[1].expected_start_joint_positions = Some(left_start.to_vec());
        let failure = fail_joint_path(&harness, &goal).await?;
        assert_eq!(
            failure,
            execute_joint_path::Failure::new(
                execute_joint_path::FailureKind::PreconditionFailed,
                format!(
                    "{arm} stands 0.200 rad from expected_start_joint_positions at joint 2, past \
                     the 0.010 rad start tolerance; plan the path from where the arm stands"
                )
            )
        );
    }
    for (arm, follower, home) in [
        ("left", &left, left_home()),
        ("right", &right, right_home()),
    ] {
        assert!(
            follower.received().await.iter().all(|q| *q == home),
            "the {arm} arm moved"
        );
    }
    harness.shutdown().await
}

// --- Leaving the stop distance ---------------------------------------------

/// Both arms with the elbow bent square, the pose the paths that leave the
/// stop distance start from.
const ELBOW_SQUARE: [f64; 7] = [0.0, 0.0, 0.0, std::f64::consts::FRAC_PI_2, 0.0, 0.0, 0.0];

/// How far the left arm stands off each setpoint in the tests that hold it
/// at the stop distance: 1 mrad on at its third joint, which turns its hand
/// in toward the right arm from [`ELBOW_SQUARE`].
const LEFT_STANDS_IN: [f64; 7] = [0.0, 0.0, 1e-3, 0.0, 0.0, 0.0, 0.0];

/// How far the right arm stands off each setpoint in those tests: 1 mrad
/// back at its third joint, which turns its hand in toward the left arm.
const RIGHT_STANDS_IN: [f64; 7] = [0.0, 0.0, -1e-3, 0.0, 0.0, 0.0, 0.0];

/// [`ELBOW_SQUARE`] with the third joint at `j3`.
fn square_turned(j3: f64) -> [f64; 7] {
    let mut q = ELBOW_SQUARE;
    q[2] = j3;
    q
}

/// The command the node holds `arm` at once the move that brought it there
/// has ended: the first setpoint the arm receives twice in a row. While the
/// collision guard holds a move short, the held command creeps on by less
/// each tick; once the move ends, the command stands still.
async fn held_command(arm: &ArmFollower) -> [f64; 7] {
    let mut followed = arm.followed.clone();
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        if let [.., last, next] = arm.recorded()[..]
            && last == next
        {
            return next;
        }
        tokio::time::timeout_at(deadline, followed.changed())
            .await
            .expect("the arm's command never stood still")
            .expect("the follower runs");
    }
}

/// Start the node on v2 with the robot ready, the left arm standing
/// `left_error` off each setpoint and the right arm `right_error`
/// ([`start_with_arm_followers_off_by`]); bring both arms to
/// [`ELBOW_SQUARE`] on one path; then send the left hand in toward the right
/// arm at its third joint, where the collision guard holds the left arm's
/// command at the stop distance and the move fails with `timeout`. Gives the
/// harness, both followers and the left arm's held command.
async fn start_with_the_left_arm_held_at_the_stop_distance(
    left_error: [f64; 7],
    right_error: [f64; 7],
) -> peppygen::Result<(Harness, ArmFollower, ArmFollower, [f64; 7])> {
    let (harness, left, right) =
        start_with_arm_followers_off_by(V2, left_error, right_error).await?;
    let both_square = joint_path(
        vec![
            path_arm("left_arm", &[ELBOW_SQUARE]),
            path_arm("right_arm", &[ELBOW_SQUARE]),
        ],
        0.0,
    );
    complete_joint_path(&harness, &both_square).await?;
    match left_arm_joint_move(&harness, square_turned(1.2), 1.0).await? {
        move_arm_joints::ResultOutcome::Failed(failure) => assert_eq!(
            failure.kind,
            move_arm_joints::FailureKind::Timeout,
            "{}",
            failure.message
        ),
        other => panic!("the guard holds the left hand short of the right arm: {other:?}"),
    }
    let held = held_command(&left).await;
    assert!(
        held[2] > 0.3 && held[2] < 1.1,
        "the guard holds the left arm on its way in: {held:?}"
    );
    Ok((harness, left, right, held))
}

/// An arm the collision guard holds at the stop distance leaves it on a
/// joint path. The left arm, sent in toward the right arm, stands 1 mrad
/// further in than its held command, so it measures inside the stop
/// distance: a path from there further in fails with `unreachable` before
/// the arm moves, its command left where the guard held it, and a path back
/// out completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_leaves_the_stop_distance_the_guard_holds_an_arm_at() -> peppygen::Result<()> {
    let (harness, left, _right, held) =
        start_with_the_left_arm_held_at_the_stop_distance(LEFT_STANDS_IN, NO_STANDING_ERROR)
            .await?;

    let before = left.received().await.len();
    let further_in = left_joint_path(&[square_turned(held[2] + 0.2)], 0.0);
    let failure = fail_joint_path(&harness, &further_in).await?;
    assert_eq!(
        failure.kind,
        execute_joint_path::FailureKind::Unreachable,
        "{}",
        failure.message
    );
    assert!(
        failure.message.contains("stop distance"),
        "{}",
        failure.message
    );
    assert!(
        left.received().await[before..].iter().all(|q| *q == held),
        "the refused path moved the left arm's command off where the guard held it"
    );

    let data = complete_joint_path(&harness, &left_joint_path(&[ELBOW_SQUARE], 0.0)).await?;
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &ELBOW_SQUARE,
        SETTLE_TOLERANCE_RAD,
    );
    harness.shutdown().await
}

/// The other arm leaves the stop distance the collision guard holds an arm
/// at on a joint path of its own: with the left arm held there, the right
/// arm, standing 1 mrad in toward the left arm, turns its hand away along a
/// path of the right arm alone, which completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_of_the_other_arm_leaves_the_stop_distance_an_arm_is_held_at()
-> peppygen::Result<()> {
    let (harness, _left, _right, _held) =
        start_with_the_left_arm_held_at_the_stop_distance(LEFT_STANDS_IN, RIGHT_STANDS_IN).await?;

    let away = [square_turned(0.3), square_turned(0.6)];
    let data = complete_joint_path(
        &harness,
        &joint_path(vec![path_arm("right_arm", &away)], 0.0),
    )
    .await?;
    assert_all_close(
        "final_joint_positions",
        &data.arms[0].final_joint_positions,
        &away[1],
        SETTLE_TOLERANCE_RAD,
    );
    harness.shutdown().await
}

/// A joint path of both arms leaves the stop distance the collision guard
/// holds an arm at: with the left arm held there and both arms standing 1
/// mrad in toward each other, a path of both arms that keeps the left arm
/// where it stands and turns the right hand away completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_joint_path_of_both_arms_leaves_the_stop_distance_an_arm_is_held_at()
-> peppygen::Result<()> {
    let (harness, left, _right, _held) =
        start_with_the_left_arm_held_at_the_stop_distance(LEFT_STANDS_IN, RIGHT_STANDS_IN).await?;

    let left_stands = left.stands().await;
    let away = square_turned(0.6);
    let data = complete_joint_path(
        &harness,
        &joint_path(
            vec![
                path_arm("left_arm", &[left_stands]),
                path_arm("right_arm", &[away]),
            ],
            0.0,
        ),
    )
    .await?;
    assert_all_close(
        "final_joint_positions",
        &data.arms[1].final_joint_positions,
        &away,
        SETTLE_TOLERANCE_RAD,
    );
    harness.shutdown().await
}

/// Waits for the fault that ends the node and gives its reason with each error it
/// comes from.
async fn fault_reason(harness: &Harness, fault: &control_core::fault::Fault) -> String {
    tokio::time::timeout(
        DEADLINE,
        harness.node_runner().cancellation_token().cancelled(),
    )
    .await
    .expect("the fault shuts the node down");
    let reason = fault.take().expect("the node ends with a fault");
    std::iter::successors(Some(reason.as_ref() as &dyn std::error::Error), |&error| {
        error.source()
    })
    .map(ToString::to_string)
    .collect::<Vec<_>>()
    .join(": ")
}

/// A backbone whose robot's initializer names a model of other arms ends with a
/// fault that names the served model and the models the backbone drives.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_backbone_whose_initializer_serves_a_model_it_does_not_drive_ends() -> peppygen::Result<()>
{
    let (harness, mocks, fault) = helpers::start(Config {
        parameters: Some(params()),
        collision_ctrl_vacant: true,
        perception_geometry_vacant: true,
        ..Default::default()
    })
    .await?;
    answer_robot_identity(&mocks, "so101").await?;
    let reason = fault_reason(&harness, &fault).await;
    assert!(
        reason.starts_with("the model the robot's initializer serves: model so101 describes")
            && reason.ends_with("the models of that shape are \"openarm_v1\" and \"openarm_v2\""),
        "{reason}"
    );
    harness.shutdown().await
}

/// A backbone whose robot's initializer serves the description of another
/// build of the model ends with a fault that names both descriptions.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_backbone_whose_initializer_serves_another_description_ends() -> peppygen::Result<()> {
    let (harness, mocks, fault) = helpers::start(Config {
        parameters: Some(params()),
        collision_ctrl_vacant: true,
        perception_geometry_vacant: true,
        ..Default::default()
    })
    .await?;
    let other = "0".repeat(64);
    answer_identity(&mocks, MODEL).await?;
    answer_description(&mocks, MODEL, Some(&other)).await?;
    let reason = fault_reason(&harness, &fault).await;
    let built = robot_description::model(MODEL)
        .expect("a bundled model")
        .digest();
    assert_eq!(
        reason,
        format!(
            "the robot's initializer serves the description {other} of {MODEL}, and this \
             backbone was built with {built}: build the backbone and the initializer from one \
             public-peppy-libs commit"
        )
    );
    harness.shutdown().await
}

// ---- Placement by the robot's tree --------------------------------------------

/// The robot frame of the tests' base standing at `x, y` (m) on the floor of
/// odom, turned by `yaw` (rad) about +z.
fn base_in_odom(x: f64, y: f64, yaw: f64) -> srs_model::nalgebra::Isometry3<f64> {
    srs_model::nalgebra::Isometry3::new(
        srs_model::nalgebra::Vector3::new(x, y, 0.0),
        srs_model::nalgebra::Vector3::new(0.0, 0.0, yaw),
    )
}

/// Publishes on the other_transforms link, as a base's odometry does, the robot frame at
/// `base` in odom, measured at `at`; every message of the tests' base starts
/// at `started`.
async fn publish_base(
    other_transforms: &peppygen::mock::deps::other_transforms::Mock,
    started: SystemTime,
    at: SystemTime,
    base: &srs_model::nalgebra::Isometry3<f64>,
) -> peppygen::Result<()> {
    use peppygen::consumed_topics::other_transforms::transforms;

    let (position, orientation) = pose_arrays(base);
    other_transforms
        .transforms
        .publish(&transforms::Message {
            timestamp: at,
            transforms: vec![transforms::MessageTransformsItem {
                frame: "odom".to_string(),
                child_frame: robot_frame(),
                position,
                orientation,
            }],
            start_timestamp: started,
        })
        .await
}

/// A move_arm target in `frame` at `timestamp`, or at the latest time for
/// none, at `pose`.
fn target_at(
    frame: &str,
    timestamp: Option<SystemTime>,
    pose: &srs_model::nalgebra::Isometry3<f64>,
) -> MoveArmTarget {
    let (position, orientation) = pose_arrays(pose);
    MoveArmTarget {
        frame: Some(frame.to_string()),
        timestamp,
        position,
        orientation: Some(orientation),
    }
}

/// A move_arm goal of the left arm to `target`, at the tests' settle.
fn left_arm_goal_to(
    target: MoveArmTarget,
) -> peppygen::fixtures::exposed_actions::limb_motion::move_arm::GoalRequestData {
    peppygen::fixtures::exposed_actions::limb_motion::move_arm::GoalRequestData {
        arm_name: "left_arm".to_string(),
        target,
        duration_s: 0.0,
        settle_position_tolerance_m: SETTLE_POSITION_TOLERANCE_M,
        settle_orientation_tolerance_rad: SETTLE_ORIENTATION_TOLERANCE_RAD,
        settle_timeout_s: SETTLE_TIMEOUT_S,
        contact_gap_m: None,
    }
}

/// The node with the robot ready, the left arm a perfect follower, the right
/// arm at home and both grippers half open, and its tree holding the tests'
/// base at `base_then` at `then` and at `base_now` at `now`, both measured
/// before the call: the node and the publisher of its tree, the left arm's
/// follower, and the first snapshot of the node.
async fn start_on_a_moving_base(
    then: SystemTime,
    base_then: &srs_model::nalgebra::Isometry3<f64>,
    now: SystemTime,
    base_now: &srs_model::nalgebra::Isometry3<f64>,
) -> peppygen::Result<(
    Harness,
    peppygen::mock::deps::other_transforms::Mock,
    watch::Receiver<[f64; 7]>,
    peppygen::fixtures::emitted_topics::limb_state::limb_states::Message,
)> {
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    let followed = spawn_left_arm_follower(
        mocks.deps.left_arm.joint_states,
        mocks.deps.left_arm.joint_setpoints,
    )
    .followed;
    pump_right_arm_and_grippers!(mocks);
    // A snapshot comes once the node runs for the robot's model, which it
    // starts after it subscribed to its tree.
    let snapshot = next_snapshot(&mut harness).await?;
    let other_transforms = mocks
        .deps
        .other_transforms
        .into_iter()
        .next()
        .expect("the other_transforms link binds one publisher");
    publish_base(&other_transforms, then, then, base_then).await?;
    publish_base(&other_transforms, then, now, base_now).await?;
    // A point in the robot frame at `now` is placed once the tree holds the
    // base at `now`, which arrives after the base at `then`.
    let probe = points_in(Some(&robot_frame()), Some(now), &[[0.3, 0.0, 0.45]]);
    check_positions::poll(&harness, &probe, DEADLINE).await?;
    Ok((harness, other_transforms, followed, snapshot))
}

/// Against a tree whose odom to robot frame moves between a pose's time and
/// its goal's acceptance, the backbone places a pose given in odom, and the
/// same pose in the robot frame with the timestamp of that time, at one place
/// in odom, and a robot-frame pose with no timestamp where the robot frame
/// stands at acceptance: each goal ends with the grasp point at that place,
/// as the result's final pose in the robot frame says. check_positions places
/// the points of a request the same way, points with no frame as points in
/// the robot frame, and a robot-frame point with no timestamp stays where the
/// robot frame stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_goal_is_placed_where_its_frame_stood_at_its_time_as_the_base_moves()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;
    use peppygen::fixtures::exposed_services::workspace::check_positions;
    use srs_model::nalgebra::Isometry3;

    let now = SystemTime::now() - Duration::from_secs(1);
    let then = now - Duration::from_secs(2);
    let base_then = base_in_odom(-0.05, 0.02, -0.1);
    let base_now = base_in_odom(0.10, 0.05, 0.2);
    let (harness, _other_transforms, _followed, snapshot) =
        start_on_a_moving_base(then, &base_then, now, &base_now).await?;

    // The place the goals name: 2 cm above the left grasp point, where the
    // robot frame stands at acceptance; in odom, and in the robot frame as it
    // stood at `then`.
    let (start, orientation) = grasp_point_of(&snapshot, 0);
    let in_robot = contract_pose([start[0], start[1], start[2] + 0.02], orientation);
    let in_odom = base_now * in_robot;
    let in_robot_then = base_then.inverse() * in_odom;
    assert!(
        (in_robot_then.translation.vector - in_robot.translation.vector).norm() > 0.05,
        "the base moves far enough between the two times to tell the places apart"
    );

    let (place, place_orientation) = pose_arrays(&in_robot);
    let check = async |frame: Option<&str>, timestamp, pose: &Isometry3<f64>| {
        let request = points_in(frame, timestamp, &[pose_arrays(pose).0]);
        let checked = check_positions::poll(&harness, &request, DEADLINE).await?;
        let [result] = <[_; 1]>::try_from(checked.results).expect("one result for one point");
        peppygen::Result::Ok(result)
    };
    let odom_latest = check(Some("odom"), None, &in_odom).await?;
    let odom_then = check(Some("odom"), Some(then), &in_odom).await?;
    let robot_then = check(Some(&robot_frame()), Some(then), &in_robot_then).await?;
    let no_frame_then = check(None, Some(then), &in_robot_then).await?;
    let robot_latest = check(Some(&robot_frame()), None, &in_robot_then).await?;
    for (what, result) in [
        ("odom at the latest time", &odom_latest),
        ("odom at then", &odom_then),
        ("robot frame at then", &robot_then),
        ("no frame, the robot frame, at then", &no_frame_then),
    ] {
        assert_all_close(what, &result.position, &place, 1e-9);
        assert_eq!(result.frame, robot_frame(), "{what}");
        assert_eq!(
            result.timestamp,
            Some(now),
            "{what}: the robot frame's place at the latest time"
        );
    }
    assert_all_close(
        "robot frame at the latest time",
        &robot_latest.position,
        &pose_arrays(&in_robot_then).0,
        1e-9,
    );

    for (what, target) in [
        (
            "robot frame at then",
            target_at(&robot_frame(), Some(then), &in_robot_then),
        ),
        ("odom at the latest time", target_at("odom", None, &in_odom)),
        (
            "robot frame at the latest time",
            target_at(&robot_frame(), None, &in_robot),
        ),
    ] {
        let goal = move_arm::send_goal(
            &harness,
            &left_arm_goal_to(target),
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        assert!(goal.accepted, "{what}: goal refused: {:?}", goal.refusal);
        let data = match goal.get_result(DEADLINE).await?.outcome {
            move_arm::ResultOutcome::Completed(data) => data,
            other => panic!("{what}: the goal did not complete: {other:?}"),
        };
        assert_eq!(data.final_pose.frame, robot_frame(), "{what}");
        assert_all_close(
            &format!("{what} final_pose position"),
            &data.final_pose.position,
            &place,
            SETTLE_POSITION_TOLERANCE_M,
        );
        assert_all_close(
            &format!("{what} final_pose orientation"),
            &data.final_pose.orientation,
            &place_orientation,
            SETTLE_ORIENTATION_TOLERANCE_RAD,
        );
    }
    harness.shutdown().await
}

/// A goal in a frame the backbone's tree does not hold is refused with
/// unknown_frame, and one in the robot frame at a time older than the tree's
/// window with extrapolation, each when the backbone decides on the goal,
/// before the arm moves; a plan check and a check of points the tree cannot
/// place get the same kind as an error reply, naming what they could not
/// place. A target and points with no frame lie in the robot frame, so at a
/// time older than the window they get extrapolation too. A check of an
/// empty list of points gets `rejected` before its frame is placed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_goal_the_tree_cannot_place_is_refused_before_the_arm_moves() -> peppygen::Result<()> {
    use helpers::params::CACHE_WINDOW_S;
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let now = SystemTime::now() - Duration::from_secs(1);
    let then = now - Duration::from_secs(2);
    let base = base_in_odom(0.10, 0.05, 0.2);
    let (mut harness, _other_transforms, followed, snapshot) =
        start_on_a_moving_base(then, &base, now, &base).await?;
    let held = *followed.borrow();
    let (start, orientation) = grasp_point_of(&snapshot, 0);
    let lifted = [start[0], start[1], start[2] + 0.02];
    let before_the_window = now - Duration::from_secs_f64(CACHE_WINDOW_S + 5.0);
    let lifted_in = |frame: Option<&str>, timestamp| MoveArmTarget {
        frame: frame.map(str::to_owned),
        timestamp,
        position: lifted,
        orientation: Some(orientation),
    };

    for (target, kind, cause) in [
        (
            lifted_in(Some("nowhere"), None),
            move_arm::FailureKind::UnknownFrame,
            "the target: no transform of the tree names the frame nowhere",
        ),
        (
            lifted_in(Some(&robot_frame()), Some(before_the_window)),
            move_arm::FailureKind::Extrapolation,
            "the target: the transform ",
        ),
        (
            lifted_in(None, Some(before_the_window)),
            move_arm::FailureKind::Extrapolation,
            "the target: the transform ",
        ),
    ] {
        let goal = move_arm::send_goal(
            &harness,
            &left_arm_goal_to(target),
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        let refusal = goal
            .refusal
            .expect("a goal the tree cannot place is refused");
        assert_eq!(refusal.kind, kind, "{}", refusal.message);
        assert!(refusal.message.starts_with(cause), "{}", refusal.message);
    }

    let check_in = |frame: Option<&str>, timestamp| check_arm_move::RequestData {
        arm_name: "left_arm".to_string(),
        target: CheckArmMoveTarget {
            frame: frame.map(str::to_owned),
            timestamp,
            position: lifted,
            orientation: Some(orientation),
        },
        duration_s: 0.0,
    };
    for (check, kind) in [
        (
            check_in(Some("nowhere"), None),
            check_arm_move::FailureKind::UnknownFrame,
        ),
        (
            check_in(None, Some(before_the_window)),
            check_arm_move::FailureKind::Extrapolation,
        ),
    ] {
        let reply = error_reply(
            check_arm_move::poll(&harness, &check, DEADLINE).await,
            check_arm_move::Failure::of,
        );
        assert_eq!(reply.kind, kind, "{}", reply.message);
    }
    let old_points = points_in(None, Some(before_the_window), &[[0.3, 0.0, 0.45]]);
    let reply = error_reply(
        check_positions::poll(&harness, &old_points, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        reply.kind,
        check_positions::FailureKind::Extrapolation,
        "{}",
        reply.message
    );
    let points = points_in(Some("nowhere"), None, &[[0.3, 0.0, 0.45]]);
    let reply = error_reply(
        check_positions::poll(&harness, &points, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(reply.kind, check_positions::FailureKind::UnknownFrame);
    assert!(
        reply
            .message
            .starts_with("the points: no transform of the tree names the frame nowhere"),
        "{}",
        reply.message
    );
    let no_points = points_in(Some("nowhere"), None, &[]);
    let reply = error_reply(
        check_positions::poll(&harness, &no_points, DEADLINE).await,
        check_positions::Failure::of,
    );
    assert_eq!(
        reply,
        check_positions::Failure::new(
            check_positions::FailureKind::Rejected,
            "points must hold at least one point"
        )
    );

    // The coordinator streams on: every setpoint since holds the arm where it
    // stood.
    next_snapshot(&mut harness).await?;
    assert_eq!(*followed.borrow(), held, "the arm moved for a refused goal");
    harness.shutdown().await
}

/// The backbone takes the transforms of the joints it measures into its own
/// tree as it publishes them: with the robot's initializer's fixed joints on
/// the other_transforms link, a point at the origin of an arm's grasp link at the
/// latest time is placed where limb_states reports that arm's grasp point.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_point_in_a_link_the_backbone_measures_is_placed_by_the_transforms_it_publishes()
-> peppygen::Result<()> {
    use peppygen::consumed_topics::other_transforms::static_transforms;
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    let (mut harness, mocks) = start_ready_vacant(params(), MODEL).await?;
    pump_is_ready(
        mocks.deps.robot_init.is_ready,
        Arc::new(AtomicBool::new(true)),
    );
    pump_arm_at_home!(
        mocks.deps.left_arm.joint_states,
        peppygen::consumed_topics::left_arm::joint_states,
        left_home(),
    );
    pump_right_arm_and_grippers!(mocks);
    let snapshot = next_snapshot(&mut harness).await?;
    let fixed = description(MODEL)
        .fixed_transforms()
        .into_iter()
        .map(|transform| {
            let (position, orientation) = pose_arrays(&transform.pose);
            static_transforms::MessageTransformsItem {
                frame: transform.parent.to_owned(),
                child_frame: transform.child.to_owned(),
                position,
                orientation,
            }
        })
        .collect();
    mocks.deps.other_transforms[0]
        .static_transforms
        .publish(&static_transforms::Message { transforms: fixed })
        .await?;

    let grasp_link = &description(MODEL).arms()[0].grasp_link;
    let answer = check_positions::poll(
        &harness,
        &points_in(Some(grasp_link), None, &[[0.0; 3]]),
        DEADLINE,
    )
    .await?;
    let (reported, _orientation) = grasp_point_of(&snapshot, 0);
    assert_all_close(
        &format!("the origin of {grasp_link}"),
        &answer.results[0].position,
        &reported,
        1e-9,
    );
    harness.shutdown().await
}

// --- Simulated time ----------------------------------------------------------

/// The launchers' control rate, which the tests on a simulation clock run at.
const LAUNCHED_CONTROL_RATE_HZ: u32 = 100;

/// One step of the loop at [`LAUNCHED_CONTROL_RATE_HZ`].
const STEP: Duration = Duration::from_millis(10);

/// One tick of a simulator that renders 60 frames a simulated second, as
/// Isaac does: coarser than a step.
const SIXTIETH: Duration = Duration::from_nanos(16_666_667);

/// How long a test waits for the node's first step after each tick that may
/// bring it, while the node seeds.
const BRING_UP_POLL: Duration = Duration::from_millis(100);

/// Where the tests' simulation clock starts, in nanoseconds since the epoch.
const SIMULATION_START_NS: u64 = 1_000_000_000_000;

/// How near a reading must come to a step's point for the step to be
/// reached: the rounding allowance of the instance's clock, a microsecond.
const REACHED_WITHIN: Duration = Duration::from_micros(1);

/// How many steps of the loop a tick from `from` to `to` reaches. The
/// tests' clock starts, and starts over, at a whole number of control periods,
/// and ticks a control period at a time until the loop steps, so the loop's
/// steps lie at whole control periods.
fn steps_reached(from: SystemTime, to: SystemTime) -> u128 {
    let steps_by =
        |at: SystemTime| (u128::from(nanos(at)) + REACHED_WITHIN.as_nanos()) / STEP.as_nanos();
    steps_by(to) - steps_by(from)
}

/// The node's parameters on a simulation clock: the tests' set at the
/// launchers' control rate.
fn simulated_params() -> peppygen::Parameters {
    peppygen::Parameters {
        control_rate_hz: LAUNCHED_CONTROL_RATE_HZ,
        ..params()
    }
}

/// A follower the test plays on a simulation clock: it publishes a state
/// when the test steps the clock, and hands the test every setpoint the node
/// streams to it, each with its stamp, the node's time.
struct SimFollower<T> {
    deliver: mpsc::UnboundedSender<(SystemTime, oneshot::Sender<()>)>,
    setpoints: mpsc::UnboundedReceiver<(SystemTime, T)>,
}

impl<T> SimFollower<T> {
    /// Publish one state stamped `at`, and return once it has reached the
    /// node.
    async fn deliver(&self, at: SystemTime) {
        let (sent, reached) = oneshot::channel();
        self.deliver
            .send((at, sent))
            .expect("the follower takes a delivery");
        tokio::time::timeout(DEADLINE, reached)
            .await
            .expect("the state never reached the node")
            .expect("the follower reports its state");
    }

    /// The setpoint the node streamed in its step of `at`, skipping those
    /// of earlier steps.
    async fn setpoint_at(&mut self, at: SystemTime) -> T {
        loop {
            let (stamp, setpoint) = tokio::time::timeout(DEADLINE, self.setpoints.recv())
                .await
                .expect("the node streamed no setpoint for the step")
                .expect("the follower runs");
            if stamp == at {
                return setpoint;
            }
        }
    }

    /// The setpoints the node streams until that of its step of `at`, which
    /// comes last, each with its stamp.
    async fn setpoints_until(&mut self, at: SystemTime) -> Vec<(SystemTime, T)> {
        let mut streamed = Vec::new();
        loop {
            let setpoint = tokio::time::timeout(DEADLINE, self.setpoints.recv())
                .await
                .expect("the node streamed no setpoint for the step")
                .expect("the follower runs");
            let last = setpoint.0 == at;
            streamed.push(setpoint);
            if last {
                return streamed;
            }
        }
    }

    /// Every setpoint the node streamed that the test has not read yet.
    fn setpoints_so_far(&mut self) -> Vec<(SystemTime, T)> {
        std::iter::from_fn(|| self.setpoints.try_recv().ok()).collect()
    }
}

/// Plays an arm as a follower on a simulation clock, standing at `$home`
/// ([`SimFollower`]): each state it publishes measures it at the last
/// setpoint it got, or where it stood when `$braked` was raised, as an arm
/// an object stops, or where `$places` last put it, as a simulator that
/// starts over does. `$velocities` holds the velocities of the last setpoint.
macro_rules! spawn_sim_arm {
    (
        $states:expr,
        $setpoints:expr,
        $message:path,
        $home:expr,
        $braked:expr,
        $places:expr,
        $velocities:expr $(,)?
    ) => {{
        let Paced {
            publisher: states,
            pace,
        } = $states;
        let mut setpoints = $setpoints;
        let braked: Arc<AtomicBool> = $braked;
        let mut places: mpsc::UnboundedReceiver<[f64; 7]> = $places;
        let velocities: watch::Sender<Vec<f64>> = $velocities;
        let mut positions: [f64; 7] = $home;
        let (deliver, mut deliveries) =
            mpsc::unbounded_channel::<(SystemTime, oneshot::Sender<()>)>();
        let (received, setpoints_out) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            if !matches!(states.wait_for_subscriber(PUMP_TIMEOUT).await, Ok(true)) {
                return;
            }
            use $message as message;
            let Ok(mut arrivals) = message::subscribe(pace.node()).await else {
                return;
            };
            loop {
                tokio::select! {
                    biased;
                    Some(placed) = places.recv() => positions = placed,
                    Some((at, reached)) = deliveries.recv() => {
                        let state = message::Message {
                            timestamp: at,
                            positions: positions.to_vec(),
                            velocities: vec![0.0; 7],
                            efforts: Vec::new(),
                        };
                        if !report!(states, arrivals, state) {
                            return;
                        }
                        let _ = reached.send(());
                    }
                    setpoint = setpoints.next() => match setpoint {
                        Ok(Some((_, m))) if m.positions.len() == 7 => {
                            let setpoint: [f64; 7] =
                                m.positions.try_into().expect("seven joint positions");
                            if !braked.load(Ordering::SeqCst) {
                                positions = setpoint;
                            }
                            velocities.send_replace(m.velocities);
                            if received.send((m.timestamp, setpoint)).is_err() {
                                return;
                            }
                        }
                        Ok(Some(_)) | Err(_) => {}
                        Ok(None) => return,
                    },
                }
            }
        });
        SimFollower {
            deliver,
            setpoints: setpoints_out,
        }
    }};
}

/// Plays a gripper as a follower on a simulation clock whose jaws stand at
/// the newest `$opening` ([`SimFollower`]), handing the test the opening of
/// each setpoint. `$effort` holds the effort cap of the last one.
macro_rules! spawn_sim_gripper {
    ($states:expr, $setpoints:expr, $message:path, $opening:expr, $effort:expr $(,)?) => {{
        let Paced {
            publisher: states,
            pace,
        } = $states;
        let mut setpoints = $setpoints;
        let opening: watch::Receiver<f64> = $opening;
        let effort: watch::Sender<f64> = $effort;
        let (deliver, mut deliveries) =
            mpsc::unbounded_channel::<(SystemTime, oneshot::Sender<()>)>();
        let (received, setpoints_out) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            if !matches!(states.wait_for_subscriber(PUMP_TIMEOUT).await, Ok(true)) {
                return;
            }
            use $message as message;
            let Ok(mut arrivals) = message::subscribe(pace.node()).await else {
                return;
            };
            loop {
                tokio::select! {
                    Some((at, reached)) = deliveries.recv() => {
                        let state = message::Message {
                            timestamp: at,
                            opening: *opening.borrow(),
                            effort: 0.0,
                            max_effort: 1.0,
                        };
                        if !report!(states, arrivals, state) {
                            return;
                        }
                        let _ = reached.send(());
                    }
                    setpoint = setpoints.next() => match setpoint {
                        Ok(Some((_, m))) => {
                            effort.send_replace(m.max_effort);
                            if received.send((m.timestamp, m.opening)).is_err() {
                                return;
                            }
                        }
                        Err(_) => {}
                        Ok(None) => return,
                    },
                }
            }
        });
        SimFollower {
            deliver,
            setpoints: setpoints_out,
        }
    }};
}

/// A node on the harness's simulation clock, its four followers played by
/// the test ([`SimFollower`]), every one at Home or half open but the left
/// gripper, and the leaders of the left arm and its gripper.
struct SimRig {
    harness: Harness,
    now: SystemTime,
    /// The left arm's newest setpoint and its stamp, once the node streamed
    /// one while the left arm reported.
    left_streamed: Option<(SystemTime, [f64; 7])>,
    /// The right arm's newest setpoint, once the node streamed one.
    right_streamed: Option<[f64; 7]>,
    left: SimFollower<[f64; 7]>,
    right: SimFollower<[f64; 7]>,
    left_gripper: SimFollower<f64>,
    right_gripper: SimFollower<f64>,
    leader: LeftArmLeader,
    gripper_leader: LeftGripperLeader,
    /// The right arm as the device this node writes to.
    right_device: HarnessDevice,
    left_braked: Arc<AtomicBool>,
    right_braked: Arc<AtomicBool>,
    right_places: mpsc::UnboundedSender<[f64; 7]>,
    left_jaws: watch::Sender<f64>,
    /// The velocities of the left arm's newest setpoint.
    left_velocities: watch::Receiver<Vec<f64>>,
    /// The effort cap of the left gripper's newest setpoint.
    left_effort: watch::Receiver<f64>,
}

/// Which followers publish a state as the clock steps.
#[derive(Clone, Copy, PartialEq)]
enum Deliveries {
    Every,
    AllButTheLeftArm,
    AllButTheLeftGripper,
    Nobodys,
}

impl SimRig {
    /// Boots the node ([`Self::boot`]), and returns once the node's loop has
    /// taken its first step, none of its followers moved.
    async fn start(parameters: peppygen::Parameters, left_jaws: f64) -> peppygen::Result<Self> {
        let mut rig = Self::boot(parameters, left_jaws).await?;
        rig.first_setpoints().await?;
        Ok(rig)
    }

    /// Boots the node of `parameters` on the harness's simulation clock, which
    /// has yet to tick, the left gripper's jaws standing at `left_jaws`.
    async fn boot(parameters: peppygen::Parameters, left_jaws: f64) -> peppygen::Result<Self> {
        let (harness, mocks, _fault, fleet_mock) = helpers::boot(vacant(parameters)).await?;
        helpers::serve_fleet(fleet_mock, &mocks.fleet);
        answer_robot_identity(&mocks, MODEL).await?;
        pump_is_ready(
            mocks.deps.robot_init.is_ready,
            Arc::new(AtomicBool::new(true)),
        );
        let left_braked = Arc::new(AtomicBool::new(false));
        let right_braked = Arc::new(AtomicBool::new(false));
        let (right_places, right_placed) = mpsc::unbounded_channel();
        let (left_jaws, left_opening) = watch::channel(left_jaws);
        let (velocities, left_velocities) = watch::channel(Vec::new());
        let (effort, left_effort) = watch::channel(0.0);
        Ok(Self {
            leader: link_leader!(harness, leader_left_arm::joint_setpoints),
            gripper_leader: link_leader!(harness, leader_left_gripper::gripper_setpoints),
            right_device: mocks.deps.right_arm.device.clone(),
            harness,
            now: SystemTime::UNIX_EPOCH + Duration::from_nanos(SIMULATION_START_NS),
            left_streamed: None,
            right_streamed: None,
            left: spawn_sim_arm!(
                mocks.deps.left_arm.joint_states,
                mocks.deps.left_arm.joint_setpoints,
                peppygen::consumed_topics::left_arm::joint_states,
                left_home(),
                left_braked.clone(),
                mpsc::unbounded_channel().1,
                velocities,
            ),
            right: spawn_sim_arm!(
                mocks.deps.right_arm.joint_states,
                mocks.deps.right_arm.joint_setpoints,
                peppygen::consumed_topics::right_arm::joint_states,
                right_home(),
                right_braked.clone(),
                right_placed,
                watch::channel(Vec::new()).0,
            ),
            left_gripper: spawn_sim_gripper!(
                mocks.deps.left_gripper.gripper_states,
                mocks.deps.left_gripper.gripper_setpoints,
                peppygen::consumed_topics::left_gripper::gripper_states,
                left_opening,
                effort,
            ),
            right_gripper: spawn_sim_gripper!(
                mocks.deps.right_gripper.gripper_states,
                mocks.deps.right_gripper.gripper_setpoints,
                peppygen::consumed_topics::right_gripper::gripper_states,
                watch::channel(0.5).1,
                watch::channel(0.0).0,
            ),
            left_braked,
            right_braked,
            right_places,
            left_jaws,
            left_velocities,
            left_effort,
        })
    }

    /// Step the clock, every follower reporting, until the node streams to
    /// both arms: at its start, once its clock has ticked and every follower
    /// has reported, and after a restart, once each has reported again. The
    /// left and the right arm's first setpoint, and the time of the later one.
    async fn first_setpoints(&mut self) -> peppygen::Result<([f64; 7], [f64; 7], SystemTime)> {
        let deadline = tokio::time::Instant::now() + DEADLINE;
        let (mut left, mut right) = (None, None);
        loop {
            self.tick(STEP, Deliveries::Every).await?;
            let _ = tokio::time::timeout(BRING_UP_POLL, async {
                if left.is_none() {
                    left = self.left.setpoints.recv().await;
                }
                if right.is_none() {
                    right = self.right.setpoints.recv().await;
                }
            })
            .await;
            if let (Some((left_at, left)), Some((right_at, right))) = (left, right) {
                return Ok((left, right, left_at.max(right_at)));
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the node never streamed to both arms"
            );
        }
    }

    /// Publish each follower's state that `deliveries` names, then move the
    /// clock on `by`, publishing its tick.
    async fn tick(&mut self, by: Duration, deliveries: Deliveries) -> peppygen::Result<()> {
        let delivers = |silent| deliveries != Deliveries::Nobodys && deliveries != silent;
        if delivers(Deliveries::AllButTheLeftArm) {
            self.left.deliver(self.now).await;
        }
        if delivers(Deliveries::AllButTheLeftGripper) {
            self.left_gripper.deliver(self.now).await;
        }
        if deliveries != Deliveries::Nobodys {
            self.right.deliver(self.now).await;
            self.right_gripper.deliver(self.now).await;
        }
        self.now += by;
        self.tick_at(self.now).await
    }

    /// Publish the clock's tick of `at`, a time before the last one too.
    async fn tick_at(&mut self, at: SystemTime) -> peppygen::Result<()> {
        self.now = at;
        self.harness.clock.tick(nanos(at)).await
    }

    /// Step the clock on `by`, every follower reporting, and return once the
    /// node has taken every step the tick reached: the setpoint of each to
    /// the right arm, and to the left arm while it reports, is out.
    async fn step(&mut self, by: Duration) -> peppygen::Result<()> {
        self.step_with(by, Deliveries::Every).await
    }

    /// [`Self::step`] with the followers `deliveries` names reporting.
    async fn step_with(&mut self, by: Duration, deliveries: Deliveries) -> peppygen::Result<()> {
        let before = self.now;
        self.tick(by, deliveries).await?;
        for _ in 0..steps_reached(before, self.now) {
            if deliveries != Deliveries::AllButTheLeftArm {
                let setpoint = self.left.setpoint_at(self.now).await;
                self.left_streamed = Some((self.now, setpoint));
            }
            self.right_streamed = Some(self.right.setpoint_at(self.now).await);
        }
        Ok(())
    }

    /// Step the clock a control period at a time, every follower reporting,
    /// until `ended` finishes, at most `steps` steps.
    async fn step_until<T>(
        &mut self,
        ended: &tokio::task::JoinHandle<T>,
        steps: usize,
    ) -> peppygen::Result<()> {
        for _ in 0..steps {
            if ended.is_finished() {
                return Ok(());
            }
            self.step(STEP).await?;
        }
        assert!(ended.is_finished(), "the goal ran past {steps} steps");
        Ok(())
    }

    /// The time of the node's next proximity readout at a time that `wanted`
    /// picks.
    async fn proximity_readout(
        &mut self,
        wanted: impl Fn(SystemTime) -> bool,
    ) -> peppygen::Result<SystemTime> {
        let readouts = &mut self.harness.emitted.collision_status_collision_status;
        loop {
            let readout = tokio::time::timeout(DEADLINE, readouts.next())
                .await
                .expect("the node reads out the proximity")?
                .expect("collision_status subscription open");
            if wanted(readout.timestamp) {
                return Ok(readout.timestamp);
            }
        }
    }

    /// Publish the left arm's leader command at `positions`, stamped now.
    async fn lead(&self, positions: [f64; 7]) -> peppygen::Result<()> {
        self.leader
            .setpoints
            .publish(
                &peppygen::consumed_topics::leader_left_arm::joint_setpoints::Message {
                    timestamp: self.now,
                    positions: positions.to_vec(),
                    velocities: Vec::new(),
                    efforts: Vec::new(),
                },
            )
            .await
    }

    /// Publish the left gripper's leader command of `opening`, stamped now.
    async fn lead_gripper(&self, opening: f64) -> peppygen::Result<()> {
        self.gripper_leader
            .setpoints
            .publish(
                &peppygen::consumed_topics::leader_left_gripper::gripper_setpoints::Message {
                    timestamp: self.now,
                    opening,
                    max_effort: 0.0,
                },
            )
            .await
    }
}

/// Send a `move_arm_joints` goal for the left arm to `target` over
/// `duration_s` with no contact check, settling within `settle_timeout_s`,
/// assert that the node accepts it, and wait for how it ends on a task of its
/// own.
async fn sent_left_joint_move(
    harness: &Harness,
    target: [f64; 7],
    duration_s: f64,
    settle_timeout_s: f64,
) -> peppygen::Result<tokio::task::JoinHandle<peppygen::Result<move_arm_joints::ResultOutcome>>> {
    sent_left_joint_move_within(harness, target, duration_s, settle_timeout_s, None).await
}

/// [`sent_left_joint_move`] with the contact gap `contact_gap_m`, if any.
async fn sent_left_joint_move_within(
    harness: &Harness,
    target: [f64; 7],
    duration_s: f64,
    settle_timeout_s: f64,
    contact_gap_m: Option<f64>,
) -> peppygen::Result<tokio::task::JoinHandle<peppygen::Result<move_arm_joints::ResultOutcome>>> {
    let goal = move_arm_joints::send_goal(
        harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: target,
            duration_s,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s,
            contact_gap_m,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    Ok(tokio::spawn(async move {
        Ok(goal.get_result(DEADLINE).await?.outcome)
    }))
}

/// Followers that report every step keep their limbs fresh, and a move on
/// one runs to its end on the simulation clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn follower_states_one_tick_apart_stay_fresh_and_a_move_runs() -> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.5, SETTLE_TIMEOUT_S).await?;
    rig.step_until(&ended, 200).await?;
    let outcome = ended.await.expect("the goal's wait runs")?;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    rig.harness.shutdown().await
}

/// A contact is judged between a state of the follower and the setpoint of
/// that time. Here the left arm reports on every fifth step only, and between
/// two reports its command moves on by more than the contact gap. A move of
/// the free arm settles, and one of a braked arm ends on contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_move_between_late_states_ends_on_contact_for_a_blocked_arm_alone() -> peppygen::Result<()>
{
    const GAP_M: f64 = 0.003;
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    for (target, braked) in [(left_elbow_bent(), false), (left_home(), true)] {
        rig.left_braked.store(braked, Ordering::SeqCst);
        let ended =
            sent_left_joint_move_within(&rig.harness, target, 0.0, SETTLE_TIMEOUT_S, Some(GAP_M))
                .await?;
        for k in 0..500 {
            if ended.is_finished() {
                break;
            }
            if k % 5 == 0 {
                rig.step(STEP).await?;
                continue;
            }
            rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
            // The arm stands on this setpoint before it reports next.
            rig.left.setpoint_at(rig.now).await;
        }
        assert!(ended.is_finished(), "the move ran past 500 steps");
        assert_eq!(completed_on_contact(ended).await?, braked);
    }
    rig.harness.shutdown().await
}

/// Whether the move whose end `ended` waits for completed on contact.
async fn completed_on_contact(
    ended: tokio::task::JoinHandle<peppygen::Result<move_arm_joints::ResultOutcome>>,
) -> peppygen::Result<bool> {
    match ended.await.expect("the goal's wait runs")? {
        move_arm_joints::ResultOutcome::Completed(result) => Ok(result.ended_on_contact),
        other => panic!("the move did not complete: {other:?}"),
    }
}

/// How far (m) the left arm's grasp points at the joints `a` and `b` stand
/// apart.
fn left_grasp_points_apart_m(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    let arm = v1_left_arm();
    let grasp_point = |q| arm.root_ee_pose(q).translation.vector;
    (grasp_point(a) - grasp_point(b)).norm()
}

/// A guarded move of the left arm on a simulation clock that an object stops,
/// its follower reporting on every step so far, and its last setpoint a step
/// short of standing past the contact gap [`GUARDED_GAP_M`] from the arm.
struct BlockedMove {
    ended: tokio::task::JoinHandle<peppygen::Result<move_arm_joints::ResultOutcome>>,
    /// Where the arm stands.
    stood: [f64; 7],
    /// How far (m) the grasp point is commanded on each step: at 0.05 m/s,
    /// half a millimeter.
    step_m: f64,
}

/// The contact gap of a [`BlockedMove`].
const GUARDED_GAP_M: f64 = 0.015;

impl BlockedMove {
    async fn start(rig: &mut SimRig) -> peppygen::Result<Self> {
        let ended = sent_left_joint_move_within(
            &rig.harness,
            left_elbow_bent(),
            4.5,
            SETTLE_TIMEOUT_S,
            Some(GUARDED_GAP_M),
        )
        .await?;
        let newest = |rig: &SimRig| {
            rig.left_streamed
                .expect("the node streams to the left arm")
                .1
        };
        rig.step(STEP).await?;
        while newest(rig)[3] < left_home()[3] + 0.1 {
            rig.step(STEP).await?;
        }
        rig.left_braked.store(true, Ordering::SeqCst);
        let stood = newest(rig);
        let mut past_m = 0.0;
        loop {
            rig.step(STEP).await?;
            let now_past_m = left_grasp_points_apart_m(&newest(rig), &stood);
            let step_m = now_past_m - past_m;
            past_m = now_past_m;
            assert!((0.0..0.0006).contains(&step_m), "{step_m} m on a step");
            if past_m + step_m > GUARDED_GAP_M {
                assert!(past_m <= GUARDED_GAP_M);
                return Ok(Self {
                    ended,
                    stood,
                    step_m,
                });
            }
        }
    }
}

/// An arm that an object blocks and whose reports then stop, the last one
/// coming again and again, ends its move on contact before its follower goes
/// stale: the command does not stay out past the gap.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_blocked_arm_whose_reports_stop_ends_its_move_on_contact() -> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let BlockedMove { ended, .. } = BlockedMove::start(&mut rig).await?;
    let last_report = rig.now - STEP;
    for _ in 0..12 {
        rig.left.deliver(last_report).await;
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    }
    assert!(completed_on_contact(ended).await?);
    rig.harness.shutdown().await
}

/// A tick of the simulation clock that takes many steps at once, all sent at
/// one time, commands a blocked arm no further past the contact gap than as
/// many ticks of a step each: the move ends on contact within the tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tick_of_many_steps_commands_a_blocked_arm_no_further_past_the_gap()
-> peppygen::Result<()> {
    const STEPS: u32 = 9;
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let blocked = BlockedMove::start(&mut rig).await?;
    rig.tick(STEPS * STEP, Deliveries::Every).await?;
    let mut farthest_m: f64 = 0.0;
    for _ in 0..STEPS {
        let (at, setpoint) = tokio::time::timeout(DEADLINE, rig.left.setpoints.recv())
            .await
            .expect("the node streams each step")
            .expect("the follower runs");
        assert_eq!(at, rig.now, "every step of the tick is sent at its time");
        farthest_m = farthest_m.max(left_grasp_points_apart_m(&setpoint, &blocked.stood));
    }
    // One step to pass the gap, and five more.
    let most_m = GUARDED_GAP_M + 6.0 * 1.01 * blocked.step_m;
    assert!(
        (GUARDED_GAP_M..=most_m).contains(&farthest_m),
        "commanded {farthest_m} m past the arm, {most_m} m at the most"
    );
    assert!(completed_on_contact(blocked.ended).await?);
    rig.harness.shutdown().await
}

/// An arm that an object blocks, its command past the contact gap just before
/// the end of its move, ends the move on contact though its reports come
/// 50 ms late, and not on a settle timeout that passes with the end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_contact_just_before_the_end_of_a_move_is_no_timeout() -> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let newest = |rig: &SimRig| {
        rig.left_streamed
            .expect("the node streams to the left arm")
            .1
    };

    // The move's setpoints with nothing in its way.
    let free = sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.0, SETTLE_TIMEOUT_S).await?;
    let mut setpoints = Vec::new();
    while !free.is_finished() {
        rig.step(STEP).await?;
        setpoints.push(newest(&rig));
        assert!(setpoints.len() < 200, "the move ran past 200 steps");
    }
    let end = newest(&rig);
    let arrives = setpoints.iter().position(|q| *q == end).expect("the end");
    // Farther from the end than the settle tolerance.
    let stood = *setpoints
        .iter()
        .find(|q| end[3] - q[3] < 2.0 * SETTLE_TOLERANCE_RAD)
        .expect("a setpoint near the end");
    let gap_m = left_grasp_points_apart_m(&setpoints[arrives - 3], &stood);
    let back = sent_left_joint_move(&rig.harness, left_home(), 0.0, SETTLE_TIMEOUT_S).await?;
    rig.step_until(&back, 200).await?;

    let ended =
        sent_left_joint_move_within(&rig.harness, left_elbow_bent(), 0.0, 0.0, Some(gap_m)).await?;
    while newest(&rig)[3] < stood[3] - 1e-9 {
        rig.step(STEP).await?;
    }
    rig.left_braked.store(true, Ordering::SeqCst);
    for _ in 0..100 {
        if ended.is_finished() {
            break;
        }
        rig.left.deliver(rig.now - 5 * STEP).await;
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    }
    assert!(completed_on_contact(ended).await?);
    rig.harness.shutdown().await
}

/// The contact gap of the moves that [`a_late_step_is_no_contact`] ends.
const LATE_STEP_GAP_M: f64 = 0.015;

/// The node of a test that takes a step late.
async fn late_step_rig() -> peppygen::Result<SimRig> {
    let parameters = peppygen::Parameters {
        follower_stale_timeout_s: 0.5,
        // The elbow covers the jump in one step.
        max_joint_velocity_rad_s_4: 20.0,
        ..simulated_params()
    };
    SimRig::start(parameters, 0.5).await
}

/// The loop takes a step late, and the plan of the left arm's move to
/// [`left_elbow_bent`] is over by then: the command jumps to catch up with it,
/// farther than the contact gap. The next report of a free arm comes one step
/// late, which is no contact, and the move settles on its target. `ended`
/// gives whether the move completed on contact.
async fn a_late_step_is_no_contact(
    mut rig: SimRig,
    ended: tokio::task::JoinHandle<peppygen::Result<bool>>,
) -> peppygen::Result<()> {
    const LATE: Duration = Duration::from_millis(200);
    // Each plan covers it in less than `LATE`.
    const LEFT_TO_GO_M: f64 = 0.035;
    let mut before = left_home();
    while left_grasp_points_apart_m(&before, &left_elbow_bent()) > LEFT_TO_GO_M {
        rig.step(STEP).await?;
        before = rig.left_streamed.expect("the node streams to the arm").1;
    }

    rig.tick(LATE, Deliveries::Every).await?;
    let caught_up = rig.left.setpoint_at(rig.now).await;
    let jumped_m = left_grasp_points_apart_m(&caught_up, &before);
    assert!(jumped_m > LATE_STEP_GAP_M, "the command jumps {jumped_m} m");
    rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    rig.left.setpoint_at(rig.now).await;
    rig.step_until(&ended, 200).await?;
    assert!(!ended.await.expect("the goal's wait runs")?);
    rig.harness.shutdown().await
}

/// [`a_late_step_is_no_contact`] of a move_arm_joints.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_step_past_the_end_of_a_joint_move_is_no_contact_for_a_free_arm()
-> peppygen::Result<()> {
    let rig = late_step_rig().await?;
    let ended = sent_left_joint_move_within(
        &rig.harness,
        left_elbow_bent(),
        0.0,
        SETTLE_TIMEOUT_S,
        Some(LATE_STEP_GAP_M),
    )
    .await?;
    a_late_step_is_no_contact(rig, tokio::spawn(completed_on_contact(ended))).await
}

/// [`a_late_step_is_no_contact`] of an execute_joint_path.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_step_past_the_end_of_a_joint_path_is_no_contact_for_a_free_arm()
-> peppygen::Result<()> {
    let rig = late_step_rig().await?;
    let path = execute_joint_path::GoalRequestData {
        contact_gap_m: Some(LATE_STEP_GAP_M),
        ..left_joint_path(&[left_elbow_bent()], 0.0)
    };
    let goal = send_joint_path(&rig.harness, &path).await?;
    let ended = tokio::spawn(async move {
        match goal.get_result(DEADLINE).await?.outcome {
            execute_joint_path::ResultOutcome::Completed(data) => Ok(data.arms[0].ended_on_contact),
            other => panic!("the path did not complete: {other:?}"),
        }
    });
    a_late_step_is_no_contact(rig, ended).await
}

/// [`a_late_step_is_no_contact`] of a move_arm.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_late_step_past_the_end_of_a_pose_move_is_no_contact_for_a_free_arm()
-> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::limb_motion::move_arm;

    let rig = late_step_rig().await?;
    let (position, orientation) = pose_arrays(&v1_left_arm().root_ee_pose(&left_elbow_bent()));
    let raise = move_arm::GoalRequestData {
        contact_gap_m: Some(LATE_STEP_GAP_M),
        ..left_arm_goal_to(robot_frame_target!(
            MoveArmTarget,
            position,
            Some(orientation)
        ))
    };
    let goal = move_arm::send_goal(
        &rig.harness,
        &raise,
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let ended = tokio::spawn(async move {
        match goal.get_result(DEADLINE).await?.outcome {
            move_arm::ResultOutcome::Completed(data) => Ok(data.ended_on_contact),
            other => panic!("the pose move did not complete: {other:?}"),
        }
    });
    a_late_step_is_no_contact(rig, ended).await
}

/// A move takes no contact from the one before it. Here a blocked arm's
/// command stands past the contact gap of the second move as the first one is
/// cancelled, and has come back to the arm as the second one starts, before
/// the arm reports again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_move_after_a_cancelled_one_takes_no_contact_from_it() -> peppygen::Result<()> {
    const GAP_M: f64 = 0.003;
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let newest = |rig: &SimRig| {
        rig.left_streamed
            .expect("the node streams to the left arm")
            .1
    };
    let cancelled = send_left_arm_move(&rig.harness, left_elbow_bent(), 3.0).await?;
    assert!(cancelled.accepted, "refused: {:?}", cancelled.refusal);
    rig.step(STEP).await?;
    while newest(&rig)[3] < left_home()[3] + 0.1 {
        rig.step(STEP).await?;
    }
    rig.left_braked.store(true, Ordering::SeqCst);
    let stood = newest(&rig);
    while left_grasp_points_apart_m(&newest(&rig), &stood) < 2.0 * GAP_M {
        rig.step(STEP).await?;
    }
    cancelled.cancel_goal(DEADLINE).await?;
    cancel_reason(cancelled).await?;
    let mut back = newest(&rig);
    for _ in 0..3 {
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
        back = rig.left.setpoint_at(rig.now).await;
    }
    assert_eq!(back, stood, "the command comes back to the arm");
    rig.left_braked.store(false, Ordering::SeqCst);

    let ended = sent_left_joint_move_within(
        &rig.harness,
        left_home(),
        0.0,
        SETTLE_TIMEOUT_S,
        Some(GAP_M),
    )
    .await?;
    rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    rig.left.setpoint_at(rig.now).await;
    rig.step_until(&ended, 200).await?;
    assert!(!completed_on_contact(ended).await?);
    rig.harness.shutdown().await
}

/// A steady stream of invalid measurements cannot keep a follower live.
/// Both followers report on the same simulation clock as the backbone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_replayed_and_future_limb_measurements_do_not_extend_the_window()
-> peppygen::Result<()> {
    let parameters = simulated_params();
    let timeout = Duration::from_secs_f64(parameters.follower_stale_timeout_s);
    let mut rig = SimRig::start(parameters, 0.5).await?;
    for _ in 0..5 {
        rig.step(STEP).await?;
    }
    let start = rig.now;
    let last = start - STEP;
    for i in 0..32 {
        let stamp = match i % 4 {
            0 => rig.now - timeout - STEP,
            1 => last,
            2 => last - STEP,
            _ => rig.now + 5 * timeout,
        };
        rig.lead_gripper(0.0).await?;
        rig.left.deliver(stamp).await;
        rig.left_gripper.deliver(stamp).await;
        rig.right.deliver(rig.now).await;
        rig.right_gripper.deliver(rig.now).await;
        rig.tick_at(rig.now + STEP).await?;
        rig.right.setpoint_at(rig.now).await;
    }
    let expired = start + timeout;
    let arm = rig.left.setpoints_so_far();
    let gripper = rig.left_gripper.setpoints_so_far();
    assert!(arm.iter().all(|(at, _)| *at <= expired), "{arm:?}");
    assert!(gripper.iter().all(|(at, _)| *at <= expired), "{gripper:?}");
    let sent = send_left_arm_move(&rig.harness, left_elbow_bent(), 0.5).await?;
    assert_eq!(
        sent.refusal.map(|failure| failure.kind),
        Some(move_arm_joints::FailureKind::ResourceUnavailable)
    );
    rig.first_setpoints().await?;
    rig.harness.shutdown().await
}

/// A follower that reports less often than the stale timeout of simulated
/// time goes stale between its states: the node streams nothing to its arm
/// and refuses a move on it with `resource_unavailable`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn follower_states_further_apart_than_the_window_are_stale_and_a_move_is_refused()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    // The left arm reports once, then 0.15 s of simulated time passes,
    // past the tests' 0.1 s stale timeout.
    let reported = rig.now;
    rig.step(STEP).await?;
    for _ in 0..15 {
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    }
    // The report counts from the clock's reading as it came: the one it was
    // sent at, or that of the step's tick when it lands after it. The arm is
    // fresh up to the timeout from there and stale past it.
    let streamed: Vec<_> = rig
        .left
        .setpoints_so_far()
        .into_iter()
        .map(|(stamp, _)| stamp)
        .collect();
    let timeout = Duration::from_millis(100);
    assert!(
        streamed.contains(&(reported + timeout)),
        "the arm went stale before its timeout: {streamed:?}"
    );
    assert!(
        streamed
            .iter()
            .all(|stamp| *stamp < reported + timeout + 2 * STEP),
        "the node streamed to a stale arm: {streamed:?}"
    );
    let refused = move_arm_joints::send_goal(
        &rig.harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: left_elbow_bent(),
            duration_s: 0.5,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?
    .refusal
    .expect("a stale arm refuses the goal");
    assert_eq!(
        refused.kind,
        move_arm_joints::FailureKind::ResourceUnavailable
    );
    rig.harness.shutdown().await
}

/// A gripper whose follower goes silent gets no setpoint past the stale
/// timeout, while its leader keeps asking for a far opening. Once the follower
/// reports again, the stream starts from the opening it reports, at the
/// gripper's rate.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stale_gripper_gets_no_setpoint_and_follows_its_leader_from_where_it_reports()
-> peppygen::Result<()> {
    const CLOSED: f64 = 0.0;
    const MOVED_BY_HAND: f64 = 0.9;
    let parameters = simulated_params();
    let timeout = Duration::from_secs_f64(parameters.follower_stale_timeout_s);
    let travel = parameters.max_gripper_rate_frac_s * STEP.as_secs_f64();
    let mut rig = SimRig::start(parameters, 0.5).await?;
    for _ in 0..3 {
        rig.lead_gripper(CLOSED).await?;
        rig.step(STEP).await?;
    }
    for _ in 0..20 {
        rig.lead_gripper(CLOSED).await?;
        rig.step_with(STEP, Deliveries::AllButTheLeftGripper)
            .await?;
    }
    // The last report counts at the latest from the clock's reading before the
    // silent steps.
    let stale_from = rig.now - 20 * STEP + timeout + STEP;
    let streamed = rig.left_gripper.setpoints_so_far();
    assert!(
        !streamed.is_empty(),
        "the gripper never followed its leader"
    );
    assert!(
        streamed.iter().all(|(stamp, _)| *stamp < stale_from),
        "the node streamed to a stale gripper: {streamed:?}"
    );

    rig.left_jaws.send_replace(MOVED_BY_HAND);
    for _ in 0..5 {
        rig.lead_gripper(CLOSED).await?;
        rig.step(STEP).await?;
    }
    let followed = rig.left_gripper.setpoints_until(rig.now).await;
    for (step, (_, opening)) in (1_u32..).zip(&followed) {
        let expected = MOVED_BY_HAND - f64::from(step) * travel;
        assert!((opening - expected).abs() < 1e-9, "{followed:?}");
    }
    rig.harness.shutdown().await
}

/// A setpoint of the right arm's leader at `positions`, stamped `at`.
fn right_leader_command(
    positions: [f64; 7],
    at: SystemTime,
) -> peppygen::consumed_topics::leader_right_arm::joint_setpoints::Message {
    peppygen::consumed_topics::leader_right_arm::joint_setpoints::Message {
        timestamp: at,
        positions: positions.to_vec(),
        velocities: Vec::new(),
        efforts: Vec::new(),
    }
}

/// Home, the right arm's seventh joint far away from it.
fn right_far() -> [f64; 7] {
    let mut far = right_home();
    far[6] -= 1.0;
    far
}

/// Each arm and each gripper has a leader of its own. A leader moves its own
/// limb alone, and at the end of its turn the arm holds at once, with 1 rad
/// still to go, while the other arm goes on after its leader and the gripper of
/// the same side after its own. The next leader of the arm moves it from its
/// first setpoint on.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_end_of_a_leaders_turn_holds_its_arm_and_leaves_the_other_limbs_to_their_leaders()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    let right_leader = link_leader!(rig.harness, leader_right_arm::joint_setpoints);
    let left = |rig: &SimRig| {
        rig.left_streamed
            .expect("the node streams to the left arm")
            .1
    };
    let right = |rig: &SimRig| {
        rig.right_streamed
            .expect("the node streams to the right arm")
    };
    let home = (left_home(), right_home());
    rig.step(STEP).await?;

    let deadline = tokio::time::Instant::now() + DEADLINE;
    while left(&rig) == home.0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the left arm never followed"
        );
        rig.lead(left_far()).await?;
        rig.step(STEP).await?;
        assert_eq!(
            right(&rig),
            home.1,
            "the left arm's leader moved the right arm"
        );
    }
    while right(&rig) == home.1 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the right arm never followed"
        );
        let command = right_leader_command(right_far(), rig.now);
        right_leader.setpoints.publish(&command).await?;
        rig.lead(left_far()).await?;
        rig.step(STEP).await?;
    }

    rig.harness.devices.leader_left_arm.free().await;
    let held = left(&rig);
    assert!(
        (left_far()[6] - held[6]).abs() > 0.5,
        "the left arm has far to go"
    );
    rig.left_gripper.setpoints_so_far();
    // Ten steps are 0.1 s, well inside the leaders' streaming window.
    for _ in 0..10 {
        let before = right(&rig);
        let command = right_leader_command(right_far(), rig.now);
        right_leader.setpoints.publish(&command).await?;
        rig.lead_gripper(0.0).await?;
        rig.step(STEP).await?;
        assert_eq!(left(&rig), held, "the arm of the turn that ended moved");
        assert!(right(&rig)[6] < before[6], "the other arm stopped");
    }
    let (_, opening) = tokio::time::timeout(DEADLINE, rig.left_gripper.setpoints.recv())
        .await
        .expect("the gripper of the same side follows its own leader")
        .expect("the follower runs");
    assert!(opening < 0.5, "the gripper closes: {opening}");

    rig.leader = link_leader!(rig.harness, leader_left_arm::joint_setpoints);
    rig.step(STEP).await?;
    assert_eq!(left(&rig), held, "the next leader has sent no setpoint yet");
    let deadline = tokio::time::Instant::now() + DEADLINE;
    while left(&rig) == held {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the arm never followed its next leader"
        );
        rig.lead(left_home()).await?;
        rig.step(STEP).await?;
    }
    assert!(
        left(&rig)[6] < held[6],
        "the arm goes where its next leader asks"
    );
    rig.harness.shutdown().await
}

/// An arm that reports to the node and takes no command of it, as after `peppy
/// node free`, counts as a stale one: a goal on it is refused, and its command
/// stands still while its leader keeps asking for a far pose. Once the node has
/// the write access again, the stream starts from where the arm measures then,
/// here where someone put it by hand.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arm_the_node_cannot_write_to_is_stale_and_followed_from_where_it_measures()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    let leader = link_leader!(rig.harness, leader_right_arm::joint_setpoints);
    let mut moved_by_hand = right_home();
    moved_by_hand[6] += 0.5;

    rig.right_device.free().await;
    let deadline = tokio::time::Instant::now() + DEADLINE;
    loop {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the arm never went stale"
        );
        lead_right_unlinked(&mut rig, &leader).await?;
        let goal = move_arm_joints::GoalRequestData {
            arm_name: "right_arm".to_string(),
            joint_positions: right_home(),
            duration_s: 1.0,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        };
        let goal = move_arm_joints::send_goal(
            &rig.harness,
            &goal,
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        let refusal = goal.refusal.expect("a leader streams the arm");
        if refusal.kind == move_arm_joints::FailureKind::ResourceUnavailable {
            break;
        }
    }
    rig.right_places
        .send(moved_by_hand)
        .expect("the right arm takes a place");
    for _ in 0..20 {
        lead_right_unlinked(&mut rig, &leader).await?;
    }

    let linked_from = rig.now;
    let node = rig.harness.node_producer_ref();
    rig.right_device
        .link(&node, "right_arm", WriteAccess::WhileLinked)
        .await?;
    let first = loop {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the arm got no setpoint again"
        );
        lead_right_unlinked(&mut rig, &leader).await?;
        let streamed = rig.right.setpoints_so_far();
        if let Some((_, first)) = streamed.into_iter().find(|(stamp, _)| *stamp > linked_from) {
            break first;
        }
    };
    assert_all_close(
        "the first setpoint of the new link",
        &first,
        &moved_by_hand,
        most_a_step_moves(),
    );
    rig.harness.shutdown().await
}

/// Step the clock on a control period, every follower reporting and the right
/// arm's leader asking for a far pose, and return once the node has taken the
/// step: the left arm's setpoint of it is out. The right arm gets one only
/// while the node has the write access to it.
async fn lead_right_unlinked(
    rig: &mut SimRig,
    leader: &Leader<
        peppygen::fixtures::consumed_topics::leader_right_arm::joint_setpoints::Publisher,
    >,
) -> peppygen::Result<()> {
    let command = right_leader_command(right_far(), rig.now);
    leader.setpoints.publish(&command).await?;
    rig.tick(STEP, Deliveries::Every).await?;
    rig.left.setpoint_at(rig.now).await;
    Ok(())
}

/// A writer on an arm slot that `upstream_mode` does not follow is refused at
/// its link, with the mode and what to link in its place. A writer of the
/// followed kind is linked, and so is a reader of either kind.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_of_the_kind_the_mode_does_not_follow_is_refused_at_its_link()
-> peppygen::Result<()> {
    for (mode, other) in [("joints", "pose"), ("pose", "joints")] {
        let parameters = peppygen::Parameters {
            upstream_mode: mode.to_string(),
            ..params()
        };
        let (harness, _mocks, _fault) = helpers::start(vacant(parameters)).await?;
        let devices = &harness.devices;
        let of_joints = [
            ("leader_left_arm", &devices.leader_left_arm),
            ("leader_right_arm", &devices.leader_right_arm),
        ];
        let of_poses = [
            ("leader_left_arm_pose", &devices.leader_left_arm_pose),
            ("leader_right_arm_pose", &devices.leader_right_arm_pose),
        ];
        let (followed, refused) = match mode {
            "joints" => (of_joints, of_poses),
            _ => (of_poses, of_joints),
        };
        for ((followed_slot, followed), (slot, unfollowed)) in followed.into_iter().zip(refused) {
            for access in [WriteAccess::WhileLinked, WriteAccess::OnDemand] {
                let refusal = unfollowed
                    .writer_as("controller", access)
                    .await
                    .expect_err("the mode does not follow this writer");
                let peppygen::Error::WriteAccessRefused { reason, .. } = refusal else {
                    panic!("{slot} gave no reason: {refusal}");
                };
                assert!(
                    reason.contains(&format!("runs with upstream_mode \"{mode}\""))
                        && reason.contains(&format!("to {followed_slot},"))
                        && reason.contains(&format!("upstream_mode \"{other}\"")),
                    "{reason}"
                );
                assert_eq!(unfollowed.writer(), None);
            }
            followed
                .writer_as("controller", WriteAccess::WhileLinked)
                .await?;
            assert!(followed.writer().is_some());
            harness.reader_as("recorder", slot).await?;
        }
        harness.shutdown().await?;
    }
    Ok(())
}

/// The proximity readout goes out while one arm's follower is silent: the
/// other arm still moves under the governor.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_proximity_is_read_out_while_an_arm_is_stale() -> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    // 0.2 s of simulated time, past the tests' 0.1 s stale timeout.
    for _ in 0..20 {
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    }
    let stale = rig.now;
    rig.left.setpoints_so_far();
    // The readout goes out every fifth step.
    for _ in 0..5 {
        rig.step_with(STEP, Deliveries::AllButTheLeftArm).await?;
    }
    rig.proximity_readout(|at| at > stale).await?;
    assert_eq!(rig.left.setpoints_so_far(), []);
    rig.harness.shutdown().await
}

/// A leader streams the left arm's seventh joint far away over a simulated
/// second, the clock ticking `tick` apart: each tick takes every step it
/// reached, and each step moves the joint its cap times one control period.
async fn a_clock_keeps_every_cap(tick: Duration) -> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    let far = left_far();
    for _ in 0..2 {
        rig.lead(far).await?;
        rig.step(tick).await?;
    }
    let newest = |rig: &SimRig| rig.left_streamed.expect("the node streams to the left arm");
    let (start, from) = newest(&rig);
    while rig.now < start + Duration::from_secs(1) {
        rig.lead(far).await?;
        rig.step(tick).await?;
    }
    let (end, to) = newest(&rig);
    let (travel, steps) = (to[6] - from[6], steps_reached(start, end));
    assert!(
        (100..=101).contains(&steps),
        "{steps} steps in a simulated second of ticks {tick:?} apart"
    );
    let expected = JOINT_CAP_RAD_S * STEP.as_secs_f64() * steps as f64;
    assert!(
        (travel - expected).abs() < 1e-9,
        "{travel} rad in {steps} steps of ticks {tick:?} apart, {expected} expected"
    );
    rig.harness.shutdown().await
}

/// The cap of the left arm's seventh joint in [`joint_capped_params`].
const JOINT_CAP_RAD_S: f64 = 0.5;

/// The node's parameters on a simulation clock, the end effector's cap lifted
/// so the cap of a streamed joint alone sets its pace.
fn joint_capped_params() -> peppygen::Parameters {
    peppygen::Parameters {
        max_joint_velocity_rad_s_7: JOINT_CAP_RAD_S,
        max_stream_ee_velocity_m_s: 100.0,
        ..simulated_params()
    }
}

/// The most the left arm's seventh joint moves in one step under
/// [`joint_capped_params`], with the rounding of its setpoints.
fn most_a_step_moves() -> f64 {
    JOINT_CAP_RAD_S * STEP.as_secs_f64() + 1e-9
}

/// Home, the left arm's seventh joint far away from it.
fn left_far() -> [f64; 7] {
    let mut far = left_home();
    far[6] += 1.0;
    far
}

/// A streamed joint moves at its velocity cap per second of simulated time
/// while the clock ticks once a control period.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_as_fine_as_the_control_period_keeps_every_cap() -> peppygen::Result<()> {
    a_clock_keeps_every_cap(STEP).await
}

/// A streamed joint moves at its velocity cap per second of simulated time
/// while the clock, coarser than the control period, ticks 60 times a
/// simulated second.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_coarser_than_the_control_period_keeps_every_cap() -> peppygen::Result<()> {
    a_clock_keeps_every_cap(SIXTIETH).await
}

/// Ticks of a clock that ticks 60 times a simulated second, two at a time with
/// no wait for the loop's steps in between: the loop takes every step they
/// reached, and over a simulated second a streamed joint moves at its velocity
/// cap, each step its cap times one control period.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ticks_that_come_ahead_of_the_loop_keep_every_cap() -> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    for _ in 0..2 {
        rig.lead(left_far()).await?;
        rig.step(STEP).await?;
    }
    let (start, from) = rig.left_streamed.expect("the node streams to the left arm");
    let mut reached = from[6];
    while rig.now < start + Duration::from_secs(1) {
        let before = rig.now;
        rig.lead(left_far()).await?;
        rig.tick(SIXTIETH, Deliveries::Every).await?;
        rig.tick(SIXTIETH, Deliveries::Every).await?;
        for _ in 0..steps_reached(before, rig.now) {
            let (_, setpoint) = tokio::time::timeout(DEADLINE, rig.left.setpoints.recv())
                .await
                .expect("the node streamed no setpoint for a step the ticks reached")
                .expect("the follower runs");
            assert!((setpoint[6] - reached).abs() <= most_a_step_moves());
            reached = setpoint[6];
        }
    }
    let steps = steps_reached(start, rig.now);
    let expected = JOINT_CAP_RAD_S * STEP.as_secs_f64() * steps as f64;
    assert!(
        (reached - from[6] - expected).abs() < 1e-9,
        "{} rad in {steps} steps, {expected} expected",
        reached - from[6]
    );
    rig.harness.shutdown().await
}

/// The longest time a streamed joint catches up with after its clock jumps.
const MOST_CAUGHT_UP: Duration = Duration::from_millis(100);

/// The clock jumps by `jump` while a streamed joint holds, and right behind it
/// come a state of its arm and a target far away: until the next tick the joint
/// moves at most its velocity cap over [`MOST_CAUGHT_UP`], however far the
/// clock jumped, each step at most its cap times one control period.
async fn a_jump_keeps_every_cap(jump: Duration) -> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    for _ in 0..5 {
        rig.lead(left_home()).await?;
        rig.step(STEP).await?;
    }
    let (_, stood) = rig.left_streamed.expect("the node streams to the left arm");
    rig.tick(jump, Deliveries::Nobodys).await?;
    let jumped = rig.now;
    rig.left.deliver(jumped).await;
    rig.right.deliver(jumped).await;
    rig.left_gripper.deliver(jumped).await;
    rig.right_gripper.deliver(jumped).await;
    rig.lead(left_far()).await?;
    // The node takes a probe behind the tick, the states and the target.
    let _ = check_arm_move::poll(&rig.harness, &probe(), DEADLINE).await;
    rig.tick(STEP, Deliveries::Every).await?;
    let streamed = rig.left.setpoints_until(rig.now).await;
    let mut reached = stood[6];
    for (stamp, setpoint) in streamed {
        assert!(
            (setpoint[6] - reached).abs() <= most_a_step_moves(),
            "a step of a jump of {jump:?} moved the joint {} rad",
            setpoint[6] - reached
        );
        reached = setpoint[6];
        assert!(
            stamp > jumped
                || (reached - stood[6]).abs()
                    <= JOINT_CAP_RAD_S * MOST_CAUGHT_UP.as_secs_f64() + 1e-9,
            "a jump of {jump:?} moved the joint {} rad",
            reached - stood[6]
        );
    }
    rig.harness.shutdown().await
}

/// [`a_jump_keeps_every_cap`] of a jump by the longest time a joint catches up
/// with.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_that_jumps_a_tenth_of_a_second_keeps_every_cap() -> peppygen::Result<()> {
    a_jump_keeps_every_cap(MOST_CAUGHT_UP).await
}

/// [`a_jump_keeps_every_cap`] of a jump farther than a joint catches up with.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_that_jumps_moves_a_streamed_joint_at_most_a_tenth_of_a_second_of_its_cap()
-> peppygen::Result<()> {
    a_jump_keeps_every_cap(Duration::from_millis(900)).await
}

/// A leader that streams has the limb: a goal on it is refused with
/// `leader_streaming`, and a plan check on it gets an error reply of that
/// kind. Once the stream stops, the leader keeps the limb for the
/// streaming window of simulated time, and a goal after it runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_that_stops_streaming_loses_the_limb_after_its_window_of_simulated_time()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let held = left_home();
    for _ in 0..5 {
        rig.lead(held).await?;
        rig.step(STEP).await?;
    }
    let refuse = async |rig: &SimRig| -> peppygen::Result<String> {
        let refusal = move_arm_joints::send_goal(
            &rig.harness,
            &move_arm_joints::GoalRequestData {
                arm_name: "left_arm".to_string(),
                joint_positions: held,
                duration_s: 0.2,
                settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
                settle_timeout_s: SETTLE_TIMEOUT_S,
                contact_gap_m: None,
            },
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?
        .refusal
        .expect("a streaming leader keeps the arm");
        assert_eq!(refusal.kind, move_arm_joints::FailureKind::LeaderStreaming);
        assert!(
            refusal
                .message
                .starts_with("a leader is streaming arm commands"),
            "{}",
            refusal.message
        );
        Ok(refusal.message)
    };
    let refused = refuse(&rig).await?;
    let check = check_arm_move::RequestData {
        arm_name: "left_arm".to_string(),
        target: robot_frame_target!(
            CheckArmMoveTarget,
            [0.3, 0.2, 0.3],
            Some([0.0, 0.0, 0.0, 1.0])
        ),
        duration_s: 0.0,
    };
    let reply = error_reply(
        check_arm_move::poll(&rig.harness, &check, DEADLINE).await,
        check_arm_move::Failure::of,
    );
    assert_eq!(
        (reply.kind, reply.message),
        (check_arm_move::FailureKind::LeaderStreaming, refused)
    );

    // The leader stops. Its last command came at most a step after the step
    // it was sent before, so 0.2 s of simulated time later it still has the
    // limb, and 0.3 s later it has lost it.
    for _ in 0..20 {
        rig.step(STEP).await?;
    }
    refuse(&rig).await?;
    for _ in 0..10 {
        rig.step(STEP).await?;
    }
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.2, SETTLE_TIMEOUT_S).await?;
    rig.step_until(&ended, 200).await?;
    let outcome = ended.await.expect("the goal's wait runs")?;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    rig.harness.shutdown().await
}

/// A move whose arm an object holds short of its target fails with
/// `timeout` once its settle timeout of simulated time has passed since its
/// planned end, and the failure says how long after the planned end, in
/// simulated time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_move_that_does_not_settle_fails_at_its_settle_timeout_of_simulated_time()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    rig.left_braked.store(true, Ordering::SeqCst);
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.5, SETTLE_TIMEOUT_S).await?;
    rig.step_until(&ended, 300).await?;
    let failure = match ended.await.expect("the goal's wait runs")? {
        move_arm_joints::ResultOutcome::Failed(failure) => failure,
        other => panic!("the held move did not fail: {other:?}"),
    };
    assert_eq!(failure.kind, move_arm_joints::FailureKind::Timeout);
    let after = seconds_after_planned_end(&failure.message);
    assert!(
        (SETTLE_TIMEOUT_S..SETTLE_TIMEOUT_S + 1.5 * STEP.as_secs_f64()).contains(&after),
        "{}",
        failure.message
    );
    rig.harness.shutdown().await
}

/// A gripper move whose jaws stand on its target completes once they have
/// stood still for the window of simulated time: the node commands the
/// gripper from the step that takes the move until the step before the
/// window ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_gripper_move_completes_once_the_jaws_stand_still_for_the_window_of_simulated_time()
-> peppygen::Result<()> {
    const STILL_WINDOW: Duration = Duration::from_millis(250);
    let mut rig = SimRig::start(simulated_params(), 0.2).await?;
    let goal = move_gripper::send_goal(
        &rig.harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.2,
            max_effort: None,
            settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    assert!(goal.accepted, "goal refused: {:?}", goal.refusal);
    let ended = tokio::spawn(async move { goal.get_result(DEADLINE).await });
    rig.step_until(&ended, 100).await?;
    let data = match ended.await.expect("the goal's wait runs")?.outcome {
        move_gripper::ResultOutcome::Completed(data) => data,
        other => panic!("the gripper move did not complete: {other:?}"),
    };
    assert!(data.settled, "{data:?}");
    let commanded = rig.left_gripper.setpoints_so_far();
    let (first, _) = commanded.first().expect("the move commanded the gripper");
    let (last, _) = commanded.last().expect("the move commanded the gripper");
    let commanded_for = last.duration_since(*first).expect("in order");
    // The travel rests from the step after the take, and the still run
    // starts with the first state from then, which lands at that step or
    // the next.
    assert!(
        (STILL_WINDOW..=STILL_WINDOW + STEP).contains(&commanded_for),
        "commanded for {commanded_for:?}"
    );
    rig.harness.shutdown().await
}

/// robot_stop's stop is answered while the simulation clock stands still: the
/// loop serves it between steps, and the move in flight that it ends, and the
/// path whose goal came since the last step, give their results.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_is_answered_while_the_clock_stands_still() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::robot_stop::stop;

    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 5.0, SETTLE_TIMEOUT_S).await?;
    for _ in 0..5 {
        rig.step(STEP).await?;
    }
    let mut right_bent = right_home();
    right_bent[3] += 0.5;
    let right_path = joint_path(vec![path_arm("right_arm", &[right_bent])], 30.0);
    let right_path = send_joint_path(&rig.harness, &right_path).await?;
    let answer = stop::poll(
        &rig.harness,
        &stop::RequestData {
            reason: Some("the operator asked".to_string()),
        },
        DEADLINE,
    )
    .await?;
    assert_eq!(answer.stopped, ["left_arm", "right_arm"]);
    match ended.await.expect("the goal's wait runs")? {
        move_arm_joints::ResultOutcome::Cancelled { reason, .. } => {
            assert_eq!(reason, "stopped: the operator asked");
        }
        other => panic!("the stopped move did not end cancelled: {other:?}"),
    }
    match right_path.get_result(DEADLINE).await?.outcome {
        execute_joint_path::ResultOutcome::Cancelled { reason, .. } => {
            assert_eq!(reason, "stopped: the operator asked");
        }
        other => panic!("the stopped path did not end cancelled: {other:?}"),
    }
    rig.harness.shutdown().await
}

/// Cancel `$goal`, a goal of `$action`, and assert that it ends cancelled by
/// its caller.
macro_rules! assert_cancel_ends {
    ($action:ident, $goal:expr) => {{
        let goal = $goal;
        goal.cancel_goal(DEADLINE).await?;
        match goal.get_result(DEADLINE).await?.outcome {
            $action::ResultOutcome::Cancelled { reason, .. } => {
                assert_eq!(reason, "cancelled by its caller");
            }
            other => panic!("the cancelled goal did not end cancelled: {other:?}"),
        }
    }};
}

/// A goal's cancel is answered while the simulation clock stands still: that
/// of a goal which waits for a step, and that of a move, a path or a posture
/// in flight.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_is_answered_while_the_clock_stands_still() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_actions::postures::move_to_ready;

    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let mut right_bent = right_home();
    right_bent[3] += 0.5;
    let right_path = joint_path(vec![path_arm("right_arm", &[right_bent])], 30.0);
    let close = move_gripper::GoalRequestData {
        gripper_name: "left_gripper".to_string(),
        opening: 0.2,
        max_effort: None,
        settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
    };
    for in_flight in [false, true] {
        rig.step(STEP).await?;
        rig.left_gripper.setpoints_so_far();
        let (_, left_stood) = rig.left_streamed.expect("the node streams to the left arm");
        let right_stood = rig.right_streamed;

        let left_move = send_left_arm_move(&rig.harness, left_elbow_bent(), 30.0).await?;
        assert!(left_move.accepted, "{:?}", left_move.refusal);
        let right_path = send_joint_path(&rig.harness, &right_path).await?;
        let close = move_gripper::send_goal(
            &rig.harness,
            &close,
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        assert!(close.accepted, "{:?}", close.refusal);
        if in_flight {
            let mut closing = false;
            while !closing
                || rig.left_streamed.is_none_or(|(_, q)| q == left_stood)
                || rig.right_streamed == right_stood
            {
                rig.step(STEP).await?;
                closing |= !rig.left_gripper.setpoints_so_far().is_empty();
            }
        }
        assert_cancel_ends!(move_arm_joints, left_move);
        assert_cancel_ends!(execute_joint_path, right_path);
        assert_cancel_ends!(move_gripper, close);

        rig.step(STEP).await?;
        let (_, left_stood) = rig.left_streamed.expect("the node streams to the left arm");
        let posture = send_posture_goal!(rig.harness, move_to_ready, 30.0);
        assert!(posture.accepted, "{:?}", posture.refusal);
        if in_flight {
            while rig.left_streamed.is_none_or(|(_, q)| q == left_stood) {
                rig.step(STEP).await?;
            }
        }
        assert_cancel_ends!(move_to_ready, posture);
    }
    rig.harness.shutdown().await
}

/// Assert that `$goal`, a goal of `$action`, ends failed as the clock goes
/// back.
macro_rules! assert_clock_went_back {
    ($action:ident, $goal:expr) => {
        match $goal.get_result(DEADLINE).await?.outcome {
            $action::ResultOutcome::Failed(failure) => {
                assert_eq!(failure.kind, $action::FailureKind::ResourceUnavailable);
                assert!(
                    failure.message.contains("the backbone's clock went back"),
                    "{}",
                    failure.message
                );
            }
            other => panic!("the goal did not fail as the clock went back: {other:?}"),
        }
    };
}

/// A clock that goes back, as a simulator that starts over, starts the node
/// over on that tick alone: every move in flight and every goal that waits
/// for a step ends with `resource_unavailable`. Until a follower reports on
/// the new time, its limb takes no goal and gets no setpoint, whatever the
/// clock does and whatever its state of before says, and the node reads out
/// no proximity. Then each arm is commanded where the simulator put it, at
/// rest, and takes a move, and a gripper close of a posture carries no effort
/// cap of before.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_that_goes_back_starts_the_node_over() -> peppygen::Result<()> {
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let gripper_close = |gripper_name: &str| move_gripper::GoalRequestData {
        gripper_name: gripper_name.to_string(),
        opening: 0.2,
        max_effort: Some(0.5),
        settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
    };
    let left_move = send_left_arm_move(&rig.harness, left_elbow_bent(), 5.0).await?;
    let left_close = move_gripper::send_goal(
        &rig.harness,
        &gripper_close("left_gripper"),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    for _ in 0..5 {
        rig.step(STEP).await?;
    }
    // The left arm stands where its move has brought it. A goal of the right
    // arm and one of its gripper wait for a step: the loop has answered the
    // probe, which it got after them.
    rig.left_braked.store(true, Ordering::SeqCst);
    rig.right_braked.store(true, Ordering::SeqCst);
    let (_, stood) = rig.left_streamed.expect("the node streams to the left arm");
    assert_ne!(stood, left_home());
    assert_ne!(*rig.left_velocities.borrow(), [0.0; 7]);
    rig.left_gripper.setpoint_at(rig.now).await;
    assert_eq!(*rig.left_effort.borrow(), 0.5);
    let mut placed = right_home();
    placed[0] += 0.2;
    let right_path = joint_path(vec![path_arm("right_arm", &[placed])], 5.0);
    let right_path = send_joint_path(&rig.harness, &right_path).await?;
    let right_close = move_gripper::send_goal(
        &rig.harness,
        &gripper_close("right_gripper"),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?;
    let _ = check_arm_move::poll(&rig.harness, &probe(), DEADLINE).await;

    let before = rig.now;
    let restart = SystemTime::UNIX_EPOCH + Duration::from_nanos(SIMULATION_START_NS / 2);
    rig.tick_at(restart).await?;
    assert_clock_went_back!(move_arm_joints, left_move);
    assert_clock_went_back!(move_gripper, left_close);
    assert_clock_went_back!(execute_joint_path, right_path);
    assert_clock_went_back!(move_gripper, right_close);

    // The followers' last states of before arrive late. The simulator puts
    // the right arm off the node's command, and neither arm reports yet.
    rig.left.setpoints_so_far();
    rig.right.setpoints_so_far();
    rig.left.deliver(before).await;
    rig.right.deliver(before).await;
    rig.right_places
        .send(placed)
        .expect("the right arm takes a place");
    for _ in 0..10 {
        rig.tick(STEP, Deliveries::Nobodys).await?;
    }
    let refused = send_left_arm_move(&rig.harness, left_home(), 0.0).await?;
    assert_eq!(
        refused.refusal.map(|refusal| refusal.kind),
        Some(move_arm_joints::FailureKind::ResourceUnavailable)
    );
    let (left, right, streamed_at) = rig.first_setpoints().await?;
    assert_eq!((left, right), (stood, placed));
    assert_eq!(*rig.left_velocities.borrow(), [0.0; 7]);
    // The readout goes out every fifth step.
    for _ in 0..5 {
        rig.step(STEP).await?;
    }
    let read_out = rig
        .proximity_readout(|at| nanos(at) < SIMULATION_START_NS)
        .await?;
    assert!(read_out >= streamed_at);

    rig.left_braked.store(false, Ordering::SeqCst);
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.5, SETTLE_TIMEOUT_S).await?;
    rig.step_until(&ended, 200).await?;
    let outcome = ended.await.expect("the goal's wait runs")?;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );

    rig.left_gripper.setpoints_so_far();
    let posture = send_posture_goal!(rig.harness, move_to_home, 5.0);
    assert!(posture.accepted, "{:?}", posture.refusal);
    while rig.left_gripper.setpoints_so_far().is_empty() {
        rig.step(STEP).await?;
    }
    assert_eq!(*rig.left_effort.borrow(), 0.0);
    rig.harness.shutdown().await
}

/// A leader that streamed before the clock went back refuses no goal on its
/// arm or its gripper, within its streaming window too, once their followers
/// report again. One that streams on the new time refuses both.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_of_the_run_before_refuses_no_goal_and_one_of_this_run_does()
-> peppygen::Result<()> {
    const STREAMING_WINDOW: Duration = Duration::from_millis(250);
    const HALF_OPEN: f64 = 0.5;
    let mut rig = SimRig::start(simulated_params(), HALF_OPEN).await?;
    let refusals = async |rig: &SimRig| -> peppygen::Result<_> {
        let arm_move = send_left_arm_move(&rig.harness, left_home(), 0.0).await?;
        let close = move_gripper::send_goal(
            &rig.harness,
            &move_gripper::GoalRequestData {
                gripper_name: "left_gripper".to_string(),
                opening: HALF_OPEN,
                max_effort: None,
                settle_timeout_s: GRIPPER_SETTLE_TIMEOUT_S,
            },
            peppygen::DEFAULT_FEEDBACK_BOUND,
            DEADLINE,
        )
        .await?;
        let refused = (
            arm_move.refusal.as_ref().map(|refusal| refusal.kind),
            close.refusal.as_ref().map(|refusal| refusal.kind),
        );
        Ok((refused, arm_move, close))
    };
    let led = (
        Some(move_arm_joints::FailureKind::LeaderStreaming),
        Some(move_gripper::FailureKind::LeaderStreaming),
    );
    rig.lead(left_home()).await?;
    rig.lead_gripper(HALF_OPEN).await?;
    for _ in 0..5 {
        rig.step(STEP).await?;
    }
    assert_eq!(refusals(&rig).await?.0, led);

    let restart = SystemTime::UNIX_EPOCH + Duration::from_nanos(SIMULATION_START_NS / 2);
    rig.tick_at(restart).await?;
    rig.first_setpoints().await?;
    assert!(
        rig.now + 5 * STEP < restart + STREAMING_WINDOW,
        "the leaders' window of before has passed"
    );
    let (refused, arm_move, close) = refusals(&rig).await?;
    assert_eq!(refused, (None, None));
    let ended = tokio::spawn(async move {
        tokio::join!(arm_move.get_result(DEADLINE), close.get_result(DEADLINE))
    });
    rig.step_until(&ended, 200).await?;

    for _ in 0..5 {
        rig.lead(left_home()).await?;
        rig.lead_gripper(HALF_OPEN).await?;
        rig.step(STEP).await?;
    }
    assert_eq!(refusals(&rig).await?.0, led);
    rig.harness.shutdown().await
}

/// A clock that goes back while the loop has yet to take a step its last tick
/// reached drops that step: with a state of every follower and a target far
/// away at the lower time, the node streams no setpoint until time passes, and
/// each one after moves the joint at most its velocity cap times one control
/// period. Each round ticks two steps on, and goes back once the first one's
/// setpoint is out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_clock_that_goes_back_between_two_steps_moves_no_arm_until_time_passes()
-> peppygen::Result<()> {
    let mut rig = SimRig::start(joint_capped_params(), 0.5).await?;
    for _ in 0..10 {
        rig.lead(left_far()).await?;
        rig.step(STEP).await?;
        let lower = rig.now - 20 * STEP;
        rig.tick(2 * STEP, Deliveries::Every).await?;
        let mut reached = rig.left.setpoint_at(rig.now).await[6];
        rig.tick_at(lower).await?;
        rig.left.deliver(lower).await;
        rig.right.deliver(lower).await;
        rig.left_gripper.deliver(lower).await;
        rig.right_gripper.deliver(lower).await;
        rig.lead(left_far()).await?;
        // The node takes a probe behind the tick, the states and the target.
        let _ = check_arm_move::poll(&rig.harness, &probe(), DEADLINE).await;

        let deadline = tokio::time::Instant::now() + DEADLINE;
        loop {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the node never streamed again after its clock went back"
            );
            rig.tick(STEP, Deliveries::Every).await?;
            let next = tokio::time::timeout(BRING_UP_POLL, rig.left.setpoints.recv()).await;
            let Ok(Some((stamp, setpoint))) = next else {
                continue;
            };
            assert_ne!(stamp, lower, "the node streamed while its clock stood");
            assert!((setpoint[6] - reached).abs() <= most_a_step_moves());
            reached = setpoint[6];
            if stamp <= rig.now {
                break;
            }
        }
        let _ = check_arm_move::poll(&rig.harness, &probe(), DEADLINE).await;
    }
    rig.harness.shutdown().await
}

/// The node stops while a `move_arm` goal, a plan check and a check_positions
/// request wait for the place of a frame the tree does not hold, on a
/// simulation clock that stands still. The node runs on a thread of its own,
/// so the test ends when the node does not.
#[test]
fn the_node_stops_while_placements_wait_on_a_clock_that_stands_still() {
    let (ran, end) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime");
        let stopped = runtime.block_on(stop_while_placements_wait());
        drop(runtime);
        let _ = ran.send(stopped);
    });
    end.recv_timeout(2 * DEADLINE)
        .expect("the node did not stop")
        .expect("the node ran and stopped");
}

/// Boots a node, sends it the requests whose placements wait, and stops it.
async fn stop_while_placements_wait() -> peppygen::Result<()> {
    use peppygen::fixtures::exposed_services::workspace::check_positions;

    const UNKNOWN_FRAME: &str = "not_in_the_tree";
    let rig = SimRig::start(simulated_params(), 0.5).await?;
    let check = check_arm_move::RequestData {
        target: CheckArmMoveTarget {
            frame: Some(UNKNOWN_FRAME.to_string()),
            ..probe().target
        },
        ..probe()
    };
    let points = points_in(Some(UNKNOWN_FRAME), None, &[[0.3, 0.0, 0.3]]);
    for waits in [
        check_arm_move::poll(&rig.harness, &check, READ_WINDOW)
            .await
            .is_err(),
        check_positions::poll(&rig.harness, &points, READ_WINDOW)
            .await
            .is_err(),
    ] {
        assert!(waits, "the placement gave an answer");
    }
    rig.harness.shutdown().await
}

/// A follower's state counts from when it came: an arm whose follower
/// reported once, 0.2 s of simulated time before the other followers did, is
/// stale as the loop starts. It gets no setpoint, and takes no move.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_arm_silent_since_its_first_state_is_stale_as_the_loop_starts() -> peppygen::Result<()> {
    let mut rig = SimRig::boot(simulated_params(), 0.5).await?;
    rig.tick(STEP, Deliveries::Nobodys).await?;
    rig.left.deliver(rig.now).await;
    // The node has taken the state once it has answered a probe sent after it.
    let _ = check_arm_move::poll(&rig.harness, &probe(), DEADLINE).await;
    for _ in 0..20 {
        rig.tick(STEP, Deliveries::Nobodys).await?;
    }
    loop {
        rig.tick(STEP, Deliveries::AllButTheLeftArm).await?;
        let first = tokio::time::timeout(BRING_UP_POLL, rig.right.setpoints.recv()).await;
        if first.is_ok() {
            break;
        }
    }
    let goal = send_left_arm_move(&rig.harness, left_elbow_bent(), 0.0).await?;
    assert_eq!(
        goal.refusal.map(|refusal| refusal.kind),
        Some(move_arm_joints::FailureKind::ResourceUnavailable)
    );
    assert_eq!(rig.left.setpoints_so_far(), []);
    rig.harness.shutdown().await
}

/// Before the simulation clock's first tick nothing moves: the node streams
/// no setpoint and refuses a move, whose limb it cannot vouch for, with
/// `resource_unavailable`; its first steps come with the clock's ticks.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nothing_moves_before_the_first_tick() -> peppygen::Result<()> {
    let mut rig = SimRig::boot(simulated_params(), 0.5).await?;
    rig.left.deliver(rig.now).await;
    rig.right.deliver(rig.now).await;
    rig.left_gripper.deliver(rig.now).await;
    rig.right_gripper.deliver(rig.now).await;
    let refusal = move_arm_joints::send_goal(
        &rig.harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: left_elbow_bent(),
            duration_s: 0.5,
            settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
            settle_timeout_s: SETTLE_TIMEOUT_S,
            contact_gap_m: None,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        DEADLINE,
    )
    .await?
    .refusal
    .expect("no step vouches for the arm before the first tick");
    assert_eq!(
        refusal.kind,
        move_arm_joints::FailureKind::ResourceUnavailable
    );
    assert!(
        tokio::time::timeout(READ_WINDOW, rig.left.setpoints.recv())
            .await
            .is_err(),
        "the node streamed before the clock's first tick"
    );
    rig.first_setpoints().await?;
    rig.harness.shutdown().await
}

/// A goal's `action_time` counts the wall-clock time of the action, whatever
/// the simulation clock does: here the clock stands still for a second of
/// wall time in the middle of a move that plays under a second of simulated
/// time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn action_time_counts_wall_time() -> peppygen::Result<()> {
    const STANDING: Duration = Duration::from_secs(1);
    let mut rig = SimRig::start(simulated_params(), 0.5).await?;
    let ended =
        sent_left_joint_move(&rig.harness, left_elbow_bent(), 0.3, SETTLE_TIMEOUT_S).await?;
    for _ in 0..10 {
        rig.step(STEP).await?;
    }
    tokio::time::sleep(STANDING).await;
    rig.step_until(&ended, 200).await?;
    let data = match ended.await.expect("the goal's wait runs")? {
        move_arm_joints::ResultOutcome::Completed(data) => data,
        other => panic!("the move did not complete: {other:?}"),
    };
    assert!(
        data.action_time >= STANDING.as_secs_f64(),
        "action_time {} s",
        data.action_time
    );
    rig.harness.shutdown().await
}
