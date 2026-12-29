//! The control loop: it owns the velocity limiter, the follower of
//! drive_link's writer, the odometry, the wheel stream, the goal in flight
//! and every publisher of the wheels, the base's state and its transforms,
//! and it runs every event the node receives and every step on the node's
//! clock.
//!
//! Events run in arrival order: a wheel measurement, the writer's setpoint, an
//! accepted goal, a robot stop. After each event, at each tick of the node's
//! clock and at each of its steps, the loop runs every step that is due on
//! that clock. The rules each step, measurement and goal follow are the
//! README's ("The step", "The follower", "The robot stop", "The odometry and
//! the reports", "Goals"):
//! each wheel setpoint is control_core's [`WheelSetpoint::next`] within
//! [`BaseConfig::anchor_bound_rad`], an odometry epoch ends on
//! [`BaseConfig::wheel_reach_rad`], the wheels fall silent after
//! [`SILENT_AFTER_NS`], and the last report goes out again, while it is at
//! most [`SILENT_AFTER_NS`] old, before [`REPORT_PERIOD_NS`] pass without
//! one.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::drive_link;
use control_core::limiter::Limiter;
use control_core::move_slot::MoveSlot;
use control_core::node_clock::wire_from_ns;
use control_core::odometry::{Odometry, WheelSetpoint};
use control_core::planar_pose::PlanarPose;
use control_core::robot_tree::RobotTree;
use control_core::stop_reason::stop_reason;
use control_core::throttle::{LOG_WINDOW, Throttle};
use control_core::time::{nanoseconds, seconds};
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::base::joint_setpoints;
use peppygen::emitted_topics::base_state::base_states;
use peppygen::emitted_topics::drive_link::drive_states;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{LinkedPublisher, NodeRunner, ProducerRef, Result, Turn, write_access};
use peppylib::{Payload, TopicPublisher};
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

use crate::clock;
use crate::config::{BaseConfig, MotionLimits};
use crate::failure::{Failure, FailureKind};
use crate::follower::{Arrival, Follower};
use crate::goal::{DriveRequest, MoveRequest};
use crate::move_control::MoveController;
use crate::reports::{PendingWheels, StateReport};
use crate::rest::{RestWindow, Stillness};
use crate::status::{Admitted, BaseStatus, SetpointPermit};
use crate::transforms::{self, TransformsError};

/// The base's part name: the link id of its wheels, the name describe_base
/// answers and the name a robot stop answers when it stopped the base.
pub const BASE_NAME: &str = "base";

/// How old the wheels' newest measurement may be before they are silent
/// (ns): base_state's 0.5 s.
pub const SILENT_AFTER_NS: i64 = 500_000_000;

/// Whether a measurement stamped `stamp_ns` is at most [`SILENT_AFTER_NS`]
/// old at `at_ns`.
pub fn fresh_at(stamp_ns: i64, at_ns: i64) -> bool {
    (0..=SILENT_AFTER_NS).contains(&(at_ns - stamp_ns))
}

/// The longest the base goes without a base_states while the wheels report
/// (ns): base_state's 0.1 s.
const REPORT_PERIOD_NS: i64 = 100_000_000;

/// A measurement of both wheels, [left, right]: their angles (rad), and when
/// the wheels measured them on the node's clock (ns).
pub struct WheelState {
    pub positions: [f64; 2],
    pub timestamp_ns: i64,
    /// Receipt on the node clock, counting a simulator's pre-tick reading at its tick.
    pub received_ns: Option<i64>,
    pub steps_back: u64,
}

impl WheelState {
    pub fn fresh_at(&self, now_ns: i64) -> bool {
        fresh_at(self.timestamp_ns, now_ns)
            && self
                .received_ns
                .is_some_and(|receipt| fresh_at(receipt, now_ns))
    }
}

/// A goal the action handlers accepted, with the claim on the base it holds.
pub enum AcceptedGoal {
    Drive {
        request: DriveRequest,
        ctx: Box<drive_base::GoalContext>,
        claim: Admitted,
    },
    Move {
        request: MoveRequest,
        ctx: Box<move_base::GoalContext>,
        claim: Admitted,
    },
}

/// What the loop receives, in arrival order.
pub enum Event {
    Wheels(WheelState),
    /// The limiter counts from the stamp, stream ownership from receipt.
    Setpoint {
        velocity: PlanarTwist,
        stamp_ns: i64,
        received_ns: i64,
        permit: SetpointPermit,
        turn: Turn,
    },
    Goal(AcceptedGoal),
    /// The robot stop, answering the base's name when it ended a goal or the
    /// writer streamed.
    Stop {
        reason: String,
        reply: oneshot::Sender<Vec<String>>,
    },
}

impl Event {
    /// A velocity first applies at the grid point on or after receipt.
    /// Catch up earlier steps with the old command. Stops take effect at once.
    fn catch_up_before(&self, last_step_ns: Option<i64>, step_ns: i64) -> Option<i64> {
        let Self::Setpoint {
            velocity,
            received_ns,
            ..
        } = self
        else {
            return None;
        };
        let through_ns = grid_point_at_or_before(*received_ns - 1, step_ns);
        (*velocity != PlanarTwist::ZERO && last_step_ns? < through_ns).then_some(through_ns)
    }
}

/// A receipt time that puts a setpoint past drive_link's 0.5 s at `now_ns`:
/// the limiter takes such a setpoint as one that stopped, brings the base to
/// rest at its deceleration limits and then gives nothing.
fn expired_at(now_ns: i64) -> i64 {
    now_ns - drive_link::WINDOW_NS - 1
}

/// Why a goal fails when the base's clock reads earlier than a time the
/// base already stepped or admitted at.
const CLOCK_WENT_BACK: &str = "the base's clock went back";

/// Why a goal fails when the base's odometry starts over.
const ODOMETRY_STARTED_OVER: &str = "the base's odometry started over";

/// How an admitted goal ends as the loop takes it, when it does: cancelled
/// for a stop that came on its way, `stop`; failed when the base's clock went
/// back past its admission, or when the odometry it was placed by started
/// over; started otherwise.
fn refusal_at_start(
    stop: Option<String>,
    clock_went_back: bool,
    started_over: bool,
) -> Option<Outcome> {
    let failed = |message| Outcome::Failed(Failure::new(FailureKind::ResourceUnavailable, message));
    match (stop, clock_went_back, started_over) {
        (Some(reason), _, _) => Some(Outcome::Ending(Ending::Cancelled(reason))),
        (None, true, _) => Some(failed(CLOCK_WENT_BACK)),
        (None, false, true) => Some(failed(ODOMETRY_STARTED_OVER)),
        (None, false, false) => None,
    }
}

/// How a goal that comes to rest ends once the base rests.
#[derive(Clone, Debug)]
enum Ending {
    Completed,
    Cancelled(String),
}

/// How a goal ends: on its ending, or failed.
#[derive(Debug)]
enum Outcome {
    Ending(Ending),
    Failed(Failure),
}

/// How a goal that was to end on `ending` ends after a cancel for `reason`,
/// and whether the cancel changed it: a goal that runs, or that completed
/// and still comes to rest, ends cancelled; a goal already cancelled keeps
/// its reason. A stop and a caller's cancel each cancel by this rule.
fn cancelled(ending: Option<Ending>, reason: String) -> (Ending, bool) {
    match ending {
        None | Some(Ending::Completed) => (Ending::Cancelled(reason), true),
        Some(kept @ Ending::Cancelled(_)) => (kept, false),
    }
}

/// The motion a goal runs.
enum GoalMotion {
    /// The velocity, held for `hold_duration_ns` from `reached_ns`, the step
    /// at which the command reached it; then the command comes to 0 at
    /// `stopped_ns`, after which the base has `settle_timeout_ns` to rest.
    Drive {
        ctx: Box<drive_base::GoalContext>,
        velocity: PlanarTwist,
        hold_duration_ns: i64,
        settle_timeout_ns: i64,
        reached_ns: Option<i64>,
        stopped_ns: Option<i64>,
    },
    /// The steering of the move, its planned end, its settle timeout and
    /// the end of its settle (ns on the node's clock).
    Move {
        ctx: Box<move_base::GoalContext>,
        controller: MoveController,
        planned_end_ns: i64,
        settle_timeout_ns: i64,
        settle_end_ns: i64,
    },
}

impl GoalMotion {
    /// The goal's settle timeout (ns).
    fn settle_timeout_ns(&self) -> i64 {
        match self {
            Self::Drive {
                settle_timeout_ns, ..
            }
            | Self::Move {
                settle_timeout_ns, ..
            } => *settle_timeout_ns,
        }
    }
}

/// `pose`, a pose of the robot frame in odom, in the goal's frame: the robot
/// frame at `start` in odom when the goal started.
fn seen_from_start(pose: PlanarPose, start: PlanarPose) -> PlanarPose {
    pose.seen_from(start)
        .expect("two poses the odometry reaches lie a finite distance apart")
}

/// The motion an accepted goal runs from the time it was admitted at, a move
/// steering in the goal's frame, the robot frame at `start` in odom, and its
/// claim on the base.
fn goal_motion(accepted: AcceptedGoal, start: PlanarPose) -> (GoalMotion, Admitted) {
    match accepted {
        AcceptedGoal::Drive {
            request,
            ctx,
            claim,
        } => (
            GoalMotion::Drive {
                ctx,
                velocity: request.velocity,
                hold_duration_ns: request.hold_duration_ns,
                settle_timeout_ns: request.settle_timeout_ns,
                reached_ns: None,
                stopped_ns: None,
            },
            claim,
        ),
        AcceptedGoal::Move {
            request,
            ctx,
            claim,
        } => {
            let plan = request.plan;
            let planned_end_ns = claim.admitted_ns() + nanoseconds(plan.duration_s);
            (
                GoalMotion::Move {
                    ctx,
                    controller: MoveController::new(
                        seen_from_start(request.target, start),
                        plan,
                        request.tolerances,
                        request.steering,
                    ),
                    planned_end_ns,
                    settle_timeout_ns: request.settle_timeout_ns,
                    settle_end_ns: planned_end_ns + request.settle_timeout_ns,
                },
                claim,
            )
        }
    }
}

/// The goal in flight: where it started, how it ends once the base rests,
/// the end of the settle of a cancelled goal, and the claim on the base it
/// releases when it ends.
struct RunningGoal {
    start: PlanarPose,
    started: Instant,
    ending: Option<Ending>,
    /// The goal's settle timeout after the first step that found it
    /// cancelled (ns on the node's clock), once a step has.
    cancel_settle_end_ns: Option<i64>,
    motion: GoalMotion,
    claim: Admitted,
}

/// Whether `velocity` has reached `target` on every axis.
fn reached(velocity: PlanarTwist, target: PlanarTwist) -> bool {
    /// The relative difference below which a ramp has arrived: the last step
    /// of a ramp lands on its target up to a rounding of the sum.
    const ARRIVED: f64 = 1e-9;
    velocity
        .axes()
        .iter()
        .zip(target.axes())
        .all(|(value, target)| (value - target).abs() <= ARRIVED * target.abs().max(1.0))
}

/// Where the odometry places the robot frame in odom, and the time of its
/// newest measurement: the final pose of a goal.
#[derive(Clone, Copy, Debug)]
struct Located {
    pose: PlanarPose,
    timestamp: SystemTime,
}

/// End `$ctx`, the goal context of either action, on `$outcome`, with the
/// final pose `$located` given as `$action`'s `$final_pose` type, after
/// `$action_time` (s). Written once here because the two generated contexts
/// carry distinct types with an identical surface.
macro_rules! end_goal {
    ($ctx:expr, $outcome:expr, $located:expr, $action_time:expr, $action:ident::$final_pose:ident) => {{
        let Located { pose, timestamp } = $located;
        let (position, orientation) = transforms::position_and_orientation(pose);
        let final_pose = $action::$final_pose {
            frame: transforms::ODOMETRY_FRAME.to_owned(),
            timestamp,
            position,
            orientation,
        };
        match $outcome {
            Outcome::Ending(Ending::Completed) => $ctx.complete(final_pose, $action_time).await,
            Outcome::Ending(Ending::Cancelled(reason)) => {
                $ctx.complete_cancelled(reason, final_pose, $action_time)
                    .await
            }
            Outcome::Failed(failure) => $ctx.fail(failure.kind.into(), failure.message).await,
        }
    }};
}

impl RunningGoal {
    /// The accepted goal, started with the robot frame at `start`.
    fn new(accepted: AcceptedGoal, start: PlanarPose) -> Self {
        let (motion, claim) = goal_motion(accepted, start);
        Self {
            start,
            started: Instant::now(),
            ending: None,
            cancel_settle_end_ns: None,
            motion,
            claim,
        }
    }

    /// After the step at `now_ns`: the ending of a goal a cancel or a stop
    /// ended, once its settle timeout has passed from the first step that
    /// found it cancelled, the base rested or not.
    fn unsettled_cancel(&mut self, now_ns: i64) -> Option<Ending> {
        let Some(ending @ Ending::Cancelled(_)) = &self.ending else {
            return None;
        };
        let settle_end_ns = *self
            .cancel_settle_end_ns
            .get_or_insert(now_ns + self.motion.settle_timeout_ns());
        (now_ns >= settle_end_ns).then(|| ending.clone())
    }

    /// The reason of the cancel the goal's caller sent, if it did.
    fn cancel_reason(&self) -> Option<String> {
        let cause = match &self.motion {
            GoalMotion::Drive { ctx, .. } => ctx.cancel_cause(),
            GoalMotion::Move { ctx, .. } => ctx.cancel_cause(),
        };
        cause.map(|cause| cause.reason().to_string())
    }

    /// Cancel the goal for `reason` by [`cancelled`]'s rule; answers whether
    /// the cancel changed how it ends.
    fn cancel(&mut self, reason: String) -> bool {
        let (ending, changed) = cancelled(self.ending.take(), reason);
        self.ending = Some(ending);
        changed
    }

    /// End the goal on `outcome`, with the robot frame `located` in odom. The
    /// claim on the base drops first, so a goal sent on the outcome finds the
    /// base free. A failed goal gives no result.
    async fn finish(self, outcome: Outcome, located: Located) {
        let Self {
            started,
            motion,
            claim,
            ..
        } = self;
        drop(claim);
        let action_time = started.elapsed().as_secs_f64();
        let ended = match motion {
            GoalMotion::Drive { ctx, .. } => end_goal!(
                ctx,
                outcome,
                located,
                action_time,
                drive_base::DriveBaseResultFinalPose
            ),
            GoalMotion::Move { ctx, .. } => end_goal!(
                ctx,
                outcome,
                located,
                action_time,
                move_base::MoveBaseResultFinalPose
            ),
        };
        if let Err(e) = ended {
            error!("base goal end: {e}");
        }
    }

    /// The setpoint of the step at `now_ns`, with the robot frame at `pose`
    /// in the goal's frame and the limiter at `velocity`: zero once the goal
    /// has an ending.
    fn setpoint(
        &mut self,
        pose: PlanarPose,
        velocity: PlanarTwist,
        now_ns: i64,
        dt: f64,
    ) -> PlanarTwist {
        if self.ending.is_some() {
            return PlanarTwist::ZERO;
        }
        match &mut self.motion {
            GoalMotion::Drive {
                velocity,
                hold_duration_ns,
                reached_ns,
                ..
            } => {
                if reached_ns.is_some_and(|reached| now_ns >= reached + *hold_duration_ns) {
                    self.ending = Some(Ending::Completed);
                    return PlanarTwist::ZERO;
                }
                *velocity
            }
            GoalMotion::Move { controller, .. } => controller.command(pose, velocity, dt),
        }
    }

    /// After the step at `now_ns` left the limiter's command at `command`: a
    /// drive notes the step at which the command reached its velocity, and
    /// the step at which it came to 0 after the hold.
    fn note_command(&mut self, command: PlanarTwist, now_ns: i64) {
        let GoalMotion::Drive {
            velocity,
            reached_ns,
            stopped_ns,
            ..
        } = &mut self.motion
        else {
            return;
        };
        match self.ending {
            None if reached_ns.is_none() && reached(command, *velocity) => {
                *reached_ns = Some(now_ns);
            }
            Some(Ending::Completed) if stopped_ns.is_none() && command == PlanarTwist::ZERO => {
                *stopped_ns = Some(now_ns);
            }
            _ => {}
        }
    }

    /// After a step at `now_ns` at which the goal did not end, with the robot
    /// frame at `pose` in the goal's frame, the base commanded `command`,
    /// measured at `measured` and standing as `stillness` says: the
    /// `timeout` of a goal past its settle. A move's settle ends
    /// `settle_timeout_s` after its planned end while it runs; a completed
    /// drive's, that long after its command came to 0.
    fn settle_failure(
        &self,
        pose: PlanarPose,
        command: PlanarTwist,
        measured: PlanarTwist,
        stillness: Stillness,
        now_ns: i64,
    ) -> Option<Failure> {
        let message = match &self.motion {
            GoalMotion::Move {
                controller,
                settle_end_ns,
                ..
            } if self.ending.is_none() && now_ns >= *settle_end_ns => {
                controller.unsettled(pose, command, measured, stillness)
            }
            GoalMotion::Drive {
                settle_timeout_ns,
                stopped_ns: Some(stopped_ns),
                ..
            } if matches!(self.ending, Some(Ending::Completed))
                && now_ns >= stopped_ns + settle_timeout_ns =>
            {
                format!(
                    "the base still moves at {:.3} m/s along x and turns at {:.3} rad/s \
                     {:.3} s after the command reached 0",
                    measured.linear_x(),
                    measured.angular_z(),
                    seconds(*settle_timeout_ns)
                )
            }
            _ => return None,
        };
        Some(Failure::new(FailureKind::Timeout, message))
    }

    /// How the goal ends after the step at `now_ns`, with the robot frame at
    /// `pose` in the goal's frame and the base standing as `stillness` says,
    /// or `None` while it runs on: its ending once the base is at rest, the
    /// limiter commanding 0, and a move's completion once, at or after its
    /// planned end, the base is at rest within both tolerances.
    fn ready_ending(&self, pose: PlanarPose, now_ns: i64, stillness: Stillness) -> Option<Ending> {
        if stillness != Stillness::AtRest {
            return None;
        }
        if let Some(ending) = &self.ending {
            return Some(ending.clone());
        }
        match &self.motion {
            GoalMotion::Move {
                controller,
                planned_end_ns,
                ..
            } if now_ns >= *planned_end_ns && controller.within_tolerances(pose) => {
                Some(Ending::Completed)
            }
            _ => None,
        }
    }

    async fn publish_feedback(&self, pose: PlanarPose) {
        let GoalMotion::Move {
            ctx, controller, ..
        } = &self.motion
        else {
            return;
        };
        let (distance, yaw) = controller.remaining(pose);
        if let Err(e) = ctx.publish_feedback(distance, yaw).await {
            warn!("move_base feedback: {e}");
        }
    }
}

/// Whom a topic of the loop goes to: everyone who reads it, or the wheels,
/// under this node's write access to them.
enum Publisher {
    Readers(TopicPublisher),
    Wheels {
        device: ProducerRef,
        publisher: Box<LinkedPublisher>,
    },
}

impl Publisher {
    async fn publish(&self, message: Payload) -> Result<()> {
        match self {
            Self::Readers(publisher) => publisher.publish(message).await,
            Self::Wheels { device, publisher } => publisher.publish(device, message).await,
        }
    }
}

/// One topic the loop publishes on, named `what`, with the throttle of its
/// failure log: a message that fails to build or to publish fails at every
/// step, and the log says so once per [`LOG_WINDOW`] per topic.
struct Slot {
    publisher: Publisher,
    what: &'static str,
    error_log: Throttle,
}

impl Slot {
    fn new(what: &'static str, publisher: Publisher) -> Self {
        Self {
            publisher,
            what,
            error_log: Throttle::new(LOG_WINDOW),
        }
    }

    /// Emit one failure line for this topic, at most once per [`LOG_WINDOW`].
    fn log_throttled(&mut self, emit: impl FnOnce()) {
        if self.error_log.admit() {
            emit();
        }
    }

    /// Publish `message`, the log naming the topic and why when the message
    /// is not built or not sent.
    async fn publish(&mut self, message: Result<Payload>) {
        let what = self.what;
        let message = match message {
            Ok(message) => message,
            Err(e) => return self.log_throttled(|| error!("{what} build: {e}")),
        };
        if let Err(e) = self.publisher.publish(message).await {
            self.log_throttled(|| warn!("{what} publish: {e}"));
        }
    }
}

/// Every publisher the loop owns.
pub struct Publishers {
    wheels: Slot,
    base_states: Slot,
    drive_states: Slot,
    transforms: Slot,
    /// The robot's tree, which takes each message of the base's transforms as
    /// it is published, under `measured_by`.
    tree: Arc<RobotTree>,
    /// This base as a publisher of the robot's tree: its core node and its
    /// instance id.
    measured_by: TreePublisher,
}

impl Publishers {
    pub async fn declare(runner: &NodeRunner, tree: Arc<RobotTree>) -> Result<Self> {
        let processor = runner.processor();
        let to_readers = |what, publisher| Slot::new(what, Publisher::Readers(publisher));
        let wheels = Publisher::Wheels {
            device: write_access::base::bound_producer(runner).clone(),
            publisher: Box::new(joint_setpoints::declare_publisher(runner).await?),
        };
        Ok(Self {
            wheels: Slot::new("wheel joint_setpoints", wheels),
            base_states: to_readers("base_states", base_states::declare_publisher(runner).await?),
            drive_states: to_readers(
                "drive_states",
                drive_states::declare_publisher(runner).await?,
            ),
            transforms: to_readers("transforms", transforms::declare_publisher(runner).await?),
            tree,
            measured_by: TreePublisher {
                core_node: processor.bound_core_node().to_owned(),
                instance_id: processor.bound_instance_id().to_owned(),
            },
        })
    }

    /// The robot's tree the base's transforms go to.
    pub fn tree(&self) -> &Arc<RobotTree> {
        &self.tree
    }
}

/// The last whole multiple of `period` at or before `now`.
fn grid_point_at_or_before(now: i64, period: i64) -> i64 {
    now.div_euclid(period) * period
}

/// One odometry epoch: its odometry_start_timestamp on the wall clock, the
/// last measurement the odometry took, the wheel setpoint last sent, and
/// whether the base's clock went back to before its last measurement, which
/// closes it: a closed epoch takes no measurement and its wheels report
/// nothing, while the wheel setpoints run on from the one it sent last until
/// the next measurement starts a new epoch.
struct Epoch {
    odometry_start: SystemTime,
    last: WheelState,
    sent: Option<WheelSetpoint>,
    closed: bool,
}

impl Epoch {
    /// Whether `state` continues the epoch: an open one, `state` stamped at or
    /// after its last measurement, each wheel within `reach_rad` of the time
    /// between them (s) of its last angle.
    fn continues_with(&self, state: &WheelState, reach_rad: impl Fn(f64) -> f64) -> bool {
        let reach = reach_rad(seconds(state.timestamp_ns - self.last.timestamp_ns));
        !self.closed
            && state.timestamp_ns >= self.last.timestamp_ns
            && state
                .positions
                .iter()
                .zip(self.last.positions)
                .all(|(now, last)| (now - last).abs() <= reach)
    }
}

/// The report last published, and when on the node's clock (ns).
#[derive(Clone, Copy)]
struct Published {
    report: StateReport,
    at_ns: i64,
}

/// The control loop's state.
pub struct Base {
    config: Arc<BaseConfig>,
    status: BaseStatus,
    limits: Limiter,
    follower: Follower,
    /// The turn of the setpoint that the limiter took last from the writer,
    /// until the base comes to rest for the end of that turn.
    written_in: Option<Turn>,
    odometry: Odometry,
    /// The odometry epoch: `None` before the first measurement. An epoch
    /// whose last measurement lies after a time the base's clock went back
    /// to stays here closed ([`Epoch`]) until the next measurement starts
    /// one.
    epoch: Option<Epoch>,
    /// The zero-rate hold sent before the first clock tick.
    startup_hold: Option<[f64; 2]>,
    /// Whether the last step found the wheels silent, with no measurement
    /// taken since.
    silent: bool,
    goal: Option<RunningGoal>,
    /// The base's move slot, which an admitted goal holds on its way to the
    /// loop and while it runs.
    slot: MoveSlot,
    /// The last step the loop ran, on the node's clock (ns).
    last_step_ns: Option<i64>,
    /// The first step of the limiter's newest run of steps that each
    /// executed a velocity other than 0, on the node's clock (ns): `None`
    /// while it executes 0.
    executing_since_ns: Option<i64>,
    /// Wheel measurements waiting for the clock to reach them.
    pending: PendingWheels,
    published: Option<Published>,
    rest: RestWindow,
    publishers: Publishers,
    /// The odometry_start_timestamp of the newest epoch.
    last_odometry_start: Option<SystemTime>,
}

impl Base {
    pub fn new(
        config: Arc<BaseConfig>,
        status: BaseStatus,
        slot: MoveSlot,
        publishers: Publishers,
    ) -> Self {
        Self {
            limits: config.limiter.start(),
            follower: Follower::new(status.gate().clone()),
            written_in: None,
            odometry: config.odometry.clone(),
            config,
            status,
            epoch: None,
            startup_hold: None,
            silent: false,
            goal: None,
            slot,
            last_step_ns: None,
            executing_since_ns: None,
            pending: PendingWheels::default(),
            published: None,
            rest: RestWindow::default(),
            publishers,
            last_odometry_start: None,
        }
    }

    /// The robot frame in the odometry frame, its heading wrapped.
    fn pose(&self) -> PlanarPose {
        PlanarPose::new(
            self.odometry.x(),
            self.odometry.y(),
            normalize_angle(self.odometry.heading()),
        )
        .expect("the odometry takes finite updates alone")
    }

    /// Where the odometry places the robot frame in odom, at the time of the
    /// newest reached wheel measurement.
    fn located(&self) -> Located {
        let measured_ns = self
            .epoch
            .as_ref()
            .map_or(0, |epoch| epoch.last.timestamp_ns);
        Located {
            pose: self.pose(),
            timestamp: wire_from_ns(measured_ns),
        }
    }

    /// The velocity the odometry measures.
    fn measured_velocity(&self) -> PlanarTwist {
        PlanarTwist::new(self.odometry.linear(), 0.0, self.odometry.angular())
            .expect("the odometry takes finite updates alone")
    }

    /// How the base stands at `now_ns`: base_state's rest holds while the
    /// wheels report and the rest window holds it, the limiter's command is
    /// its last velocity, and it has executed a velocity other than 0 since
    /// `executing_since_ns`.
    fn stillness(&self, now_ns: i64) -> Stillness {
        Stillness::of(
            self.wheels_report_at(now_ns) && self.rest.rests(self.config.rest.bounds()),
            self.limits.last_velocity(),
            self.executing_since_ns.map(|since| now_ns - since),
        )
    }

    /// Whether the wheels report, as of `now_ns`: base_state's motion sensing
    /// is not silent. The follower holds the base while it is.
    fn set_reporting(&mut self, reporting: bool, now_ns: i64) {
        self.status.set_wheels_report(reporting);
        match reporting {
            true => self.follower.silence_ends(),
            false => self.follower.silence_starts(now_ns),
        }
    }

    /// The odometry_start_timestamp of a new epoch: the wall clock now, or
    /// 1 ns past the last epoch's when the wall clock reads no later, so it
    /// is a value base_states has not carried before.
    fn new_odometry_start(&mut self) -> SystemTime {
        let now = SystemTime::now();
        let start = match self.last_odometry_start {
            Some(last) if now <= last => last + Duration::from_nanos(1),
            _ => now,
        };
        self.last_odometry_start = Some(start);
        start
    }

    /// Only a reached measurement can keep the wheels reporting.
    fn wheels_report_at(&self, now_ns: i64) -> bool {
        self.epoch
            .as_ref()
            .is_some_and(|epoch| !self.silent && !epoch.closed && epoch.last.fresh_at(now_ns))
    }

    /// End the goal in flight on `outcome` at once, wherever the base
    /// stands. A goal that ends while the limiter's command is not 0 leaves
    /// the base coming to rest from it, which refuses a goal until a step
    /// finds the command at 0.
    async fn end_goal_now(&mut self, outcome: Outcome) {
        let Some(goal) = self.goal.take() else { return };
        self.status
            .set_resting(self.limits.last_velocity() != PlanarTwist::ZERO);
        goal.finish(outcome, self.located()).await;
    }

    /// Bring the base to rest from `at_ns`: the limiter takes a zero
    /// setpoint past drive_link's 0.5 s at that time.
    fn bring_to_rest(&mut self, at_ns: i64) {
        self.limits
            .take_setpoint(PlanarTwist::ZERO, expired_at(at_ns));
    }

    /// Fail the goal in flight with `failure` at once, and bring the base to
    /// rest from it at `at_ns`.
    async fn fail_goal_now(&mut self, failure: Failure, at_ns: i64) {
        if self.goal.is_none() {
            return;
        }
        self.end_goal_now(Outcome::Failed(failure)).await;
        self.bring_to_rest(at_ns);
    }

    /// Cancel the goal in flight for `reason`, after a cancel its caller sent
    /// first, which keeps its reason: whether this changed how the goal
    /// ends, false with no goal in flight. A goal that runs, or that
    /// completed and still comes to rest, then comes to rest and ends
    /// cancelled.
    fn cancel_running_goal(&mut self, reason: String) -> bool {
        let Some(goal) = &mut self.goal else {
            return false;
        };
        if let Some(cancel) = goal.cancel_reason() {
            goal.cancel(cancel);
        }
        goal.cancel(reason)
    }

    pub async fn handle(&mut self, event: Event) {
        match event {
            Event::Wheels(state) => self.take_wheels(state).await,
            Event::Setpoint {
                velocity,
                stamp_ns,
                received_ns,
                permit,
                turn,
            } => self.take_setpoint(velocity, stamp_ns, received_ns, permit, turn),
            Event::Goal(goal) => self.start_goal(goal).await,
            Event::Stop { reason, reply } => {
                let _ = reply.send(self.stop(&reason));
            }
        }
    }

    /// Hold the wheels at their first measurement, even before the simulation
    /// clock starts: they can still be turning. Wheel transforms carry the
    /// sensor stamp. Odometry waits for the clock to reach it.
    async fn take_wheels(&mut self, state: WheelState) {
        if self.epoch.is_none() && self.startup_hold.is_none() && state.received_ns.is_none() {
            self.publish_wheel_setpoint(state.timestamp_ns, state.positions, [0.0; 2])
                .await;
            self.startup_hold = Some(state.positions);
        }
        let wheels = self
            .config
            .joint_transforms
            .message_at(wire_from_ns(state.timestamp_ns), state.positions);
        self.publish_transforms(wheels).await;
        self.pending.push(state);
    }

    fn continues_epoch(&self, state: &WheelState) -> bool {
        self.epoch.as_ref().is_some_and(|epoch| {
            epoch.continues_with(state, |dt_s| self.config.wheel_reach_rad(dt_s))
        })
    }

    /// Integrate each reached measurement once, in timestamp order.
    async fn reach_wheels(&mut self, now_ns: i64) {
        while let Some(state) = self.pending.take_reached(now_ns) {
            if self.continues_epoch(&state) {
                self.continue_epoch(state);
            } else {
                self.start_epoch(state).await;
            }
        }
    }

    /// Start a new odometry epoch on `state`: the odometry starts at the
    /// origin, anchored on its angles, the wheel setpoints anchor on them,
    /// the wheels hold where they stand, a setpoint of rate 0 at the measured
    /// angles sent at once, the limiter starts over at rest, so no step
    /// moves the base again before a goal or the writer asks it to, and
    /// base_states' rest and reports start over. When an open epoch ran, the
    /// wheels' positions started over, and a goal in flight fails with
    /// `resource_unavailable`. The goals are placed by the new odometry from
    /// its first report on ([`Base::publish`]).
    async fn start_epoch(&mut self, state: WheelState) {
        if self.epoch.as_ref().is_some_and(|epoch| !epoch.closed) {
            warn!(
                "the wheels started over at {} ns: the odometry starts over",
                state.timestamp_ns
            );
            let failure = Failure::new(FailureKind::ResourceUnavailable, ODOMETRY_STARTED_OVER);
            self.end_goal_now(Outcome::Failed(failure)).await;
        }
        // The hold stops the base: the limiter's command starts at 0, as
        // base_state's limiter has it from the step at which the base's
        // drives stop the base by themselves.
        self.limits = self.config.limiter.start();
        self.executing_since_ns = None;
        self.status.start_epoch();
        let [left, right] = state.positions;
        self.odometry = self.config.odometry.clone();
        self.odometry
            .anchor_wheels(left, right)
            .expect("the wheel stream drops every measurement whose angles are not finite");
        let odometry_start = self.new_odometry_start();
        let held_ns = clock::now_ns().unwrap_or(state.timestamp_ns);
        self.epoch = Some(Epoch {
            odometry_start,
            last: state,
            sent: None,
            closed: false,
        });
        self.silent = false;
        self.published = None;
        self.rest.clear();
        if self.startup_hold.take() != Some([left, right]) {
            self.send_wheel_setpoint(PlanarTwist::ZERO, true, held_ns)
                .await;
        }
    }

    /// Integrate `state` into the odometry over the time since the epoch's
    /// last measurement, a silence included; after a silence, the wheel
    /// setpoints anchor on its angles.
    fn continue_epoch(&mut self, state: WheelState) {
        let Some(epoch) = self.epoch.as_mut() else {
            return;
        };
        let [left, right] = state.positions;
        let dt = seconds(state.timestamp_ns - epoch.last.timestamp_ns);
        if !self.odometry.update_from_positions(left, right, dt) {
            return;
        }
        epoch.last = state;
        if self.silent {
            epoch.sent = None;
            self.silent = false;
        }
    }

    fn apply_fleet_hold(&mut self, now_ns: i64) {
        let unstarted = self.goal.is_none().then_some(&self.slot);
        if let Some(reason) = self.status.take_hold(unstarted) {
            self.cancel_running_goal(reason);
            self.bring_to_rest(now_ns);
        }
    }

    /// The last setpoint of a writer can be lost, so the end of its turn
    /// brings the base to rest by itself. A goal in flight sets its own
    /// velocity after this, in the same step.
    fn rest_after_an_ended_turn(&mut self, now_ns: i64) {
        if self.written_in.take_if(|turn| !turn.is_active()).is_some() {
            self.bring_to_rest(now_ns);
        }
    }

    /// Motion can expire during transform placement or in the event queue, and
    /// so can the turn of its writer: a setpoint of a turn that ended counts
    /// for nothing. The permit keeps the turn from ending before the setpoint
    /// is taken as a whole.
    fn take_setpoint(
        &mut self,
        velocity: PlanarTwist,
        stamp_ns: i64,
        received_ns: i64,
        permit: SetpointPermit,
        turn: Turn,
    ) {
        let Some(_applying) = turn.try_apply() else {
            return;
        };
        let now_ns = clock::now_ns().unwrap_or(received_ns);
        if velocity != PlanarTwist::ZERO
            && (received_ns > now_ns || !drive_link::LEADER_STREAM.streams(Some(stamp_ns), now_ns))
        {
            return;
        }
        let received_ns = received_ns.min(now_ns);
        self.apply_fleet_hold(received_ns);
        let arrival = Arrival {
            at_ns: received_ns,
            turn: turn.clone(),
        };
        let current = self.status.note_setpoint(arrival.clone(), permit);
        if self.follower.setpoint(arrival, self.slot.is_claimed()) && current {
            self.limits.take_setpoint(velocity, stamp_ns.min(now_ns));
            self.written_in = Some(turn.clone());
        }
    }

    /// Start an accepted goal in the robot frame where the base stands, or
    /// end it at once: cancelled for a stop that came while it was on its
    /// way to the loop, and failed when the base's clock reads earlier than
    /// its admission or its odometry resets by the next limiter step.
    async fn start_goal(&mut self, accepted: AcceptedGoal) {
        let goal = RunningGoal::new(accepted, self.pose());
        let admitted_ns = goal.claim.admitted_ns();
        let clock_went_back = clock::now_ns().is_some_and(|now_ns| now_ns < admitted_ns);
        let reset_pending = self.pending.first().is_some_and(|state| {
            state.timestamp_ns - admitted_ns <= self.config.step_ns && !self.continues_epoch(state)
        });
        let odometry_start = self.epoch.as_ref().map(|epoch| epoch.odometry_start);
        let refusal = refusal_at_start(
            self.slot.take_stop(),
            clock_went_back,
            reset_pending || Some(goal.claim.odometry_start()) != odometry_start,
        );
        match refusal {
            None => self.goal = Some(goal),
            Some(outcome) => goal.finish(outcome, self.located()).await,
        }
    }

    /// The robot stop: a goal that runs, or that completed and still comes
    /// to rest, comes to rest and ends cancelled for the stop; a goal
    /// admitted and on its way to the loop ends cancelled for it as it
    /// arrives. The follower holds the base against the writer, and the
    /// limiter brings the base to rest. Answers the base's name when the
    /// stop changed how a goal ends or the writer streamed.
    fn stop(&mut self, reason: &str) -> Vec<String> {
        let reason = stop_reason(reason);
        info!("robot stop: {reason}");
        let ended_goal = if self.goal.is_some() {
            self.cancel_running_goal(reason)
        } else {
            self.slot.stop_unstarted(&reason)
        };
        let stream_live = match clock::now_ns() {
            Some(now_ns) => {
                self.bring_to_rest(now_ns);
                self.follower.stop(now_ns)
            }
            None => false,
        };
        if !(ended_goal || stream_live) {
            return Vec::new();
        }
        vec![BASE_NAME.to_string()]
    }

    /// Run every step due on the node's clock, then publish the report of the
    /// newest measurement the clock has reached. A rewind starts the base's
    /// timing over, even between two steps of the limiter. With no step
    /// yet, the first falls on the grid point at or before the clock's time,
    /// so a clock that reads between grid points steps the base at once.
    async fn advance(&mut self, now_ns: i64, steps_back: u64, rewound: bool) {
        let old_pending = self.pending.discard_before(steps_back);
        if let Some(last_ns) = self
            .last_step_ns
            .filter(|&last_ns| rewound || now_ns < last_ns)
        {
            self.start_timing_over(last_ns, now_ns, old_pending).await;
        }
        self.run_steps(now_ns, now_ns).await;
        self.reach_wheels(now_ns).await;
        self.publish_reports(now_ns).await;
    }

    /// Judge early wheel arrivals at the clock time even when a command
    /// splits the steps due on the same tick.
    async fn run_steps(&mut self, now_ns: i64, through_ns: i64) {
        self.pending.advance(self.last_step_ns, now_ns);
        let step_ns = self.config.step_ns;
        let mut next_ns = self.last_step_ns.map_or_else(
            || grid_point_at_or_before(now_ns, step_ns),
            |last_ns| last_ns + step_ns,
        );
        while next_ns <= through_ns {
            self.step(next_ns).await;
            next_ns += step_ns;
        }
    }

    /// The base's timing starts over at `now_ns` after a rewind. A goal
    /// in flight fails with
    /// `resource_unavailable` and the base comes to rest through the
    /// limiter, the steps fall on the grid of the new time, the writer's
    /// stream and the robot stop's hold last on from `now_ns`, and an epoch
    /// with an unreached or queued measurement closes, so the wheels
    /// start a new epoch on their next measurement.
    async fn start_timing_over(&mut self, last_step_ns: i64, now_ns: i64, old_pending: bool) {
        warn!("the base's clock went back to {now_ns} ns: its timing starts over");
        let failure = Failure::new(FailureKind::ResourceUnavailable, CLOCK_WENT_BACK);
        self.fail_goal_now(failure, now_ns).await;
        self.bring_to_rest(now_ns);
        // Run each grid point at most once when the rewind stays between steps.
        self.last_step_ns = (last_step_ns == grid_point_at_or_before(now_ns, self.config.step_ns))
            .then_some(last_step_ns);
        self.executing_since_ns = None;
        self.follower.clock_went_back(last_step_ns, now_ns);
        self.status.clock_went_back(now_ns);
        if let Some(epoch) = self
            .epoch
            .as_mut()
            .filter(|epoch| epoch.last.timestamp_ns > now_ns || old_pending)
        {
            epoch.closed = true;
            self.published = None;
            self.rest.clear();
            self.set_reporting(false, now_ns);
        }
        self.startup_hold = None;
    }

    /// One step of the limiter at `now_ns`, the wheels judged at that time.
    async fn step(&mut self, now_ns: i64) {
        self.reach_wheels(now_ns).await;
        self.last_step_ns = Some(now_ns);
        let reporting = self.wheels_report_at(now_ns);
        self.set_reporting(reporting, now_ns);
        if !reporting {
            self.silent = true;
            let failure = Failure::new(
                FailureKind::ResourceUnavailable,
                "the wheels stopped reporting, or the base lost the write access to them",
            );
            self.fail_goal_now(failure, now_ns).await;
            // A base on silent wheels takes no setpoint, the writer's
            // included.
            self.bring_to_rest(now_ns);
        }
        self.apply_fleet_hold(now_ns);
        self.rest_after_an_ended_turn(now_ns);
        let dt = seconds(self.config.step_ns);
        let pose = self.pose();
        let velocity = self.limits.last_velocity();
        if let Some(goal) = &mut self.goal {
            if let Some(reason) = goal.cancel_reason() {
                goal.cancel(reason);
            }
            let setpoint = goal.setpoint(seen_from_start(pose, goal.start), velocity, now_ns, dt);
            self.limits.take_setpoint(setpoint, now_ns);
        }
        let output = self.limits.tick(now_ns);
        self.executing_since_ns = match output {
            Some(executed) if executed != PlanarTwist::ZERO => {
                Some(self.executing_since_ns.unwrap_or(now_ns))
            }
            _ => None,
        };
        let command = self.limits.last_velocity();
        if command == PlanarTwist::ZERO {
            self.status.set_resting(false);
        }
        if let Some(velocity) = output {
            self.send_wheel_setpoint(velocity, reporting, now_ns).await;
        }
        self.publish_reports(now_ns).await;
        let stillness = self.stillness(now_ns);
        let measured = self.measured_velocity();
        let Some(goal) = &mut self.goal else { return };
        goal.note_command(command, now_ns);
        let pose = seen_from_start(pose, goal.start);
        // Completion is decided first: a base that rests within its
        // tolerances when its settle ends completes.
        if let Some(ending) = goal.ready_ending(pose, now_ns, stillness) {
            return self.end_goal_now(Outcome::Ending(ending)).await;
        }
        if let Some(ending) = goal.unsettled_cancel(now_ns) {
            warn!(
                "the base still moves at {:.3} m/s along x and turns at {:.3} rad/s \
                 {:.3} s after its goal was cancelled: the goal ends",
                measured.linear_x(),
                measured.angular_z(),
                seconds(goal.motion.settle_timeout_ns())
            );
            return self.end_goal_now(Outcome::Ending(ending)).await;
        }
        if let Some(failure) = goal.settle_failure(pose, command, measured, stillness, now_ns) {
            return self.fail_goal_now(failure, now_ns).await;
        }
        goal.publish_feedback(pose).await;
    }

    /// Stream the wheel setpoint of `velocity` over one step
    /// ([`WheelSetpoint::next`]) on the measured angles while the wheels are
    /// `reporting`; while they are silent, on the angles the setpoint last
    /// sent in the epoch put them at, so each wheel runs on from it.
    async fn send_wheel_setpoint(&mut self, velocity: PlanarTwist, reporting: bool, now_ns: i64) {
        let rates = self.config.wheels.wheel_rates(velocity);
        let dt = seconds(self.config.step_ns);
        let bound = self.config.anchor_bound_rad();
        let Some(epoch) = self.epoch.as_mut() else {
            return;
        };
        let measured = match epoch.sent {
            Some(sent) if !reporting => sent.positions,
            _ => epoch.last.positions,
        };
        let setpoint = WheelSetpoint::next(epoch.sent, measured, rates, bound, dt);
        epoch.sent = Some(setpoint);
        self.publish_wheel_setpoint(now_ns, setpoint.positions, setpoint.rates)
            .await;
    }

    async fn publish_wheel_setpoint(&mut self, now_ns: i64, positions: [f64; 2], rates: [f64; 2]) {
        let message =
            joint_setpoints::build_message(wire_from_ns(now_ns), positions, rates, Vec::new());
        self.publishers.wheels.publish(message).await;
    }

    /// Take `message` into the robot's tree and publish it on transforms, the
    /// log naming why a set of transforms makes no message: whether the tree
    /// took it.
    async fn publish_transforms(
        &mut self,
        message: std::result::Result<MovingMessage, TransformsError>,
    ) -> bool {
        let publishers = &mut self.publishers;
        let message = match message {
            Ok(message) => message,
            Err(e) => {
                publishers
                    .transforms
                    .log_throttled(|| error!("transforms build: {e}"));
                return false;
            }
        };
        let taken = publishers
            .tree
            .take_moving(&publishers.measured_by, &message);
        if let Err(e) = &taken {
            publishers
                .transforms
                .log_throttled(|| error!("the robot's tree refused the transforms: {e}"));
        }
        let payload = transforms::payload(message);
        publishers.transforms.publish(payload).await;
        taken.is_ok()
    }

    /// At `now_ns`, while the wheels report: publish the report of the newest
    /// measurement the clock has reached since the last one; with none,
    /// publish the last one again, while it is at most [`SILENT_AFTER_NS`]
    /// old, when waiting a step more would leave [`REPORT_PERIOD_NS`]
    /// without one.
    async fn publish_reports(&mut self, now_ns: i64) {
        if !self.wheels_report_at(now_ns) {
            return;
        }
        let epoch = self.epoch.as_ref().expect("reporting wheels have an epoch");
        if let Some(Published { report, at_ns }) = self.published
            && report.timestamp_ns == epoch.last.timestamp_ns
        {
            if now_ns - at_ns + self.config.step_ns > REPORT_PERIOD_NS {
                self.publish(report, now_ns).await;
            }
            return;
        }
        let report = StateReport {
            timestamp_ns: epoch.last.timestamp_ns,
            odometry_start: epoch.odometry_start,
            pose: self.pose(),
            linear: self.odometry.linear(),
            angular: self.odometry.angular(),
        };
        self.set_reporting(true, now_ns);
        self.rest
            .note(report.timestamp_ns, [report.linear, 0.0, report.angular]);
        self.publish(report, now_ns).await;
    }

    /// Publish `report` at `now_ns`: first the transform odom to
    /// base_footprint on transforms, which the robot's tree takes, the goals
    /// placed by the report's odometry from then
    /// ([`BaseStatus::odometry_start`]); then base_states, and drive_states to
    /// the writer with the limits describe_base answers
    /// ([`BaseConfig::motion_limits`]) and its follow_state. A goal sent on a
    /// base_states is so placed by the odometry it reports. The mode is
    /// standing while the base rests by base_state's rule as of the report and
    /// moving otherwise: the node senses no state of the base's drives. The
    /// base carries no limb, so its parts stand within its footprint.
    async fn publish(&mut self, report: StateReport, now_ns: i64) {
        self.published = Some(Published {
            report,
            at_ns: now_ns,
        });
        let StateReport {
            timestamp_ns,
            odometry_start,
            pose,
            linear,
            angular,
        } = report;
        let timestamp = wire_from_ns(timestamp_ns);
        let odometry = transforms::odometry_message(timestamp, pose, odometry_start);
        if self.publish_transforms(odometry).await {
            self.status.set_odometry_start(odometry_start);
        }
        let (position, orientation) = transforms::position_and_orientation(pose);
        let (linear_velocity, angular_velocity) = ([linear, 0.0, 0.0], [0.0, 0.0, angular]);
        let mode = match self.rest.rests(self.config.rest.bounds()) {
            true => "standing",
            false => "moving",
        };
        let base = base_states::build_message(
            timestamp,
            odometry_start,
            transforms::ODOMETRY_FRAME.to_owned(),
            transforms::ROBOT_FRAME.to_owned(),
            base_states::MessagePose {
                position,
                orientation,
            },
            base_states::MessageTwist {
                linear_velocity,
                angular_velocity,
            },
            mode.to_string(),
            true,
        );
        self.publishers.base_states.publish(base).await;
        let (follow_state, motion_epoch) =
            self.status.drive_state(&self.follower, now_ns, &self.slot);
        let MotionLimits {
            linear: linear_limits,
            angular: angular_limits,
        } = self.config.motion_limits();
        let drive = drive_states::build_message(
            timestamp,
            odometry_start,
            transforms::ODOMETRY_FRAME.to_owned(),
            transforms::ROBOT_FRAME.to_owned(),
            drive_states::MessagePose {
                position,
                orientation,
            },
            drive_states::MessageTwist {
                linear_velocity,
                angular_velocity,
            },
            mode.to_string(),
            true,
            drive_states::MessageLinearLimits {
                min_velocity: linear_limits.min_velocity,
                max_velocity: linear_limits.max_velocity,
                max_acceleration: linear_limits.max_acceleration,
                max_deceleration: linear_limits.max_deceleration,
                deadband: linear_limits.deadband,
                rest_velocity: linear_limits.rest_velocity,
            },
            drive_states::MessageAngularLimits {
                min_rate: angular_limits.min_rate,
                max_rate: angular_limits.max_rate,
                max_acceleration: angular_limits.max_acceleration,
                max_deceleration: angular_limits.max_deceleration,
                deadband: angular_limits.deadband,
                rest_rate: angular_limits.rest_rate,
            },
            follow_state.as_str().to_string(),
            motion_epoch,
        );
        self.publishers.drive_states.publish(drive).await;
    }
}

/// Run the loop until `cancelled` resolves or every event sender is gone.
/// Besides each event, the loop wakes at each tick of a simulated `clock`,
/// the first, one back and one between the limiter's steps included, and at
/// each step of the limiter's period on `clock`, which under wall time steps
/// it while no event arrives. Every time the loop reads is that clock.
pub async fn run(
    mut base: Base,
    mut events: mpsc::Receiver<Event>,
    mut clock: PeppyClock,
    cancelled: impl Future<Output = ()>,
) {
    let mut cancelled = std::pin::pin!(cancelled);
    let step = Duration::from_nanos(base.config.step_ns.unsigned_abs());
    let mut steps_back = clock.steps_back();
    let mut steps = clock
        .steps(step)
        .expect("control_core's limiter steps every 1 to 50 ms");
    loop {
        tokio::select! {
            biased;
            () = &mut cancelled => return,
            event = events.recv() => match event {
                Some(event) => {
                    let step_ns = base.config.step_ns;
                    if let Some(through_ns) = event.catch_up_before(base.last_step_ns, step_ns)
                        && let Some(now_ns) = clock::now_ns()
                        && through_ns <= now_ns
                        && clock.steps_back() == steps_back
                    {
                        base.run_steps(now_ns, through_ns).await;
                    }
                    base.handle(event).await;
                }
                None => return,
            },
            _ = clock.next_tick() => {}
            _ = steps.next_step() => {}
        }
        let count = clock.steps_back();
        let Some(now_ns) = clock::now_ns() else {
            continue;
        };
        if clock.steps_back() != count {
            // A new tick is waiting. Read its time and rewind count together.
            continue;
        }
        base.advance(now_ns, count, count != steps_back).await;
        steps_back = count;
    }
}

#[cfg(test)]
mod tests;
