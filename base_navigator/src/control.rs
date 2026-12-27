//! The control loop: it owns the goal in flight, a navigate_to_pose, a
//! navigate_through_poses, a follow_path, a spin, a drive_on_heading or a
//! back_up, and steps it on the node's clock, the simulation clock in a
//! simulation, at whole multiples of the controller's period; a step the clock
//! passed while the loop waited is skipped. Events, in arrival order: an
//! accepted goal replaces the goal in flight, which ends cancelled by its
//! caller's cancel when one came, and otherwise cancelled with its result
//! where the robot frame stood at the timestamp of the newest drive_states
//! when the new goal was accepted, and centers the grid on the base; a
//! clear_grid empties the grid. A compute_path moves no base and runs beside
//! the goal in flight, on its own task ([`crate::compute`]).
//!
//! Each step gathers every ending of the goal in flight, from every
//! drive_states that arrived since the goal's previous step, so a report that
//! a later drive_states replaced before the step ends the goal too, and ends
//! the goal by the earliest in [`Cause`]'s order ([`first_ending`]),
//! base_navigation's: the caller's cancel, cancelled with the result where
//! the newest drive_states placed the robot frame; a follow_state other than
//! following, fleet_hold, robot_stop and follower_goal cancelling it with the
//! result where drive_states first reported it, base_mode `attempt_failed`,
//! base_silence `resource_unavailable`; the odometry starting over,
//! `resource_unavailable`; an expired drive_states,
//! `resource_unavailable`; a silent sensor, `resource_unavailable`;
//! parts_within_footprint false, `attempt_failed`; the passing of the goal's
//! timeout_s, `timeout`; a goal in map that room_map's loaded map does not
//! place, `not_localized` ([`crate::room_map::RoomMap::place`]); the goal's
//! completion at its end, its result where the newest drive_states placed the
//! robot frame; every other failure, the grid's and the goal's own step's. A
//! goal with no ending runs on: its feedback goes out, its command passes the
//! stop and streams as the step's setpoint, and the plans it asks for start on
//! the planner's task.
//!
//! A goal in map, a navigation or a follow_path whose poses are in map, steps
//! where the newest map_poses of its odometry places map in odom: on the grid
//! of the floor, which holds what the sensors see, the stop reading it too; a
//! navigation's plans on its map's grid; and its feedback and its result in
//! map, by the newest placement of its steps. A goal in map that a step cannot
//! place does not run its own step.
//!
//! Each ending ends its goal at once. When a goal ends, completed, cancelled
//! or failed, while at most 0.5 s have passed since the navigator's newest
//! setpoint and the newest drive_states reports following, the loop streams
//! its release burst ([`SetpointStream`]): zero velocity for 0.25 s and at
//! least 3 setpoints, then nothing, as Nav2's controller and behaviors stop
//! the robot at each end (nav2_behaviors plugins/spin.cpp:119-121). The burst
//! streams only while those two hold, so a drive_states that reports a hold
//! ends it; the first setpoint of the next goal ends it too; and a goal that
//! ends during it starts it again from that ending. The grid rolls with the
//! base while a goal runs or the burst streams, and stays where it stands once
//! neither does.
//!
//! The loop reports each step it ran and each goal it took, and its planner
//! each plan asked of it and each plan's end, to a test rig's lockstep.

use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use control_core::drive_link::{FLEET_HOLD_CAUSES, FollowState, LEADER_STREAM};
use control_core::node_clock::wire_from_ns;
use control_core::planar_pose::PlanarPose;
use control_core::release_burst::ReleaseBurst;
use control_core::robot_tree;
use control_core::sync::lock_ignoring_poison;
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::quaternion_of_yaw;
use navigation_core::filters::keepout::KeepoutParams;
use navigation_core::grid::{CostGrid, GridGeometry};
use navigation_core::inflation::Inflation;
use navigation_core::obstacles::ObstacleLayer;
use peppygen::emitted_topics::base::drive_setpoints;
use peppygen::exposed_actions::base_navigation::{
    back_up, drive_on_heading, follow_path, navigate_through_poses, navigate_to_pose, spin,
};
use peppygen::{LinkedPublisher, ProducerRef};
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};

use crate::access::NO_WRITE_ACCESS;
use crate::admission::{Admitted, Shared, check_odometry};
use crate::base::Base;
use crate::clock;
use crate::config::ZoneSettings;
use crate::drive::{
    BasePose, FollowGoal, Navigation, NavigationGoal, NavigationInputs, Route, RouteFeedback,
    RouteStep, RunFrame,
};
use crate::failure::{
    Ended, Failure, FailureKind, NavigationFailure, NavigationKind, of_navigation,
};
use crate::follow::{MAP_FRAME, ODOMETRY_FRAME};
use crate::following::PathFollow;
use crate::grid::{GridSlot, Rolling, not_on_the_maps_grid, waits_for_describe_base};
use crate::link::{DriveState, DriveWatch, Received, Reports};
use crate::lockstep::{Report, Reporter};
use crate::moves::{Move, MoveFeedback, MoveInputs, MoveStep};
use crate::planning::{MapLayers, PlanGrid, PlanSource, Planning, Sent};
use crate::recovery::{Direction, SpinRequest, StraightRequest};
use crate::room_map::{MapPlacement, MapRun};
use crate::zones::{RunZones, StepZones, ZoneInputs};

/// A goal the action handlers admitted, with its context.
pub enum AcceptedGoal {
    Navigate {
        request: NavigationGoal,
        ctx: Box<navigate_to_pose::GoalContext>,
        admitted: Admitted,
    },
    NavigateThroughPoses {
        request: NavigationGoal,
        ctx: Box<navigate_through_poses::GoalContext>,
        admitted: Admitted,
    },
    FollowPath {
        request: FollowGoal,
        ctx: Box<follow_path::GoalContext>,
        admitted: Admitted,
    },
    Spin {
        request: SpinRequest,
        ctx: Box<spin::GoalContext>,
        admitted: Admitted,
    },
    DriveOnHeading {
        request: StraightRequest,
        ctx: Box<drive_on_heading::GoalContext>,
        admitted: Admitted,
    },
    BackUp {
        request: StraightRequest,
        ctx: Box<back_up::GoalContext>,
        admitted: Admitted,
    },
}

/// What the loop receives, in arrival order.
pub enum Event {
    Goal(Box<AcceptedGoal>),
    /// Empty the grid, as clear_grid empties it.
    ClearGrid {
        reply: oneshot::Sender<()>,
    },
}

/// Where the robot frame stood, in the frame `frame` names, and when, for a
/// result or a feedback.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Located {
    pub pose: PlanarPose,
    pub frame: &'static str,
    pub timestamp: SystemTime,
}

impl Located {
    /// Where `state` places the robot frame in odom, at its timestamp.
    fn of(state: &DriveState) -> Self {
        Self {
            pose: state.pose,
            frame: ODOMETRY_FRAME,
            timestamp: state.timestamp,
        }
    }
}

/// The position and the orientation of the record of `pose`, on the floor
/// plane.
pub(crate) fn position_and_orientation(pose: PlanarPose) -> ([f64; 3], [f64; 4]) {
    ([pose.x(), pose.y(), 0.0], quaternion_of_yaw(pose.yaw()))
}

/// The frame a goal's feedback and results give the robot frame's pose in:
/// odom, or map for a navigation in map, where map stands in odom by the
/// newest placement of its steps.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ResultFrame {
    Odometry,
    Map { map_from_odom: PlanarPose },
}

impl ResultFrame {
    /// `located`, a place in odom, in this frame: in odom still, its record
    /// naming odom, where its place in map is not finite.
    fn locate(self, located: Located) -> Located {
        match self {
            Self::Odometry => located,
            Self::Map { map_from_odom } => {
                map_from_odom
                    .compose(located.pose)
                    .map_or(located, |pose| Located {
                        pose,
                        frame: MAP_FRAME,
                        ..located
                    })
            }
        }
    }
}

/// How a goal ends, with a failure of kinds `K`.
#[derive(Debug, PartialEq)]
enum Finish<K> {
    Completed(Located),
    Cancelled(String, Located),
    Failed(robot_tree::Failure<K>),
}

impl<K> Finish<K> {
    /// The same ending, its result's place, in odom, given in `frame`.
    fn located_in(self, frame: ResultFrame) -> Self {
        match self {
            Self::Completed(located) => Self::Completed(frame.locate(located)),
            Self::Cancelled(reason, located) => Self::Cancelled(reason, frame.locate(located)),
            failed @ Self::Failed(_) => failed,
        }
    }
}

impl Finish<FailureKind> {
    /// The same ending of a navigation.
    fn of_navigation(self) -> Finish<NavigationKind> {
        match self {
            Self::Completed(located) => Finish::Completed(located),
            Self::Cancelled(reason, located) => Finish::Cancelled(reason, located),
            Self::Failed(failure) => Finish::Failed(of_navigation(failure)),
        }
    }
}

fn failed(kind: FailureKind, message: impl Into<String>) -> Finish<FailureKind> {
    Finish::Failed(Failure::new(kind, message))
}

/// The reason of a goal that a new goal replaced.
const REPLACED: &str = "a new goal replaced it";

/// How a new goal's acceptance ends the goal it replaces, `at` being the
/// newest drive_states when the new goal was accepted: cancelled, its result
/// where the robot frame stood at that drive_states' timestamp.
fn replaced(at: &Received) -> Finish<FailureKind> {
    Finish::Cancelled(REPLACED.to_string(), Located::of(&at.state))
}

/// What ends a goal at a step, declared in the order a goal takes them when
/// one step gives it more than one ending: the first variant first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Cause {
    /// The goal's caller cancelled it.
    CallerCancel,
    /// drive_states reports a follow_state other than following.
    Hold,
    /// drive_states reports a new odometry_start_timestamp.
    OdometryStartedOver,
    /// The drive_states measurement or arrival is over 0.5 s old.
    DriveStatesLost,
    /// The navigator has no write access to the base any more.
    WriteAccessLost,
    /// No reading of a sensor the grid reads went into the grid within the
    /// source timeout.
    SilentSensor,
    /// drive_states reports parts_within_footprint false.
    LimbOutsideFootprint,
    /// The goal's timeout_s passed before its end.
    Timeout,
    /// A navigation in map that room_map's loaded map does not place: its map
    /// changed, its base is not localized, or no map_poses of its odometry
    /// arrived within the source timeout.
    NotLocalized,
    /// The goal reached its end: a navigation its goal, a move its whole
    /// turn or distance.
    Reached,
    /// Every other failure: the grid's, and the goal's own step's.
    OtherFailure,
}

/// One ending of a goal at a step: its cause, and how it ends the goal, with
/// a failure of kinds `K`.
#[derive(Debug, PartialEq)]
struct Ending<K> {
    cause: Cause,
    finish: Finish<K>,
}

impl<K: From<FailureKind>> Ending<K> {
    /// The ending of a goal's own step, the robot frame `located`: completed
    /// at the goal's end, failed with `timeout` once its timeout_s passed, or
    /// one of the other failures.
    fn of_own(ended: Ended<K>, located: Located) -> Self {
        match ended {
            Ended::Completed => Self {
                cause: Cause::Reached,
                finish: Finish::Completed(located),
            },
            Ended::TimedOut(why) => Self {
                cause: Cause::Timeout,
                finish: Finish::Failed(robot_tree::Failure::new(FailureKind::Timeout.into(), why)),
            },
            Ended::Failed(failure) => Self {
                cause: Cause::OtherFailure,
                finish: Finish::Failed(failure),
            },
        }
    }
}

impl From<Ending<FailureKind>> for Ending<NavigationKind> {
    fn from(ending: Ending<FailureKind>) -> Self {
        Self {
            cause: ending.cause,
            finish: ending.finish.of_navigation(),
        }
    }
}

/// The ending a step takes of `endings`, every ending it gives the goal: the
/// earliest in [`Cause`]'s order.
fn first_ending<K>(endings: impl IntoIterator<Item = Ending<K>>) -> Option<Ending<K>> {
    endings.into_iter().min_by_key(|ending| ending.cause)
}

/// The ending of a navigation in map that its step cannot place: the earliest
/// of the `shared` endings and its failure `not_localized`. Its own step does
/// not run.
fn unplaced(
    shared: Vec<Ending<FailureKind>>,
    not_localized: NavigationFailure,
) -> Ending<NavigationKind> {
    let earlier = first_ending(shared.into_iter().map(Into::into))
        .filter(|ending| ending.cause < Cause::NotLocalized);
    earlier.unwrap_or(Ending {
        cause: Cause::NotLocalized,
        finish: Finish::Failed(not_localized),
    })
}

/// Every ending that what every goal shares gives the goal in flight at
/// `now_ns`, the newest drive_states being `at` and `reports` the reports of
/// those the goal had not read: the goal ran on the odometry started at
/// `odometry_start`, its caller's cancel gave `cancel`, and `silent` says
/// what the goal waits for of the sensors that gave no reading within the
/// source timeout, none while every sensor gave one.
fn shared_endings(
    at: &Received,
    reports: &Reports,
    now_ns: i64,
    odometry_start: SystemTime,
    cancel: Option<String>,
    silent: Option<String>,
) -> Vec<Ending<FailureKind>> {
    let state = at.state;
    let ending = |cause, finish| Ending { cause, finish };
    [
        hold_ending(&reports.hold.unwrap_or(*at)),
        check_odometry(at, odometry_start, Sent::Goal)
            .err()
            .map(|failure| ending(Cause::OdometryStartedOver, Finish::Failed(failure))),
        at.stale_reason(now_ns).map(|reason| {
            ending(
                Cause::DriveStatesLost,
                failed(FailureKind::ResourceUnavailable, reason),
            )
        }),
        silent.map(|waits| {
            ending(
                Cause::SilentSensor,
                failed(
                    FailureKind::ResourceUnavailable,
                    format!(
                        "a sensor the grid reads gave no reading within the source timeout: \
                         the navigator waits for {waits}"
                    ),
                ),
            )
        }),
        (reports.limb_outside || !state.parts_within_footprint).then(|| {
            ending(
                Cause::LimbOutsideFootprint,
                failed(
                    FailureKind::AttemptFailed,
                    "drive_states reports parts_within_footprint false: a limb left the footprint",
                ),
            )
        }),
        cancel.map(|reason| {
            ending(
                Cause::CallerCancel,
                Finish::Cancelled(reason, Located::of(&state)),
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The ending that a follow_state other than following in `at` gives the
/// goal in flight: fleet_hold, robot_stop and follower_goal cancel it, its
/// result where drive_states first reported the hold; base_mode fails it with
/// `attempt_failed` and base_silence with `resource_unavailable`.
fn hold_ending(at: &Received) -> Option<Ending<FailureKind>> {
    let state = at.state;
    let first_report = Located::of(&state);
    let reported = format!(
        "drive_states reports follow_state {}",
        state.follow.as_str()
    );
    let finish = match state.follow {
        FollowState::Following => return None,
        FollowState::FleetHold => {
            Finish::Cancelled(format!("{reported}: {FLEET_HOLD_CAUSES}"), first_report)
        }
        FollowState::RobotStop => Finish::Cancelled(
            format!("{reported}: a robot stop holds the base"),
            first_report,
        ),
        FollowState::FollowerGoal => Finish::Cancelled(
            format!("{reported}: a goal of the base's node holds the base"),
            first_report,
        ),
        FollowState::BaseMode => failed(
            FailureKind::AttemptFailed,
            format!(
                "{reported}: the base's mode {} holds it",
                state.mode.as_str()
            ),
        ),
        FollowState::BaseSilence => failed(
            FailureKind::ResourceUnavailable,
            format!("{reported}: a silence of the base's motion sensing holds the base"),
        ),
    };
    Some(Ending {
        cause: Cause::Hold,
        finish,
    })
}

/// What a step decides for the goal in flight: it ends, or it runs on by its
/// own step `S`.
#[derive(Debug)]
enum Decided<S, K> {
    Ends(Ending<K>),
    RunsOn(S),
}

/// The decision of a step on the goal in flight, the robot frame `located`:
/// the earliest of the `shared` endings and of the ending of the goal's own
/// step `own`, which `ended` reads of it, or of the grid's failure when the
/// goal had no grid to step on; with none, the goal runs on by its step.
fn decide<S, K>(
    shared: Vec<Ending<FailureKind>>,
    own: Result<S, Failure>,
    ended: impl FnOnce(&S) -> Option<Ended<K>>,
    located: Located,
) -> Decided<S, K>
where
    K: From<FailureKind>,
    Ending<FailureKind>: Into<Ending<K>>,
{
    let shared = shared.into_iter().map(Into::into);
    let step = match own {
        Ok(step) => step,
        Err(failure) => {
            let grid_failure = Ending {
                cause: Cause::OtherFailure,
                finish: Finish::Failed(failure),
            };
            let earlier = first_ending(shared).filter(|ending| ending.cause < Cause::OtherFailure);
            return Decided::Ends(earlier.unwrap_or_else(|| grid_failure.into()));
        }
    };
    let own_ending = ended(&step).map(|ended| Ending::of_own(ended, located));
    match first_ending(shared.chain(own_ending)) {
        Some(ending) => Decided::Ends(ending),
        None => Decided::RunsOn(step),
    }
}

/// The navigator's stream on drive_link: when its newest setpoint went out
/// (ns on the node's clock), and the release burst after a goal's end while
/// one runs: zero velocity at each step, from that ending, for
/// base_navigation's 0.25 s and at least 3 setpoints (control_core's
/// `release_burst`).
#[derive(Default)]
struct SetpointStream {
    newest_setpoint_ns: Option<i64>,
    burst: Option<(ReleaseBurst<i64>, DriveWatch)>,
}

impl SetpointStream {
    /// A new ending starts or restarts the burst if the stream is live and
    /// the base follows. Its first hold ends the burst even across a clear.
    fn goal_ended(&mut self, now_ns: i64, watch: DriveWatch) {
        self.burst = (LEADER_STREAM.streams(self.newest_setpoint_ns, now_ns) && !watch.held())
            .then(|| (ReleaseBurst::starting_at(now_ns), watch));
    }

    /// Whether a release burst runs.
    fn bursts(&self) -> bool {
        self.burst.is_some()
    }

    /// The first setpoint of the next goal ends the release burst.
    fn setpoint(&mut self, command: Option<PlanarTwist>, now_ns: i64) -> Option<PlanarTwist> {
        let setpoint = match command {
            Some(command) => {
                self.burst = None;
                Some(command)
            }
            None => self.burst_setpoint(now_ns),
        };
        if setpoint.is_some() {
            self.newest_setpoint_ns = Some(now_ns);
        }
        setpoint
    }

    /// The burst's zero at `now_ns` while the burst may stream.
    fn burst_setpoint(&mut self, now_ns: i64) -> Option<PlanarTwist> {
        let (burst, watch) = self.burst.take()?;
        if watch.held() || !LEADER_STREAM.streams(self.newest_setpoint_ns, now_ns) {
            return None;
        }
        self.burst = burst.after_send(now_ns).map(|next| (next, watch));
        Some(PlanarTwist::ZERO)
    }
}

/// The context of a move's action.
enum MoveContext {
    Spin(Box<spin::GoalContext>),
    DriveOnHeading(Box<drive_on_heading::GoalContext>),
    BackUp(Box<back_up::GoalContext>),
}

/// The context of a goal that follows a path, by its action.
enum RouteContext {
    NavigateToPose(Box<navigate_to_pose::GoalContext>),
    NavigateThroughPoses(Box<navigate_through_poses::GoalContext>),
    FollowPath(Box<follow_path::GoalContext>),
}

/// The frame a route runs in: odom, or map with the run it is admitted on and
/// the zones it holds.
enum RouteFrame {
    Odometry,
    Map { run: MapRun, zones: Box<RunZones> },
}

impl RouteFrame {
    /// The route frame of `frame`, a route in map holding zones of `settings`.
    fn of(frame: RunFrame, settings: ZoneSettings) -> Self {
        match frame {
            RunFrame::Odometry => Self::Odometry,
            RunFrame::Map(run) => Self::Map {
                run,
                zones: Box::new(RunZones::new(settings.keepout, settings.lookahead)),
            },
        }
    }

    /// The run of a route in map and its zones; none in odom.
    fn parts(&mut self) -> (Option<&MapRun>, Option<&mut RunZones>) {
        match self {
            Self::Odometry => (None, None),
            Self::Map { run, zones } => (Some(run), Some(zones)),
        }
    }
}

/// What a goal in flight runs, with its action's context.
enum Motion {
    Route {
        route: Route,
        frame: RouteFrame,
        ctx: RouteContext,
    },
    Move {
        motion: Move,
        ctx: MoveContext,
    },
}

/// The goal in flight: what it runs, the base it drives, the odometry it
/// runs on, when it was accepted on the wall clock, and the frame its
/// feedback and results give the robot frame's pose in.
struct RunningGoal {
    clearance: crate::admission::Clearance,
    motion_start: u64,
    motion: Motion,
    base: Arc<Base>,
    odometry_start: SystemTime,
    watch: DriveWatch,
    accepted: Instant,
    results_in: ResultFrame,
}

/// The record of a pose of an action's result or feedback, `$action`'s
/// `$record` type, from `$located`, in the frame it names.
macro_rules! pose_record {
    ($action:ident::$record:ident, $located:expr) => {{
        let located: Located = $located;
        let (position, orientation) = position_and_orientation(located.pose);
        $action::$record {
            frame: located.frame.to_owned(),
            timestamp: located.timestamp,
            position,
            orientation,
        }
    }};
}

/// End `$ctx`, the context of a goal's action, on `$finish`: completed or
/// cancelled with the final pose as `$action`'s `$final_pose` type and the
/// result's values after it, `$value`, in the action's order, or failed.
/// Written once here because the six generated contexts carry distinct types
/// with an identical surface.
macro_rules! end_goal {
    ($ctx:expr, $finish:expr, $action:ident::$final_pose:ident, $($value:expr),+) => {
        match $finish {
            Finish::Completed(located) => {
                $ctx.complete(pose_record!($action::$final_pose, located), $($value),+)
                    .await
            }
            Finish::Cancelled(reason, located) => {
                $ctx.complete_cancelled(
                    reason,
                    pose_record!($action::$final_pose, located),
                    $($value),+
                )
                .await
            }
            Finish::Failed(failure) => $ctx.fail(failure.kind.into(), failure.message).await,
        }
    };
}

impl MoveContext {
    fn cancel_reason(&self) -> Option<String> {
        let cause = match self {
            Self::Spin(ctx) => ctx.cancel_cause(),
            Self::DriveOnHeading(ctx) => ctx.cancel_cause(),
            Self::BackUp(ctx) => ctx.cancel_cause(),
        };
        cause.map(|cause| cause.reason().to_string())
    }

    async fn publish_feedback(&self, feedback: MoveFeedback) -> peppygen::Result<()> {
        match (self, feedback) {
            (Self::Spin(ctx), MoveFeedback::AngleTurned(angle)) => {
                ctx.publish_feedback(angle).await
            }
            (Self::DriveOnHeading(ctx), MoveFeedback::DistanceTraveled(distance)) => {
                ctx.publish_feedback(distance).await
            }
            (Self::BackUp(ctx), MoveFeedback::DistanceTraveled(distance)) => {
                ctx.publish_feedback(distance).await
            }
            (_, feedback) => unreachable!("a move gives the feedback of its action: {feedback:?}"),
        }
    }

    async fn end(self, finish: Finish<FailureKind>, action_time: f64) -> peppygen::Result<()> {
        match self {
            Self::Spin(ctx) => end_goal!(ctx, finish, spin::SpinResultFinalPose, action_time),
            Self::DriveOnHeading(ctx) => end_goal!(
                ctx,
                finish,
                drive_on_heading::DriveOnHeadingResultFinalPose,
                action_time
            ),
            Self::BackUp(ctx) => {
                end_goal!(ctx, finish, back_up::BackUpResultFinalPose, action_time)
            }
        }
    }
}

impl RouteContext {
    /// The name of the goal's action.
    fn action(&self) -> &'static str {
        match self {
            Self::NavigateToPose(_) => "navigate_to_pose",
            Self::NavigateThroughPoses(_) => "navigate_through_poses",
            Self::FollowPath(_) => "follow_path",
        }
    }

    fn cancel_reason(&self) -> Option<String> {
        let cause = match self {
            Self::NavigateToPose(ctx) => ctx.cancel_cause(),
            Self::NavigateThroughPoses(ctx) => ctx.cancel_cause(),
            Self::FollowPath(ctx) => ctx.cancel_cause(),
        };
        cause.map(|cause| cause.reason().to_string())
    }

    /// Publish `feedback`, the robot frame at `located`, on the action.
    async fn publish_feedback(
        &self,
        located: Located,
        feedback: RouteFeedback,
    ) -> peppygen::Result<()> {
        match (self, feedback) {
            (Self::NavigateToPose(ctx), RouteFeedback::Navigation(feedback)) => {
                ctx.publish_feedback(
                    pose_record!(navigate_to_pose::NavigateToPoseFeedbackCurrentPose, located),
                    feedback.distance_remaining_m,
                    feedback.angle_remaining_rad,
                    feedback.estimated_time_remaining_s,
                    feedback.recoveries,
                )
                .await
            }
            (Self::NavigateThroughPoses(ctx), RouteFeedback::Navigation(feedback)) => {
                ctx.publish_feedback(
                    pose_record!(
                        navigate_through_poses::NavigateThroughPosesFeedbackCurrentPose,
                        located
                    ),
                    feedback.distance_remaining_m,
                    feedback.angle_remaining_rad,
                    feedback.estimated_time_remaining_s,
                    feedback.recoveries,
                    feedback.poses_remaining,
                )
                .await
            }
            (Self::FollowPath(ctx), RouteFeedback::Path(feedback)) => {
                ctx.publish_feedback(
                    pose_record!(follow_path::FollowPathFeedbackCurrentPose, located),
                    feedback.distance_remaining_m,
                    feedback.angle_remaining_rad,
                    feedback.estimated_time_remaining_s,
                )
                .await
            }
            (_, feedback) => unreachable!("a route gives the feedback of its action: {feedback:?}"),
        }
    }

    /// End the goal on `finish`, the base having driven `driven_m`, after
    /// `action_time` (s).
    async fn end(
        self,
        finish: Finish<NavigationKind>,
        driven_m: f64,
        action_time: f64,
    ) -> peppygen::Result<()> {
        match self {
            Self::NavigateToPose(ctx) => end_goal!(
                ctx,
                finish,
                navigate_to_pose::NavigateToPoseResultFinalPose,
                driven_m,
                action_time
            ),
            Self::NavigateThroughPoses(ctx) => end_goal!(
                ctx,
                finish,
                navigate_through_poses::NavigateThroughPosesResultFinalPose,
                driven_m,
                action_time
            ),
            Self::FollowPath(ctx) => end_goal!(
                ctx,
                finish,
                follow_path::FollowPathResultFinalPose,
                driven_m,
                action_time
            ),
        }
    }
}

const MOTION_CHANGED: &str = "drive_states reports a changed motion_epoch";

impl RunningGoal {
    async fn cancel_for_fleet(self, at: &DriveState) {
        let reason = self
            .cancel_reason()
            .unwrap_or_else(|| "fleet_hold interrupted navigation".into());
        self.finish(Finish::Cancelled(reason, Located::of(at)))
            .await;
    }

    fn cancel_reason(&self) -> Option<String> {
        match &self.motion {
            Motion::Route { ctx, .. } => ctx.cancel_reason(),
            Motion::Move { ctx, .. } => ctx.cancel_reason(),
        }
    }

    /// End the goal on `finish`, an ending every goal shares, its result
    /// given in the frame of the goal's results.
    async fn finish(self, finish: Finish<FailureKind>) {
        let action_time = self.accepted.elapsed().as_secs_f64();
        let results_in = self.results_in;
        match self.motion {
            Motion::Route { route, ctx, .. } => {
                let driven_m = route.driven_m();
                let finish = finish.of_navigation().located_in(results_in);
                log_end(ctx.end(finish, driven_m, action_time)).await;
            }
            Motion::Move { ctx, .. } => log_end(ctx.end(finish, action_time)).await,
        }
    }
}

/// Await `end`, a goal's end on its action, logging its failure.
async fn log_end(end: impl Future<Output = peppygen::Result<()>>) {
    if let Err(e) = end.await {
        error!("base_navigation goal end: {e}");
    }
}

/// The step of a goal: whether it runs on, with its command after the stop,
/// or ended.
enum GoalStep {
    Runs(Box<RunningGoal>, Option<PlanarTwist>),
    Ended,
}

/// The grid a goal steps on: its occupancy, and whether every sensor's
/// reading went in since its latest refresh.
struct StepGrid {
    occupancy: Arc<CostGrid>,
    read_since_refresh: bool,
}

/// Where the frame a navigation runs in stands at a step: odom, or map, where
/// the newest map_poses of the navigation's odometry places it, with its map's
/// newest grid.
pub(crate) enum RunPlacement<'r> {
    Odometry,
    Map {
        run: &'r MapRun,
        placed: MapPlacement,
    },
}

/// Where the frame of a goal or a request whose odometry started at
/// `odometry_start` stands at `now_ns`: odom with no `run`, and map for one
/// that runs in map on `run`; or, for one in map that room_map's loaded map
/// does not place, its failure with not_localized.
pub(crate) fn placement<'r>(
    shared: &Shared,
    run: Option<&'r MapRun>,
    odometry_start: SystemTime,
    now_ns: i64,
) -> Result<RunPlacement<'r>, NavigationFailure> {
    let Some(run) = run else {
        return Ok(RunPlacement::Odometry);
    };
    shared
        .room
        .as_ref()
        .expect("a goal in map is admitted only while room_map is bound")
        .map
        .place(run, odometry_start, now_ns)
        .map(|placed| RunPlacement::Map { run, placed })
        .map_err(|why| NavigationFailure::new(NavigationKind::NotLocalized, why))
}

impl RunPlacement<'_> {
    /// The frame the step's feedback and results give the robot frame's pose
    /// in.
    fn results_in(&self) -> ResultFrame {
        match self {
            Self::Odometry => ResultFrame::Odometry,
            Self::Map { placed, .. } => ResultFrame::Map {
                map_from_odom: placed.map_from_odom,
            },
        }
    }

    /// Where the robot frame stands, at `in_odom` in odom, for the
    /// navigation's step.
    pub(crate) fn base_pose(&self, in_odom: PlanarPose) -> Result<BasePose, Failure> {
        match self {
            Self::Odometry => Ok(BasePose::in_odometry(in_odom)),
            Self::Map { placed, .. } => {
                BasePose::in_frame(in_odom, placed.odom_from_map).map_err(|e| {
                    Failure::new(FailureKind::AttemptFailed, format!("the base in map: {e}"))
                })
            }
        }
    }

    /// The grid a plan in the run's frame runs on, read from `source`: the
    /// grid of the floor's occupancy for a plan in odom; for one in map, its
    /// map's layers, the grid of the floor's obstacles projected onto the
    /// map's lattice, inflated by `inflation`, with the map's zones under
    /// `keepout`'s override, the robot frame at `robot_in_odom` in odom. Or why
    /// no grid is built.
    pub(crate) fn plan_grid(
        &self,
        source: &impl PlanSource,
        inflation: &Inflation,
        keepout: KeepoutParams,
        robot_in_odom: PlanarPose,
    ) -> Result<PlanGrid, String> {
        let Self::Map { run, placed } = self else {
            return Ok(PlanGrid::Floor(source.floor()?));
        };
        let lattice = run.plan_lattice(placed.grid.as_deref())?;
        let obstacles = source.obstacles_on(placed.map_from_odom, lattice.geometry)?;
        let robot_in_map = placed
            .map_from_odom
            .compose(robot_in_odom)
            .map_err(|e| format!("the base in map: {e}"))?;
        Ok(PlanGrid::Map(Box::new(MapLayers {
            lattice,
            map: placed.grid.clone(),
            obstacles,
            inflation: inflation.clone(),
            zones: Arc::clone(&placed.zones),
            keepout,
            robot_in_map: [robot_in_map.x(), robot_in_map.y()],
        })))
    }

    /// The zones a step of a goal that runs here reads, with `floor`, the
    /// grid of the floor, the robot frame at `state` in odom, the measured
    /// speed `speed_m_s`, and `zones`, the goal's own, which a goal in map
    /// holds and one in odom does not: for a goal in map, the grid of the floor
    /// with the loaded map's keepout cells written in and what it reads of the
    /// zones; for one in odom, `floor` and no zone.
    fn zones_at(
        &self,
        zones: Option<&mut RunZones>,
        floor: &Arc<CostGrid>,
        state: &DriveState,
        speed_m_s: f64,
    ) -> Result<(Arc<CostGrid>, Option<StepZones>), Failure> {
        let (run, placed, zones) = match (self, zones) {
            (Self::Odometry, None) => return Ok((Arc::clone(floor), None)),
            (Self::Map { run, placed }, Some(zones)) => (run, placed, zones),
            (Self::Odometry, Some(_)) | (Self::Map { .. }, None) => {
                unreachable!("a route in map holds its zones and is placed in map")
            }
        };
        let failure = |why: String| Failure::new(FailureKind::AttemptFailed, why);
        let lattice = run.plan_lattice(placed.grid.as_deref()).map_err(failure)?;
        let (grid, step) = zones
            .step(&ZoneInputs {
                floor,
                map_from_odom: placed.map_from_odom,
                lattice: lattice.geometry,
                zones: &placed.zones,
                generation: placed.zone_generation,
                robot_in_odom: state.pose,
                speed_m_s,
            })
            .map_err(failure)?;
        Ok((grid, Some(step)))
    }
}

/// What a navigation's plan reads of the grid of the floor at a step: the
/// step's occupancy, and the grid itself under its lock.
struct StepSource<'s> {
    occupancy: Arc<CostGrid>,
    grid: &'s Mutex<GridSlot>,
}

impl PlanSource for StepSource<'_> {
    fn floor(&self) -> Result<Arc<CostGrid>, String> {
        Ok(self.occupancy.clone())
    }

    fn obstacles_on(
        &self,
        map_from_odom: PlanarPose,
        geometry: GridGeometry,
    ) -> Result<ObstacleLayer, String> {
        lock_ignoring_poison(self.grid)
            .grid_mut()
            .ok_or_else(|| waits_for_describe_base(Sent::Goal))?
            .obstacles_on(map_from_odom, geometry)
            .map_err(not_on_the_maps_grid)
    }
}

/// The control loop's state.
pub struct Navigator {
    shared: Shared,
    planning: Planning,
    /// Whether the grid rolls, which each goal's acceptance starts.
    rolling: Rolling,
    goal: Option<RunningGoal>,
    stream: SetpointStream,
    last_step_ns: Option<i64>,
    /// Where the loop reports each step it ran and each goal it took.
    reporter: Reporter,
}

impl Navigator {
    pub fn new(shared: Shared, planning: Planning, reporter: Reporter) -> Self {
        let rolling = lock_ignoring_poison(&shared.grid).rolling();
        Self {
            shared,
            planning,
            rolling,
            goal: None,
            stream: SetpointStream::default(),
            last_step_ns: None,
            reporter,
        }
    }

    pub async fn handle(&mut self, event: Event) {
        match event {
            Event::Goal(goal) => {
                self.start(*goal).await;
                self.reporter.report(|| Report::GoalStarted);
            }
            Event::ClearGrid { reply } => {
                lock_ignoring_poison(&self.shared.grid).clear();
                info!("clear_grid: the grid is empty");
                let _ = reply.send(());
            }
        }
    }

    /// Start `goal` in place of the goal in flight, which ends cancelled: by
    /// its caller's cancel when one came, its result where the newest
    /// drive_states places the robot frame, and otherwise with its result
    /// where the robot frame stood at the timestamp of the newest
    /// drive_states when `goal` was accepted.
    async fn start(&mut self, goal: AcceptedGoal) {
        let admitted = match &goal {
            AcceptedGoal::Navigate { admitted, .. }
            | AcceptedGoal::NavigateThroughPoses { admitted, .. }
            | AcceptedGoal::FollowPath { admitted, .. }
            | AcceptedGoal::Spin { admitted, .. }
            | AcceptedGoal::DriveOnHeading { admitted, .. }
            | AcceptedGoal::BackUp { admitted, .. } => admitted.clone(),
        };
        let now_ns = clock::now_ns(&self.shared.clock);
        let newest = lock_ignoring_poison(&self.shared.link)
            .newest()
            .expect("a goal is admitted once drive_states arrived");
        let state = admitted.at.state;
        let start = state.pose;
        let (motion, results_in) = match goal {
            AcceptedGoal::Navigate { request, ctx, .. } => self.navigation(
                request,
                RouteContext::NavigateToPose(ctx),
                &admitted,
                now_ns,
            ),
            AcceptedGoal::NavigateThroughPoses { request, ctx, .. } => self.navigation(
                request,
                RouteContext::NavigateThroughPoses(ctx),
                &admitted,
                now_ns,
            ),
            AcceptedGoal::FollowPath { request, ctx, .. } => {
                let results_in = self.results_in(&request.frame, state.odometry_start, now_ns);
                let follow = PathFollow::new(
                    request.path,
                    &request.follow,
                    &self.shared.config.follow,
                    &admitted.base.inflation,
                    start,
                    now_ns,
                );
                let route = Motion::Route {
                    route: Route::Path(Box::new(follow)),
                    frame: RouteFrame::of(request.frame, self.shared.config.zones),
                    ctx: RouteContext::FollowPath(ctx),
                };
                (route, results_in)
            }
            AcceptedGoal::Spin { request, ctx, .. } => {
                let spin = Motion::Move {
                    motion: Move::spin(request, &admitted.base, &self.shared.config, start, now_ns),
                    ctx: MoveContext::Spin(ctx),
                };
                (spin, ResultFrame::Odometry)
            }
            AcceptedGoal::DriveOnHeading { request, ctx, .. } => {
                let drive = Motion::Move {
                    motion: Move::straight(
                        Direction::Forward,
                        request,
                        &admitted.base,
                        &self.shared.config,
                        start,
                        now_ns,
                    ),
                    ctx: MoveContext::DriveOnHeading(ctx),
                };
                (drive, ResultFrame::Odometry)
            }
            AcceptedGoal::BackUp { request, ctx, .. } => {
                let back_up = Motion::Move {
                    motion: Move::straight(
                        Direction::Backward,
                        request,
                        &admitted.base,
                        &self.shared.config,
                        start,
                        now_ns,
                    ),
                    ctx: MoveContext::BackUp(ctx),
                };
                (back_up, ResultFrame::Odometry)
            }
        };
        let running = RunningGoal {
            clearance: admitted.clearance,
            motion_start: admitted.at.motion_start,
            motion,
            base: admitted.base,
            odometry_start: state.odometry_start,
            watch: admitted.watch,
            accepted: admitted.accepted,
            results_in,
        };
        // Handlers for different actions can hand off their accepted goals
        // out of order. A stale goal must leave a fresh goal alone.
        if Some(running.clearance) != *self.shared.fleet.borrow() {
            running.cancel_for_fleet(&newest.state).await;
            return;
        }
        if running.watch.held()
            || running.motion_start != newest.motion_start
            || !self.shared.sensors.cameras_live_since(running.accepted)
        {
            let endings = self.shared_endings(&running, &newest, now_ns);
            let ending = first_ending(endings)
                .expect("a hold, changed epoch or camera interruption ends a goal");
            running.finish(ending.finish).await;
            return;
        }
        if let Some(running) = self.goal.take() {
            let finish = match running.cancel_reason() {
                Some(reason) => Finish::Cancelled(reason, Located::of(&newest.state)),
                None => replaced(&admitted.at),
            };
            running.finish(finish).await;
            self.goal_ended(now_ns);
        }
        let centered = lock_ignoring_poison(&self.shared.grid).roll_from([start.x(), start.y()]);
        if let Err(e) = centered {
            let why = format!("the grid cannot be centered on the base: {e}");
            running
                .finish(failed(FailureKind::AttemptFailed, why))
                .await;
            self.goal_ended(now_ns);
            return;
        }
        self.goal = Some(running);
    }

    /// End the goal and start the release burst on the current drive report.
    fn goal_ended(&mut self, now_ns: i64) -> Received {
        self.planning.forget();
        let (at, watch) = lock_ignoring_poison(&self.shared.link)
            .watch()
            .expect("a goal has a drive_states");
        self.stream.goal_ended(now_ns, watch);
        self.stop_rolling_once_idle();
        at
    }

    /// The grid rolls with the base while a goal runs or the release burst
    /// streams, as base_navigation says: once neither does, it stays where it
    /// stands.
    fn stop_rolling_once_idle(&self) {
        if self.goal.is_none() && !self.stream.bursts() {
            self.rolling.stop();
        }
    }

    /// When the next step is due on the node's clock reading `now_ns`.
    fn next_step_ns(&self, now_ns: i64) -> i64 {
        match self.last_step_ns {
            Some(last_ns) if last_ns <= now_ns => last_ns + self.shared.config.step_ns,
            _ => now_ns,
        }
    }

    /// A clear can follow a halt before the next step or drive_states.
    /// A goal may only run within the clearance that admitted it.
    async fn fleet_changed(&mut self) {
        let clearance = *self.shared.fleet.borrow_and_update();
        let Some(goal) = self.goal.take_if(|goal| Some(goal.clearance) != clearance) else {
            return;
        };
        let newest = lock_ignoring_poison(&self.shared.link)
            .newest()
            .expect("a goal has a drive_states");
        let now_ns = clock::now_ns(&self.shared.clock);
        goal.cancel_for_fleet(&newest.state).await;
        self.goal_ended(now_ns);
    }

    /// Run the latest step due on the node's clock, if it has not run: the
    /// setpoint it streams, if any, the step time and its motion epoch.
    pub async fn advance(&mut self) -> Option<(PlanarTwist, i64, u64)> {
        let now_ns = clock::now_ns(&self.shared.clock);
        let period = self.shared.config.step_ns;
        let due = now_ns.div_euclid(period) * period;
        if let Some(last_ns) = self.last_step_ns {
            if due == last_ns {
                return None;
            }
            if due < last_ns {
                warn!("the node's clock went back to {now_ns} ns: the steps start over from it");
                if let Some((burst, _)) = &mut self.stream.burst {
                    *burst = ReleaseBurst::starting_at(due);
                }
            }
        }
        self.last_step_ns = Some(due);
        let setpoint = self.step(due).await;
        // A feedback publish in this step can cross a halt and clear.
        let setpoint = if self.shared.fleet.borrow().has_changed() {
            self.fleet_changed().await;
            None
        } else {
            setpoint
        };
        self.reporter.report(|| Report::Step {
            at_ns: due,
            streams: setpoint.is_some(),
        });
        setpoint.map(|(setpoint, epoch)| (setpoint, due, epoch))
    }

    /// One step at `now_ns`: the goal in flight steps or ends, and the step
    /// gives its setpoint, the goal's or the release burst's, if any.
    async fn step(&mut self, now_ns: i64) -> Option<(PlanarTwist, u64)> {
        let mut newest = lock_ignoring_poison(&self.shared.link).newest();
        let command = match self.goal.take() {
            Some(goal) => {
                let at = newest.expect("a goal is admitted once drive_states arrived");
                match self.goal_step(goal, &at, now_ns).await {
                    GoalStep::Runs(goal, command) => {
                        self.goal = Some(*goal);
                        command
                    }
                    GoalStep::Ended => {
                        newest = Some(self.goal_ended(now_ns));
                        None
                    }
                }
            }
            None => None,
        };
        let setpoint = self
            .stream
            .setpoint(command, now_ns)
            .filter(|_| *self.shared.access.borrow());
        self.stop_rolling_once_idle();
        Some((setpoint?, newest?.state.motion_epoch))
    }

    fn shared_endings(
        &self,
        goal: &RunningGoal,
        at: &Received,
        now_ns: i64,
    ) -> Vec<Ending<FailureKind>> {
        let reports = lock_ignoring_poison(&self.shared.link).reports_since(&goal.watch);
        let mut endings = shared_endings(
            at,
            &reports,
            now_ns,
            goal.odometry_start,
            goal.cancel_reason(),
            self.silent_sensors(now_ns, goal.accepted),
        );
        if !*self.shared.access.borrow() {
            endings.push(Ending {
                cause: Cause::WriteAccessLost,
                finish: failed(FailureKind::ResourceUnavailable, NO_WRITE_ACCESS),
            });
        }
        if goal.motion_start != at.motion_start && endings.is_empty() {
            endings.push(Ending {
                cause: Cause::Hold,
                finish: Finish::Cancelled(MOTION_CHANGED.into(), Located::of(&at.state)),
            });
        }
        endings
    }

    /// What a goal waits for of the sensors silent at `now_ns`, each by
    /// name in the sensors' order; none while every sensor reads.
    fn silent_sensors(&self, now_ns: i64, accepted: Instant) -> Option<String> {
        if !self.shared.sensors.cameras_live_since(accepted) {
            return Some(crate::streams::WAITING.into());
        }
        let sensors = &self.shared.sensors;
        let silent =
            lock_ignoring_poison(&self.shared.grid).silent_sensors(now_ns, sensors.count().get());
        let source_timeout_s = self.shared.config.stop.source_timeout_s.get();
        (!silent.is_empty()).then(|| sensors.waits(&silent, source_timeout_s))
    }

    /// The frame a goal's feedback and results give the robot frame's pose
    /// in, for a goal that runs in `frame` and starts at `now_ns`.
    fn results_in(&self, frame: &RunFrame, odometry_start: SystemTime, now_ns: i64) -> ResultFrame {
        placement(&self.shared, frame.map_run(), odometry_start, now_ns)
            .map_or(ResultFrame::Odometry, |placement| placement.results_in())
    }

    /// The motion of the navigation `request` that starts at `now_ns`, with
    /// its action's context `ctx`, and the frame of its results.
    fn navigation(
        &self,
        request: NavigationGoal,
        ctx: RouteContext,
        admitted: &Admitted,
        now_ns: i64,
    ) -> (Motion, ResultFrame) {
        let state = admitted.at.state;
        let results_in = self.results_in(&request.frame, state.odometry_start, now_ns);
        let navigation = Navigation::new(
            request.request,
            admitted.base.clone(),
            self.shared.config.clone(),
            state.pose,
            request.frame.name(),
        );
        let route = Motion::Route {
            route: Route::Navigation(Box::new(navigation)),
            frame: RouteFrame::of(request.frame, self.shared.config.zones),
            ctx,
        };
        (route, results_in)
    }

    /// The grid the goal in flight steps on, or the failure of a goal with
    /// none.
    fn step_grid(&self) -> Result<StepGrid, Failure> {
        let mut slot = lock_ignoring_poison(&self.shared.grid);
        let Some(grid) = slot.grid_mut() else {
            return Err(Failure::new(
                FailureKind::ResourceUnavailable,
                waits_for_describe_base(Sent::Goal),
            ));
        };
        let occupancy = grid.occupancy().map_err(|e| {
            Failure::new(
                FailureKind::AttemptFailed,
                format!("the grid of the floor: {e}"),
            )
        })?;
        Ok(StepGrid {
            occupancy,
            read_since_refresh: grid.read_since_refresh(),
        })
    }

    /// `command` as the stop passes it at `now_ns`, the base at `state` in
    /// odom: zero velocity when the stop cannot read the grid.
    fn stopped(
        &self,
        base: &Base,
        command: PlanarTwist,
        state: &DriveState,
        now_ns: i64,
    ) -> PlanarTwist {
        let command = base.fit_velocity(command, state.velocity);
        let slowed = lock_ignoring_poison(&self.shared.grid)
            .grid_mut()
            .map(|grid| grid.slowed(command, state.pose, now_ns));
        match slowed {
            Some(Ok(decision)) => decision.velocity(),
            Some(Err(e)) => {
                warn!("the stop: {e}: the base gets zero velocity");
                PlanarTwist::ZERO
            }
            None => PlanarTwist::ZERO,
        }
    }

    /// The step of `goal` at `now_ns`, the newest drive_states being `at`:
    /// the goal's own step runs on the grid, and the step decides on every
    /// ending the goal met ([`decide`]); a navigation in map that the step
    /// cannot place ends by [`unplaced`].
    async fn goal_step(&mut self, goal: RunningGoal, at: &Received, now_ns: i64) -> GoalStep {
        let state = at.state;
        let located = Located::of(&state);
        let shared = self.shared_endings(&goal, at, now_ns);
        let RunningGoal {
            watch,
            clearance,
            motion_start,
            motion,
            base,
            odometry_start,
            accepted,
            results_in,
        } = goal;
        let footprint = base.padded_footprint.clone();
        let action_time = accepted.elapsed().as_secs_f64();
        let (motion, setpoint, results_in) = match motion {
            Motion::Route {
                mut route,
                mut frame,
                ctx,
            } => {
                let (map_run, mut zones) = frame.parts();
                let placement = match placement(&self.shared, map_run, odometry_start, now_ns) {
                    Ok(placement) => placement,
                    Err(not_localized) => {
                        let ending = unplaced(shared, not_localized);
                        let driven_m = route.driven_m();
                        let finish = ending.finish.located_in(results_in);
                        log_end(ctx.end(finish, driven_m, action_time)).await;
                        return GoalStep::Ended;
                    }
                };
                let results_in = placement.results_in();
                let plan = self.planning.finished();
                let speed_m_s = lock_ignoring_poison(&self.shared.link).measured_speed_m_s();
                let own = self
                    .step_grid()
                    .and_then(|grid| {
                        let (floor, step_zones) = placement.zones_at(
                            zones.as_deref_mut(),
                            &grid.occupancy,
                            &state,
                            speed_m_s,
                        )?;
                        Ok((grid, floor, step_zones, placement.base_pose(state.pose)?))
                    })
                    .map(|(grid, floor, step_zones, base_pose)| {
                        let step = route.step(NavigationInputs {
                            now_ns,
                            base: base_pose,
                            velocity: state.velocity,
                            grid: &floor,
                            footprint: &footprint,
                            read_since_refresh: grid.read_since_refresh,
                            plan,
                            zones: step_zones,
                        });
                        (step, grid.occupancy)
                    });
                let ended = |(step, _): &(RouteStep, Arc<CostGrid>)| step.ended.clone();
                let (step, occupancy) = match decide(shared, own, ended, located) {
                    Decided::RunsOn(own) => own,
                    Decided::Ends(ending) => {
                        let driven_m = route.driven_m();
                        let finish = ending.finish.located_in(results_in);
                        log_end(ctx.end(finish, driven_m, action_time)).await;
                        return GoalStep::Ended;
                    }
                };
                if let (Some(zones), Some(path)) = (zones, &step.new_path) {
                    zones.take_path(path.poses().to_vec());
                }
                if step.refresh_grid {
                    lock_ignoring_poison(&self.shared.grid).refresh();
                }
                if let Some(request) = step.plan {
                    let source = StepSource {
                        occupancy,
                        grid: &self.shared.grid,
                    };
                    let grid = placement.plan_grid(
                        &source,
                        &base.inflation,
                        self.shared.config.zones.keepout,
                        state.pose,
                    );
                    match grid {
                        Ok(grid) => self.planning.start(request, grid, footprint.clone()),
                        Err(why) => self.planning.refuse(request, why),
                    }
                }
                let published = ctx
                    .publish_feedback(results_in.locate(located), step.feedback)
                    .await;
                if let Err(e) = published {
                    warn!("base_navigation {} feedback: {e}", ctx.action());
                }
                let setpoint = step
                    .command
                    .map(|command| self.stopped(&base, command, &state, now_ns));
                let motion = Motion::Route { route, frame, ctx };
                (motion, setpoint, results_in)
            }
            Motion::Move { mut motion, ctx } => {
                let own = self.step_grid().map(|grid| {
                    motion.step(&MoveInputs {
                        now_ns,
                        pose: state.pose,
                        velocity: state.velocity,
                        grid: &grid.occupancy,
                        footprint: &footprint,
                    })
                });
                let ended = |step: &MoveStep| step.ended.clone();
                let step = match decide(shared, own, ended, located) {
                    Decided::RunsOn(step) => step,
                    Decided::Ends(ending) => {
                        log_end(ctx.end(ending.finish, action_time)).await;
                        return GoalStep::Ended;
                    }
                };
                if let Err(e) = ctx.publish_feedback(step.feedback).await {
                    warn!("base_navigation move feedback: {e}");
                }
                let setpoint = step
                    .command
                    .map(|command| self.stopped(&base, command, &state, now_ns));
                (Motion::Move { motion, ctx }, setpoint, results_in)
            }
        };
        let goal = RunningGoal {
            clearance,
            motion_start,
            motion,
            base,
            odometry_start,
            watch,
            accepted,
            results_in,
        };
        // Drive, camera and map updates can interrupt feedback.
        // A pending fleet change takes precedence in advance.
        self.reporter.after_feedback().await;
        let updated = lock_ignoring_poison(&self.shared.link).newest_if_received_since(at.seq);
        if (updated.is_some() || !self.shared.sensors.cameras_live_since(goal.accepted))
            && !self.shared.fleet.borrow().has_changed()
            && let Some(ending) =
                first_ending(self.shared_endings(&goal, updated.as_ref().unwrap_or(at), now_ns))
        {
            goal.finish(ending.finish).await;
            return GoalStep::Ended;
        }
        match goal.motion {
            Motion::Route {
                route,
                frame: RouteFrame::Map { ref run, .. },
                ctx,
            } if !self.shared.fleet.borrow().has_changed()
                && let Err(lost) = placement(
                    &self.shared,
                    Some(run),
                    goal.odometry_start,
                    clock::now_ns(&self.shared.clock),
                ) =>
            {
                log_end(ctx.end(Finish::Failed(lost), route.driven_m(), action_time)).await;
                GoalStep::Ended
            }
            _ if setpoint.is_some_and(|v| v.linear_x() > 0.)
                && let Err(blocked) = self.shared.forward_view() =>
            {
                goal.finish(Finish::Failed(blocked)).await;
                GoalStep::Ended
            }
            _ => GoalStep::Runs(Box::new(goal), setpoint),
        }
    }
}

/// drive_link's setpoints to the base of the navigator.
pub struct Setpoints {
    pub base: ProducerRef,
    pub publisher: LinkedPublisher,
}

/// Publish `velocity` on `setpoints`, drive_link's, in the robot frame,
/// stamped with `now_ns`, the time of its step on the node's clock, which is
/// the clock of transforms: a velocity in the robot frame stands in it at any
/// time, as drive_link states.
async fn publish(setpoints: &Setpoints, velocity: PlanarTwist, now_ns: i64, motion_epoch: u64) {
    let message = drive_setpoints::build_message(
        None,
        Some(wire_from_ns(now_ns)),
        [velocity.linear_x(), velocity.linear_y(), 0.0],
        [0.0, 0.0, velocity.angular_z()],
        motion_epoch,
    );
    let sent = match message {
        Ok(message) => setpoints.publisher.publish(&setpoints.base, message).await,
        Err(e) => Err(e),
    };
    if let Err(e) = sent {
        warn!("drive_setpoints: {e}");
    }
}

/// Run the loop until `cancelled` resolves or every event sender is gone,
/// waking at each event and at each step due on the node's clock, and
/// publishing each step's setpoint on `setpoints`.
pub async fn run(
    mut navigator: Navigator,
    setpoints: Setpoints,
    mut events: mpsc::Receiver<Event>,
    cancelled: impl Future<Output = ()>,
) {
    let mut cancelled = std::pin::pin!(cancelled);
    loop {
        let now_ns = clock::now_ns(&navigator.shared.clock);
        let due_ns = u64::try_from(navigator.next_step_ns(now_ns)).unwrap_or(0);
        let clock = navigator.shared.clock.clone();
        tokio::select! {
            biased;
            () = &mut cancelled => return,
            changed = navigator.shared.fleet.changed() => {
                if changed.is_err() { return; }
                navigator.fleet_changed().await;
            }
            event = events.recv() => match event {
                Some(event) => navigator.handle(event).await,
                None => return,
            },
            () = clock::until_step(&clock, now_ns.unsigned_abs(), due_ns) => {}
        }
        if navigator.shared.fleet.has_changed().unwrap_or(true) {
            navigator.fleet_changed().await;
        }
        if let Some((velocity, at_ns, epoch)) = navigator.advance().await {
            publish(&setpoints, velocity, at_ns, epoch).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use control_core::node_clock::NodeClock;
    use hegel::TestCase;
    use hegel::generators as gs;

    use crate::config::tests::config;
    use crate::grid::tests::{covers, grid, read_at};
    use crate::link::tests::state;
    use crate::sensors::tests::{camera_slot, sensors_of};
    use control_core::drive_link::WINDOW_NS;
    use control_core::release_burst::BURST_NS;

    use crate::link::Link;
    use crate::lockstep::Lockstep;
    use crate::planning::Planner;

    const NOW_NS: i64 = 10_000_000_000;

    /// One step of the controller at tests/parameters.json's 20 Hz.
    const STEP_NS: i64 = 50_000_000;

    /// The time `stamp_s` s after the epoch, a drive_states' stamp in
    /// [`state`].
    fn stamp(stamp_s: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_secs(stamp_s)
    }

    /// The newest drive_states, arrived at NOW_NS: after one at 8 s that
    /// reported following with the robot frame at x 1.0, one at 9 s at x 2.0
    /// and one at 10 s at x 3.0 report `follow`.
    fn received(follow: FollowState) -> (Received, Reports) {
        let mut link = Link::default();
        link.take(state(5, 8, 1.0, FollowState::Following), NOW_NS - 200);
        let (_, watch) = link.watch().unwrap();
        link.take(state(5, 9, 2.0, follow), NOW_NS - 100);
        link.take(state(5, 10, 3.0, follow), NOW_NS);
        (link.newest().expect("a state"), link.reports_since(&watch))
    }

    /// The odometry start of [`received`]'s drive_states.
    fn start() -> SystemTime {
        state(5, 0, 0.0, FollowState::Following).odometry_start
    }

    fn kind<K: Copy>(finish: &Finish<K>) -> Option<K> {
        match finish {
            Finish::Failed(failure) => Some(failure.kind),
            _ => None,
        }
    }

    // drive_states that report base_silence fail the goal with
    // resource_unavailable, base_mode with attempt_failed, and fleet_hold,
    // robot_stop and follower_goal cancel it with the result where they were
    // first reported; a cancel's result is where the newest drive_states placed
    // the robot frame.
    #[test]
    fn each_follow_state_ends_the_goal_by_its_own_rule() {
        let ending = |follow, cancel| {
            let (at, reports) = received(follow);
            first_ending(shared_endings(&at, &reports, NOW_NS, start(), cancel, None))
        };
        let failure_of = |follow| ending(follow, None).and_then(|ending| kind(&ending.finish));
        assert_eq!(
            failure_of(FollowState::BaseSilence),
            Some(FailureKind::ResourceUnavailable)
        );
        assert_eq!(
            failure_of(FollowState::BaseMode),
            Some(FailureKind::AttemptFailed)
        );
        for (follow, why) in [
            (FollowState::FleetHold, FLEET_HOLD_CAUSES),
            (FollowState::RobotStop, "a robot stop holds the base"),
            (
                FollowState::FollowerGoal,
                "a goal of the base's node holds the base",
            ),
        ] {
            let Some(Ending {
                cause: Cause::Hold,
                finish: Finish::Cancelled(reason, located),
            }) = ending(follow, None)
            else {
                panic!("{follow:?} cancels");
            };
            assert_eq!(
                reason,
                format!(
                    "drive_states reports follow_state {}: {why}",
                    follow.as_str()
                )
            );
            assert_eq!(
                (located.pose.x(), located.timestamp),
                (2.0, stamp(9)),
                "where drive_states first reported it"
            );
        }
        let Some(Ending {
            cause: Cause::CallerCancel,
            finish: Finish::Cancelled(reason, located),
        }) = ending(FollowState::Following, Some("the caller".to_string()))
        else {
            panic!("a cancel ends the goal");
        };
        assert_eq!(
            (reason.as_str(), located.pose.x(), located.timestamp),
            ("the caller", 3.0, stamp(10))
        );
        assert_eq!(ending(FollowState::Following, None), None);
    }

    // A robot_stop and a parts_within_footprint false that later
    // drive_states replaced before the step each end the goal: the newest
    // alone, which reports following, gives no ending.
    #[test]
    fn a_report_a_later_drive_states_replaced_ends_the_goal() {
        let mut link = Link::default();
        link.take(state(5, 8, 1.0, FollowState::Following), NOW_NS);
        let (_, admitted) = link.watch().unwrap();
        link.take(state(5, 9, 2.0, FollowState::RobotStop), NOW_NS);
        let limb_outside = DriveState {
            parts_within_footprint: false,
            ..state(5, 10, 3.0, FollowState::Following)
        };
        link.take(limb_outside, NOW_NS);
        link.take(state(5, 11, 4.0, FollowState::Following), NOW_NS);
        let newest = link.newest().expect("a state");
        let endings = |reports: &Reports| {
            shared_endings(&newest, reports, NOW_NS, start(), None, None)
                .into_iter()
                .map(|ending| ending.cause)
                .collect::<Vec<_>>()
        };
        assert_eq!(endings(&Reports::default()), Vec::new());
        let reports = link.reports_since(&admitted);
        assert_eq!(
            endings(&reports),
            vec![Cause::Hold, Cause::LimbOutsideFootprint]
        );
        let Some(Ending {
            finish: Finish::Cancelled(_, located),
            ..
        }) = hold_ending(&reports.hold.expect("the robot_stop"))
        else {
            panic!("a robot_stop cancels");
        };
        assert_eq!(located.pose.x(), 2.0, "where the robot_stop was reported");
    }

    /// What a goal's own step gives in a test.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Own {
        RunsOn,
        Fails,
        TimesOut,
        Reaches,
    }

    /// The endings a test gives one step: each true, or `follow` other than
    /// following, or `own` other than running on, meets one. A step that
    /// `unplaced` does not run its own step, so it meets no ending of it.
    #[derive(Clone, Copy, Debug)]
    struct Met {
        follow: FollowState,
        odometry_over: bool,
        drive_states_lost: bool,
        sensor_silent: bool,
        limb_outside: bool,
        cancelled: bool,
        unplaced: bool,
        own: Own,
    }

    /// The cause and the failure kind, none for a cancel or a completion, of
    /// the first ending `met` gives in base_navigation's order.
    fn earliest(met: Met) -> Option<(Cause, Option<NavigationKind>)> {
        use FailureKind::{AttemptFailed, Blocked, ResourceUnavailable, Timeout};
        let goal = |kind: FailureKind| Some(NavigationKind::from(kind));
        let hold_kind = match met.follow {
            FollowState::BaseMode => goal(AttemptFailed),
            FollowState::BaseSilence => goal(ResourceUnavailable),
            _ => None,
        };
        let own = |own| !met.unplaced && met.own == own;
        [
            (met.cancelled, (Cause::CallerCancel, None)),
            (
                met.follow != FollowState::Following,
                (Cause::Hold, hold_kind),
            ),
            (
                met.odometry_over,
                (Cause::OdometryStartedOver, goal(ResourceUnavailable)),
            ),
            (
                met.drive_states_lost,
                (Cause::DriveStatesLost, goal(ResourceUnavailable)),
            ),
            (
                met.sensor_silent,
                (Cause::SilentSensor, goal(ResourceUnavailable)),
            ),
            (
                met.limb_outside,
                (Cause::LimbOutsideFootprint, goal(AttemptFailed)),
            ),
            (own(Own::TimesOut), (Cause::Timeout, goal(Timeout))),
            (
                met.unplaced,
                (Cause::NotLocalized, Some(NavigationKind::NotLocalized)),
            ),
            (own(Own::Reaches), (Cause::Reached, None)),
            (own(Own::Fails), (Cause::OtherFailure, goal(Blocked))),
        ]
        .into_iter()
        .find_map(|(meets, ending)| meets.then_some(ending))
    }

    // One step that gives a goal several endings ends it by the first of
    // the caller's cancel, a follow_state other than following, a new
    // odometry_start_timestamp, an expired drive_states, a
    // silent sensor, parts_within_footprint false, the passing of its
    // timeout_s, a map-frame navigation's not_localized, its completion and
    // another failure; a goal with no ending runs on.
    #[hegel::test]
    fn a_step_with_several_endings_takes_the_earliest(tc: TestCase) {
        let draw = || tc.draw(gs::booleans());
        let follows = [
            FollowState::Following,
            FollowState::FleetHold,
            FollowState::BaseMode,
            FollowState::BaseSilence,
            FollowState::RobotStop,
            FollowState::FollowerGoal,
        ];
        let follow: usize = tc.draw(gs::integers().min_value(0).max_value(5));
        let own: usize = tc.draw(gs::integers().min_value(0).max_value(3));
        let met = Met {
            follow: follows[follow],
            odometry_over: draw(),
            drive_states_lost: draw(),
            sensor_silent: draw(),
            limb_outside: draw(),
            cancelled: draw(),
            unplaced: draw(),
            own: [Own::RunsOn, Own::Fails, Own::TimesOut, Own::Reaches][own],
        };
        let (mut at, reports) = received(met.follow);
        at.state.parts_within_footprint = !met.limb_outside;
        let odometry_start = if met.odometry_over {
            state(4, 0, 0.0, FollowState::Following).odometry_start
        } else {
            start()
        };
        let now_ns = if met.drive_states_lost {
            NOW_NS + WINDOW_NS + 1
        } else {
            NOW_NS
        };
        let silent = met
            .sensor_silent
            .then(|| "a reading of the depth camera front".to_string());
        let cancel = met.cancelled.then(|| "the caller".to_string());
        let ended = match met.own {
            Own::RunsOn => None,
            Own::Fails => Some(Ended::Failed(NavigationFailure::new(
                FailureKind::Blocked.into(),
                "blocked",
            ))),
            Own::TimesOut => Some(Ended::TimedOut("timeout_s passed".to_string())),
            Own::Reaches => Some(Ended::Completed),
        };
        let shared = shared_endings(&at, &reports, now_ns, odometry_start, cancel, silent);
        let taken = if met.unplaced {
            let not_localized = NavigationFailure::new(NavigationKind::NotLocalized, "unplaced");
            let ending = unplaced(shared, not_localized);
            Some((ending.cause, kind(&ending.finish)))
        } else {
            match decide::<(), NavigationKind>(shared, Ok(()), |_| ended, Located::of(&at.state)) {
                Decided::Ends(ending) => Some((ending.cause, kind(&ending.finish))),
                Decided::RunsOn(()) => None,
            }
        };
        assert_eq!(taken, earliest(met), "{met:?}");
    }

    // A goal with no grid to step on fails by the grid's failure, which the
    // endings every goal shares come before, a navigation taking them with
    // its own kinds; a goal with no ending runs on by its own step.
    #[test]
    fn a_goal_with_no_grid_fails_after_the_shared_endings() {
        let (at, _) = received(FollowState::Following);
        let located = Located::of(&at.state);
        let no_grid = Failure::new(FailureKind::ResourceUnavailable, "no grid");
        let alone = decide::<(), FailureKind>(Vec::new(), Err(no_grid.clone()), |_| None, located);
        assert!(
            matches!(
                &alone,
                Decided::Ends(Ending { cause: Cause::OtherFailure, finish })
                    if kind(finish) == Some(FailureKind::ResourceUnavailable)
            ),
            "{alone:?}"
        );
        let silent = shared_endings(
            &at,
            &Reports::default(),
            NOW_NS,
            start(),
            None,
            Some("a reading of the depth camera front".to_string()),
        );
        let navigation = decide::<(), NavigationKind>(silent, Err(no_grid), |_| None, located);
        assert!(
            matches!(
                &navigation,
                Decided::Ends(Ending { cause: Cause::SilentSensor, finish })
                    if kind(finish) == Some(NavigationKind::Goal(FailureKind::ResourceUnavailable))
            ),
            "{navigation:?}"
        );
        let runs_on = decide::<u8, FailureKind>(Vec::new(), Ok(7), |_| None, located);
        assert!(matches!(runs_on, Decided::RunsOn(7)), "{runs_on:?}");
    }

    // A replaced goal ends cancelled, its result where the robot frame
    // stood at the timestamp of the newest drive_states when the new goal
    // was accepted.
    #[test]
    fn a_replaced_goal_ends_at_the_newest_drive_states_of_the_acceptance() {
        let Finish::Cancelled(reason, located) = replaced(&received(FollowState::Following).0)
        else {
            panic!("a replaced goal ends cancelled");
        };
        assert_eq!(
            (reason.as_str(), located.pose.x(), located.timestamp),
            (REPLACED, 3.0, stamp(10))
        );
    }

    fn following_link() -> Link {
        let mut link = Link::default();
        link.take(state(5, 10, 0.0, FollowState::Following), 0);
        link
    }

    fn following_watch() -> DriveWatch {
        following_link().watch().unwrap().1
    }

    /// A stream whose goal streamed its newest setpoint at 0.
    fn streaming() -> SetpointStream {
        let mut stream = SetpointStream::default();
        let ahead = PlanarTwist::new(0.3, 0.0, 0.0).expect("a finite twist");
        let streamed = stream.setpoint(Some(ahead), 0);
        assert_eq!(streamed, Some(ahead));
        stream
    }

    /// The steps at which `stream` sends the burst's zeros with no new goal.
    fn burst(stream: &mut SetpointStream, from_ns: i64) -> Vec<i64> {
        (0..100)
            .map(|k| from_ns + k * STEP_NS)
            .map_while(|now_ns| {
                let zero = stream.setpoint(None, now_ns)?;
                assert_eq!(zero, PlanarTwist::ZERO);
                Some(now_ns)
            })
            .collect()
    }

    /// The steps of a burst that streams no zero.
    const NO_STEPS: [i64; 0] = [];

    /// The steps, one each STEP_NS, from `from_ns` to `to_ns`.
    fn steps(from_ns: i64, to_ns: i64) -> Vec<i64> {
        (from_ns..=to_ns)
            .step_by(usize::try_from(STEP_NS).expect("a positive step"))
            .collect()
    }

    // A goal's end while the goal streams brings zero velocity for 0.25 s
    // and at least 3 setpoints, then nothing; three setpoints go out also
    // past 0.25 s.
    #[test]
    fn a_goals_end_brings_the_release_burst() {
        let mut ended = streaming();
        ended.goal_ended(STEP_NS, following_watch());
        assert_eq!(
            burst(&mut ended, STEP_NS),
            steps(STEP_NS, STEP_NS + BURST_NS)
        );
        let mut slow = streaming();
        slow.goal_ended(0, following_watch());
        let slow_steps: Vec<bool> = [0, 300_000_000, 600_000_000, 900_000_000]
            .into_iter()
            .map(|now_ns| slow.setpoint(None, now_ns).is_some())
            .collect();
        assert_eq!(slow_steps, [true, true, true, false], "three past 0.25 s");
    }

    // The burst streams only while at most 0.5 s have passed since the
    // newest setpoint and the newest drive_states reports following: an
    // ending past 0.5 s or during a hold brings none, and a hold report or a
    // step past 0.5 s ends a burst.
    #[test]
    fn the_burst_streams_only_while_the_stream_lives_and_the_base_follows() {
        let mut late = streaming();
        late.goal_ended(WINDOW_NS + 1, following_watch());
        assert_eq!(burst(&mut late, WINDOW_NS + 1), NO_STEPS);
        let mut held = streaming();
        let mut link = following_link();
        let (_, watch) = link.watch().unwrap();
        link.take(state(5, 11, 0.0, FollowState::RobotStop), STEP_NS);
        held.goal_ended(STEP_NS, watch);
        assert_eq!(burst(&mut held, STEP_NS), NO_STEPS);
        let mut interrupted = streaming();
        let mut link = following_link();
        interrupted.goal_ended(STEP_NS, link.watch().unwrap().1);
        assert_eq!(interrupted.setpoint(None, STEP_NS), Some(PlanarTwist::ZERO));
        link.take(state(5, 11, 0.0, FollowState::RobotStop), 2 * STEP_NS);
        assert_eq!(interrupted.setpoint(None, 2 * STEP_NS), None);
        assert_eq!(
            burst(&mut interrupted, 3 * STEP_NS),
            NO_STEPS,
            "a hold report ended the burst"
        );
        let mut skipped = streaming();
        skipped.goal_ended(STEP_NS, following_watch());
        assert_eq!(skipped.setpoint(None, STEP_NS), Some(PlanarTwist::ZERO));
        let past_ns = STEP_NS + WINDOW_NS + 1;
        assert_eq!(
            burst(&mut skipped, past_ns),
            NO_STEPS,
            "a step past 0.5 s ended the burst"
        );
    }

    // A goal replaced by a new goal brings the burst, which runs while
    // the new goal plans and ends at the new goal's first setpoint.
    #[test]
    fn a_replaced_goals_burst_runs_until_the_new_goals_first_setpoint() {
        let mut stream = streaming();
        stream.goal_ended(STEP_NS / 5, following_watch());
        let planning: Vec<Option<PlanarTwist>> = [STEP_NS, 2 * STEP_NS]
            .into_iter()
            .map(|now_ns| stream.setpoint(None, now_ns))
            .collect();
        assert_eq!(planning, [Some(PlanarTwist::ZERO); 2]);
        let first = PlanarTwist::new(0.2, 0.0, 0.1).expect("a finite twist");
        assert_eq!(stream.setpoint(Some(first), 3 * STEP_NS), Some(first));
        assert_eq!(burst(&mut stream, 4 * STEP_NS), NO_STEPS);
    }

    // A goal that ends during a burst starts the burst again from that
    // ending: 0.25 s and at least 3 setpoints.
    #[test]
    fn a_goal_that_ends_during_a_burst_starts_it_again() {
        let mut stream = streaming();
        stream.goal_ended(STEP_NS, following_watch());
        let before: Vec<Option<PlanarTwist>> = steps(STEP_NS, 3 * STEP_NS)
            .into_iter()
            .map(|now_ns| stream.setpoint(None, now_ns))
            .collect();
        assert_eq!(before, [Some(PlanarTwist::ZERO); 3]);
        let later_ns = 4 * STEP_NS;
        stream.goal_ended(later_ns, following_watch());
        assert_eq!(
            burst(&mut stream, later_ns),
            steps(later_ns, later_ns + BURST_NS)
        );
    }

    /// A navigator with no goal in flight after a goal, accepted with the
    /// base at odom's origin, streamed a setpoint at 0: the grid around odom's
    /// origin rolls, as that goal's acceptance left it, and the newest
    /// drive_states reports following.
    fn after_a_goal_streamed() -> Navigator {
        let config = Arc::new(config());
        let link = following_link();
        let mut slot = GridSlot::default();
        slot.set(grid());
        slot.roll_from([0.0, 0.0])
            .expect("the grid centers on the base");
        let shared = Shared {
            fleet: tokio::sync::watch::channel(Some(crate::admission::Clearance(1))).1,
            access: tokio::sync::watch::channel(true).1,
            config: config.clone(),
            clock: NodeClock::simulation().0,
            link: Arc::new(Mutex::new(link)),
            grid: Arc::new(Mutex::new(slot)),
            sensors: Arc::new(sensors_of(vec![camera_slot("front")])),
            room: None,
        };
        let planning = Planning::new(Planner::default(), config.planner);
        Navigator {
            stream: streaming(),
            ..Navigator::new(shared, planning, Reporter::default())
        }
    }

    // The loop's report of a step says whether the step streams a setpoint: a step of
    // the release burst does, and a step with no goal and no burst does not. A step
    // asked for again runs nothing and reports nothing.
    #[tokio::test]
    async fn a_steps_report_says_whether_the_step_streams_a_setpoint() {
        let (lockstep, mut rig) = Lockstep::paired();
        let mut bursting = Navigator {
            reporter: lockstep.reporter.clone(),
            ..after_a_goal_streamed()
        };
        bursting.goal_ended(0);
        assert_eq!(bursting.advance().await, Some((PlanarTwist::ZERO, 0, 1)));
        let streamed = Report::Step {
            at_ns: 0,
            streams: true,
        };
        assert_eq!(rig.try_next_report(), Some(streamed));
        assert_eq!(bursting.advance().await, None, "the step at 0 ran");
        assert_eq!(rig.try_next_report(), None);

        let (lockstep, mut rig) = Lockstep::paired();
        let mut idle = Navigator {
            reporter: lockstep.reporter.clone(),
            stream: SetpointStream::default(),
            ..after_a_goal_streamed()
        };
        assert_eq!(idle.advance().await, None, "no goal and no burst");
        let silent = Report::Step {
            at_ns: 0,
            streams: false,
        };
        assert_eq!(rig.try_next_report(), Some(silent));
    }

    /// Whether a reading with the base at x 2 m centers the grid of
    /// `navigator`, around odom's origin before it, on the base: the grid
    /// then holds x 4.4 m.
    fn a_reading_centers_the_grid(navigator: &Navigator) -> bool {
        let mut slot = lock_ignoring_poison(&navigator.shared.grid);
        read_at(&mut slot, 2.0, &[]);
        covers(slot.grid_mut().expect("a grid"), [4.4, 0.0])
    }

    // base_navigation's grid: once a goal ends, the grid centers on the base
    // with each reading while the release burst streams.
    #[tokio::test]
    async fn a_reading_during_the_release_burst_centers_the_grid_on_the_base() {
        let mut navigator = after_a_goal_streamed();
        navigator.goal_ended(STEP_NS);
        assert_eq!(
            navigator.step(STEP_NS).await,
            Some((PlanarTwist::ZERO, 1)),
            "the burst streams"
        );
        assert!(a_reading_centers_the_grid(&navigator));
    }

    // base_navigation's grid: once no goal runs and no release burst
    // streams, a reading leaves the grid where it stands: after a burst that
    // ran to its end, after one that a hold report ended, and after an ending
    // during a hold, which brings no burst.
    #[tokio::test]
    async fn a_reading_once_the_burst_ends_leaves_the_grid_where_it_stands() {
        let mut ran_out = after_a_goal_streamed();
        ran_out.goal_ended(STEP_NS);
        for now_ns in steps(STEP_NS, STEP_NS + BURST_NS) {
            assert_eq!(
                ran_out.step(now_ns).await,
                Some((PlanarTwist::ZERO, 1)),
                "at {now_ns} ns"
            );
        }
        assert!(!ran_out.stream.bursts(), "the burst ran to its end");
        assert!(!a_reading_centers_the_grid(&ran_out), "after the burst");

        let mut held = after_a_goal_streamed();
        held.goal_ended(STEP_NS);
        assert_eq!(held.step(STEP_NS).await, Some((PlanarTwist::ZERO, 1)));
        lock_ignoring_poison(&held.shared.link)
            .take(state(5, 11, 0.0, FollowState::RobotStop), 2 * STEP_NS);
        assert_eq!(
            held.step(2 * STEP_NS).await,
            None,
            "the hold ends the burst"
        );
        assert!(!a_reading_centers_the_grid(&held), "after the hold");

        let mut no_burst = after_a_goal_streamed();
        lock_ignoring_poison(&no_burst.shared.link)
            .take(state(5, 11, 0.0, FollowState::RobotStop), STEP_NS);
        no_burst.goal_ended(STEP_NS);
        assert!(
            !a_reading_centers_the_grid(&no_burst),
            "after an ending during a hold"
        );
    }
}
