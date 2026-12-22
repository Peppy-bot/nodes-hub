//! One navigation of the base to a pose, or through several poses in their
//! order, as base_navigation states it and as Nav2's NavigateToPose and
//! NavigateThroughPoses run their default behavior trees: tries, each a plan
//! and a follow, and the recoveries between them. A navigation reads time and
//! the world as arguments. The control loop runs plans, requests fresh
//! sensor readings for retries and sends the command for each step.
//!
//! A navigation runs in odom, or in map on room_map's loaded map ([`RunFrame`]).
//! Its poses, its path and its feedback are in the frame it runs in; it places
//! the path in odom where it reads the grid of the floor, which is kept there,
//! as Nav2's controller places its plan in its cost map's frame. Its turns and
//! back-ups, and the distance it drove, read the odometry.
//!
//! A navigation holds one pose or more ([`Goals`]), the last its goal, and
//! each of its plans passes the poses left in their order
//! ([`navigation_core::planner::plan_through`]). At each step at which it
//! asks for a plan and at each step while that plan runs, it drops the first
//! pose while it lies within the passed radius of the base and a pose after
//! it is left, up to the first that lies farther, as Nav2's tree ticks
//! RemovePassedGoals ahead of ComputePathThroughPoses in one ReactiveSequence
//! (nav2_bt_navigator behavior_trees
//! navigate_through_poses_w_replanning_and_recovery.xml:26-29).
//! A pose dropped since the navigation last decided whether to plan makes its
//! next decision a plan, whatever the path left, as the tree's
//! GlobalUpdatedGoal fails the keep rule once the goals changed
//! (nav2_behavior_tree plugins/condition
//! globally_updated_goal_condition.cpp:41-52, xml:19-21). The feedback counts
//! the poses left. A navigate_to_pose is the navigation of one pose, which no
//! step drops (plugins/action/remove_passed_goals_action.cpp:79), and each
//! action gives its navigation its own planning rate.
//!
//! A try plans a path, or keeps the one it has, and follows it, planning
//! again at the planning rate under the same rule. It keeps the path it has
//! as Nav2's trees keep theirs ([`navigation_core::kept_path`];
//! nav2_bt_navigator behavior_trees
//! navigate_through_poses_w_replanning_and_recovery.xml:22-24,
//! navigate_to_pose_w_replanning_and_recovery.xml:23-25): while the path from
//! its pose nearest the robot frame's origin to the goal is shorter than the
//! near-goal distance, that pose searched along the path within the near-goal
//! search distance from the pose the decision before found, or from the first
//! pose of a new path, and while no pose of the path from its pose nearest
//! the robot frame's origin over the whole path, the last of equally near
//! poses, to the goal is in collision or has a blocked padded outline.
//! The check includes the turn onto a requested goal heading. A lethal
//! cell ahead or a blocked turn near the goal can prompt an earlier plan.
//! The live grid judges each pose. For a navigation in map, an outline
//! extending beyond it also uses the grid in map the plan ran on, which
//! each plan that finds a path replaces. So the newest readings count near
//! the base and the map of that plan beyond. Nav2's ValidatePath judges the
//! path left on the planner's global costmap, whose obstacle layer goes on
//! marking and whose static layer takes each new map at its next update
//! (nav2_costmap_2d plugins/static_layer.cpp:301-316, :380-382); the
//! navigator judges on a newer grid in map once a plan that finds a path has
//! run on it. A plan the planner refuses leaves the navigation no path to
//! keep, as Nav2's ComputePathToPose writes an empty path when it aborts
//! (nav2_behavior_tree plugins/action/compute_path_to_pose_action.cpp:71-77)
//! and IsGoalNearby fails on an empty path
//! (plugins/condition/is_goal_nearby_condition.cpp:45-47). The refresh
//! recovery checks the path on the next step. A plan that finds no path
//! waits for fresh readings from all sensors and plans once more. A failed
//! follow waits for the same readings and follows the path once more.
//! New readings update the existing grid. Replanning runs on
//! meanwhile, as Nav2's tree ticks ComputePathToPose under its RateController
//! (:16-34) while FollowPath's RecoveryNode (:35-41) retries, both in a
//! PipelineSequence (:10-42) that ticks each child at each tick
//! (nav2_behavior_tree plugins/control/pipeline_sequence.cpp:36-60): a path a
//! plan finds becomes the retry's, and a refusal leaves the retry none, so
//! that it fails, as Nav2's controller server refuses an empty path to follow
//! (nav2_controller controller_server.cpp:483-486). A try fails when its plan
//! fails after its retry, when a plan finds the base or the goal in
//! collision, and when its following fails after its retry. When a try fails,
//! the next recovery runs when the newest follow had failed or the newest
//! plan found no path; otherwise the navigation fails: `start_in_collision`,
//! `unreachable`, or `attempt_failed`.
//! The recoveries run in [`RECOVERIES`]' order, each once: after the refresh,
//! the turn or the wait a new try starts, a turn that fails passes to the
//! wait, and once the back-up ends the navigation fails, `blocked` when the
//! newest follow had failed and `no_path` otherwise.
//!
//! The feedback's distance runs along the path, as Nav2's navigators measure
//! it ([`PathProgress`]), and with no path it is the straight distance to the
//! goal, where Nav2's navigators give none (nav2_bt_navigator
//! src/navigators/navigate_through_poses.cpp:160).
//!
//! The navigation completes at the step the goal checker finds its goal
//! reached, as Nav2's controller ends FollowPath there (nav2_controller
//! plugins/simple_goal_checker.cpp:118-130).
//!
//! [`Route`] is what the control loop steps for a goal that follows a path: a
//! navigation, or a follow_path's follow of its caller's path
//! ([`PathFollow`]).

use std::cell::OnceCell;
use std::sync::Arc;

use control_core::planar_pose::{PlanarPose, PlanarPoseError};
use control_core::positive_finite::PositiveFinite;
use control_core::twist::PlanarTwist;
use navigation_core::PaddedFootprint;
use navigation_core::controller_server::{Follow, Followed};
use navigation_core::goals::Goals;
use navigation_core::grid::{CostGrid, INSCRIBED, LETHAL};
use navigation_core::kept_path::{GoalNearby, GoalNearbyParams, checked_poses};
use navigation_core::path_progress::PathProgress;
use navigation_core::planner::goal_turn_blocked;

use crate::admission::PoseNames;
use crate::base::Base;
use crate::config::NavigatorConfig;
use crate::failure::{Ended, FailureKind, NavigationFailure, NavigationKind};
use crate::follow::{MAP_FRAME, ODOMETRY_FRAME};
use crate::following::{
    self, Driven, FollowEnd, FollowRequest, LEFT_THE_GRID, PathFeedback, PathFollow, PathStep,
    path_feedback,
};
use crate::planning::{Path, PlanDone, PlanRequest, Planned, Sent, refusal_message};
use crate::recovery::{
    Direction, MotionStep, RECOVERIES, Recovery, SpinRequest, StraightDrive, StraightRequest, Turn,
};
use crate::room_map::MapRun;
use crate::zones::{StepZones, limited_speed};

/// The frame a navigation runs in: odom, for a target in any frame but map,
/// or map, on room_map's loaded map.
#[derive(Clone, Debug, PartialEq)]
pub enum RunFrame {
    Odometry,
    Map(MapRun),
}

impl RunFrame {
    /// The frame's name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Odometry => ODOMETRY_FRAME,
            Self::Map(_) => MAP_FRAME,
        }
    }

    /// The run in map of a goal or a request in map; none in odom.
    pub fn map_run(&self) -> Option<&MapRun> {
        match self {
            Self::Odometry => None,
            Self::Map(run) => Some(run),
        }
    }
}

/// A navigation the checks admit: its request, and the frame it runs in,
/// which the control loop places it by.
#[derive(Clone, Debug, PartialEq)]
pub struct NavigationGoal {
    pub request: NavigationRequest,
    pub frame: RunFrame,
}

/// A follow_path the checks admit: its path in the frame it runs in, the end
/// its goal gives, and that frame, which the control loop places it by.
#[derive(Clone, Debug, PartialEq)]
pub struct FollowGoal {
    pub path: Path,
    pub follow: FollowRequest,
    pub frame: RunFrame,
}

/// A navigation's goal, as the navigation takes it.
#[derive(Clone, Debug, PartialEq)]
pub struct NavigationRequest {
    /// The poses to pass, in the frame the navigation runs in, each yaw in
    /// [-pi, pi], the last the goal.
    pub goals: Goals,
    /// How a refusal or a failure names a pose of `goals`.
    pub names: PoseNames,
    pub follow: FollowRequest,
    /// The goal's max_speed_m_s, none when the goal leaves it out: the
    /// fastest the base may move, as the norm of its linear_velocity.
    pub max_speed_m_s: Option<PositiveFinite>,
    /// The period (ns) of the plans while it follows: the action's planning
    /// rate.
    pub replan_period_ns: i64,
}

/// Where the robot frame stands at a step: in odom, and in the frame its
/// navigation runs in, which stands in odom at `odom_from_run`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BasePose {
    in_odom: PlanarPose,
    in_run: PlanarPose,
    odom_from_run: PlanarPose,
}

impl BasePose {
    /// The robot frame at `in_odom`, for a navigation that runs in odom.
    pub fn in_odometry(in_odom: PlanarPose) -> Self {
        Self {
            in_odom,
            in_run: in_odom,
            odom_from_run: PlanarPose::IDENTITY,
        }
    }

    /// The robot frame at `in_odom`, for a navigation that runs in a frame
    /// that stands in odom at `odom_from_run`; refused for a place in that
    /// frame that is not finite.
    pub fn in_frame(
        in_odom: PlanarPose,
        odom_from_run: PlanarPose,
    ) -> Result<Self, PlanarPoseError> {
        Ok(Self {
            in_odom,
            in_run: in_odom.seen_from(odom_from_run)?,
            odom_from_run,
        })
    }

    pub fn in_odom(self) -> PlanarPose {
        self.in_odom
    }

    /// Where the robot frame stands in the frame the goal runs in.
    pub fn in_run(self) -> PlanarPose {
        self.in_run
    }

    pub fn odom_from_run(self) -> PlanarPose {
        self.odom_from_run
    }

    /// `pose`, a pose in the frame the navigation runs in, in odom; none for
    /// a place in odom that is not finite.
    fn to_odom(self, pose: PlanarPose) -> Option<PlanarPose> {
        self.odom_from_run.compose(pose).ok()
    }
}

/// What the base and the grid report at a step, as a navigation reads them.
#[derive(Clone, Debug)]
pub struct NavigationInputs<'a> {
    pub now_ns: i64,
    /// Where the newest drive_states places the robot frame.
    pub base: BasePose,
    pub velocity: PlanarTwist,
    /// The grid of the floor's occupancy, in odom: for a goal in map, the
    /// copy with the loaded map's keepout cells written in.
    pub grid: &'a CostGrid,
    pub footprint: &'a PaddedFootprint,
    /// Whether every sensor's reading went into the grid since its newest
    /// refresh.
    pub read_since_refresh: bool,
    /// The plan that finished since the step before, if one did.
    pub plan: Option<PlanDone>,
    /// What a goal in map reads of the loaded map's zones; none in odom.
    pub zones: Option<StepZones>,
}

impl NavigationInputs<'_> {
    /// The speed limit of the zones for a goal whose own speed is `speed`.
    pub fn speed_limit(&self, speed: PositiveFinite) -> Option<PositiveFinite> {
        limited_speed(self.zones.as_ref()?.speed_limit, speed)
    }
}

/// What a navigation reports each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavigationFeedback {
    pub distance_remaining_m: f64,
    pub angle_remaining_rad: f64,
    pub estimated_time_remaining_s: f64,
    pub recoveries: u32,
    /// The poses of the goal not yet dropped, the last among them.
    pub poses_remaining: u32,
}

/// What one step of a navigation gives.
#[derive(Clone, Debug, PartialEq)]
pub struct NavigationStep {
    /// The command before the stop. A step that leaves motion for a
    /// refresh or a plan commands zero. An ended navigation gives none.
    pub command: Option<PlanarTwist>,
    /// Empty the grid before the next step.
    pub refresh_grid: bool,
    /// Start this plan on the planner's task.
    pub plan: Option<PlanRequest>,
    pub feedback: NavigationFeedback,
    pub ended: Option<Ended<NavigationKind>>,
    /// The path the navigation took from a plan at this step, if it took one.
    pub new_path: Option<Path>,
}

/// What the control loop runs for a goal that follows a path: a navigation,
/// to a pose or through poses, or the follow of a caller's path.
pub enum Route {
    Navigation(Box<Navigation>),
    Path(Box<PathFollow>),
}

/// What a route reports each step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RouteFeedback {
    Navigation(NavigationFeedback),
    Path(PathFeedback),
}

/// What one step of a route gives: a navigation's step, or a path follow's,
/// which asks for no refresh and no plan.
#[derive(Clone, Debug, PartialEq)]
pub struct RouteStep {
    pub command: Option<PlanarTwist>,
    pub refresh_grid: bool,
    pub plan: Option<PlanRequest>,
    pub feedback: RouteFeedback,
    pub ended: Option<Ended<NavigationKind>>,
    /// The path a navigation took from a plan at this step; none for the
    /// follow of a caller's path, which plans nothing.
    pub new_path: Option<Path>,
}

impl Route {
    /// How far (m) the base drove since the goal was accepted, by its
    /// odometry.
    pub fn driven_m(&self) -> f64 {
        match self {
            Self::Navigation(navigation) => navigation.driven_m(),
            Self::Path(follow) => follow.driven_m(),
        }
    }

    /// The step of `inputs`.
    pub fn step(&mut self, inputs: NavigationInputs) -> RouteStep {
        match self {
            Self::Navigation(navigation) => {
                let step = navigation.step(inputs);
                RouteStep {
                    command: step.command,
                    refresh_grid: step.refresh_grid,
                    plan: step.plan,
                    feedback: RouteFeedback::Navigation(step.feedback),
                    ended: step.ended,
                    new_path: step.new_path,
                }
            }
            Self::Path(follow) => {
                let PathStep {
                    command,
                    feedback,
                    ended,
                } = follow.step(&inputs);
                RouteStep {
                    command,
                    refresh_grid: false,
                    plan: None,
                    feedback: RouteFeedback::Path(feedback),
                    ended,
                    new_path: None,
                }
            }
        }
    }
}

/// What the newest plan of a navigation found: a path, or a refusal, by the
/// kind it fails with ([`crate::planning::Refusal::kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewestPlan {
    None,
    Path,
    Refused(NavigationKind),
}

/// The newest plan of a navigation whose plan found no path.
const FOUND_NO_PATH: NewestPlan = NewestPlan::Refused(NavigationKind::NoPath);

/// What a step asks of the loop: its command, before the stop, a refresh,
/// a plan, and the navigation's ending.
#[derive(Default)]
struct StepAsks {
    command: Option<PlanarTwist>,
    refresh_grid: bool,
    plan: Option<PlanRequest>,
    ended: Option<Ended<NavigationKind>>,
    new_path: Option<Path>,
}

/// What a navigation does now.
enum Phase {
    /// A try's plan: it waits for every sensor's reading after a refresh
    /// while `after_refresh`, then asks, then waits for the plan it asked;
    /// `retry` once the plan's one retry runs.
    Planning {
        retry: bool,
        after_refresh: bool,
        asked: Option<u64>,
    },
    /// A try's follow: the follower, whether the follow's one retry ran, and
    /// the replanning while it follows.
    Following {
        follower: Box<Follow>,
        retried: bool,
        replan: Replan,
    },
    /// A failed follow's retry: its replanning runs on, and once every
    /// sensor's reading after the refresh is in, it follows the
    /// navigation's path once more.
    RetryingFollow {
        replan: Replan,
    },
    /// Check the path on the first grid after the refresh recovery.
    AfterRefresh,
    Turning(Turn),
    Waiting {
        until_ns: i64,
    },
    BackingUp(StraightDrive),
    /// The navigation ended: its steps ask for nothing.
    Ended,
}

/// The replanning of a follow.
enum Replan {
    /// The planning period starts when the path is accepted or kept.
    Scheduled { since_ns: i64 },
    /// A plan runs; `retry` for the plan's one retry.
    Asked { id: u64, retry: bool },
    /// A plan found no path: the retry waits for
    /// every sensor's reading after the refresh.
    AwaitingReadings,
}

/// Inflation marks the center when the inscribed circle meets an obstacle.
/// The outline check handles corners and poses outside the grid.
fn center_blocked(grid: &CostGrid, pose: PlanarPose) -> bool {
    grid.geometry()
        .cell_of([pose.x(), pose.y()])
        .is_some_and(|cell| matches!(grid.cost(cell), INSCRIBED | LETHAL))
}

/// A map path can cross the edge of the live grid. Where the outline
/// straddles that edge, check the visible part of its bounding box for
/// lethal cells as well as checking the whole outline on the map.
fn lethal_in_visible_box(grid: &CostGrid, corners: &[[f64; 2]]) -> bool {
    let geometry = grid.geometry();
    let span = |axis: usize, size: u32| {
        let origin = geometry.origin()[axis];
        let index = |value: f64| ((value - origin) / geometry.resolution_m()).floor() as i64;
        let indices = corners.iter().map(|point| index(point[axis]));
        let low = indices.clone().min().expect("a footprint has vertices");
        let high = indices.max().expect("a footprint has vertices");
        low.max(0)..=high.min(i64::from(size) - 1)
    };
    let xs = span(0, geometry.size_x());
    span(1, geometry.size_y()).any(|y| {
        xs.clone().any(|x| {
            let cell = geometry
                .cell(x as u32, y as u32)
                .expect("clipped to the grid");
            grid.cost(cell) == LETHAL
        })
    })
}

/// Whether every sensor's reading went into the grid since its newest
/// refresh, at `inputs` and after the refresh `step` asks for: the loop
/// requests new readings after the step, so that step has no reading
/// since that refresh.
fn read_since_refresh(inputs: &NavigationInputs, step: &StepAsks) -> bool {
    inputs.read_since_refresh && !step.refresh_grid
}

/// The path a navigation has; for a navigation in map, the grid in map its
/// plan ran on, which judges the poses of the path off the grid of the floor
/// when the navigation decides whether it keeps the path; and the near-goal
/// search on the path, which each new path starts over.
#[derive(Clone, Debug)]
struct HeldPath {
    path: Path,
    map_grid: Option<Arc<CostGrid>>,
    nearby: GoalNearby,
}

impl HeldPath {
    /// `path`, which a plan on `map_grid` found, with its near-goal search of
    /// `near_goal` from its first pose.
    fn new(path: Path, map_grid: Option<Arc<CostGrid>>, near_goal: GoalNearbyParams) -> Self {
        let nearby =
            GoalNearby::new(path.poses().to_vec(), near_goal).expect("a path holds a pose");
        Self {
            path,
            map_grid,
            nearby,
        }
    }
}

/// A navigation in flight.
pub struct Navigation {
    request: NavigationRequest,
    base: Arc<Base>,
    config: Arc<NavigatorConfig>,
    phase: Phase,
    /// The path the navigation has, none before its first plan and after a
    /// plan the planner refuses.
    path: Option<HeldPath>,
    /// The feedback's distance along the path.
    progress: PathProgress,
    /// How many of [`RECOVERIES`] have run.
    recoveries_run: usize,
    /// The refreshes, turns, waits and back-ups started, the refresh of each
    /// retry included.
    recoveries: u32,
    newest_plan: NewestPlan,
    newest_follow_failed: bool,
    next_plan_id: u64,
    driven: Driven,
    /// How many poses of the goal were dropped as passed.
    dropped: usize,
    /// Whether a pose was dropped since the navigation last decided whether
    /// to plan, as Nav2's GlobalUpdatedGoal holds the goals of its last
    /// tick.
    goals_changed: bool,
    /// The name of the frame the navigation runs in.
    frame_name: &'static str,
}

impl Navigation {
    /// The navigation of `request` for `base`, in the frame named
    /// `frame_name`, the robot frame at `start` in odom: its first try plans
    /// at its first step.
    pub fn new(
        request: NavigationRequest,
        base: Arc<Base>,
        config: Arc<NavigatorConfig>,
        start: PlanarPose,
        frame_name: &'static str,
    ) -> Self {
        let feedback_search_window_m = config.feedback_search_window_m;
        Self {
            dropped: 0,
            goals_changed: false,
            frame_name,
            request,
            base,
            config,
            phase: Phase::Planning {
                retry: false,
                after_refresh: false,
                asked: None,
            },
            path: None,
            progress: PathProgress::new(feedback_search_window_m),
            recoveries_run: 0,
            recoveries: 0,
            newest_plan: NewestPlan::None,
            newest_follow_failed: false,
            next_plan_id: 0,
            driven: Driven::starting_at(start),
        }
    }

    /// How far (m) the base drove since the navigation was accepted, by its
    /// odometry.
    pub fn driven_m(&self) -> f64 {
        self.driven.m()
    }

    /// The feedback of a base at `pose` moving at `speed_m_s`: the distance
    /// along the path the navigation has, or with none the straight distance
    /// to the goal.
    fn feedback(&mut self, pose: PlanarPose, speed_m_s: f64) -> NavigationFeedback {
        let goal = self.request.goals.last();
        let along_path = self
            .path
            .as_ref()
            .and_then(|held| self.progress.distance_remaining(held.path.poses(), pose));
        let PathFeedback {
            distance_remaining_m,
            angle_remaining_rad,
            estimated_time_remaining_s,
        } = path_feedback(
            along_path.unwrap_or_else(|| pose.distance_to(goal)),
            goal,
            pose,
            speed_m_s,
        );
        NavigationFeedback {
            distance_remaining_m,
            angle_remaining_rad,
            estimated_time_remaining_s,
            recoveries: self.recoveries,
            poses_remaining: self.request.goals.poses().len() as u32,
        }
    }

    /// Check the path against the live floor grid. For a map-frame path,
    /// check outlines extending beyond the floor grid on the plan's map. Apply the
    /// latest zones once, at the first outline that extends beyond the grid.
    fn kept_path_judged(
        &mut self,
        base: BasePose,
        floor: &CostGrid,
        zoned: impl Fn(&Arc<CostGrid>) -> Arc<CostGrid>,
    ) -> Option<&Path> {
        let map = self.path.as_ref()?.map_grid.clone();
        let filtered: OnceCell<Arc<CostGrid>> = OnceCell::new();
        self.kept_path_unless(base, |on_path, outline| {
            let Some(pose) = base.to_odom(on_path) else {
                return true;
            };
            if center_blocked(floor, pose) {
                return true;
            }
            if !outline.collides_at(floor, pose) {
                return false;
            }
            let Some(map) = &map else { return true };
            let corners = outline.placed_at(pose);
            if corners
                .iter()
                .all(|&point| floor.geometry().cell_of(point).is_some())
            {
                return true;
            }
            let grid = filtered.get_or_init(|| zoned(map));
            center_blocked(grid, on_path)
                || outline.collides_at(grid, on_path)
                || lethal_in_visible_box(floor, &corners)
        })
    }

    /// The path the navigation has, if the branch of Nav2's trees keeps it
    /// for the robot frame's origin at `base`: IsGoalNearby finds the goal near
    /// on it ([`GoalNearby::tick`]), and then no pose that ValidatePath checks
    /// of the path TruncatePathLocal cuts at the base ([`checked_poses`])
    /// `blocks`.
    fn kept_path_unless(
        &mut self,
        base: BasePose,
        blocks: impl Fn(PlanarPose, &PaddedFootprint) -> bool,
    ) -> Option<&Path> {
        let held = self.path.as_mut()?;
        let outline = &self.base.padded_footprint;
        let blocked = |pose| blocks(pose, outline);
        let poses = held.path.poses();
        let kept = held.nearby.tick(base.in_run)
            && !checked_poses(poses, base.in_run)
                .iter()
                .copied()
                .any(blocked)
            && (self.config.planner.use_final_approach_orientation
                || !goal_turn_blocked(poses, outline, self.config.grid.voxel_m, blocked));
        kept.then_some(&held.path)
    }

    /// Drops the poses the base at `base_in_run` has passed, as Nav2's
    /// RemovePassedGoals drops them at a tick of its planning branch
    /// (nav2_bt_navigator
    /// navigate_through_poses_w_replanning_and_recovery.xml:27).
    fn drop_passed(&mut self, base_in_run: PlanarPose) {
        let passed = self
            .request
            .goals
            .remove_passed(base_in_run, self.config.through_poses.passed_radius_m);
        self.dropped += passed;
        self.goals_changed |= passed > 0;
    }

    /// A plan from the robot frame at `base` through the poses left, the
    /// passed ones dropped first, in the frame the navigation runs in.
    fn ask(&mut self, base: BasePose) -> PlanRequest {
        self.drop_passed(base.in_run);
        let id = self.next_plan_id;
        self.next_plan_id += 1;
        PlanRequest {
            id,
            start: base.in_run,
            goals: self.request.goals.clone(),
            first_place: self.dropped,
        }
    }

    /// The path the navigation keeps at a decision whether to plan, with the
    /// base at `base`: none once a pose was dropped since the decision
    /// before, as Nav2's tree plans once its goals change
    /// (globally_updated_goal_condition.cpp), and else the path it has while
    /// [`Navigation::kept_path_judged`] keeps it.
    fn keeps_path(&mut self, inputs: &NavigationInputs) -> Option<Path> {
        if std::mem::take(&mut self.goals_changed) {
            return None;
        }
        let keepout = inputs
            .zones
            .as_ref()
            .and_then(|zones| zones.keepout.as_ref());
        let zoned = |map: &Arc<CostGrid>| match keepout {
            Some(keepout) => Arc::new(keepout.filtered(map)),
            None => Arc::clone(map),
        };
        self.kept_path_judged(inputs.base, inputs.grid, zoned)
            .cloned()
    }

    /// A try's follow of `path` from `inputs`, its first replan due a
    /// planning period on.
    fn follow(&mut self, path: Path, inputs: &NavigationInputs) -> Phase {
        let replan = Replan::Scheduled {
            since_ns: inputs.now_ns,
        };
        self.follow_with(path, inputs, false, replan)
    }

    /// The follow of `path` from `inputs` with the replanning `replan`,
    /// `retried` for the follow's retry.
    fn follow_with(
        &mut self,
        path: Path,
        inputs: &NavigationInputs,
        retried: bool,
        replan: Replan,
    ) -> Phase {
        self.newest_follow_failed = false;
        Phase::Following {
            follower: Box::new(following::follow(
                path,
                &self.request.follow,
                &self.config.follow,
                &self.base.inflation,
                inputs.now_ns,
            )),
            retried,
            replan,
        }
    }

    /// Follow a valid path immediately. A new plan after a refresh waits
    /// for a reading from every sensor.
    fn start_try(&mut self, inputs: &NavigationInputs, after_refresh: bool) -> Phase {
        if let Some(path) = self.keeps_path(inputs) {
            return self.follow(path, inputs);
        }
        Phase::Planning {
            retry: false,
            after_refresh,
            asked: None,
        }
    }

    /// The failure of the navigation with `kind` and `message`.
    fn failed(
        kind: impl Into<NavigationKind>,
        message: impl Into<String>,
    ) -> Ended<NavigationKind> {
        Ended::Failed(NavigationFailure::new(kind.into(), message))
    }

    fn plan_failed(
        &mut self,
        failure: PlanTaken,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        match failure {
            PlanTaken::Refused(why) => self.try_failed(why, inputs, step),
            PlanTaken::Unplanned(why) => {
                step.ended = Some(Self::failed(FailureKind::AttemptFailed, why));
                None
            }
        }
    }

    /// What a try that failed for `why` runs: the next recovery, as its
    /// phase, when the newest follow had failed or the newest plan found no
    /// path, or the navigation's failure.
    fn try_failed(
        &mut self,
        why: String,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        // The follow may have asked for a replan on this same step.
        step.plan = None;
        if !(self.newest_follow_failed || self.newest_plan == FOUND_NO_PATH) {
            let kind = match self.newest_plan {
                NewestPlan::Refused(kind) => kind,
                NewestPlan::None | NewestPlan::Path => FailureKind::AttemptFailed.into(),
            };
            step.ended = Some(Self::failed(kind, why));
            return None;
        }
        self.recover(why, inputs, step)
    }

    /// The next recovery's phase, the reason being why the try failed, or the
    /// navigation's failure once the back-up has run.
    fn recover(
        &mut self,
        why: String,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        let Some(&recovery) = RECOVERIES.get(self.recoveries_run) else {
            step.ended = Some(self.after_back_up(why));
            return None;
        };
        self.recoveries_run += 1;
        self.recoveries += 1;
        let recoveries = self.config.recoveries;
        match recovery {
            Recovery::Refresh => {
                step.refresh_grid = true;
                Some(Phase::AfterRefresh)
            }
            Recovery::Turn => {
                let turn = SpinRequest {
                    angle_rad: recoveries.turn_angle_rad.get(),
                    timeout_ns: Some(recoveries.turn_time_allowance_ns),
                };
                Some(Phase::Turning(Turn::new(
                    turn,
                    &self.base,
                    &self.config,
                    inputs.base.in_odom.yaw(),
                    inputs.now_ns,
                )))
            }
            Recovery::Wait => Some(Phase::Waiting {
                until_ns: inputs.now_ns + recoveries.wait_ns,
            }),
            Recovery::BackUp => {
                if Direction::Backward.fastest_m_s(&self.base) == 0.0 {
                    step.ended = Some(self.after_back_up(format!(
                        "{why}; the base drives no velocity backward, so the back-up fails at once"
                    )));
                    return None;
                }
                let back_up = StraightRequest {
                    distance_m: recoveries.back_up_distance_m,
                    speed_m_s: recoveries.back_up_speed_m_s,
                    timeout_ns: Some(recoveries.back_up_time_allowance_ns),
                };
                let drive = StraightDrive::new(
                    Direction::Backward,
                    back_up,
                    &self.base,
                    &self.config,
                    inputs.base.in_odom,
                    inputs.now_ns,
                );
                Some(Phase::BackingUp(
                    self.request
                        .max_speed_m_s
                        .map_or(drive, |cap| drive.at_most(cap.get())),
                ))
            }
        }
    }

    /// The navigation's failure once its back-up ended: `blocked` when the
    /// newest follow had failed, and `no_path` otherwise.
    fn after_back_up(&self, why: String) -> Ended<NavigationKind> {
        let message = format!("after the refresh, the turn, the wait and the back-up: {why}");
        if self.newest_follow_failed {
            return Self::failed(FailureKind::Blocked, message);
        }
        Self::failed(NavigationKind::NoPath, message)
    }

    /// Take `done`, a plan of this navigation, as its newest plan: the path it
    /// found, which becomes the navigation's with the grid in map it ran on and
    /// goes out with `step`, or why it gives none. A refusal leaves the
    /// navigation no path, as Nav2's ComputePathToPose writes an empty path
    /// when it aborts.
    fn take_plan(&mut self, done: PlanDone, step: &mut StepAsks) -> Result<Path, PlanTaken> {
        let refusal = match done.planned {
            Planned::Path(path) => {
                self.newest_plan = NewestPlan::Path;
                self.path = Some(HeldPath::new(
                    path.clone(),
                    done.map_grid,
                    self.config.near_goal,
                ));
                step.new_path = Some(path.clone());
                return Ok(path);
            }
            Planned::CouldNotRun(cause) => {
                return Err(PlanTaken::Unplanned(cause.message(Sent::Goal)));
            }
            Planned::Refused(refusal) => refusal,
        };
        self.newest_plan = NewestPlan::Refused(refusal.kind());
        self.path = None;
        Err(PlanTaken::Refused(refusal_message(
            &refusal,
            self.request.names,
            None,
            Sent::Goal,
            self.frame_name,
            self.config.grid.half_side_m(),
        )))
    }

    /// The step of `inputs`.
    pub fn step(&mut self, inputs: NavigationInputs) -> NavigationStep {
        self.driven.extend_to(inputs.base.in_odom);
        let speed_m_s = inputs.velocity.linear_x().hypot(inputs.velocity.linear_y());
        let mut asks = StepAsks::default();
        let phase = std::mem::replace(&mut self.phase, Phase::Ended);
        let stop = matches!(
            phase,
            Phase::Following { .. } | Phase::Turning(_) | Phase::BackingUp(_)
        )
        .then_some(PlanarTwist::ZERO);
        self.phase = self
            .advance(phase, &inputs, &mut asks)
            .unwrap_or(Phase::Ended);
        let ended = asks.ended.is_some();
        NavigationStep {
            command: asks.command.or(stop).filter(|_| !ended),
            refresh_grid: asks.refresh_grid,
            plan: asks.plan,
            // The step may have taken a new path, from which the feedback
            // reads the length left.
            feedback: self.feedback(inputs.base.in_run, speed_m_s),
            ended: asks.ended,
            new_path: asks.new_path,
        }
    }

    /// The phase after `phase` at `inputs`, the step's command and asks
    /// written into `step`; none once the navigation ends. A phase that ends
    /// within the step hands over to the next in the same step.
    fn advance(
        &mut self,
        mut phase: Phase,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        loop {
            phase = match phase {
                Phase::Planning {
                    retry,
                    after_refresh,
                    asked,
                } => {
                    if after_refresh && !read_since_refresh(inputs, step) {
                        return Some(Phase::Planning {
                            retry,
                            after_refresh,
                            asked,
                        });
                    }
                    let Some(id) = asked else {
                        // A retry plans whatever the goals: it takes the mark
                        // of a pose dropped before it.
                        if retry {
                            self.goals_changed = false;
                        }
                        let request = self.ask(inputs.base);
                        let id = request.id;
                        step.plan = Some(request);
                        return Some(Phase::Planning {
                            retry,
                            after_refresh: false,
                            asked: Some(id),
                        });
                    };
                    self.drop_passed(inputs.base.in_run);
                    let Some(done) = inputs.plan.clone().filter(|done| done.id == id) else {
                        return Some(Phase::Planning {
                            retry,
                            after_refresh,
                            asked,
                        });
                    };
                    match self.take_plan(done, step) {
                        Ok(path) => self.follow(path, inputs),
                        Err(PlanTaken::Refused(_))
                            if self.newest_plan == FOUND_NO_PATH && !retry =>
                        {
                            step.refresh_grid = true;
                            self.recoveries += 1;
                            Phase::Planning {
                                retry: true,
                                after_refresh: true,
                                asked: None,
                            }
                        }
                        Err(failure) => self.plan_failed(failure, inputs, step)?,
                    }
                }
                Phase::Following {
                    follower,
                    retried,
                    replan,
                } => return self.following(follower, retried, replan, inputs, step),
                Phase::RetryingFollow { replan } => {
                    return self.retrying_follow(replan, inputs, step);
                }
                Phase::AfterRefresh => {
                    if step.refresh_grid {
                        return Some(Phase::AfterRefresh);
                    }
                    self.start_try(inputs, true)
                }
                Phase::Turning(turn) => {
                    let mut turn = turn;
                    let in_odom = inputs.base.in_odom;
                    turn.measure(in_odom.yaw());
                    match turn.step(in_odom, inputs.now_ns, inputs.grid, inputs.footprint) {
                        MotionStep::Command(command) => {
                            step.command = Some(command);
                            return Some(Phase::Turning(turn));
                        }
                        MotionStep::Done => self.start_try(inputs, false),
                        // A turn that fails passes straight to the wait, the
                        // recovery after it.
                        MotionStep::Blocked(why)
                        | MotionStep::Rejected(why)
                        | MotionStep::TimedOut(why) => self.recover(why, inputs, step)?,
                    }
                }
                Phase::Waiting { until_ns } => {
                    if inputs.now_ns < until_ns {
                        step.command = Some(PlanarTwist::ZERO);
                        return Some(Phase::Waiting { until_ns });
                    }
                    self.start_try(inputs, false)
                }
                Phase::BackingUp(mut drive) => {
                    let in_odom = inputs.base.in_odom;
                    match drive.step(
                        in_odom,
                        inputs.now_ns,
                        inputs.grid,
                        inputs.footprint,
                        inputs.velocity,
                    ) {
                        MotionStep::Command(command) => {
                            step.command = Some(command);
                            return Some(Phase::BackingUp(drive));
                        }
                        MotionStep::Done => {
                            step.ended = Some(
                                self.after_back_up("the back-up covered its distance".to_string()),
                            );
                            return None;
                        }
                        MotionStep::Blocked(why)
                        | MotionStep::Rejected(why)
                        | MotionStep::TimedOut(why) => {
                            step.ended = Some(self.after_back_up(format!("the back-up: {why}")));
                            return None;
                        }
                    }
                }
                Phase::Ended => return Some(Phase::Ended),
            };
        }
    }

    /// A newly lethal cell in the next footprint diameter can cut off the
    /// route before the next scheduled plan. A blocked turn near the goal
    /// needs a new approach while the base still has room to turn.
    fn check_ahead(
        &mut self,
        closest: usize,
        inputs: &NavigationInputs,
        replan: &mut Replan,
        step: &mut StepAsks,
    ) -> bool {
        let Some(held) = &self.path else { return false };
        let poses = held.path.poses();
        let base = inputs.base;
        let reach = 2.0 * inputs.footprint.circumscribed_radius_m();
        let cut_off = poses
            .iter()
            .skip(closest)
            .take_while(|p| base.in_run.distance_to(**p) <= reach)
            .filter_map(|&p| base.to_odom(p))
            .filter_map(|p| inputs.grid.geometry().cell_of([p.x(), p.y()]))
            .any(|c| inputs.grid.cost(c) == LETHAL);
        // A multi-pose plan can have a longer period. Check the turn
        // after one single-goal period and while a plan is pending.
        let waiting = matches!(replan, Replan::Asked { .. }) && step.plan.is_none();
        let check_turn = match *replan {
            Replan::Scheduled { since_ns } => {
                inputs.now_ns - since_ns >= self.config.replan_period_ns
            }
            Replan::Asked { .. } | Replan::AwaitingReadings => waiting,
        };
        let turn = check_turn
            && !self.config.planner.use_final_approach_orientation
            && base
                .in_run
                .distance_to(*poses.last().expect("a path has a goal"))
                <= reach
            && goal_turn_blocked(poses, inputs.footprint, self.config.grid.voxel_m, |p| {
                base.to_odom(p)
                    .is_some_and(|q| inputs.footprint.collides_at(inputs.grid, q))
            });
        if (cut_off || turn) && matches!(replan, Replan::Scheduled { .. }) {
            *replan = self.request_replan(base, step, false);
        }
        // A blocked center stops the current command. A blocked final
        // turn stops the follow if the new approach misses the next tick.
        cut_off || turn && waiting
    }

    fn request_replan(&mut self, base: BasePose, step: &mut StepAsks, retry: bool) -> Replan {
        let request = self.ask(base);
        let id = request.id;
        step.plan = Some(request);
        Replan::Asked { id, retry }
    }

    /// The step of a follow at `inputs`: its replanning first, then the
    /// follower's command.
    fn following(
        &mut self,
        mut follower: Box<Follow>,
        retried: bool,
        replan: Replan,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        let mut replan = match self.replanned(replan, inputs, step) {
            Ok((replan, found)) => {
                if let Some(path) = found {
                    follower
                        .take_plan(path.into_poses())
                        .expect("a path holds a pose");
                }
                replan
            }
            Err(failure) => {
                let phase = self.plan_failed(failure, inputs, step)?;
                return self.advance(phase, inputs, step);
            }
        };
        let base = inputs.base;
        follower.set_speed_limit(inputs.speed_limit(self.request.follow.speed_m_s));
        let followed = follower
            .step(
                base.in_odom,
                inputs.velocity,
                inputs.grid,
                inputs.now_ns,
                base.odom_from_run,
            )
            .map_err(FollowEnd::from);
        match followed {
            Ok(Followed::Command(command)) => {
                let hold = command != PlanarTwist::ZERO
                    && self.check_ahead(follower.closest_index(), inputs, &mut replan, step);
                step.command = Some(if hold { PlanarTwist::ZERO } else { command })
            }
            Ok(Followed::NoCommand) => step.command = Some(PlanarTwist::ZERO),
            Ok(Followed::Reached) => {
                step.ended = Some(Ended::Completed);
                return None;
            }
            Err(FollowEnd::LeftGrid) => {
                let why =
                    format!("{LEFT_THE_GRID}: send the goal again from where the base stands");
                step.ended = Some(Self::failed(FailureKind::AttemptFailed, why));
                return None;
            }
            Err(FollowEnd::CannotGoOn(why)) => {
                step.ended = Some(Self::failed(FailureKind::AttemptFailed, why));
                return None;
            }
            Err(FollowEnd::Failed(why)) => {
                self.newest_follow_failed = true;
                if retried {
                    let phase = self.try_failed(why, inputs, step)?;
                    return self.advance(phase, inputs, step);
                }
                step.refresh_grid = true;
                self.recoveries += 1;
                step.command = Some(PlanarTwist::ZERO);
                return Some(Phase::RetryingFollow { replan });
            }
        }
        Some(Phase::Following {
            follower,
            retried,
            replan,
        })
    }

    /// The step of a failed follow's retry at `inputs`: its replanning
    /// first, whose plans change the navigation's path, then, once every
    /// sensor's reading after the refresh is in, the follow of that path
    /// once more; with no path, the try fails.
    fn retrying_follow(
        &mut self,
        replan: Replan,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Option<Phase> {
        let replan = match self.replanned(replan, inputs, step) {
            Ok((replan, _)) => replan,
            Err(failure) => {
                let phase = self.plan_failed(failure, inputs, step)?;
                return self.advance(phase, inputs, step);
            }
        };
        if !read_since_refresh(inputs, step) {
            step.command = Some(PlanarTwist::ZERO);
            return Some(Phase::RetryingFollow { replan });
        }
        let phase = match self.path.clone() {
            Some(held) => self.follow_with(held.path, inputs, true, replan),
            None => self.try_failed(
                "the follow's retry has no path: its replan found none".to_string(),
                inputs,
                step,
            )?,
        };
        self.advance(phase, inputs, step)
    }

    /// The replanning of a follow at `inputs`, and the path a plan found at
    /// it: a plan asked when one is due and the path is not kept, a plan
    /// taken into the navigation's path, a no-path's refresh and retry, or
    /// why the try fails.
    fn replanned(
        &mut self,
        replan: Replan,
        inputs: &NavigationInputs,
        step: &mut StepAsks,
    ) -> Result<(Replan, Option<Path>), PlanTaken> {
        let scheduled = Replan::Scheduled {
            since_ns: inputs.now_ns,
        };
        match replan {
            Replan::Scheduled { since_ns }
                if (0..self.request.replan_period_ns).contains(&(inputs.now_ns - since_ns)) =>
            {
                Ok((replan, None))
            }
            Replan::Scheduled { .. } => {
                if self.keeps_path(inputs).is_some() {
                    return Ok((scheduled, None));
                }
                Ok((self.request_replan(inputs.base, step, false), None))
            }
            Replan::AwaitingReadings if !read_since_refresh(inputs, step) => {
                Ok((Replan::AwaitingReadings, None))
            }
            Replan::AwaitingReadings => {
                self.goals_changed = false;
                Ok((self.request_replan(inputs.base, step, true), None))
            }
            Replan::Asked { id, retry } => {
                self.drop_passed(inputs.base.in_run);
                let Some(done) = inputs.plan.clone().filter(|done| done.id == id) else {
                    return Ok((Replan::Asked { id, retry }, None));
                };
                match self.take_plan(done, step) {
                    Ok(path) => Ok((scheduled, Some(path))),
                    Err(PlanTaken::Refused(_)) if self.newest_plan == FOUND_NO_PATH && !retry => {
                        step.refresh_grid = true;
                        self.recoveries += 1;
                        Ok((Replan::AwaitingReadings, None))
                    }
                    Err(failure) => Err(failure),
                }
            }
        }
    }
}

/// Why a plan gives no path: the planner refused it, or no plan ran.
enum PlanTaken {
    Refused(String),
    Unplanned(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::non_negative_finite::NonNegativeFinite;
    use navigation_core::grid::{FREE, GridGeometry};
    use navigation_core::path_geometry::calculate_path_length;
    use navigation_core::planner::PlanError;

    use crate::base::tests::base;
    use crate::config::tests::parameters;
    use crate::planning::{self, PlanGrid, Refusal};

    const STEP_NS: i64 = 50_000_000;

    /// The navigator of these tests: the tests' parameters with a near-goal distance of
    /// 0.5 m, short of [`goal`], so each planning period plans, and a failure tolerance of
    /// 0.3 s, so a follow streams zero velocity for some steps before it fails.
    fn config() -> NavigatorConfig {
        let mut tries = parameters();
        tries.near_goal_distance_m = 0.5;
        tries.failure_tolerance_s = 0.3;
        NavigatorConfig::parse(&tries).expect("the tests' parameters")
    }

    /// The goal of every navigation here, 1.5 m ahead of the start.
    fn goal() -> PlanarPose {
        PlanarPose::new(1.5, 0.0, 0.0).unwrap()
    }

    fn navigation() -> Navigation {
        let config = config();
        let request = NavigationRequest {
            goals: Goals::one(goal()),
            names: PoseNames::Target,
            follow: FollowRequest {
                position_tolerance_m: PositiveFinite::parse(0.1).unwrap(),
                orientation_tolerance_rad: PositiveFinite::parse(0.2).unwrap(),
                speed_m_s: PositiveFinite::parse(0.5).unwrap(),
            },
            max_speed_m_s: None,
            replan_period_ns: config.replan_period_ns,
        };
        Navigation::new(
            request,
            Arc::new(base(1.0)),
            Arc::new(config),
            PlanarPose::IDENTITY,
            ODOMETRY_FRAME,
        )
    }

    /// A grid of 0.05 m cells 4 m on a side around the origin, its `lethal`
    /// cells occupied and inflated for the tests' base.
    fn grid(lethal: impl Fn([f64; 2]) -> bool) -> CostGrid {
        grid_from([-2.0, -2.0], lethal)
    }

    /// A grid of 0.05 m cells 4 m on a side from `corner`, its lowest x and
    /// y, its `lethal` cells occupied and inflated for the tests' base.
    fn grid_from(corner: [f64; 2], lethal: impl Fn([f64; 2]) -> bool) -> CostGrid {
        let geometry =
            GridGeometry::new(80, 80, PositiveFinite::parse(0.05).unwrap(), corner).unwrap();
        let costs = geometry
            .cells()
            .map(|cell| {
                if lethal(geometry.center_of(cell)) {
                    LETHAL
                } else {
                    FREE
                }
            })
            .collect();
        let mut grid = CostGrid::from_costs(geometry, costs).unwrap();
        base(1.0).inflation.inflate(&mut grid).unwrap();
        grid
    }

    /// A straight path from the origin to the goal, every 0.05 m.
    fn straight_to_the_goal() -> Path {
        let poses = (0..=30)
            .map(|k| PlanarPose::new(0.05 * f64::from(k), 0.0, 0.0).unwrap())
            .collect();
        Path::new(poses).expect("31 poses")
    }

    /// The base 0.45 m from the goal along [`straight_to_the_goal`], nearer
    /// than the near-goal distance.
    fn near() -> PlanarPose {
        PlanarPose::new(1.05, 0.0, 0.0).unwrap()
    }

    /// Whether `[x, y]` lies in a wall across [`straight_to_the_goal`]
    /// between [`near`] and the goal.
    fn wall_ahead([x, y]: [f64; 2]) -> bool {
        (1.3..1.4).contains(&x) && y.abs() < 0.5
    }

    /// A grid like [`grid`]'s whose edge, at x 1.4 m, falls short of the
    /// goal.
    fn cut_short(lethal: impl Fn([f64; 2]) -> bool) -> CostGrid {
        grid_from([-2.6, -2.0], lethal)
    }

    /// A grid whose ring of occupied cells 0.6 m to 0.7 m from the goal
    /// shuts the goal in.
    fn penned() -> CostGrid {
        grid(|[x, y]| (0.6..0.7).contains(&(x - goal().x()).hypot(y - goal().y())))
    }

    /// The step at `now_ns` of the base resting at the origin on `grid`,
    /// every sensor's reading in since the newest refresh when
    /// `read_since_refresh`, with the plan `plan` finished.
    fn step(
        navigation: &mut Navigation,
        now_ns: i64,
        grid: &CostGrid,
        plan: Option<PlanDone>,
        read_since_refresh: bool,
    ) -> NavigationStep {
        step_at(
            navigation,
            now_ns,
            PlanarPose::IDENTITY,
            grid,
            plan,
            read_since_refresh,
        )
    }

    /// The step at `now_ns` of the base resting at `pose` on `grid`, as
    /// [`step`] gives it.
    fn step_at(
        navigation: &mut Navigation,
        now_ns: i64,
        pose: PlanarPose,
        grid: &CostGrid,
        plan: Option<PlanDone>,
        read_since_refresh: bool,
    ) -> NavigationStep {
        let footprint = base(1.0).padded_footprint;
        navigation.step(NavigationInputs {
            zones: None,
            now_ns,
            base: BasePose::in_odometry(pose),
            velocity: PlanarTwist::ZERO,
            grid,
            footprint: &footprint,
            read_since_refresh,
            plan,
        })
    }

    /// The planner's refusal of `request`: it finds no path.
    fn no_path(request: PlanRequest) -> Option<PlanDone> {
        Some(PlanDone {
            id: request.id,
            planned: Planned::Refused(Refusal {
                error: PlanError::NoPath,
                leg: 0,
                place: request.first_place,
                from: request.start,
                to: request.goals.poses()[0],
            }),
            map_grid: None,
        })
    }

    /// The steps from `now_ns`, the base resting at `pose` on `grid`, of a
    /// plan, `request`, and its retry, which each find no path: the refusal
    /// of `request` requests a refresh, and the retry is asked on the readings
    /// after the refresh. The step of the retry's refusal is returned, with
    /// the time of the step after it.
    fn both_refused(
        navigation: &mut Navigation,
        request: PlanRequest,
        now_ns: i64,
        pose: PlanarPose,
        grid: &CostGrid,
    ) -> (NavigationStep, i64) {
        let refreshed = step_at(navigation, now_ns, pose, grid, no_path(request), true);
        assert!(refreshed.refresh_grid, "{refreshed:?}");
        let retry = step_at(navigation, now_ns + STEP_NS, pose, grid, None, true)
            .plan
            .expect("the retry, on the readings after the refresh");
        let refused = step_at(
            navigation,
            now_ns + 2 * STEP_NS,
            pose,
            grid,
            no_path(retry),
            true,
        );
        (refused, now_ns + 3 * STEP_NS)
    }

    /// The plan `request` asks for on `grid`, run here.
    fn planned(request: PlanRequest, grid: &CostGrid) -> PlanDone {
        let outcome = planning::planned(
            PlanGrid::Floor(Arc::new(grid.clone())),
            &base(1.0).padded_footprint,
            request.start,
            &request.goals,
            request.first_place,
            &config().planner,
            &planning::PlanCancel::default(),
        );
        PlanDone {
            id: request.id,
            planned: outcome.planned,
            map_grid: None,
        }
    }

    // A navigation whose goal is in collision fails with unreachable at
    // its first plan, and commands nothing, then or after.
    #[test]
    fn a_goal_in_collision_fails_unreachable_before_the_base_moves() {
        let mut navigation = navigation();
        let on_the_goal = grid(|[x, y]| (x - goal().x()).hypot(y - goal().y()) < 0.1);
        let asked = step(&mut navigation, 0, &on_the_goal, None, true);
        assert_eq!(asked.command, None);
        let request = asked.plan.expect("the first step asks for a plan");
        let ended = step(
            &mut navigation,
            STEP_NS,
            &on_the_goal,
            Some(planned(request, &on_the_goal)),
            true,
        );
        assert!(
            matches!(&ended.ended, Some(Ended::Failed(f)) if f.kind == NavigationKind::Unreachable),
            "{:?}",
            ended.ended
        );
        assert_eq!(ended.command, None);
        let after = step(&mut navigation, 2 * STEP_NS, &on_the_goal, None, true);
        assert_eq!(
            (after.command, after.refresh_grid, after.plan, after.ended),
            (None, false, None, None),
            "an ended navigation asks for nothing"
        );
    }

    // While a plan runs, every step gives its feedback and no step asks
    // for a second plan.
    #[test]
    fn a_plan_still_running_asks_for_no_second() {
        let mut navigation = navigation();
        let free = grid(|_| false);
        assert!(step(&mut navigation, 0, &free, None, true).plan.is_some());
        for k in 1..40 {
            let held = step(&mut navigation, k * STEP_NS, &free, None, true);
            assert_eq!(held.plan, None);
            assert_eq!(held.ended, None);
            assert_eq!(held.feedback.distance_remaining_m, 1.5);
        }
    }

    /// What a step of a navigation starts: a plan, or one of the recoveries.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Started {
        Plan,
        Recovery(Recovery),
    }

    /// The recovery that `taken` started, read from the phase it left
    /// `navigation` in, for a recovery that runs past the step that starts it:
    /// none when the step held the recoveries count at `before`, and none for a
    /// plan's retry, whose refresh raises the count too. A step holds the
    /// count or raises it by one.
    fn recovery_started(
        navigation: &Navigation,
        taken: &NavigationStep,
        before: u32,
    ) -> Option<Recovery> {
        let after = taken.feedback.recoveries;
        match after.checked_sub(before) {
            Some(0) => return None,
            Some(1) => {}
            _ => panic!(
                "a step moved the recoveries count from {before} to {after}: a step holds it or raises it by one: {taken:?}"
            ),
        }
        match (&navigation.phase, taken.refresh_grid) {
            (Phase::Planning { retry: true, .. }, true) => None,
            (Phase::AfterRefresh, true) => Some(Recovery::Refresh),
            (Phase::Turning(_), false) => Some(Recovery::Turn),
            (Phase::Waiting { .. }, false) => Some(Recovery::Wait),
            (Phase::BackingUp(_), false) => Some(Recovery::BackUp),
            _ => panic!("a step raised the recoveries count in no recovery's phase: {taken:?}"),
        }
    }

    // In a pen around the goal, each try plans and retries its plan, both
    // finding no path, and the next recovery runs: the refresh, the turn, the
    // wait and the back-up, in order, each once. The turn, which the base at
    // rest never completes, fails and passes straight to the wait, with no try
    // between. The base is commanded backward in the back-up alone, and the
    // navigation fails with no_path once the back-up ends.
    #[test]
    fn the_recoveries_run_in_order_then_the_navigation_fails_no_path() {
        use Started::Plan;
        let mut navigation = navigation();
        let pen = penned();
        let mut pending = None;
        let mut started = Vec::new();
        let mut recoveries = 0;
        let mut backward_from = None;
        let mut now_ns = 0;
        let mut read_since_refresh = true;
        let ended = loop {
            let taken = step(
                &mut navigation,
                now_ns,
                &pen,
                pending.take(),
                read_since_refresh,
            );
            read_since_refresh = !taken.refresh_grid;
            started
                .extend(recovery_started(&navigation, &taken, recoveries).map(Started::Recovery));
            recoveries = taken.feedback.recoveries;
            if let Some(request) = taken.plan {
                started.push(Plan);
                pending = Some(planned(request, &pen));
            }
            if taken.command.is_some_and(|c| c.linear_x() < 0.0) {
                backward_from.get_or_insert(taken.feedback.recoveries);
            }
            if let Some(ended) = taken.ended {
                break (ended, taken.feedback.recoveries);
            }
            now_ns += STEP_NS;
            assert!(now_ns < 60_000_000_000, "the navigation ends");
        };
        assert_eq!(
            started,
            [
                Plan,
                Plan,
                Started::Recovery(Recovery::Refresh),
                Plan,
                Plan,
                Started::Recovery(Recovery::Turn),
                Started::Recovery(Recovery::Wait),
                Plan,
                Plan,
                Started::Recovery(Recovery::BackUp),
            ],
            "the recoveries in order, each once, each after a try's plan and its retry but the wait, straight after the turn"
        );
        assert!(
            matches!(&ended.0, Ended::Failed(f) if f.kind == NavigationKind::NoPath),
            "{ended:?}"
        );
        assert_eq!(backward_from, Some(ended.1), "backward only in the back-up");
    }

    // A plan that finds no path requests a refresh and plans once more on the
    // readings that arrive after the refresh, and so does the new try of
    // the refresh recovery, which has no path to keep: no plan is asked in
    // the step that requests a refresh, nor while a sensor's reading after the refresh
    // has not arrived.
    #[test]
    fn a_plan_after_a_refresh_waits_for_the_readings_after_it() {
        let mut navigation = navigation();
        let pen = penned();
        let first = step(&mut navigation, 0, &pen, None, true)
            .plan
            .expect("the first step asks for a plan");
        let mut now_ns = STEP_NS;
        let mut pending = Some(planned(first, &pen));
        for recoveries in [1, 2] {
            let refreshed = step(&mut navigation, now_ns, &pen, pending.take(), true);
            assert!(refreshed.refresh_grid);
            assert_eq!(refreshed.feedback.recoveries, recoveries);
            assert_eq!(refreshed.plan, None, "a plan in the refresh's step");
            now_ns += STEP_NS;
            let lagging = step(&mut navigation, now_ns, &pen, None, false);
            assert_eq!(
                lagging.plan, None,
                "a plan before the readings after the refresh"
            );
            now_ns += STEP_NS;
            let read = step(&mut navigation, now_ns, &pen, None, true);
            let request = read.plan.expect("a plan once the readings arrive");
            pending = Some(planned(request, &pen));
            now_ns += STEP_NS;
        }
    }

    /// The step at which the refresh recovery of `navigation`, the base
    /// resting at `pose` on `walled`, starts its try, and the time of the
    /// step after it. The first plan gives the straight path to the goal,
    /// which `walled` blocks ahead of the base, so the follow finds no valid
    /// command past the failure tolerance, requests a refresh and follows the
    /// path once more on the readings after the refresh, and that retry
    /// fails the same way. No step before the refresh recovery's asks for a
    /// plan or commands more than zero velocity.
    fn refresh_step(
        navigation: &mut Navigation,
        pose: PlanarPose,
        walled: &CostGrid,
    ) -> (NavigationStep, i64) {
        let request = step_at(navigation, 0, pose, walled, None, true)
            .plan
            .expect("the first step asks for a plan");
        let mut plan = Some(PlanDone {
            id: request.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        });
        let mut now_ns = STEP_NS;
        let mut read_since_refresh = true;
        loop {
            let taken = step_at(
                navigation,
                now_ns,
                pose,
                walled,
                plan.take(),
                read_since_refresh,
            );
            assert_eq!(taken.ended, None);
            assert!(
                taken
                    .command
                    .is_none_or(|command| command == PlanarTwist::ZERO),
                "at {now_ns} ns"
            );
            now_ns += STEP_NS;
            if taken.refresh_grid && taken.feedback.recoveries == 2 {
                return (taken, now_ns);
            }
            assert_eq!(taken.plan, None, "a plan before the refresh recovery");
            read_since_refresh = !taken.refresh_grid;
            assert!(
                now_ns < 2_000_000_000,
                "the follows fail within their tolerance"
            );
        }
    }

    // A follow that finds no valid command past the failure tolerance
    // requests a refresh and follows the path once more, with zero velocity
    // meanwhile; when the retry fails too, the try fails and the first
    // recovery, the refresh, runs. Its try keeps no path longer than the
    // near-goal distance: it plans on the readings that arrive after the
    // refresh.
    #[test]
    fn a_failed_follow_retries_once_then_the_refresh_runs() {
        let mut navigation = navigation();
        let walled = grid(|[x, y]| (0.4..0.5).contains(&x) && y.abs() < 0.5);
        let (refreshed, now_ns) = refresh_step(&mut navigation, PlanarPose::IDENTITY, &walled);
        assert_eq!(refreshed.command, Some(PlanarTwist::ZERO));
        assert_eq!(refreshed.plan, None);
        let lagging = step(&mut navigation, now_ns, &walled, None, false);
        assert_eq!(
            lagging.plan, None,
            "a plan before the readings after the refresh"
        );
        let read = step(&mut navigation, now_ns + STEP_NS, &walled, None, true);
        let request = read.plan.expect("a plan once the readings arrive");
        assert_eq!(
            (request.goals.last(), read.feedback.recoveries),
            (goal(), 2)
        );
    }

    #[test]
    fn the_refresh_recovery_follows_a_near_path_only_if_the_refreshed_grid_allows_it() {
        let walled = grid(wall_ahead);
        let mut kept = navigation();
        let (refreshed, now_ns) = refresh_step(&mut kept, near(), &walled);
        assert_eq!(refreshed.command, Some(PlanarTwist::ZERO));
        assert_eq!(refreshed.plan, None);
        let emptied = grid(|_| false);
        let followed = step_at(&mut kept, now_ns, near(), &emptied, None, false);
        assert!(
            followed
                .command
                .is_some_and(|command| command.linear_x() > 0.0)
                && followed.plan.is_none(),
            "{followed:?}"
        );

        let mut blocked = navigation();
        let (_, now_ns) = refresh_step(&mut blocked, near(), &walled);
        let waiting = step_at(&mut blocked, now_ns, near(), &walled, None, false);
        assert_eq!((waiting.command, waiting.plan), (None, None));
        let read = step_at(&mut blocked, now_ns + STEP_NS, near(), &walled, None, true);
        assert!(read.plan.is_some(), "the retained obstacle requires a plan");

        let cut = cut_short(wall_ahead);
        let mut planned = navigation();
        let (refreshed, now_ns) = refresh_step(&mut planned, near(), &cut);
        assert_eq!(refreshed.command, Some(PlanarTwist::ZERO));
        assert_eq!(refreshed.plan, None);
        let lagging = step_at(&mut planned, now_ns, near(), &cut, None, false);
        assert_eq!((lagging.command, lagging.plan), (None, None));
        let read = step_at(&mut planned, now_ns + STEP_NS, near(), &cut, None, true);
        assert!(read.plan.is_some(), "a plan once the readings arrive");
    }

    /// The replan of `navigation`'s follow, the base resting at [`near`],
    /// and the time of the step after it. The first plan gives
    /// [`straight_to_the_goal`], which the follow keeps on a free grid until
    /// the replan is due; on `blocking` then, the follow asks for a plan.
    fn the_replan(navigation: &mut Navigation, blocking: &CostGrid) -> (PlanRequest, i64) {
        let free = grid(|_| false);
        let request = step_at(navigation, 0, near(), &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        let path = PlanDone {
            id: request.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        };
        step_at(navigation, STEP_NS, near(), &free, Some(path), true);
        let replan_due_ns = STEP_NS + config().replan_period_ns;
        for now_ns in (2..)
            .map(|k| k * STEP_NS)
            .take_while(|&t| t < replan_due_ns)
        {
            step_at(navigation, now_ns, near(), &free, None, true);
        }
        let replan = step_at(navigation, replan_due_ns, near(), blocking, None, true)
            .plan
            .expect("a plan at the planning rate once the path is blocked");
        (replan, replan_due_ns + STEP_NS)
    }

    /// The step at which the refresh recovery of `navigation` starts its
    /// try after [`the_replan`] on `blocking` and the replan's retry find no
    /// path, and the time of the step after it.
    fn refresh_step_after_a_refused_replan(
        navigation: &mut Navigation,
        blocking: &CostGrid,
    ) -> (NavigationStep, i64) {
        let (replan, now_ns) = the_replan(navigation, blocking);
        let (refreshed, now_ns) = both_refused(navigation, replan, now_ns, near(), blocking);
        assert!(
            refreshed.refresh_grid && refreshed.feedback.recoveries == 2,
            "{refreshed:?}"
        );
        (refreshed, now_ns)
    }

    #[test]
    fn losing_the_replan_task_after_a_refusal_ends_navigation_without_recovery() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, now_ns) = the_replan(&mut navigation, &walled);
        let refused = step_at(
            &mut navigation,
            now_ns,
            near(),
            &walled,
            no_path(replan),
            true,
        );
        assert!(refused.refresh_grid);
        let retry = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &walled,
            None,
            true,
        )
        .plan
        .expect("retry after fresh readings");
        let lost = planning::NoPlan::Lost;
        let why = lost.message(Sent::Goal);
        let done = PlanDone {
            id: retry.id,
            planned: Planned::CouldNotRun(lost),
            map_grid: None,
        };
        let failed = step_at(
            &mut navigation,
            now_ns + 2 * STEP_NS,
            near(),
            &walled,
            Some(done),
            true,
        );
        assert_eq!(
            failed.ended,
            Some(Navigation::failed(FailureKind::AttemptFailed, why))
        );
        assert!(!failed.refresh_grid && failed.plan.is_none());
    }

    // A plan that the planner refuses leaves the navigation no path to
    // keep, as Nav2's ComputePathToPose writes an empty path when it
    // aborts: once the replan of a near path and the replan's retry find no
    // path, the refresh recovery commands zero and plans after fresh readings.
    #[test]
    fn after_a_refused_replan_the_following_try_plans_on_the_readings_after_it() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (refreshed, now_ns) = refresh_step_after_a_refused_replan(&mut navigation, &walled);
        assert_eq!(refreshed.command, Some(PlanarTwist::ZERO));
        assert_eq!(refreshed.plan, None);
        let lagging = step_at(&mut navigation, now_ns, near(), &walled, None, false);
        assert_eq!(
            (lagging.command, lagging.plan),
            (None, None),
            "before the readings after the refresh"
        );
        let read = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &walled,
            None,
            true,
        );
        assert!(read.command.is_none() && read.plan.is_some(), "{read:?}");
    }

    // The same for the tries after the turn and the wait: once the
    // refresh recovery's try, on a grid with a pose of the near path off
    // it, plans and finds no path twice, the turn runs. It commands zero
    // as the next try plans on a free grid with no path to keep. Once that
    // plan finds no path twice, the wait runs and its try plans at once.
    #[test]
    fn after_refused_plans_the_tries_after_the_turn_and_the_wait_plan() {
        let mut navigation = navigation();
        let cut = cut_short(|_| false);
        let (_, now_ns) = refresh_step_after_a_refused_replan(&mut navigation, &cut);
        let free = grid(|_| false);
        let plan = step_at(&mut navigation, now_ns, near(), &free, None, true)
            .plan
            .expect("the refresh's try plans on the readings after it");
        let (turning, now_ns) =
            both_refused(&mut navigation, plan, now_ns + STEP_NS, near(), &free);
        assert!(
            turning
                .command
                .is_some_and(|command| command.angular_z() > 0.0)
                && turning.feedback.recoveries == 4,
            "{turning:?}"
        );

        let turn_angle_rad = config().recoveries.turn_angle_rad.get();
        let turned = PlanarPose::new(near().x(), near().y(), turn_angle_rad + 0.1).unwrap();
        let after_turn = step_at(&mut navigation, now_ns, turned, &free, None, true);
        assert_eq!(after_turn.command, Some(PlanarTwist::ZERO));
        let plan = after_turn.plan.expect("the turn's try plans at once");

        let (waiting, now_ns) =
            both_refused(&mut navigation, plan, now_ns + STEP_NS, turned, &free);
        assert_eq!(
            (waiting.command, waiting.feedback.recoveries),
            (Some(PlanarTwist::ZERO), 6)
        );
        let waited_ns = now_ns - STEP_NS + config().recoveries.wait_ns;
        let after_wait = step_at(&mut navigation, waited_ns, turned, &free, None, true);
        assert!(
            after_wait.command.is_none() && after_wait.plan.is_some(),
            "{after_wait:?}"
        );
    }

    /// The step from `now_ns` at which the follow of `navigation`, the base
    /// resting at [`near`] on `walled`, fails with no plan finishing
    /// meanwhile, and the time of the step after it.
    fn the_follows_failure(
        navigation: &mut Navigation,
        mut now_ns: i64,
        walled: &CostGrid,
    ) -> (NavigationStep, i64) {
        loop {
            let taken = step_at(navigation, now_ns, near(), walled, None, true);
            now_ns += STEP_NS;
            if taken.refresh_grid {
                return (taken, now_ns);
            }
            assert!(
                now_ns < 3_000_000_000,
                "the follow fails within its tolerance"
            );
        }
    }

    /// A path from [`near`] 0.5 m to its left, then to the goal.
    fn by_the_left() -> Path {
        let poses = (0..=10)
            .map(|k| PlanarPose::new(near().x(), 0.05 * f64::from(k), 0.0).unwrap())
            .chain([goal()])
            .collect();
        Path::new(poses).expect("12 poses")
    }

    // A replan that finds no path leaves the navigation no path, so when
    // the follow then fails and no plan gives it one while its retry waits
    // for the readings after its refresh, the retry has none to follow: the
    // try fails at the retry, as Nav2's controller server refuses the empty
    // path that ComputePathToPose leaves, and the refresh recovery's try
    // plans on the readings after the refresh.
    #[test]
    fn a_follows_retry_with_no_path_fails_and_the_following_try_plans() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, now_ns) = the_replan(&mut navigation, &walled);
        let refused = step_at(
            &mut navigation,
            now_ns,
            near(),
            &walled,
            no_path(replan),
            true,
        );
        assert!(refused.refresh_grid, "{refused:?}");
        let (failed, now_ns) = the_follows_failure(&mut navigation, now_ns + STEP_NS, &walled);
        assert_eq!(
            (failed.command, failed.plan, failed.feedback.recoveries),
            (Some(PlanarTwist::ZERO), None, 2)
        );
        let retried = step_at(&mut navigation, now_ns, near(), &walled, None, true);
        assert_eq!(
            (retried.command, retried.plan, retried.feedback.recoveries),
            (None, None, 3),
            "the refresh recovery, at the retry"
        );
        assert!(retried.refresh_grid);
        let read = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &walled,
            None,
            true,
        );
        assert!(read.command.is_none() && read.plan.is_some(), "{read:?}");
    }

    // While a failed follow's retry waits for the readings after its
    // refresh, the replan running goes on, as Nav2's ComputePathToPose
    // runs on while FollowPath's RecoveryNode retries: the path a plan finds
    // then replaces the path, and the retry follows it.
    #[test]
    fn a_path_found_while_the_follows_retry_waits_is_retried() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, now_ns) = the_replan(&mut navigation, &walled);
        let (_, now_ns) = the_follows_failure(&mut navigation, now_ns, &walled);
        let found = PlanDone {
            id: replan.id,
            planned: Planned::Path(by_the_left()),
            map_grid: None,
        };
        let waiting = step_at(&mut navigation, now_ns, near(), &walled, Some(found), false);
        assert_eq!(waiting.command, Some(PlanarTwist::ZERO));
        let emptied = grid(|_| false);
        let retried = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &emptied,
            None,
            true,
        );
        assert!(
            retried
                .command
                .is_some_and(|command| command.angular_z() > 0.0),
            "a turn to the left, onto the path found: {retried:?}"
        );
    }

    // The same when a replan that found no path left the navigation none:
    // the path the replan's retry finds while the follow's retry waits gives
    // the retry a path to follow.
    #[test]
    fn a_path_found_while_the_follows_retry_waits_gives_it_one() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, now_ns) = the_replan(&mut navigation, &walled);
        step_at(
            &mut navigation,
            now_ns,
            near(),
            &walled,
            no_path(replan),
            true,
        );
        let retry = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &walled,
            None,
            true,
        )
        .plan
        .expect("the replan's retry, on the readings after its refresh");
        let (_, now_ns) = the_follows_failure(&mut navigation, now_ns + 2 * STEP_NS, &walled);
        let found = PlanDone {
            id: retry.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        };
        let waiting = step_at(&mut navigation, now_ns, near(), &walled, Some(found), false);
        assert_eq!(waiting.command, Some(PlanarTwist::ZERO));
        let emptied = grid(|_| false);
        let retried = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &emptied,
            None,
            true,
        );
        assert!(
            retried
                .command
                .is_some_and(|command| command.linear_x() > 0.0)
                && retried.plan.is_none(),
            "{retried:?}"
        );
    }

    // A replan that finds no path while the follow's retry waits clears
    // the navigation's path, as a refused plan does at any step: the
    // replan's own retry requests a refresh, and the follow's retry, with no
    // path, fails the try at the readings after the refresh.
    #[test]
    fn a_path_refused_while_the_follows_retry_waits_leaves_it_none() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, now_ns) = the_replan(&mut navigation, &walled);
        let (_, now_ns) = the_follows_failure(&mut navigation, now_ns, &walled);
        let refused = step_at(
            &mut navigation,
            now_ns,
            near(),
            &walled,
            no_path(replan),
            false,
        );
        assert_eq!(
            (
                refused.command,
                refused.refresh_grid,
                refused.feedback.recoveries
            ),
            (Some(PlanarTwist::ZERO), true, 2)
        );
        let retried = step_at(
            &mut navigation,
            now_ns + STEP_NS,
            near(),
            &walled,
            None,
            true,
        );
        assert_eq!(
            (
                retried.command,
                retried.refresh_grid,
                retried.feedback.recoveries,
                retried.plan
            ),
            (None, true, 3, None),
            "the refresh recovery, at the retry"
        );
    }

    // A replan asked before the refresh recovery, refused in the step after
    // it, leaves the path the refresh's try keeps: the follow runs on it.
    #[test]
    fn a_plan_refused_after_the_refresh_leaves_the_kept_path_followed() {
        let mut navigation = navigation();
        let walled = grid(wall_ahead);
        let (replan, mut now_ns) = the_replan(&mut navigation, &walled);
        let mut read_since_refresh = true;
        loop {
            let taken = step_at(
                &mut navigation,
                now_ns,
                near(),
                &walled,
                None,
                read_since_refresh,
            );
            now_ns += STEP_NS;
            if taken.refresh_grid && taken.feedback.recoveries == 2 {
                break;
            }
            read_since_refresh = !taken.refresh_grid;
            assert!(
                now_ns < 4_000_000_000,
                "the follow and its retry fail within their tolerance"
            );
        }
        let emptied = grid(|_| false);
        let followed = step_at(
            &mut navigation,
            now_ns,
            near(),
            &emptied,
            no_path(replan),
            false,
        );
        assert!(
            followed
                .command
                .is_some_and(|command| command.linear_x() > 0.0)
                && followed.plan.is_none(),
            "{followed:?}"
        );
    }

    // A navigation completes at the step its goal checker finds the goal
    // reached, with no command, whatever the base's velocity then.
    #[test]
    fn a_navigation_completes_at_the_step_its_goal_is_reached() {
        let free = grid(|_| false);
        let footprint = base(1.0).padded_footprint;
        let mut navigation = navigation();
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        let path = PlanDone {
            id: request.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        };
        let at_goal = navigation.step(NavigationInputs {
            zones: None,
            now_ns: STEP_NS,
            base: BasePose::in_odometry(goal()),
            velocity: PlanarTwist::new(0.1, 0.0, 0.0).unwrap(),
            grid: &free,
            footprint: &footprint,
            read_since_refresh: true,
            plan: Some(path),
        });
        assert_eq!(
            (at_goal.command, at_goal.ended),
            (None, Some(Ended::Completed))
        );
    }

    // base_navigation's near-goal distance: at the planning rate a follow
    // keeps a path shorter than the near-goal distance from its pose nearest
    // the robot frame's origin, with no pose in collision, and asks for no
    // plan; from farther along the path it asks for one.
    #[test]
    fn a_path_within_the_near_goal_distance_is_kept_at_the_planning_rate() {
        let free = grid(|_| false);
        let footprint = base(1.0).padded_footprint;
        let replan_due_ns = STEP_NS + config().replan_period_ns;
        let plan_at = |pose: PlanarPose, now_ns| {
            let mut navigation = navigation();
            let request = step(&mut navigation, 0, &free, None, true)
                .plan
                .expect("the first step asks for a plan");
            let path = PlanDone {
                id: request.id,
                planned: Planned::Path(straight_to_the_goal()),
                map_grid: None,
            };
            step(&mut navigation, STEP_NS, &free, Some(path), true);
            navigation
                .step(NavigationInputs {
                    zones: None,
                    now_ns,
                    base: BasePose::in_odometry(pose),
                    velocity: PlanarTwist::ZERO,
                    grid: &free,
                    footprint: &footprint,
                    read_since_refresh: true,
                    plan: None,
                })
                .plan
        };
        let near_x = goal().x() - config().near_goal.proximity_threshold_m.get() / 2.0;
        let near = PlanarPose::new(near_x, 0.0, 0.0).unwrap();
        assert_eq!(plan_at(near, replan_due_ns), None, "the near path is kept");
        assert_eq!(plan_at(PlanarPose::IDENTITY, replan_due_ns - 1), None);
        assert!(
            plan_at(PlanarPose::IDENTITY, 0).is_some(),
            "a clock rewind starts a new planning period"
        );
        assert!(
            plan_at(PlanarPose::IDENTITY, replan_due_ns).is_some(),
            "a plan from 1.5 m out"
        );
    }

    #[test]
    fn a_lethal_cell_at_a_corner_invalidates_a_near_path() {
        let clear = grid(|_| false);
        let mut run = navigation();
        let request = step(&mut run, 0, &clear, None, true).plan.unwrap();
        let done = PlanDone {
            id: request.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        };
        step(&mut run, STEP_NS, &clear, Some(done), true);
        let at_goal_corner = grid(|[x, y]| (1.70..1.75).contains(&x) && (0.2..0.25).contains(&y));
        assert!(!center_blocked(&at_goal_corner, goal()));
        assert!(
            run.base
                .padded_footprint
                .collides_at(&at_goal_corner, goal())
        );
        let mut kept = |grid| {
            run.kept_path_judged(BasePose::in_odometry(near()), grid, Arc::clone)
                .is_some()
        };
        assert!(kept(&clear));
        assert!(!kept(&at_goal_corner));
    }

    // A decision whether to keep the path gives the newest zones over the grid
    // in map its plan ran on only when it judges a pose off the grid of the
    // floor, and then once: a base too far from the goal to keep the path, or
    // a path that lies on the grid of the floor, asks for none.
    #[test]
    fn a_kept_path_asks_for_its_zoned_map_once_and_only_off_the_floor() {
        let map = Arc::new(grid(|_| false));
        let zoned_at = |pose: PlanarPose, floor: &CostGrid| {
            let mut navigation = navigation();
            let request = step(&mut navigation, 0, floor, None, true)
                .plan
                .expect("the first step asks for a plan");
            let path = PlanDone {
                id: request.id,
                planned: Planned::Path(straight_to_the_goal()),
                map_grid: Some(Arc::clone(&map)),
            };
            step(&mut navigation, STEP_NS, floor, Some(path), true);
            let asked = std::cell::Cell::new(0);
            let zoned = |map: &Arc<CostGrid>| {
                asked.set(asked.get() + 1);
                Arc::clone(map)
            };
            let kept = navigation
                .kept_path_judged(BasePose::in_odometry(pose), floor, zoned)
                .is_some();
            (asked.get(), kept)
        };
        let near_x = goal().x() - config().near_goal.proximity_threshold_m.get() / 2.0;
        let near = PlanarPose::new(near_x, 0.0, 0.0).unwrap();
        let short = cut_short(|_| false);
        let edge = cut_short(|[x, y]| (1.0..1.05).contains(&x) && (0.2..0.25).contains(&y));
        assert!(!center_blocked(&edge, near));
        assert!(!zoned_at(near, &edge).1, "the live corner at the map seam");
        assert_eq!(
            zoned_at(near, &short),
            (1, true),
            "kept, the poses past x 1.4 judged on the map"
        );
        assert_eq!(
            zoned_at(PlanarPose::IDENTITY, &short),
            (0, false),
            "too far to keep the path"
        );
        assert_eq!(
            zoned_at(near, &grid(|_| false)),
            (0, true),
            "every pose judged on the grid of the floor"
        );
    }

    // A navigation in map keeps its path by the path's poses placed in odom,
    // where the grid of the floor is: a wall across the placed path makes it
    // plan again at the planning rate, and one across odom's own y of 0, where
    // the path's poses lie in the frame they are planned in, does not.
    #[test]
    fn a_navigation_in_map_reads_its_path_placed_in_odom() {
        let footprint = base(1.0).padded_footprint;
        let odom_from_run = PlanarPose::new(0.0, 1.0, 0.0).unwrap();
        let base_at = |in_run: PlanarPose| {
            let in_odom = odom_from_run.compose(in_run).unwrap();
            BasePose::in_frame(in_odom, odom_from_run).unwrap()
        };
        let replan_due_ns = STEP_NS + config().replan_period_ns;
        let plan_at_the_replan = |grid: &CostGrid| {
            let mut navigation = navigation();
            let inputs = |now_ns, in_run, plan| NavigationInputs {
                zones: None,
                now_ns,
                base: base_at(in_run),
                velocity: PlanarTwist::ZERO,
                grid,
                footprint: &footprint,
                read_since_refresh: true,
                plan,
            };
            let request = navigation
                .step(inputs(0, PlanarPose::IDENTITY, None))
                .plan
                .expect("the first step asks for a plan");
            let path = PlanDone {
                id: request.id,
                planned: Planned::Path(straight_to_the_goal()),
                map_grid: None,
            };
            navigation.step(inputs(STEP_NS, PlanarPose::IDENTITY, Some(path)));
            navigation.step(inputs(replan_due_ns, near(), None)).plan
        };
        let across_the_placed_path =
            grid(|[x, y]| (1.3..1.4).contains(&x) && (y - 1.0).abs() < 0.5);
        let across_the_unplaced_path = grid(wall_ahead);
        assert!(plan_at_the_replan(&across_the_placed_path).is_some());
        assert_eq!(plan_at_the_replan(&across_the_unplaced_path), None);
    }

    /// A navigation through `poses` with `config`, planning again each
    /// `replan_period_ns`, its poses named by their places.
    fn navigation_through(
        poses: &[PlanarPose],
        config: NavigatorConfig,
        replan_period_ns: i64,
    ) -> Navigation {
        let request = NavigationRequest {
            goals: Goals::new(poses.to_vec()).expect("at least one pose"),
            names: PoseNames::Poses,
            follow: FollowRequest {
                position_tolerance_m: PositiveFinite::parse(0.1).unwrap(),
                orientation_tolerance_rad: PositiveFinite::parse(0.2).unwrap(),
                speed_m_s: PositiveFinite::parse(0.5).unwrap(),
            },
            max_speed_m_s: None,
            replan_period_ns,
        };
        Navigation::new(
            request,
            Arc::new(base(1.0)),
            Arc::new(config),
            PlanarPose::IDENTITY,
            ODOMETRY_FRAME,
        )
    }

    /// A navigation through `poses` with the tests' parameters.
    fn through(poses: &[PlanarPose]) -> Navigation {
        let config = config();
        let period = config.through_poses.replan_period_ns;
        navigation_through(poses, config, period)
    }

    fn at(x: f64, y: f64) -> PlanarPose {
        PlanarPose::new(x, y, 0.0).unwrap()
    }

    /// [`straight_to_the_goal`] and the same way back to the start, each pose
    /// of the way back heading back.
    fn there_and_back_path() -> Path {
        let back = std::f64::consts::PI;
        let way_there = straight_to_the_goal().into_poses();
        let way_back = way_there
            .iter()
            .rev()
            .skip(1)
            .map(|pose| PlanarPose::new(pose.x(), 0.0, back).unwrap());
        Path::new(way_there.iter().copied().chain(way_back).collect()).expect("poses")
    }

    /// The plan of `request` that found [`there_and_back_path`].
    fn there_and_back(request: &PlanRequest) -> PlanDone {
        PlanDone {
            id: request.id,
            planned: Planned::Path(there_and_back_path()),
            map_grid: None,
        }
    }

    /// The tests' parameters with a near-goal distance of `near_goal_m`.
    fn near_goal_of(near_goal_m: f64) -> NavigatorConfig {
        let tries = config();
        NavigatorConfig {
            near_goal: GoalNearbyParams {
                proximity_threshold_m: NonNegativeFinite::parse(near_goal_m).unwrap(),
                ..tries.near_goal
            },
            ..tries
        }
    }

    /// A navigation through [`goal`] and back to the start, heading back,
    /// with `config`, which took the plan [`there_and_back`] at its second
    /// step, the base at `start` on `grid` at both.
    fn on_the_way_there_and_back(
        config: NavigatorConfig,
        start: PlanarPose,
        grid: &CostGrid,
    ) -> Navigation {
        let period = config.through_poses.replan_period_ns;
        let last = PlanarPose::new(0.0, 0.0, std::f64::consts::PI).unwrap();
        let mut navigation = navigation_through(&[goal(), last], config, period);
        let request = step_at(&mut navigation, 0, start, grid, None, true)
            .plan
            .expect("the first step asks for a plan");
        let taken = step_at(
            &mut navigation,
            STEP_NS,
            start,
            grid,
            Some(there_and_back(&request)),
            true,
        );
        assert_eq!(taken.plan, None, "{taken:?}");
        navigation
    }

    // A path that comes back onto itself, kept by its near-goal distance, is
    // checked as Nav2's ValidatePath checks the path TruncatePathLocal cuts:
    // from the last of the poses nearest the base over the whole path, on the
    // way back. A wall on the way there ahead of the base leaves the path
    // kept; a wall across the way back to the start makes it plan.
    #[test]
    fn a_kept_path_is_checked_from_the_last_nearest_pose_of_the_whole_path() {
        let config = near_goal_of(4.0);
        let decision_ns = STEP_NS + config.through_poses.replan_period_ns;
        let plan_at_the_decision = |wall: fn([f64; 2]) -> bool| {
            let walled = grid(wall);
            let base = at(0.31, 0.0);
            let mut navigation = on_the_way_there_and_back(config.clone(), base, &grid(|_| false));
            step_at(&mut navigation, decision_ns, base, &walled, None, true).plan
        };
        let ahead_on_the_way_there = |[x, y]: [f64; 2]| (1.2..1.3).contains(&x) && y.abs() < 0.5;
        assert_eq!(plan_at_the_decision(ahead_on_the_way_there), None);
        let at_the_start = |[x, y]: [f64; 2]| (0.0..0.1).contains(&x) && y.abs() < 0.5;
        assert!(plan_at_the_decision(at_the_start).is_some());
    }

    // The near-goal search goes on along a kept path from the pose it found:
    // with a near-goal distance of 2.8 m, which the 3 m path left from the
    // start exceeds, a base 0.31 m out keeps the path, and keeps it once back
    // at the start, where the search stays at the pose it found out there; a
    // base that decides first at the start plans.
    #[test]
    fn a_kept_paths_near_goal_search_goes_on_from_the_pose_it_found() {
        let config = near_goal_of(2.8);
        let period = config.through_poses.replan_period_ns;
        let free = grid(|_| false);
        let out_there = at(0.31, 0.0);
        let mut navigation = on_the_way_there_and_back(config.clone(), out_there, &free);
        let first = step_at(
            &mut navigation,
            STEP_NS + period,
            out_there,
            &free,
            None,
            true,
        );
        let back = step_at(
            &mut navigation,
            STEP_NS + 2 * period,
            PlanarPose::IDENTITY,
            &free,
            None,
            true,
        );
        assert_eq!((first.plan, back.plan), (None, None));
        let mut from_the_start = on_the_way_there_and_back(config, PlanarPose::IDENTITY, &free);
        let decided = step(&mut from_the_start, STEP_NS + period, &free, None, true);
        assert!(decided.plan.is_some(), "{decided:?}");
    }

    // The feedback's distance runs along the path from the first pose of the
    // segment the base stands at, searched forward from the segment found
    // before: a base back at the start reads the path left from where it
    // stood out there.
    #[test]
    fn the_feedback_runs_along_the_path_from_the_segment_found() {
        let free = grid(|_| false);
        let out_there = at(0.31, 0.0);
        let mut navigation = on_the_way_there_and_back(near_goal_of(4.0), out_there, &free);
        let from_the_segment = calculate_path_length(there_and_back_path().poses(), 6);
        let there = step_at(&mut navigation, 2 * STEP_NS, out_there, &free, None, true);
        let back = step_at(
            &mut navigation,
            3 * STEP_NS,
            PlanarPose::IDENTITY,
            &free,
            None,
            true,
        );
        assert_eq!(there.feedback.distance_remaining_m, from_the_segment);
        assert_eq!(back.feedback.distance_remaining_m, from_the_segment);
    }

    /// The path of `request` on a free grid, taken at `now_ns` by a base at
    /// `pose`.
    fn take_the_plan(
        navigation: &mut Navigation,
        request: PlanRequest,
        now_ns: i64,
        pose: PlanarPose,
    ) -> NavigationStep {
        let free = grid(|_| false);
        let found = planned(request, &free);
        assert!(matches!(found.planned, Planned::Path(_)), "{found:?}");
        step_at(navigation, now_ns, pose, &free, Some(found), true)
    }

    // A pose within the passed radius when the navigation first plans is
    // dropped at that plan: the plan runs through the poses left, and names
    // the place of its first among the poses the caller sent.
    #[test]
    fn a_pose_within_the_radius_is_dropped_at_the_first_plan() {
        let mut navigation = through(&[at(0.5, 0.0), at(1.5, 0.0)]);
        let asked = step(&mut navigation, 0, &grid(|_| false), None, true);
        let request = asked.plan.expect("the first step asks for a plan");
        assert_eq!(request.goals.poses(), [at(1.5, 0.0)]);
        assert_eq!(request.first_place, 1);
        assert_eq!(asked.feedback.poses_remaining, 1);
    }

    #[test]
    fn the_last_pose_stays_while_the_base_stands_within_the_radius_of_it() {
        let mut navigation = through(&[at(0.25, 0.0), at(0.5, 0.0)]);
        let asked = step(&mut navigation, 0, &grid(|_| false), None, true);
        let request = asked.plan.expect("the first step asks for a plan");
        assert_eq!(request.goals.poses(), [at(0.5, 0.0)]);
        assert_eq!(asked.feedback.poses_remaining, 1);
    }

    // While the navigation keeps its path it asks for no plan, and a pose the
    // base stands on stays in the goal.
    #[test]
    fn a_pose_passed_while_the_path_is_kept_stays() {
        let mut navigation = through(&[at(1.0, 0.0), at(1.25, 0.0)]);
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        assert_eq!(request.goals.poses().len(), 2);
        take_the_plan(&mut navigation, request, STEP_NS, PlanarPose::IDENTITY);
        let period = config().through_poses.replan_period_ns;
        for due in 1..=3 {
            let kept = step_at(
                &mut navigation,
                STEP_NS + due * period,
                at(1.0, 0.0),
                &free,
                None,
                true,
            );
            assert_eq!(kept.plan, None, "a path 0.25 m long is kept");
            assert_eq!(kept.feedback.poses_remaining, 2);
        }
    }

    // A pose the base passes between two plans, farther than the radius at
    // each, stays: the next plan runs through it.
    #[test]
    fn a_pose_passed_between_two_plans_stays_and_the_next_plan_leads_to_it() {
        let poses = [at(1.0, 0.0), at(1.0, 1.75)];
        let mut navigation = through(&poses);
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        take_the_plan(&mut navigation, request, STEP_NS, PlanarPose::IDENTITY);
        let on_the_pose = step_at(&mut navigation, 2 * STEP_NS, poses[0], &free, None, true);
        assert_eq!(on_the_pose.plan, None, "no plan is due");
        assert_eq!(on_the_pose.feedback.poses_remaining, 2);
        let due_ns = STEP_NS + config().through_poses.replan_period_ns;
        let next = step_at(&mut navigation, due_ns, at(1.0, 0.75), &free, None, true)
            .plan
            .expect("a plan is due and the path left is long");
        assert_eq!(next.goals.poses(), poses);
        assert_eq!(next.first_place, 0);
    }

    // A pose dropped at a plan makes the navigation plan at its next decision
    // whatever the path left, and at the decision after that it keeps a short
    // path again.
    #[test]
    fn a_drop_plans_at_the_next_due_time_whatever_the_path_left() {
        let mut navigation = through(&[at(0.25, 0.0), at(0.75, 0.0)]);
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        assert_eq!(request.first_place, 1, "the first pose is dropped");
        take_the_plan(&mut navigation, request, STEP_NS, PlanarPose::IDENTITY);
        let period = config().through_poses.replan_period_ns;
        let near_the_end = at(0.5, 0.0);
        let forced = step_at(
            &mut navigation,
            STEP_NS + period,
            near_the_end,
            &free,
            None,
            true,
        )
        .plan
        .expect("the goals changed, so the navigation plans with 0.25 m left");
        let taken_ns = 2 * STEP_NS + period;
        take_the_plan(&mut navigation, forced, taken_ns, near_the_end);
        let kept = step_at(
            &mut navigation,
            taken_ns + period,
            near_the_end,
            &free,
            None,
            true,
        );
        assert_eq!(
            kept.plan, None,
            "no pose was dropped since, and 0.25 m is kept"
        );
    }

    // The retry of a plan that finds no path plans whatever the goals, so a
    // pose dropped before it forces no plan after it.
    #[test]
    fn a_drop_before_a_no_path_retry_forces_no_plan_after_it() {
        let mut navigation = through(&[at(0.25, 0.0), at(0.75, 0.0)]);
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        assert_eq!(request.first_place, 1, "the first pose is dropped");
        let refreshed = step(&mut navigation, STEP_NS, &free, no_path(request), true);
        assert!(refreshed.refresh_grid, "{refreshed:?}");
        let retry = step(&mut navigation, 2 * STEP_NS, &free, None, true)
            .plan
            .expect("the retry, on the readings after the refresh");
        let taken_ns = 3 * STEP_NS;
        take_the_plan(&mut navigation, retry, taken_ns, PlanarPose::IDENTITY);
        let period = config().through_poses.replan_period_ns;
        let kept = step_at(
            &mut navigation,
            taken_ns + period,
            at(0.5, 0.0),
            &free,
            None,
            true,
        );
        assert_eq!(kept.plan, None, "the retry took the change of the goals");
    }

    // While a plan runs, a pose the base comes within the radius of is
    // dropped at that step.
    #[test]
    fn a_pose_passed_while_a_plan_runs_is_dropped_at_that_step() {
        let mut navigation = through(&[at(1.0, 0.0), at(1.5, 0.0)]);
        let free = grid(|_| false);
        let asked = step(&mut navigation, 0, &free, None, true);
        assert_eq!(asked.feedback.poses_remaining, 2);
        assert!(asked.plan.is_some());
        let far = step_at(&mut navigation, STEP_NS, at(0.25, 0.0), &free, None, true);
        assert_eq!(far.feedback.poses_remaining, 2);
        let near = step_at(
            &mut navigation,
            2 * STEP_NS,
            at(0.5, 0.0),
            &free,
            None,
            true,
        );
        assert_eq!(near.feedback.poses_remaining, 1);
        assert_eq!(near.plan, None, "the plan asked still runs");
    }

    // A pose in collision fails the navigation with unreachable, named by its
    // place among the poses the caller sent, the dropped ones counted.
    #[test]
    fn a_pose_in_collision_fails_unreachable_naming_its_place() {
        let mut navigation = through(&[at(0.25, 0.0), goal()]);
        let on_the_goal = grid(|[x, y]| (x - goal().x()).hypot(y - goal().y()) < 0.1);
        let request = step(&mut navigation, 0, &on_the_goal, None, true)
            .plan
            .expect("the first step asks for a plan");
        let refused = planned(request, &on_the_goal);
        let ended = step(&mut navigation, STEP_NS, &on_the_goal, Some(refused), true).ended;
        let Some(Ended::Failed(failure)) = ended else {
            panic!("{ended:?}");
        };
        assert_eq!(failure.kind, NavigationKind::Unreachable);
        assert_eq!(
            failure.message,
            "poses[1], at x 1.5 m, y 0 m in odom, stands in collision with an obstacle: send \
             poses[1] clear of every obstacle"
        );
    }

    // A navigation plans again one period of its own request after it took a
    // plan, whatever the period of another action. The base drives along the
    // path, so its follow makes progress and runs on.
    #[test]
    fn a_navigation_plans_again_one_period_of_its_request_after_it_took_a_plan() {
        let config = config();
        let period = 3 * config.replan_period_ns;
        let mut navigation = navigation_through(&[goal()], config, period);
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        take_the_plan(&mut navigation, request, STEP_NS, PlanarPose::IDENTITY);
        let before = step_at(&mut navigation, period, at(0.5, 0.0), &free, None, true);
        assert_eq!(before.plan, None, "a step short of the period");
        assert!(
            !before.refresh_grid && before.ended.is_none(),
            "the follow runs on: {before:?}"
        );
        let due = step_at(
            &mut navigation,
            STEP_NS + period,
            at(0.525, 0.0),
            &free,
            None,
            true,
        );
        assert!(
            due.plan.is_some(),
            "the path left is longer than the near-goal distance, so a plan is asked"
        );
    }

    // Two navigations that differ in the names of their poses alone step the
    // same, up to a refusal whose words alone differ.
    #[test]
    fn a_navigation_steps_the_same_whatever_its_poses_are_named() {
        let on_the_goal = grid(|[x, y]| (x - goal().x()).hypot(y - goal().y()) < 0.1);
        let mut by_target = navigation();
        let mut by_place = navigation_through(&[goal()], config(), config().replan_period_ns);
        let first = step(&mut by_target, 0, &on_the_goal, None, true);
        assert_eq!(first, step(&mut by_place, 0, &on_the_goal, None, true));
        let request = first.plan.expect("the first step asks for a plan");
        let refused = planned(request, &on_the_goal);
        let ended = |navigation: &mut Navigation| {
            let step = step(
                navigation,
                STEP_NS,
                &on_the_goal,
                Some(refused.clone()),
                true,
            );
            let Some(Ended::Failed(failure)) = step.ended.clone() else {
                panic!("{step:?}");
            };
            (
                step.command,
                step.refresh_grid,
                step.plan,
                step.feedback,
                failure,
            )
        };
        let (target, place) = (ended(&mut by_target), ended(&mut by_place));
        assert_eq!(
            (target.0, target.1, &target.2, target.3, target.4.kind),
            (place.0, place.1, &place.2, place.3, place.4.kind)
        );
        assert_eq!(
            target.4.message.replace("the target", "poses[0]"),
            place.4.message
        );
        assert!(target.4.message.starts_with("the target, at x 1.5 m"));
    }

    // A follow whose path's nearest pose lies off the grid of the floor after
    // its first step fails the navigation with attempt_failed, in the words
    // of a follow that leaves the grid.
    #[test]
    fn a_follow_that_leaves_the_grid_after_its_first_step_fails_attempt_failed() {
        let mut navigation = navigation();
        let free = grid(|_| false);
        let request = step(&mut navigation, 0, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        let followed = take_the_plan(&mut navigation, request, STEP_NS, PlanarPose::IDENTITY);
        assert!(followed.command.is_some(), "{followed:?}");
        let elsewhere = grid_from([10.0, 10.0], |_| false);
        let ended = step(&mut navigation, 2 * STEP_NS, &elsewhere, None, true).ended;
        assert_eq!(
            ended,
            Some(Navigation::failed(
                FailureKind::AttemptFailed,
                "the base or the path ahead of it left the grid of the floor: send the goal again \
                 from where the base stands"
            ))
        );
    }

    // A path that goes to a pose and comes back the same way, kept: where the
    // base stands 1.2 m before the far pose, the first step finds the path's
    // pose there, and the second, which searches from that pose, takes its
    // twin on the way back and turns the base in place. A base then at rest
    // at the last pose completes the navigation, the far pose never passed
    // and still counted, with no plan asked after the first.
    #[test]
    fn a_kept_path_there_and_back_completes_at_its_last_pose_with_its_far_pose_left() {
        let config = near_goal_of(4.0);
        let period = config.through_poses.replan_period_ns;
        let back = std::f64::consts::PI;
        let last = PlanarPose::new(0.0, 0.0, back).unwrap();
        let mut navigation = navigation_through(&[goal(), last], config, period);
        let free = grid(|_| false);
        let before_the_far_pose = at(0.3, 0.0);
        let request = step_at(&mut navigation, 0, before_the_far_pose, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        assert_eq!(request.goals.poses().len(), 2);
        let ahead = step_at(
            &mut navigation,
            STEP_NS,
            before_the_far_pose,
            &free,
            Some(there_and_back(&request)),
            true,
        );
        assert!(
            ahead
                .command
                .is_some_and(|command| command.linear_x() > 0.0),
            "{ahead:?}"
        );
        let turning = step_at(
            &mut navigation,
            STEP_NS + period,
            before_the_far_pose,
            &free,
            None,
            true,
        );
        assert!(
            turning
                .command
                .is_some_and(|command| command.linear_x() == 0.0 && command.angular_z() != 0.0),
            "{turning:?}"
        );
        let done = step_at(
            &mut navigation,
            STEP_NS + 2 * period,
            last,
            &free,
            None,
            true,
        );
        assert_eq!(done.ended, Some(Ended::Completed));
        assert_eq!(done.feedback.poses_remaining, 2);
        assert_eq!((ahead.plan, turning.plan, done.plan), (None, None, None));
    }

    // A navigation's feedback searches within feedback_search_window_m, the
    // navigators' search_window, and a follow_path's within search_window_m,
    // the controller server's. The two windows differ here, 0 and 3 m, so each
    // route's distance shows the window it read: on the straight path to the
    // goal with the base 1.21 m along, the window of 0 searches the path's
    // first segment alone and reads the whole path, and the window of 3 m
    // finds the base's segment.
    #[test]
    fn a_navigation_and_a_follow_path_read_their_own_search_windows() {
        let mut windows = parameters();
        windows.feedback_search_window_m = 0.0;
        windows.search_window_m = 3.0;
        let config = NavigatorConfig::parse(&windows).expect("the tests' parameters");
        let free = grid(|_| false);
        let along = at(1.21, 0.0);
        let period = config.through_poses.replan_period_ns;
        let mut navigation = navigation_through(&[goal()], config.clone(), period);
        let request = step_at(&mut navigation, 0, along, &free, None, true)
            .plan
            .expect("the first step asks for a plan");
        let planned = PlanDone {
            id: request.id,
            planned: Planned::Path(straight_to_the_goal()),
            map_grid: None,
        };
        let taken = step_at(&mut navigation, STEP_NS, along, &free, Some(planned), true);
        assert_eq!(
            taken.feedback.distance_remaining_m,
            straight_to_the_goal().length()
        );
        let follow_request = FollowRequest {
            position_tolerance_m: PositiveFinite::parse(0.1).unwrap(),
            orientation_tolerance_rad: PositiveFinite::parse(0.2).unwrap(),
            speed_m_s: PositiveFinite::parse(0.5).unwrap(),
        };
        let mut follow = PathFollow::new(
            straight_to_the_goal(),
            &follow_request,
            &config.follow,
            &base(1.0).inflation,
            PlanarPose::IDENTITY,
            0,
        );
        let footprint = base(1.0).padded_footprint;
        let followed = follow.step(&NavigationInputs {
            zones: None,
            now_ns: 0,
            base: BasePose::in_odometry(along),
            velocity: PlanarTwist::ZERO,
            grid: &free,
            footprint: &footprint,
            read_since_refresh: true,
            plan: None,
        });
        assert_eq!(
            followed.feedback.distance_remaining_m,
            calculate_path_length(straight_to_the_goal().poses(), 24)
        );
    }
}
