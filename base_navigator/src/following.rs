//! A follow of a path with navigation_core's port of Nav2's controller server
//! ([`navigation_core::controller_server`]), which runs each cycle in the
//! server's order: the path handler prunes the plan to the poses ahead of the
//! base and places them in odom, where the grid of the floor is, the plan
//! being in the frame its goal runs in, the goal checker judges whether the
//! base reached the goal, the progress checker judges the base's progress, and
//! regulated pure pursuit gives the command.
//!
//! A follow fails when the base makes no progress, and when the controller
//! gives no command that keeps the padded footprint off every occupied cell
//! along its arc within the arc look-ahead time
//! (`max_allowed_time_to_collision_up_to_carrot_s`): at once with a failure
//! tolerance of 0, and otherwise once no command has been valid for longer
//! than the failure tolerance since the follow started or its newest valid
//! command, as the controller server's `failure_tolerance` bounds it; within
//! that tolerance the step has no command, and the base gets zero velocity. A
//! base or a plan off the grid, which the controller cannot follow, ends the
//! follow for another cause. Each plan the follow takes holds its own goal
//! checker, as the controller server resets its goal checker at each new
//! plan.
//!
//! This module makes a follow's settings from the navigator's parameters and
//! from what a goal gives, its tolerances at the last pose and its speed. It
//! holds what a navigation and a follow_path share of a follow: the distance
//! driven and the feedback of the path left, its distance measured along the
//! path as Nav2's navigators measure it ([`PathProgress`]). And it holds
//! [`PathFollow`], the follow of a caller's path: a follow_path, with no plan,
//! no retry and no recovery, which fails with `blocked` when its follow
//! fails.

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;
use navigation_core::controller::{ControlError, Lookahead, PurePursuitParams};
use navigation_core::controller_server::{Follow, FollowError, FollowParams, Followed};
use navigation_core::goal_checker::GoalCheckerParams;
use navigation_core::inflation::Inflation;
use navigation_core::path_handler::PruneError;
use navigation_core::path_progress::PathProgress;

use crate::config::FollowSettings;
use crate::drive::NavigationInputs;
use crate::failure::{Ended, FailureKind, NavigationFailure, NavigationKind};
use crate::planning::Path;

/// The measured speed (m/s) at or below which the time left is 0.
const SLOWEST_ESTIMATED_SPEED_M_S: f64 = 0.01;

/// The distance left (m) at or below which the time left is 0.
const NEAREST_ESTIMATED_DISTANCE_M: f64 = 0.1;

/// What a goal that follows a path reports of the path left.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathFeedback {
    pub distance_remaining_m: f64,
    pub angle_remaining_rad: f64,
    pub estimated_time_remaining_s: f64,
}

/// The feedback of a base at `pose` moving at `speed_m_s` toward `goal`, both
/// in the frame the goal runs in, `distance_remaining_m` from it: that
/// distance, the turn left to the goal's heading, and the time the distance
/// takes at the base's speed.
pub fn path_feedback(
    distance_remaining_m: f64,
    goal: PlanarPose,
    pose: PlanarPose,
    speed_m_s: f64,
) -> PathFeedback {
    let estimated_time_remaining_s = if speed_m_s <= SLOWEST_ESTIMATED_SPEED_M_S
        || distance_remaining_m <= NEAREST_ESTIMATED_DISTANCE_M
    {
        0.0
    } else {
        distance_remaining_m / speed_m_s
    };
    PathFeedback {
        distance_remaining_m,
        angle_remaining_rad: normalize_angle(goal.yaw() - pose.yaw()).abs(),
        estimated_time_remaining_s,
    }
}

/// How far (m) the base drove since a goal was accepted, by its odometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Driven {
    m: f64,
    last: PlanarPose,
}

impl Driven {
    /// Nothing driven yet, the robot frame at `start` in odom.
    pub fn starting_at(start: PlanarPose) -> Self {
        Self {
            m: 0.0,
            last: start,
        }
    }

    /// Adds the distance from where the robot frame stood to `in_odom`, where
    /// it now stands.
    pub fn extend_to(&mut self, in_odom: PlanarPose) {
        self.m += self.last.distance_to(in_odom);
        self.last = in_odom;
    }

    pub fn m(&self) -> f64 {
        self.m
    }
}

/// The end of a follow as its goal gives it: the tolerances at the last pose
/// and the controller's speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowRequest {
    pub position_tolerance_m: PositiveFinite,
    pub orientation_tolerance_rad: PositiveFinite,
    /// The controller's speed: the base's forward limit, at most the goal's
    /// max_speed_m_s.
    pub speed_m_s: PositiveFinite,
}

/// What a follow whose base or path left the grid of the floor tells its
/// caller, before what to send.
pub const LEFT_THE_GRID: &str = "the base or the path ahead of it left the grid of the floor";

/// What a follow_path whose path does not pass near the base is told to
/// send.
const STARTS_NEAR_THE_BASE: &str = "send a path that starts near the base, such as compute_path's \
     result from where the base stands";

/// Why a follow ends.
#[derive(Clone, Debug, PartialEq)]
pub enum FollowEnd {
    /// The follow failed: no progress, or no valid command at a failure
    /// tolerance of 0 or for longer than the tolerance.
    Failed(String),
    /// The path's pose nearest the base, or the base, lies off the grid of
    /// the floor.
    LeftGrid,
    /// The path or the base stands where the follow cannot place it.
    CannotGoOn(String),
}

impl From<FollowError> for FollowEnd {
    fn from(error: FollowError) -> Self {
        match error {
            FollowError::NoProgress(_)
            | FollowError::NoValidControl(_)
            | FollowError::PatienceExceeded { .. } => Self::Failed(error.to_string()),
            FollowError::Prune(PruneError::OffGrid)
            | FollowError::Controller(ControlError::BaseOffGrid) => Self::LeftGrid,
            FollowError::Prune(_) | FollowError::Controller(_) => {
                Self::CannotGoOn(error.to_string())
            }
        }
    }
}

/// The settings of a follow for `request`: the navigator's, with the
/// request's speed as the controller's and its tolerances as the goal
/// checker's.
fn follow_params(request: &FollowRequest, settings: &FollowSettings) -> FollowParams {
    let c = &settings.controller;
    let tolerance = |value: PositiveFinite| {
        NonNegativeFinite::parse(value.get()).expect("a goal's tolerance is a positive number")
    };
    FollowParams {
        controller: PurePursuitParams {
            max_linear_vel_m_s: request.speed_m_s,
            lookahead: Lookahead::VelocityScaled(c.lookahead),
            rotate_to_heading_angular_vel_rad_s: c.rotate_to_heading_angular_vel_rad_s,
            rotate_to_heading_min_angle_rad: c.rotate_to_heading_min_angle_rad,
            max_angular_accel_rad_s2: c.max_angular_accel_rad_s2,
            min_approach_linear_velocity_m_s: c.min_approach_linear_velocity_m_s,
            approach_velocity_scaling_dist_m: c.approach_velocity_scaling_dist_m,
            regulated_linear_scaling_min_radius_m: c.regulated_linear_scaling_min_radius_m,
            regulated_linear_scaling_min_speed_m_s: c.regulated_linear_scaling_min_speed_m_s,
            cost_scaling_dist_m: c.cost_scaling_dist_m,
            cost_scaling_gain: c.cost_scaling_gain,
            max_allowed_time_to_collision_up_to_carrot_s: c
                .max_allowed_time_to_collision_up_to_carrot_s,
            min_distance_to_obstacle_m: None,
            controller_frequency_hz: c.controller_frequency_hz,
        },
        path_handler: settings.path_handler,
        goal_checker: GoalCheckerParams {
            xy_goal_tolerance_m: tolerance(request.position_tolerance_m),
            xy_goal_tolerance_buffer_m: NonNegativeFinite::parse(0.0)
                .expect("0 is a number of at least 0"),
            yaw_goal_tolerance_rad: tolerance(request.orientation_tolerance_rad),
            path_length_tolerance_m: settings.path_length_tolerance_m,
        },
        progress_checker: settings.progress,
        failure_tolerance_s: settings.failure_tolerance_s,
    }
}

/// The follow of `path` for `request` from `now_ns`, on grids that
/// `inflation` inflated.
pub fn follow(
    path: Path,
    request: &FollowRequest,
    settings: &FollowSettings,
    inflation: &Inflation,
    now_ns: i64,
) -> Follow {
    Follow::new(
        path.into_poses(),
        follow_params(request, settings),
        inflation,
        now_ns,
    )
    .expect("a path holds a pose")
}

/// What one step of a follow of a caller's path gives.
#[derive(Clone, Debug, PartialEq)]
pub struct PathStep {
    /// The command of the step, before the stop; none once the follow ends.
    pub command: Option<PlanarTwist>,
    pub feedback: PathFeedback,
    pub ended: Option<Ended<NavigationKind>>,
}

/// A follow of a caller's path to its last pose: a follow_path.
pub struct PathFollow {
    follow: Follow,
    path: Path,
    goal: PlanarPose,
    driven: Driven,
    stepped: bool,
    /// The feedback's distance along the path.
    progress: PathProgress,
    /// How far (m) the path handler searches the path's pose nearest the
    /// base from the path's first pose.
    search_m: f64,
    pose_spacing_m: f64,
    /// The goal's own speed, which a speed zone's limit lowers.
    speed_m_s: PositiveFinite,
}

impl PathFollow {
    /// The follow of `path`, in the frame it runs in, for `request` from
    /// `now_ns`, on grids that `inflation` inflated, the robot frame at
    /// `start` in odom.
    pub fn new(
        path: Path,
        request: &FollowRequest,
        settings: &FollowSettings,
        inflation: &Inflation,
        start: PlanarPose,
        now_ns: i64,
    ) -> Self {
        let goal = *path.poses().last().expect("a path holds a pose");
        Self {
            follow: follow(path.clone(), request, settings, inflation, now_ns),
            path,
            goal,
            driven: Driven::starting_at(start),
            stepped: false,
            progress: PathProgress::new(settings.search_window_m),
            search_m: settings.path_handler.max_robot_pose_search_dist_m.get(),
            pose_spacing_m: settings.pose_spacing_m(),
            speed_m_s: request.speed_m_s,
        }
    }

    /// How far (m) the base drove since the follow was accepted.
    pub fn driven_m(&self) -> f64 {
        self.driven.m()
    }

    /// The step of `inputs`: the follow's command, or its end: completed at
    /// the path's last pose, failed with `blocked` when the follow fails, or
    /// failed with `attempt_failed` when the path or the base lies where the
    /// follow cannot go on.
    pub fn step(&mut self, inputs: &NavigationInputs) -> PathStep {
        let base = inputs.base;
        self.driven.extend_to(base.in_odom());
        let first = !std::mem::replace(&mut self.stepped, true);
        let speed_m_s = inputs.velocity.linear_x().hypot(inputs.velocity.linear_y());
        let distance_remaining_m = self
            .progress
            .distance_remaining(self.path.poses(), base.in_run())
            .expect("a path holds a pose");
        let feedback = path_feedback(distance_remaining_m, self.goal, base.in_run(), speed_m_s);
        self.follow
            .set_speed_limit(inputs.speed_limit(self.speed_m_s));
        let followed = self.follow.step(
            base.in_odom(),
            inputs.velocity,
            inputs.grid,
            inputs.now_ns,
            base.odom_from_run(),
        );
        let (command, ended) = match followed {
            Ok(Followed::Command(command)) => (Some(command), None),
            Ok(Followed::NoCommand) => (Some(PlanarTwist::ZERO), None),
            Ok(Followed::Reached) => (None, Some(Ended::Completed)),
            Err(error) => {
                let failure = self.failure(error, first);
                (None, Some(Ended::Failed(failure)))
            }
        };
        PathStep {
            command,
            feedback,
            ended,
        }
    }

    /// The failure of the goal for `error`, at the follow's `first` step or
    /// a later one.
    fn failure(&self, error: FollowError, first: bool) -> NavigationFailure {
        let failed =
            |kind: FailureKind, message: String| NavigationFailure::new(kind.into(), message);
        match error {
            FollowError::NoProgress(_) => failed(FailureKind::Blocked, self.no_progress(&error)),
            FollowError::NoValidControl(_) | FollowError::PatienceExceeded { .. } => {
                failed(FailureKind::Blocked, error.to_string())
            }
            FollowError::Prune(PruneError::OffGrid) if first => failed(
                FailureKind::AttemptFailed,
                format!(
                    "of the path's first {} m, the pose nearest the base lies outside the grid of \
                     the floor, which reaches that far from the base: {STARTS_NEAR_THE_BASE}",
                    self.search_m
                ),
            ),
            FollowError::Prune(PruneError::OffGrid)
            | FollowError::Controller(ControlError::BaseOffGrid) => failed(
                FailureKind::AttemptFailed,
                format!("{LEFT_THE_GRID}: {STARTS_NEAR_THE_BASE}"),
            ),
            FollowError::Prune(_) | FollowError::Controller(_) => {
                failed(FailureKind::AttemptFailed, error.to_string())
            }
        }
    }

    /// The message of a follow that made no progress: the follow's own, and
    /// where the gap it steered in, from the pose its path handler found
    /// nearest the base, is wider than the pose spacing, the two poses of that
    /// gap and what to send.
    fn no_progress(&self, error: &FollowError) -> String {
        match self.path.gap_after(self.follow.closest_index()) {
            Some((place, gap_m)) if gap_m > self.pose_spacing_m => format!(
                "{error}; the follow steered toward poses[{place}], which lies {gap_m} m from \
                 poses[{}], farther apart than the pose spacing of {} m: send a path with poses \
                 between them, or a path around what stops the base",
                place - 1,
                self.pose_spacing_m
            ),
            _ => error.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::planar_pose::PlanarPose;
    use control_core::twist::PlanarTwist;
    use navigation_core::grid::{CostGrid, FREE, GridGeometry};
    use navigation_core::progress_checker::NoProgress;

    use crate::base::tests::base;
    use crate::config::tests::config;
    use crate::drive::BasePose;
    use crate::recovery::tests::grid;

    fn request(speed_m_s: f64) -> FollowRequest {
        FollowRequest {
            position_tolerance_m: PositiveFinite::parse(0.1).unwrap(),
            orientation_tolerance_rad: PositiveFinite::parse(0.2).unwrap(),
            speed_m_s: PositiveFinite::parse(speed_m_s).unwrap(),
        }
    }

    /// A straight path along x from the origin to `to`, every 0.05 m.
    fn path(to: f64) -> Path {
        let poses = (0..=(to / 0.05).round() as usize)
            .map(|k| PlanarPose::new(0.05 * k as f64, 0.0, 0.0).unwrap())
            .collect();
        Path::new(poses).expect("a pose")
    }

    // A follow drives at the request's speed and no faster, and ends within
    // the request's tolerances of the path's last pose and nowhere outside
    // them.
    #[test]
    fn a_follow_takes_its_requests_speed_and_tolerances() {
        let free = grid(&[]);
        let settings = config().follow;
        let base = base(1.0);
        let inflation = &base.inflation;
        let command = |speed_m_s: f64| {
            let mut follow = follow(path(3.0), &request(speed_m_s), &settings, inflation, 0);
            let moving = PlanarTwist::new(speed_m_s, 0.0, 0.0).unwrap();
            match follow.step(PlanarPose::IDENTITY, moving, &free, 0, PlanarPose::IDENTITY) {
                Ok(Followed::Command(command)) => command.linear_x(),
                other => panic!("{other:?}"),
            }
        };
        assert_eq!(command(0.5), 0.5);
        assert_eq!(command(0.2), 0.2);
        let at = |x: f64, yaw: f64| {
            let mut follow = follow(path(1.0), &request(0.5), &settings, inflation, 0);
            follow.step(
                PlanarPose::new(x, 0.0, yaw).unwrap(),
                PlanarTwist::ZERO,
                &free,
                0,
                PlanarPose::IDENTITY,
            )
        };
        assert_eq!(at(0.95, 0.1), Ok(Followed::Reached));
        assert!(matches!(at(0.85, 0.1), Ok(Followed::Command(_))));
        assert!(matches!(at(0.95, 0.3), Ok(Followed::Command(_))));
    }

    // A follow that makes no progress or has no valid command has failed; one
    // whose plan or base lies off the grid has left the grid; one that the
    // follow cannot place ends in the library's words.
    #[test]
    fn a_follows_error_is_a_failure_or_an_end_for_another_cause() {
        let no_progress = FollowError::NoProgress(NoProgress {
            moved_m: 0.0,
            elapsed_s: 3.0,
            required_m: 0.05,
            allowance_s: 2.0,
        });
        let no_control = FollowError::NoValidControl(ControlError::NoValidControl);
        let patience = FollowError::PatienceExceeded {
            error: ControlError::NoValidControl,
            without_s: 0.35,
            tolerance_s: 0.3,
        };
        for failed in [no_progress, no_control, patience] {
            assert_eq!(
                FollowEnd::from(failed),
                FollowEnd::Failed(failed.to_string())
            );
        }
        let off_grid = FollowError::Prune(PruneError::OffGrid);
        let base_off_grid = FollowError::Controller(ControlError::BaseOffGrid);
        for left in [off_grid, base_off_grid] {
            assert_eq!(FollowEnd::from(left), FollowEnd::LeftGrid);
        }
        let not_finite = FollowError::Prune(PruneError::NotFinite {
            grid_from_plan: PlanarPose::IDENTITY,
        });
        let not_in_frame = FollowError::Controller(ControlError::PlanNotInBaseFrame);
        for ended in [not_finite, not_in_frame] {
            assert_eq!(
                FollowEnd::from(ended),
                FollowEnd::CannotGoOn(ended.to_string())
            );
        }
    }

    /// The step of `follow` at `now_ns` for a base at rest at `pose` on `grid`.
    fn step_at(
        follow: &mut PathFollow,
        now_ns: i64,
        pose: PlanarPose,
        grid: &CostGrid,
    ) -> PathStep {
        let footprint = base(1.0).padded_footprint;
        follow.step(&NavigationInputs {
            zones: None,
            now_ns,
            base: BasePose::in_odometry(pose),
            velocity: PlanarTwist::ZERO,
            grid,
            footprint: &footprint,
            read_since_clearing: true,
            plan: None,
        })
    }

    fn path_follow(path: Path) -> PathFollow {
        PathFollow::new(
            path,
            &request(0.5),
            &config().follow,
            &base(1.0).inflation,
            PlanarPose::IDENTITY,
            0,
        )
    }

    fn along_x(xs: &[f64]) -> Path {
        Path::new(
            xs.iter()
                .map(|&x| PlanarPose::new(x, 0.0, 0.0).unwrap())
                .collect(),
        )
        .expect("a pose")
    }

    /// A free grid of 4 m a side from x 10 m, y 10 m, which holds no pose of the paths here.
    fn elsewhere() -> CostGrid {
        let geometry =
            GridGeometry::new(80, 80, PositiveFinite::parse(0.05).unwrap(), [10.0, 10.0]).unwrap();
        CostGrid::filled(geometry, FREE)
    }

    /// When [`stalled`] steps the follow again: 50 ms past the progress
    /// checker's allowance.
    fn stalled_at_ns() -> i64 {
        (config().follow.progress.movement_time_allowance_s.get() * 1e9) as i64 + 50_000_000
    }

    /// The failure of a follow of `path` whose base stands at `at` from its
    /// first step until its progress time has passed.
    fn stalled(path: Path, at: PlanarPose) -> NavigationFailure {
        let free = grid(&[]);
        let mut follow = path_follow(path);
        let first = step_at(&mut follow, 0, at, &free);
        assert!(
            first.command.is_some() && first.ended.is_none(),
            "{first:?}"
        );
        let late = step_at(&mut follow, stalled_at_ns(), at, &free);
        match late.ended {
            Some(Ended::Failed(failure)) => failure,
            ended => panic!("{ended:?}"),
        }
    }

    // A follow_path whose path's nearest pose lies off the grid at its first
    // step is told that its path does not pass near the base; one that leaves
    // the grid after its first step is told so. Both fail with attempt_failed
    // and say to send a path that starts near the base.
    #[test]
    fn a_follow_path_that_leaves_the_grid_after_its_first_step_fails_attempt_failed() {
        let advice = "send a path that starts near the base, such as compute_path's result from \
                      where the base stands";
        let mut far = path_follow(along_x(&[0.0, 0.25, 0.5]));
        let ended = step_at(&mut far, 0, PlanarPose::IDENTITY, &elsewhere());
        assert_eq!(ended.command, None);
        assert_eq!(
            ended.ended,
            Some(Ended::Failed(NavigationFailure::new(
                FailureKind::AttemptFailed.into(),
                format!(
                    "of the path's first 2.5 m, the pose nearest the base lies outside the grid \
                     of the floor, which reaches that far from the base: {advice}"
                )
            )))
        );
        let mut leaving = path_follow(along_x(&[0.0, 0.25, 0.5]));
        let first = step_at(&mut leaving, 0, PlanarPose::IDENTITY, &grid(&[]));
        assert!(
            first.command.is_some() && first.ended.is_none(),
            "{first:?}"
        );
        let ended = step_at(&mut leaving, 50_000_000, PlanarPose::IDENTITY, &elsewhere());
        assert_eq!(
            ended.ended,
            Some(Ended::Failed(NavigationFailure::new(
                FailureKind::AttemptFailed.into(),
                format!("the base or the path ahead of it left the grid of the floor: {advice}")
            )))
        );
    }

    // A path or a base that the follow cannot place fails the goal with
    // attempt_failed in the follow's own words, at its first step and after.
    #[test]
    fn a_follow_path_that_cannot_place_its_path_fails_attempt_failed_in_the_follows_words() {
        let follow = path_follow(along_x(&[0.0, 0.5]));
        let not_finite = FollowError::Prune(PruneError::NotFinite {
            grid_from_plan: PlanarPose::IDENTITY,
        });
        let not_in_frame = FollowError::Controller(ControlError::PlanNotInBaseFrame);
        for error in [not_finite, not_in_frame] {
            for first in [true, false] {
                assert_eq!(
                    follow.failure(error, first),
                    NavigationFailure::new(FailureKind::AttemptFailed.into(), error.to_string()),
                    "{error:?} at the first step: {first}"
                );
            }
        }
    }

    // A base that makes no progress while its follow steers in a gap wider
    // than the pose spacing fails the goal with blocked, in the follow's own
    // words and then the gap's: its two poses, their distance and the
    // spacing.
    #[test]
    fn a_follow_path_that_makes_no_progress_in_a_wide_gap_names_the_gap() {
        let failure = stalled(along_x(&[0.0, 1.5]), PlanarPose::IDENTITY);
        assert_eq!(failure.kind, NavigationKind::Goal(FailureKind::Blocked));
        let (own, gap) = failure
            .message
            .split_once("; ")
            .expect("the follow's words, then the gap's");
        let elapsed_s = stalled_at_ns() as f64 / 1e9;
        assert!(
            own.starts_with(&format!("the base moved 0 m in {elapsed_s} s")),
            "{own}"
        );
        assert_eq!(
            gap,
            "the follow steered toward poses[1], which lies 1.5 m from poses[0], farther apart \
             than the pose spacing of 0.3 m: send a path with poses between them, or a path \
             around what stops the base"
        );
    }

    // A base that makes no progress while its follow steers in a gap within
    // the pose spacing fails the goal with blocked in the follow's own words
    // alone: with a wide gap behind the base, and in a gap equal to the
    // spacing, where a gap one float wider is named.
    #[test]
    fn a_follow_path_that_makes_no_progress_in_a_gap_within_the_spacing_gives_the_follows_message()
    {
        let past_the_wide_gap = PlanarPose::new(1.6, 0.0, 0.0).unwrap();
        let behind = stalled(along_x(&[0.0, 1.5, 1.75, 2.0]), past_the_wide_gap);
        assert_eq!(behind.kind, NavigationKind::Goal(FailureKind::Blocked));
        assert!(!behind.message.contains("; "), "{}", behind.message);
        let spacing = config().follow.pose_spacing_m();
        let at_the_spacing = stalled(along_x(&[0.0, spacing]), PlanarPose::IDENTITY);
        assert!(
            !at_the_spacing.message.contains("; "),
            "{}",
            at_the_spacing.message
        );
        let above = stalled(along_x(&[0.0, spacing.next_up()]), PlanarPose::IDENTITY);
        assert!(
            above
                .message
                .contains("; the follow steered toward poses[1]"),
            "{}",
            above.message
        );
    }

    // A follow_path of one pose reads no distance left wherever the base
    // stands, as Nav2's controller server gives a path of under two poses no
    // tracking feedback, its remaining_path_length 0 (nav2_controller
    // src/controller_server.cpp:798 and :812-843).
    #[test]
    fn a_follow_path_of_one_pose_reads_no_distance_left() {
        let free = grid(&[]);
        let mut follow = path_follow(along_x(&[0.5]));
        let stepped = step_at(&mut follow, 0, PlanarPose::IDENTITY, &free);
        assert_eq!(stepped.feedback.distance_remaining_m, 0.0);
    }
}
