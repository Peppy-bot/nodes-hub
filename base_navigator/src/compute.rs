//! base_navigation's compute_path: a request is checked in the contract's
//! order up to the check of drive_states and the sensors
//! ([`Admission::compute_path`]), refused with the kind of the earliest check
//! it fails, or accepted and planned on a task of its own, beside the goal in
//! flight and beside other requests. The plan runs through the node's
//! [`Planner`], from the request's start, or with none from where the base
//! stood at the drive_states of the acceptance, through the request's poses,
//! on a copy of what the grid of the floor holds on the square centered on the
//! base there. It moves nothing, and it changes neither the goal in flight nor
//! the grid.
//!
//! Before it answers, a request fails with `resource_unavailable` when the
//! base's odometry started over, and one in map with `not_localized` when the
//! base stopped being localized or the loaded map changed. A cancel ends it
//! cancelled, with a path of no pose.

use std::sync::{Arc, Mutex};

use control_core::planar_pose::PlanarPose;
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::base_navigation::compute_path;
use peppygen::{NodeRunner, Result};
use tracing::error;

use crate::admission::{Admission, ComputeGoal, PoseName, PoseNames, Shared};
use crate::clock;
use crate::control::{self, RunPlacement, position_and_orientation};
use crate::failure::{FailureKind, NavigationFailure, NavigationKind, of_navigation};
use crate::grid::waits_for_describe_base;
use crate::planning::{Outcome, Planned, Planner, Sent, refusal_message};

/// Expose compute_path: check each request with the admission, and plan an
/// accepted one on a task of its own.
pub async fn run_compute_path(
    runner: Arc<NodeRunner>,
    admission: Admission,
    planner: Planner,
) -> Result<()> {
    let mut handle = compute_path::ActionHandle::expose(&runner).await?;
    loop {
        // The admitted request passes out of the decider, which the
        // generated handle calls once per request.
        let admitted = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|request| {
                Ok(match admission.compute_path(&request.data) {
                    Ok(goal) => {
                        *lock_ignoring_poison(&admitted) = Some(goal);
                        compute_path::GoalDecision::accept()
                    }
                    Err(refusal) => {
                        let (kind, message) = refusal.for_member(compute_path::FailureKind::parse);
                        compute_path::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let goal = lock_ignoring_poison(&admitted)
            .take()
            .expect("the decider keeps the request it accepts");
        tokio::spawn(answer(ctx, goal, admission.shared.clone(), planner.clone()));
    }
}

/// What a compute_path answers: its path, or its failure.
#[derive(Debug, PartialEq)]
enum Ending {
    Path {
        poses: Vec<PlanarPose>,
        length_m: f64,
    },
    Failed(NavigationFailure),
}

fn failed(kind: impl Into<NavigationKind>, message: impl Into<String>) -> Ending {
    Ending::Failed(NavigationFailure::new(kind.into(), message))
}

/// The ending of a request whose plan found `planned`: the path, or the
/// failure in the caller's words, the plan's first leg starting at the pose
/// `start` names, or with none at the base, in `frame`, where the grid of the
/// floor reaches `half_side_m` from the base.
fn ending(planned: Planned, start: Option<PoseName>, frame: &str, half_side_m: f64) -> Ending {
    let refusal = match planned {
        Planned::Path(path) => {
            let length_m = path.length();
            return Ending::Path {
                poses: path.into_poses(),
                length_m,
            };
        }
        Planned::CouldNotRun(cause) => {
            return failed(FailureKind::AttemptFailed, cause.message(Sent::Request));
        }
        Planned::Refused(refusal) => refusal,
    };
    let message = refusal_message(
        &refusal,
        PoseNames::Poses,
        start,
        Sent::Request,
        frame,
        half_side_m,
    );
    failed(refusal.kind(), message)
}

/// The ending of `goal`, planned by `planner`: its plan's, unless the base's
/// odometry started over or, for a request in map, the map no longer places
/// the base, before the plan finished.
async fn planned_ending(goal: &ComputeGoal, shared: &Shared, planner: &Planner) -> Ending {
    let at = &goal.at.state;
    let placement = match control::placement(
        shared,
        &goal.frame,
        at.odometry_start,
        clock::now_ns(&shared.clock),
    ) {
        Ok(placement) => placement,
        Err(not_localized) => return Ending::Failed(not_localized),
    };
    let base_in_run = match placement.base_pose(at.pose) {
        Ok(base) => base.in_run(),
        Err(failure) => return Ending::Failed(of_navigation(failure)),
    };
    let (start, start_name) = goal
        .start
        .map_or((base_in_run, None), |start| (start, Some(PoseName::Start)));
    let seen = {
        let mut slot = lock_ignoring_poison(&shared.grid);
        let Some(grid) = slot.grid_mut() else {
            return failed(
                FailureKind::ResourceUnavailable,
                waits_for_describe_base(Sent::Request),
            );
        };
        match grid.seen_around([at.pose.x(), at.pose.y()]) {
            Ok(seen) => seen,
            Err(e) => {
                return failed(
                    FailureKind::AttemptFailed,
                    format!("the grid of the floor: {e}"),
                );
            }
        }
    };
    let in_map = match placement {
        RunPlacement::Odometry => None,
        RunPlacement::Map { run, placed } => Some((run.clone(), placed)),
    };
    let inflation = goal.base.inflation.clone();
    let grid = move || match in_map {
        None => RunPlacement::Odometry.plan_grid(&seen, &inflation),
        Some((run, placed)) => RunPlacement::Map { run: &run, placed }.plan_grid(&seen, &inflation),
    };
    let Outcome { planned, .. } = planner
        .start(
            grid,
            goal.base.padded_footprint.clone(),
            start,
            goal.goals.clone(),
            0,
            shared.config.planner,
        )
        .await
        .unwrap_or_else(|_| Outcome::lost());
    let newest = lock_ignoring_poison(&shared.link)
        .newest()
        .expect("a request is admitted once drive_states arrived");
    if newest.state.odometry_start != at.odometry_start {
        return failed(
            FailureKind::ResourceUnavailable,
            "the base's odometry started over: send the request again",
        );
    }
    let still_placed = control::placement(
        shared,
        &goal.frame,
        at.odometry_start,
        clock::now_ns(&shared.clock),
    );
    if let Err(not_localized) = still_placed {
        return Ending::Failed(not_localized);
    }
    ending(
        planned,
        start_name,
        goal.frame.name(),
        shared.config.grid.half_side_m(),
    )
}

/// Plan `goal` and answer it on `ctx`: its path, its failure, or, on a cancel,
/// a path of no pose.
async fn answer(
    ctx: compute_path::GoalContext,
    goal: ComputeGoal,
    shared: Shared,
    planner: Planner,
) {
    let frame = goal.frame.name().to_owned();
    let timestamp = goal.at.state.timestamp;
    let ending = tokio::select! {
        biased;
        () = ctx.cancel_signal() => None,
        ending = planned_ending(&goal, &shared, &planner) => Some(ending),
    };
    let answered = match ending {
        None => {
            let reason = ctx
                .cancel_cause()
                .map(|cause| cause.reason().to_string())
                .unwrap_or_default();
            ctx.complete_cancelled(reason, frame, timestamp, Vec::new(), 0.0)
                .await
        }
        Some(Ending::Path { poses, length_m }) => {
            let poses = poses
                .into_iter()
                .map(|pose| {
                    let (position, orientation) = position_and_orientation(pose);
                    compute_path::ComputePathResultPosesItem {
                        position,
                        orientation,
                    }
                })
                .collect();
            ctx.complete(frame, timestamp, poses, length_m).await
        }
        Some(Ending::Failed(failure)) => ctx.fail(failure.kind.into(), failure.message).await,
    };
    if let Err(e) = answered {
        error!("compute_path's answer: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::positive_finite::PositiveFinite;
    use navigation_core::grid::{Cell, GridGeometry};
    use navigation_core::planner::PlanError;

    use crate::planning::{NoPlan, Path, Refusal};

    fn pose(x: f64, y: f64) -> PlanarPose {
        PlanarPose::new(x, y, 0.0).unwrap()
    }

    fn cell() -> Cell {
        GridGeometry::new(8, 8, PositiveFinite::parse(1.0).unwrap(), [0.0; 2])
            .unwrap()
            .cell_of([0.5, 0.5])
            .unwrap()
    }

    fn refused(error: PlanError, leg: usize) -> Planned {
        Planned::Refused(Refusal {
            error,
            leg,
            place: leg,
            from: pose(0.0, 0.0),
            to: pose(1.5, 2.0),
        })
    }

    fn kind_and_message(ending: Ending) -> (NavigationKind, String) {
        match ending {
            Ending::Failed(failure) => (failure.kind, failure.message),
            path => panic!("{path:?}"),
        }
    }

    // A path answers the request with its poses and its length.
    #[test]
    fn a_path_ends_a_compute_path_with_its_poses_and_its_length() {
        let poses = vec![pose(0.0, 0.0), pose(1.0, 0.0), pose(1.0, 0.5)];
        let path = Path::new(poses.clone()).expect("three poses");
        assert_eq!(
            ending(Planned::Path(path), None, "odom", 2.5),
            Ending::Path {
                poses,
                length_m: 1.5
            }
        );
    }

    // Each refusal of the planner fails the request with its kind, in words
    // that name the pose and say what to send in a request.
    #[test]
    fn each_refusal_of_a_plan_ends_a_compute_path_with_its_kind_naming_the_pose() {
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::StartOccupied(cell()), 0),
            Some(PoseName::Start),
            "odom",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::StartInCollision);
        assert!(
            message.starts_with("start, at x 0 m, y 0 m in odom"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::StartOccupied(cell()), 0),
            None,
            "map",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::StartInCollision);
        assert!(
            message.ends_with("then send the request again"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::GoalOccupied(cell()), 1),
            None,
            "map",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::Unreachable);
        assert!(
            message.starts_with("poses[1], at x 1.5 m, y 2 m in map"),
            "{message}"
        );
        let (kind, message) =
            kind_and_message(ending(refused(PlanError::NoPath, 1), None, "odom", 2.5));
        assert_eq!(kind, NavigationKind::NoPath);
        assert!(
            message.starts_with("no path joins poses[0] to poses[1]"),
            "{message}"
        );
        let (kind, message) = kind_and_message(ending(
            refused(PlanError::GoalOffGrid([1.5, 2.0]), 0),
            None,
            "odom",
            2.5,
        ));
        assert_eq!(kind, NavigationKind::Goal(FailureKind::AttemptFailed));
        assert!(
            message.ends_with("send poses within that reach of the base, or send them in map"),
            "{message}"
        );
    }

    // A plan that could not run fails the request with attempt_failed, in the
    // words of its cause: the grid's, or the lost task's.
    #[test]
    fn each_plan_that_cannot_run_ends_a_compute_path_attempt_failed_in_its_cause_words() {
        let cause = "the grid of the floor waits for describe_base".to_string();
        let not_built = Planned::CouldNotRun(NoPlan::Grid(cause.clone()));
        assert_eq!(
            kind_and_message(ending(not_built, None, "odom", 2.5)),
            (NavigationKind::Goal(FailureKind::AttemptFailed), cause)
        );
        let lost = "the planner's task ended with no plan: send the request again".to_string();
        assert_eq!(
            kind_and_message(ending(Outcome::lost().planned, None, "odom", 2.5)),
            (NavigationKind::Goal(FailureKind::AttemptFailed), lost)
        );
    }
}
