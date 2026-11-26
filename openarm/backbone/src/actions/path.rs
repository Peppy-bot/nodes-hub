//! The `execute_joint_path` handler of limb_motion, over arm_control_core's
//! joint path admission ([`arm_control_core::actions::path`]): it gives the
//! admission its generated goal's fields, answers the admission's refusal in
//! its member's failure kinds, and runs each accepted goal on its own task
//! ([`run_path`]), ending the goal from how its path ends.

use std::sync::{Arc, Mutex};

use arm_control_core::actions::path::{
    PathArmFields, PathArmResult, PathEnd, PathGoalFields, admit_arms, cancelled_path_result,
    execute_joint_path_goal, path_cancel_reason, path_result, run_path,
};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::failure::{Failure, FailureKind};
use arm_control_core::liveness::SharedReadiness;
use arm_control_core::robot::ARMS;
use arm_control_core::streams::LeaderActivity;
use control_core::move_slot::MoveSlot;
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::limb_motion::execute_joint_path::{
    self, ExecuteJointPathResultArmsItem,
};
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use srs_model::{ARM_DOF, Limit};
use tokio::sync::mpsc;
use tracing::error;

/// The fields of an `execute_joint_path` goal, as the admission takes them.
fn path_goal_fields(d: &execute_joint_path::GoalRequestData) -> PathGoalFields<'_> {
    PathGoalFields {
        arms: d
            .arms
            .iter()
            .map(|arm| PathArmFields {
                arm_name: &arm.arm_name,
                waypoints: arm
                    .waypoints
                    .iter()
                    .map(|waypoint| waypoint.joint_positions)
                    .collect(),
                expected_start_joint_positions: arm.expected_start_joint_positions.clone(),
                settle_tolerances_rad: arm.settle_tolerances_rad,
            })
            .collect(),
        duration_s: d.duration_s,
        settle_timeout_s: d.settle_timeout_s,
        contact_gap_m: d.contact_gap_m,
    }
}

/// The arms of a result, field for field.
fn result_arms(arms: Vec<PathArmResult>) -> Vec<ExecuteJointPathResultArmsItem> {
    arms.into_iter()
        .map(|arm| ExecuteJointPathResultArmsItem {
            arm_name: arm.arm_name,
            final_joint_positions: arm.final_joint_positions,
            ended_on_contact: arm.ended_on_contact,
        })
        .collect()
}

/// Expose `execute_joint_path`: parse each goal and claim its arms, and run
/// each accepted goal on its own task ([`run_path`]), so a goal on arms
/// another goal moves is refused while that goal runs, and goals on
/// different arms run side by side.
pub async fn run_execute_joint_path(
    runner: Arc<NodeRunner>,
    move_slots: PerArm<MoveSlot, ARMS>,
    readiness: PerArm<SharedReadiness, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
    limits: PerArm<[Limit; ARM_DOF], ARMS>,
    requests: mpsc::Sender<CoordinatorRequest>,
) -> Result<()> {
    let mut handle = execute_joint_path::ActionHandle::expose(&runner).await?;
    loop {
        let accepted_goal = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|req| {
                let admitted = execute_joint_path_goal(&path_goal_fields(&req.data), &limits)
                    .map_err(|reason| Failure::new(FailureKind::Rejected, reason))
                    .and_then(|goal| {
                        let claims =
                            admit_arms(&goal.path.arms, &readiness, &activity, &move_slots)?;
                        Ok((goal, claims))
                    });
                Ok(match admitted {
                    Ok(goal) => {
                        *lock_ignoring_poison(&accepted_goal) = Some(goal);
                        execute_joint_path::GoalDecision::accept()
                    }
                    Err(f) => {
                        let (kind, message) = f.for_member(execute_joint_path::FailureKind::parse);
                        execute_joint_path::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let (goal, claims) = lock_ignoring_poison(&accepted_goal)
            .take()
            .expect("the decider keeps the goal it accepts");
        let requests = requests.clone();
        tokio::spawn(async move {
            let ending = run_path(&requests, goal, claims, ctx.cancel_signal(), || {
                ctx.cancel_cause().map(|cause| cause.reason().to_string())
            })
            .await;
            let ended = match ending {
                PathEnd::Failed(failure) => {
                    let (kind, message) =
                        failure.for_member(execute_joint_path::FailureKind::parse);
                    ctx.fail(kind, message).await
                }
                PathEnd::Completed(reports) => {
                    let (arms, action_time) = path_result(&reports);
                    ctx.complete(result_arms(arms), action_time).await
                }
                PathEnd::Cancelled(reason, reports) => {
                    let (arms, action_time) = cancelled_path_result(&reports);
                    let reason = path_cancel_reason(reason, &reports);
                    ctx.complete_cancelled(reason, result_arms(arms), action_time)
                        .await
                }
            };
            if let Err(e) = ended {
                error!("execute_joint_path: end: {e}");
            }
        });
    }
}
