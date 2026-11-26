//! The postures contract's handlers (move_to_ready, move_to_home), over
//! arm_control_core's posture moves ([`arm_control_core::actions::postures`]):
//! each admits its goal there, runs it there with its generated context
//! ([`PostureContext`]), and ends it, a goal that completes or ends cancelled
//! with the grasp pose of each arm the coordinator measures then.

use std::future::Future;
use std::sync::{Arc, Mutex};

use arm_control_core::actions::postures::{
    ArmPoses, Limbs, PostureContext, PostureEnd, admit_posture, measured_arm_poses, run_posture,
};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::gripper_move::GripperGoal;
use arm_control_core::liveness::SharedReadiness;
use arm_control_core::planner::Goal;
use arm_control_core::robot::ARMS;
use control_core::move_seconds::MoveSeconds;
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use srs_model::JointVec;
use tokio::sync::mpsc;
use tracing::error;

use crate::clock::now_ns;
use crate::generated::Generated;

/// Expand one posture action's run loop: expose it, admit each goal
/// ([`admit_posture`]), run it ([`run_posture`]) and end it: a goal that
/// completes or ends cancelled gives the grasp poses that the coordinator
/// measures then, in `robot_frame`, as `$grasp_point`, the action's item of
/// its grasp points. `posture` is each arm's posture the action moves it to.
/// `arms_readiness` tells whether the arms can take a move.
/// `grippers` are the grippers that the action closes
/// ahead of the arms, or `None` for an action that sends them no command.
/// One goal at a time; a goal arriving mid-move waits unread until this one
/// ends, then claims the freed limbs. Written once here because the two
/// generated action modules carry distinct types with an identical surface.
macro_rules! posture_runner {
    ($fn_name:ident, $action:ident, $grasp_point:ident, $name:literal) => {
        impl PostureContext for Generated<&$action::GoalContext> {
            fn cancel_signal(&self) -> impl Future<Output = ()> {
                $action::GoalContext::cancel_signal(self.0)
            }

            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }
        }

        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            arms: Limbs<Goal>,
            posture: PerArm<JointVec, ARMS>,
            arms_readiness: PerArm<SharedReadiness, ARMS>,
            grippers: Option<Limbs<GripperGoal>>,
            requests: mpsc::Sender<CoordinatorRequest>,
            robot_frame: &'static str,
        ) -> Result<()> {
            let grasp_points = |poses: &ArmPoses| -> Vec<$action::$grasp_point> {
                poses
                    .grasp_points
                    .iter()
                    .map(|&(position, orientation)| $action::$grasp_point {
                        position,
                        orientation,
                    })
                    .collect()
            };
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                let accepted_claims = Mutex::new(None);
                let accepted = handle
                    .handle_goal_next_request(|req| {
                        let admitted = admit_posture(
                            req.data.duration_s,
                            &arms,
                            &arms_readiness,
                            grippers.as_ref(),
                        );
                        Ok(match admitted {
                            Ok(claims) => {
                                *lock_ignoring_poison(&accepted_claims) = Some(claims);
                                $action::GoalDecision::accept()
                            }
                            Err(f) => {
                                let (kind, message) = f.for_member($action::FailureKind::parse);
                                $action::GoalDecision::refuse(kind, message)
                            }
                        })
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let claims = lock_ignoring_poison(&accepted_claims)
                    .take()
                    .expect("the decider keeps the claims of the goal it accepts");
                let duration = MoveSeconds::from_wire("duration_s", ctx.request().data.duration_s)
                    .expect("validated on accept")
                    .duration();

                let end =
                    run_posture($name, &Generated(&ctx), &arms, claims, &posture, duration).await;
                let ended = match end {
                    PostureEnd::Failed(failure) => {
                        let (kind, message) = failure.for_member($action::FailureKind::parse);
                        ctx.fail(kind, message).await
                    }
                    PostureEnd::Completed => {
                        match measured_arm_poses(&requests, $name, now_ns).await {
                            Ok(poses) => {
                                let points = grasp_points(&poses);
                                ctx.complete(
                                    robot_frame.to_owned(),
                                    poses.timestamp,
                                    poses.arm_names,
                                    points,
                                )
                                .await
                            }
                            Err(failure) => {
                                let (kind, message) =
                                    failure.for_member($action::FailureKind::parse);
                                ctx.fail(kind, message).await
                            }
                        }
                    }
                    PostureEnd::Cancelled(reason) => {
                        match measured_arm_poses(&requests, $name, now_ns).await {
                            Ok(poses) => {
                                let points = grasp_points(&poses);
                                ctx.complete_cancelled(
                                    reason,
                                    robot_frame.to_owned(),
                                    poses.timestamp,
                                    poses.arm_names,
                                    points,
                                )
                                .await
                            }
                            Err(failure) => {
                                let (kind, message) =
                                    failure.for_member($action::FailureKind::parse);
                                ctx.fail(kind, message).await
                            }
                        }
                    }
                };
                if let Err(e) = ended {
                    error!("{}: end: {e}", $name);
                }
            }
        }
    };
}

posture_runner!(
    run_move_to_ready,
    move_to_ready,
    MoveToReadyResultGraspPointsItem,
    "move_to_ready"
);
posture_runner!(
    run_move_to_home,
    move_to_home,
    MoveToHomeResultGraspPointsItem,
    "move_to_home"
);
