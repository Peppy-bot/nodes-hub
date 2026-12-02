//! The `move_arm_joints` and `move_arm` handlers the backbone exposes to the
//! commander, and the `check_arm_move` service, over arm_control_core's arm
//! move admission ([`arm_control_core::actions::arm`]): each gives the
//! admission its generated request's fields, answers the admission's
//! refusal in its member's failure kinds, and hands an admitted goal to its
//! arm's planner with its generated context, which the planner ends
//! ([`MoveArmJointsContext`], [`MoveArmContext`]).

use std::sync::{Arc, Mutex};

use arm_control_core::actions::arm::{
    JointMoveFields, MoveArmFields, MoveArmGoal, TargetFields, arm_move_fields, joint_move_request,
    move_arm_goal, placed_request,
};
use arm_control_core::actions::{
    ARM_WORDS, COORDINATOR, COORDINATOR_REPLY_TIMEOUT, admit_limb, check_limb_free,
};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::failure::{Failure, FailureKind, PathFailure, TargetFailure};
use arm_control_core::liveness::SharedReadiness;
use arm_control_core::planner::{
    FinalPose, Goal, GoalEnd, JointReply, MoveArmContext, MoveArmJointsContext, PlanCheck,
};
use arm_control_core::robot::ARMS;
use arm_control_core::streams::LeaderActivity;
use control_core::asking::ask_loop;
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::Placer;
use control_core::serving;
use control_core::sync::{lock_ignoring_poison, wait_for};
use peppygen::exposed_actions::limb_motion::{move_arm, move_arm_joints};
use peppygen::exposed_services::limb_motion::check_arm_move;
use peppygen::{NodeRunner, Result};
use peppylib::runtime::CancellationToken;
use robot_description::PerArm;
use srs_model::{ARM_DOF, JointVec, Limit};
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::generated::{Generated, goal_end};

/// The fields of a `move_arm_joints` goal, as the admission takes them.
fn joint_move_fields(d: &move_arm_joints::GoalRequestData) -> JointMoveFields<'_> {
    JointMoveFields {
        arm_name: &d.arm_name,
        joint_positions: d.joint_positions,
        duration_s: d.duration_s,
        settle_tolerances_rad: d.settle_tolerances_rad,
        settle_timeout_s: d.settle_timeout_s,
        contact_gap_m: d.contact_gap_m,
    }
}

/// The fields of a `move_arm` goal, as the admission takes them: its target
/// in its frame, the robot frame of `placer` for a target that names none.
fn move_arm_fields<'a>(placer: &'a Placer, d: &'a move_arm::GoalRequestData) -> MoveArmFields<'a> {
    MoveArmFields {
        arm_name: &d.arm_name,
        target: TargetFields {
            frame: placer.frame_of(d.target.frame.as_deref()),
            timestamp: d.target.timestamp,
            position: d.target.position,
            orientation: d.target.orientation,
        },
        duration_s: d.duration_s,
        settle_position_tolerance_m: d.settle_position_tolerance_m,
        settle_orientation_tolerance_rad: d.settle_orientation_tolerance_rad,
        settle_timeout_s: d.settle_timeout_s,
        contact_gap_m: d.contact_gap_m,
    }
}

impl MoveArmJointsContext for Generated<move_arm_joints::GoalContext> {
    fn cancel_reason(&self) -> Option<String> {
        self.0
            .cancel_cause()
            .map(|cause| cause.reason().to_string())
    }

    fn complete(
        &self,
        final_joint_positions: JointVec,
        ended_on_contact: bool,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(
            self.0
                .complete(final_joint_positions, ended_on_contact, action_time_s),
        )
    }

    fn complete_cancelled(
        &self,
        reason: String,
        final_joint_positions: JointVec,
        ended_on_contact: bool,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(self.0.complete_cancelled(
            reason,
            final_joint_positions,
            ended_on_contact,
            action_time_s,
        ))
    }

    fn fail(&self, failure: Failure) -> GoalEnd<'_> {
        let (kind, message) = failure.for_member(move_arm_joints::FailureKind::parse);
        goal_end(self.0.fail(kind, message))
    }
}

/// A result's final pose, field for field.
fn final_pose_of(pose: FinalPose) -> move_arm::MoveArmResultFinalPose {
    move_arm::MoveArmResultFinalPose {
        frame: pose.frame,
        timestamp: pose.timestamp,
        position: pose.position,
        orientation: pose.orientation,
    }
}

impl MoveArmContext for Generated<move_arm::GoalContext> {
    fn cancel_reason(&self) -> Option<String> {
        self.0
            .cancel_cause()
            .map(|cause| cause.reason().to_string())
    }

    fn complete(
        &self,
        final_pose: FinalPose,
        ended_on_contact: bool,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(
            self.0
                .complete(final_pose_of(final_pose), ended_on_contact, action_time_s),
        )
    }

    fn complete_cancelled(
        &self,
        reason: String,
        final_pose: FinalPose,
        ended_on_contact: bool,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(self.0.complete_cancelled(
            reason,
            final_pose_of(final_pose),
            ended_on_contact,
            action_time_s,
        ))
    }

    fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
        let (kind, message) = failure.for_member(move_arm::FailureKind::parse);
        goal_end(self.0.fail(kind, message))
    }
}

/// Expose `move_arm_joints`: validate + claim, then hand the goal to the arm's
/// planner with the release of its claim. The planner releases the move slot
/// when the move ends.
pub async fn run_move_arm_joints(
    runner: Arc<NodeRunner>,
    goal_txs: PerArm<mpsc::Sender<Goal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    readiness: PerArm<SharedReadiness, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
    limits: PerArm<[Limit; ARM_DOF], ARMS>,
) -> Result<()> {
    let mut handle = move_arm_joints::ActionHandle::expose(&runner).await?;
    loop {
        let accepted_goal = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|req| {
                let admitted = joint_move_request(&joint_move_fields(&req.data), &limits)
                    .map_err(|reason| Failure::new(FailureKind::Rejected, reason))
                    .and_then(|request| {
                        let arm = request.arm;
                        let move_slot = admit_limb(
                            &readiness[arm],
                            &activity[arm],
                            &move_slots[arm],
                            &ARM_WORDS,
                        )?;
                        Ok((request, move_slot))
                    });
                Ok(match admitted {
                    Ok(goal) => {
                        *lock_ignoring_poison(&accepted_goal) = Some(goal);
                        move_arm_joints::GoalDecision::accept()
                    }
                    Err(f) => {
                        let (kind, message) = f.for_member(move_arm_joints::FailureKind::parse);
                        move_arm_joints::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let (request, move_slot) = lock_ignoring_poison(&accepted_goal)
            .take()
            .expect("the decider keeps the goal it accepts");
        let goal = Goal::Joint {
            target: request.target,
            duration: request.duration,
            reply: JointReply::MoveArmJoints {
                ctx: Box::new(Generated(ctx)),
                settle: request.settle,
                contact: request.contact,
            },
            move_slot,
        };
        if goal_txs[request.arm].send(goal).await.is_err() {
            error!("move_arm_joints: coordinator channel closed");
            return Ok(());
        }
    }
}

/// Expose `move_arm` (Cartesian): validate, place its target + claim, then
/// hand the goal to the arm's planner, which plans IK along the path and runs
/// it governed. The goal carries its target as the decider placed it, the
/// tree placing a target once, when the backbone accepts its goal, and the
/// release of its claim.
pub async fn run_move_arm(
    runner: Arc<NodeRunner>,
    placer: Arc<Placer>,
    goal_txs: PerArm<mpsc::Sender<Goal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    readiness: PerArm<SharedReadiness, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) -> Result<()> {
    let mut handle = move_arm::ActionHandle::expose(&runner).await?;
    loop {
        let accepted_goal = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|req| {
                let admitted = move_arm_goal(&placer, move_arm_fields(&placer, &req.data))
                    .and_then(|goal| {
                        let arm = goal.request.arm;
                        let move_slot = admit_limb(
                            &readiness[arm],
                            &activity[arm],
                            &move_slots[arm],
                            &ARM_WORDS,
                        )?;
                        Ok((goal, move_slot))
                    });
                Ok(match admitted {
                    Ok(goal) => {
                        *lock_ignoring_poison(&accepted_goal) = Some(goal);
                        move_arm::GoalDecision::accept()
                    }
                    Err(f) => {
                        let (kind, message) = f.for_member(move_arm::FailureKind::parse);
                        move_arm::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let (
            MoveArmGoal {
                request,
                settle,
                contact,
            },
            move_slot,
        ) = lock_ignoring_poison(&accepted_goal)
            .take()
            .expect("the decider keeps the goal it accepts");
        let goal = Goal::Cartesian {
            request,
            settle,
            contact,
            ctx: Box::new(Generated(ctx)),
            move_slot,
        };
        if goal_txs[request.arm].send(goal).await.is_err() {
            error!("move_arm: coordinator channel closed");
            return Ok(());
        }
    }
}

/// Expose `check_arm_move`: validate its fields as `move_arm` does,
/// give an error reply where `move_arm` refuses (a value it does not take,
/// no fresh follower state, a streaming leader, the arm busy with a move or
/// held by a goal of lift_motion), then ask the coordinator, which asks the
/// arm's planner for a plan from the held setpoint and moves nothing. The
/// answer is whether a plan exists: the time the move would take, or the
/// words of the `move_arm` failure. A coordinator that does not answer gives
/// `attempt_failed`. Serves until `token` cancels.
pub async fn run_check_arm_move(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    placer: Arc<Placer>,
    requests: mpsc::Sender<CoordinatorRequest>,
    readiness: PerArm<SharedReadiness, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) {
    serving::serve("check_arm_move", token.cancelled(), || {
        check_arm_move::handle_requests(&runner, |req| {
            check_plan(&placer, &requests, &readiness, &activity, &req.data).map_err(|f| {
                let (kind, message) = f.for_member(check_arm_move::FailureKind::parse);
                check_arm_move::Failure::new(kind, message)
            })
        })
    })
    .await;
}

/// The answer to one plan check, or the refusal a `move_arm` goal with these
/// fields would get.
fn check_plan(
    placer: &Placer,
    requests: &mpsc::Sender<CoordinatorRequest>,
    readiness: &PerArm<SharedReadiness, ARMS>,
    activity: &PerArm<LeaderActivity, ARMS>,
    d: &check_arm_move::RequestData,
) -> std::result::Result<check_arm_move::Response, TargetFailure> {
    let target = TargetFields {
        frame: placer.frame_of(d.target.frame.as_deref()),
        timestamp: d.target.timestamp,
        position: d.target.position,
        orientation: d.target.orientation,
    };
    let request = placed_request(placer, arm_move_fields(&d.arm_name, target, d.duration_s)?)?;
    let arm = request.arm;
    check_limb_free(readiness[arm].get(), activity[arm].streaming(), &ARM_WORDS)?;
    let (reply, answer) = oneshot::channel();
    let checked = wait_for(ask_loop(
        COORDINATOR,
        requests,
        CoordinatorRequest::CheckArmMove { request, reply },
        answer,
        COORDINATOR_REPLY_TIMEOUT,
    ))
    .map_err(|reason| {
        error!("check_arm_move: {reason}");
        Failure::new(FailureKind::AttemptFailed, reason)
    })??;
    Ok(match checked {
        PlanCheck::Reachable(duration) => {
            check_arm_move::Response::new(true, String::new(), duration.as_secs_f64())
        }
        PlanCheck::Unreachable(reason) => check_arm_move::Response::new(false, reason, 0.0),
    })
}
