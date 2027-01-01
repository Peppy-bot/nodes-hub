//! Generated goal contexts carry cancellation and the terminal reply for a move.

use std::pin::Pin;

use arm_control_core::failure::{Failure, PathFailure};
use arm_control_core::goal_queue::{
    ArmResult, Cancellable, Cancelled, FinalPose, GripperResult, Reply,
};
use peppygen::exposed_actions::limb_motion::{
    execute_joint_path, move_arm, move_arm_joints, move_gripper,
};
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use srs_model::JointVec;

use crate::failure::{Member, member_kind};

pub struct Context<T>(pub T);

macro_rules! cancellable_contexts {
    ($($action:ident),+ $(,)?) => {$(
        impl Cancellable for Context<$action::GoalContext> {
            fn cancelled(&self) -> Cancelled<'_> {
                Box::pin(self.0.cancel_signal())
            }

            fn cancel_reason(&self) -> Option<String> {
                self.0.cancel_cause().map(|cause| cause.reason().to_string())
            }
        }
    )+};
}

cancellable_contexts!(
    execute_joint_path,
    move_arm,
    move_arm_joints,
    move_gripper,
    move_to_home,
    move_to_ready,
);

// Each generated cancellation takes a reason before the result fields.
macro_rules! complete {
    ($ctx:expr, $cancelled:expr, $($field:expr),+ $(,)?) => {
        match $cancelled {
            Some(reason) => $ctx.complete_cancelled(reason, $($field),+).await,
            None => $ctx.complete($($field),+).await,
        }
    };
}
pub(crate) use complete;

type Sent<'a> = Pin<Box<dyn Future<Output = Result<(), String>> + Send + 'a>>;

impl Reply<ArmResult<JointVec>> for Context<move_arm_joints::GoalContext> {
    fn finish(&self, result: Result<ArmResult<JointVec>, Failure>) -> Sent<'_> {
        Box::pin(async move {
            let ctx = &self.0;
            match result {
                Ok(reply) => complete!(
                    ctx,
                    reply.cancelled,
                    reply.position,
                    reply.contact,
                    reply.elapsed
                ),
                Err(failure) => ctx.fail(member_kind(failure.kind), failure.message).await,
            }
            .map_err(|e| e.to_string())
        })
    }
}

impl Reply<ArmResult<FinalPose>, PathFailure> for Context<move_arm::GoalContext> {
    fn finish(&self, result: Result<ArmResult<FinalPose>, PathFailure>) -> Sent<'_> {
        Box::pin(async move {
            let ctx = &self.0;
            let pose = |p: FinalPose| move_arm::MoveArmResultFinalPose {
                frame: p.frame,
                timestamp: p.timestamp,
                position: p.position,
                orientation: p.orientation,
            };
            match result {
                Ok(reply) => complete!(
                    ctx,
                    reply.cancelled,
                    pose(reply.position),
                    reply.contact,
                    reply.elapsed
                ),
                Err(failure) => {
                    let (Member(kind), message) = failure.for_member();
                    ctx.fail(kind, message).await
                }
            }
            .map_err(|e| e.to_string())
        })
    }
}

impl Reply<GripperResult> for Context<move_gripper::GoalContext> {
    fn finish(&self, result: Result<GripperResult, Failure>) -> Sent<'_> {
        Box::pin(async move {
            let ctx = &self.0;
            match result {
                Ok(reply) => complete!(
                    ctx,
                    reply.cancelled,
                    reply.settled,
                    reply.opening,
                    reply.elapsed
                ),
                Err(failure) => ctx.fail(member_kind(failure.kind), failure.message).await,
            }
            .map_err(|e| e.to_string())
        })
    }
}
