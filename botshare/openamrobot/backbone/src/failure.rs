use arm_control_core::failure::{Failure, FailureKind, TargetFailure, UnreachableKind};
use peppygen::exposed_actions::limb_motion::{
    execute_joint_path, move_arm, move_arm_joints, move_gripper,
};
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use peppygen::exposed_services::limb_motion::check_arm_move;

macro_rules! unreachable_kind {
    ($member:ty) => {
        impl From<UnreachableKind> for Member<$member> {
            fn from(_: UnreachableKind) -> Self {
                Self(<$member>::Unreachable)
            }
        }
    };
}

unreachable_kind!(move_arm::FailureKind);
unreachable_kind!(execute_joint_path::FailureKind);

control_core::member_failure_kinds!(
    FailureKind {
        Rejected,
        PreconditionFailed,
        ResourceUnavailable,
        AttemptFailed,
        Timeout,
        LeaderStreaming,
        Halted,
    } => Member {
        execute_joint_path::FailureKind,
        move_arm::FailureKind,
        move_to_ready::FailureKind,
        move_to_home::FailureKind,
        move_arm_joints::FailureKind,
        move_gripper::FailureKind,
        check_arm_move::FailureKind,
    }
);

pub fn refusal<T>(failure: Failure) -> (T, String)
where
    Member<T>: From<FailureKind>,
{
    (member_kind(failure.kind), failure.message)
}

pub fn target_failure<T>(
    failure: TargetFailure,
    parse: impl FnOnce(&str) -> Option<T>,
) -> (T, String)
where
    Member<T>: From<FailureKind>,
{
    let (Member(kind), message) = failure.for_member(|name| parse(name).map(Member));
    (kind, message)
}
