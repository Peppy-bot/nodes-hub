//! The motion library's failure kinds in each generated action and service.

use arm_control_core::failure::{Failure, FailureKind, TargetFailure, UnreachableKind};
use peppygen::exposed_actions::limb_motion::{
    execute_joint_path, move_arm, move_arm_joints, move_gripper,
};
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use peppygen::exposed_services::limb_motion::check_arm_move;

/// Gives the generated `FailureKind` of `member` its `unreachable`, for a
/// member that runs a path the backbone plans or judges.
macro_rules! unreachable_kind {
    ($member:ty) => {
        impl From<UnreachableKind> for Member<$member> {
            fn from(_: UnreachableKind) -> Self {
                Self(<$member>::Unreachable)
            }
        }
    };
}

// The Cartesian move and the joint path run a path the backbone plans or
// judges, and list `unreachable`.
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

#[cfg(test)]
mod tests {
    use super::*;
    use control_core::robot_tree::{PlaceKind, Unplaced};
    use peppygen::exposed_services::workspace::check_positions;

    use arm_control_core::failure::PathFailure;

    /// Each member gets the kind of the same name.
    #[test]
    fn each_member_gets_the_kind_of_the_same_name() {
        let kinds = [
            (FailureKind::Rejected, "rejected"),
            (FailureKind::PreconditionFailed, "precondition_failed"),
            (FailureKind::ResourceUnavailable, "resource_unavailable"),
            (FailureKind::AttemptFailed, "attempt_failed"),
            (FailureKind::Timeout, "timeout"),
            (FailureKind::LeaderStreaming, "leader_streaming"),
            (FailureKind::Halted, "halted"),
        ];
        for (kind, name) in kinds {
            let members = [
                member_kind::<execute_joint_path::FailureKind>(kind).as_str(),
                member_kind::<move_arm::FailureKind>(kind).as_str(),
                member_kind::<move_to_ready::FailureKind>(kind).as_str(),
                member_kind::<move_to_home::FailureKind>(kind).as_str(),
                member_kind::<move_arm_joints::FailureKind>(kind).as_str(),
                member_kind::<move_gripper::FailureKind>(kind).as_str(),
                member_kind::<check_arm_move::FailureKind>(kind).as_str(),
            ];
            assert_eq!(members, [name; 7], "{kind:?}");
        }
    }

    /// A member that runs a path the backbone plans or judges gets
    /// `unreachable`, with the message that says why no path reaches the
    /// target.
    #[test]
    fn a_member_that_runs_a_path_gets_unreachable() {
        let unreachable = PathFailure::Unreachable("blocked".to_string());
        let (Member(moving), moving_message) = unreachable
            .clone()
            .for_member::<Member<move_arm::FailureKind>>();
        let (Member(path), path_message) =
            unreachable.for_member::<Member<execute_joint_path::FailureKind>>();
        assert_eq!([moving.as_str(), path.as_str()], ["unreachable"; 2]);
        assert_eq!([moving_message, path_message], ["blocked", "blocked"]);
    }

    /// A failure of the moves reaches a member that runs a path with the kind
    /// of the same name.
    #[test]
    fn a_failure_of_the_moves_reaches_a_member_that_runs_a_path_by_its_name() {
        let failed = PathFailure::from(Failure::new(FailureKind::Timeout, "unsettled"));
        let (Member(kind), message) =
            failed.for_member::<Member<execute_joint_path::FailureKind>>();
        assert_eq!(
            (kind, message.as_str()),
            (execute_joint_path::FailureKind::Timeout, "unsettled")
        );
    }

    /// A member that places a frame gets each kind of a placement
    /// ([`PlaceKind::ALL`]) by the same name, and the message of the
    /// placement.
    #[test]
    fn a_member_that_places_a_frame_gets_each_kind_of_a_placement() {
        for kind in PlaceKind::ALL {
            let unplaced = TargetFailure::from(Unplaced {
                kind,
                message: "the target: unplaced".to_string(),
            });
            let (move_arm, moving) = target_failure(unplaced.clone(), move_arm::FailureKind::parse);
            let (check_arm_move, checking) =
                target_failure(unplaced, check_arm_move::FailureKind::parse);
            let check_positions = kind.of_member(check_positions::FailureKind::parse);
            assert_eq!(
                [
                    move_arm.as_str(),
                    check_arm_move.as_str(),
                    check_positions.as_str()
                ],
                [kind.name(); 3]
            );
            assert_eq!([moving, checking], ["the target: unplaced"; 2]);
        }
    }

    /// A failure of the moves reaches a member that places a target with the
    /// kind of the same name.
    #[test]
    fn a_failure_of_the_moves_reaches_a_member_that_places_a_target_by_its_name() {
        let failed = TargetFailure::from(Failure::new(FailureKind::LeaderStreaming, "streaming"));
        let (kind, message) = target_failure(failed, move_arm::FailureKind::parse);
        assert_eq!(
            (kind, message.as_str()),
            (move_arm::FailureKind::LeaderStreaming, "streaming")
        );
    }
}
