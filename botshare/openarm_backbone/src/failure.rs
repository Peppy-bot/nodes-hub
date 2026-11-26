//! The failure kinds of the goals as each generated member gets them:
//! drive_base and move_base each have a generated `FailureKind` that lists
//! every kind of base_control_core's
//! ([`FailureKind`](base_control_core::failure::FailureKind)) by its name, and
//! every kind of a placement; each member of limb_motion, postures and
//! lift_motion lists every kind of arm_control_core's moves
//! ([`FailureKind`](arm_control_core::failure::FailureKind)), and move_lift,
//! which runs a move the backbone judges, `unreachable`.

use base_control_core::failure::{Failure, FailureKind, TargetFailure};
use control_core::robot_tree::{FailureName, PlaceKind, Unplaced};
use peppygen::exposed_actions::base_motion::{drive_base, move_base};

#[test]
fn each_base_member_gets_the_kind_of_the_same_name() {
    let kinds = [
        (FailureKind::Rejected, "rejected"),
        (FailureKind::PreconditionFailed, "precondition_failed"),
        (FailureKind::ResourceUnavailable, "resource_unavailable"),
        (FailureKind::Timeout, "timeout"),
        (FailureKind::LeaderStreaming, "leader_streaming"),
    ];
    for (kind, name) in kinds {
        assert_eq!(kind.name(), name);
        let (drive, _) = Failure::new(kind, "").for_member(drive_base::FailureKind::parse);
        let (movement, _) = Failure::new(kind, "").for_member(move_base::FailureKind::parse);
        assert_eq!([drive.as_str(), movement.as_str()], [name; 2]);
    }
}

/// Each base member gets each kind of a placement ([`PlaceKind::ALL`]) by
/// the same name, and the message of the placement.
#[test]
fn each_base_member_gets_each_kind_of_a_placement() {
    for kind in PlaceKind::ALL {
        let unplaced = TargetFailure::from(Unplaced {
            kind,
            message: "the target: unplaced".to_string(),
        });
        let (drive, driving) = unplaced.clone().for_member(drive_base::FailureKind::parse);
        let (movement, moving) = unplaced.for_member(move_base::FailureKind::parse);
        assert_eq!([drive.as_str(), movement.as_str()], [kind.name(); 2]);
        assert_eq!([driving, moving], ["the target: unplaced"; 2]);
    }
}

/// The kind of the same name that the member `parse` parses gives `kind`,
/// as a failure of the moves of that kind reaches the member.
fn member_kind<Member>(
    kind: arm_control_core::failure::FailureKind,
    parse: impl FnOnce(&str) -> Option<Member>,
) -> Member {
    arm_control_core::failure::Failure::new(kind, "")
        .for_member(parse)
        .0
}

/// Each member of the arms and the lift gets the kind of the same name.
#[test]
fn each_member_of_the_arms_and_the_lift_gets_the_kind_of_the_same_name() {
    use arm_control_core::failure::FailureKind as Moves;
    use peppygen::exposed_actions::lift_motion::move_lift;
    use peppygen::exposed_actions::limb_motion::{
        execute_joint_path, move_arm, move_arm_joints, move_gripper,
    };
    use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
    use peppygen::exposed_services::limb_motion::check_arm_move;
    let kinds = [
        (Moves::Rejected, "rejected"),
        (Moves::PreconditionFailed, "precondition_failed"),
        (Moves::ResourceUnavailable, "resource_unavailable"),
        (Moves::AttemptFailed, "attempt_failed"),
        (Moves::Timeout, "timeout"),
        (Moves::LeaderStreaming, "leader_streaming"),
    ];
    for (kind, name) in kinds {
        let members = [
            member_kind(kind, execute_joint_path::FailureKind::parse).as_str(),
            member_kind(kind, move_arm::FailureKind::parse).as_str(),
            member_kind(kind, move_to_ready::FailureKind::parse).as_str(),
            member_kind(kind, move_to_home::FailureKind::parse).as_str(),
            member_kind(kind, move_arm_joints::FailureKind::parse).as_str(),
            member_kind(kind, move_gripper::FailureKind::parse).as_str(),
            member_kind(kind, check_arm_move::FailureKind::parse).as_str(),
            member_kind(kind, move_lift::FailureKind::parse).as_str(),
        ];
        assert_eq!(members, [name; 8], "{kind:?}");
    }
}

/// move_lift gets `unreachable` with the message that says why the guard
/// would hold the lift short, and each kind of the base's hold by its name.
#[test]
fn move_lift_gets_unreachable_and_the_kinds_of_the_bases_hold() {
    use arm_control_core::failure::PathFailure;
    use peppygen::exposed_actions::lift_motion::move_lift;
    let (kind, message) =
        PathFailure::Unreachable("held".to_string()).for_member(move_lift::FailureKind::parse);
    assert_eq!((kind.as_str(), message.as_str()), ("unreachable", "held"));
    for kind in [
        FailureKind::LeaderStreaming,
        FailureKind::PreconditionFailed,
    ] {
        let (member, _) = Failure::new(kind, "").for_member(move_lift::FailureKind::parse);
        assert_eq!(member.as_str(), kind.name());
    }
}
