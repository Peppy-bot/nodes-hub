//! The failure kinds of the goals as each generated member gets them:
//! drive_base and move_base each have a generated `FailureKind` that lists
//! every kind of base_control_core's
//! ([`FailureKind`](base_control_core::failure::FailureKind)) by its name, and
//! every kind of a placement.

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
