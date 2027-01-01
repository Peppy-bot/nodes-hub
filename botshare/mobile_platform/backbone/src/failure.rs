//! Each generated action's failure kind for the base's failures.

use base_control_core::failure::FailureKind;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};

control_core::member_failure_kinds!(
    FailureKind {
        Rejected,
        PreconditionFailed,
        ResourceUnavailable,
        Halted,
        Timeout,
        LeaderStreaming,
    } => Member { drive_base::FailureKind, move_base::FailureKind }
);

#[cfg(test)]
mod tests {
    use super::*;
    use base_control_core::failure::TargetFailure;
    use control_core::robot_tree::{PlaceKind, Unplaced};

    #[test]
    fn each_member_gets_the_kind_of_the_same_name() {
        let kinds = [
            (FailureKind::Rejected, "rejected"),
            (FailureKind::PreconditionFailed, "precondition_failed"),
            (FailureKind::ResourceUnavailable, "resource_unavailable"),
            (FailureKind::Halted, "halted"),
            (FailureKind::Timeout, "timeout"),
            (FailureKind::LeaderStreaming, "leader_streaming"),
        ];
        for (kind, name) in kinds {
            assert_eq!(member_kind::<drive_base::FailureKind>(kind).as_str(), name);
            assert_eq!(member_kind::<move_base::FailureKind>(kind).as_str(), name);
        }
    }

    /// Each member gets each kind of a placement ([`PlaceKind::ALL`]) by the
    /// same name, and the message of the placement.
    #[test]
    fn each_member_gets_each_kind_of_a_placement() {
        for kind in PlaceKind::ALL {
            let unplaced = TargetFailure::from(Unplaced {
                kind,
                message: "the target: unplaced".to_string(),
            });
            let (Member(drive), driving) = unplaced
                .clone()
                .for_member(|name| drive_base::FailureKind::parse(name).map(Member));
            let (Member(movement), moving) =
                unplaced.for_member(|name| move_base::FailureKind::parse(name).map(Member));
            assert_eq!([drive.as_str(), movement.as_str()], [kind.name(); 2]);
            assert_eq!([driving, moving], ["the target: unplaced"; 2]);
        }
    }
}
