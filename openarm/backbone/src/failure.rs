//! The failure kinds of the moves (arm_control_core's
//! [`FailureKind`](arm_control_core::failure::FailureKind)) as this node's
//! generated members take them: each member of limb_motion and postures lists
//! every kind of the moves by its name, the members that run a path the
//! backbone plans or judges list `unreachable`, and the members that place a
//! frame list each kind of a placement.

#[cfg(test)]
mod tests {
    use arm_control_core::failure::{Failure, FailureKind, PathFailure, TargetFailure};
    use control_core::robot_tree::{PlaceKind, Unplaced};
    use peppygen::exposed_actions::limb_motion::{
        execute_joint_path, move_arm, move_arm_joints, move_gripper,
    };
    use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
    use peppygen::exposed_services::limb_motion::check_arm_move;
    use peppygen::exposed_services::workspace::check_positions;

    /// The kind of the same name that the member `parse` parses gives
    /// `kind`, as a failure of that kind reaches the member.
    fn member_kind<Member>(
        kind: FailureKind,
        parse: impl FnOnce(&str) -> Option<Member>,
    ) -> Member {
        Failure::new(kind, "").for_member(parse).0
    }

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
        let (moving, moving_message) = unreachable.clone().for_member(move_arm::FailureKind::parse);
        let (path, path_message) = unreachable.for_member(execute_joint_path::FailureKind::parse);
        assert_eq!([moving.as_str(), path.as_str()], ["unreachable"; 2]);
        assert_eq!([moving_message, path_message], ["blocked", "blocked"]);
    }

    /// A failure of the moves reaches a member that runs a path with the kind
    /// of the same name.
    #[test]
    fn a_failure_of_the_moves_reaches_a_member_that_runs_a_path_by_its_name() {
        let failed = PathFailure::from(Failure::new(FailureKind::Timeout, "unsettled"));
        let (kind, message) = failed.for_member(execute_joint_path::FailureKind::parse);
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
            let (move_arm, moving) = unplaced.clone().for_member(move_arm::FailureKind::parse);
            let (check_arm_move, checking) =
                unplaced.for_member(check_arm_move::FailureKind::parse);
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
        let (kind, message) = failed.for_member(move_arm::FailureKind::parse);
        assert_eq!(
            (kind, message.as_str()),
            (move_arm::FailureKind::LeaderStreaming, "streaming")
        );
    }
}
