//! The base the lift stands on, as a goal of the lift reads it and holds it
//! ([`BaseUnderLift`]): base_control_core's status of the base, which its
//! control loop writes, and the base's move slot, behind arm_control_core's
//! [`LiftBase`], each refusal of the base's hold in the kind of the moves of
//! the same name.

use arm_control_core::failure::{Failure, FailureKind};
use arm_control_core::lift::LiftBase;
use base_control_core::failure::FailureKind as BaseKind;
use base_control_core::status::BaseStatus;
use control_core::move_slot::{MoveSlot, SlotRelease};

/// The base the lift stands on: its status and its move slot.
#[derive(Clone)]
pub struct BaseUnderLift {
    pub status: BaseStatus,
    pub slot: MoveSlot,
}

/// The kind of the moves of the same name as the base's `kind`.
fn moves_kind(kind: BaseKind) -> FailureKind {
    match kind {
        BaseKind::Rejected => FailureKind::Rejected,
        BaseKind::PreconditionFailed => FailureKind::PreconditionFailed,
        BaseKind::ResourceUnavailable => FailureKind::ResourceUnavailable,
        BaseKind::Timeout => FailureKind::Timeout,
        BaseKind::LeaderStreaming => FailureKind::LeaderStreaming,
    }
}

impl LiftBase for BaseUnderLift {
    fn reports(&self) -> bool {
        self.status.reports()
    }

    fn at_rest(&self) -> bool {
        self.status.at_rest()
    }

    /// The base's hold ([`BaseStatus::hold`]), its refusal in the kind of the
    /// moves of the same name.
    fn hold(&self, now_ns: i64, holder: &'static str) -> Result<SlotRelease, Failure> {
        self.status
            .hold(now_ns, &self.slot, holder)
            .map_err(|refused| Failure::new(moves_kind(refused.kind), refused.message))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use arm_control_core::lift::LIFT_GOAL_RUNS;
    use control_core::robot_tree::FailureName;

    // Each kind of the base's refusals is the kind of the moves of the same
    // name.
    #[test]
    fn each_kind_of_the_base_is_the_kind_of_the_moves_of_its_name() {
        for kind in [
            BaseKind::Rejected,
            BaseKind::PreconditionFailed,
            BaseKind::ResourceUnavailable,
            BaseKind::Timeout,
            BaseKind::LeaderStreaming,
        ] {
            assert_eq!(moves_kind(kind).name(), kind.name());
        }
    }

    // A base whose status reports no rest refuses the lift's hold in the
    // base's words, its slot left free.
    #[test]
    fn a_base_that_does_not_rest_refuses_the_hold_in_its_words() {
        let base = BaseUnderLift {
            status: BaseStatus::default(),
            slot: MoveSlot::default(),
        };
        let refused = base
            .hold(0, LIFT_GOAL_RUNS)
            .err()
            .expect("a base that does not rest");
        assert_eq!(
            refused,
            Failure::new(
                FailureKind::PreconditionFailed,
                "the base moves: wait until base_states reports it standing"
            )
        );
        assert!(!base.slot.is_claimed());
    }
}
