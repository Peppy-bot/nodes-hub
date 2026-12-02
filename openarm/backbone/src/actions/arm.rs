//! The `move_arm_joints` and `move_arm` handlers the backbone exposes to the
//! commander, and the `check_arm_move` service, over arm_control_core's arm
//! move admission ([`arm_control_core::actions::arm`]): each gives the
//! admission its generated request's fields, answers the admission's
//! refusal in its member's failure kinds, and hands an admitted goal to its
//! arm's planner with its generated context, which the planner ends.

use peppygen::exposed_actions::limb_motion::{move_arm, move_arm_joints};
use peppygen::exposed_services::limb_motion::check_arm_move;

use crate::generated::Generated;

arm_control_core::arm_move_handlers! {
    context: Generated,
    move_arm_joints: move_arm_joints,
    move_arm: move_arm,
    check_arm_move: check_arm_move,
}
