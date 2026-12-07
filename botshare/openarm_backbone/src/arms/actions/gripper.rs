//! The `move_gripper` handler the backbone exposes, over arm_control_core's
//! gripper move admission ([`arm_control_core::actions::gripper`]): it gives
//! the admission its generated request's fields, answers the admission's
//! refusal in its member's failure kinds, and hands an admitted goal to the
//! coordinator with its generated context, which the coordinator ends.

use peppygen::exposed_actions::limb_motion::move_gripper;

use crate::generated::Generated;

arm_control_core::gripper_move_handler! {
    context: Generated,
    move_gripper: move_gripper,
}
