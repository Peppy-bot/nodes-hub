//! The move_lift handler of lift_motion, over arm_control_core's admission of
//! a goal of the lift ([`arm_control_core::actions::lift`]): it gives the
//! admission its generated goal's fields at the time the node's clock reads,
//! answers a refusal in move_lift's failure kinds, and hands an admitted goal
//! to the coordination loop with its generated context, which the run of the
//! lift's goals ends.

use peppygen::exposed_actions::lift_motion::move_lift;

use crate::clock;
use crate::generated::Generated;

arm_control_core::lift_move_handler! {
    context: Generated,
    clock: clock::now_ns,
    move_lift: move_lift,
}
