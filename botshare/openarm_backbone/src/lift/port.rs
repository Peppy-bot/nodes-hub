//! The node's port of the lift's sends ([`Port`]): arm_control_core's port
//! over the node's messaging, the `lift` pair's joint_setpoints and
//! lift_state's lift_states each declared with its generated `build_message`.

use peppygen::emitted_topics::lift_state::lift_states;
use peppygen::paired_topics::lift;

use crate::port::Peppy;

arm_control_core::lift_port! {
    messaging: Peppy,
    setpoints: lift::joint_setpoints,
    states: lift_states,
}
