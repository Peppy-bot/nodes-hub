//! The lift's listener of its measured state on the `lift` pair's
//! joint_states, declared by
//! [`lift_listener!`](arm_control_core::lift_listener);
//! [`arm_control_core::streams`] holds what it hands to the coordination loop
//! and what it drops.

use peppygen::paired_topics::lift;

arm_control_core::lift_listener! {
    joint_states: lift::joint_states,
}
