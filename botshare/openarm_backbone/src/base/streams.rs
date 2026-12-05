//! The base's listeners of the wheels' measured angles on the `base` pair and
//! of the leader's velocity setpoints on the `leader_base` pair, declared by
//! [`base_listeners!`](base_control_core::base_listeners);
//! [`base_control_core::streams`] holds what each hands to the control loop
//! and what it drops.

use peppygen::paired_topics::base::joint_states;
use peppygen::paired_topics::leader_base::drive_setpoints;

use crate::base::port::Port;
use crate::clock;

base_control_core::base_listeners! {
    port: Port,
    clock: clock::now_ns,
    wheel_joint_states: joint_states,
    drive_setpoints: drive_setpoints,
}
