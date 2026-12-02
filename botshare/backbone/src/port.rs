//! The node's port of the base's control loop ([`Port`]): base_control_core's
//! port over the node's messaging, the generated publishers of joint_link's
//! joint_setpoints, base_state's base_states, drive_link's drive_states and
//! transforms, each message built from base_control_core's, and the generated
//! goal contexts of base_motion's drive_base and move_base ([`Generated`]),
//! each goal ended and given its feedback from base_control_core's
//! ([`GoalContext`](base_control_core::port::GoalContext),
//! [`MoveFeedback`](base_control_core::port::MoveFeedback)).

use peppygen::emitted_topics::base_state::base_states;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::paired_topics::base::joint_setpoints;
use peppygen::paired_topics::leader_base::drive_states;

use crate::generated::Generated;
use crate::transforms;

control_core::messaging!(pub Peppy);

base_control_core::base_port! {
    messaging: Peppy,
    context: Generated,
    drive_base: drive_base,
    move_base: move_base,
    wheels: joint_setpoints,
    base_states: base_states,
    drive_states: drive_states,
    transforms: transforms::payload,
}

base_control_core::base_goal_contexts! {
    context: Generated,
    drive_base: drive_base,
    move_base: move_base,
}
