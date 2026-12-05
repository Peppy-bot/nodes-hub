//! Every subscription the backbone holds. (Peppy vocabulary throughout: a
//! pairing *slot* delivers one direction of its pairing's two one-way *streams*
//! from its one *peer*; a slot's *subscription* receives its stream live, and
//! delivers nothing while the slot is unpaired. The governor controls come on
//! a topic that retains its newest message, which a subscription that starts
//! later receives first.)
//!
//! The streams: the leading node's per-limb setpoints (the upstream pairings'
//! command direction), both paired arms' measured joint state, both paired
//! grippers' measured aperture, and the runtime governor controls. Each
//! listener holds one subscription and keeps the latest well-formed message in
//! a watch channel the coordinator reads every tick, each message parsed and
//! followed by arm_control_core's streams. One held subscription per
//! stream means no re-subscribe gap, so a message is never dropped between
//! receives.

use peppygen::consumed_topics::collision_ctrl::governor_control as collision_ctrl_governor_control;
use peppygen::paired_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};

arm_control_core::arm_listeners! {
    joint_commands: [leader_left_arm::joint_setpoints, leader_right_arm::joint_setpoints],
    pose_commands: [leader_left_arm_pose::pose_setpoints, leader_right_arm_pose::pose_setpoints],
    gripper_commands: [
        leader_left_gripper::gripper_setpoints,
        leader_right_gripper::gripper_setpoints,
    ],
    joint_states: [left_arm::joint_states, right_arm::joint_states],
    gripper_states: [left_gripper::gripper_states, right_gripper::gripper_states],
    governor_controls: collision_ctrl_governor_control,
}
