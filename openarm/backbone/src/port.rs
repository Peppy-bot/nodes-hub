//! The node's port of the coordination loop ([`Port`]): arm_control_core's
//! port over the node's messaging, each pairing slot and topic the backbone
//! sends on declared with its generated `build_message`.
//!
//! Publishing on an unpaired slot is a legal no-op, so the backbone declares
//! every slot at bringup and publishes regardless; a follower simply starts
//! tracking once its pair is established. A slot that cannot be declared at
//! all is a bringup fault and takes the node down.

use peppygen::emitted_topics::collision_status::collision_status;
use peppygen::emitted_topics::limb_state::limb_states;
use peppygen::paired_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};

use crate::transforms;

control_core::messaging!(pub Peppy);

arm_control_core::arm_port! {
    messaging: Peppy,
    arm_setpoints: [left_arm::joint_setpoints, right_arm::joint_setpoints],
    gripper_setpoints: [left_gripper::gripper_setpoints, right_gripper::gripper_setpoints],
    arm_states: [leader_left_arm::joint_states, leader_right_arm::joint_states],
    gripper_states: [leader_left_gripper::gripper_states, leader_right_gripper::gripper_states],
    arm_pose_states: [leader_left_arm_pose::pose_states, leader_right_arm_pose::pose_states],
    status: collision_status,
    limb_states: limb_states,
    transforms: transforms::payload,
}
