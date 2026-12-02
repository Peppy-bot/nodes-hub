//! botshare_openarm_backbone: the robot's backbone of botshare.ai's
//! OpenArm-ready platform, a differential base on two driven wheels, a lift on
//! the base and two OpenArm arms, each with its gripper, on the lift. It drives
//! the wheels, the lift, the arms and the grippers over their pairings; reports
//! the base's odometry and its limits (base_state, drive_link's drive_states),
//! the lift's position (lift_state), the limbs' state (limb_state) and the
//! transforms it measures (transforms); follows the leaders of the base
//! (drive_link) and of the limbs (joint_link, pose_link, gripper_link); and
//! runs the planned moves of the base (base_motion), the lift (lift_motion),
//! the limbs (limb_motion, postures) and the robot stop (robot_stop). The
//! robot's initializer names the robot's model on robot_identity and reports
//! the robot ready on robot_ready, and the model's URDF and SRDF in
//! robot_description give every part.
//!
//! The base's control is base_control_core's and the arms' arm_control_core's.
//! This crate holds the generated types of the node's contracts and the glue
//! around them: the parameters (`config`), the robot it drives (`identity`),
//! the base's port, handlers and listeners (`base`), the arms' (`arms`), the
//! lift's (`lift`), the messaging of those ports (`port`), each generated goal
//! context behind the libraries' context traits (`generated`), the services
//! (`services`), the messages of the transforms it measures (`transforms`),
//! the transforms of other publishers taken into the robot's tree (`follow`),
//! and the node's clock, startup and assembly.
//!
//! The library crate exists so the harness tests boot the node in-process:
//! [`setup`] is the node's whole entry point, and `src/main.rs` only hands it
//! to `NodeBuilder::run`; [`setup_with`] starts the node with the arms'
//! coordination loop on the time a test names ([`ArmsTime`]), as the harness
//! tests start it on the clock they step.

#![forbid(unsafe_code)]

mod arms;
mod base;
mod clock;
mod config;
#[cfg(test)]
mod failure;
mod follow;
mod generated;
mod identity;
mod lift;
mod node;
mod port;
mod services;
mod startup;
#[cfg(test)]
mod test_rig;
mod transforms;

pub use node::{ArmsTime, NodeError, setup, setup_with};
