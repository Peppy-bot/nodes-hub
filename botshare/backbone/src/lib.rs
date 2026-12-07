//! botshare_backbone: the robot's backbone of botshare.ai's mobile base,
//! the base alone. It drives the two wheels over joint_link, reports the base's
//! odometry and its limits (base_state, drive_link's drive_states) and the
//! transforms it measures (transforms), follows its leader's velocity setpoints
//! (drive_link), and runs the base's planned moves (base_motion) and the
//! robot stop (robot_stop), each goal and setpoint placed by the robot's
//! tree (transforms). The robot's initializer names the robot's model on
//! robot_identity and reports the robot ready on robot_ready, and the model's
//! URDF in robot_description gives the base's wheels and outline.
//!
//! The base's control is base_control_core's: its parameters, its model, the
//! control loop, the goals and their admission. This crate holds the
//! generated types of the node's contracts and the glue around them: the
//! parameters (`config`), the port the control loop publishes and ends its
//! goals through (`port`), each generated goal context behind
//! base_control_core's context traits (`generated`), the subscriptions
//! (`streams`), the action handlers (`actions`), the services (`services`),
//! and the node's clock, startup and assembly.
//!
//! The library crate exists so the harness tests boot the node in-process:
//! [`setup`] is the node's whole entry point, and `src/main.rs` only hands it
//! to `NodeBuilder::run`.

#![forbid(unsafe_code)]

mod actions;
mod clock;
mod config;
#[cfg(test)]
mod failure;
mod follow;
mod generated;
mod identity;
mod node;
mod port;
mod services;
mod startup;
mod streams;
#[cfg(test)]
mod test_support;
mod transforms;

pub use node::setup;
