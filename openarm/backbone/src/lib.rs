//! openarm_backbone - bimanual coordinator. It owns all arm motion: it
//! consumes the leading node's joint or pose stream (per `upstream_mode`) and
//! exposes the joint / Cartesian move actions, generates the trajectories,
//! runs the self-collision governor over both arms together, and streams the
//! governed per-arm setpoints the arms follow. Grippers run through the
//! backbone the same way: the leading node's gripper stream and move_gripper
//! goals both feed the coordinator, the grippers ride the same governed
//! configuration as the arm joints (a gripper cannot open its
//! fingers into the other arm), and the governed opening streams to each
//! gripper over its gripper_link pairing slot. The governor is URDF-based, so
//! it runs identically for the sim and the real arms. Every pose a command
//! names, in a frame at a time, is placed in the robot frame by the robot's
//! tree, which the backbone follows on its other_transforms link.
//!
//! The arms' control, from the goals' admission to the governed loop, is
//! arm_control_core's; this crate holds the generated glue around it: the
//! subscriptions that fill its streams, the handlers that admit each goal
//! there, the output port over the publishers, and the goal contexts over the
//! generated ones.
//!
//! The library crate exists so the harness-driven integration tests can boot
//! the node in-process: [`setup`] is the node's whole entry point, and
//! `src/main.rs` only hands it to `NodeBuilder::run` with the fault the node
//! exits with.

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
mod workspace;
mod workspace_service;

pub use node::{NodeError, setup};
