//! openarm_backbone - bimanual coordinator. It owns all arm motion: it
//! follows the joint, pose and gripper streams of one leader at a time (the
//! first to stream holds every leader slot until it falls silent) and
//! exposes the joint / Cartesian move actions, generates the trajectories,
//! runs the self-collision governor over both arms together, and streams the
//! governed per-arm setpoints the arms follow. Grippers run through the
//! backbone the same way: the holder's gripper stream and move_gripper
//! goals both feed the coordinator, the grippers ride the same governed
//! configuration as the arm joints (a gripper cannot open its
//! fingers into the other arm), and the governed opening streams to each
//! gripper over its gripper_link pairing slot. The governor is URDF-based, so
//! it runs identically for the sim and the real arms. Every pose a command
//! names, in a frame at a time, is placed in the robot frame by the robot's
//! tree, which the backbone follows on its other_transforms link.
//!
//! The library crate exists so the harness-driven integration tests can boot
//! the node in-process: [`setup`] is the node's whole entry point, and
//! `src/main.rs` only hands it to `NodeBuilder::run` with the fault the node
//! exits with.

#![forbid(unsafe_code)]

mod actions;
mod arm_order;
mod clock;
mod coordinator;
mod failure;
mod follow;
mod governor;
mod gripper_move;
mod identity;
mod liveness;
mod node;
mod path_checks;
mod planner;
mod publish;
mod robot;
mod settle;
mod startup;
mod streams;
#[cfg(test)]
mod test_support;
mod transforms;
mod types;
mod upstream;
mod workspace;
mod workspace_service;

pub use node::{NodeError, setup};
