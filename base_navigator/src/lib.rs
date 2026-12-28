//! base_navigator: drives a robot's mobile base to a pose, or through poses in
//! their order, around what its 2-D lidars and depth cameras see, follows a
//! path a caller gives, plans the path of a navigation with nothing moved,
//! turns the base in place, and drives it straight ahead or back clear of the
//! same, as Nav2's NavigateToPose, NavigateThroughPoses, FollowPath,
//! ComputePathToPose, ComputePathThroughPoses, Spin, DriveOnHeading and BackUp
//! do, on navigation_core's ports of Nav2. It implements base_navigation and
//! drives the base as the writer of drive_link.
//!
//! - [`access`]: whether the navigator has the write access to the base.
//! - [`link`]: drive_states, the base's odometry, mode and whether it
//!   follows.
//! - [`base`]: describe_base's answer, read at each start of the odometry.
//! - [`follow`]: the robot's tree, from transforms and static_transforms.
//! - [`sensors`], [`cameras`], [`intake`], [`grid`]: the depth cameras and the
//!   2-D lidars fixed to the base, in one list, a depth camera's own
//!   description, their frames and scans placed by the tree, and
//!   navigation_core's `LiveObstacles`, the grid of the floor in odom, with its
//!   one occupancy query and the stop.
//! - [`room_map`]: room_map's loaded map for a goal or a compute_path whose
//!   poses are in map: its grids, the robot frame's place in it from
//!   map_poses, and get_map_state's answer.
//! - [`admission`]: a goal or a compute_path checked in base_navigation's
//!   order.
//! - [`drive`], [`following`], [`recovery`], [`moves`], [`planning`]: a
//!   navigation's tries and recoveries, in odom or in map, its follow and the
//!   follow of a caller's path, the turns and straight drives, the moves, and
//!   the planner on a task of its own, each a function of its inputs and of
//!   time.
//! - [`control`]: the loop that steps the goal on the node's clock, ends it by
//!   what drive_states reports, and streams the release burst.
//! - [`actions`], [`compute`], [`services`]: the six actions that move the
//!   base, compute_path, and clear_grid.
//! - [`lockstep`]: the seam through which a test rig steps in lock with the
//!   node: the reports of each reading taken, each step run, each goal
//!   taken, each plan asked for and each plan ended, and the start gate of
//!   accepted goals.
//!
//! The library crate exists so the harness tests boot the node in-process:
//! [`setup`] is the node's whole entry point, and `src/main.rs` only hands it
//! to `NodeBuilder::run`; [`setup_with`] takes the [`Planner`] whose
//! [`PlanGate`] holds a plan running, and the [`Lockstep`] whose
//! [`LockstepRig`] steps the node.

#![forbid(unsafe_code)]

mod access;
mod actions;
mod admission;
mod base;
mod cameras;
mod clock;
mod compute;
mod config;
mod control;
mod drive;
mod failure;
mod follow;
mod following;
mod grid;
mod intake;
mod link;
mod lockstep;
mod moves;
mod node;
mod planning;
mod recovery;
mod room_map;
mod sensors;
mod services;
mod streams;
mod zones;

pub use lockstep::{Lockstep, LockstepRig, Report};
pub use node::{NodeError, setup, setup_with};
pub use planning::{PlanGate, Planner};
