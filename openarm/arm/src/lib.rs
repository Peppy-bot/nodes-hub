//! One arm of the openarm robot (real hardware); instantiate once per arm of the
//! robot, each with its arm's place as `arm_id`. It implements joint_link on its
//! `arm` slot: it owns the hardware control loop (gravity/Coriolis/friction
//! feedforward from the in-process srs_model, plus MIT control), tracks the
//! setpoints of its one writer, and reports the measured state to every consumer,
//! with a writer or without one. The writer on a robot is the bimanual backbone
//! (openarm_backbone), which owns all trajectory generation, stream following, and
//! self-collision governing, so this node carries no motion logic of its own; on
//! shutdown it disables the motors and lets the arm go limp.

#![forbid(unsafe_code)]

mod control;
mod drive;
mod friction;
mod health;
mod node;
mod stream;

pub use node::{NodeError, setup};
