//! The arms' half of the node: the port of arm_control_core's coordination
//! loop over the generated publishers (`port`), the limb_motion and postures
//! handlers (`actions`), and the leaders' and the followers' streams of the
//! arms and the grippers and the governor controls (`streams`).

pub mod actions;
pub mod port;
pub mod streams;
