//! The base's half of the node: its port over the generated publishers and
//! goal contexts (`port`), the base_motion handlers (`actions`) and the
//! wheels' and the leader's streams (`streams`), each over
//! base_control_core's control loop.

pub mod actions;
pub mod port;
pub mod streams;
