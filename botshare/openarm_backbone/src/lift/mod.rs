//! The lift that carries the arms, as this backbone runs it: robot_description's
//! lift of the robot's model as arm_control_core runs it
//! ([`LiftModel`](arm_control_core::lift::LiftModel)), whose part name is the
//! link id of the lift's pairing slot ([`LIFT_NAME`]) and whose step is the
//! least spacing between its named states; and arm_control_core's handler of
//! its goals (`action`), its sends (`port`) and its measured state
//! (`streams`), each expanded over the generated crate, with the base the lift
//! stands on, as a goal of the lift reads it and holds it (`base`).

pub mod action;
pub mod base;
pub mod port;
pub mod streams;

use peppygen::paired_topics::lift::joint_setpoints;

/// The lift's part name: the link id of its pairing slot, the name
/// describe_lift answers and the name a robot stop answers when it stopped the
/// lift. The robot's SRDF names the lift's group by it.
pub const LIFT_NAME: &str = joint_setpoints::LINK_ID;
