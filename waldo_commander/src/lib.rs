//! waldo_commander: the robots paired into its slots by copy (`robots`),
//! hand_targets' targets as it parses them (`targets`), what each hand
//! streams toward the robot it drives (`stream`), each hand's claim on that
//! robot (`claims`), the lead of each base from drive_targets' targets
//! (`stick`), the robot leases that grant both (`leases`) and their calls
//! and goals (`fleet`), and the node that reads the targets and runs the
//! drain (`node`). The library holds the node so the harness test boots
//! it in-process: [`setup`] is its whole entry point.

#![forbid(unsafe_code)]

mod claims;
mod fleet;
mod leases;
mod node;
mod robots;
mod stick;
mod stream;
mod targets;

pub use node::setup;
