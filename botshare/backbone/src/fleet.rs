//! The node's side of robot_stop's fleet hold: the follow of the daemon
//! target `fleet`'s `changes` into the halt gate, control_core's
//! (`control_core::follow_fleet_changes!`). A goal handler asks `check_move`
//! (`control_core::confirm_fleet_halt!`) before it refuses a goal with
//! `halted`.
//!
//! The node follows `changes` from its start. When the follow ends, the gate
//! loses its listing, so the base holds, and the node follows again a second
//! later, as it does after a start that the daemon refuses or does not
//! answer. Each follow starts with a listing, which the gate counts whatever
//! its revision.

use std::future::Future;
use std::sync::Arc;

use control_core::halt::HaltGate;
use peppygen::NodeRunner;

/// The follow of the fleet into `gate` until the node stops, or the refusal
/// of a second follow of the gate.
pub fn follow(
    runner: Arc<NodeRunner>,
    gate: HaltGate,
) -> peppygen::Result<impl Future<Output = ()> + Send + use<>> {
    control_core::follow_fleet_changes!(runner, gate, |_edge| std::future::ready(()))
}
