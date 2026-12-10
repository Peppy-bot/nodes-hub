//! The node's side of robot_stop's fleet hold: the follow of the daemon
//! target `fleet`'s `changes` into the halt gate, and the `check_move` a goal
//! handler asks before it refuses a goal with `halted`, each control_core's
//! (`control_core::follow_fleet_changes!`, `control_core::confirm_fleet_halt!`).
//!
//! The node follows `changes` from its start. When the follow ends, the gate
//! loses its listing, so the base holds, and the node follows again a second
//! later, as it does after a start that the daemon refuses or does not
//! answer. Each follow starts with a listing, which the gate counts whatever
//! its revision.

use std::sync::Arc;

use control_core::halt::{HaltGate, HaltState};
use control_core::sync::wait_for;
use peppygen::NodeRunner;

/// Follows the fleet into `gate` until the node stops.
pub async fn follow(runner: Arc<NodeRunner>, gate: HaltGate) {
    control_core::follow_fleet_changes!(runner, gate, |_edge| std::future::ready(())).await;
}

/// While `gate` reads the stack halted, asks the daemon whether it still
/// halts a move of this node's robot and counts the answer in the gate, so
/// a goal sent after a clear the follow has not given yet is admitted. A
/// check with no answer leaves the gate as it reads.
pub fn confirm_halt(runner: &NodeRunner, gate: &HaltGate) {
    if !matches!(gate.state(), HaltState::Halted { .. }) {
        return;
    }
    let _edge = wait_for(control_core::confirm_fleet_halt!(*runner, gate));
}
