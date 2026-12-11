//! The halt of the stack, which the status line shows. The panel follows
//! robot_leases' `changes` on its daemon target `fleet` into control_core's
//! [`HaltGate`] (`control_core::follow_fleet_changes!`), and the owner gets the
//! gate's state after each feedback and each end of a follow.
//!
//! The panel holds and refuses nothing itself: the backbone holds the robot
//! while the stack is halted and refuses each move with `halted`, which
//! reaches the status line as the move's failure.

use std::future::Future;
use std::sync::Arc;

use control_core::halt::HaltGate;
use peppygen::NodeRunner;
use tokio::sync::mpsc;

use crate::owner::Feedback;

/// The follow of `changes` until the node stops, which hands the owner the
/// state of the halt gate after each feedback and after each end of a
/// follow.
pub fn run(
    runner: Arc<NodeRunner>,
    feedback: mpsc::Sender<Feedback>,
) -> peppygen::Result<impl Future<Output = ()> + Send + use<>> {
    let gate = HaltGate::default();
    let shown = gate.clone();
    control_core::follow_fleet_changes!(runner, gate, move |_edge| {
        let feedback = feedback.clone();
        let state = shown.state();
        async move {
            let _ = feedback.send(Feedback::Halt(state)).await;
        }
    })
}
