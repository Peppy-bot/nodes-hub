//! The halt of the stack, which the status line shows. The panel follows
//! robot_leases' `changes` on its daemon target `fleet`: each feedback gives
//! the fleet listing after a change, control_core's [`HaltGate`] folds it,
//! and the owner gets the gate's state after each one. When the follow ends
//! or fails, the gate has no listing, and the panel follows again after
//! [`RETRY`].
//!
//! The panel holds and refuses nothing itself: the backbone holds the robot
//! while the stack is halted and refuses each move with `halted`, which
//! reaches the status line as the move's failure.

use std::sync::Arc;
use std::time::Duration;

use control_core::halt::{FeedEvent, HaltGate};
use control_core::latched_log::LatchedLog;
use control_core::time::sleep_unless_cancelled;
use peppygen::consumed_actions::fleet::changes;
use peppygen::{DEFAULT_FEEDBACK_BOUND, NodeRunner};
use peppylib::messaging::ProducerRef;
use peppylib::runtime::CancellationToken;
use tokio::sync::mpsc;
use tracing::warn;

use crate::owner::Feedback;

/// How long the daemon may take to answer the start or the cancel of a
/// follow.
const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the panel waits before it follows `changes` again.
const RETRY: Duration = Duration::from_secs(1);

/// Follows `changes` until the node stops, handing the owner the state of
/// the halt gate after each feedback and after each end of a follow.
pub async fn run(
    runner: Arc<NodeRunner>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    let gate = HaltGate::default();
    let daemon = changes::bound_producer(&runner).clone();
    let failing = LatchedLog::warn("the follow of the fleet's changes");
    loop {
        let followed = follow_once(&runner, &daemon, &gate, &feedback, &failing);
        let stopped = tokio::select! {
            () = token.cancelled() => true,
            () = followed => false,
        };
        if stopped || !sleep_unless_cancelled(RETRY, token.cancelled()).await {
            return;
        }
    }
}

/// One follow of `changes`: it fires the goal, forwards each feedback until
/// the goal ends, then counts the feed lost and cancels the goal, which a
/// goal that ended answers with nothing to cancel.
async fn follow_once(
    runner: &NodeRunner,
    daemon: &ProducerRef,
    gate: &HaltGate,
    feedback: &mpsc::Sender<Feedback>,
    failing: &LatchedLog,
) {
    let mut goal = match changes::ActionHandle::fire_goal(
        runner,
        daemon,
        CALL_TIMEOUT,
        DEFAULT_FEEDBACK_BOUND,
    )
    .await
    {
        Err(e) => {
            failing.failure(format!("the daemon did not start it: {e}"));
            return;
        }
        Ok(goal) => goal,
    };
    if let Some(refusal) = &goal.refusal {
        failing.failure(format!("the daemon refused it: {refusal}"));
        return;
    }
    failing.success();
    let ended = forward(&mut goal, gate, feedback).await;
    failing.failure(format!("the goal ended: {ended}"));
    report(gate, FeedEvent::Lost, feedback).await;
    let _ = goal.cancel_goal(CALL_TIMEOUT).await;
}

/// Folds each feedback of `goal` into `gate` and hands the owner the gate's
/// state after it, until a read fails: the error of that read. A feedback
/// whose change robot_leases does not name changes nothing.
async fn forward(
    goal: &mut changes::ActionHandle,
    gate: &HaltGate,
    feedback: &mpsc::Sender<Feedback>,
) -> peppygen::Error {
    loop {
        let message = match goal.on_next_feedback_message().await {
            Ok(message) => message,
            Err(e) => return e,
        };
        let listing = &message.listing;
        match FeedEvent::parse(
            &message.change,
            message.revision,
            listing.halted,
            &listing.halted_by,
        ) {
            Ok(event) => report(gate, event, feedback).await,
            Err(unknown) => warn!("{unknown}"),
        }
    }
}

/// Folds `event` into `gate` and hands the owner the gate's state after it.
/// The panel shows the state, so the edge of the hold goes unused.
async fn report(gate: &HaltGate, event: FeedEvent, feedback: &mpsc::Sender<Feedback>) {
    let _edge = gate.follow(event);
    let _ = feedback.send(Feedback::Halt(gate.state())).await;
}
