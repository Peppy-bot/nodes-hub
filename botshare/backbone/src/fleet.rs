//! The node's side of robot_stop's fleet hold: the follow of the daemon
//! target `fleet`'s `changes`, whose feedback is the fleet listing and then
//! the listing after each change, into the halt gate (control_core's
//! [`HaltGate`]), and the `check_move` a goal handler asks before it refuses
//! a goal with `halted`.
//!
//! The node follows `changes` from its start. When the follow ends, the gate
//! loses its listing, so the base holds, and the node follows again at once;
//! a start that the daemon refuses or does not answer is asked again after
//! [`RETRY`]. Each follow starts with a listing, which the gate counts
//! whatever its revision.

use std::sync::Arc;
use std::time::Duration;

use control_core::halt::{FeedEvent, HaltGate, HaltState, HoldEdge, MoveCheck};
use control_core::latched_log::LatchedLog;
use control_core::sync::wait_for;
use peppygen::consumed_actions::fleet::changes;
use peppygen::consumed_services::fleet::check_move;
use peppygen::{DEFAULT_FEEDBACK_BOUND, NodeRunner, ProducerRef};
use peppylib::runtime::CancellationToken;
use tracing::{info, warn};

/// How long a call of the fleet may take: the 2 s of waldo_commander's and
/// xr_commander's calls of the fleet.
const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the node waits before it starts a follow again after a start
/// that failed: the 1 s of waldo_commander's goals of the fleet.
const RETRY: Duration = Duration::from_secs(1);

/// Logs `edge`, an edge of the hold of `gate` that a write gave: the hold's
/// reason at its start, and its end.
fn log_edge(edge: Option<HoldEdge>, gate: &HaltGate) {
    match edge {
        Some(HoldEdge::Entered) => {
            let reason = gate.state().hold_reason().unwrap_or_default();
            warn!("the base holds in the fleet hold: {reason}");
        }
        Some(HoldEdge::Cleared) => info!("the fleet hold of the base ends"),
        None => {}
    }
}

/// `work`'s output, or `None` once the node stops first.
async fn until_stopped<T>(
    stopping: &CancellationToken,
    work: impl Future<Output = T>,
) -> Option<T> {
    tokio::select! {
        () = stopping.cancelled() => None,
        done = work => Some(done),
    }
}

/// Counts each feedback of `goal` in `gate` until the follow ends, then
/// the loss of the feed, and cancels the goal, which a follow that ended on
/// the node's side leaves running.
async fn follow_until_its_end(mut goal: changes::ActionHandle, gate: &HaltGate) {
    let ended = loop {
        let feedback = match goal.on_next_feedback_message().await {
            Ok(feedback) => feedback,
            Err(e) => break e,
        };
        let listing = &feedback.listing;
        match FeedEvent::parse(
            &feedback.change,
            feedback.revision,
            listing.halted,
            &listing.halted_by,
        ) {
            Ok(event) => log_edge(gate.follow(event), gate),
            Err(unknown) => warn!("the follow of the fleet: {unknown}"),
        }
    };
    warn!("the follow of the fleet ended: {ended}");
    log_edge(gate.follow(FeedEvent::Lost), gate);
    if let Err(e) = goal.cancel_goal(CALL_TIMEOUT).await {
        warn!("the ended follow of the fleet could not be cancelled: {e}");
    }
}

/// A follow of the fleet that the daemon accepted, or why it did not start.
async fn start_follow(
    runner: &NodeRunner,
    daemon: &ProducerRef,
) -> Result<changes::ActionHandle, String> {
    let goal =
        changes::ActionHandle::fire_goal(runner, daemon, CALL_TIMEOUT, DEFAULT_FEEDBACK_BOUND)
            .await
            .map_err(|e| e.to_string())?;
    if let Some(refusal) = &goal.refusal {
        return Err(format!("the daemon refused it: {}", refusal.message));
    }
    Ok(goal)
}

/// Follows the fleet into `gate` until the node stops: each feedback of a
/// follow, then the loss of the feed when it ends, after which the node
/// follows again at once, and again after [`RETRY`] while a start fails.
pub async fn follow(runner: Arc<NodeRunner>, gate: HaltGate) {
    let stopping = runner.cancellation_token().clone();
    let daemon = changes::bound_producer(&runner).clone();
    let starting = LatchedLog::warn("starting the follow of the fleet");
    loop {
        let Some(started) = until_stopped(&stopping, start_follow(&runner, &daemon)).await else {
            return;
        };
        let waited = match started {
            Ok(goal) => {
                starting.success();
                until_stopped(&stopping, follow_until_its_end(goal, &gate)).await
            }
            Err(why) => {
                starting.failure(why);
                until_stopped(&stopping, tokio::time::sleep(RETRY)).await
            }
        };
        if waited.is_none() {
            return;
        }
    }
}

/// The daemon's answer whether this node's robot may move, or `None` when
/// it gives none: asked by the node's instance, which names its robot.
async fn check(runner: &NodeRunner) -> Option<MoveCheck> {
    let daemon = check_move::bound_producer(runner);
    let instance = runner.processor().bound_instance_id().to_owned();
    let asked = check_move::Request::new(Some(instance), None);
    let answer = match check_move::poll(runner, daemon, CALL_TIMEOUT, asked).await {
        Ok(answer) => answer.data,
        Err(e) => {
            warn!("the fleet's check_move gave no answer: {e}");
            return None;
        }
    };
    let kind = answer
        .refusal
        .as_ref()
        .map(|refusal| refusal.failure_kind.as_str());
    MoveCheck::parse(answer.revision, kind)
        .inspect_err(|unknown| warn!("the fleet's check_move: {unknown}"))
        .ok()
}

/// While `gate` reads the stack halted, asks the daemon whether it still
/// halts a move of this node's robot and counts the answer in the gate, so
/// a goal sent after a clear the follow has not given yet is admitted. A
/// check with no answer leaves the gate as it reads.
pub fn confirm_halt(runner: &NodeRunner, gate: &HaltGate) {
    if !matches!(gate.state(), HaltState::Halted { .. }) {
        return;
    }
    let Some(answer) = wait_for(check(runner)) else {
        return;
    };
    log_edge(gate.confirm(answer), gate);
}
