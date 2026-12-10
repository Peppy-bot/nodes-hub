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
    let _edge = gate.follow(FeedEvent::Lost);
    show(gate, feedback).await;
    let _ = goal.cancel_goal(CALL_TIMEOUT).await;
}

/// Folds each feedback of `goal` into `gate` and hands the owner the gate's
/// state after it, until a read fails: the error of that read.
async fn forward(
    goal: &mut changes::ActionHandle,
    gate: &HaltGate,
    feedback: &mpsc::Sender<Feedback>,
) -> peppygen::Error {
    loop {
        match goal.on_next_feedback_message().await {
            Ok(message) => fold(gate, &message),
            Err(e) => return e,
        }
        show(gate, feedback).await;
    }
}

/// Folds the change `message` gives into `gate`. A feedback whose change
/// robot_leases does not name is logged and changes nothing. The panel shows
/// the gate's state, so the edge of the hold goes unused.
fn fold(gate: &HaltGate, message: &changes::FeedbackMessage) {
    let listing = &message.listing;
    match FeedEvent::parse(
        &message.change,
        message.revision,
        listing.halted,
        &listing.halted_by,
    ) {
        Ok(event) => {
            let _edge = gate.follow(event);
        }
        Err(unknown) => warn!("{unknown}"),
    }
}

/// Hands the owner the state of `gate`.
async fn show(gate: &HaltGate, feedback: &mpsc::Sender<Feedback>) {
    let _ = feedback.send(Feedback::Halt(gate.state())).await;
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use control_core::halt::HaltState;
    use control_core::robot_leases::UnknownChangeKind;
    use peppygen::consumed_actions::fleet::changes::RobotLeasesChangesActionFeedbackMessageListing as Listing;
    use tracing::field::Field;
    use tracing_subscriber::Layer;
    use tracing_subscriber::layer::{Context, SubscriberExt};

    use super::*;

    const BY: &str = "mcp_inst";

    /// Keeps the message of each event logged under it.
    #[derive(Clone, Default)]
    struct Kept(Arc<Mutex<Vec<String>>>);

    impl<S: tracing::Subscriber> Layer<S> for Kept {
        fn on_event(&self, event: &tracing::Event<'_>, _context: Context<'_, S>) {
            let mut message = String::new();
            event.record(&mut |field: &Field, value: &dyn std::fmt::Debug| {
                if field.name() == "message" {
                    message = format!("{value:?}");
                }
            });
            self.0.lock().unwrap().push(message);
        }
    }

    /// A feedback of `change` at `revision` whose listing is halted by `by`,
    /// and holds nothing else.
    fn feedback_of(change: &str, revision: u64, by: Option<&str>) -> changes::FeedbackMessage {
        changes::FeedbackMessage {
            change: change.to_owned(),
            robot: String::new(),
            revision,
            listing: Listing {
                version: String::new(),
                core_node: String::new(),
                launcher: String::new(),
                halted: by.is_some(),
                halted_by: by.unwrap_or_default().to_owned(),
                robots: Vec::new(),
                leases: Vec::new(),
                options: Vec::new(),
                documents: Vec::new(),
                nodes: Vec::new(),
            },
        }
    }

    /// Folds `message` into `gate` under a subscriber of its own: the
    /// messages the fold logged.
    fn logged_folding(gate: &HaltGate, message: &changes::FeedbackMessage) -> Vec<String> {
        let kept = Kept::default();
        let subscriber = tracing_subscriber::registry().with(kept.clone());
        tracing::subscriber::with_default(subscriber, || fold(gate, message));
        kept.0.lock().unwrap().clone()
    }

    // The one test of this binary that reaches the warn folds on this thread
    // under a subscriber of its own.
    #[test]
    fn a_feedback_of_a_change_robot_leases_does_not_name_is_logged_and_changes_nothing() {
        let gate = HaltGate::default();
        assert!(logged_folding(&gate, &feedback_of("listing", 3, None)).is_empty());
        assert_eq!(gate.state(), HaltState::Clear);

        let logged = logged_folding(&gate, &feedback_of("halt", 4, Some(BY)));
        assert_eq!(
            logged,
            [UnknownChangeKind("halt".to_owned()).to_string()],
            "the change it does not name is logged"
        );
        assert_eq!(gate.state(), HaltState::Clear, "and changes nothing");

        assert!(logged_folding(&gate, &feedback_of("halt_start", 4, Some(BY))).is_empty());
        assert_eq!(
            gate.state(),
            HaltState::Halted { by: BY.to_owned() },
            "a change it names, of the same revision, counts"
        );
    }
}
