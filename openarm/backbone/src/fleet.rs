//! The backbone's side of the fleet: its follow of robot_leases' `changes`
//! into the halt gate, the `check_move` that confirms a halt before a goal
//! is refused for it, and the changes of the fleet hold that the
//! coordination loop acts on. The backbone holds no lease.
//!
//! From its setup the node keeps one `changes` goal on the daemon target
//! `fleet`, and each feedback steps the gate ([`FeedEvent`]). When the goal
//! ends, the gate loses its listing and holds the robot. The node follows
//! again [`RETRY`] after the end, or after a start that the daemon does not
//! take, and each new follow starts at its listing.
//!
//! Each write of the gate that starts or ends the hold sends a
//! [`HoldChange`] to the coordination loop: it ends every move at the start
//! of the hold and wipes the streamed commands at its end. The writes and
//! their sends take one lock, so each change carries the state that its
//! write left.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use control_core::halt::{FeedEvent, HaltGate, HaltState, HoldEdge, MoveCheck};
use control_core::latched_log::LatchedLog;
use control_core::move_slot::MoveSlot;
use control_core::sync::{lock_ignoring_poison, wait_for};
use peppygen::consumed_actions::fleet::changes;
use peppygen::consumed_services::fleet::check_move;
use peppygen::{DEFAULT_FEEDBACK_BOUND, NodeRunner};
use tokio::sync::mpsc;
use tracing::warn;

/// How long a call of the daemon may take: the start of a follow, its
/// cancel and a move check. The 2 s that the fleet's other clients wait for
/// the daemon (waldo_commander's `CALL_TIMEOUT`, xr_commander's
/// `call_timeout_s`).
const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the node waits after a follow ends, or after a start that the
/// daemon did not take, before it follows again: waldo_commander's `RETRY`.
const RETRY: Duration = Duration::from_secs(1);

/// A start or an end of the fleet hold, as the coordination loop acts on it.
#[derive(Debug, PartialEq, Eq)]
pub enum HoldChange {
    /// The hold starts, for this reason, which names the halt or the
    /// missing listing.
    Entered(String),
    /// The hold ends.
    Cleared,
}

/// The node's halt gate, which its goal handlers and its coordination loop
/// read, with the sender of the changes of its hold. Clones share one gate.
#[derive(Clone)]
pub struct FleetHold {
    gate: HaltGate,
    /// The sender of each change of the hold to the loop, locked across each
    /// write of the gate and the send of its change.
    changes: Arc<Mutex<mpsc::UnboundedSender<HoldChange>>>,
}

impl FleetHold {
    /// A hold with no listing, which holds the robot, and the receiver of
    /// its changes, for the coordination loop.
    pub fn new() -> (Self, mpsc::UnboundedReceiver<HoldChange>) {
        let (changes, received) = mpsc::unbounded_channel();
        let hold = Self {
            gate: HaltGate::default(),
            changes: Arc::new(Mutex::new(changes)),
        };
        (hold, received)
    }

    /// The gate, which the coordination loop reads at each take of a goal
    /// and each read of a leader's stream.
    pub fn gate(&self) -> &HaltGate {
        &self.gate
    }

    /// Resolves at the first listing of the feed.
    pub async fn first_listing(&self) {
        self.gate.first_listing().await;
    }

    /// The state of the hold that admits or refuses a goal: while the gate
    /// reads the stack halted, the state after the daemon's move check
    /// ([`FleetHold::confirm_with`]), so a goal sent after a clear that the
    /// feed has not given yet is admitted; else the gate's state. Waits for
    /// the daemon from synchronous code, as a goal decider is.
    pub fn confirmed(&self, runner: &NodeRunner) -> HaltState {
        let state = self.gate.state();
        if !matches!(state, HaltState::Halted { .. }) {
            return state;
        }
        self.confirm_with(wait_for(ask_check_move(runner)))
    }

    /// The gate's state after the move check `check` counts, `None` for a
    /// check that gave no answer, which leaves the state as it is.
    fn confirm_with(&self, check: Option<MoveCheck>) -> HaltState {
        if let Some(check) = check {
            self.write(|gate| gate.confirm(check));
        }
        self.gate.state()
    }

    /// Counts `event` of the feed.
    fn follow(&self, event: FeedEvent) {
        self.write(|gate| gate.follow(event));
    }

    /// Writes the gate by `write`, and sends the change of the hold that the
    /// write's edge makes, carrying the reason of a hold that starts.
    fn write(&self, write: impl FnOnce(&HaltGate) -> Option<HoldEdge>) {
        let changes = lock_ignoring_poison(&self.changes);
        let Some(edge) = write(&self.gate) else {
            return;
        };
        let change = match edge {
            HoldEdge::Entered => HoldChange::Entered(
                self.gate
                    .state()
                    .hold_reason()
                    .expect("no other write runs while this one holds the lock"),
            ),
            HoldEdge::Cleared => HoldChange::Cleared,
        };
        // The loop is gone only once the node stops.
        let _ = changes.send(change);
    }
}

/// Why an admitted goal ends as the coordination loop takes it, `None` for a
/// goal that starts: the stop that came since its admission
/// ([`MoveSlot::take_stop`]), or else the fleet hold, while `fleet_hold` holds
/// the robot.
pub fn ended_at_take(move_slot: &MoveSlot, fleet_hold: &HaltGate) -> Option<String> {
    move_slot
        .take_stop()
        .or_else(|| fleet_hold.state().hold_reason())
}

/// The daemon's answer to whether this node may move its robot, asked on
/// the robot of its own instance, `None` when it gives none: no answer in
/// [`CALL_TIMEOUT`], an error reply, or a refusal of a kind that
/// robot_leases does not name.
async fn ask_check_move(runner: &NodeRunner) -> Option<MoveCheck> {
    let instance = runner.processor().bound_instance_id().to_owned();
    let asked = check_move::Request::new(Some(instance), None);
    let daemon = check_move::bound_producer(runner);
    let answer = check_move::poll(runner, daemon, CALL_TIMEOUT, asked)
        .await
        .inspect_err(|e| warn!("the move check of the fleet gave no answer: {e}"))
        .ok()?
        .data;
    let refusal = answer.refusal.as_ref().map(|r| r.failure_kind.as_str());
    MoveCheck::parse(answer.revision, refusal)
        .inspect_err(|unknown| warn!("{unknown}"))
        .ok()
}

/// Follows the fleet into `hold` until the node stops ([`follow_once`]),
/// following again [`RETRY`] after each follow ends.
pub async fn follow(runner: Arc<NodeRunner>, hold: FleetHold) {
    let stopping = runner.cancellation_token().clone();
    let starts = LatchedLog::warn("the follow of the fleet");
    loop {
        tokio::select! {
            () = stopping.cancelled() => return,
            () = follow_once(&runner, &hold, &starts) => {}
        }
        tokio::select! {
            () = stopping.cancelled() => return,
            () = tokio::time::sleep(RETRY) => {}
        }
    }
}

/// One follow of `changes`: each feedback steps `hold` until the goal ends,
/// then the hold loses its listing and the goal is cancelled. A start that
/// the daemon does not take is noted on `starts` and loses nothing: the
/// gate had no listing before it.
async fn follow_once(runner: &NodeRunner, hold: &FleetHold, starts: &LatchedLog) {
    let daemon = changes::bound_producer(runner);
    let fired =
        changes::ActionHandle::fire_goal(runner, daemon, CALL_TIMEOUT, DEFAULT_FEEDBACK_BOUND)
            .await;
    let mut goal = match fired {
        Err(e) => return starts.failure(e),
        Ok(goal) => goal,
    };
    if let Some(refusal) = &goal.refusal {
        return starts.failure(&refusal.message);
    }
    starts.success();
    let ended = read_feed(&mut goal, hold).await;
    hold.follow(FeedEvent::Lost);
    warn!("the follow of the fleet ended, and the robot holds until the next listing: {ended}");
    if let Err(e) = goal.cancel_goal(CALL_TIMEOUT).await {
        warn!("the ended follow of the fleet could not be cancelled: {e}");
    }
}

/// Steps `hold` by each feedback of `goal` ([`follow_feedback`]) until a
/// read fails, and gives the error of that read.
async fn read_feed(goal: &mut changes::ActionHandle, hold: &FleetHold) -> peppygen::Error {
    loop {
        match goal.on_next_feedback_message().await {
            Ok(feedback) => follow_feedback(hold, &feedback),
            Err(e) => return e,
        }
    }
}

/// Steps `hold` by one feedback of `changes`. A change that robot_leases
/// does not name is logged and steps nothing: the feed goes on.
fn follow_feedback(hold: &FleetHold, feedback: &changes::FeedbackMessage) {
    let listing = &feedback.listing;
    match FeedEvent::parse(
        &feedback.change,
        feedback.revision,
        listing.halted,
        &listing.halted_by,
    ) {
        Ok(event) => hold.follow(event),
        Err(unknown) => warn!("{unknown}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::halt::{HaltReading, halt_reason};
    use control_core::robot_leases::MoveRefusalKind;

    const BY: &str = "mcp_inst";

    fn reading(revision: u64, halted_by: Option<&str>) -> HaltReading {
        HaltReading {
            revision,
            halted_by: halted_by.map(str::to_owned),
        }
    }

    fn check(revision: u64, refusal: Option<MoveRefusalKind>) -> MoveCheck {
        MoveCheck { revision, refusal }
    }

    fn halted() -> HaltState {
        HaltState::Halted { by: BY.to_owned() }
    }

    /// Every change the loop has received so far, in order.
    fn received(changes: &mut mpsc::UnboundedReceiver<HoldChange>) -> Vec<HoldChange> {
        std::iter::from_fn(|| changes.try_recv().ok()).collect()
    }

    /// Each start of the hold reaches the loop with its reason, each end as
    /// such, and a write that keeps the hold sends nothing.
    #[test]
    fn each_start_and_end_of_the_hold_reaches_the_loop_once() {
        let (hold, mut changes) = FleetHold::new();
        hold.follow(FeedEvent::Listing(reading(1, None)));
        hold.follow(FeedEvent::Change(reading(2, None)));
        hold.follow(FeedEvent::Change(reading(3, Some(BY))));
        hold.follow(FeedEvent::Change(reading(4, Some(BY))));
        hold.follow(FeedEvent::Lost);
        hold.follow(FeedEvent::Listing(reading(1, None)));
        hold.follow(FeedEvent::Lost);
        assert_eq!(
            received(&mut changes),
            [
                HoldChange::Cleared,
                HoldChange::Entered(halt_reason(BY)),
                HoldChange::Cleared,
                HoldChange::Entered(control_core::halt::NO_LISTING_REASON.to_owned()),
            ]
        );
    }

    /// The feedback of `change` at `revision`, its listing halted by
    /// `halted_by`, or not halted for `None`.
    fn feedback(change: &str, revision: u64, halted_by: Option<&str>) -> changes::FeedbackMessage {
        changes::FeedbackMessage {
            change: change.to_owned(),
            robot: String::new(),
            revision,
            listing: changes::RobotLeasesChangesActionFeedbackMessageListing {
                version: "unknown".to_owned(),
                core_node: "core".to_owned(),
                launcher: "tests".to_owned(),
                halted: halted_by.is_some(),
                halted_by: halted_by.unwrap_or_default().to_owned(),
                robots: Vec::new(),
                leases: Vec::new(),
                options: Vec::new(),
                documents: Vec::new(),
                nodes: Vec::new(),
            },
        }
    }

    /// A change that robot_leases does not name is logged and steps nothing:
    /// the listing stands, and the feed's next change counts.
    #[test]
    fn a_change_robot_leases_does_not_name_steps_nothing() {
        let (hold, mut changes) = FleetHold::new();
        follow_feedback(&hold, &feedback("listing", 1, None));
        follow_feedback(&hold, &feedback("halt_pause", 2, Some(BY)));
        assert_eq!(hold.gate().state(), HaltState::Clear);
        follow_feedback(&hold, &feedback("halt_start", 3, Some(BY)));
        assert_eq!(
            received(&mut changes),
            [HoldChange::Cleared, HoldChange::Entered(halt_reason(BY))]
        );
    }

    /// A check that reads the stack clear after the halt the feed gave ends
    /// the hold, and the loop hears it; a check refused halted, and a check
    /// with no answer, keep the hold.
    #[test]
    fn a_confirm_that_reads_the_stack_clear_ends_the_hold_and_none_keeps_it() {
        let (hold, mut changes) = FleetHold::new();
        hold.follow(FeedEvent::Listing(reading(3, Some(BY))));
        assert_eq!(hold.confirm_with(None), halted());
        assert_eq!(
            hold.confirm_with(Some(check(4, Some(MoveRefusalKind::Halted)))),
            halted()
        );
        assert_eq!(received(&mut changes), []);
        assert_eq!(
            hold.confirm_with(Some(check(5, Some(MoveRefusalKind::Leased)))),
            HaltState::Clear,
            "a leased robot is no halted stack"
        );
        assert_eq!(received(&mut changes), [HoldChange::Cleared]);
        hold.follow(FeedEvent::Change(reading(5, Some(BY))));
        assert_eq!(
            hold.gate().state(),
            HaltState::Clear,
            "a halt the check read past ends nothing"
        );
    }
}
