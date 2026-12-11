//! The backbone's side of the fleet: control_core's follow of robot_leases'
//! `changes` into the halt gate and its `check_move` confirm, run on this
//! node's `fleet` target, and the changes of the fleet hold that the
//! coordination loop acts on. The backbone holds no lease.
//!
//! Each start and each end of the hold that the follow or a confirm gives
//! reaches the loop as a [`HoldChange`], numbered by the count of the
//! changes made up to it. The loop acts on the changes at the start of its
//! next tick, and takes a goal by the gate as it reads it then
//! ([`HoldReader::take`]): the move of a goal it takes keeps the count of
//! the changes made before the take, so the start of a hold ends only the
//! moves taken before it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use control_core::halt::{HaltGate, HaltState, HoldEdge};
use control_core::move_slot::MoveSlot;
use control_core::sync::{lock_ignoring_poison, wait_for};
use peppygen::NodeRunner;
use tokio::sync::mpsc;

/// A start or an end of the fleet hold, as the coordination loop acts on
/// it: its edge, and the count of the changes made up to it, itself
/// included.
#[derive(Debug, PartialEq, Eq)]
pub struct HoldChange {
    pub edge: HoldEdge,
    pub made: u64,
}

/// The node's halt gate, which its goal handlers and its coordination loop
/// read, with the count of the changes of its hold and their sender to the
/// loop. Clones share one gate.
#[derive(Clone)]
pub struct FleetHold {
    gate: HaltGate,
    made: Arc<AtomicU64>,
    /// The sender of each change to the loop, locked across the count and
    /// the send of each, so the loop takes the changes in the order of their
    /// counts.
    changes: Arc<Mutex<mpsc::UnboundedSender<HoldChange>>>,
}

impl FleetHold {
    /// A hold with no listing, which holds the robot, and the receiver of
    /// its changes, for the coordination loop.
    pub fn new() -> (Self, mpsc::UnboundedReceiver<HoldChange>) {
        let (changes, received) = mpsc::unbounded_channel();
        let hold = Self {
            gate: HaltGate::default(),
            made: Arc::new(AtomicU64::new(0)),
            changes: Arc::new(Mutex::new(changes)),
        };
        (hold, received)
    }

    /// The gate.
    pub fn gate(&self) -> &HaltGate {
        &self.gate
    }

    /// What the coordination loop reads of the hold.
    pub fn reader(&self) -> HoldReader {
        HoldReader {
            gate: self.gate.clone(),
            made: self.made.clone(),
        }
    }

    /// The state of the hold that admits or refuses a goal: while the gate
    /// reads the stack halted, the state after the daemon's move check
    /// (`control_core::confirm_fleet_halt!`), so a goal sent after a clear
    /// that the follow has not given yet is admitted; else the gate's state.
    /// Waits for the daemon from synchronous code, as a goal decider is.
    pub fn confirmed(&self, runner: &NodeRunner) -> HaltState {
        let state = self.gate.state();
        if !matches!(state, HaltState::Halted { .. }) {
            return state;
        }
        self.send(wait_for(control_core::confirm_fleet_halt!(
            runner, self.gate
        )));
        self.gate.state()
    }

    /// Sends `edge`, a start or an end of the hold that a write of the gate
    /// gave, to the loop, counted after the write.
    fn send(&self, edge: Option<HoldEdge>) {
        let Some(edge) = edge else {
            return;
        };
        let changes = lock_ignoring_poison(&self.changes);
        let made = self.made.fetch_add(1, Ordering::SeqCst) + 1;
        // The loop is gone only once the node stops.
        let _ = changes.send(HoldChange { edge, made });
    }
}

/// What the coordination loop reads of the fleet hold: whether it holds the
/// robot, and at each take of a goal, the reason that ends the goal or the
/// count of the changes made before the take.
#[derive(Clone)]
pub struct HoldReader {
    gate: HaltGate,
    made: Arc<AtomicU64>,
}

impl HoldReader {
    /// A reader of `gate` that `made` changes of the hold were counted on:
    /// the hold of the unit tests.
    #[cfg(test)]
    pub fn counted(gate: HaltGate, made: u64) -> Self {
        Self {
            gate,
            made: Arc::new(AtomicU64::new(made)),
        }
    }

    /// Whether the hold holds the robot now.
    pub fn holds(&self) -> bool {
        self.gate.holds()
    }

    /// A take of a goal now: the count of the changes made before it, which
    /// the goal's move keeps, or the reason of the hold, which ends the goal
    /// unstarted. The count is read before the gate, and a change is counted
    /// after its write of the gate, so a move that the gate let start before
    /// a hold keeps a count below the hold's.
    pub fn take(&self) -> Result<u64, String> {
        let made = self.made.load(Ordering::SeqCst);
        self.gate.state().hold_reason().map_or(Ok(made), Err)
    }
}

/// The take of an admitted goal by the coordination loop: the count of the
/// changes of the hold made before it ([`HoldReader::take`]), which the
/// goal's move keeps, or the reason that ends the goal unstarted: the stop
/// that came since its admission ([`MoveSlot::take_stop`]), or else the
/// fleet hold, while it holds the robot.
pub fn take_goal(move_slot: &MoveSlot, hold: &HoldReader) -> Result<u64, String> {
    move_slot.take_stop().map_or_else(|| hold.take(), Err)
}

/// Follows the fleet into `hold`'s gate until the node stops
/// (`control_core::follow_fleet_changes!`), sending each start and end of
/// the hold to the loop.
pub async fn follow(runner: Arc<NodeRunner>, hold: FleetHold) {
    let gate = hold.gate.clone();
    control_core::follow_fleet_changes!(runner, gate, move |edge| {
        hold.send(edge);
        std::future::ready(())
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::halt::{FeedEvent, HaltReading, NO_LISTING_REASON, halt_reason};

    const BY: &str = "mcp_inst";

    fn listing(halted_by: Option<&str>) -> FeedEvent {
        FeedEvent::Listing(HaltReading {
            revision: 1,
            halted_by: halted_by.map(str::to_owned),
        })
    }

    /// Each change reaches the loop counted in the order it was sent, a
    /// write that keeps the hold sends nothing, and a take reads the count
    /// of the changes made before it.
    #[test]
    fn each_change_reaches_the_loop_counted_and_a_take_reads_the_count() {
        let (hold, mut changes) = FleetHold::new();
        let reader = hold.reader();
        assert_eq!(reader.take(), Err(NO_LISTING_REASON.to_owned()));
        hold.send(hold.gate.follow(listing(None)));
        assert_eq!(reader.take(), Ok(1));
        hold.send(hold.gate.follow(FeedEvent::Lost));
        hold.send(hold.gate.follow(listing(Some(BY))));
        assert_eq!(reader.take(), Err(halt_reason(BY)));
        let received: Vec<_> = std::iter::from_fn(|| changes.try_recv().ok()).collect();
        assert_eq!(
            received,
            [
                HoldChange {
                    edge: HoldEdge::Cleared,
                    made: 1
                },
                HoldChange {
                    edge: HoldEdge::Entered(HaltState::NoListing),
                    made: 2
                },
            ]
        );
    }

    /// A stop since a goal's admission ends it ahead of the hold, and a take
    /// on a robot the hold lets move gives the count.
    #[test]
    fn a_take_ends_a_goal_for_its_stop_ahead_of_the_hold() {
        let (hold, _changes) = FleetHold::new();
        let slot = MoveSlot::default();
        let _goal = slot.claim().expect("a free slot");
        slot.stop_unstarted("stopped: the operator asked");
        assert_eq!(
            take_goal(&slot, &hold.reader()),
            Err("stopped: the operator asked".to_owned())
        );
        assert_eq!(
            take_goal(&slot, &hold.reader()),
            Err(NO_LISTING_REASON.to_owned())
        );
        hold.send(hold.gate.follow(listing(None)));
        assert_eq!(take_goal(&slot, &hold.reader()), Ok(1));
    }
}
