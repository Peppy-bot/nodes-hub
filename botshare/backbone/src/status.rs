//! What the goal handlers place and admit a goal on: the halt gate, which
//! the follow of the fleet and the handlers' checks of the daemon write;
//! whether the wheels report, when the leader's newest setpoint arrived,
//! whether the base comes to rest from an earlier goal and the odometry the
//! robot's tree places by, all written by the control loop; and the base's
//! move slot. A goal handler claims the slot when it admits a goal, at the
//! time the admission read; the goal releases it when it ends.

use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::drive_link;
use control_core::halt::{HaltGate, HaltState, NO_LISTING_REASON, halt_reason};
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::sync::lock_ignoring_poison;

use crate::failure::{Failure, FailureKind};

const WHEELS_SILENT: &str = "the base's wheels are silent: retry once base_states reports";
const NO_ODOMETRY: &str = "the base's odometry has no report yet: retry once base_states reports";
const LEADER_STREAMS: &str = "the leader of drive_link streams to the base: stop the leader, or wait until 0.5 s pass after its last setpoint, then retry";
const GOAL_RUNS: &str =
    "the base runs another goal, or still comes to rest from one: wait for it to end, then retry";

#[derive(Debug, Default)]
struct BaseStatusState {
    wheels_report: bool,
    /// When the leader's newest setpoint arrived on the node's clock (ns),
    /// followed or dropped.
    setpoint_ns: Option<i64>,
    /// The odometry_start_timestamp of the transform odom to base_footprint
    /// the robot's tree took last, ahead of the base_states that reports it:
    /// the odometry a goal is placed by. `None` before the first base_states.
    odometry_start: Option<SystemTime>,
    /// Whether the base comes to rest from an earlier goal: from the end of a
    /// goal that ended while the limiter's command was not 0, completed,
    /// cancelled or failed, until the command reaches 0 or the odometry
    /// starts over, whose hold stops the base.
    resting: bool,
}

/// The refusal of a goal while `hold` holds the base: `halted` while the
/// stack is halted, and `resource_unavailable` while the node has no fleet
/// listing, each with the hold's reason; `None` while the stack is clear.
fn hold_refusal(hold: HaltState) -> Option<Failure> {
    match hold {
        HaltState::Clear => None,
        HaltState::Halted { by } => Some(Failure::new(FailureKind::Halted, halt_reason(&by))),
        HaltState::NoListing => Some(Failure::new(
            FailureKind::ResourceUnavailable,
            NO_LISTING_REASON,
        )),
    }
}

/// The base's state as the goal handlers read it. Clones share it.
#[derive(Clone, Debug)]
pub struct BaseStatus {
    state: Arc<Mutex<BaseStatusState>>,
    gate: HaltGate,
}

impl BaseStatus {
    /// The status of a base that `gate` holds in robot_stop's fleet hold.
    pub fn new(gate: HaltGate) -> Self {
        Self {
            state: Arc::default(),
            gate,
        }
    }

    /// The halt gate that holds the base in robot_stop's fleet hold.
    pub fn gate(&self) -> &HaltGate {
        &self.gate
    }

    /// The odometry_start_timestamp of the odometry the robot's tree places
    /// by now. Read before a goal's placement, it names the odometry that
    /// placement used, or one before it.
    pub fn odometry_start(&self) -> Option<SystemTime> {
        lock_ignoring_poison(&self.state).odometry_start
    }

    /// Admit a goal at `now_ns` (`None` while the clock reads no time),
    /// placed by the odometry `placed_by` names
    /// ([`BaseStatus::odometry_start`]), and claim `slot` for it from then, or
    /// the refusal, in base_motion's order: the halt gate holds the base
    /// (`halted` while the stack is halted, `resource_unavailable` with no
    /// fleet listing), the wheels are silent, or base_states has reported
    /// none of their odometry yet (`resource_unavailable`), the leader
    /// streams, as drive_link defines it (`leader_streaming`), the base comes
    /// to rest from an earlier goal, or another goal holds the slot, running
    /// or coming to rest (`precondition_failed`).
    pub fn admit(
        &self,
        now_ns: Option<i64>,
        placed_by: Option<SystemTime>,
        slot: &MoveSlot,
    ) -> Result<Admitted, Failure> {
        if let Some(refusal) = hold_refusal(self.gate.state()) {
            return Err(refusal);
        }
        let state = lock_ignoring_poison(&self.state);
        let Some(now_ns) = now_ns.filter(|_| state.wheels_report) else {
            return Err(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT,
            ));
        };
        let Some(odometry_start) = placed_by else {
            return Err(Failure::new(FailureKind::ResourceUnavailable, NO_ODOMETRY));
        };
        if drive_link::LEADER_STREAM.streams(state.setpoint_ns, now_ns) {
            return Err(Failure::new(FailureKind::LeaderStreaming, LEADER_STREAMS));
        }
        if state.resting {
            return Err(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS));
        }
        let Some(release) = slot.claim() else {
            return Err(Failure::new(FailureKind::PreconditionFailed, GOAL_RUNS));
        };
        Ok(Admitted {
            _release: release,
            admitted_ns: now_ns,
            odometry_start,
        })
    }

    /// The robot's tree took the transform odom to base_footprint of the
    /// odometry whose odometry_start_timestamp is `start`.
    pub fn set_odometry_start(&self, start: SystemTime) {
        lock_ignoring_poison(&self.state).odometry_start = Some(start);
    }

    pub fn set_wheels_report(&self, report: bool) {
        lock_ignoring_poison(&self.state).wheels_report = report;
    }

    /// A setpoint of the leader arrived at `received_ns`.
    pub fn note_setpoint(&self, received_ns: i64) {
        lock_ignoring_poison(&self.state).setpoint_ns = Some(received_ns);
    }

    /// The base's clock went back to `now_ns`: the leader's newest setpoint,
    /// when it came after it, takes `now_ns` as its time, as the follower's
    /// does ([`crate::follower::Follower::clock_went_back`]).
    pub fn clock_went_back(&self, now_ns: i64) {
        let mut state = lock_ignoring_poison(&self.state);
        state.setpoint_ns = state.setpoint_ns.map(|received_ns| received_ns.min(now_ns));
    }

    /// Whether the base comes to rest from an earlier goal.
    pub fn set_resting(&self, resting: bool) {
        lock_ignoring_poison(&self.state).resting = resting;
    }
}

/// An admitted goal: the release of the move slot it holds, which frees the
/// slot on every end of the goal and when the goal never reaches the control
/// loop, the time it was admitted at, and the odometry it was placed by.
pub struct Admitted {
    _release: SlotRelease,
    admitted_ns: i64,
    odometry_start: SystemTime,
}

impl Admitted {
    /// When the admission admitted the goal, on the node's clock (ns).
    pub fn admitted_ns(&self) -> i64 {
        self.admitted_ns
    }

    /// The odometry_start_timestamp of the odometry the goal was placed by.
    pub fn odometry_start(&self) -> SystemTime {
        self.odometry_start
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::halt::{FeedEvent, HaltReading};

    use crate::test_rig::clear_gate;

    /// The odometry_start_timestamp of an odometry the base reported.
    const REPORTED: Option<SystemTime> = Some(SystemTime::UNIX_EPOCH);

    fn kind(admitted: Result<Admitted, Failure>) -> Option<FailureKind> {
        admitted.err().map(|failure| failure.kind)
    }

    /// The halt gate refuses a goal ahead of every other check, the wheels'
    /// silence among them: with `resource_unavailable` while the node has no
    /// fleet listing, and with `halted` while the stack is halted, each
    /// message saying why and until when.
    #[test]
    fn a_goal_is_refused_by_the_fleet_hold_ahead_of_every_other_check() {
        let gate = control_core::halt::HaltGate::default();
        let (status, slot) = (BaseStatus::new(gate.clone()), MoveSlot::default());
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                "the backbone has no fleet listing: it holds the robot until the daemon answers"
            ))
        );
        let reading = |revision, halted_by: Option<&str>| HaltReading {
            revision,
            halted_by: halted_by.map(str::to_string),
        };
        let _ = gate.follow(FeedEvent::Listing(reading(1, Some("mcp_inst"))));
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::Halted,
                "the stack is halted by mcp_inst until peppy fleet clear-halt"
            ))
        );
        let _ = gate.follow(FeedEvent::Change(reading(2, None)));
        assert_eq!(
            status.admit(Some(1_000), REPORTED, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT
            )),
            "the wheels come next"
        );
        status.set_wheels_report(true);
        assert!(status.admit(Some(1_000), REPORTED, &slot).is_ok());
    }

    #[test]
    fn a_goal_is_refused_by_the_wheels_first_then_the_leader_then_the_goal() {
        let (status, slot) = (BaseStatus::new(clear_gate()), MoveSlot::default());
        let (streaming_ns, free_ns) = (
            1_000 + drive_link::WINDOW_NS,
            1_000 + drive_link::WINDOW_NS + 1,
        );
        status.note_setpoint(1_000);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::ResourceUnavailable)
        );
        status.set_wheels_report(true);
        assert_eq!(
            kind(status.admit(None, REPORTED, &slot)),
            Some(FailureKind::ResourceUnavailable)
        );
        assert_eq!(
            kind(status.admit(Some(streaming_ns), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "the leader streams until more than 0.5 s pass"
        );
        let claim = status
            .admit(Some(free_ns), REPORTED, &slot)
            .expect("the base is free");
        assert_eq!(claim.admitted_ns(), free_ns);
        assert!(slot.is_claimed(), "the admitted goal holds the slot");
        assert_eq!(
            kind(status.admit(Some(free_ns), REPORTED, &slot)),
            Some(FailureKind::PreconditionFailed)
        );
        drop(claim);
        assert!(!slot.is_claimed(), "the dropped release frees the slot");
    }

    // A goal placed before base_states reported an odometry, while the wheels
    // report, is refused for the odometry's missing report, and one on silent
    // wheels for their silence; an admitted goal names the odometry its
    // handler read before placing it, whatever odometry the tree places by at
    // its admission.
    #[test]
    fn a_goal_is_admitted_on_the_odometry_its_handler_read_before_placing_it() {
        let (status, slot) = (BaseStatus::new(clear_gate()), MoveSlot::default());
        assert_eq!(
            status.admit(Some(1_000), None, &slot).err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                WHEELS_SILENT
            ))
        );
        status.set_wheels_report(true);
        assert_eq!(status.odometry_start(), None);
        assert_eq!(
            status
                .admit(Some(1_000), status.odometry_start(), &slot)
                .err(),
            Some(Failure::new(FailureKind::ResourceUnavailable, NO_ODOMETRY))
        );
        let placed_by = SystemTime::UNIX_EPOCH;
        status.set_odometry_start(placed_by + std::time::Duration::from_nanos(1));
        let claim = status
            .admit(Some(1_000), Some(placed_by), &slot)
            .expect("the base is free");
        assert_eq!(claim.odometry_start(), placed_by);
    }

    #[test]
    fn a_setpoint_after_a_clock_that_went_back_streams_from_the_new_time() {
        let (status, slot) = (BaseStatus::new(clear_gate()), MoveSlot::default());
        status.set_wheels_report(true);
        status.note_setpoint(2_000);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "a setpoint later than the time streams"
        );
        status.clock_went_back(1_000);
        let streaming_ns = 1_000 + drive_link::WINDOW_NS;
        assert_eq!(
            kind(status.admit(Some(streaming_ns), REPORTED, &slot)),
            Some(FailureKind::LeaderStreaming),
            "the stream lasts 0.5 s from the new time"
        );
        assert!(
            status
                .admit(Some(streaming_ns + 1), REPORTED, &slot)
                .is_ok(),
            "then the leader streams no more"
        );
    }

    #[test]
    fn a_base_coming_to_rest_from_an_earlier_goal_refuses_a_goal() {
        let (status, slot) = (BaseStatus::new(clear_gate()), MoveSlot::default());
        status.set_wheels_report(true);
        status.set_resting(true);
        assert_eq!(
            kind(status.admit(Some(1_000), REPORTED, &slot)),
            Some(FailureKind::PreconditionFailed)
        );
        status.set_resting(false);
        assert!(
            status.admit(Some(1_000), REPORTED, &slot).is_ok(),
            "the base rests"
        );
    }
}
