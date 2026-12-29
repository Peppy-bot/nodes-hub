//! The actions and services a caller reaches the limbs through. Each move
//! goal is admitted here (validated, held to robot_stop's fleet hold, then
//! its limb claimed) and handed to the
//! planner or the coordinator that runs it; a posture goal also waits for the
//! shares of the limbs it moves and ends with their one result, and an
//! execute_joint_path goal for the share of each of its arms
//! ([`collect_ends`]); the stop and the plan check ask the coordinator and
//! answer what it says. The contact gap every arm goal names is parsed here,
//! the times and the tolerances every move goal names by control_core's
//! parses ([`MoveSeconds`](control_core::move_seconds::MoveSeconds),
//! [`PositiveFinite::parse_field`]), and each action's own fields in its
//! module.

pub mod arm;
pub mod gripper;
pub mod path;
pub mod postures;
pub mod stop;

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use control_core::halt::HaltState;
use control_core::move_slot::{MoveSlot, SlotRelease};
use control_core::positive_finite::PositiveFinite;
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use tokio::sync::mpsc;

use crate::failure::{ARM_BUSY, Failure, FailureKind, GRIPPER_BUSY};
use crate::goal_queue::Cancellable;
use crate::robot::{ARMS, LIMBS};
use crate::settle::ContactGap;
use crate::streams::LeaderActivity;

/// How long the plan check and the grasp measurement of a posture wait for
/// the coordinator's answer before they give an error: many ticks of the
/// slowest control rate, so only a loop that has stopped ticking runs it out.
const COORDINATOR_REPLY_TIMEOUT: Duration = Duration::from_secs(5);

/// The name an ask of the coordinator gives it in its errors
/// ([`ask_loop`](control_core::asking::ask_loop)).
const COORDINATOR: &str = "coordinator";

/// Parse the `contact_gap_m` of an arm goal off the wire: absent for no
/// contact check, a positive finite number of meters for a gap, or the
/// refusal.
fn contact_gap_from_wire(value: Option<f64>) -> Result<ContactGap, String> {
    PositiveFinite::parse_optional_field("contact_gap_m", value, "no contact check")
        .map(|gap_m| gap_m.map_or(ContactGap::NONE, ContactGap::of))
}

/// The words of the refusals of a move on one kind of limb.
struct LimbWords {
    /// The name of the limb of this kind on an arm.
    limb: fn(ArmId) -> &'static str,
    /// The follower of the limb delivers no fresh state: before its first
    /// state, or after it stopped.
    no_fresh_state: &'static str,
    /// A leader streams the limb: the leader has it until its stream stops.
    leader_streaming: &'static str,
    /// The limb executes another move.
    busy: &'static str,
}

/// The refusals of an arm goal, and of a plan check.
const ARM_WORDS: LimbWords = LimbWords {
    limb: |arm| LIMBS.arm_name(arm),
    no_fresh_state: "no fresh follower state to anchor the move from",
    leader_streaming: "a leader is streaming arm commands; release the headset's grip, switch off the browser panel's stream, or stop the leader node, then retry",
    busy: ARM_BUSY,
};

/// The refusals of a gripper goal.
const GRIPPER_WORDS: LimbWords = LimbWords {
    limb: |arm| LIMBS.gripper_name(arm),
    no_fresh_state: "no fresh gripper state to anchor the move from",
    leader_streaming: "a leader is streaming gripper commands; release the headset's grip, switch off the browser panel's stream, or stop the leader node, then retry",
    busy: GRIPPER_BUSY,
};

/// Whether robot_stop's fleet hold lets a goal or a plan check through, by
/// `hold`, the state of the hold as the daemon confirmed it
/// ([`FleetHold::confirmed`](crate::fleet::FleetHold::confirmed)): the
/// refusal of a holding state ([`HaltState::refusal`]), `halted` while the
/// stack is halted and `resource_unavailable` while the backbone has no
/// fleet listing.
fn check_fleet_hold(hold: &HaltState) -> Result<(), Failure> {
    hold.refusal().map_or(Ok(()), |refusal| {
        Err(Failure::new(refusal.kind.into(), refusal.message))
    })
}

/// Whether a limb can take a move now, by its follower's freshness and its
/// leader's stream:
/// - its follower delivers no fresh state: `resource_unavailable`;
/// - a leader streams it: `leader_streaming`.
fn check_limb_free(fresh: bool, streaming: bool, words: &LimbWords) -> Result<(), Failure> {
    if !fresh {
        return Err(Failure::new(
            FailureKind::ResourceUnavailable,
            words.no_fresh_state,
        ));
    }
    if streaming {
        return Err(Failure::new(
            FailureKind::LeaderStreaming,
            words.leader_streaming,
        ));
    }
    Ok(())
}

/// Claim the move slot of the limb on each arm of `arms`, in their order,
/// `move_slots` being the slots of the arms or of the grippers: the release
/// of each claim in that order, or the first arm whose slot another move
/// holds. A refusal drops the releases of the claims before it, so it never
/// leaves a slot held.
fn claim_slots(
    arms: &[ArmId],
    move_slots: &PerArm<MoveSlot, ARMS>,
) -> Result<Vec<SlotRelease>, ArmId> {
    arms.iter()
        .map(|&arm| move_slots[arm].claim().ok_or(arm))
        .collect()
}

/// Admit a move on one limb at `now`: [`check_fleet_hold`] of `hold`, then
/// [`check_limb_free`], then claim the limb's move slot, or
/// `precondition_failed` while the limb executes another move. The goal
/// carries the release of the claim, and the move that runs it then.
fn admit_limb(
    hold: &HaltState,
    fresh: &AtomicBool,
    leader: &LeaderActivity,
    move_slot: &MoveSlot,
    words: &LimbWords,
    now: Instant,
) -> Result<SlotRelease, Failure> {
    check_fleet_hold(hold)?;
    check_limb_free(fresh.load(Ordering::Acquire), leader.streaming(now), words)?;
    move_slot
        .claim()
        .ok_or_else(|| Failure::new(FailureKind::PreconditionFailed, words.busy))
}

/// What `work` gives, the cancel of `goal` cancelling `cancelled`, which its
/// shares watch, while it runs.
async fn relaying_cancel<T>(
    goal: &impl Cancellable,
    cancelled: &CancellationToken,
    work: impl Future<Output = T>,
) -> T {
    let mut work = std::pin::pin!(work);
    tokio::select! {
        output = &mut work => return output,
        () = goal.cancelled() => cancelled.cancel(),
    }
    work.await
}

/// The ends the shares of a goal report on `ends`, once `pending` have
/// reported or every share's sender is gone.
async fn collect_ends<T>(pending: usize, ends: &mut mpsc::Receiver<T>) -> Vec<T> {
    let mut received = Vec::with_capacity(pending);
    while received.len() < pending
        && let Some(end) = ends.recv().await
    {
        received.push(end);
    }
    received
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{LEFT, RIGHT, active_turn, contact_gap_refusal};
    use peppylib::testing::MockTurns;

    /// A limb with no fresh state is unavailable whatever its leader does;
    /// a fresh limb a leader streams is the leader's.
    #[test]
    fn a_limb_is_refused_by_its_state_first_then_by_its_leader() {
        let refused = |kind, message: &str| Err(Failure::new(kind, message));
        assert_eq!(
            check_limb_free(false, true, &ARM_WORDS),
            refused(FailureKind::ResourceUnavailable, ARM_WORDS.no_fresh_state)
        );
        assert_eq!(
            check_limb_free(true, true, &GRIPPER_WORDS),
            refused(FailureKind::LeaderStreaming, GRIPPER_WORDS.leader_streaming)
        );
        assert_eq!(check_limb_free(true, false, &ARM_WORDS), Ok(()));
    }

    /// A free limb is claimed until the release its admission gives drops; a
    /// second move on it is refused busy, and a refused move claims nothing.
    #[test]
    fn admitting_a_move_claims_the_limb_once() {
        let fresh = AtomicBool::new(true);
        let idle = LeaderActivity::default();
        let move_slot = MoveSlot::default();
        let now = Instant::now();
        let release = admit_limb(
            &HaltState::Clear,
            &fresh,
            &idle,
            &move_slot,
            &ARM_WORDS,
            now,
        )
        .expect("a free limb");
        assert!(move_slot.is_claimed(), "the move holds the limb");
        assert_eq!(
            admit_limb(
                &HaltState::Clear,
                &fresh,
                &idle,
                &move_slot,
                &ARM_WORDS,
                now
            )
            .err(),
            Some(Failure::new(FailureKind::PreconditionFailed, ARM_BUSY))
        );
        drop(release);
        assert!(!move_slot.is_claimed(), "the release frees the limb");

        let stale = AtomicBool::new(false);
        let free = MoveSlot::default();
        assert_eq!(
            admit_limb(&HaltState::Clear, &stale, &idle, &free, &ARM_WORDS, now)
                .err()
                .map(|f| f.kind),
            Some(FailureKind::ResourceUnavailable)
        );
        assert!(!free.is_claimed(), "a refusal claims nothing");
    }

    /// A limb its leader streams is free for a goal at the end of the leader's
    /// turn, however short a time ago its last command came.
    #[tokio::test]
    async fn a_limb_is_free_at_the_end_of_its_leaders_turn() {
        let fresh = AtomicBool::new(true);
        let move_slot = MoveSlot::default();
        let now = Instant::now();
        let turns = MockTurns::default();
        let streamed = LeaderActivity::default();
        streamed.note(now, turns.start("leader").await);
        let admit = || {
            admit_limb(
                &HaltState::Clear,
                &fresh,
                &streamed,
                &move_slot,
                &ARM_WORDS,
                now,
            )
        };
        assert_eq!(
            admit().err().map(|f| f.kind),
            Some(FailureKind::LeaderStreaming)
        );
        turns.end().await;
        assert!(admit().is_ok(), "no leader has the arm");
    }

    /// The fleet hold refuses a goal ahead of every check of its limb: with
    /// `halted`, naming who halted the stack, and with
    /// `resource_unavailable` while the backbone has no fleet listing; a
    /// refused goal claims nothing.
    #[test]
    fn the_fleet_hold_refuses_a_goal_before_its_limb_is_checked() {
        let stale = AtomicBool::new(false);
        let now = Instant::now();
        let streamed = LeaderActivity::default();
        streamed.note(now, active_turn());
        let move_slot = MoveSlot::default();
        let halted = HaltState::Halted {
            by: "mcp_inst".to_string(),
        };
        assert_eq!(
            admit_limb(&halted, &stale, &streamed, &move_slot, &ARM_WORDS, now).err(),
            Some(Failure::new(
                FailureKind::Halted,
                "the stack is halted by mcp_inst until peppy stack clear-halt"
            ))
        );
        assert_eq!(
            admit_limb(
                &HaltState::NoListing,
                &stale,
                &streamed,
                &move_slot,
                &GRIPPER_WORDS,
                now
            )
            .err(),
            Some(Failure::new(
                FailureKind::ResourceUnavailable,
                control_core::halt::NO_LISTING_REASON
            ))
        );
        assert!(!move_slot.is_claimed(), "a refusal claims nothing");
        assert_eq!(check_fleet_hold(&HaltState::Clear), Ok(()));
    }

    /// The claims of a goal on several limbs come back in their order; a busy
    /// limb refuses the goal, naming it, and frees the limbs claimed before it.
    #[test]
    fn claiming_the_slots_of_a_goal_frees_them_all_on_a_busy_one() {
        let move_slots = PerArm::<MoveSlot, ARMS>::from_fn(|_| MoveSlot::default());
        let both = claim_slots(&[LEFT, RIGHT], &move_slots).expect("free slots");
        assert_eq!(both.len(), 2);
        assert!(move_slots.iter().all(MoveSlot::is_claimed));
        drop(both);
        let _busy = move_slots[RIGHT].claim().expect("a free slot");
        assert_eq!(claim_slots(&[LEFT, RIGHT], &move_slots).err(), Some(RIGHT));
        assert!(
            !move_slots[LEFT].is_claimed(),
            "the refusal frees the left arm"
        );
    }

    use hegel::TestCase;
    use hegel::generators as gs;

    // A contact gap off the wire is a positive finite number of meters,
    // carried as that gap; every other value is refused.
    #[hegel::test]
    fn a_contact_gap_is_accepted_exactly_when_positive_and_finite(tc: TestCase) {
        let value: f64 = tc.draw(gs::floats());
        match contact_gap_from_wire(Some(value)) {
            Ok(gap) => {
                let parsed = PositiveFinite::parse(value).expect("an accepted gap is positive");
                assert_eq!(gap, ContactGap::of(parsed));
            }
            Err(refusal) => {
                assert!(!(value.is_finite() && value > 0.0), "{value} m was refused");
                assert_eq!(refusal, contact_gap_refusal(value));
            }
        }
    }

    /// An absent contact gap asks for no contact check, its placeholder 0 is
    /// refused with the words that say to leave it out, and a gap in meters
    /// is that gap.
    #[test]
    fn an_absent_contact_gap_asks_for_no_contact_check_and_its_placeholder_is_refused() {
        assert_eq!(contact_gap_from_wire(None), Ok(ContactGap::NONE));
        for placeholder in [0.0, -0.0] {
            assert_eq!(
                contact_gap_from_wire(Some(placeholder)),
                Err(contact_gap_refusal(placeholder)),
                "gap {placeholder}"
            );
        }
        let gap = PositiveFinite::parse(0.005).expect("a positive gap");
        assert_eq!(contact_gap_from_wire(Some(0.005)), Ok(ContactGap::of(gap)));
        for bad in [-1e-9, -0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                contact_gap_from_wire(Some(bad)).is_err(),
                "gap {bad} must be refused"
            );
        }
    }
}
