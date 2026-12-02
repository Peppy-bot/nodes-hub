//! The admission of a move_lift goal, in lift_motion's order ([`admit`]): the
//! values it takes, the lift's limits and the time of the move, the lift's
//! and the base's sensing, each as its loop judged it last ([`LiftStatus`],
//! [`BaseStatus`]), the goals of the arms and the grippers and the hold of the
//! base, and the lift's own slot last, so robot_stop marks only a goal
//! admitted whole. An admitted goal carries every hold it took and the claim
//! of the lift's slot, the claim last, so it frees last.

use arm_control_core::actions::MoveSlots;
use arm_control_core::lift::{LIFT_GOAL_RUNS, LiftRequest, LiftState, LiftStatus};
use arm_control_core::robot::{ARMS, arm_name, gripper_name};
use arm_control_core::settle::Settle;
use base_control_core::status::BaseStatus;
use control_core::move_seconds::{MAX_MOVE_DURATION_S, MoveSeconds};
use control_core::move_slot::{Busy, MoveSlot, SlotRelease};
use control_core::positive_finite::PositiveFinite;
use peppygen::exposed_actions::lift_motion::move_lift::{self, Failure, FailureKind};
use robot_description::{ArmId, PerArm};
use tokio::sync::watch;

use crate::lift::LiftModel;

/// How far (m) a target may lie outside the lift's limits and run at the
/// nearer limit: lift_motion's margin, so a measured position sent back runs.
pub const LIMIT_MARGIN_M: f64 = 0.001;

/// The refusal while another goal of lift_motion runs.
const LIFT_GOAL_BUSY: &str =
    "another goal of lift_motion runs on the lift: wait for it to end, then retry";
/// The refusal while the lift's sensing is silent.
const LIFT_SILENT: &str = "the lift's position sensing is silent: retry once lift_states reports";
/// The refusal while the base's sensing is silent.
const BASE_SILENT: &str = "the base's motion sensing is silent: retry once base_states reports";

/// What a move_lift goal's admission reads: the lift, its measurements and
/// its status, which the coordination loop writes each tick, the lift's slot,
/// the arms' and the grippers' slots, and the base's state and slot.
#[derive(Clone)]
pub struct LiftAdmission {
    pub lift: std::sync::Arc<LiftModel>,
    pub measured: watch::Receiver<Option<LiftState>>,
    pub lift_status: LiftStatus,
    pub lift_slot: MoveSlot,
    pub arm_slots: MoveSlots,
    pub gripper_slots: MoveSlots,
    pub base: BaseStatus,
    pub base_slot: MoveSlot,
}

/// A move_lift goal admitted: its request and the releases of every hold and
/// claim it took, the lift's claim last.
pub struct Admitted {
    pub request: LiftRequest,
    pub claims: Vec<SlotRelease>,
}

/// The refusal of `kind` in `message`.
fn refused(kind: FailureKind, message: impl Into<String>) -> Failure {
    Failure::new(kind, message)
}

/// The refusal by the slot of `limb` that `busy` holds: in the limb's words
/// while a goal of its own holds it, and in the holder's words otherwise.
fn limb_busy(limb: &str, busy: Busy) -> Failure {
    let words =
        busy.words("a goal of limb_motion or postures runs on it: wait for it to end, then retry");
    refused(FailureKind::PreconditionFailed, format!("{limb}: {words}"))
}

/// Hold the slot of the limb on each arm, `slots` the arms' or the grippers',
/// `name` the limb's name, in arm order, each by [`LIFT_GOAL_RUNS`].
fn hold_limbs(
    slots: &MoveSlots,
    name: fn(ArmId) -> &'static str,
) -> Result<Vec<SlotRelease>, Failure> {
    PerArm::<(), ARMS>::ids()
        .map(|arm| {
            slots[arm]
                .hold(LIFT_GOAL_RUNS)
                .map_err(|busy| limb_busy(name(arm), busy))
        })
        .collect()
}

/// Admit the move_lift goal `data` at `now_ns` on the runtime clock, or refuse
/// it, in lift_motion's order:
/// 1. `rejected`: a duration or a settle timeout outside 0 to 60 s, a settle
///    tolerance that is not positive, a target that is not finite;
/// 2. a target up to [`LIMIT_MARGIN_M`] outside the lift's limits runs at the
///    nearer limit, and one farther out is `rejected`, naming it and both
///    limits;
/// 3. a move from the lift's newest measurement, fresh or not, that its
///    max_velocity cannot run within 60 s is `rejected`, giving its time;
/// 4. `resource_unavailable`: the runtime clock gives no time, the lift's
///    sensing is silent, as the coordination loop judged it on its last tick
///    and so before its first ([`LiftStatus::reports`]), the base's sensing is
///    silent ([`BaseStatus::reports`]);
/// 5. `precondition_failed`: another goal of lift_motion runs, and a goal of
///    an arm, then of a gripper, holds its limb, naming the limb;
/// 6. the base's hold ([`BaseStatus::hold`]): `leader_streaming` while the
///    leader of drive_link streams, and `precondition_failed` while the base
///    moves or a goal of base_motion holds it;
/// 7. the claim of the lift's slot.
///
/// A refusal drops every hold it took.
pub fn admit(
    data: &move_lift::GoalRequestData,
    admission: &LiftAdmission,
    now_ns: Result<i64, String>,
) -> Result<Admitted, Failure> {
    let rejected = |message: String| refused(FailureKind::Rejected, message);
    let duration = MoveSeconds::from_wire("duration_s", data.duration_s).map_err(rejected)?;
    let settle_timeout =
        MoveSeconds::from_wire("settle_timeout_s", data.settle_timeout_s).map_err(rejected)?;
    let tolerance = PositiveFinite::parse_field("settle_tolerance_m", data.settle_tolerance_m)
        .map_err(rejected)?;
    let target = data.joint_position;
    if !target.is_finite() {
        return Err(rejected(format!(
            "joint_position must be a finite number of meters, got {target}"
        )));
    }
    let lift = admission.lift.lift();
    let (lower, upper) = (lift.lower, lift.upper);
    if target < lower - LIMIT_MARGIN_M || target > upper + LIMIT_MARGIN_M {
        return Err(rejected(format!(
            "joint_position {target} m lies outside the lift's limits, {lower} to {upper} m"
        )));
    }
    let target = target.clamp(lower, upper);
    let newest = *admission.measured.borrow();
    if let Some(newest) = newest {
        let time_s = (target - newest.position).abs() / lift.max_velocity;
        if time_s > MAX_MOVE_DURATION_S {
            return Err(rejected(format!(
                "the move from {} m to {target} m takes {time_s} s at the lift's max_velocity of \
                 {} m/s, over {MAX_MOVE_DURATION_S} s",
                newest.position, lift.max_velocity
            )));
        }
    }
    let unavailable = |message: &str| refused(FailureKind::ResourceUnavailable, message);
    let now_ns = now_ns.map_err(|why| unavailable(&why))?;
    if !admission.lift_status.reports() {
        return Err(unavailable(LIFT_SILENT));
    }
    if !admission.base.reports() {
        return Err(unavailable(BASE_SILENT));
    }
    if admission.lift_slot.is_claimed() {
        return Err(refused(FailureKind::PreconditionFailed, LIFT_GOAL_BUSY));
    }
    let mut claims = hold_limbs(&admission.arm_slots, arm_name)?;
    claims.extend(hold_limbs(&admission.gripper_slots, gripper_name)?);
    let base_hold = admission
        .base
        .hold(now_ns, &admission.base_slot, LIFT_GOAL_RUNS)
        .map_err(|failure| {
            let (kind, message) = failure.for_member(FailureKind::parse);
            refused(kind, message)
        })?;
    claims.push(base_hold);
    let lift_claim = admission
        .lift_slot
        .claim()
        .map_err(|_| refused(FailureKind::PreconditionFailed, LIFT_GOAL_BUSY))?;
    claims.push(lift_claim);
    Ok(Admitted {
        request: LiftRequest {
            target,
            duration: duration.duration(),
            settle: Settle {
                tolerance: tolerance.get(),
                timeout: settle_timeout.duration(),
            },
        },
        claims,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use std::time::{Duration, SystemTime};

    use arm_control_core::test_support::lift_status;
    use robot_description::RobotDescription;

    use crate::test_rig::MODEL;

    /// The time the tests read on the runtime clock (ns).
    const NOW_NS: i64 = 2_000_000_000;

    /// The platform's lift.
    fn platform_lift() -> Arc<LiftModel> {
        let model = robot_description::model(MODEL).expect("the bundled platform");
        let lift = RobotDescription::parse(model.urdf(), model.srdf())
            .expect("the platform's description")
            .lift()
            .expect("the platform's lift reads")
            .expect("the platform has a lift");
        Arc::new(LiftModel::of(lift).expect("the platform's lift runs"))
    }

    /// A stamp 10 s ahead of [`NOW_NS`] (ns).
    const AHEAD_NS: i64 = NOW_NS + 10_000_000_000;

    /// The admission of a lift that measured `measured` at `stamp_ns` and
    /// whose status the loop wrote `lift_reports`, on a base whose sensing has
    /// not reported.
    fn admission(measured: Option<(f64, i64)>, lift_reports: bool) -> LiftAdmission {
        let state = measured.map(|(position, stamp_ns)| LiftState {
            position,
            velocity: 0.0,
            timestamp: SystemTime::UNIX_EPOCH
                + Duration::from_nanos(u64::try_from(stamp_ns).expect("a stamp after the epoch")),
        });
        LiftAdmission {
            lift: platform_lift(),
            measured: watch::channel(state).1,
            lift_status: lift_status(lift_reports),
            lift_slot: MoveSlot::default(),
            arm_slots: PerArm::from_fn(|_| MoveSlot::default()),
            gripper_slots: PerArm::from_fn(|_| MoveSlot::default()),
            base: BaseStatus::default(),
            base_slot: MoveSlot::default(),
        }
    }

    fn goal(joint_position: f64) -> move_lift::GoalRequestData {
        move_lift::GoalRequestData {
            joint_position,
            duration_s: 0.0,
            settle_tolerance_m: 0.001,
            settle_timeout_s: 11.1,
        }
    }

    /// The kind and the message of the refusal of `data`, admitted at
    /// [`NOW_NS`] on `admission`.
    fn refusal(
        data: move_lift::GoalRequestData,
        admission: &LiftAdmission,
    ) -> (FailureKind, String) {
        let refused = admit(&data, admission, Ok(NOW_NS))
            .err()
            .expect("the goal is refused");
        (refused.kind, refused.message)
    }

    // A value the goal does not take is rejected, each by its field.
    #[test]
    fn a_value_the_goal_does_not_take_is_rejected() {
        let reporting = admission(Some((0.1, NOW_NS)), true);
        for (data, field) in [
            (
                move_lift::GoalRequestData {
                    duration_s: 61.0,
                    ..goal(0.2)
                },
                "duration_s",
            ),
            (
                move_lift::GoalRequestData {
                    settle_timeout_s: -1.0,
                    ..goal(0.2)
                },
                "settle_timeout_s",
            ),
            (
                move_lift::GoalRequestData {
                    settle_tolerance_m: 0.0,
                    ..goal(0.2)
                },
                "settle_tolerance_m",
            ),
            (goal(f64::NAN), "joint_position"),
        ] {
            let (kind, message) = refusal(data, &reporting);
            assert_eq!(kind, FailureKind::Rejected, "{field}");
            assert!(message.contains(field), "{field}: {message}");
        }
    }

    // A target past lift_motion's margin is rejected naming it and both
    // limits.
    #[test]
    fn a_target_past_the_margin_is_rejected_naming_the_limits() {
        assert_eq!(
            refusal(goal(0.352), &admission(Some((0.1, NOW_NS)), true)),
            (
                FailureKind::Rejected,
                "joint_position 0.352 m lies outside the lift's limits, 0 to 0.35 m".to_string()
            )
        );
    }

    // The runtime clock with no time, the lift's silence and the base's are
    // each resource_unavailable, in that order, and a target within the
    // margin passes the checks of values before them. The lift is silent as
    // its status reads: with its newest measurement stamped 10 s ahead of the
    // clock, and with none.
    #[test]
    fn the_clock_then_the_lifts_silence_then_the_bases_are_unavailable() {
        let reporting = admission(Some((0.1, NOW_NS)), true);
        let no_time = admit(&goal(0.3505), &reporting, Err("no time".to_string()))
            .err()
            .expect("a clock of no time");
        assert_eq!(
            (no_time.kind, no_time.message.as_str()),
            (FailureKind::ResourceUnavailable, "no time")
        );
        for silent in [
            admission(Some((0.1, AHEAD_NS)), false),
            admission(None, false),
        ] {
            assert_eq!(
                refusal(goal(0.2), &silent),
                (FailureKind::ResourceUnavailable, LIFT_SILENT.to_string())
            );
        }
        assert_eq!(
            refusal(goal(0.3505), &reporting),
            (FailureKind::ResourceUnavailable, BASE_SILENT.to_string())
        );
        assert!(
            !reporting.lift_slot.is_claimed(),
            "a refusal claims nothing"
        );
        assert!(
            reporting.arm_slots.iter().all(|slot| !slot.is_claimed()),
            "a refusal holds no arm"
        );
    }
}
