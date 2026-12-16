//! Drive policy for the gripper motor: what one tick's status requires of
//! the follow loop. The arm follower's policy sized down to one motor, so
//! both ends of the robot respond to a limp motor the same way.

use std::time::Instant;

use control_core::motor_health::{NOT_DRIVING_ESCALATE_AFTER, NotDriving, is_silent};
use openarm_can::{GripperState, MotorStatus};
use tracing::warn;

/// What one tick's motor status requires of the follow loop.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Continue,
    /// The motor reports Disabled without a fault: send a re-enable this tick.
    Reenable,
    HardFault(String),
}

/// Classify the motor's `state` of the tick at `now` against the not-driving
/// stretch, which this advances (warning at the onset).
///
/// A decoded fault stops the node immediately, stale or not: it can only
/// stop the node, which is the safe direction. "Not driving" covers the
/// same three states as the arm: the motor reports Disabled, reports a
/// status nibble without a defined meaning (such a frame cannot confirm the
/// motor is driving), or is silent ([`is_silent`], so the cached status is not a
/// measurement and is disregarded). Each earns a re-enable only where that is
/// the answer, Disabled, and escalates to a hard fault once the motor has been
/// not driving for [`NOT_DRIVING_ESCALATE_AFTER`] without a break.
pub(crate) fn assess(state: &GripperState, not_driving: &mut NotDriving, now: Instant) -> Verdict {
    let status = state.status;
    if let Some(kind) = status.fault() {
        return Verdict::HardFault(format!("motor fault: {}", kind.name()));
    }

    let silent = is_silent(state.decoded_at, now);
    let drive_state = status.drive_state(silent);
    if not_driving.observe(drive_state.is_driving(), now) {
        warn!("motor {}: not driving", drive_state.words());
    }

    if not_driving.escalates(now) {
        return Verdict::HardFault(format!(
            "motor not driving for {NOT_DRIVING_ESCALATE_AFTER:?}, currently {}",
            drive_state.words()
        ));
    }

    match status {
        MotorStatus::Disabled if !silent => Verdict::Reenable,
        _ => Verdict::Continue,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use control_core::motor_health::STATE_STALE_AFTER;
    use openarm_can::FaultKind;

    /// A state of `status`, decoded at `decoded_at`.
    fn reported(status: MotorStatus, decoded_at: Instant) -> GripperState {
        GripperState {
            status,
            decoded_at: Some(decoded_at),
            ..Default::default()
        }
    }

    /// The reason the node stops for at [`NOT_DRIVING_ESCALATE_AFTER`] of ticks
    /// that each decode `status`, each tick before then giving `before`.
    fn escalation(status: MotorStatus, before: Verdict) -> String {
        let start = Instant::now();
        let mut not_driving = NotDriving::default();
        let mut tick = |at| assess(&reported(status, at), &mut not_driving, at);
        for tenth in 0..10 {
            let at = start + NOT_DRIVING_ESCALATE_AFTER / 10 * tenth;
            assert_eq!(tick(at), before);
        }
        match tick(start + NOT_DRIVING_ESCALATE_AFTER) {
            Verdict::HardFault(reason) => reason,
            other => panic!("a motor that is not driving must escalate, got {other:?}"),
        }
    }

    #[test]
    fn a_fault_stops_the_node_immediately_and_names_the_protection() {
        // Stale or not: the motor said fault and then went quiet, and acting on
        // the cached fault can only stop the node, which is the safe direction.
        let decoded_at = Instant::now();
        let state = reported(MotorStatus::Fault(FaultKind::Overload), decoded_at);
        for now in [decoded_at, decoded_at + STATE_STALE_AFTER] {
            match assess(&state, &mut NotDriving::default(), now) {
                Verdict::HardFault(reason) => assert!(reason.contains("overload"), "{reason}"),
                other => panic!("a fault must stop the node, got {other:?}"),
            }
        }
    }

    #[test]
    fn a_disabled_motor_is_reenabled_until_the_window_runs_out() {
        assert_eq!(
            escalation(MotorStatus::Disabled, Verdict::Reenable),
            "motor not driving for 1s, currently disabled",
            "the escalation names the stretch and the current condition"
        );
    }

    #[test]
    fn an_unrecognised_status_escalates_without_reenables() {
        let reason = escalation(MotorStatus::Unknown(0x7), Verdict::Continue);
        assert!(reason.contains("unrecognised"), "{reason}");
    }

    // A motor that stops answering gets no re-enable, whatever its cached
    // status says, and stops the node 1.5 s after its last state: 0.5 s until it
    // counts as silent, and 1 s of not driving. One that answers in between
    // starts over. The ticks come slowly, fast or in bursts.
    #[test]
    fn a_silent_motor_stops_the_node_at_the_same_age_at_any_pace_of_the_ticks() {
        const ANSWERS_AGAIN: Duration = Duration::from_millis(1400);
        const LAST_TICK: Duration = Duration::from_secs(4);
        for gaps_ms in [&[20][..], &[5], &[1, 1, 1, 47]] {
            let start = Instant::now();
            let mut not_driving = NotDriving::default();
            let mut last_state = start;
            let ages = gaps_ms.iter().cycle().scan(Duration::ZERO, |age, &gap_ms| {
                *age += Duration::from_millis(gap_ms);
                Some(*age)
            });
            let stopped = ages.take_while(|age| *age <= LAST_TICK).find_map(|age| {
                let now = start + age;
                if age == ANSWERS_AGAIN {
                    last_state = now;
                }
                let state = reported(MotorStatus::Enabled, last_state);
                match assess(&state, &mut not_driving, now) {
                    Verdict::HardFault(reason) => Some((age, reason)),
                    Verdict::Continue => None,
                    Verdict::Reenable => panic!("a silent motor takes no re-enable"),
                }
            });
            let reason = "motor not driving for 1s, currently silent".to_string();
            let stops_at = ANSWERS_AGAIN + STATE_STALE_AFTER + NOT_DRIVING_ESCALATE_AFTER;
            assert_eq!(
                stopped,
                Some((stops_at, reason)),
                "ticks {gaps_ms:?} ms apart"
            );
        }
    }

    #[test]
    fn a_silent_motor_whose_cache_says_disabled_gets_no_reenable() {
        let decoded_at = Instant::now();
        let state = reported(MotorStatus::Disabled, decoded_at);
        let mut not_driving = NotDriving::default();
        assert_eq!(
            assess(&state, &mut not_driving, decoded_at),
            Verdict::Reenable
        );
        assert_eq!(
            assess(&state, &mut not_driving, decoded_at + STATE_STALE_AFTER),
            Verdict::Continue
        );
    }

    #[test]
    fn flapping_between_not_driving_states_still_escalates() {
        // Disabled and silent are the same thing to a held load; alternating
        // between them must not read as recovery.
        let start = Instant::now();
        let mut not_driving = NotDriving::default();
        let mut tick =
            |status, decoded_at, now| assess(&reported(status, decoded_at), &mut not_driving, now);
        assert_eq!(tick(MotorStatus::Disabled, start, start), Verdict::Reenable);
        let silent_at = start + STATE_STALE_AFTER;
        assert_eq!(
            tick(MotorStatus::Enabled, start, silent_at),
            Verdict::Continue
        );
        let end = start + NOT_DRIVING_ESCALATE_AFTER;
        assert!(matches!(
            tick(MotorStatus::Disabled, end, end),
            Verdict::HardFault(_)
        ));
    }
}
