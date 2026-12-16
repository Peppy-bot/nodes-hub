//! Drive policy for the arm's motors: what one tick's statuses require of
//! the control loop. The gripper's policy, across the arm's joints, so both
//! ends of the robot respond to a limp motor the same way.

use std::time::Instant;

use control_core::motor_health::{NOT_DRIVING_ESCALATE_AFTER, NotDriving};
use openarm_can::{ARM_DOF, MotorStatus};
use tracing::warn;

/// What one tick's motor statuses require of the loop.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Continue,
    /// The named joint (first of any) reports Disabled without a fault: send
    /// a re-enable this tick.
    Reenable(usize),
    HardFault(String),
}

/// Classify the statuses and silent joints of the tick at `now` against the
/// per-joint not-driving stretches, which this advances (warning at each
/// joint's onset).
///
/// A fault stops the node immediately, from a fresh frame or the cache: a
/// faulted motor latches until power-cycled, so a cached fault is still the
/// joint's condition. Any other joint that is not driving gets a re-enable
/// each tick it freshly reports Disabled, and escalates to a hard fault
/// once it has been not driving for [`NOT_DRIVING_ESCALATE_AFTER`] without a
/// break.
///
/// "Not driving" covers three states, because they are the same thing to a
/// held load: the motor reports Disabled, reports a status nibble this
/// driver does not recognise (such a frame cannot confirm the motor is
/// driving), or has nothing current to report (`silent`, or never heard from).
///
/// The stretches are per joint, so escalation names the joint that ran out of
/// patience, and a flapping joint's good ticks reset only its own stretch.
pub(crate) fn assess(
    statuses: &[MotorStatus; ARM_DOF],
    silent: &[bool; ARM_DOF],
    not_driving: &mut [NotDriving; ARM_DOF],
    now: Instant,
) -> Verdict {
    let fault = statuses
        .iter()
        .enumerate()
        .find_map(|(i, s)| s.fault().map(|kind| (i, kind)));
    if let Some((joint, kind)) = fault {
        return Verdict::HardFault(format!("motor j{} fault: {}", joint + 1, kind.name()));
    }

    for (joint, stretch) in not_driving.iter_mut().enumerate() {
        let state = statuses[joint].drive_state(silent[joint]);
        if stretch.observe(state.is_driving(), now) {
            warn!("motor j{} {}: not driving", joint + 1, state.words());
        }
    }

    let escalated = (0..ARM_DOF).find(|&j| not_driving[j].escalates(now));
    if let Some(joint) = escalated {
        let state = statuses[joint].drive_state(silent[joint]);
        return Verdict::HardFault(format!(
            "motor j{} not driving for {NOT_DRIVING_ESCALATE_AFTER:?}, currently {}",
            joint + 1,
            state.words()
        ));
    }

    // Re-enabling is the answer to a fresh Disabled report; a silent motor is
    // not listening and an unrecognised status never said the motor was
    // disabled, so those only run out the escalation window.
    match (0..ARM_DOF).find(|&j| !silent[j] && statuses[j] == MotorStatus::Disabled) {
        Some(joint) => Verdict::Reenable(joint),
        None => Verdict::Continue,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openarm_can::FaultKind;

    const FRESH: [bool; ARM_DOF] = [false; ARM_DOF];

    /// Every joint of the arm driving until now.
    fn driving() -> [NotDriving; ARM_DOF] {
        [NotDriving::default(); ARM_DOF]
    }

    /// Every joint enabled but `joint`, which reports `status`.
    fn one(joint: usize, status: MotorStatus) -> [MotorStatus; ARM_DOF] {
        let mut statuses = [MotorStatus::Enabled; ARM_DOF];
        statuses[joint] = status;
        statuses
    }

    /// assess of a first tick with every joint's state current.
    fn verdict(statuses: &[MotorStatus; ARM_DOF]) -> Verdict {
        assess(statuses, &FRESH, &mut driving(), Instant::now())
    }

    /// The reason the node stops for at [`NOT_DRIVING_ESCALATE_AFTER`] of ticks
    /// with `statuses` and `silent`, each tick before then giving `before`.
    fn escalation(
        statuses: &[MotorStatus; ARM_DOF],
        silent: &[bool; ARM_DOF],
        before: Verdict,
    ) -> String {
        let start = Instant::now();
        let mut not_driving = driving();
        for tenth in 0..10 {
            let now = start + NOT_DRIVING_ESCALATE_AFTER / 10 * tenth;
            assert_eq!(assess(statuses, silent, &mut not_driving, now), before);
        }
        let end = start + NOT_DRIVING_ESCALATE_AFTER;
        match assess(statuses, silent, &mut not_driving, end) {
            Verdict::HardFault(reason) => reason,
            other => panic!("a joint that is not driving must escalate, got {other:?}"),
        }
    }

    #[test]
    fn assess_verdicts_by_status_table() {
        assert_eq!(verdict(&[MotorStatus::Enabled; ARM_DOF]), Verdict::Continue);
        // One frame with an undefined nibble is noise; only persistence
        // escalates, and it is no grounds for a re-enable.
        assert_eq!(
            verdict(&one(2, MotorStatus::Unknown(0x3))),
            Verdict::Continue
        );
        assert_eq!(
            verdict(&one(4, MotorStatus::Disabled)),
            Verdict::Reenable(4)
        );
        // A fault outranks a concurrent disabled joint.
        let mut mixed = one(1, MotorStatus::Disabled);
        mixed[5] = MotorStatus::Fault(FaultKind::Overload);
        assert!(matches!(verdict(&mixed), Verdict::HardFault(_)));
    }

    #[test]
    fn a_cached_fault_on_a_silent_joint_still_stops_the_node() {
        // A faulted motor latches until power-cycled, so the fault is the
        // joint's condition even when its frames have since stopped.
        let statuses = one(3, MotorStatus::Fault(FaultKind::Overload));
        let mut silent = FRESH;
        silent[3] = true;
        assert!(matches!(
            assess(&statuses, &silent, &mut driving(), Instant::now()),
            Verdict::HardFault(_)
        ));
    }

    #[test]
    fn a_silent_joint_escalates_whatever_its_cache_says() {
        // Past the stale window the cached Enabled is not a measurement; the
        // joint is silent and runs out the escalation window like any other.
        let mut silent = FRESH;
        silent[4] = true;
        let reason = escalation(&[MotorStatus::Enabled; ARM_DOF], &silent, Verdict::Continue);
        assert_eq!(reason, "motor j5 not driving for 1s, currently silent");
    }

    #[test]
    fn a_motor_that_never_reported_escalates_to_a_hard_fault() {
        // A silent joint hangs limp while six others drive around it.
        let statuses = one(4, MotorStatus::Unreported);
        let reason = escalation(&statuses, &FRESH, Verdict::Continue);
        assert_eq!(reason, "motor j5 not driving for 1s, currently silent");
    }

    #[test]
    fn a_motor_stuck_in_an_unrecognised_status_escalates_without_reenables() {
        // Frames are arriving but their status nibble is undefined, so the
        // motor cannot be confirmed driving. It never said Disabled, so no
        // re-enable; it runs out the window like a silent one.
        let statuses = one(3, MotorStatus::Unknown(0x7));
        let reason = escalation(&statuses, &FRESH, Verdict::Continue);
        assert!(
            reason.contains("j4") && reason.contains("unrecognised"),
            "{reason}"
        );
    }

    #[test]
    fn a_flapping_joint_still_escalates() {
        // The stretch is per joint and reset only by its own driving ticks, so
        // a joint that is never driving still runs out its window however the
        // not-driving states alternate.
        let start = Instant::now();
        let mut not_driving = driving();
        for (tenth, status) in (0..10).zip(
            [MotorStatus::Disabled, MotorStatus::Unreported]
                .iter()
                .cycle(),
        ) {
            let now = start + NOT_DRIVING_ESCALATE_AFTER / 10 * tenth;
            let verdict = assess(&one(3, *status), &FRESH, &mut not_driving, now);
            assert!(!matches!(verdict, Verdict::HardFault(_)), "{verdict:?}");
        }
        let end = start + NOT_DRIVING_ESCALATE_AFTER;
        match assess(
            &one(3, MotorStatus::Disabled),
            &FRESH,
            &mut not_driving,
            end,
        ) {
            Verdict::HardFault(reason) => assert!(reason.contains("j4"), "{reason}"),
            other => panic!("expected j4 to escalate, got {other:?}"),
        }
    }

    #[test]
    fn escalation_names_the_joint_that_ran_out_not_the_first_one_seen() {
        // j2 spends half a window disabled and recovers; j5 disables then and
        // escalates only when its own stretch runs out.
        let mut not_driving = driving();
        let start = Instant::now();
        let recovers = start + NOT_DRIVING_ESCALATE_AFTER / 2;
        assess(
            &one(1, MotorStatus::Disabled),
            &FRESH,
            &mut not_driving,
            start,
        );
        let late = one(4, MotorStatus::Disabled);
        for now in [recovers, start + NOT_DRIVING_ESCALATE_AFTER] {
            assert_eq!(
                assess(&late, &FRESH, &mut not_driving, now),
                Verdict::Reenable(4)
            );
        }
        match assess(
            &late,
            &FRESH,
            &mut not_driving,
            recovers + NOT_DRIVING_ESCALATE_AFTER,
        ) {
            Verdict::HardFault(reason) => assert!(reason.contains("j5"), "{reason}"),
            other => panic!("expected j5 to escalate, got {other:?}"),
        }
    }

    #[test]
    fn a_stale_disabled_cache_gets_no_reenable() {
        // A stale joint's cached Disabled is not a fresh report; it is
        // silent, and re-enabling answers only a motor that just said so.
        let mut silent = FRESH;
        silent[2] = true;
        assert_eq!(
            assess(
                &one(2, MotorStatus::Disabled),
                &silent,
                &mut driving(),
                Instant::now()
            ),
            Verdict::Continue
        );
    }
}
