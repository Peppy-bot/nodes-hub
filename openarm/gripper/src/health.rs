//! Motor condition telemetry and the operator alerts raised from it.
//!
//! Reads the driver's cached state at a fixed cadence (no CAN traffic of its
//! own, so it never contends with the follow loop for the bus), steps the
//! shared health filter, and publishes one-motor motor_health reports plus
//! alert transitions. The gripper is the same DM motor as every arm joint
//! and faults the same way: mid-grasp, dropping whatever it held.

use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use control_core::latched_log::LatchedLog;
use control_core::motor_health::{
    AlertRaiser, DriverTempC, HEALTH_PERIOD, MOTOR_ALERT_KIND, MotorHealth, MotorHealthFilter,
    MotorSample, Ratings, WindingTempC, is_silent,
};
use control_core::sync::lock_ignoring_poison;
use openarm_can::GripperState;
use peppygen::NodeRunner;
use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::alerts::alerts;
use peppygen::emitted_topics::motor_health::motor_health;
use peppylib::runtime::CancellationToken;
use tracing::error;

use crate::hardware::Gripper;

/// One round's health report, the instantaneous effort fractions it was
/// judged from (against the continuous rating and against the peak), and the
/// clock reading it was taken at.
struct HealthSample {
    report: MotorHealth,
    effort_fraction_rated: f64,
    effort_fraction_peak: f64,
    captured: SystemTime,
}

/// The health of the single gripper motor as the rounds of [`run`] judge it,
/// its filter stepped on the machine's clock.
struct Monitor {
    filter: MotorHealthFilter,
    last_round: Instant,
}

impl Monitor {
    /// The report of the round at `at`: the filter counts the time since the
    /// round before it.
    fn observe(&mut self, state: &GripperState, at: Instant) -> MotorHealth {
        let dt_s = at.duration_since(self.last_round).as_secs_f64();
        self.last_round = at;
        judge(
            state,
            &mut self.filter,
            is_silent(state.decoded_at, at),
            dt_s,
        )
    }
}

/// One tick's health for the single gripper motor: the filter's report, fed
/// from the cached driver state, or declared silent when the state is `stale`,
/// the motor has yet to report, or a reading decodes non-finite. The
/// non-finite case is judged rather than stepped because there is no
/// measurement in it, and feeding it through would poison the sustained
/// average.
fn judge(
    state: &GripperState,
    filter: &mut MotorHealthFilter,
    stale: bool,
    dt_s: f64,
) -> MotorHealth {
    let measurable =
        state.torque.is_finite() && state.temp_mos_c.is_finite() && state.temp_rotor_c.is_finite();
    match state.status.condition() {
        Some(condition) if !stale && measurable => filter.step(
            MotorSample {
                torque_nm: state.torque,
                driver_temp: DriverTempC(state.temp_mos_c),
                winding_temp: WindingTempC(state.temp_rotor_c),
                condition,
            },
            dt_s,
        ),
        _ => filter.silent(),
    }
}

/// The instantaneous |torque| as fractions of the continuous rating and of
/// the peak: the raw samples behind the filter's average, carried so a
/// consumer can show the live numbers beside the sustained one the level
/// judges.
fn fractions(state: &GripperState, ratings: Ratings) -> (f64, f64) {
    let torque = state.torque.abs();
    (torque / ratings.rated_nm(), torque / ratings.peak_nm())
}

/// Publish health and alerts until shutdown, plus one final round after
/// cancellation.
///
/// The health message and the alert set fail independently: a bad health
/// round must not swallow a changed alert set, and vice versa.
///
/// The final round re-reads and re-judges the driver cache, flushing the
/// fault verdict the follow loop wrote there before cancelling the node.
pub async fn run(
    runner: Arc<NodeRunner>,
    alert_source: String,
    gripper: Arc<Mutex<Gripper>>,
    ratings: Ratings,
    token: CancellationToken,
) {
    let health_pub = match motor_health::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => return error!("declare motor_health publisher: {e}"),
    };
    let alert_pub = match alerts::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => return error!("declare alerts publisher: {e}"),
    };
    let mut monitor = Monitor {
        filter: MotorHealthFilter::new(ratings),
        last_round: Instant::now(),
    };
    let mut raiser = AlertRaiser::new([alert_source]);
    let mut steps = PeppyClock::wall()
        .steps(HEALTH_PERIOD)
        .expect("HEALTH_PERIOD is non-zero");
    let health_warn = LatchedLog::warn("motor_health publish");
    let readings_warn = LatchedLog::warn("health readings");
    let alert_warn = LatchedLog::warn("alert publish");
    let mut final_round = false;
    loop {
        // Biased so a cancelled token wins an already-due tick: shutdown
        // gets its flush round before the process exits.
        let at = tokio::select! {
            biased;
            _ = token.cancelled() => {
                final_round = true;
                Instant::now()
            }
            step = steps.next_step() => step.at,
        };
        let state = lock_ignoring_poison(&gripper).get_state();
        let report = monitor.observe(&state, at);
        let timestamp = match peppygen::clock::now() {
            Ok(timestamp) => timestamp,
            Err(e) => {
                health_warn.failure(e);
                if final_round {
                    return;
                }
                continue;
            }
        };
        let (effort_fraction_rated, effort_fraction_peak) = fractions(&state, ratings);
        let sample = HealthSample {
            report,
            effort_fraction_rated,
            effort_fraction_peak,
            captured: timestamp,
        };

        publish_report(&health_pub, &sample, &health_warn, &readings_warn).await;
        publish_due_alerts(&alert_pub, &mut raiser, &sample.report, &alert_warn).await;

        if final_round {
            return;
        }
    }
}

/// Publish one telemetry message, warning once per failure burst; a degraded
/// message (a level without readings) additionally warns once per burst,
/// because it means the motor carries a non-finite reading, which bring-up's
/// enable confirmation is supposed to make impossible.
async fn publish_report(
    publisher: &peppylib::TopicPublisher,
    sample: &HealthSample,
    publish_warn: &LatchedLog,
    readings_warn: &LatchedLog,
) {
    let (message, degraded) = match build_health_message(sample) {
        Ok(built) => built,
        Err(e) => return publish_warn.failure(e),
    };
    match degraded {
        true => readings_warn.failure("the motor carries a non-finite reading"),
        false => readings_warn.success(),
    }
    match publisher.publish(message).await {
        Ok(()) => publish_warn.success(),
        Err(e) => publish_warn.failure(e),
    }
}

/// Publish the alert set this report owes: the motor's condition changed, or
/// the floor elapsed since the last set went out. The set commits per
/// successful publish ([`AlertRaiser::mark_sent`]): a failed send stays owed
/// and retries next round.
async fn publish_due_alerts(
    publisher: &peppylib::TopicPublisher,
    raiser: &mut AlertRaiser<1>,
    report: &MotorHealth,
    warn: &LatchedLog,
) {
    let now = Instant::now();
    let Some(set) = raiser.due(std::array::from_ref(report), now) else {
        return;
    };
    let result = async {
        let active = set
            .alerts()
            .iter()
            .map(|alert| alerts::MessageActiveItem {
                source: alert.source.clone(),
                kind: MOTOR_ALERT_KIND.to_string(),
                severity: alert.severity.wire(),
                message: alert.message.clone(),
            })
            .collect();
        let msg = alerts::build_message(peppygen::clock::now()?, active)?;
        publisher.publish(msg).await
    }
    .await;
    match result {
        Ok(()) => {
            raiser.mark_sent(&set, now);
            warn.success();
        }
        Err(e) => warn.failure(e),
    }
}

/// One wire message from a round's sample, and whether it was degraded to
/// levels-only.
///
/// The level always publishes. The reading vectors publish all together or
/// not at all: the contract has no per-reading absence, so one non-finite
/// value (a motor that never reported, which bring-up refuses) empties every
/// reading vector rather than fabricating a number. The level still names
/// the quiet motor.
fn build_health_message(sample: &HealthSample) -> Result<(peppylib::Payload, bool), String> {
    let report = &sample.report;
    let readings = [
        sample.effort_fraction_rated,
        report.torque_fraction,
        sample.effort_fraction_peak,
        report.driver_temp.0,
        report.winding_temp.0,
    ];
    let degraded = readings.iter().any(|v| !v.is_finite());
    let [rated, sustained, peak, driver, winding] = match degraded {
        true => std::array::from_fn(|_| Vec::new()),
        false => readings.map(|v| vec![v]),
    };
    let payload = motor_health::build_message(
        sample.captured,
        vec![report.level.wire()],
        rated,
        sustained,
        peak,
        driver,
        winding,
    )
    .map_err(|e| e.to_string())?;
    Ok((payload, degraded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use control_core::motor_health::{HealthLevel, STATE_STALE_AFTER};
    use openarm_can::MotorStatus;

    /// DM4310 datasheet figures, the gripper motor of both models.
    fn datasheet_ratings() -> Ratings {
        Ratings::new(3.0, 7.0).expect("datasheet figures are valid")
    }

    fn filter() -> MotorHealthFilter {
        MotorHealthFilter::new(datasheet_ratings())
    }

    fn driving() -> GripperState {
        GripperState {
            position: 0.1,
            velocity: 0.0,
            torque: 0.3,
            status: MotorStatus::Enabled,
            temp_mos_c: 40.0,
            temp_rotor_c: 35.0,
            decoded_at: None,
            passes_since_state: 0,
        }
    }

    #[test]
    fn a_fresh_driving_state_reaches_the_filter_with_its_readings() {
        let mut f = filter();
        let report = judge(&driving(), &mut f, false, 0.2);
        assert_eq!(report.level, HealthLevel::Nominal);
        let sample_fraction = 0.3 / 3.0;
        assert!(
            report.torque_fraction > 0.0 && report.torque_fraction < sample_fraction,
            "one step moves the average toward the sample, got {}",
            report.torque_fraction
        );
        assert_eq!(report.driver_temp.0, 40.0);
        assert_eq!(report.winding_temp.0, 35.0);
    }

    // Each round counts the time since the round before it on the instants
    // the rounds step at, whatever the time between them.
    #[test]
    fn each_round_counts_the_time_since_the_round_before() {
        let start = Instant::now();
        let mut monitor = Monitor {
            filter: filter(),
            last_round: start,
        };
        let mut expected = filter();
        let mut at = start;
        for elapsed_ms in [200, 350, 0] {
            let elapsed = Duration::from_millis(elapsed_ms);
            at += elapsed;
            let state = GripperState {
                decoded_at: Some(at),
                ..driving()
            };
            assert_eq!(
                monitor.observe(&state, at).torque_fraction,
                judge(&state, &mut expected, false, elapsed.as_secs_f64()).torque_fraction,
                "{elapsed_ms} ms after the round before"
            );
        }
    }

    #[test]
    fn the_raw_samples_are_the_unfiltered_fractions_of_both_limits() {
        let ratings = datasheet_ratings();
        assert_eq!(fractions(&driving(), ratings), (0.3 / 3.0, 0.3 / 7.0));
        let mut reversed = driving();
        reversed.torque = -0.3;
        assert_eq!(fractions(&reversed, ratings), (0.3 / 3.0, 0.3 / 7.0));
    }

    #[test]
    fn a_state_past_the_stale_window_is_judged_silent_not_current() {
        let decoded_at = Instant::now();
        let mut monitor = Monitor {
            filter: filter(),
            last_round: decoded_at,
        };
        let state = GripperState {
            decoded_at: Some(decoded_at),
            ..driving()
        };
        let current = decoded_at + STATE_STALE_AFTER - Duration::from_nanos(1);
        assert_eq!(monitor.observe(&state, current).level, HealthLevel::Nominal);
        let report = monitor.observe(&state, decoded_at + STATE_STALE_AFTER);
        assert_eq!(report.level, HealthLevel::NotReporting);
        // Silence carries the last-known readings rather than zeros.
        assert_eq!(report.driver_temp.0, 40.0);
    }

    #[test]
    fn a_motor_that_never_reported_is_silent_with_absent_readings() {
        let mut f = filter();
        let state = GripperState::default();
        assert_eq!(state.status, MotorStatus::Unreported);
        let report = judge(&state, &mut f, false, 0.2);
        assert_eq!(report.level, HealthLevel::NotReporting);
        assert!(
            report.driver_temp.0.is_nan(),
            "nothing measured yet, so there is nothing to carry"
        );
    }

    #[test]
    fn a_non_finite_reading_is_judged_silent_not_stepped() {
        let mut f = filter();
        let mut state = driving();
        state.torque = f64::NAN;
        let report = judge(&state, &mut f, false, 0.2);
        assert_eq!(report.level, HealthLevel::NotReporting);
    }

    #[test]
    fn a_fresh_fault_is_reported_as_a_fault() {
        let mut f = filter();
        let mut state = driving();
        state.status = MotorStatus::Fault(openarm_can::FaultKind::Overload);
        let report = judge(&state, &mut f, false, 0.2);
        assert_eq!(report.level, HealthLevel::Fault);
    }

    #[test]
    fn staleness_outranks_the_cached_status() {
        // A cached fault past the stale window reads NotReporting: the motor
        // stopped talking, which ranks above what it last said. The follow
        // loop, not this telemetry, is what acts on the cached fault.
        let mut f = filter();
        let mut state = driving();
        state.status = MotorStatus::Fault(openarm_can::FaultKind::Overload);
        let report = judge(&state, &mut f, true, 0.2);
        assert_eq!(report.level, HealthLevel::NotReporting);
    }

    #[test]
    fn a_full_report_publishes_every_reading() {
        let mut f = filter();
        let state = driving();
        let report = judge(&state, &mut f, false, 0.2);
        let (effort_fraction_rated, effort_fraction_peak) = fractions(&state, datasheet_ratings());
        let sample = HealthSample {
            report,
            effort_fraction_rated,
            effort_fraction_peak,
            captured: SystemTime::UNIX_EPOCH,
        };
        let (_, degraded) = build_health_message(&sample).expect("builds");
        assert!(!degraded, "finite readings publish in full");
    }

    #[test]
    fn a_non_finite_reading_degrades_the_message_to_levels_only() {
        // A never-reported motor has no measurements to carry; the level
        // still publishes (naming it as not reporting) with every reading
        // vector empty, per the contract's not-sensed convention.
        let sample = HealthSample {
            report: filter().silent(),
            effort_fraction_rated: 0.0,
            effort_fraction_peak: 0.0,
            captured: SystemTime::UNIX_EPOCH,
        };
        let (_, degraded) = build_health_message(&sample).expect("still builds");
        assert!(degraded, "NaN readings must degrade, not refuse or encode");
        assert_eq!(
            sample.report.level,
            HealthLevel::NotReporting,
            "the level still names the quiet motor"
        );
    }
}
