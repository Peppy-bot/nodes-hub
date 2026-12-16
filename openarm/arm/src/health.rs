//! Motor condition telemetry: the per-joint health filters stepped from each
//! tick's decoded state, the publisher that puts the reports and the operator
//! alerts they imply on the wire, and the bring-up resolution of the ratings
//! the filters judge against. Drive policy (re-enable, hard fault) stays in
//! `control`; this module observes and reports.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::latched_log::LatchedLog;
use control_core::motor_health::{
    AlertRaiser, DriverTempC, HEALTH_PERIOD, MOTOR_ALERT_KIND, MotorHealth, MotorHealthFilter,
    MotorSample, Ratings, STATE_STALE_AFTER, TEMP_WINDING_CRIT_C, TEMP_WINDING_WARN_C,
    WindingTempC, is_silent,
};
use control_core::throttle::Throttle;
use openarm_can::{ARM_DOF, ArmCan, ArmState, EffectiveRatings, MotorParam};
use peppygen::NodeRunner;
use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::alerts::alerts as alerts_topic;
use peppygen::emitted_topics::motor_health::motor_health;
use peppylib::runtime::CancellationToken;
use tokio::sync::watch;
use tracing::{error, info, warn};

/// Axes whose motor reports a full scale the decode table disagrees with.
///
/// Each reading on such an axis is wrong by the ratio of the two scales, so
/// the arm refuses to drive rather than judge torque against them. A variant
/// swap (a 24V-config motor where the lineup expects 48V) is what this catches.
#[derive(Debug, thiserror::Error)]
#[error(
    "refusing to drive on mis-scaled readings: {}; retype the lineup or reconfigure the motor",
    .axes.join("; ")
)]
pub struct MisScaledReadings {
    pub axes: Vec<String>,
}

/// How often the tick loop may repeat a clock-outage warning.
const CLOCK_WARN_PERIOD: Duration = Duration::from_secs(1);

/// One tick's health reports, the instantaneous effort fractions they were
/// judged from (against the continuous rating and against the effective
/// peak), and the time of the instance's clock they were taken at.
#[derive(Clone, Copy)]
pub struct HealthSample {
    pub reports: [MotorHealth; ARM_DOF],
    pub effort_fractions_rated: [f64; ARM_DOF],
    pub effort_fractions_peak: [f64; ARM_DOF],
    pub captured: SystemTime,
}

/// The per-tick health observer: owns the filters, the staleness edge state,
/// and the clock-warning throttle, so the control loop makes one call per
/// tick and stays motion logic.
pub struct Monitor {
    filters: [MotorHealthFilter; ARM_DOF],
    ratings: [Ratings; ARM_DOF],
    stale: [bool; ARM_DOF],
    clock_warn: Throttle,
    last_step: Option<Instant>,
}

impl Monitor {
    pub fn new(ratings: [Ratings; ARM_DOF]) -> Self {
        Self {
            filters: std::array::from_fn(|i| MotorHealthFilter::new(ratings[i])),
            ratings,
            stale: [false; ARM_DOF],
            clock_warn: Throttle::new(CLOCK_WARN_PERIOD),
            last_step: None,
        }
    }

    /// Observe the state decoded by the tick at `now`: mark which joints have
    /// gone stale (returned for the drive policy), step every filter, and hand
    /// the stamped sample to the publisher. The filter integrates wall time, not
    /// tick count: ticks come as the setpoints arrive, so they are only
    /// nominally periodic, and "the last 5 seconds" must mean seconds on a
    /// stopwatch. A clock outage costs this tick's telemetry and nothing
    /// else; the filters keep integrating.
    pub fn observe(
        &mut self,
        state: &ArmState,
        now: Instant,
        health: &watch::Sender<Option<HealthSample>>,
    ) -> [bool; ARM_DOF] {
        let stale = state.decoded_at.map(|at| is_silent(at, now));
        self.log_stale_edges(&stale);

        let dt_s = self
            .last_step
            .map_or(Duration::ZERO, |last| now - last)
            .as_secs_f64();
        self.last_step = Some(now);

        let reports = judge(&mut self.filters, state, &stale, dt_s);
        let (effort_fractions_rated, effort_fractions_peak) = fractions(&self.ratings, state);
        match peppygen::clock::now() {
            Ok(captured) => {
                health.send_replace(Some(HealthSample {
                    reports,
                    effort_fractions_rated,
                    effort_fractions_peak,
                    captured,
                }));
            }
            Err(reason) => {
                if self.clock_warn.admit() {
                    warn!("health sample not published: {reason}");
                }
            }
        }
        stale
    }

    fn log_stale_edges(&mut self, stale: &[bool; ARM_DOF]) {
        for (joint, (was, is)) in self.stale.iter().zip(stale).enumerate() {
            match (was, is) {
                (false, true) => warn!(
                    "motor j{} sent no state for {STATE_STALE_AFTER:?}",
                    joint + 1
                ),
                (true, false) => info!("motor j{} state frames recovered", joint + 1),
                _ => {}
            }
        }
        self.stale = *stale;
    }
}

/// Step each joint's health filter with this tick's decoded state. A stale
/// joint, one whose status carries no condition, or one whose readings
/// decode non-finite is judged silent: the filter reports it as not
/// reporting and carries the readings it was last measured at, so a joint
/// that goes quiet at 96 C does not render as cold. The non-finite case is
/// judged rather than stepped because there is no measurement in it, and
/// feeding it through would poison the sustained average.
fn judge(
    filters: &mut [MotorHealthFilter; ARM_DOF],
    state: &ArmState,
    stale: &[bool; ARM_DOF],
    dt_s: f64,
) -> [MotorHealth; ARM_DOF] {
    std::array::from_fn(|i| {
        let measurable = state.torques[i].is_finite()
            && state.temps_mos_c[i].is_finite()
            && state.temps_rotor_c[i].is_finite();
        match state.statuses[i].condition() {
            Some(condition) if !stale[i] && measurable => filters[i].step(
                MotorSample {
                    torque_nm: state.torques[i],
                    driver_temp: DriverTempC(state.temps_mos_c[i]),
                    winding_temp: WindingTempC(state.temps_rotor_c[i]),
                    condition,
                },
                dt_s,
            ),
            _ => filters[i].silent(),
        }
    })
}

/// This tick's instantaneous |torque| per joint as fractions of the
/// continuous rating and of the effective peak: the raw samples behind the
/// filter's average, carried so a consumer can show the live numbers beside
/// the sustained one the levels judge. A quiet joint's cached torque is its
/// last measurement, the same silence policy the reports carry.
fn fractions(ratings: &[Ratings; ARM_DOF], state: &ArmState) -> ([f64; ARM_DOF], [f64; ARM_DOF]) {
    let rated = std::array::from_fn(|i| state.torques[i].abs() / ratings[i].rated_nm());
    let peak = std::array::from_fn(|i| state.torques[i].abs() / ratings[i].peak_nm());
    (rated, peak)
}

/// Emit the per-motor health reports at [`HEALTH_PERIOD`], forever, and the
/// operator alerts they imply, as the set of active alerts published again
/// whenever it changes.
///
/// A sample the control loop has not refreshed is not republished: the
/// cadence is what lets a consumer tell a steady robot from a dead
/// producer.
///
/// On cancellation the loop runs one final round before returning,
/// flushing the terminal verdict the control loop wrote before it
/// cancelled.
pub async fn run_publisher(
    runner: Arc<NodeRunner>,
    alert_source: String,
    mut health: watch::Receiver<Option<HealthSample>>,
    token: CancellationToken,
) {
    let publisher = match motor_health::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => return error!("declare motor_health publisher: {e}"),
    };
    let alert_publisher = match alerts_topic::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => return error!("declare alerts publisher: {e}"),
    };
    if health.wait_for(|sample| sample.is_some()).await.is_err() {
        return; // control loop gone before any motor reported
    }
    let mut steps = PeppyClock::wall()
        .steps(HEALTH_PERIOD)
        .expect("HEALTH_PERIOD is non-zero");
    let sources = std::array::from_fn(|j| format!("{alert_source} j{}", j + 1));
    let mut raiser = AlertRaiser::new(sources);
    let health_warn = LatchedLog::warn("motor_health publish");
    let readings_warn = LatchedLog::warn("health readings");
    let alert_warn = LatchedLog::warn("alert publish");
    let mut final_round = false;
    let mut refreshed = true;
    loop {
        let sample = health
            .borrow_and_update()
            .expect("the watch is seeded with a sample before this loop starts");
        // The control loop writes a sample every tick, far faster than this
        // cadence, so a watch with no newer sample means it has stopped
        // writing. The final round publishes regardless: its job is flushing
        // the terminal verdict.
        if refreshed || final_round {
            publish_report(&publisher, &sample, &health_warn, &readings_warn).await;
            publish_due_alerts(&alert_publisher, &mut raiser, &sample.reports, &alert_warn).await;
        }

        if final_round {
            return;
        }
        // Biased so a cancelled token wins an already-due tick: shutdown
        // gets its flush round before the process exits.
        tokio::select! {
            biased;
            _ = token.cancelled() => final_round = true,
            _ = steps.next_step() => match health.has_changed() {
                Ok(changed) => refreshed = changed,
                // The watch keeps its value after the sender drops, so a
                // closed channel still owes one round.
                Err(_) => final_round = true,
            }
        }
    }
}

/// Publish one telemetry message, warning once per failure burst; a degraded
/// message (levels without readings) additionally warns once per burst,
/// because it means a motor carries a non-finite reading, which bring-up's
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
        true => readings_warn.failure("a motor carries a non-finite reading"),
        false => readings_warn.success(),
    }
    match publisher.publish(message).await {
        Ok(()) => publish_warn.success(),
        Err(e) => publish_warn.failure(e),
    }
}

/// Publish the alert set these reports owe: a motor's condition changed, or
/// the floor elapsed since the last set went out. The set commits per
/// successful publish ([`AlertRaiser::mark_sent`]): a failed send stays owed
/// and retries next round.
///
/// Called from the round that publishes health, so a control loop that stops
/// writing samples stops refreshing the set too and a consumer ages it out.
async fn publish_due_alerts(
    publisher: &peppylib::TopicPublisher,
    raiser: &mut AlertRaiser<ARM_DOF>,
    reports: &[MotorHealth; ARM_DOF],
    warn: &LatchedLog,
) {
    let now = Instant::now();
    let Some(set) = raiser.due(reports, now) else {
        return;
    };
    let result = async {
        let active = set
            .alerts()
            .iter()
            .map(|alert| alerts_topic::MessageActiveItem {
                source: alert.source.clone(),
                kind: MOTOR_ALERT_KIND.to_string(),
                severity: alert.severity.wire(),
                message: alert.message.clone(),
            })
            .collect();
        let msg = alerts_topic::build_message(peppygen::clock::now()?, active)?;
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

/// One wire message from a tick's reports, and whether it was degraded to
/// levels-only.
///
/// Levels always publish. The reading vectors publish all together or not at
/// all: the contract has no per-joint absence, so one non-finite value (a
/// motor that never reported, which bring-up refuses) empties every reading
/// vector rather than fabricating a number or silencing the six joints still
/// measured. Their levels still name the quiet motor.
fn build_health_message(sample: &HealthSample) -> Result<(peppylib::Payload, bool), String> {
    let readings = [
        sample.effort_fractions_rated.to_vec(),
        sample.reports.map(|r| r.torque_fraction).to_vec(),
        sample.effort_fractions_peak.to_vec(),
        sample.reports.map(|r| r.driver_temp.0).to_vec(),
        sample.reports.map(|r| r.winding_temp.0).to_vec(),
    ];
    let degraded = readings
        .iter()
        .any(|values| values.iter().any(|v| !v.is_finite()));
    let [rated, sustained, peak, driver, winding] = match degraded {
        true => std::array::from_fn(|_| Vec::new()),
        false => readings,
    };
    let payload = motor_health::build_message(
        sample.captured,
        sample.reports.iter().map(|r| r.level.wire()).collect(),
        rated,
        sustained,
        peak,
        driver,
        winding,
    )
    .map_err(|e| e.to_string())?;
    Ok((payload, degraded))
}

/// The torque ratings the health filters judge each joint against: the
/// datasheet ratings, tightened where a motor is configured to trip below
/// its datasheet peak. A joint whose registers cannot be read keeps its
/// datasheet ratings, which is the looser of the two, so a failed read
/// never tightens a limit on evidence that was not gathered.
///
/// Refuses when any motor's reported full scales disagree with the decode
/// table, naming every mismatched axis: each reading on such an axis is
/// wrong by the ratio of the two scales, and a variant swap (a 24V-config
/// motor where the lineup expects 48V) is exactly what this catches.
pub fn resolve_ratings(
    arm: &mut ArmCan,
    recv_timeout_us: u32,
) -> std::result::Result<[Ratings; ARM_DOF], MisScaledReadings> {
    let reads = read_limit_registers(arm, recv_timeout_us);

    let axes = scale_mismatches(&reads);
    if !axes.is_empty() {
        return Err(MisScaledReadings { axes });
    }

    Ok(std::array::from_fn(|joint| {
        warn_late_temp_trip(joint, reads.over_temp[joint]);
        effective_ratings(joint, reads.over_current[joint], reads.torque_max[joint])
    }))
}

/// The limit registers bring-up reads off every motor. A register that could
/// not be read is `None` for every joint and warns once: a failed read is
/// bus flakiness, not evidence about the motor, and the enable confirmation
/// still gates an unresponsive one.
struct LimitRegisters {
    over_current: [Option<f64>; ARM_DOF],
    over_temp: [Option<f64>; ARM_DOF],
    position_max: [Option<f64>; ARM_DOF],
    velocity_max: [Option<f64>; ARM_DOF],
    torque_max: [Option<f64>; ARM_DOF],
}

fn read_limit_registers(arm: &mut ArmCan, recv_timeout_us: u32) -> LimitRegisters {
    let mut read =
        |param: MotorParam, on_failure: &str| match arm.read_param(param, recv_timeout_us) {
            Ok(values) => values,
            Err(e) => {
                warn!("read {param:?}: {e}; {on_failure}");
                [None; ARM_DOF]
            }
        };
    LimitRegisters {
        over_current: read(MotorParam::OverCurrentLimit, "keeping datasheet ratings"),
        over_temp: read(MotorParam::OverTempLimit, "skipping its trip check"),
        position_max: read(MotorParam::PositionMax, "skipping its scale check"),
        velocity_max: read(MotorParam::VelocityMax, "skipping its scale check"),
        torque_max: read(MotorParam::TorqueMax, "keeping datasheet ratings"),
    }
}

/// Every axis whose reported full scale disagrees with the decode table. The
/// motor quantizes each field against its own full scale, so decoding with a
/// different one scales every reading on that axis.
fn scale_mismatches(reads: &LimitRegisters) -> Vec<String> {
    let mut mismatched = Vec::new();
    for joint in 0..ARM_DOF {
        let model = openarm_can::ARM_MOTOR_TYPES[joint];
        let scale_registers = [
            (
                MotorParam::PositionMax,
                reads.position_max[joint],
                "position",
            ),
            (
                MotorParam::VelocityMax,
                reads.velocity_max[joint],
                "velocity",
            ),
            (MotorParam::TorqueMax, reads.torque_max[joint], "torque"),
        ];
        for (param, reported, axis) in scale_registers {
            let Some(reported) = reported else { continue };
            if model.scale_matches(param, reported) == Some(false) {
                mismatched.push(format!(
                    "j{} reports a {reported} {axis} full scale, decoded as {}",
                    joint + 1,
                    model.decode_full_scale(param).expect("scale register")
                ));
            }
        }
    }
    mismatched
}

/// Check one motor's configured over-temperature trip against the winding
/// thresholds, for the same reason the torque trip is checked: a warning
/// that cannot precede the cutout is not a warning.
fn warn_late_temp_trip(joint: usize, over_temp: Option<f64>) {
    match over_temp {
        Some(trip) if !trip.is_finite() => warn!(
            "motor j{} reported a non-finite over-temperature trip; nothing to check it against",
            joint + 1
        ),
        Some(trip) if trip <= TEMP_WINDING_WARN_C => error!(
            "motor j{} cuts out at {trip:.0} C, at or below the {TEMP_WINDING_WARN_C:.0} C winding warning: no warning will precede an over-temperature cutout",
            joint + 1
        ),
        Some(trip) if trip <= TEMP_WINDING_CRIT_C => warn!(
            "motor j{} cuts out at {trip:.0} C, at or below the {TEMP_WINDING_CRIT_C:.0} C winding critical: it will go limp before being reported critical",
            joint + 1
        ),
        _ => {}
    }
}

/// One joint's effective ratings from its trip registers, logged: datasheet
/// when nothing tightens them, the trip point when the motor is configured
/// below its datasheet peak.
fn effective_ratings(joint: usize, over_current: Option<f64>, torque_max: Option<f64>) -> Ratings {
    let datasheet = openarm_can::ARM_MOTOR_TYPES[joint]
        .ratings()
        .expect("every OpenArm arm motor has datasheet ratings");
    let effective = EffectiveRatings::from_registers(datasheet, over_current, torque_max);
    match effective.trip_nm {
        None => warn!(
            "motor j{} did not report its limits; judging it against the datasheet",
            joint + 1
        ),
        Some(trip) if effective.is_tightened() => info!(
            "motor j{} trips at {trip:.1} Nm: the margin-derated trip {:.1} Nm undercuts its {} Nm datasheet peak, warning against the derated one",
            joint + 1,
            effective.ratings.peak_nm(),
            datasheet.peak_nm()
        ),
        Some(trip) if effective.trip_too_low => warn!(
            "motor j{} trips at {trip:.1} Nm, too close to its {} Nm continuous rating to warn early: judging it against the datasheet",
            joint + 1,
            datasheet.rated_nm()
        ),
        Some(_) => {}
    }
    effective.ratings
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drive::{self, Verdict};
    use crate::node::fixtures::params;
    use control_core::motor_health::{HealthLevel, NotDriving};
    use openarm_can::MotorStatus;
    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::testing::HarnessClock;

    /// Where the instance's clock stands still.
    const STANDING_CLOCK_NS: u64 = 1_000_000_000_000;
    /// How long the test waits for each report.
    const REPORT_BUDGET: Duration = Duration::from_secs(10);

    /// The lineup is a compiled-in table, so its completeness is enforced
    /// here rather than by the `expect` in `effective_ratings`: this failing
    /// is the only way that expect could ever fire.
    #[test]
    fn every_arm_motor_has_datasheet_ratings() {
        for (joint, motor) in openarm_can::ARM_MOTOR_TYPES.iter().enumerate() {
            assert!(motor.ratings().is_some(), "j{} ({motor:?})", joint + 1);
        }
    }

    /// The lineup's datasheet ratings, standing in for what bring-up reads
    /// off the motors.
    fn datasheet_ratings() -> [Ratings; ARM_DOF] {
        std::array::from_fn(|i| {
            openarm_can::ARM_MOTOR_TYPES[i]
                .ratings()
                .expect("every OpenArm arm motor has datasheet ratings")
        })
    }

    fn filters() -> [MotorHealthFilter; ARM_DOF] {
        std::array::from_fn(|i| MotorHealthFilter::new(datasheet_ratings()[i]))
    }

    fn live_state() -> ArmState {
        ArmState {
            statuses: [MotorStatus::Enabled; ARM_DOF],
            temps_rotor_c: [61.0; ARM_DOF],
            ..Default::default()
        }
    }

    #[test]
    fn a_silent_joint_is_judged_from_its_last_measurement() {
        let mut f = filters();
        judge(&mut f, &live_state(), &[false; ARM_DOF], 0.01);
        let mut stale = [false; ARM_DOF];
        stale[4] = true;
        let reports = judge(&mut f, &live_state(), &stale, 0.01);
        assert_eq!(reports[4].level, HealthLevel::NotReporting);
        assert_eq!(
            reports[4].winding_temp.0, 61.0,
            "a silent joint carries what it was last measured at, not a zero"
        );
        assert_eq!(
            reports[0].level,
            HealthLevel::Nominal,
            "one silence cannot hide the joints still talking"
        );
    }

    #[test]
    fn a_stale_status_is_never_stepped_as_a_measurement() {
        // Whatever the cache still says, a stale joint is silent: the cached
        // Enabled must not keep feeding the filter as fresh readings.
        let mut f = filters();
        let mut stale = [false; ARM_DOF];
        stale[2] = true;
        let reports = judge(&mut f, &live_state(), &stale, 0.01);
        assert_eq!(reports[2].level, HealthLevel::NotReporting);
    }

    #[test]
    fn a_non_finite_reading_is_judged_silent_not_stepped() {
        let mut f = filters();
        let mut state = live_state();
        state.torques[3] = f64::NAN;
        let reports = judge(&mut f, &state, &[false; ARM_DOF], 0.01);
        assert_eq!(reports[3].level, HealthLevel::NotReporting);
        assert_eq!(reports[0].level, HealthLevel::Nominal);
    }

    #[test]
    fn a_disabled_motor_is_never_reported_as_healthy() {
        // Torque and temperature both read fine on a limp joint, so the
        // condition is the only thing that can catch it.
        let mut f = filters();
        let mut state = live_state();
        state.statuses[2] = MotorStatus::Disabled;
        let reports = judge(&mut f, &state, &[false; ARM_DOF], 0.01);
        assert_eq!(reports[2].level, HealthLevel::Fault);
        assert_eq!(reports[0].level, HealthLevel::Nominal);
    }

    #[test]
    fn the_raw_samples_are_the_unfiltered_fractions_of_both_limits() {
        let ratings = datasheet_ratings();
        let mut state = ArmState::default();
        state.torques[0] = -10.0;
        state.torques[6] = 1.5;
        let (rated, peak) = fractions(&ratings, &state);
        assert_eq!(rated[0], 10.0 / ratings[0].rated_nm());
        assert_eq!(rated[6], 1.5 / ratings[6].rated_nm());
        assert_eq!(peak[0], 10.0 / ratings[0].peak_nm());
        assert_eq!(peak[6], 1.5 / ratings[6].peak_nm());
    }

    // A motor that stops answering counts as silent from 0.5 s after its last
    // state and stops the node 1 s later, whether the ticks come slowly, fast or
    // in bursts. One that answers in between starts both over.
    #[test]
    fn a_silent_motor_stops_the_node_at_the_same_ages_at_any_pace_of_the_ticks() {
        const SILENT: usize = 4;
        const ANSWERS_AGAIN: Duration = Duration::from_millis(1400);
        const LAST_TICK: Duration = Duration::from_secs(4);
        let (health_tx, _health_rx) = watch::channel(None);
        for gaps_ms in [&[20][..], &[5], &[1, 1, 1, 47]] {
            let start = Instant::now();
            let mut monitor = Monitor::new(datasheet_ratings());
            let mut not_driving = [NotDriving::default(); ARM_DOF];
            let (mut last_state, mut was_silent) = (Duration::ZERO, false);
            let mut changes = Vec::new();
            let ages = gaps_ms.iter().cycle().scan(Duration::ZERO, |age, &gap_ms| {
                *age += Duration::from_millis(gap_ms);
                Some(*age)
            });
            for age in ages.take_while(|age| *age <= LAST_TICK) {
                if age == ANSWERS_AGAIN {
                    last_state = age;
                }
                let mut state = live_state();
                state.decoded_at = [Some(start + age); ARM_DOF];
                state.decoded_at[SILENT] = Some(start + last_state);
                let silent = monitor.observe(&state, start + age, &health_tx);
                if silent[SILENT] != was_silent {
                    changes.push(age);
                    was_silent = silent[SILENT];
                }
                let verdict =
                    drive::assess(&state.statuses, &silent, &mut not_driving, start + age);
                if matches!(verdict, Verdict::HardFault(_)) {
                    changes.push(age);
                    break;
                }
            }
            assert_eq!(
                changes,
                [500, 1400, 1900, 2900].map(Duration::from_millis),
                "silent, answering, silent and stopped, ticks {gaps_ms:?} ms apart"
            );
        }
    }

    // The rounds tell a fresh sample by its write: two samples of one reading
    // of a clock that stands still both go out, and none goes out again once
    // the control loop stops writing.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_written_sample_is_published_once_while_the_clock_stands_still()
    -> peppygen::Result<()> {
        let (mut harness, _mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                clock: HarnessClock::Consumer,
                ..Config::default()
            },
            |_parameters, runner| async move { peppygen::clock::init(&runner).await.map(drop) },
        )
        .await?;
        harness.clock.tick(STANDING_CLOCK_NS).await?;
        let captured = peppygen::clock::now()?;
        let sample_at = |effort: f64| HealthSample {
            reports: judge(&mut filters(), &live_state(), &[false; ARM_DOF], 0.01),
            effort_fractions_rated: [effort; ARM_DOF],
            effort_fractions_peak: [effort; ARM_DOF],
            captured,
        };
        let (written, health) = watch::channel(Some(sample_at(0.1)));
        let token = CancellationToken::new();
        let rounds = tokio::spawn(run_publisher(
            harness.node_runner().clone(),
            "arm".to_string(),
            health,
            token.clone(),
        ));
        let mut next_effort = async || -> peppygen::Result<f64> {
            let next = harness.emitted.motor_health_motor_health.next();
            let message = tokio::time::timeout(REPORT_BUDGET, next)
                .await
                .expect("each written sample is published")?
                .expect("the health subscription is open");
            Ok(message.effort_fraction_rated[0])
        };

        assert_eq!(next_effort().await?, 0.1);
        written.send_replace(Some(sample_at(0.2)));
        assert_eq!(next_effort().await?, 0.2);
        // Rounds with no newer sample pass before the next one is written.
        let mut unwritten = PeppyClock::wall().steps(3 * HEALTH_PERIOD)?;
        unwritten.next_step().await;
        written.send_replace(Some(sample_at(0.3)));
        assert_eq!(next_effort().await?, 0.3);

        token.cancel();
        rounds.await.expect("the rounds end at the cancel");
        harness.shutdown().await
    }

    #[test]
    fn a_full_sample_publishes_every_reading() {
        let mut f = filters();
        let state = live_state();
        let reports = judge(&mut f, &state, &[false; ARM_DOF], 0.01);
        let (effort_fractions_rated, effort_fractions_peak) =
            fractions(&datasheet_ratings(), &state);
        let sample = HealthSample {
            reports,
            effort_fractions_rated,
            effort_fractions_peak,
            captured: SystemTime::UNIX_EPOCH,
        };
        let (_, degraded) = build_health_message(&sample).expect("builds");
        assert!(!degraded, "finite readings publish in full");
    }

    #[test]
    fn a_non_finite_reading_degrades_the_message_to_levels_only() {
        // A never-reported motor has no measurements to carry; the levels
        // still publish (naming it as not reporting) with every reading
        // vector empty, per the contract's not-sensed convention.
        let f = filters();
        let reports: [MotorHealth; ARM_DOF] = std::array::from_fn(|i| f[i].silent());
        let sample = HealthSample {
            reports,
            effort_fractions_rated: [0.0; ARM_DOF],
            effort_fractions_peak: [0.0; ARM_DOF],
            captured: SystemTime::UNIX_EPOCH,
        };
        let (_, degraded) = build_health_message(&sample).expect("still builds");
        assert!(degraded, "NaN readings must degrade, not refuse or encode");
        assert!(
            reports.iter().all(|r| r.level == HealthLevel::NotReporting),
            "the levels still name every quiet motor"
        );
    }

    #[test]
    fn observe_returns_the_stale_joints_and_holds_telemetry_without_a_clock() {
        let (health_tx, health_rx) = watch::channel(None);
        let mut monitor = Monitor::new(datasheet_ratings());
        let decoded_at = Instant::now();
        let mut state = live_state();
        state.decoded_at = [Some(decoded_at); ARM_DOF];
        state.decoded_at[4] = None;
        let stale = monitor.observe(&state, decoded_at, &health_tx);
        assert!(stale[4]);
        assert!(!stale[0]);
        // No daemon clock in a unit test: the tick's telemetry is skipped
        // (throttled warn) while the staleness verdict still flows to the
        // drive policy. The publish path itself is covered by
        // build_health_message and the stack's live run.
        assert!(health_rx.borrow().is_none());
    }
}
