//! Per-component motor health for the UI. Consumes every producer bound to
//! the motor_health slot (zero_or_more; the launcher wires the arm and
//! gripper instances), attributes each report through the observed limb
//! slots, parses it into per-motor readings, and hands it to the owner keyed
//! by arm, so the panel can badge each motor and banner an overloading
//! component.

use std::sync::Arc;
use std::time::{Instant, SystemTime};

use peppygen::NodeRunner;
use peppygen::consumed_topics::motor_health::motor_health;
use peppygen::paired_topics::{
    observed_left_arm::joint_states as left_arm,
    observed_left_gripper::gripper_states as left_gripper,
    observed_right_arm::joint_states as right_arm,
    observed_right_gripper::gripper_states as right_gripper,
};
use peppylib::messaging::ProducerRef;
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use tokio::sync::mpsc;
use tracing::error;

use crate::consumer::{self, HEALTH_STALE_AFTER, parse_timestamp_validity};
use crate::owner::Feedback;
use crate::robot::ARMS;
use crate::state::{HealthLevel, HealthReport, Limb, MotorHealthReading};

/// Whether this deployment binds any motor_health producer.
pub fn available(runner: &NodeRunner) -> bool {
    !motor_health::bound_producers(runner).is_empty()
}

pub async fn run(
    runner: Arc<NodeRunner>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    // The limbs this panel attributes reports to, resolved once: they are
    // fixed for the run, and a slot that cannot resolve ends this task at
    // startup.
    let sources = match observed_sources(&runner) {
        Ok(sources) => sources,
        Err(e) => {
            error!(error = %e, "motor_health observed limbs");
            return;
        }
    };
    let mut subscription = match motor_health::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => {
            error!(error = %e, "motor_health subscribe");
            return;
        }
    };
    consumer::forward_parsed(
        "motor_health",
        token,
        feedback,
        async move || subscription.next().await,
        // An unresolved daemon clock cannot certify a timestamp's age, so the
        // report drops on the same throttled-warn path as a malformed one.
        move |producer, msg| {
            parse_report(
                &sources,
                producer,
                msg,
                peppygen::clock::now().map_err(|e| e.to_string())?,
                Instant::now(),
            )
        },
    )
    .await;
}

/// Each observed limb's producer, with the arm it belongs to and which limb of
/// the arm it is.
type HealthSources = Vec<(ProducerRef, ArmId, Limb)>;

fn observed_sources(runner: &NodeRunner) -> peppygen::Result<HealthSources> {
    let arms = PerArm::new([
        left_arm::source(runner)?.producer,
        right_arm::source(runner)?.producer,
    ]);
    let grippers = PerArm::new([
        left_gripper::source(runner)?.producer,
        right_gripper::source(runner)?.producer,
    ]);
    Ok(sources_of(arms, grippers))
}

/// The sources of each arm's producer and its gripper's, in place order.
fn sources_of(
    arms: PerArm<ProducerRef, ARMS>,
    grippers: PerArm<ProducerRef, ARMS>,
) -> HealthSources {
    let limbs = |producers: PerArm<ProducerRef, ARMS>, limb: Limb| {
        producers.map(move |arm, producer| (producer, arm, limb))
    };
    limbs(arms, Limb::Arm)
        .into_iter()
        .chain(limbs(grippers, Limb::Gripper))
        .collect()
}

/// The one observed limb that runs on the instance of `producer`. The producer of a
/// report also names the endpoint that serves it, which the source of a limb does not.
fn classify(sources: &HealthSources, producer: &ProducerRef) -> Result<(ArmId, Limb), String> {
    let mut matches = sources
        .iter()
        .filter(|(source, _, _)| source.is_same_instance(producer));
    let Some((_, arm, limb)) = matches.next() else {
        return Err(format!(
            "producer {producer:?} is outside this panel's observed limbs; wire motor_health to the observed followers"
        ));
    };
    if matches.next().is_some() {
        return Err(format!(
            "producer {producer:?} fills multiple observed limbs; bind each limb to its own follower"
        ));
    }
    Ok((*arm, *limb))
}

/// Parse one wire report into the owner feedback it routes to: a producing
/// instance this panel has a slot for, one level per motor of that component
/// each a defined severity, reading vectors either absent (empty) or
/// motor-count-length with finite values, and a timestamp not already past the
/// aging window.
///
/// The observed slot supplies the arm and kind; its producer must match the
/// report's machine and instance. Vector lengths must match that limb's kind.
fn parse_report(
    sources: &HealthSources,
    producer: &ProducerRef,
    msg: &motor_health::Message,
    now: SystemTime,
    received_at: Instant,
) -> Result<Feedback, String> {
    let (arm, limb) = classify(sources, producer)?;
    match limb {
        Limb::Arm => Ok(Feedback::ArmMotorHealth {
            arm,
            health: Box::new(parse_component(msg, now, received_at)?),
        }),
        Limb::Gripper => Ok(Feedback::GripperMotorHealth {
            arm,
            health: parse_component(msg, now, received_at)?,
        }),
    }
}

/// One component's report, transposed from the wire's struct-of-arrays into
/// per-motor readings at this parse boundary so everything downstream works
/// motor-wise.
fn parse_component<const MOTORS: usize>(
    msg: &motor_health::Message,
    now: SystemTime,
    received_at: Instant,
) -> Result<HealthReport<MOTORS>, String> {
    let validity = parse_timestamp_validity(msg.timestamp, now, received_at, HEALTH_STALE_AFTER)?;
    let wire_levels: [u8; MOTORS] = msg
        .level
        .as_slice()
        .try_into()
        .map_err(|_| format!("expected {MOTORS} levels, got {}", msg.level.len()))?;
    let mut levels = [HealthLevel::Nominal; MOTORS];
    for (parsed, wire) in levels.iter_mut().zip(&wire_levels) {
        *parsed = HealthLevel::from_wire(*wire).ok_or_else(|| format!("undefined level {wire}"))?;
    }
    let vector = |values, name| parse_reading_vector::<MOTORS>(values, name);
    let effort_fraction_rated = vector(&msg.effort_fraction_rated, "effort_fraction_rated")?;
    let effort_fraction_rated_sustained = vector(
        &msg.effort_fraction_rated_sustained,
        "effort_fraction_rated_sustained",
    )?;
    let effort_fraction_peak = vector(&msg.effort_fraction_peak, "effort_fraction_peak")?;
    let driver_temp_c = vector(&msg.driver_temp_c, "driver_temp_c")?;
    let winding_temp_c = vector(&msg.winding_temp_c, "winding_temp_c")?;
    let readings = std::array::from_fn(|i| MotorHealthReading {
        level: levels[i],
        effort_fraction_rated: effort_fraction_rated.map(|v| v[i]),
        effort_fraction_rated_sustained: effort_fraction_rated_sustained.map(|v| v[i]),
        effort_fraction_peak: effort_fraction_peak.map(|v| v[i]),
        driver_temp_c: driver_temp_c.map(|v| v[i]),
        winding_temp_c: winding_temp_c.map(|v| v[i]),
    });
    Ok(HealthReport { readings, validity })
}

/// A reading vector is empty (the producer senses nothing) or exactly one
/// finite value per motor.
fn parse_reading_vector<const MOTORS: usize>(
    values: &[f64],
    name: &str,
) -> Result<Option<[f64; MOTORS]>, String> {
    if values.is_empty() {
        return Ok(None);
    }
    let full: [f64; MOTORS] = values
        .try_into()
        .map_err(|_| format!("expected 0 or {MOTORS} {name} values, got {}", values.len()))?;
    if !full.iter().all(|v| v.is_finite()) {
        return Err(format!("non-finite {name}"));
    }
    Ok(Some(full))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::consumer::TIMESTAMP_SKEW_ALLOWANCE;
    use crate::state::{ArmHealth, GripperHealth};
    use crate::test_support::{LEFT, RIGHT};
    use srs_model::ARM_DOF;
    use std::time::Duration;

    fn msg() -> motor_health::Message {
        motor_health::Message {
            timestamp: SystemTime::now(),
            level: vec![0; ARM_DOF],
            effort_fraction_rated: (0..ARM_DOF).map(|i| 0.10 + 0.01 * i as f64).collect(),
            effort_fraction_rated_sustained: (0..ARM_DOF).map(|i| 0.20 + 0.01 * i as f64).collect(),
            effort_fraction_peak: (0..ARM_DOF).map(|i| 0.30 + 0.01 * i as f64).collect(),
            driver_temp_c: (0..ARM_DOF).map(|i| 40.0 + i as f64).collect(),
            winding_temp_c: (0..ARM_DOF).map(|i| 35.0 + i as f64).collect(),
        }
    }

    /// Parse from the named instance against a clock equal to the timestamp, so
    /// only routing and shape can fail.
    fn parse_fresh(instance: &str, msg: &motor_health::Message) -> Result<Feedback, String> {
        let producer = reporter("core", instance);
        parse_report(&sources(), &producer, msg, msg.timestamp, Instant::now())
    }

    /// The producer of the reports of `instance`, at the endpoint that serves them.
    fn reporter(core_node: &str, instance: &str) -> ProducerRef {
        ProducerRef::new(core_node, instance).at("motor_health".parse().expect("an endpoint"))
    }

    fn sources() -> HealthSources {
        let core = |instance| ProducerRef::new("core", instance);
        sources_of(
            PerArm::new([core("left_arm"), core("right_arm")]),
            PerArm::new([core("left_gripper"), core("right_gripper")]),
        )
    }

    /// Unwrap an arm parse, panicking on any other routing.
    fn arm(feedback: Feedback) -> (ArmId, ArmHealth) {
        match feedback {
            Feedback::ArmMotorHealth { arm, health } => (arm, *health),
            _ => panic!("routed off the arm slot"),
        }
    }

    fn gripper(feedback: Feedback) -> (ArmId, GripperHealth) {
        match feedback {
            Feedback::GripperMotorHealth { arm, health } => (arm, health),
            _ => panic!("routed off the gripper slot"),
        }
    }

    #[test]
    fn each_arm_and_its_gripper_is_its_own_source() {
        assert_eq!(
            sources()
                .into_iter()
                .map(|(producer, arm, limb)| (producer.instance_id, arm, limb))
                .collect::<Vec<_>>(),
            [
                ("left_arm".to_string(), LEFT, Limb::Arm),
                ("right_arm".to_string(), RIGHT, Limb::Arm),
                ("left_gripper".to_string(), LEFT, Limb::Gripper),
                ("right_gripper".to_string(), RIGHT, Limb::Gripper),
            ]
        );
    }

    #[test]
    fn an_instance_named_after_an_observed_limb_is_not_that_limb() {
        // Attribution is the whole wire identity, so another copy's limb,
        // whose id carries the same fragment name under its own prefix,
        // stays outside this panel's limbs.
        let bound = sources();
        for prefix in ["alpha", "left", "right_arm", "gripper_robot"] {
            for (producer, _, _) in &bound {
                let other_copy = reporter(
                    "jetson-1",
                    &format!("{prefix}_{}_inst", producer.instance_id),
                );
                assert!(classify(&bound, &other_copy).is_err());
            }
        }
    }

    #[test]
    fn unknown_remote_and_ambiguous_producers_are_refused() {
        let mut bound = sources();
        for producer in [
            reporter("core", "unknown"),
            reporter("another_robot", "left_arm"),
        ] {
            assert!(classify(&bound, &producer).is_err());
        }
        bound[1].0 = bound[0].0.clone();
        assert!(classify(&bound, &bound[0].0).is_err());
    }

    #[test]
    fn a_full_report_transposes_every_vector_per_motor() {
        let (from, health) = arm(parse_fresh("right_arm", &msg()).unwrap());
        assert_eq!(from, RIGHT);
        for (i, reading) in health.readings.iter().enumerate() {
            assert_eq!(reading.level, HealthLevel::Nominal);
            assert_eq!(reading.effort_fraction_rated, Some(0.10 + 0.01 * i as f64));
            assert_eq!(
                reading.effort_fraction_rated_sustained,
                Some(0.20 + 0.01 * i as f64)
            );
            assert_eq!(reading.effort_fraction_peak, Some(0.30 + 0.01 * i as f64));
            assert_eq!(reading.driver_temp_c, Some(40.0 + i as f64));
            assert_eq!(reading.winding_temp_c, Some(35.0 + i as f64));
        }
        assert_eq!(health.worst(), HealthLevel::Nominal);
    }

    #[test]
    fn a_not_sensed_report_parses_with_every_reading_absent() {
        let mut m = msg();
        m.effort_fraction_rated = vec![];
        m.effort_fraction_rated_sustained = vec![];
        m.effort_fraction_peak = vec![];
        m.driver_temp_c = vec![];
        m.winding_temp_c = vec![];
        let (from, health) = arm(parse_fresh("left_arm", &m).unwrap());
        assert_eq!(from, LEFT);
        for reading in &health.readings {
            assert_eq!(reading.effort_fraction_rated, None);
            assert_eq!(reading.effort_fraction_rated_sustained, None);
            assert_eq!(reading.effort_fraction_peak, None);
            assert_eq!(reading.driver_temp_c, None);
            assert_eq!(reading.winding_temp_c, None);
        }
    }

    #[test]
    fn mixed_sensing_is_legal_per_vector() {
        // A producer that measures torque but not temperature sends empty
        // temperature vectors alongside full torque ones.
        let mut m = msg();
        m.winding_temp_c = vec![];
        let (_, health) = arm(parse_fresh("left_arm", &m).unwrap());
        assert_eq!(health.readings[2].winding_temp_c, None);
        assert_eq!(health.readings[2].driver_temp_c, Some(42.0));
        assert_eq!(
            health.readings[2].effort_fraction_rated,
            Some(0.10 + 0.01 * 2.0)
        );
    }

    #[test]
    fn worst_reports_the_most_severe_joint() {
        let mut m = msg();
        m.level[4] = 2;
        let (_, health) = arm(parse_fresh("left_arm", &m).unwrap());
        assert_eq!(health.worst(), HealthLevel::Critical);
    }

    #[test]
    fn a_silent_joint_does_not_cost_the_arm_its_whole_report() {
        // A motor that stops answering is exactly when the panel is needed;
        // refusing the message would blank the six joints still talking.
        let mut m = msg();
        m.level[5] = 4;
        let (_, health) = arm(parse_fresh("left_arm", &m).unwrap());
        assert_eq!(health.readings[5].level, HealthLevel::NotReporting);
        assert_eq!(health.readings[0].level, HealthLevel::Nominal);
        assert_eq!(health.worst(), HealthLevel::NotReporting);
    }

    #[test]
    fn silence_outranks_every_condition_a_motor_can_report() {
        let mut m = msg();
        m.level = vec![3; ARM_DOF];
        m.level[2] = 4;
        let (_, health) = arm(parse_fresh("left_arm", &m).unwrap());
        assert_eq!(health.worst(), HealthLevel::NotReporting);
    }

    #[test]
    fn a_pre_aged_timestamp_rejects_the_report() {
        // A backlogged consumer must not re-stamp a stale report as fresh.
        let m = msg();
        let producer = reporter("core", "left_arm");
        let just_inside = m.timestamp + HEALTH_STALE_AFTER + TIMESTAMP_SKEW_ALLOWANCE;
        assert!(parse_report(&sources(), &producer, &m, just_inside, Instant::now()).is_ok());
        let past = just_inside + Duration::from_millis(1);
        assert!(parse_report(&sources(), &producer, &m, past, Instant::now()).is_err());
    }

    #[test]
    fn malformed_reports_reject() {
        let mut short_levels = msg();
        short_levels.level = vec![0; ARM_DOF - 1];
        assert!(parse_fresh("left_arm", &short_levels).is_err());

        let mut bad_level = msg();
        bad_level.level[0] = 5;
        assert!(parse_fresh("left_arm", &bad_level).is_err());

        assert!(
            parse_fresh("left_forklift", &msg()).is_err(),
            "an instance this panel has no slot for is dropped, not guessed"
        );
    }

    #[test]
    fn wrong_length_and_non_finite_readings_reject_per_vector() {
        type Field = fn(&mut motor_health::Message) -> &mut Vec<f64>;
        let fields: [(&str, Field); 5] = [
            ("effort_fraction_rated", |m| &mut m.effort_fraction_rated),
            ("effort_fraction_rated_sustained", |m| {
                &mut m.effort_fraction_rated_sustained
            }),
            ("effort_fraction_peak", |m| &mut m.effort_fraction_peak),
            ("driver_temp_c", |m| &mut m.driver_temp_c),
            ("winding_temp_c", |m| &mut m.winding_temp_c),
        ];
        for (name, field) in fields {
            let mut short = msg();
            field(&mut short).truncate(3);
            assert!(
                parse_fresh("left_arm", &short).is_err(),
                "short {name} must reject"
            );
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut poisoned = msg();
                field(&mut poisoned)[2] = bad;
                assert!(
                    parse_fresh("left_arm", &poisoned).is_err(),
                    "{bad} in {name} must reject"
                );
            }
        }
    }

    #[test]
    fn a_gripper_report_parses_as_its_single_motor() {
        let m = motor_health::Message {
            timestamp: SystemTime::now(),
            level: vec![1],
            effort_fraction_rated: vec![0.4],
            effort_fraction_rated_sustained: vec![0.35],
            effort_fraction_peak: vec![0.2],
            driver_temp_c: vec![41.0],
            winding_temp_c: vec![37.0],
        };
        let (from, health) = gripper(parse_fresh("left_gripper", &m).unwrap());
        assert_eq!(from, LEFT);
        let [reading] = health.readings;
        assert_eq!(reading.level, HealthLevel::Warning);
        assert_eq!(reading.effort_fraction_rated, Some(0.4));
        assert_eq!(reading.effort_fraction_rated_sustained, Some(0.35));
        assert_eq!(reading.effort_fraction_peak, Some(0.2));
    }

    #[test]
    fn a_gripper_report_with_arm_shaped_vectors_rejects() {
        // A bound gripper must report exactly one motor's readings.
        let mut m = msg();
        assert!(parse_fresh("right_gripper", &m).is_err());
        m.level = vec![0];
        assert!(
            parse_fresh("right_gripper", &m).is_err(),
            "readings must be empty or exactly one"
        );
    }
}
