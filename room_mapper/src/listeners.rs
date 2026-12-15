//! The listeners that fill the node's inputs: base_states into the odometry, with a read
//! of describe_base at each new odometry start, asked until it answers; and the lidar's
//! scans to the worker, with the lidar's place on the base looked up once its frame is known.

use std::sync::Arc;
use std::time::Duration;

use camera_core::sensor_mounts::{DESCRIBE_SENSORS_TIMEOUT, DescribedSensors, LIDAR_2D};
use control_core::asking;
use control_core::fault::Fault;
use control_core::footprint::Footprint;
use control_core::geometry::Pose;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::sync::lock_ignoring_poison;
use navigation_core::PaddedFootprint;
use peppygen::NodeRunner;
use peppygen::consumed_services::base::describe_base;
use peppygen::consumed_services::sensor_mounts::describe_sensors;
use peppygen::consumed_services::transform_lookup::lookup_transform;
use peppygen::consumed_topics::base::base_states;
use peppygen::consumed_topics::lidar::scan_stream;
use tokio::sync::mpsc;
use tracing::{info, warn};

use crate::inputs::{BaseFacts, FactsRead, Inputs, Mount};
use crate::lidar::ArrivedScan;
use crate::messages::{duration_ns, ns_of};
use crate::odometry::{Measurement, OdometryStart};

/// The frame the lidar's place is looked up in.
const BASE_FRAME: &str = "base_footprint";
/// How long a lookup of the lidar's place waits, transform_lookup's longest.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(1);
/// How long the node waits for a lookup's answer, on its clock and on the machine's clock,
/// whichever passes it first: the lookup's own wait, and as long again for the call and its
/// answer to cross the wire.
const LOOKUP_ANSWER: Duration = LOOKUP_TIMEOUT.saturating_mul(2);

/// Follows base_states until they end.
pub async fn follow_base(
    runner: Arc<NodeRunner>,
    inputs: Arc<Inputs>,
    padding: NonNegativeFinite,
    source_timeout: Duration,
) -> peppygen::Result<()> {
    let mut states = base_states::subscribe(&runner).await?;
    while let Some((_, state)) = states.next().await? {
        let start = OdometryStart(ns_of(state.odometry_start_timestamp));
        let Ok(odom_from_base) =
            Pose::parse(state.pose.position, state.pose.orientation).map(Pose::transform)
        else {
            warn!("a base_states holds a pose that is no transform; it is dropped");
            continue;
        };
        let measurement = Measurement {
            at_ns: ns_of(state.timestamp),
            odom_from_base,
        };
        let arrived = inputs.arrival_of(measurement.at_ns);
        let started = lock_ignoring_poison(&inputs.odometry).take(start, measurement);
        *lock_ignoring_poison(&inputs.base_arrived_ns) = Some(arrived);
        inputs.changed.notify_one();
        if started {
            info!("the base's odometry started: describe_base is read");
            inputs.facts.send_replace(FactsRead::Reading(start));
            tokio::spawn(read_facts(
                runner.clone(),
                inputs.clone(),
                start,
                padding,
                source_timeout,
            ));
        }
    }
    Ok(())
}

/// Reads describe_base for the odometry start `start`: asks until it answers, each ask
/// waiting the source timeout, and ends once a newer start began or the node stops.
async fn read_facts(
    runner: Arc<NodeRunner>,
    inputs: Arc<Inputs>,
    start: OdometryStart,
    padding: NonNegativeFinite,
    source_timeout: Duration,
) {
    let reading =
        move |read: &FactsRead| matches!(read, FactsRead::Reading(reading) if *reading == start);
    let stopped = runner.cancellation_token().clone();
    let mut superseded = inputs.facts.subscribe();
    let asker = runner.clone();
    let answer = asking::ask(
        "describe_base",
        async move {
            tokio::select! {
                () = stopped.cancelled() => {}
                _ = superseded.wait_for(|read| !reading(read)) => {}
            }
        },
        async move || {
            describe_base::poll(
                &asker,
                describe_base::bound_producer(&asker),
                source_timeout,
            )
            .await
            .map(|response| response.data)
        },
    )
    .await;
    let Some(answer) = answer else {
        return;
    };
    let read = match facts_of(&answer, padding) {
        Ok(facts) => FactsRead::Read(facts),
        Err(why) => FactsRead::Refused(why),
    };
    let refused = match &read {
        FactsRead::Refused(why) => Some(why.clone()),
        _ => None,
    };
    let stored = inputs.facts.send_if_modified(|current| {
        let ours = reading(current);
        if ours {
            *current = read;
        }
        ours
    });
    if stored && let Some(why) = refused {
        warn!(
            "the room mapper takes no scan until the base's odometry starts over, since it \
             refuses describe_base's answer: {why}"
        );
    }
    inputs.changed.notify_one();
}

/// What `answer` says of the base, its footprint padded by `padding`.
fn facts_of(
    answer: &describe_base::ResponseData,
    padding: NonNegativeFinite,
) -> Result<BaseFacts, String> {
    let commanded = match answer.odometry_source.as_str() {
        "measured" => false,
        "commanded" => true,
        other => {
            return Err(format!(
                "describe_base names the odometry source {other:?}, which base_state does not: \
                 run a base whose describe_base names \"measured\" or \"commanded\""
            ));
        }
    };
    let points: Vec<[f64; 2]> = answer
        .footprint
        .points
        .iter()
        .map(|point| [point.position[0], point.position[1]])
        .collect();
    let footprint = Footprint::parse(&points).map_err(|e| {
        format!(
            "describe_base's footprint is no outline: {e}; run a base whose describe_base \
             answers its footprint as an outline"
        )
    })?;
    let footprint = PaddedFootprint::new(&footprint, padding).map_err(|e| {
        format!(
            "footprint_padding_m pads describe_base's footprint to no outline: {e}; set the room \
             mapper's footprint_padding_m in its launcher below that"
        )
    })?;
    Ok(BaseFacts {
        commanded,
        footprint,
    })
}

/// Follows the scans of the lidar named `lidar` until they end, sending each to the worker.
/// At the first scan of a frame, sensor_mounts must name `lidar` a 2-D lidar fixed to the
/// base, of that frame, else the node stops; the frame is then looked up in base_footprint
/// until the lookup answers.
pub async fn follow_lidar(
    runner: Arc<NodeRunner>,
    inputs: Arc<Inputs>,
    worker: mpsc::UnboundedSender<ArrivedScan>,
    lidar: String,
    fault: Fault,
) -> peppygen::Result<()> {
    let mut scans = scan_stream::subscribe(&runner).await?;
    let mut fixed: Option<String> = None;
    while let Some((_, scan)) = scans.next().await? {
        let arrival = inputs.scan_arrives();
        let frame = scan.header.frame.clone();
        let lookup = lock_ignoring_poison(&inputs.mount).begin_lookup(&frame);
        *lock_ignoring_poison(&inputs.scan_arrived_ns) =
            Some(inputs.arrival_of(ns_of(scan.header.timestamp)));
        if lookup {
            if fixed.as_ref() != Some(&frame) {
                if !fixed_to_the_base(&runner, &inputs, &lidar, &frame, &fault).await {
                    continue;
                }
                fixed = Some(frame.clone());
            }
            place_lidar(&runner, &inputs, &frame).await;
        }
        let arrived = ArrivedScan {
            arrival,
            stamp_ns: ns_of(scan.header.timestamp),
            frame,
            min_angle_rad: scan.min_angle_rad,
            angle_increment_rad: scan.angle_increment_rad,
            time_increment_s: scan.time_increment_s,
            min_range_m: scan.min_range_m,
            max_range_m: scan.max_range_m,
            ranges: scan.ranges,
        };
        if worker.send(arrived).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Whether sensor_mounts names `lidar` a 2-D lidar fixed to the base, of the frame `frame`
/// its scan names. Another answer raises `fault`, a lidar a part carries among them; a
/// describe_sensors that does not answer leaves the mount failing.
async fn fixed_to_the_base(
    runner: &Arc<NodeRunner>,
    inputs: &Arc<Inputs>,
    lidar: &str,
    frame: &str,
    fault: &Fault,
) -> bool {
    let answered = describe_sensors::poll(
        runner,
        describe_sensors::bound_producer(runner),
        DESCRIBE_SENSORS_TIMEOUT,
    )
    .await;
    match answered {
        Ok(response) => match lidar_check(&described(response.data), lidar, frame) {
            Ok(()) => true,
            Err(why) => {
                fault.raise(why, || runner.cancellation_token().cancel());
                false
            }
        },
        Err(error) => {
            failing(
                inputs,
                frame,
                format!("describe_sensors did not answer: {error}"),
            );
            false
        }
    }
}

/// The mount of the lidar failing, for `why`, which the log gives.
fn failing(inputs: &Inputs, frame: &str, why: String) {
    *lock_ignoring_poison(&inputs.mount) = Mount::Failing {
        frame: frame.to_string(),
        why: why.clone(),
    };
    warn!("the lidar's place on the base: {why}");
}

/// Looks the lidar's frame up in base_footprint on transform_lookup; a lookup that fails,
/// or that the node's clock passes [`LOOKUP_ANSWER`] unanswered, leaves the mount failing,
/// its failure logged.
async fn place_lidar(runner: &Arc<NodeRunner>, inputs: &Arc<Inputs>, frame: &str) {
    let request = lookup_transform::Request::new(
        BASE_FRAME.to_string(),
        frame.to_string(),
        None,
        None,
        LOOKUP_TIMEOUT.as_secs_f64(),
    );
    let deadline_ns = inputs
        .clock
        .now_ns()
        .saturating_add(duration_ns(LOOKUP_ANSWER));
    // The answer first, so an answer that came on the tick that passes the deadline counts.
    let answered = tokio::select! {
        biased;
        answered = lookup_transform::poll(
            runner,
            lookup_transform::bound_producer(runner),
            LOOKUP_ANSWER,
            request,
        ) => answered,
        () = inputs.clock.until(deadline_ns) => {
            return failing(
                inputs,
                frame,
                format!(
                    "the lookup of {frame} in {BASE_FRAME} got no answer within {} s of the \
                     node's clock",
                    LOOKUP_ANSWER.as_secs_f64()
                ),
            );
        }
    };
    match answered {
        Ok(response) => match Pose::parse(response.data.position, response.data.orientation)
            .map(Pose::transform)
        {
            Ok(base_from_lidar) => {
                *lock_ignoring_poison(&inputs.mount) = Mount::Placed {
                    frame: frame.to_string(),
                    base_from_lidar,
                };
                info!("the lidar {frame} stands on the base");
            }
            Err(error) => failing(
                inputs,
                frame,
                format!("the lookup of {frame} gave no transform: {error}"),
            ),
        },
        Err(error) => failing(
            inputs,
            frame,
            format!(
                "the lookup of {frame} in {BASE_FRAME} failed: {}",
                lookup_transform::Failure::of(&error)
                    .map_or_else(|| error.to_string(), |failure| failure.to_string())
            ),
        ),
    }
}

/// The four arrays of `answer` that place each sensor.
fn described(answer: describe_sensors::ResponseData) -> DescribedSensors {
    DescribedSensors {
        sensor_names: answer.sensor_names,
        sensor_kinds: answer.sensor_kinds,
        sensor_frames: answer.sensor_frames,
        carried_by: answer.carried_by,
    }
}

/// Refuses a lidar `lidar` that `answer` does not name a 2-D lidar fixed to the base, an
/// answer whose arrays do not give each sensor one kind, one frame and one carrier, and a
/// frame of the lidar's scans other than the one the answer gives the lidar.
fn lidar_check(answer: &DescribedSensors, lidar: &str, frame: &str) -> Result<(), String> {
    let described = answer
        .fixed_to_the_base(LIDAR_2D, lidar)
        .map_err(|refusal| refusal.to_string())?;
    if described.as_str() == frame {
        return Ok(());
    }
    Err(format!(
        "the lidar {lidar:?} names the frame {frame:?} in its scans, where sensor_mounts gives \
         it the frame {:?}: bind the lidar link and the sensor_mounts link to one robot",
        described.as_str()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// describe_base's answer of a measured base whose footprint has `points`.
    fn described(points: &[[f64; 2]]) -> describe_base::ResponseData {
        describe_base::ResponseData {
            base_name: "base".into(),
            odometry_source: "measured".into(),
            linear_limits: describe_base::ResponseDataLinearLimits {
                min_velocity: [-0.5, 0.0],
                max_velocity: [0.5, 0.0],
                max_acceleration: [1.0, 0.0],
                max_deceleration: [1.0, 0.0],
                deadband: [0.02, 0.0],
                rest_velocity: [0.002, 0.0],
            },
            angular_limits: describe_base::ResponseDataAngularLimits {
                min_rate: -1.5,
                max_rate: 1.5,
                max_acceleration: 3.0,
                max_deceleration: 3.0,
                deadband: 0.04,
                rest_rate: 0.004,
            },
            footprint: describe_base::ResponseDataFootprint {
                frame: "base_footprint".into(),
                timestamp: None,
                points: points
                    .iter()
                    .map(|[x, y]| describe_base::ResponseDataFootprintPointsItem {
                        position: [*x, *y, 0.0],
                    })
                    .collect(),
            },
        }
    }

    fn padding(padding_m: f64) -> NonNegativeFinite {
        NonNegativeFinite::parse(padding_m).expect("a padding")
    }

    // A footprint that is no outline is refused saying which base to run, and a padding
    // that pads the footprint to no outline saying which parameter to lower.
    #[test]
    fn a_footprint_or_a_padding_that_makes_no_outline_is_refused_with_what_to_change() {
        let refusal = facts_of(&described(&[[0.2, 0.1], [-0.2, 0.1]]), padding(0.01))
            .expect_err("two points");
        assert!(
            refusal.starts_with("describe_base's footprint is no outline: ")
                && refusal.ends_with(
                    "; run a base whose describe_base answers its footprint as an outline"
                ),
            "{refusal}"
        );
        // navigation_core's outline whose point 0 a padding of 0.01 m moves across the edge
        // from point 1 to point 2.
        let narrow = [[-0.06, 0.23], [0.06, 0.33], [-0.33, 0.03], [0.42, -0.28]];
        let refusal = facts_of(&described(&narrow), padding(0.01)).expect_err("crossing");
        assert!(
            refusal
                .starts_with("footprint_padding_m pads describe_base's footprint to no outline: ")
                && refusal.ends_with(
                    "; set the room mapper's footprint_padding_m in its launcher below that"
                ),
            "{refusal}"
        );
        assert!(facts_of(&described(&narrow), padding(0.0)).is_ok());
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    /// A chest camera, and the lidar `lidar` on the frame `lidar_frame` that `carried_by`
    /// carries.
    fn answer(carried_by: &str) -> DescribedSensors {
        DescribedSensors {
            sensor_names: strings(&["chest", "lidar"]),
            sensor_kinds: strings(&["rgbd_camera", "lidar_2d"]),
            sensor_frames: strings(&["chest_color_optical_frame", "lidar_frame"]),
            carried_by: strings(&["", carried_by]),
        }
    }

    #[test]
    fn a_lidar_fixed_to_the_base_passes_and_a_carried_one_is_refused() {
        assert_eq!(lidar_check(&answer(""), "lidar", "lidar_frame"), Ok(()));
        let refusal =
            lidar_check(&answer("left_arm"), "lidar", "lidar_frame").expect_err("carried");
        assert!(
            refusal.starts_with(
                "sensor_mounts' describe_sensors names \"lidar\" a sensor that \"left_arm\" \
                 carries"
            ),
            "{refusal}"
        );
    }

    // A name sensor_mounts gives no sensor, the name of a camera, and scans that name a
    // frame other than the lidar's are refused.
    #[test]
    fn a_name_no_lidar_has_and_another_frame_are_refused() {
        let unnamed = lidar_check(&answer(""), "rear_lidar", "lidar_frame").expect_err("unnamed");
        assert!(
            unnamed.starts_with("sensor_mounts' describe_sensors names no sensor \"rear_lidar\""),
            "{unnamed}"
        );
        let camera = lidar_check(&answer(""), "chest", "lidar_frame").expect_err("a camera");
        assert!(
            camera.starts_with(
                "sensor_mounts' describe_sensors names \"chest\" a sensor of \"rgbd_camera\""
            ),
            "{camera}"
        );
        assert_eq!(
            lidar_check(&answer(""), "lidar", "rear_lidar_frame"),
            Err(
                "the lidar \"lidar\" names the frame \"rear_lidar_frame\" in its scans, where \
                 sensor_mounts gives it the frame \"lidar_frame\": bind the lidar link and the \
                 sensor_mounts link to one robot"
                    .to_string()
            )
        );
    }

    #[test]
    fn an_answer_whose_arrays_differ_in_length_is_refused() {
        let mut short = answer("");
        short.carried_by.pop();
        assert_eq!(
            lidar_check(&short, "lidar", "lidar_frame"),
            Err(
                "sensor_mounts' describe_sensors names 2 sensors and gives 2 sensor_kinds, 2 \
                 sensor_frames and 1 carried_by: one of each for each sensor"
                    .to_string()
            )
        );
    }
}
