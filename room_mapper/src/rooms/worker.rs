//! The worker: each scan of the lidar, in arrival order, measured once the odometry
//! encloses its sweep and handed to the room, and map_poses and the transform map to odom
//! of each answer published. A scan waits for base_states that enclose its sweep and for
//! the read of describe_base at a new odometry start; it is dropped while the lidar's place
//! on the base is unknown or describe_base gave no footprint. A scan waits for odometry
//! while its sweep lies within the odometry window around the node clock. A search that
//! no scan reaches within the source timeout ends.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use control_core::latched_log::LatchedLog;
use control_core::node_clock::duration_ns;
use control_core::sync::lock_ignoring_poison;
use peppygen::NodeRunner;
use peppygen::emitted_topics::room_map::map_poses;
use peppygen::emitted_topics::transforms::transforms;
use tokio::sync::mpsc;
use tracing::warn;

use crate::geometry::on_floor;
use crate::inputs::{FactsRead, Inputs, Mount};
use crate::lidar::{ArrivedScan, Measurement};
use crate::messages::{orientation_of, position_of, time_of};
use crate::odometry::{BASE_TIMEOUT_NS, KEPT_NS};
use crate::rooms::members::MAP_FRAME;
use crate::rooms::state::{Answer, RoomState};

/// The frames of the transform the node publishes.
const ODOMETRY_FRAME: &str = "odom";

/// Runs the worker until the lidar's scans end, publishing on map_poses and transforms.
pub async fn run(
    runner: Arc<NodeRunner>,
    room: Arc<Mutex<RoomState>>,
    inputs: Arc<Inputs>,
    mut scans: mpsc::UnboundedReceiver<ArrivedScan>,
    source_timeout: Duration,
) -> peppygen::Result<()> {
    let map_poses = map_poses::declare_publisher(&runner).await?;
    let transforms = transforms::declare_publisher(&runner).await?;
    // Publishes map_poses and the transform map to odom of an answer, stamped at its scan.
    let publish = async |answer: Answer| {
        let stamp = time_of(answer.map_pose.stamp_ns);
        let pose = answer.map_pose;
        let transform = transforms::MessageTransformsItem {
            frame: MAP_FRAME.to_string(),
            child_frame: ODOMETRY_FRAME.to_string(),
            position: position_of(answer.map_from_odometry),
            orientation: orientation_of(answer.map_from_odometry),
        };
        let pose_message = map_poses::build_message(
            MAP_FRAME.to_string(),
            stamp,
            answer.map_name,
            position_of(pose.pose),
            orientation_of(pose.pose),
            pose.deviations.position_std_m,
            pose.deviations.yaw_std_rad,
            pose.localized,
            time_of(answer.load_unix_ns),
            time_of(answer.odometry_start.0),
            map_poses::MessageMapFromOdometry {
                frame: transform.frame.clone(),
                child_frame: transform.child_frame.clone(),
                position: transform.position,
                orientation: transform.orientation,
            },
        );
        let transform_message = transforms::build_message(
            stamp,
            vec![transform],
            time_of(answer.transform_start_unix_ns),
        );
        for (topic, message, publisher) in [
            ("map_poses", pose_message, &map_poses),
            ("transforms", transform_message, &transforms),
        ] {
            let sent = match message {
                Ok(payload) => publisher.publish(payload).await,
                Err(error) => Err(error),
            };
            if let Err(error) = sent {
                warn!("{topic} is not published: {error}");
            }
        }
    };
    let mut waiting: VecDeque<ArrivedScan> = VecDeque::new();
    let dropped = LatchedLog::warn("scans of the lidar are dropped");
    let timeout_ns = duration_ns(source_timeout);
    let mut scanned_ns = inputs.clock.now_ns();
    loop {
        // A scan, a change of the inputs a waiting scan reads, or the lidar's silence past
        // the source timeout since its newest scan.
        // Scans first, so a scan that arrived is received before the silence it ends.
        tokio::select! {
            biased;
            arrived = scans.recv() => match arrived {
                Some(scan) => {
                    scanned_ns = scan.received_ns;
                    waiting.push_back(scan);
                }
                None => return Ok(()),
            },
            () = inputs.changed.notified() => {}
            () = inputs.clock.until(scanned_ns.saturating_add(timeout_ns)) => {
                tokio::task::block_in_place(|| lock_ignoring_poison(&room).search_went_silent());
                scanned_ns = inputs.clock.now_ns();
            }
        }
        while let Some(scan) = waiting.front() {
            let Some(answered) = take(&room, &inputs, scan, &dropped) else {
                break;
            };
            waiting.pop_front();
            let Some(answer) = answered else {
                continue;
            };
            publish(answer).await;
        }
    }
}

/// A waiting sweep can reach back over retained odometry and lead the clock by
/// as much as a pending base measurement. The next scan waits behind it.
fn within_window(now_ns: u64, first_ray_ns: i64, last_ray_ns: i64) -> bool {
    let now = i64::try_from(now_ns).unwrap_or(i64::MAX);
    let window = now - KEPT_NS..=now.saturating_add(BASE_TIMEOUT_NS as i64);
    window.contains(&first_ray_ns) && window.contains(&last_ray_ns)
}

/// What a dropped scan was waiting for.
fn stale_reason(facts: &FactsRead) -> &'static str {
    match facts {
        FactsRead::Reading(_) => {
            "describe_base has not answered since the base's odometry started: check the \
             base's node"
        }
        FactsRead::NoOdometry | FactsRead::Read(_) | FactsRead::Refused(_) => {
            "the sweep lies outside the wait for odometry, 10 s behind to 0.5 s ahead of the \
             node clock. Check the lidar clock and that the base's node publishes base_states"
        }
    }
}

/// The room's answer to `scan`: none while the scan waits for base_states that enclose it or
/// for the read of describe_base; `Some(None)` for a scan taken or dropped with no answer.
/// The room is held while the scan is taken, and the odometry only while it is measured.
fn take(
    room: &Mutex<RoomState>,
    inputs: &Inputs,
    scan: &ArrivedScan,
    dropped: &LatchedLog,
) -> Option<Option<Answer>> {
    let mount = match &*lock_ignoring_poison(&inputs.mount) {
        Mount::Placed {
            frame,
            base_from_lidar,
        } if *frame == scan.frame => *base_from_lidar,
        // No scan is taken without the lidar's place on the base.
        _ => return Some(None),
    };
    let wait = |last_ray_ns, facts: &FactsRead| {
        if within_window(inputs.clock.now_ns(), scan.stamp_ns, last_ray_ns) {
            return None;
        }
        dropped.failure(stale_reason(facts));
        Some(None)
    };
    let footprint = match &*inputs.facts.borrow() {
        FactsRead::Read(facts) => facts.footprint.clone(),
        facts @ FactsRead::Reading(_) => return wait(scan.stamp_ns, facts),
        FactsRead::NoOdometry | FactsRead::Refused(_) => return Some(None),
    };
    let laser = match scan.laser_scan(&mount, &footprint) {
        Ok(laser) => laser,
        Err(error) => {
            warn!("a scan of the lidar is refused: {error:?}");
            return Some(None);
        }
    };
    // The room's lock comes before the odometry's, as the members take them.
    let mut room = tokio::task::block_in_place(|| lock_ignoring_poison(room));
    let (measured, kept) = {
        let odometry = lock_ignoring_poison(&inputs.odometry);
        let measured = match scan.measure(laser, &mount, &odometry) {
            Measurement::Waiting { last_ray_ns } => {
                return wait(last_ray_ns, &inputs.facts.borrow());
            }
            Measurement::Never => {
                dropped.failure(
                    "the base's odometry kept does not hold their time: the worker falls behind \
                     the lidar, or the odometry started over during a sweep",
                );
                return Some(None);
            }
            Measurement::PastTheClock => {
                dropped.failure(
                    "a scan's timestamp and its sweep, its time_increment_s over its rays, add \
                     to a time past the clock's range: check the lidar's node",
                );
                return Some(None);
            }
            Measurement::Measured(measured) => {
                dropped.success();
                measured
            }
        };
        let kept = odometry.kept_of(measured.start);
        (measured, kept)
    };
    let odometry_at = |at_ns: i64| kept.as_ref()?.at(at_ns).and_then(|pose| on_floor(&pose));
    Some(tokio::task::block_in_place(|| {
        room.take_scan(&measured, odometry_at)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::odometry::OdometryStart;

    #[test]
    fn either_end_of_a_waiting_sweep_can_reach_the_odometry_window() {
        let now = 2 * KEPT_NS;
        let waits = |first, last| within_window(now as u64, first, last);
        for edge in [now - KEPT_NS, now + BASE_TIMEOUT_NS as i64] {
            assert!(waits(now, edge) && waits(edge, now));
            let outside = edge + (edge - now).signum();
            assert!(!waits(now, outside) && !waits(outside, now));
        }
        assert!(!within_window((now + KEPT_NS + 1) as u64, now, now));
    }

    #[test]
    fn a_stale_scan_names_describe_base_while_its_read_runs_and_base_states_otherwise() {
        let waiting_for_the_read = stale_reason(&FactsRead::Reading(OdometryStart(1)));
        assert!(
            waiting_for_the_read.starts_with("describe_base has not answered"),
            "{waiting_for_the_read}"
        );
        for facts in [
            FactsRead::NoOdometry,
            FactsRead::Refused("no outline".to_owned()),
        ] {
            let reason = stale_reason(&facts);
            assert!(
                reason.ends_with("publishes base_states"),
                "{facts:?}: {reason}"
            );
        }
    }
}
