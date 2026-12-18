//! Wheel samples waiting for the clock and the resulting base state.
//! The odometry integrates fresh samples in order and reports the newest.

use std::collections::VecDeque;
use std::time::SystemTime;

use control_core::planar_pose::PlanarPose;

use crate::control::{SILENT_AFTER_NS, WheelState, fresh_at};

/// One measurement of the base, as base_states and drive_states carry it:
/// when the wheels measured it (ns), its epoch's odometry_start_timestamp,
/// where the odometry places the robot frame, and the velocity it measures
/// (m/s, rad/s).
#[derive(Clone, Copy)]
pub struct StateReport {
    pub timestamp_ns: i64,
    pub odometry_start: SystemTime,
    pub pose: PlanarPose,
    pub linear: f64,
    pub angular: f64,
}

#[derive(Default)]
pub struct PendingWheels {
    samples: VecDeque<WheelState>,
}

impl PendingWheels {
    /// An earlier or corrected measurement supersedes any unreached
    /// samples at or after its stamp. Keep at most one silence window.
    pub fn push(&mut self, sample: WheelState) {
        if let (Some(first), Some(received)) = (self.first(), sample.received_ns)
            && first.timestamp_ns > received
            && sample.timestamp_ns - first.timestamp_ns > SILENT_AFTER_NS
        {
            return;
        }
        self.samples.retain(|older| {
            older.timestamp_ns != sample.timestamp_ns
                && fresh_at(older.timestamp_ns, sample.timestamp_ns)
        });
        self.samples.push_back(sample);
    }

    pub fn first(&self) -> Option<&WheelState> {
        self.samples.front()
    }

    /// A simulator can publish the wheels before its clock tick. Count
    /// that receipt at capture if no intervening limiter step ran.
    pub fn advance(&mut self, last_step_ns: Option<i64>, now_ns: i64) {
        for sample in &mut self.samples {
            let receipt = sample.received_ns.get_or_insert(now_ns);
            if *receipt < sample.timestamp_ns
                && sample.timestamp_ns <= now_ns
                && last_step_ns.is_none_or(|step| step <= *receipt)
            {
                *receipt = sample.timestamp_ns;
            }
        }
    }

    pub fn take_reached(&mut self, now_ns: i64) -> Option<WheelState> {
        while let Some(sample) = self.samples.pop_front_if(|s| {
            s.timestamp_ns <= now_ns && s.received_ns.is_some_and(|receipt| receipt <= now_ns)
        }) {
            if sample.fresh_at(now_ns) {
                return Some(sample);
            }
        }
        None
    }

    /// The listener can still be handing the loop an old sample after a rewind.
    pub fn discard_before(&mut self, steps_back: u64) -> bool {
        let queued = self.samples.len();
        self.samples
            .retain(|sample| sample.steps_back == steps_back);
        self.samples.len() < queued
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(timestamp_ns: i64) -> WheelState {
        WheelState {
            timestamp_ns,
            received_ns: None,
            steps_back: 0,
            positions: [0.0; 2],
            follower: "wheels".to_owned(),
        }
    }

    #[test]
    fn a_catch_up_step_keeps_a_late_wheel_measurement_until_receipt() {
        let mut pending = PendingWheels::default();
        pending.push(WheelState {
            received_ns: Some(20),
            ..sample(10)
        });
        pending.advance(Some(0), 25);
        assert!(pending.take_reached(10).is_none());
        assert_eq!(pending.take_reached(20).unwrap().timestamp_ns, 10);
    }

    #[test]
    fn a_distant_future_stamp_preserves_the_next_ticks_wheels() {
        let mut pending = PendingWheels::default();
        pending.push(sample(10));
        pending.push(WheelState {
            received_ns: Some(0),
            ..sample(11 + SILENT_AFTER_NS)
        });
        pending.advance(Some(0), 10);
        assert_eq!(pending.take_reached(10).unwrap().timestamp_ns, 10);
    }

    #[test]
    fn a_wheel_report_waiting_across_a_step_ages_from_the_first_clock_reading() {
        let mut pending = PendingWheels::default();
        let stamp = 3 * SILENT_AFTER_NS;
        pending.push(sample(stamp));
        pending.advance(None, 0);
        pending.advance(Some(0), 1);
        pending.advance(Some(1), stamp);
        assert!(pending.take_reached(stamp).is_none());
    }

    #[test]
    fn a_report_waits_until_the_clock_reads_its_stamp() {
        let mut pending = PendingWheels::default();
        pending.push(sample(10));
        pending.advance(None, 9);
        assert!(pending.take_reached(9).is_none());
        pending.advance(Some(9), 10);
        assert_eq!(pending.take_reached(10).unwrap().timestamp_ns, 10);
        assert!(pending.take_reached(10).is_none());
    }

    #[test]
    fn the_clock_takes_every_reached_sample_in_order() {
        let mut pending = PendingWheels::default();
        for stamp in [10, 20, 30] {
            pending.push(sample(stamp));
        }
        pending.advance(None, 25);
        assert_eq!(pending.take_reached(25).unwrap().timestamp_ns, 10);
        assert_eq!(pending.take_reached(25).unwrap().timestamp_ns, 20);
        assert!(pending.take_reached(25).is_none());
        pending.advance(Some(25), 30);
        assert_eq!(pending.take_reached(30).unwrap().timestamp_ns, 30);
    }

    #[test]
    fn a_report_stamped_more_than_the_silence_before_the_newest_leaves() {
        let mut pending = PendingWheels::default();
        pending.push(sample(0));
        pending.push(sample(SILENT_AFTER_NS));
        assert_eq!(pending.first().unwrap().timestamp_ns, 0);
        pending.push(sample(SILENT_AFTER_NS + 1));
        assert_eq!(pending.first().unwrap().timestamp_ns, SILENT_AFTER_NS);
    }

    #[test]
    fn a_rewind_discards_only_samples_received_before_it() {
        let mut pending = PendingWheels::default();
        pending.push(sample(10));
        pending.push(WheelState {
            steps_back: 1,
            ..sample(20)
        });
        assert!(pending.discard_before(1));
        pending.advance(None, 20);
        assert_eq!(pending.take_reached(20).unwrap().timestamp_ns, 20);
        pending.push(sample(30));
        assert!(pending.discard_before(1));
        assert!(pending.first().is_none());
    }
}
