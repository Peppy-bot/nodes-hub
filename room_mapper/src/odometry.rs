//! The base's odometry, from base_state's base_states: the measurements of the current
//! odometry start and of the one before it, and where the robot frame stood in odom at the
//! times of a span that two measurements of one start enclose, interpolated as transforms
//! interpolates (tf2's linear blend of the position and slerp of the orientation,
//! frame_tree's `Transform::interpolated`).

use std::collections::{HashSet, VecDeque};

use frame_tree::Transform;

/// How long (ns) the measurements of a start are kept back from its newest: tf2's
/// default cache time, 10 s (tf2 buffer_core.h `DEFAULT_CACHE_TIME`), over which AMCL's
/// buffer carries an initial pose from its stamp.
pub const KEPT_NS: i64 = 10_000_000_000;

/// When an odometry started, base_state's odometry_start_timestamp (ns, the wall clock of
/// the machine that runs the base's node).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OdometryStart(pub i64);

/// How long room_map accepts a base_states measurement and its reception as current.
pub(crate) const BASE_TIMEOUT_NS: u64 = 500_000_000;

/// One base_states pose and its measurement and reception times on the robot clock.
#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub at_ns: i64,
    pub received_ns: u64,
    pub odom_from_base: Transform,
}

impl Measurement {
    pub fn current_at(&self, now_ns: u64) -> bool {
        self.received_ns <= now_ns
            && now_ns - self.received_ns <= BASE_TIMEOUT_NS
            && now_ns
                .checked_sub(self.at_ns as u64)
                .is_some_and(|age| age <= BASE_TIMEOUT_NS)
    }
}

/// The measurements kept of one odometry start, in time order.
#[derive(Debug, Clone)]
pub struct KeptStart(VecDeque<Measurement>);

impl KeptStart {
    /// Where the robot frame stood in odom at `at_ns`; none unless two measurements enclose
    /// the time.
    pub fn at(&self, at_ns: i64) -> Option<Transform> {
        let (first, last) = (self.0.front()?, self.0.back()?);
        (first.at_ns <= at_ns && at_ns <= last.at_ns).then(|| pose_at(&self.0, at_ns))
    }
}

/// Where the robot frame stood over a span of time, against the odometry.
#[derive(Debug, Clone)]
pub enum Span {
    /// Two measurements of `start` enclose the span: the robot frame in odom at each time
    /// asked, in the order asked.
    Enclosed {
        start: OdometryStart,
        poses: Vec<Transform>,
    },
    /// The newest start may yet enclose the span: no measurement of it at or after the
    /// span's end has arrived.
    Waiting,
    /// No start encloses the span, and none will: a newer start began within it or after
    /// it, or its measurements are older than the measurements kept.
    Never,
}

/// The measurements of the current odometry start and of the one before it.
#[derive(Debug, Default)]
pub struct Odometry {
    /// Each start with its measurements in time order, the older start first: at most two.
    starts: VecDeque<(OdometryStart, VecDeque<Measurement>)>,
    /// Every start the odometry has taken, one more each time the base's odometry starts
    /// over.
    seen: HashSet<OdometryStart>,
    /// Reports that precede their clock ticks, in increasing timestamp order.
    pending: VecDeque<(OdometryStart, Measurement)>,
}

impl Odometry {
    /// Takes `measurement` of `start`: true when it begins a new start, which ends the
    /// start before the current one. A measurement of a start the odometry has taken
    /// before that is not the current one, or one no newer than its start's newest, is
    /// dropped.
    pub fn take(&mut self, start: OdometryStart, measurement: Measurement) -> bool {
        if measurement.at_ns as u64 > measurement.received_ns.saturating_add(BASE_TIMEOUT_NS) {
            tracing::warn!(
                "base_states is over 0.5 s ahead of the mapper. Synchronize the base and mapper clocks"
            );
            return false;
        }
        if measurement.at_ns as u64 > measurement.received_ns {
            if self.seen.contains(&start)
                && self
                    .starts
                    .back()
                    .is_some_and(|(latest, _)| *latest != start)
            {
                return false;
            }
            let at = self
                .pending
                .partition_point(|(_, next)| next.at_ns < measurement.at_ns);
            if self
                .pending
                .get(at)
                .is_none_or(|(_, next)| next.at_ns != measurement.at_ns)
            {
                self.pending.truncate(at);
                self.pending.push_back((start, measurement));
            }
            return false;
        }
        self.accept(start, measurement)
    }

    pub fn pending_ns(&self) -> Option<u64> {
        self.pending.front().map(|(_, next)| next.at_ns as u64)
    }

    /// Makes a report visible at its tick and returns any odometry start it begins.
    pub fn advance(&mut self, now_ns: u64) -> Option<OdometryStart> {
        if self.pending_ns()? > now_ns {
            return None;
        }
        let (start, measurement) = self.pending.pop_front()?;
        self.accept(start, measurement).then_some(start)
    }

    fn accept(&mut self, start: OdometryStart, measurement: Measurement) -> bool {
        let started = if let Some((_, measurements)) = self
            .starts
            .back_mut()
            .filter(|(current, _)| *current == start)
        {
            let newer = measurements
                .back()
                .is_none_or(|newest| measurement.at_ns > newest.at_ns);
            if !newer {
                return false;
            }
            measurements.push_back(measurement);
            prune(measurements);
            false
        } else {
            if !self.seen.insert(start) {
                return false;
            }
            self.starts
                .push_back((start, VecDeque::from([measurement])));
            if self.starts.len() > 2 {
                self.starts.pop_front();
            }
            true
        };
        if measurement.at_ns as u64 <= measurement.received_ns {
            self.pending.clear();
        }
        started
    }

    /// The newest measurement and its start.
    pub fn newest(&self) -> Option<(OdometryStart, Measurement)> {
        let (start, measurements) = self.starts.back()?;
        Some((*start, *measurements.back()?))
    }

    /// The measurements kept of `start`, which a reader holds without the odometry's lock;
    /// none for a start the odometry does not keep.
    pub fn kept_of(&self, start: OdometryStart) -> Option<KeptStart> {
        let (_, measurements) = self.starts.iter().find(|(kept, _)| *kept == start)?;
        Some(KeptStart(measurements.clone()))
    }

    /// Where the robot frame stood in odom at each of `times` (ns), once two
    /// measurements of one start enclose the earliest and the latest of them.
    pub fn span(&self, times: &[i64]) -> Span {
        let (Some(&earliest), Some(&latest)) = (times.iter().min(), times.iter().max()) else {
            return Span::Never;
        };
        let Some((newest_start, newest)) = self.starts.back() else {
            return Span::Waiting;
        };
        let begins_by = |measurements: &VecDeque<Measurement>| {
            measurements
                .front()
                .is_some_and(|first| first.at_ns <= earliest)
        };
        let ends_by = |measurements: &VecDeque<Measurement>| {
            measurements.back().is_some_and(|last| last.at_ns >= latest)
        };
        if begins_by(newest) {
            return if ends_by(newest) {
                enclosed(*newest_start, newest, times)
            } else {
                Span::Waiting
            };
        }
        // The newest start began after the earliest time, and the start before it, if one
        // is kept, takes no more measurements.
        match self.starts.iter().rev().nth(1) {
            Some((start, measurements)) if begins_by(measurements) && ends_by(measurements) => {
                enclosed(*start, measurements, times)
            }
            _ => Span::Never,
        }
    }
}

/// The span `times` within `measurements` of `start`, which enclose it.
fn enclosed(start: OdometryStart, measurements: &VecDeque<Measurement>, times: &[i64]) -> Span {
    Span::Enclosed {
        start,
        poses: times
            .iter()
            .map(|&at_ns| pose_at(measurements, at_ns))
            .collect(),
    }
}

/// The robot frame in odom at `at_ns`, between the two measurements that enclose it.
fn pose_at(measurements: &VecDeque<Measurement>, at_ns: i64) -> Transform {
    let after = measurements.partition_point(|measurement| measurement.at_ns < at_ns);
    let newer = measurements[after];
    if newer.at_ns == at_ns || after == 0 {
        return newer.odom_from_base;
    }
    let older = measurements[after - 1];
    let ratio = (at_ns - older.at_ns) as f64 / (newer.at_ns - older.at_ns) as f64;
    older
        .odom_from_base
        .interpolated(&newer.odom_from_base, ratio)
        .expect("a blend of two transforms is a transform")
}

/// Drops the measurements older than [`KEPT_NS`] before the newest, keeping the newest
/// one before that bound, so a time at the bound stays enclosed.
fn prune(measurements: &mut VecDeque<Measurement>) {
    let Some(newest) = measurements.back() else {
        return;
    };
    let bound = newest.at_ns - KEPT_NS;
    let before_bound = measurements.partition_point(|measurement| measurement.at_ns < bound);
    measurements.drain(..before_bound.saturating_sub(1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame_tree::UnitQuaternion;

    const FIRST: OdometryStart = OdometryStart(1);
    const SECOND: OdometryStart = OdometryStart(2);

    /// base_footprint at `x` along odom's x, turned by `yaw`, at `at_ns`.
    fn measured(at_ns: i64, x: f64, yaw: f64) -> Measurement {
        Measurement {
            at_ns,
            received_ns: at_ns as u64,
            odom_from_base: Transform::new(
                [x, 0.0, 0.0],
                UnitQuaternion::from_yaw(yaw).expect("a finite yaw"),
            )
            .expect("a transform"),
        }
    }

    #[test]
    fn a_base_report_expires_half_a_second_after_the_earlier_of_measurement_and_receipt() {
        for (stamp, receipt) in [(10, 20), (20, 10)] {
            let report = Measurement {
                received_ns: receipt,
                ..measured(stamp, 1.0, 0.0)
            };
            assert!(report.current_at(20));
            assert!(report.current_at(500_000_010));
            assert!(!report.current_at(500_000_011));
            assert!(!report.current_at(19));
        }
    }

    #[test]
    fn ignored_reports_leave_the_accepted_pose_and_its_receipt_time_together() {
        let mut odometry = Odometry::default();
        odometry.take(FIRST, measured(1, 0.0, 0.0));
        let report = |stamp, receipt| Measurement {
            received_ns: receipt,
            ..measured(stamp, stamp as f64, 0.0)
        };
        assert!(odometry.take(SECOND, report(30, 30)));
        for (start, stamp) in [(SECOND, 29), (SECOND, 30), (FIRST, 31)] {
            odometry.take(start, report(stamp, 500_000_031));
            let (start, saved) = odometry.newest().unwrap();
            assert_eq!((start, saved.at_ns, saved.received_ns), (SECOND, 30, 30));
            assert!(!saved.current_at(500_000_031));
        }
    }

    #[test]
    fn a_report_ahead_of_its_tick_waits_with_its_original_receipt_time() {
        let mut odometry = Odometry::default();
        let report = Measurement {
            received_ns: 10,
            ..measured(20, 1.0, 0.0)
        };
        assert!(!odometry.take(FIRST, report));
        assert_eq!(odometry.pending_ns(), Some(20));
        assert!(!odometry.take(
            FIRST,
            Measurement {
                received_ns: 15,
                ..report
            }
        ));
        odometry.take(
            FIRST,
            Measurement {
                at_ns: 21,
                ..report
            },
        );
        assert_eq!(odometry.advance(19), None);
        assert!(odometry.newest().is_none());
        assert_eq!(odometry.advance(20), Some(FIRST));
        assert_eq!(odometry.newest().unwrap().1.received_ns, 10);
        assert_eq!(odometry.pending_ns(), Some(21));
        assert_eq!(odometry.advance(21), None);
        assert_eq!(odometry.newest().unwrap().1.at_ns, 21);
        assert_eq!(odometry.pending_ns(), None);
        assert!(odometry.take(SECOND, measured(21, 0.0, 0.0)));
        odometry.take(
            SECOND,
            Measurement {
                at_ns: 30,
                received_ns: 21,
                ..report
            },
        );
        odometry.take(
            FIRST,
            Measurement {
                at_ns: 25,
                received_ns: 21,
                ..report
            },
        );
        assert_eq!(odometry.pending_ns(), Some(30));
    }

    #[test]
    fn a_current_report_supersedes_one_half_a_second_ahead() {
        let mut odometry = Odometry::default();
        assert!(odometry.take(FIRST, measured(1, 0.0, 0.0)));
        let ahead = Measurement {
            received_ns: 10,
            ..measured(500_000_011, 9.0, 0.0)
        };
        assert!(!odometry.take(SECOND, ahead));
        assert_eq!(odometry.pending_ns(), None);
        for start in [FIRST, SECOND] {
            assert!(!odometry.take(
                start,
                Measurement {
                    at_ns: 500_000_010,
                    ..ahead
                }
            ));
            assert_eq!(odometry.pending_ns(), Some(500_000_010));
            assert!(matches!(odometry.span(&[16]), Span::Waiting));
            let current = if start == FIRST { 10 } else { 11 };
            odometry.take(FIRST, measured(current, 1.0, 0.0));
            assert_eq!(odometry.pending_ns(), None);
            assert_eq!(odometry.advance(500_000_010), None);
            let (start, saved) = odometry.newest().unwrap();
            assert_eq!((start, saved.at_ns), (FIRST, current));
        }
    }

    fn placed(span: Span) -> (OdometryStart, Vec<(f64, f64)>) {
        let Span::Enclosed { start, poses } = span else {
            panic!("enclosed, got {span:?}");
        };
        let places = poses
            .iter()
            .map(|pose| (pose.position()[0], pose.orientation().yaw()))
            .collect();
        (start, places)
    }

    #[test]
    fn a_span_two_measurements_enclose_is_placed_between_them() {
        let mut odometry = Odometry::default();
        assert!(odometry.take(FIRST, measured(0, 0.0, 0.0)));
        assert!(!odometry.take(FIRST, measured(100, 1.0, 0.5)));
        let (start, places) = placed(odometry.span(&[0, 25, 100]));
        assert_eq!(start, FIRST);
        assert!((places[0].0 - 0.0).abs() < 1e-12 && (places[2].0 - 1.0).abs() < 1e-12);
        assert!((places[1].0 - 0.25).abs() < 1e-12, "{places:?}");
        assert!((places[1].1 - 0.125).abs() < 1e-12, "{places:?}");
    }

    #[test]
    fn a_span_past_the_newest_measurement_waits_for_one_after_it() {
        let mut odometry = Odometry::default();
        assert!(
            matches!(odometry.span(&[10, 20]), Span::Waiting),
            "no measurement yet"
        );
        odometry.take(FIRST, measured(0, 0.0, 0.0));
        odometry.take(FIRST, measured(15, 1.0, 0.0));
        assert!(matches!(odometry.span(&[10, 20]), Span::Waiting));
        odometry.take(FIRST, measured(30, 2.0, 0.0));
        assert_eq!(placed(odometry.span(&[10, 20])).0, FIRST);
    }

    #[test]
    fn the_start_before_a_new_one_places_a_span_it_encloses_and_none_across_the_restart() {
        let mut odometry = Odometry::default();
        odometry.take(FIRST, measured(0, 0.0, 0.0));
        odometry.take(FIRST, measured(100, 1.0, 0.0));
        assert!(odometry.take(SECOND, measured(150, 0.0, 0.0)));
        odometry.take(SECOND, measured(250, 1.0, 0.0));
        assert_eq!(placed(odometry.span(&[20, 80])).0, FIRST);
        assert_eq!(placed(odometry.span(&[160, 240])).0, SECOND);
        assert!(
            matches!(odometry.span(&[90, 160]), Span::Never),
            "across the restart"
        );
        assert!(
            matches!(odometry.span(&[120, 140]), Span::Never),
            "between the starts"
        );
    }

    #[test]
    fn a_measurement_out_of_order_or_of_an_ended_start_is_dropped() {
        let mut odometry = Odometry::default();
        odometry.take(FIRST, measured(100, 1.0, 0.0));
        assert!(!odometry.take(FIRST, measured(50, 9.0, 0.0)));
        odometry.take(SECOND, measured(200, 0.0, 0.0));
        assert!(!odometry.take(FIRST, measured(300, 9.0, 0.0)));
        assert_eq!(
            odometry.newest().map(|(start, m)| (start, m.at_ns)),
            Some((SECOND, 200))
        );
        assert!(odometry.take(OdometryStart(3), measured(400, 0.0, 0.0)));
        assert!(
            matches!(odometry.span(&[100, 100]), Span::Never),
            "a third start ends the first's measurements"
        );
        // The first start, no longer kept, starts nothing again, and the third stays
        // current.
        assert!(!odometry.take(FIRST, measured(500, 9.0, 0.0)));
        assert!(!odometry.take(OdometryStart(3), measured(600, 1.0, 0.0)));
        assert_eq!(
            odometry.newest().map(|(start, m)| (start, m.at_ns)),
            Some((OdometryStart(3), 600))
        );
    }

    #[test]
    fn measurements_older_than_the_kept_time_place_no_span() {
        let mut odometry = Odometry::default();
        let step = KEPT_NS / 4;
        for index in 0..=8 {
            odometry.take(FIRST, measured(index * step, index as f64, 0.0));
        }
        let newest = 8 * step;
        assert_eq!(placed(odometry.span(&[newest - KEPT_NS])).0, FIRST);
        // The newest measurement before the bound stays, and the ones before it go.
        assert_eq!(placed(odometry.span(&[newest - KEPT_NS - step])).0, FIRST);
        assert!(matches!(
            odometry.span(&[newest - KEPT_NS - 2 * step]),
            Span::Never
        ));
    }
}
