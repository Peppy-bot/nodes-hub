//! What the node reads of the robot, filled by its listeners and read by its members and
//! its worker: the base's odometry and its facts at the newest odometry start, read from
//! describe_base, and the lidar's newest scan and its place on the base.

use std::sync::Mutex;

use control_core::node_clock::NodeClock;
use control_core::sync::lock_ignoring_poison;
use frame_tree::Transform;
use navigation_core::PaddedFootprint;
use tokio::sync::{Notify, watch};

use crate::lidar::Arrival;
use crate::odometry::{Odometry, OdometryStart};

/// What describe_base says of the base at an odometry start.
#[derive(Debug, Clone)]
pub struct BaseFacts {
    /// Whether its odometry_source names commanded odometry.
    pub commanded: bool,
    /// Its footprint grown by the node's padding.
    pub footprint: PaddedFootprint,
}

/// The read of describe_base at the newest odometry start.
#[derive(Debug, Clone)]
pub enum FactsRead {
    /// No base_states has arrived yet.
    NoOdometry,
    /// The read of the start runs.
    Reading(OdometryStart),
    Read(BaseFacts),
    /// The read's answer was refused; the text says why.
    Refused(String),
}

/// Where the lidar stands on the base.
#[derive(Debug, Clone)]
pub enum Mount {
    /// No placement result for the current frame. The first scan starts the lookup.
    Unresolved,
    /// The latest failed placement of this frame, including while the next lookup runs.
    Failing { frame: String, why: String },
    Placed {
        frame: String,
        base_from_lidar: Transform,
    },
}

impl Mount {
    /// A scan of the same frame reuses its placement or keeps its failure visible
    /// while looking it up again. A different frame has no result yet.
    pub fn begin_lookup(&mut self, frame: &str) -> bool {
        match self {
            Self::Placed { frame: placed, .. } if placed == frame => false,
            Self::Failing { frame: failed, .. } if failed == frame => true,
            _ => {
                *self = Self::Unresolved;
                true
            }
        }
    }
}

/// The node's inputs.
#[derive(Debug)]
pub struct Inputs {
    /// The node's clock, the simulation clock in a simulation, which the waits of the
    /// members, the source timeout of the lidar, the lookup of its place and the period of
    /// map_grids read.
    pub clock: NodeClock,
    pub odometry: Mutex<Odometry>,
    /// When the newest base_states arrived (ns, the node's clock, no earlier than its
    /// timestamp).
    pub base_arrived_ns: Mutex<Option<u64>>,
    pub facts: watch::Sender<FactsRead>,
    /// When the newest scan arrived (ns, the node's clock, no earlier than its timestamp).
    pub scan_arrived_ns: Mutex<Option<u64>>,
    /// The number of scans arrived.
    scans_arrived: Mutex<Arrival>,
    pub mount: Mutex<Mount>,
    /// How far past the node's clock a message's own time counts as its arrival (ns): the
    /// source timeout.
    credit_ns: u64,
    /// Told of each change that a scan waiting for its odometry or for describe_base reads.
    pub changed: Notify,
}

impl Inputs {
    pub fn new(clock: NodeClock, source_timeout: std::time::Duration) -> Self {
        Self {
            credit_ns: crate::messages::duration_ns(source_timeout),
            clock,
            odometry: Mutex::default(),
            base_arrived_ns: Mutex::default(),
            facts: watch::Sender::new(FactsRead::NoOdometry),
            scan_arrived_ns: Mutex::default(),
            scans_arrived: Mutex::default(),
            mount: Mutex::new(Mount::Unresolved),
            changed: Notify::new(),
        }
    }

    /// Counts a scan arrived: its place in the order of arrival.
    pub fn scan_arrives(&self) -> Arrival {
        let mut arrived = lock_ignoring_poison(&self.scans_arrived);
        arrived.0 += 1;
        *arrived
    }

    /// The number of scans arrived now.
    pub fn scans_arrived(&self) -> Arrival {
        *lock_ignoring_poison(&self.scans_arrived)
    }

    /// When a message stamped `stamp_ns` arrived (ns, the node's clock): the node's clock
    /// now, or the message's own time while the node's clock has not reached it, at most the
    /// source timeout past the clock. A message arrives no earlier than its timestamp, and a
    /// simulation's clock reaches the node on a topic of its own, behind the messages stamped
    /// on it; a stamp further ahead is a clock that disagrees with the node's, and earns no
    /// more than that.
    pub fn arrival_of(&self, stamp_ns: i64) -> u64 {
        let now = self.clock.now_ns();
        let stamp = u64::try_from(stamp_ns).unwrap_or(0);
        now.max(stamp.min(now.saturating_add(self.credit_ns)))
    }

    /// The time (ns) since `arrived`, none for no arrival.
    fn since(&self, arrived: &Mutex<Option<u64>>) -> Option<u64> {
        let now = self.clock.now_ns();
        lock_ignoring_poison(arrived).map(|at| now.saturating_sub(at))
    }

    /// The time (ns) since the newest base_states arrived.
    pub fn since_base(&self) -> Option<u64> {
        self.since(&self.base_arrived_ns)
    }

    /// The time (ns) since the newest scan arrived.
    pub fn since_scan(&self) -> Option<u64> {
        self.since(&self.scan_arrived_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scan_reuses_only_a_successful_lookup_of_its_frame() {
        let mut mount = Mount::Placed {
            frame: "lidar".into(),
            base_from_lidar: Transform::IDENTITY,
        };
        assert!(!mount.begin_lookup("lidar"));
        assert!(mount.begin_lookup("other"));
        assert!(matches!(mount, Mount::Unresolved));

        let mut mount = Mount::Failing {
            frame: "lidar".into(),
            why: "unknown_frame".into(),
        };
        assert!(mount.begin_lookup("lidar"));
        assert!(matches!(&mount, Mount::Failing { why, .. } if why == "unknown_frame"));
        assert!(mount.begin_lookup("other"));
        assert!(matches!(mount, Mount::Unresolved));
    }

    #[test]
    fn a_message_arrives_at_the_clock_or_at_its_own_time_when_the_clock_lags_it() {
        let (clock, feed) = NodeClock::simulation();
        feed.tick(5_000);
        let inputs = Inputs::new(clock, std::time::Duration::from_secs(2));
        assert_eq!(
            inputs.arrival_of(3_000),
            5_000,
            "measured before the clock's time"
        );
        assert_eq!(
            inputs.arrival_of(9_000),
            9_000,
            "stamped past the lagging clock"
        );
        *lock_ignoring_poison(&inputs.scan_arrived_ns) = Some(inputs.arrival_of(9_000));
        assert_eq!(
            inputs.since_scan(),
            Some(0),
            "heard while the clock catches up"
        );
        feed.tick(10_000);
        assert_eq!(inputs.since_scan(), Some(1_000));
    }

    #[test]
    fn scans_count_in_their_order_of_arrival() {
        let (clock, _feed) = NodeClock::simulation();
        let inputs = Inputs::new(clock, std::time::Duration::from_secs(2));
        assert_eq!(inputs.scans_arrived(), Arrival(0));
        assert_eq!(
            [inputs.scan_arrives(), inputs.scan_arrives()],
            [Arrival(1), Arrival(2)]
        );
        assert_eq!(inputs.scans_arrived(), Arrival(2));
    }
}
