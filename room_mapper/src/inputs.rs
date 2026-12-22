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
    pub facts: watch::Sender<FactsRead>,
    /// The earlier of ray 0's timestamp and reception on the node's clock (ns).
    scan_time_ns: Mutex<Option<u64>>,
    /// The number of scans arrived.
    scans_arrived: Mutex<Arrival>,
    pub mount: Mutex<Mount>,
    /// Told of each change that a scan waiting for its odometry or for describe_base reads.
    pub changed: Notify,
}

impl Inputs {
    pub fn new(clock: NodeClock) -> Self {
        Self {
            clock,
            odometry: Mutex::default(),
            facts: watch::Sender::new(FactsRead::NoOdometry),
            scan_time_ns: Mutex::default(),
            scans_arrived: Mutex::default(),
            mount: Mutex::new(Mount::Unresolved),
            changed: Notify::new(),
        }
    }

    /// Records the age and order of a scan at the listener's receipt time.
    pub fn scan_arrives(&self, stamp_ns: i64, received_ns: u64) -> Arrival {
        *lock_ignoring_poison(&self.scan_time_ns) = u64::try_from(stamp_ns)
            .ok()
            .map(|stamp| received_ns.min(stamp));
        let mut arrived = lock_ignoring_poison(&self.scans_arrived);
        arrived.0 += 1;
        *arrived
    }

    /// The number of scans arrived now.
    pub fn scans_arrived(&self) -> Arrival {
        *lock_ignoring_poison(&self.scans_arrived)
    }

    /// The age (ns) of the newest scan by measurement and reception, whichever is older.
    pub fn since_scan(&self) -> Option<u64> {
        let now = self.clock.now_ns();
        lock_ignoring_poison(&self.scan_time_ns).map(|at| now.saturating_sub(at))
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
    fn the_scan_ages_from_the_earlier_of_ray_zero_and_reception() {
        let (clock, feed) = NodeClock::simulation();
        let inputs = Inputs::new(clock);
        feed.tick(5_000);
        inputs.scan_arrives(3_000, 5_000);
        assert_eq!(inputs.since_scan(), Some(2_000));
        inputs.scan_arrives(9_000, 5_000);
        feed.tick(10_000);
        assert_eq!(inputs.since_scan(), Some(5_000));
    }

    #[test]
    fn scans_count_in_their_order_of_arrival() {
        let (clock, _feed) = NodeClock::simulation();
        let inputs = Inputs::new(clock);
        assert_eq!(inputs.scans_arrived(), Arrival(0));
        assert_eq!(
            [inputs.scan_arrives(5, 6), inputs.scan_arrives(3, 7)],
            [Arrival(1), Arrival(2)]
        );
        assert_eq!(inputs.scans_arrived(), Arrival(2));
    }
}
