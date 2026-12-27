//! The rig tracks published readings and waits for [`base_navigator::Lockstep`]
//! reports on intake, steps, goal admission and planning.
//!
//! The rig waits immediately for drive states, map grids and map poses. For a
//! depth frame or scan, the current odometry's transforms from odom to
//! base_footprint must cover the reading's timestamps, and the node must have
//! taken every earlier reading on that stream. Otherwise intake may need the
//! node's clock to advance. The rig defers waiting for that reading and all
//! later readings on its stream until the node takes it.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use base_navigator::{LockstepRig, Report};
use control_core::sync::lock_ignoring_poison;

use super::{STEP_NS, ns, within};

/// A stream of readings the node takes in order, one at a time.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stream {
    DriveStates,
    /// The depth frames of the camera of this name.
    DepthFrames(String),
    /// The scans of the lidar of this name.
    Scans(String),
    MapPoses,
    MapGrids,
}

/// A reading the rig published: its stream and its stamp (ns), a scan's first ray's time.
#[derive(Debug)]
pub struct Reading {
    pub stream: Stream,
    pub stamp_ns: i64,
}

/// The times (ns) of the transforms odom to base_footprint the rig published in the
/// odometry that the newest of them started.
#[derive(Clone, Copy, Debug)]
struct Odometry {
    start_ns: i64,
    oldest_ns: i64,
    newest_ns: i64,
}

impl Odometry {
    /// Whether the robot's tree places the robot frame in odom at every time from
    /// `first_ns` to `last_ns` by these transforms.
    fn spans(&self, first_ns: i64, last_ns: i64) -> bool {
        self.oldest_ns <= first_ns && last_ns <= self.newest_ns
    }
}

/// The readings of each stream the node has not been seen to take, in the order they went
/// out, the ones of them the rig waits for, and the transforms the rig published.
#[derive(Debug, Default)]
struct Ledger {
    outstanding: BTreeMap<Stream, VecDeque<i64>>,
    awaited: Vec<Reading>,
    odometry: Option<Odometry>,
}

/// The readings the rig published, which the world and the fake room_map record as they
/// publish and [`NodeLock`] clears as the node reports them.
#[derive(Clone, Debug, Default)]
pub struct Awaited(Arc<Mutex<Ledger>>);

impl Awaited {
    /// The rig published the backbone's transform odom to base_footprint stamped
    /// `stamp_ns` in the odometry started at `start_ns`.
    pub fn transform_published(&self, start_ns: i64, stamp_ns: i64) {
        let mut ledger = lock_ignoring_poison(&self.0);
        ledger.odometry = Some(match ledger.odometry {
            Some(odometry) if odometry.start_ns == start_ns => Odometry {
                oldest_ns: odometry.oldest_ns.min(stamp_ns),
                newest_ns: odometry.newest_ns.max(stamp_ns),
                ..odometry
            },
            _ => Odometry {
                start_ns,
                oldest_ns: stamp_ns,
                newest_ns: stamp_ns,
            },
        });
    }

    /// The rig published `reading`, which the node takes without the robot's tree.
    pub fn published(&self, reading: Reading) {
        self.record(reading, true);
    }

    /// The rig published `reading`, which the node places by the robot frame in odom at
    /// each time from `first_ns` to `last_ns`.
    pub fn published_placed(&self, reading: Reading, first_ns: i64, last_ns: i64) {
        let placeable = lock_ignoring_poison(&self.0)
            .odometry
            .is_some_and(|odometry| odometry.spans(first_ns, last_ns));
        self.record(reading, placeable);
    }

    /// Record `reading`, awaited when the node takes it without its clock: `placeable`, and
    /// every earlier reading of its stream taken.
    fn record(&self, reading: Reading, placeable: bool) {
        let mut ledger = lock_ignoring_poison(&self.0);
        let stamps = ledger
            .outstanding
            .entry(reading.stream.clone())
            .or_default();
        let awaited = placeable && stamps.is_empty();
        stamps.push_back(reading.stamp_ns);
        if awaited {
            ledger.awaited.push(reading);
        }
    }

    /// The node took the reading of `stream` stamped `stamp`, and every reading of that
    /// stream that went out before it, as an intake takes the newest of its readings.
    fn took(&self, stream: Stream, stamp: SystemTime) {
        let stamp_ns = ns(stamp);
        let mut ledger = lock_ignoring_poison(&self.0);
        if let Some(stamps) = ledger.outstanding.get_mut(&stream)
            && let Some(at) = stamps.iter().position(|&s| s == stamp_ns)
        {
            stamps.drain(..=at);
        }
    }

    /// The readings the rig waits for, in the order they went out.
    fn take_awaited(&self) -> Vec<Reading> {
        std::mem::take(&mut lock_ignoring_poison(&self.0).awaited)
    }

    /// Whether the node has not been seen to take `reading`.
    fn is_outstanding(&self, reading: &Reading) -> bool {
        lock_ignoring_poison(&self.0)
            .outstanding
            .get(&reading.stream)
            .is_some_and(|stamps| stamps.contains(&reading.stamp_ns))
    }
}

/// The node's reports as the rig reads them, into the readings of `awaited`, the newest
/// step the control loop ran with whether it streams a setpoint, how many goals it took,
/// and how many plans were asked of the node's planner, the control loop's and each
/// compute_path's, how many of them ended, and how many may run: each one, or as many as
/// the test released of a planner whose plans it holds.
pub struct NodeLock {
    rig: LockstepRig,
    awaited: Awaited,
    newest_step: Option<(i64, bool)>,
    goals_started: u64,
    plans_asked: u64,
    plans_ended: u64,
    plans_let_run: u64,
    fleet_hold: Option<bool>,
    write_access: bool,
    base_wait: Option<i64>,
}

impl NodeLock {
    /// The lock of a node whose every plan runs once asked, or, `plans_held`, once the
    /// test releases it.
    pub fn new(rig: LockstepRig, awaited: Awaited, plans_held: bool) -> Self {
        Self {
            rig,
            awaited,
            newest_step: None,
            goals_started: 0,
            fleet_hold: None,
            write_access: false,
            base_wait: None,
            plans_asked: 0,
            plans_ended: 0,
            plans_let_run: if plans_held { 0 } else { u64::MAX },
        }
    }

    /// The test released `count` more held plans.
    pub fn plans_released(&mut self, count: usize) {
        self.plans_let_run = self.plans_let_run.saturating_add(count as u64);
    }

    fn absorb(&mut self, report: Report) {
        match report {
            Report::Step { at_ns, streams } => self.newest_step = Some((at_ns, streams)),
            Report::FleetHold(held) => self.fleet_hold = Some(held),
            Report::WriteAccess(held) => self.write_access = held,
            Report::GoalStarted => self.goals_started += 1,
            Report::BaseWait { deadline_ns } => self.base_wait = Some(deadline_ns),
            Report::PlanAsked => self.plans_asked += 1,
            Report::PlanEnded => self.plans_ended += 1,
            Report::DriveStates(stamp) => self.awaited.took(Stream::DriveStates, stamp),
            Report::DepthFrame { camera, stamp } => {
                self.awaited.took(Stream::DepthFrames(camera), stamp);
            }
            Report::Scan { lidar, stamp } => self.awaited.took(Stream::Scans(lidar), stamp),
            Report::MapPoses(stamp) => self.awaited.took(Stream::MapPoses, stamp),
            Report::MapGrid(stamp) => self.awaited.took(Stream::MapGrids, stamp),
        }
    }

    pub async fn until_base_wait(&mut self) -> i64 {
        self.absorb_sent();
        self.base_wait = None;
        loop {
            self.absorb_next("admission to wait for the base").await;
            if let Some(deadline) = self.base_wait {
                return deadline;
            }
        }
    }

    /// The navigator has the write access to the base, or, not `held`, lost it.
    pub async fn until_write_access(&mut self, held: bool) {
        while self.write_access != held {
            self.absorb_next("the write access to the base").await;
        }
    }

    pub async fn until_fleet(&mut self, held: bool) {
        while self.fleet_hold != Some(held) {
            self.absorb_next("the fleet listing").await;
        }
    }

    /// Take in every report the node has sent.
    fn absorb_sent(&mut self) {
        while let Some(report) = self.rig.try_next_report() {
            self.absorb(report);
        }
    }

    /// Take in the node's next report.
    async fn absorb_next(&mut self, waiting_for: impl std::fmt::Display) {
        let report = within(waiting_for, self.rig.next_report())
            .await
            .expect("the node reports while the rig runs");
        self.absorb(report);
    }

    /// Wait until the node took each reading the rig awaits, then take in every report
    /// the node has sent.
    pub async fn until_taken(&mut self) {
        for reading in self.awaited.take_awaited() {
            while self.awaited.is_outstanding(&reading) {
                self.absorb_next(format!("the node to take {reading:?}"))
                    .await;
            }
        }
        self.absorb_sent();
    }

    /// Wait until every plan asked of the node's planner that may run ended, so the
    /// control loop's next step takes the outcome of its plan.
    pub async fn until_plans_ended(&mut self) {
        while self.plans_ended < self.plans_asked.min(self.plans_let_run) {
            self.absorb_next("a plan asked of the planner").await;
        }
    }

    /// Wait until the control loop ran its step of the node's clock reading `at_ns`, then
    /// take in every report the node has sent. Returns whether that step streams a
    /// setpoint.
    pub async fn until_stepped(&mut self, at_ns: i64) -> bool {
        let due_ns = at_ns.div_euclid(STEP_NS) * STEP_NS;
        let streams = loop {
            match self.newest_step {
                Some((stepped_ns, streams)) if stepped_ns == due_ns => break streams,
                _ => {
                    self.absorb_next(format!("the control loop's step at {due_ns} ns"))
                        .await;
                }
            }
        };
        self.absorb_sent();
        streams
    }

    pub fn hold_after_feedback(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.rig.hold_after_feedback()
    }

    /// Let one accepted goal pass the start gate, and wait until the control loop took it.
    pub async fn start_a_goal(&mut self) {
        let started = self.goals_started + 1;
        self.rig.let_a_goal_start();
        while self.goals_started < started {
            self.absorb_next("the control loop to take the accepted goal")
                .await;
        }
    }
}
