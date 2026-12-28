//! The lockstep: the seam through which a test rig steps in lock with the node. The node's
//! listeners report each reading they took or dropped, the control loop reports each step it
//! ran and each goal it took, the planner reports each plan asked of it, the control loop's
//! and a compute_path's, and each plan's end, and each accepted goal waits at a start gate
//! until the rig lets it start
//! ([`Lockstep::paired`]). The rig then publishes a step's inputs, waits until the node took
//! each and until each plan asked for ended, ticks the clock, waits until the loop ran that
//! step and, when the step streams a setpoint, until that setpoint arrived, and lets a goal
//! start once it has seen the goal's acceptance, so the goal's first step is the rig's next
//! tick and a plan's outcome is taken by the step after the one that asked for it.
//!
//! A node that no rig steps reports nowhere, and its goals pass no gate: [`crate::setup`]
//! assembles the node with no lockstep, and only [`Lockstep::paired`] makes a [`StartGate`].

use std::sync::Arc;
use std::time::SystemTime;

use tokio::sync::{Semaphore, mpsc};

/// What the node reports to the rig, each from the line that takes what it reports.
#[derive(Debug, PartialEq, Eq)]
pub enum Report {
    /// The navigator observed a change in whether the fleet holds motion.
    FleetHold(bool),
    /// The navigator has, or lost, the write access to the base.
    WriteAccess(bool),
    /// The link took, or dropped, the drive_states stamped this.
    DriveStates(SystemTime),
    /// The intake of the camera of this name inserted, or dropped, the depth frame
    /// stamped this.
    DepthFrame { camera: String, stamp: SystemTime },
    /// The intake of the lidar of this name inserted, or dropped, the scan stamped this,
    /// its first ray's time.
    Scan { lidar: String, stamp: SystemTime },
    /// The map_poses listener placed, or dropped, the map_poses stamped this.
    MapPoses(SystemTime),
    /// The map_grids listener took, or dropped, the grid stamped this.
    MapGrid(SystemTime),
    /// The control loop ran its step of this time (ns) on the node's clock, and whether
    /// the step streams a setpoint.
    Step { at_ns: i64, streams: bool },
    /// The admission check waits for drive_states or describe_base until this time.
    BaseWait { deadline_ns: i64 },
    /// The control loop took an accepted goal from the start gate.
    GoalStarted,
    /// A plan was asked of the planner: the control loop's, or a compute_path's.
    PlanAsked,
    /// A plan asked of the planner ended, its outcome sent: the control loop's next step
    /// takes the outcome of the loop's plan, unless a newer plan replaced it or the loop
    /// forgot it.
    PlanEnded,
}

/// Where the node's listeners, its control loop and its planner send their reports: nowhere
/// in a node that no rig steps.
#[derive(Clone, Debug, Default)]
pub(crate) struct Reporter {
    reports: Option<mpsc::UnboundedSender<Report>>,
    feedback: Option<Arc<Semaphore>>,
}

impl Reporter {
    /// Send the report `report` builds to the rig, if a rig steps the node: a node that no
    /// rig steps builds none. A rig that has gone takes none.
    pub(crate) fn report(&self, report: impl FnOnce() -> Report) {
        if let Some(reports) = &self.reports {
            let _ = reports.send(report());
        }
    }

    /// Let a rig deliver drive reports between feedback and the setpoint.
    pub(crate) async fn after_feedback(&self) {
        if let Some(gate) = &self.feedback {
            drop(gate.acquire().await.expect("the feedback gate stays open"));
        }
    }
}

/// The gate each accepted goal passes before the control loop takes it, once the rig lets
/// one goal start. Only [`Lockstep::paired`] makes one.
#[derive(Clone, Debug)]
pub(crate) struct StartGate(Arc<Semaphore>);

impl StartGate {
    /// Wait until the rig lets one more goal start, and take that start.
    pub(crate) async fn pass(&self) {
        self.0
            .acquire()
            .await
            .expect("the start gate's semaphore is never closed")
            .forget();
    }
}

/// The node's side of the lockstep, which [`crate::setup_with`] takes.
#[derive(Debug)]
pub struct Lockstep {
    pub(crate) reporter: Reporter,
    pub(crate) starts: StartGate,
}

/// The rig's side of the lockstep: the node's reports, in the order each sender sent them,
/// and the starts it lets the node's goals take.
#[derive(Debug)]
pub struct LockstepRig {
    reports: mpsc::UnboundedReceiver<Report>,
    starts: Arc<Semaphore>,
    feedback: Arc<Semaphore>,
}

impl Lockstep {
    /// The node's side and the rig's side of one lockstep, the start gate shut.
    pub fn paired() -> (Self, LockstepRig) {
        let (reports, received) = mpsc::unbounded_channel();
        let starts = Arc::new(Semaphore::new(0));
        let feedback = Arc::new(Semaphore::new(1));
        let node = Self {
            reporter: Reporter {
                reports: Some(reports),
                feedback: Some(feedback.clone()),
            },
            starts: StartGate(starts.clone()),
        };
        let rig = LockstepRig {
            reports: received,
            starts,
            feedback,
        };
        (node, rig)
    }
}

impl LockstepRig {
    /// The node's next report; none once the node has gone.
    pub async fn next_report(&mut self) -> Option<Report> {
        self.reports.recv().await
    }

    /// The node's next report if it has sent one.
    pub fn try_next_report(&mut self) -> Option<Report> {
        self.reports.try_recv().ok()
    }

    /// Hold the control loop after its next feedback until the permit drops.
    pub fn hold_after_feedback(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.feedback
            .clone()
            .try_acquire_owned()
            .expect("no feedback held")
    }

    /// Let one accepted goal pass the start gate.
    pub fn let_a_goal_start(&self) {
        self.starts.add_permits(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    #[tokio::test]
    async fn a_goal_passes_the_gate_only_once_the_rig_lets_it_start() {
        let (node, rig) = Lockstep::paired();
        let mut passing = tokio::spawn(async move { node.starts.pass().await });
        tokio::task::yield_now().await;
        assert!(
            !passing.is_finished(),
            "the gate holds a goal the rig has not let start"
        );
        rig.let_a_goal_start();
        tokio::time::timeout(Duration::from_secs(30), &mut passing)
            .await
            .expect("the goal passes once the rig lets it start")
            .expect("the passing task ends");
    }

    #[tokio::test]
    async fn the_rig_reads_each_report_in_the_order_it_was_sent() {
        let (node, mut rig) = Lockstep::paired();
        node.reporter.report(|| Report::Step {
            at_ns: 50,
            streams: false,
        });
        node.reporter.report(|| Report::GoalStarted);
        assert_eq!(
            rig.next_report().await,
            Some(Report::Step {
                at_ns: 50,
                streams: false
            })
        );
        assert_eq!(rig.next_report().await, Some(Report::GoalStarted));
        drop(node);
        assert_eq!(rig.next_report().await, None, "the node has gone");
    }
}
