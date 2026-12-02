//! The parts of the robot the rig plays: each on the mock of its pairing slot
//! ([`Pair`]), publishing its state when the world steps and standing at each
//! setpoint it takes ([`Follower`]).

use std::time::SystemTime;

use control_core::node_clock::wire_from_ns;
use control_core::test_support::{ANSWER_BUDGET, ns, within};
use peppygen::mock::pairings::{base, left_arm, left_gripper, lift, right_arm, right_gripper};

use super::ready_now;

/// A setpoint the node sent a part: its positions and its velocities, at its
/// stamp on the rig's clock (ns).
#[derive(Debug)]
pub struct Setpoint {
    pub at_ns: i64,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
}

/// A state a follower published: its positions, at its stamp (ns).
struct Report {
    at_ns: i64,
    positions: Vec<f64>,
}

/// A follower's side of its pair, as the rig plays it: its state out and the
/// node's setpoints in.
pub trait Pair {
    /// Wait until the node listens to the part's state.
    async fn listened_to(&self);

    /// Publish the part's state: `positions` at `timestamp`.
    async fn report(&self, timestamp: SystemTime, positions: &[f64]);

    /// The node's next setpoint to the part.
    async fn next_setpoint(&mut self) -> Setpoint;
}

/// The follower's side of the pair `$pair`, a module of the mocks, whose
/// state `$state(positions, timestamp)` goes out on `$states` and whose
/// setpoints come in on `$setpoints`, the positions and the velocities of
/// each `$setpoint(message)`.
macro_rules! pair {
    ($pair:ident, $states:ident, $setpoints:ident, $state:expr, $setpoint:expr $(,)?) => {
        impl Pair for $pair::Mock {
            async fn listened_to(&self) {
                let listened = self
                    .$states
                    .wait_for_subscriber(ANSWER_BUDGET)
                    .await
                    .expect("the pair's session runs");
                assert!(
                    listened,
                    "the node listens to {}'s {}",
                    stringify!($pair),
                    stringify!($states)
                );
            }

            async fn report(&self, timestamp: SystemTime, positions: &[f64]) {
                let state: $pair::$states::Message = $state(positions, timestamp);
                self.$states
                    .publish(&state)
                    .await
                    .expect("the follower publishes its state");
            }

            async fn next_setpoint(&mut self) -> Setpoint {
                let message: $pair::$setpoints::Message = self
                    .$setpoints
                    .next()
                    .await
                    .expect("the setpoints receive")
                    .expect("the setpoints are open");
                let at_ns = ns(message.timestamp);
                let (positions, velocities): (Vec<f64>, Vec<f64>) = $setpoint(message);
                Setpoint {
                    at_ns,
                    positions,
                    velocities,
                }
            }
        }
    };
}

/// The follower's side of the arm's pair `$pair`, its joints at rest.
macro_rules! arm_pair {
    ($pair:ident) => {
        pair!(
            $pair,
            joint_states,
            joint_setpoints,
            |positions: &[f64], timestamp| $pair::joint_states::Message {
                timestamp,
                positions: positions.to_vec(),
                velocities: vec![0.0; positions.len()],
                efforts: Vec::new(),
            },
            |message: $pair::joint_setpoints::Message| (message.positions, message.velocities),
        );
    };
}

/// The follower's side of the gripper's pair `$pair`, its opening the one
/// position of its state and of each setpoint.
macro_rules! gripper_pair {
    ($pair:ident) => {
        pair!(
            $pair,
            gripper_states,
            gripper_setpoints,
            |opening: &[f64], timestamp| $pair::gripper_states::Message {
                timestamp,
                opening: opening[0],
                effort: 0.0,
                max_effort: 1.0,
            },
            |message: $pair::gripper_setpoints::Message| (vec![message.opening], Vec::new()),
        );
    };
}

arm_pair!(left_arm);
arm_pair!(right_arm);
gripper_pair!(left_gripper);
gripper_pair!(right_gripper);
pair!(
    lift,
    joint_states,
    joint_setpoints,
    |position: &[f64], timestamp| lift::joint_states::Message {
        timestamp,
        positions: [position[0]],
        velocities: [0.0],
        efforts: Vec::new(),
    },
    |message: lift::joint_setpoints::Message| (
        message.positions.to_vec(),
        message.velocities.to_vec()
    ),
);
pair!(
    base,
    joint_states,
    joint_setpoints,
    |angles: &[f64], timestamp| base::joint_states::Message {
        timestamp,
        positions: [angles[0], angles[1]],
        velocities: Vec::new(),
        efforts: Vec::new(),
    },
    |message: base::joint_setpoints::Message| (
        message.positions.to_vec(),
        message.velocities.to_vec()
    ),
);

/// A part played on its pair `P`: each step it reports, it publishes where it
/// stands, stamped with the rig's time, and it stands at the newest setpoint
/// it took, its start before the first. A follower made silent publishes
/// nothing until it reports again; one told where to report publishes that
/// position from then on, wherever it stands; one told to fall silent after
/// a state stamped ahead publishes one more state, stamped that far ahead of
/// the rig's time, and nothing after it.
///
/// The coordination loop takes a part's states as its listener delivers
/// them, on the host's time, so the rig waits for no setpoint of a part that
/// starts or resumes reporting until it has read one the loop sent the part
/// since; from then on the loop streams to the part on each tick while it
/// reports ([`Follower::streamed_to`]).
pub struct Follower<P> {
    pair: P,
    stands: Vec<f64>,
    reported_at: Option<Vec<f64>>,
    silent: bool,
    last_ahead_ns: Option<i64>,
    /// The rig's time (ns) on the step of the first state of the part's run
    /// of reports, none while it is silent.
    reporting_since_ns: Option<i64>,
    /// Whether the rig has read a setpoint stamped in the part's run of
    /// reports.
    streamed_to: bool,
    reports: Vec<Report>,
    taken: Vec<Setpoint>,
}

impl<P: Pair> Follower<P> {
    /// The part on `pair`, standing at `start` and reporting.
    pub(super) fn new(pair: P, start: Vec<f64>) -> Self {
        Self {
            pair,
            stands: start,
            reported_at: None,
            silent: false,
            last_ahead_ns: None,
            reporting_since_ns: None,
            streamed_to: false,
            reports: Vec::new(),
            taken: Vec::new(),
        }
    }

    /// Where the part stands.
    pub fn stands(&self) -> &[f64] {
        &self.stands
    }

    /// Every setpoint the part took so far, in the order the node sent them.
    pub fn taken(&self) -> &[Setpoint] {
        &self.taken
    }

    /// The stamp (ns) of the newest setpoint the part took, while it stands
    /// off `from`.
    pub fn stands_off(&self, from: &[f64]) -> Option<i64> {
        (self.stands != from).then(|| self.took_last_ns())
    }

    /// The stamp (ns) of the newest setpoint the part took.
    pub fn took_last_ns(&self) -> i64 {
        self.taken.last().expect("the part took a setpoint").at_ns
    }

    /// The positions of the newest state the part published that is stamped
    /// at or before `at_ns`.
    pub fn reported_as_of(&self, at_ns: i64) -> &[f64] {
        self.reports
            .iter()
            .rev()
            .find(|report| report.at_ns <= at_ns)
            .map(|report| report.positions.as_slice())
            .expect("the part published a state stamped by then")
    }

    /// The stamp (ns) of the newest state the part published.
    pub fn reported_last_ns(&self) -> i64 {
        self.reports
            .last()
            .expect("the part published a state")
            .at_ns
    }

    /// Whether the part publishes its state.
    pub(super) fn reports(&self) -> bool {
        !self.silent
    }

    /// Stop publishing the part's state.
    pub fn fall_silent(&mut self) {
        self.silent = true;
    }

    /// Publish one more state of the part, stamped `ahead_ns` after the
    /// rig's time, then stop publishing its state.
    pub fn fall_silent_after_a_state_stamped(&mut self, ahead_ns: i64) {
        self.last_ahead_ns = Some(ahead_ns);
    }

    /// Publish the part's state again.
    pub fn report(&mut self) {
        self.silent = false;
    }

    /// Publish `positions` as the part's state from now on, wherever its
    /// setpoints stand it, as a part that lags its command or that something
    /// holds.
    pub fn report_at(&mut self, positions: Vec<f64>) {
        self.reported_at = Some(positions);
    }

    /// Whether the part has published a state.
    fn has_reported(&self) -> bool {
        !self.reports.is_empty()
    }

    /// Whether the coordination loop streams to the part on each tick: the
    /// rig has read a setpoint the loop sent it in its run of reports.
    pub fn streamed_to(&self) -> bool {
        self.streamed_to
    }

    /// Publish the part's state at `now_ns`, while it reports. Its first
    /// state waits until the node listens to it.
    pub(super) async fn publish_state(&mut self, now_ns: i64) {
        if self.silent {
            self.reporting_since_ns = None;
            self.streamed_to = false;
            return;
        }
        if !self.has_reported() {
            self.pair.listened_to().await;
        }
        self.reporting_since_ns.get_or_insert(now_ns);
        let ahead_ns = self.last_ahead_ns.take();
        let report = Report {
            at_ns: now_ns + ahead_ns.unwrap_or(0),
            positions: self.reported_at.as_ref().unwrap_or(&self.stands).clone(),
        };
        self.pair
            .report(wire_from_ns(report.at_ns), &report.positions)
            .await;
        self.reports.push(report);
        self.silent = ahead_ns.is_some();
    }

    /// Take `setpoint`: the part stands at it, and the loop streams to it
    /// once the setpoint is stamped in its run of reports.
    fn take(&mut self, setpoint: Setpoint) {
        self.streamed_to |= self
            .reporting_since_ns
            .is_some_and(|since_ns| setpoint.at_ns >= since_ns);
        self.stands.clone_from(&setpoint.positions);
        self.taken.push(setpoint);
    }

    /// Take every setpoint that has arrived.
    pub(super) async fn take_arrived(&mut self) {
        while let Some(setpoint) = ready_now(self.pair.next_setpoint()).await {
            self.take(setpoint);
        }
    }

    /// Wait for the node's next setpoint to the part, and take it.
    pub(super) async fn take_next(&mut self) {
        let setpoint = self.pair.next_setpoint().await;
        self.take(setpoint);
    }

    /// While the loop streams to the part, take each setpoint the node sends
    /// until the one stamped `now_ns`, the rig's time.
    pub(super) async fn take_the_setpoint_of(&mut self, now_ns: i64) {
        if !self.streamed_to {
            return;
        }
        loop {
            let setpoint = within(
                format!("a setpoint stamped {now_ns} ns"),
                self.pair.next_setpoint(),
            )
            .await;
            assert!(
                setpoint.at_ns <= now_ns,
                "a setpoint stamped {} ns, after the rig's time, {now_ns} ns",
                setpoint.at_ns
            );
            let of_the_step = setpoint.at_ns == now_ns;
            self.take(setpoint);
            if of_the_step {
                return;
            }
        }
    }
}
