//! The rig: the node on the clock the rig steps, the arms' coordination loop
//! on that clock too, and the world the node runs in ([`World`]), which the
//! test's own task steps. The clock stands still while the test acts.
//!
//! A bound in steps counts what the node does on its clock, and a test waits
//! in one of two ways:
//! - in counted steps, for what the node does within a time of its clock that
//!   the test derives, as a move ends within its planned time and its settle
//!   timeout of its first command: the rig steps the derived count, reading
//!   the answer before each step, then waits with the clock standing for what
//!   travels to it in real time, a reply, a message of a topic no step waits
//!   for, or the answer of the base's control loop, which reads the clock on
//!   the host's time ([`Rig::step_until`], [`Rig::step_until_asked`],
//!   [`Rig::outcome_within`]); a wait for what the node does on one tick
//!   fails on an answer before it ([`Rig::asked_on_the_tick`],
//!   [`Rig::outcome_on_the_tick`]);
//! - at the host's pace, for what lands on a tick the host picks: the rig
//!   steps at most one step a step of real time until the effect shows
//!   ([`Rig::pace_until`], [`Rig::pace_until_asked`],
//!   [`Rig::outcome_at_the_hosts_pace`], [`Rig::pace_until_the_node_answers`]).
//!
//! [`ANSWER_BUDGET`] of real time guards each wait, which bounds a failing
//! test alone. A wait at the host's pace that ends within it steps through
//! less than [`ANSWER_BUDGET`] of the rig's clock, and each scenario states
//! what it holds over.
//!
//! What the host times:
//! - a part's state reaches the coordination loop's listener in real time,
//!   so the tick that takes it is the host's, and the loop starts on each
//!   part's first state and streams to a part again once it takes a state
//!   of it after a silence;
//! - the node hands a goal it accepted to the loop that runs it after it
//!   answers the goal, so the tick that takes a goal is the host's;
//! - the node judges a move_lift against the robot's body beside the
//!   coordination loop, and plans the move on the tick its verdict lands on;
//! - a request the coordination loop answers on a tick (a robot stop, a plan
//!   check, the grasp poses a posture ends with) reaches the loop in real
//!   time;
//! - a setpoint of a leader reaches the base's control loop, and a pose
//!   setpoint the arms' loop, through the robot's tree in real time;
//! - the base's control loop takes its events as they arrive and reads the
//!   clock every 50 ms of real time, so while the wheels are silent nothing
//!   the node sends tells the step its loop ran on.

use std::fmt::Display;
use std::future::Future;
use std::time::Duration;

use control_core::test_support::{ANSWER_BUDGET, within};
use peppygen::fixtures::exposed_services::robot_stop::stop;
use peppygen::fixtures::harness::Harness;
use peppygen::mock::pairings::leader_left_arm_pose::pose_states;
use tokio::time::{Interval, MissedTickBehavior};

use super::world::{STEP_NS, World, distance, steps_in};
use super::{MODEL, Node, SentGoal, ready_now};

/// How near (m) a pose_states stands to the point the left arm's pose leader
/// holds once the arm brought its grasp point there, a micrometer: nine
/// decades above the precision the pose stream settles to, as measured on
/// a_pose_link_leader_moves_its_arms_grasp_point and
/// a_held_grasp_point_stays_where_it_stands_while_the_lift_runs, each
/// pose_states logged for 100 steps after the lead: the error falls about a
/// decade in three ticks and settles at 6.8e-16 m or less.
pub const REACHED_M: f64 = 1e-6;

/// How long in real time a request stays open while the rig waits for its
/// answer over `steps` steps: [`ANSWER_BUDGET`] a step and for the answer,
/// so the guards of the wait end it first.
fn open_for(steps: u32) -> Duration {
    ANSWER_BUDGET * (steps + 1)
}

/// How many steps a wait at the host's pace takes at the most: one a step of
/// real time, for [`ANSWER_BUDGET`].
fn paced_steps() -> u32 {
    steps_in(ANSWER_BUDGET.as_secs_f64())
}

/// The host's pace: a tick each step of real time, the next a whole step
/// after the one before.
fn host_pace() -> Interval {
    let mut pace = tokio::time::interval(Duration::from_nanos(STEP_NS.unsigned_abs()));
    pace.set_missed_tick_behavior(MissedTickBehavior::Delay);
    pace
}

/// What a wait in counted steps makes of an answer that comes before its
/// last step.
#[derive(Clone, Copy, PartialEq)]
enum Early {
    /// The answer ends the wait: the node gives it within the steps.
    Ends,
    /// The answer fails the test: the node gives it on the last step's tick.
    Fails,
}

impl Early {
    /// Assert that an answer `what` that came after `taken` of the wait's
    /// `steps` steps may come then.
    fn admit(self, what: &impl Display, taken: u32, steps: u32) {
        assert!(
            self == Self::Ends,
            "{what} after {taken} steps, before the tick {steps} steps on"
        );
    }
}

/// Step with `step` until `answer` is ready, read before each step, at most
/// `steps` steps, then wait for it with the clock standing, within
/// [`ANSWER_BUDGET`]; an answer before the last step does as `early` says.
async fn step_then_wait<T>(
    steps: u32,
    what: impl Display,
    early: Early,
    answer: impl Future<Output = T>,
    mut step: impl AsyncFnMut(),
) -> T {
    let mut answer = std::pin::pin!(answer);
    for taken in 0..steps {
        if let Some(answer) = ready_now(answer.as_mut()).await {
            early.admit(&what, taken, steps);
            return answer;
        }
        step().await;
    }
    within(
        format!("{what}, the clock standing after {steps} steps"),
        answer,
    )
    .await
}

/// Step with `step` at the host's pace until `answer` is ready, read before
/// each step, within [`ANSWER_BUDGET`] of real time.
async fn pace_until_ready<T>(
    what: impl Display,
    answer: impl Future<Output = T>,
    mut step: impl AsyncFnMut(),
) -> T {
    within(format!("{what}, the rig at the host's pace"), async {
        let mut answer = std::pin::pin!(answer);
        let mut pace = host_pace();
        loop {
            pace.tick().await;
            if let Some(answer) = ready_now(answer.as_mut()).await {
                return answer;
            }
            step().await;
        }
    })
    .await
}

/// The node and the world it runs in.
pub struct Rig {
    pub node: Node,
    pub world: World,
}

impl Rig {
    /// The node with `parameters` on a clock that reads no time yet, its
    /// model named and the robot ready, and the world before its first step,
    /// the lift at `lift_at` (m).
    pub async fn boot(parameters: peppygen::Parameters, lift_at: f64) -> Self {
        let (node, pairings) = Node::boot_with(parameters).await;
        node.identify_as(MODEL).await;
        node.ready.store(true, std::sync::atomic::Ordering::SeqCst);
        Self {
            node,
            world: World::new(pairings, lift_at),
        }
    }

    /// The node driving the platform with `parameters`, the lift at
    /// `lift_at` (m), once the coordination loop streams to the lift and to
    /// each arm, and one step more. The first step gives the wheels' first
    /// state and the clock's first time, and the loop starts on each other
    /// part's first state, from the next, once its listener delivers it, so
    /// the rig steps at the host's pace until it has read a setpoint of each.
    /// The loop judges those first states at the clock's reading when it
    /// starts, which can lie a step before their stamp, and each later state
    /// on the tick that takes it, at or after its stamp: after the step more,
    /// each part's newest state is one the loop judges on a tick.
    pub async fn start_with(parameters: peppygen::Parameters, lift_at: f64) -> Self {
        let mut rig = Self::boot(parameters, lift_at).await;
        rig.step().await;
        rig.pace_until(
            "the coordination loop streams to the lift and to each arm",
            |world| world.loop_streams().then_some(()),
        )
        .await;
        rig.step().await;
        rig
    }

    /// [`Rig::start_with`] the rig's parameters.
    pub async fn start(lift_at: f64) -> Self {
        Self::start_with(super::params(), lift_at).await
    }

    /// One step of the world and of the node's clock.
    pub async fn step(&mut self) {
        let harness = &mut self.node.harness;
        self.world
            .step(&harness.clock, Some(&mut harness.emitted))
            .await;
    }

    /// Step until `holds` gives a value of the world, read before each step,
    /// at most `steps` steps, then read what arrives with the clock standing
    /// until it does, within [`ANSWER_BUDGET`]: the node sends what `holds`
    /// reads within `steps` steps of its clock.
    pub async fn step_until<T>(
        &mut self,
        steps: u32,
        what: impl Display,
        mut holds: impl FnMut(&World) -> Option<T>,
    ) -> T {
        for _ in 0..steps {
            if let Some(value) = holds(&self.world) {
                return value;
            }
            self.step().await;
        }
        let Self { node, world } = self;
        within(
            format!("{what}, the clock standing after {steps} steps"),
            async {
                loop {
                    if let Some(value) = holds(world) {
                        return value;
                    }
                    world.take_next(&mut node.harness.emitted).await;
                }
            },
        )
        .await
    }

    /// Ask with `ask` before each step until it gives a value, at most
    /// `steps` steps, then again and again with the clock standing until it
    /// does, within [`ANSWER_BUDGET`]; a value before the last step does as
    /// `early` says.
    async fn ask_after_steps<T>(
        &mut self,
        steps: u32,
        what: impl Display,
        early: Early,
        mut ask: impl AsyncFnMut(&Self) -> Option<T>,
    ) -> T {
        for taken in 0..steps {
            if let Some(value) = ask(self).await {
                early.admit(&what, taken, steps);
                return value;
            }
            self.step().await;
        }
        within(
            format!("{what}, the clock standing after {steps} steps"),
            async {
                loop {
                    if let Some(value) = ask(self).await {
                        return value;
                    }
                }
            },
        )
        .await
    }

    /// Ask the node with `ask`, the clock standing, before each step until
    /// it gives a value, at most `steps` steps, then again and again until
    /// it does, within [`ANSWER_BUDGET`]: the node changes its answer within
    /// `steps` steps of its clock, or once its clock reads the last of them,
    /// on the host's time.
    pub async fn step_until_asked<T>(
        &mut self,
        steps: u32,
        what: impl Display,
        ask: impl AsyncFnMut(&Self) -> Option<T>,
    ) -> T {
        self.ask_after_steps(steps, what, Early::Ends, ask).await
    }

    /// [`Rig::step_until_asked`] for an answer the node changes on the tick
    /// `steps` steps on: an answer before it fails the test.
    pub async fn asked_on_the_tick<T>(
        &mut self,
        steps: u32,
        what: impl Display,
        ask: impl AsyncFnMut(&Self) -> Option<T>,
    ) -> T {
        self.ask_after_steps(steps, what, Early::Fails, ask).await
    }

    /// Step at the host's pace until `ask` gives a value, asked before each
    /// step with what arrived read, within [`ANSWER_BUDGET`] of real time.
    pub async fn pace_until_asked<T>(
        &mut self,
        what: impl Display,
        mut ask: impl AsyncFnMut(&Self) -> Option<T>,
    ) -> T {
        within(format!("{what}, the rig at the host's pace"), async {
            let mut pace = host_pace();
            loop {
                pace.tick().await;
                self.world
                    .read_arrived(&mut self.node.harness.emitted)
                    .await;
                if let Some(value) = ask(self).await {
                    return value;
                }
                self.step().await;
            }
        })
        .await
    }

    /// Step at the host's pace until `holds` gives a value of the world,
    /// read before each step with what arrived read, within
    /// [`ANSWER_BUDGET`] of real time.
    pub async fn pace_until<T>(
        &mut self,
        what: impl Display,
        mut holds: impl FnMut(&World) -> Option<T>,
    ) -> T {
        self.pace_until_asked(what, async |rig: &Self| holds(&rig.world))
            .await
    }

    /// The outcome of `goal`, which the node ends within `steps` steps of
    /// its clock: the rig steps until it reads the outcome, at most `steps`
    /// steps, then waits for it with the clock standing.
    pub async fn outcome_within<G: SentGoal>(&mut self, steps: u32, goal: &G) -> G::Outcome {
        let outcome = goal.outcome(open_for(steps));
        step_then_wait(steps, G::RESULT, Early::Ends, outcome, async || {
            self.step().await;
        })
        .await
    }

    /// The outcome of `goal`, which the node ends on the tick `steps` steps
    /// on: the rig steps that many, an outcome before the last failing the
    /// test, then waits for it with the clock standing.
    pub async fn outcome_on_the_tick<G: SentGoal>(&mut self, steps: u32, goal: &G) -> G::Outcome {
        let outcome = goal.outcome(open_for(steps));
        step_then_wait(steps, G::RESULT, Early::Fails, outcome, async || {
            self.step().await;
        })
        .await
    }

    /// The outcome of `goal`, which the node ends on a tick the host picks:
    /// the rig steps at the host's pace until it reads the outcome.
    pub async fn outcome_at_the_hosts_pace<G: SentGoal>(&mut self, goal: &G) -> G::Outcome {
        let outcome = goal.outcome(open_for(paced_steps()));
        pace_until_ready(G::RESULT, outcome, async || self.step().await).await
    }

    /// The reason `goal` ends cancelled for, which the node ends within
    /// `steps` steps of its clock ([`Rig::outcome_within`]).
    pub async fn cancelled_within<G: SentGoal>(&mut self, steps: u32, goal: &G) -> String {
        G::cancelled_for(self.outcome_within(steps, goal).await)
    }

    /// The reason `goal` ends cancelled for, which the node ends on a tick
    /// the host picks ([`Rig::outcome_at_the_hosts_pace`]).
    pub async fn cancelled_at_the_hosts_pace<G: SentGoal>(&mut self, goal: &G) -> String {
        G::cancelled_for(self.outcome_at_the_hosts_pace(goal).await)
    }

    /// Step at the host's pace until the node answers a request that reads
    /// the harness, which the coordination loop answers on a tick: `ask`
    /// sends it, open for the real time it is given. While the request
    /// holds the harness, each step waits for the coordination loop alone,
    /// and the next step after the answer reads what the node emitted since.
    pub async fn pace_until_the_node_answers<T>(
        &mut self,
        what: impl Display,
        ask: impl AsyncFnOnce(&Harness, Duration) -> T,
    ) -> T {
        let Self { node, world } = self;
        let harness = &node.harness;
        let answer = ask(harness, open_for(paced_steps()));
        pace_until_ready(what, answer, async || {
            world.step(&harness.clock, None).await;
        })
        .await
    }

    /// Lead the left arm's grasp point to `position` (m) and `orientation`
    /// in the robot frame at the latest time, and step at the host's pace
    /// until a pose_states the leader reads since stands within
    /// [`REACHED_M`] of it, and give that pose_states: each pose setpoint
    /// reaches the arms' loop through the robot's tree in real time.
    pub async fn left_grasp_point_reaches(
        &mut self,
        position: [f64; 3],
        orientation: [f64; 4],
    ) -> pose_states::Message {
        self.world.lead_the_left_grasp_point(position, orientation);
        let relayed_before = self.world.seen.left_pose_states.len();
        self.pace_until("the arm's grasp point reaches the leader's pose", |world| {
            world.seen.left_pose_states[relayed_before..]
                .iter()
                .find(|state| distance(state.position, position) <= REACHED_M)
                .cloned()
        })
        .await
    }

    /// The robot stop, for `reason`: the parts it stopped. The coordination
    /// loop answers a stop on a tick the host picks.
    pub async fn stop(&mut self, reason: &str) -> Vec<String> {
        let request = stop::RequestData {
            reason: reason.to_string(),
        };
        self.pace_until_the_node_answers("robot_stop's stop", async |harness, open| {
            stop::poll(harness, &request, open).await
        })
        .await
        .expect("robot_stop's stop answers")
        .stopped
    }

    pub async fn shutdown(self) {
        self.node.shutdown().await;
    }
}
