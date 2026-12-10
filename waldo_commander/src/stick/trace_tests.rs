//! Traces of the stick: hegel draws what the surface, the bases and the
//! clock do, the test steps the stick as the drain does, on drive_link's
//! follower model, with leases that admit each claim at once, and a checker
//! holds every setpoint and every count the stick offers to the leader rule.

use control_core::drive_link::FollowState;
use control_core::release_burst::{BURST_NS, BURST_SETPOINTS};
use control_core::twist::PlanarTwist;
use hegel::TestCase;
use hegel::generators as gs;
use peppygen::{PeerInfo, PeerMember};

use super::Stick;
use super::bases::Count;
use super::deflection::Deflection;
use super::limits::BaseLimits;
use super::stream::STEP_NS;
use super::testing::follower_model::{
    FollowerModel, InOrderDelivery, MAX_DELIVERY_DELAY_NS, Published,
};
use super::testing::{MS, Reported, differential, holonomic, member, member_of, states};
use super::timeline::Timeline;

/// How fresh a robot's newest target is while it drives.
const TARGET_WITHIN_NS: i64 = 250 * MS;
/// How fresh a base's newest report is while the base follows now.
const FOLLOWS_WITHIN_NS: i64 = 500 * MS;
/// Steps come less than 0.5 s apart, outside a leap of the clock.
const STEP_GAP_BELOW_NS: i64 = 500 * MS;
/// The instance clock's first reading in a trace.
const FIRST_READING_NS: i64 = 1_000_000_000;
/// The most events one trace draws.
const MAX_EVENTS: usize = 120;

/// The robots of the trace's bases.
const ROBOTS: [&str; 2] = ["alpha", "bravo"];
/// How often a follower sends its drive_states while its wheels report.
const REPORT_PERIODS: [i64; 2] = [50 * MS, 100 * MS];
/// The deflections a surface sends: `x`, `y` and `turn`.
const DEFLECTIONS: [(f64, f64, f64); 5] = [
    (0.0, 0.0, 0.0),
    (0.5, 0.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 1.0, 0.0),
    (1.0, -1.0, 0.5),
];

/// What happens next in a trace.
#[derive(Clone, Debug)]
enum Happening {
    /// The clock moves on by less than 0.5 s, and the drain steps.
    Poll,
    /// The clock leaps on by 0.5 s to 2 s, and the drain steps.
    Leap,
    /// The instance clock steps back.
    ClockBack,
    /// The surface sends a robot's target.
    Targets,
    /// The surface sends a robot's target away from rest, and the clock
    /// moves on within a step of the stream.
    Drives,
    PairLeaves,
    PairJoins,
    /// A second pair of a robot replaces its first between two steps.
    PairRestarts,
    RobotStop,
    Silence,
    Goal,
}

/// What a trace draws next: a step of the clock four times as often as
/// most, a target and a drive twice as often.
const HAPPENINGS: [Happening; 16] = [
    Happening::Poll,
    Happening::Poll,
    Happening::Poll,
    Happening::Poll,
    Happening::Targets,
    Happening::Targets,
    Happening::Drives,
    Happening::Drives,
    Happening::Leap,
    Happening::ClockBack,
    Happening::PairLeaves,
    Happening::PairJoins,
    Happening::PairRestarts,
    Happening::RobotStop,
    Happening::Silence,
    Happening::Goal,
];

/// One base's pair in the trace, with its follower and the messages on
/// their way.
struct Pair {
    member: PeerMember,
    limits: Reported,
    follower: FollowerModel,
    states: InOrderDelivery,
    setpoints: InOrderDelivery,
    /// Each drive_states on its way: when it arrives (instance clock), and
    /// what the follower published.
    states_in_flight: Vec<(i64, Published)>,
    /// When each setpoint on its way arrives (instance clock).
    setpoints_in_flight: Vec<i64>,
}

impl Pair {
    /// The pair `member` with a follower whose wheels report from the
    /// start, its limits and its report period drawn; its clock reads
    /// `clock_ns` at once while the instance clock has a reading.
    fn new(tc: &TestCase, member: PeerMember, clock_ns: Option<i64>) -> Self {
        let limits = tc.draw(gs::sampled_from(vec![differential(), holonomic()]));
        let mut follower = FollowerModel::new(tc.draw(gs::sampled_from(&REPORT_PERIODS)));
        follower.silence_ends();
        if let Some(clock_ns) = clock_ns {
            let published = follower.advance_to(clock_ns);
            assert!(
                published.is_empty(),
                "a follower publishes nothing at its clock's first reading"
            );
        }
        Self {
            member,
            limits,
            follower,
            states: InOrderDelivery::default(),
            setpoints: InOrderDelivery::default(),
            states_in_flight: Vec::new(),
            setpoints_in_flight: Vec::new(),
        }
    }

    fn robot(&self) -> &str {
        self.member
            .copy
            .as_deref()
            .expect("a pair of a trace runs in its robot's copy")
    }
}

struct Trace {
    stick: Stick,
    timeline: Timeline,
    /// The instance clock's reading, none before its first.
    clock_ns: Option<i64>,
    pairs: Vec<Pair>,
    restarts: usize,
    /// How many targets carried a count other than the one the stick
    /// offered for a listed base of their robot.
    other_counts: usize,
    log: Vec<Logged>,
}

impl Trace {
    /// The bases of alpha and bravo, before the clock's first reading.
    fn new(tc: &TestCase) -> Self {
        Self {
            stick: Stick::default(),
            timeline: Timeline::default(),
            clock_ns: None,
            pairs: ROBOTS
                .iter()
                .map(|robot| Pair::new(tc, member(robot), None))
                .collect(),
            restarts: 0,
            other_counts: 0,
            log: Vec::new(),
        }
    }

    /// `happening` happens, its parameters drawn; one whose pair is not
    /// there does nothing.
    fn happen(&mut self, tc: &TestCase, happening: Happening) {
        match happening {
            Happening::Poll => {
                let gap_ns = tc.draw(gs::integers::<i64>().min_value(MS).max_value(450 * MS));
                self.advance(tc, gap_ns, false);
            }
            Happening::Leap => {
                let gap_ns = tc.draw(
                    gs::integers::<i64>()
                        .min_value(500 * MS)
                        .max_value(2_000 * MS),
                );
                self.advance(tc, gap_ns, true);
            }
            Happening::ClockBack => {
                let back_ns = tc.draw(gs::integers::<i64>().min_value(MS).max_value(1_000 * MS));
                self.clock_back(back_ns);
            }
            Happening::Targets => {
                let deflection = tc.draw(gs::sampled_from(&DEFLECTIONS));
                self.target(tc, draw_robot(tc), deflection);
            }
            Happening::Drives => {
                let deflection = tc.draw(gs::sampled_from(&DEFLECTIONS[1..]));
                self.target(tc, draw_robot(tc), deflection);
                let gap_ns = tc.draw(gs::integers::<i64>().min_value(MS).max_value(STEP_NS));
                self.advance(tc, gap_ns, false);
            }
            Happening::PairLeaves => {
                let robot = draw_robot(tc);
                self.pairs.retain(|pair| pair.robot() != robot);
            }
            Happening::PairJoins => {
                let robot = draw_robot(tc);
                if !self.pairs.iter().any(|pair| pair.robot() == robot) {
                    let joined = Pair::new(tc, member(robot), self.clock_ns);
                    let at = tc.draw(gs::integers::<usize>().max_value(self.pairs.len()));
                    self.pairs.insert(at, joined);
                }
            }
            Happening::PairRestarts => {
                let robot = draw_robot(tc);
                if let Some(index) = self.pairs.iter().position(|pair| pair.robot() == robot) {
                    self.restarts += 1;
                    let instance_id = format!("{robot}_backbone_{}_inst", self.restarts);
                    self.pairs[index] =
                        Pair::new(tc, member_of(robot, &instance_id), self.clock_ns);
                }
            }
            Happening::RobotStop => {
                if let Some(pair) = self.pair_of(draw_robot(tc)) {
                    pair.follower.stop();
                }
            }
            Happening::Silence => {
                if let Some(pair) = self.pair_of(draw_robot(tc)) {
                    if tc.draw(gs::booleans()) {
                        pair.follower.silence_starts();
                    } else {
                        pair.follower.silence_ends();
                    }
                }
            }
            Happening::Goal => {
                if let Some(pair) = self.pair_of(draw_robot(tc)) {
                    if tc.draw(gs::booleans()) {
                        pair.follower.start_goal();
                    } else {
                        pair.follower.end_goal();
                    }
                }
            }
        }
    }

    /// The pair of `robot` while it has one.
    fn pair_of(&mut self, robot: &str) -> Option<&mut Pair> {
        self.pairs.iter_mut().find(|pair| pair.robot() == robot)
    }

    /// The surface's target of `robot`, `(x, y, turn)`, arrives now, as the
    /// drain reads the clock at it; one that arrives while the clock has no
    /// time is dropped. It carries the count the stick offered last for
    /// the robot's base half the time, else a count drawn up to one past it.
    fn target(&mut self, tc: &TestCase, robot: &str, (x, y, turn): (f64, f64, f64)) {
        let deflection =
            Deflection::parse(x, y, turn).expect("a trace's deflection lies within -1 to 1");
        let Some(arrived_ns) = self.timeline.at(self.clock_ns) else {
            return;
        };
        let listed = self.stick.offered(robot, arrived_ns).map(|base| base.count);
        let offered = listed.unwrap_or_default();
        let count = if tc.draw(gs::booleans()) {
            offered
        } else {
            tc.draw(gs::integers::<Count>().max_value(offered + 1))
        };
        if listed.is_some_and(|listed| listed != count) {
            self.other_counts += 1;
        }
        self.stick
            .target(robot.to_owned(), count, deflection, arrived_ns);
        self.log.push(Logged::Target {
            robot: robot.to_owned(),
            count,
            deflection,
            arrived_ns,
        });
    }

    /// The instance clock steps back by `back_ns`, while it has a reading:
    /// each follower's clock with it, and every message on its way is lost.
    /// The stick sees the reading at its next read of the clock.
    fn clock_back(&mut self, back_ns: i64) {
        let Some(clock_ns) = self.clock_ns else {
            return;
        };
        let back_to_ns = clock_ns - back_ns;
        self.clock_ns = Some(back_to_ns);
        for pair in &mut self.pairs {
            pair.follower.clock_went_back(back_to_ns);
            pair.states.clock_went_back();
            pair.setpoints.clock_went_back();
            pair.states_in_flight.clear();
            pair.setpoints_in_flight.clear();
        }
    }

    /// The instance clock moves on by `gap_ns`, or reads its first, and the
    /// drain meets what arrives by then, then steps, as `node.rs` does;
    /// `leap` when the clock leapt.
    fn advance(&mut self, tc: &TestCase, gap_ns: i64, leap: bool) {
        let new_ns = self
            .clock_ns
            .map_or(FIRST_READING_NS, |clock_ns| clock_ns + gap_ns);
        self.clock_ns = Some(new_ns);
        // Each follower takes the setpoints that reach it by now, at their
        // arrivals, and publishes its drive_states.
        for pair in &mut self.pairs {
            let arrived = pair
                .setpoints_in_flight
                .iter()
                .take_while(|&&at_ns| at_ns <= new_ns)
                .count();
            let mut published = Vec::new();
            for at_ns in pair.setpoints_in_flight.drain(..arrived) {
                published.extend(pair.follower.advance_to(at_ns));
                pair.follower.setpoint();
            }
            published.extend(pair.follower.advance_to(new_ns));
            for state in published {
                if let Some(at_ns) = deliver(tc, &mut pair.states, state.published_ns) {
                    pair.states_in_flight.push((at_ns, state));
                }
            }
        }
        // Every drive_states that reaches the drain by now, in arrival
        // order, pair order on a tie.
        let mut arrivals: Vec<(i64, usize, Published)> = Vec::new();
        for (index, pair) in self.pairs.iter_mut().enumerate() {
            let arrived = pair
                .states_in_flight
                .iter()
                .take_while(|(at_ns, _)| *at_ns <= new_ns)
                .count();
            arrivals.extend(
                pair.states_in_flight
                    .drain(..arrived)
                    .map(|(at_ns, state)| (at_ns, index, state)),
            );
        }
        arrivals.sort_by_key(|&(at_ns, index, _)| (at_ns, index));
        for (at_ns, index, state) in arrivals {
            let arrived_ns = self
                .timeline
                .at(Some(at_ns))
                .expect("the clock has a reading");
            let pair = &self.pairs[index];
            let (linear, angular) = &pair.limits;
            self.stick
                .report(
                    &pair.member.info,
                    &states(state.follow_state, &pair.limits),
                    arrived_ns,
                )
                .expect("a trace's drive_states reads");
            self.log.push(Logged::States {
                pair: pair.member.info.clone(),
                follow: state.follow_state,
                limits: BaseLimits::parse(linear, angular).expect("a trace's limits hold 0"),
                arrived_ns,
            });
        }
        // The drain's tick: the slot's pairs and the step.
        let now_ns = self
            .timeline
            .at(Some(new_ns))
            .expect("the clock has a reading");
        let members: Vec<PeerMember> = self.pairs.iter().map(|pair| pair.member.clone()).collect();
        self.stick.follow_pairs(&members);
        let sent = self.stick.step(now_ns, |_| true);
        let counts = self
            .pairs
            .iter()
            .map(|pair| {
                let count = self
                    .stick
                    .offered(pair.robot(), now_ns)
                    .expect("a listed pair's base is offered")
                    .count;
                (pair.robot().to_owned(), count)
            })
            .collect();
        // Each setpoint to a pair of the trace is on its way, or lost.
        for (to, _) in &sent {
            if let Some(pair) = self.pairs.iter_mut().find(|pair| pair.member.info == *to)
                && let Some(at_ns) = deliver(tc, &mut pair.setpoints, new_ns)
            {
                pair.setpoints_in_flight.push(at_ns);
            }
        }
        self.log.push(Logged::Stepped {
            at_ns: now_ns,
            leap,
            members,
            sent,
            counts,
        });
    }
}

fn draw_robot(tc: &TestCase) -> &'static str {
    tc.draw(gs::sampled_from(&ROBOTS))
}

/// When a message sent at `sent_ns` arrives, none for one lost: one in
/// eight is lost, the rest arrive in order within 0.5 s.
fn deliver(tc: &TestCase, delivery: &mut InOrderDelivery, sent_ns: i64) -> Option<i64> {
    if tc.draw(gs::integers::<u8>().max_value(7)) == 0 {
        return None;
    }
    let delay_ns = tc.draw(
        gs::integers::<i64>()
            .min_value(0)
            .max_value(MAX_DELIVERY_DELAY_NS),
    );
    Some(delivery.arrival_ns(sent_ns, delay_ns))
}

/// One entry of a trace, in the order the drain met it.
enum Logged {
    /// A target of `robot` carrying `count` arrived.
    Target {
        robot: String,
        count: Count,
        deflection: Deflection,
        arrived_ns: i64,
    },
    /// A drive_states of `pair` arrived and was read.
    States {
        pair: PeerInfo,
        follow: FollowState,
        limits: BaseLimits,
        arrived_ns: i64,
    },
    /// The drain stepped at `at_ns`, `leap` when the clock leapt there, with
    /// the slot's pairs `members`, sent `sent`, and offered the bases with
    /// `counts`.
    Stepped {
        at_ns: i64,
        leap: bool,
        members: Vec<PeerMember>,
        sent: Vec<(PeerInfo, PlanarTwist)>,
        counts: Vec<(String, Count)>,
    },
}

/// The step after a setpoint due at `due_ns` that left at `sent_ns`: one
/// step on, or one step after `sent_ns` once the stream fell a step behind.
fn next(due_ns: i64, sent_ns: i64) -> i64 {
    let next_ns = due_ns + STEP_NS;
    if next_ns > sent_ns {
        next_ns
    } else {
        sent_ns + STEP_NS
    }
}

/// The newest target of a robot the drain kept.
#[derive(Clone)]
struct TargetSeen {
    robot: String,
    count: Count,
    deflection: Deflection,
    arrived_ns: i64,
}

/// A base listed at the last step, with its newest drive_states read.
#[derive(Clone)]
struct BaseSeen {
    pair: PeerInfo,
    robot: String,
    read: Option<ReadSeen>,
}

/// What a drive_states read says: its follow_state, the base's limits, and
/// when it arrived.
#[derive(Clone, Copy)]
struct ReadSeen {
    follow: FollowState,
    limits: BaseLimits,
    arrived_ns: i64,
}

impl BaseSeen {
    /// The base of the pair `member`, newly listed: no drive_states read.
    fn listed(member: &PeerMember) -> Self {
        Self {
            pair: member.info.clone(),
            robot: member
                .copy
                .clone()
                .unwrap_or_else(|| member.info.producer.instance_id.clone()),
            read: None,
        }
    }

    /// Whether the base follows now at `at_ns`: its newest drive_states
    /// read says following and arrived within 0.5 s.
    fn follows_at(&self, at_ns: i64) -> bool {
        self.read.is_some_and(|read| {
            read.follow == FollowState::Following && at_ns - read.arrived_ns <= FOLLOWS_WITHIN_NS
        })
    }
}

/// A release burst under way toward `to`.
struct BurstSeen {
    to: PeerInfo,
    started_ns: i64,
    zeros: u32,
    due_ns: i64,
    /// The longest gap between two steps since the burst started.
    longest_gap_ns: i64,
}

impl BurstSeen {
    /// Whether the burst has sent its zeros and lasted its time at `at_ns`.
    fn done(&self, at_ns: i64) -> bool {
        self.zeros >= BURST_SETPOINTS && at_ns - self.started_ns >= BURST_NS
    }
}

/// What the checker holds of a trace so far, from its log alone.
#[derive(Default)]
struct Checker {
    targets: Vec<TargetSeen>,
    /// The bases listed at the last step, in the slot's order.
    bases: Vec<BaseSeen>,
    /// Each robot's count of the changes of its pairs, from 0 before any.
    counts: Vec<(String, Count)>,
    /// The pairs the stream wanted at the last step, each with the due of
    /// its next setpoint.
    streaming: Vec<(PeerInfo, i64)>,
    bursts: Vec<BurstSeen>,
    steps: usize,
    last_step_ns: Option<i64>,
    /// How many setpoints that are not zero the steps sent.
    drives: usize,
}

impl Checker {
    fn read(&mut self, entry: &Logged) {
        match entry {
            Logged::Target {
                robot,
                count,
                deflection,
                arrived_ns,
            } => {
                self.targets.retain(|target| target.robot != *robot);
                self.targets.push(TargetSeen {
                    robot: robot.clone(),
                    count: *count,
                    deflection: *deflection,
                    arrived_ns: *arrived_ns,
                });
            }
            Logged::States {
                pair,
                follow,
                limits,
                arrived_ns,
            } => {
                if let Some(base) = self.bases.iter_mut().find(|base| base.pair == *pair) {
                    base.read = Some(ReadSeen {
                        follow: *follow,
                        limits: *limits,
                        arrived_ns: *arrived_ns,
                    });
                }
            }
            Logged::Stepped {
                at_ns,
                leap,
                members,
                sent,
                counts,
            } => self.stepped(*at_ns, *leap, members, sent, counts),
        }
    }

    /// The count of `robot` now, 0 before its first pair.
    fn count_of(&self, robot: &str) -> Count {
        self.counts
            .iter()
            .find(|(of, _)| of == robot)
            .map_or(0, |(_, count)| *count)
    }

    /// The setpoint the rule wants streamed to `base` at `at_ns`: what its
    /// robot's target, at most 0.25 s old and carrying the robot's count,
    /// commands under its newest limits while it follows now, when that is
    /// not zero.
    fn wanted(&self, base: &BaseSeen, at_ns: i64) -> Option<PlanarTwist> {
        let read = base.read.filter(|_| base.follows_at(at_ns))?;
        let target = self.targets.iter().find(|target| {
            target.robot == base.robot
                && target.count == self.count_of(&base.robot)
                && at_ns - target.arrived_ns <= TARGET_WITHIN_NS
        })?;
        Some(read.limits.setpoint(target.deflection)).filter(|twist| *twist != PlanarTwist::ZERO)
    }

    fn stepped(
        &mut self,
        at_ns: i64,
        leap: bool,
        members: &[PeerMember],
        sent: &[(PeerInfo, PlanarTwist)],
        counts: &[(String, Count)],
    ) {
        self.steps += 1;
        let step = self.steps;
        let gap_ns = self.last_step_ns.map_or(0, |last_ns| at_ns - last_ns);
        assert!(
            leap || gap_ns < STEP_GAP_BELOW_NS,
            "the step rate: step {step} comes {gap_ns} ns after the step before"
        );
        self.last_step_ns = Some(at_ns);
        for burst in &mut self.bursts {
            burst.longest_gap_ns = burst.longest_gap_ns.max(gap_ns);
        }

        // The bases the slot lists, and a count for each robot whose pairs
        // changed.
        let pairs_of = |bases: &[BaseSeen], robot: &str| -> Vec<PeerInfo> {
            bases
                .iter()
                .filter(|base| base.robot == robot)
                .map(|base| base.pair.clone())
                .collect()
        };
        let before = std::mem::take(&mut self.bases);
        self.bases = members
            .iter()
            .map(|member| {
                before
                    .iter()
                    .find(|base| base.pair == member.info)
                    .cloned()
                    .unwrap_or_else(|| BaseSeen::listed(member))
            })
            .collect();
        let mut robots: Vec<String> = before
            .iter()
            .chain(&self.bases)
            .map(|base| base.robot.clone())
            .collect();
        robots.sort();
        robots.dedup();
        for robot in robots {
            let (was, is) = (pairs_of(&before, &robot), pairs_of(&self.bases, &robot));
            if was.len() != is.len() || !was.iter().all(|pair| is.contains(pair)) {
                let count = self.count_of(&robot) + 1;
                self.counts.retain(|(of, _)| *of != robot);
                self.counts.push((robot, count));
            }
        }
        let offered: Vec<(String, Count)> = self
            .bases
            .iter()
            .map(|base| (base.robot.clone(), self.count_of(&base.robot)))
            .collect();
        assert_eq!(
            counts, offered,
            "the counts: step {step} offers counts other than the changes of each robot's pairs"
        );
        let wanted: Vec<(PeerInfo, PlanarTwist)> = self
            .bases
            .iter()
            .filter_map(|base| {
                self.wanted(base, at_ns)
                    .map(|twist| (base.pair.clone(), twist))
            })
            .collect();
        let wants = |to: &PeerInfo| wanted.iter().any(|(pair, _)| pair == to);

        // No pair gets two setpoints at one step, and none goes to a pair the
        // slot does not list.
        for (index, (to, _)) in sent.iter().enumerate() {
            assert!(
                !sent[..index].iter().any(|(earlier, _)| earlier == to),
                "one setpoint per pair: step {step} sends {to:?} two setpoints: {sent:?}"
            );
            assert!(
                self.bases.iter().any(|base| base.pair == *to),
                "the listed pairs: step {step} sends {to:?}, which the slot does not list: \
                 {sent:?}"
            );
        }
        // Each setpoint that is not zero goes to a pair that follows now, and
        // is the twist its robot's target commands.
        for (to, twist) in sent.iter().filter(|(_, twist)| *twist != PlanarTwist::ZERO) {
            self.drives += 1;
            let commanded = wanted
                .iter()
                .find(|(pair, _)| pair == to)
                .map(|(_, commanded)| *commanded);
            assert_eq!(
                Some(*twist),
                commanded,
                "the commanded twist: step {step} sends {to:?} a setpoint the rule does not \
                 want streamed"
            );
        }

        // Each stream's setpoint at its due times; a stream the rule no
        // longer wants starts the burst of its pair while that pair is
        // listed.
        let mut streamed = Vec::new();
        let mut streaming = Vec::new();
        for (to, twist) in &wanted {
            let due_ns = self
                .streaming
                .iter()
                .find(|(pair, _)| pair == to)
                .map_or(at_ns, |(_, due_ns)| *due_ns);
            let due_now = at_ns >= due_ns;
            if due_now {
                streamed.push((to.clone(), *twist));
            }
            streaming.push((
                to.clone(),
                if due_now { next(due_ns, at_ns) } else { due_ns },
            ));
        }
        for (ended, _) in std::mem::replace(&mut self.streaming, streaming) {
            if !wants(&ended) {
                self.bursts.push(BurstSeen {
                    to: ended,
                    started_ns: at_ns,
                    zeros: 0,
                    due_ns: at_ns,
                    longest_gap_ns: 0,
                });
            }
        }

        // A burst gives way to a stream to its pair, and ends with its pair's
        // listing; each sends a zero at its due times, and ends at the first
        // step at which it has sent its zeros and lasted its time.
        let bases = &self.bases;
        self.bursts
            .retain(|burst| !wants(&burst.to) && bases.iter().any(|base| base.pair == burst.to));
        // Each zero of a burst leaves within max(2(s + h), BURST_NS + h) of
        // its start, s the stream's step and h the longest gap between two
        // steps by then: a zero leaves at the first step at or after its due
        // time, at most s + h after the zero before it, and a zero after the
        // third leaves at most h after a step that came before BURST_NS.
        let mut zeros = Vec::new();
        for burst in self.bursts.iter_mut().filter(|burst| at_ns >= burst.due_ns) {
            let gap_ns = burst.longest_gap_ns;
            let bound_ns = (2 * (STEP_NS + gap_ns)).max(BURST_NS + gap_ns);
            assert!(
                at_ns - burst.started_ns <= bound_ns,
                "the release burst's end: the burst toward {:?} from {} ns sends a zero at \
                 {at_ns} ns, past {bound_ns} ns on",
                burst.to,
                burst.started_ns
            );
            zeros.push(burst.to.clone());
            burst.zeros += 1;
            burst.due_ns = next(burst.due_ns, at_ns);
        }
        self.bursts.retain(|burst| !burst.done(at_ns));

        let expected: Vec<(PeerInfo, PlanarTwist)> = streamed
            .into_iter()
            .chain(zeros.into_iter().map(|to| (to, PlanarTwist::ZERO)))
            .collect();
        for wanted_send in &expected {
            let property = if wanted_send.1 == PlanarTwist::ZERO {
                "the release burst"
            } else {
                "the stream's due times"
            };
            assert!(
                sent.contains(wanted_send),
                "{property}: step {step} does not send {wanted_send:?}: {sent:?}"
            );
        }
        for send in sent {
            assert!(
                expected.contains(send),
                "the stream's due times and the release burst: step {step} sends {send:?}, \
                 which the rule does not: {expected:?}"
            );
        }
    }
}

/// Holds every step of `log` to the leader rule, and gives how many
/// setpoints that are not zero its steps sent; panics naming the property,
/// the step and what it saw.
fn check(log: &[Logged]) -> usize {
    let mut checker = Checker::default();
    for entry in log {
        checker.read(entry);
    }
    checker.drives
}

/// How many traces drawn sent a setpoint that is not zero, and how many
/// sent a target on a count other than its base's while the base followed.
#[derive(Default)]
struct Drawn {
    driving: usize,
    other_count: usize,
}

/// Holds each trace drawn to the leader rule, counting them in `drawn`.
#[hegel::standalone_function(test_cases = 200)]
fn check_drawn_traces(tc: TestCase, drawn: &mut Drawn) {
    let mut trace = Trace::new(&tc);
    let events = tc.draw(gs::integers::<usize>().min_value(1).max_value(MAX_EVENTS));
    for _ in 0..events {
        trace.happen(&tc, tc.draw(gs::sampled_from(&HAPPENINGS)));
    }
    if check(&trace.log) > 0 {
        drawn.driving += 1;
    }
    if trace.other_counts > 0 {
        drawn.other_count += 1;
    }
}

#[test]
fn every_trace_of_the_stick_keeps_the_leader_rule() {
    let mut drawn = Drawn::default();
    check_drawn_traces(&mut drawn);
    assert!(
        drawn.driving > 0,
        "no trace drawn sends a setpoint that is not zero"
    );
    assert!(
        drawn.other_count > 0,
        "no trace drawn sends a target on a count other than its base's"
    );
}
