//! The stick: how waldo_commander leads each robot's mobile base from the
//! stick of the operator's surface. It keeps the newest target of
//! each robot, the bases paired into the `base` slot with their counts
//! (`bases`), the streams toward them (`stream`), and its claim on each
//! robot, which the robot's leases admit, refuse or let go of, as a hand's
//! claim is. Every time is on the node's clock (control_core's `Timeline`,
//! ns): an arrival counts from the step that reads it, never by a message's
//! timestamp.
//!
//! A target on its base's count whose deflection asks the base for a twist
//! other than zero, under the base's newest limits, claims the robot: the
//! claim waits for the leases, which take the robot's lease and stop it,
//! and sends nothing until they admit it. An admitted claim streams while
//! the base follows and its target asks, and ends once its target asks
//! nothing and its release burst ran out. Each refusal and each let-go of
//! the robot changes the base's count, so a control held through it drives
//! again only from a new press; the stick keeps the cause until that press.
//! A restarted node starts its counts from a new random 64-bit seed, so a
//! target sent before the restart matches a base's count only by a
//! 1-in-2^64 chance.

pub(crate) mod bases;
mod limits;
mod stream;
#[cfg(test)]
pub(crate) mod testing;
#[cfg(test)]
mod trace_tests;

use std::collections::{BTreeMap, BTreeSet};

use control_core::deflection::Deflection;
use control_core::stream_window::StreamWindow;
use control_core::twist::PlanarTwist;
use peppygen::paired_topics::base::drive_states;
use peppygen::{PeerInfo, PeerMember};

use bases::{Base, BaseState, Bases, Count};
use limits::Axis;
use stream::Streams;

use crate::leases::Want;

/// How long a robot's newest target drives its base (ns): drive_targets'
/// 0.25 s, five of the targets a surface sends every 0.05 s while a control
/// is out of rest. An older target counts as rest.
const TARGET_WITHIN: StreamWindow<i64> = StreamWindow::new(250_000_000);

/// The newest target of a robot's base: the count the surface read for the
/// base, the deflection, and when it arrived.
#[derive(Clone, Debug)]
struct Target {
    robot: String,
    count: Count,
    deflection: Deflection,
    arrived_ns: i64,
}

/// Where the stick's claim on one robot is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Claim {
    /// Waiting for the leases: nothing is sent. `admitted` once the robot's
    /// take or join stopped the robot while it waited.
    Pending { admitted: bool },
    /// The stick leads the base: it streams while the base follows and the
    /// target asks, then its release burst runs.
    Driving,
}

/// One base as drivable_robots offers it.
#[derive(Clone, Debug, PartialEq)]
pub struct OfferedBase {
    pub axes: Vec<Axis>,
    pub mode: Option<String>,
    pub count: Count,
    pub state: BaseState,
}

/// What the operator does to drive a base again once the stick could not
/// drive it: the count changed, so the panel rested every control.
const TO_DRIVE_AGAIN: &str = "press a control again to drive the base";

#[derive(Debug, Default)]
pub struct Stick {
    bases: Bases,
    targets: Vec<Target>,
    streams: Streams,
    claims: BTreeMap<String, Claim>,
    /// Why the stick could not drive each robot, kept from a refusal or a
    /// let-go until a target on the robot's new count claims it again.
    causes: BTreeMap<String, String>,
}

impl Stick {
    /// The stick of a node whose counts start from `seed`, a number the node
    /// draws at its start.
    pub fn seeded(seed: Count) -> Self {
        Self {
            bases: Bases::seeded(seed),
            ..Self::default()
        }
    }

    /// Follows the slot's pairs ([`Bases::follow_pairs`]).
    pub fn follow_pairs(&mut self, members: &[PeerMember]) {
        self.bases.follow_pairs(members);
    }

    /// Reads `message`, the drive_states of `pair` that arrived at
    /// `now_ns` ([`Bases::report`]).
    pub fn report(
        &mut self,
        pair: &PeerInfo,
        message: &drive_states::Message,
        now_ns: i64,
    ) -> Result<(), String> {
        self.bases.report(pair, message, now_ns)
    }

    /// The target of `robot`'s base, carrying `count` and `deflection`,
    /// arrived at `now_ns`: it replaces the robot's target before it.
    pub fn target(&mut self, robot: String, count: Count, deflection: Deflection, now_ns: i64) {
        self.targets.retain(|target| target.robot != robot);
        self.targets.push(Target {
            robot,
            count,
            deflection,
            arrived_ns: now_ns,
        });
    }

    /// The twist `base`'s robot's target asks of it: the target's deflection
    /// under the base's newest limits, while the target carries the base's
    /// count and the twist is not zero.
    fn asked_of(&self, base: &Base) -> Option<PlanarTwist> {
        let count = self.bases.count_of(base.robot());
        let target = self
            .targets
            .iter()
            .find(|target| target.robot == base.robot() && target.count == count)?;
        let twist = base.limits()?.setpoint(target.deflection);
        (twist != PlanarTwist::ZERO).then_some(twist)
    }

    /// One step at `now_ns`: each setpoint to send now, with the pair it
    /// goes to. Targets older than 0.25 s drop. Each robot whose target
    /// asks a twist of its base is claimed; a pending claim whose target
    /// asks nothing ends, and one the leases admitted, or that
    /// `joins_at_once` lets join its robot with no call, drives. A base is
    /// streamed while its claim drives, it follows now and its target asks
    /// a twist. A driving claim ends once its target asks nothing and no
    /// stream or burst goes to its base.
    pub fn step(
        &mut self,
        now_ns: i64,
        joins_at_once: impl Fn(&str) -> bool,
    ) -> Vec<(PeerInfo, PlanarTwist)> {
        self.targets
            .retain(|target| TARGET_WITHIN.streams(Some(target.arrived_ns), now_ns));
        let asked: Vec<(&Base, PlanarTwist)> = self
            .bases
            .listed()
            .iter()
            .filter_map(|base| self.asked_of(base).map(|twist| (base, twist)))
            .collect();
        let asking: BTreeSet<String> = asked
            .iter()
            .map(|(base, _)| base.robot().to_owned())
            .collect();
        for robot in &asking {
            self.claims.entry(robot.clone()).or_insert_with(|| {
                self.causes.remove(robot);
                Claim::Pending { admitted: false }
            });
        }
        self.claims.retain(|robot, claim| match claim {
            Claim::Pending { .. } => asking.contains(robot),
            Claim::Driving => true,
        });
        for (robot, claim) in &mut self.claims {
            if let Claim::Pending { admitted } = *claim
                && (admitted || joins_at_once(robot))
            {
                *claim = Claim::Driving;
            }
        }
        let wanted: Vec<(PeerInfo, PlanarTwist)> = asked
            .into_iter()
            .filter(|(base, _)| {
                self.claims.get(base.robot()) == Some(&Claim::Driving) && base.follows_at(now_ns)
            })
            .map(|(base, twist)| (base.pair().clone(), twist))
            .collect();
        let listed: Vec<&PeerInfo> = self.bases.listed().iter().map(Base::pair).collect();
        let sent = self.streams.step(now_ns, &wanted, &listed);
        let sending: BTreeSet<&str> = self
            .bases
            .listed()
            .iter()
            .filter(|base| self.streams.sends_to(base.pair()))
            .map(Base::robot)
            .collect();
        self.claims.retain(|robot, claim| {
            *claim != Claim::Driving || asking.contains(robot) || sending.contains(robot.as_str())
        });
        sent
    }

    /// A pending claim on `robot` drives at the next step: the robot's take
    /// or join stopped it.
    pub fn admit(&mut self, robot: &str) {
        if let Some(Claim::Pending { admitted }) = self.claims.get_mut(robot) {
            *admitted = true;
        }
    }

    /// The leases refused what waits to drive `robot`, for the cause `why`:
    /// a pending claim on it ends, its base's count changes, and the stick
    /// keeps the cause. A driving claim stays.
    pub fn refuse(&mut self, robot: &str, why: &str) {
        if !matches!(self.claims.get(robot), Some(Claim::Pending { .. })) {
            return;
        }
        self.claims.remove(robot);
        self.bases.change_count(robot);
        self.causes.insert(robot.to_owned(), why.to_owned());
    }

    /// The leases let go of `robot`, for the cause `why`: the claim on it
    /// ends, its base's count changes, and the stick keeps the cause of a
    /// claim it ended. A base that got the stream gets its burst.
    pub fn let_go(&mut self, robot: &str, why: &str) {
        if self.claims.remove(robot).is_some() {
            self.causes.insert(robot.to_owned(), why.to_owned());
        }
        self.bases.change_count(robot);
    }

    /// Why the stick could not drive `robot`, with what the operator does to
    /// drive it again, until a target on its new count claims it.
    pub fn reason(&self, robot: &str) -> Option<String> {
        self.causes
            .get(robot)
            .map(|why| format!("{why}; {TO_DRIVE_AGAIN}"))
    }

    /// The robots the stick claims, each to drive while its claim waits,
    /// else to keep.
    pub fn wanted(&self) -> BTreeMap<String, Want> {
        self.claims
            .iter()
            .map(|(robot, claim)| {
                let want = match claim {
                    Claim::Pending { .. } => Want::Drive,
                    Claim::Driving => Want::Keep,
                };
                (robot.clone(), want)
            })
            .collect()
    }

    /// Whether the stick drives `robot` now: a stream, not a release burst,
    /// goes to one of its bases, as an engaged grip of xr_commander drives
    /// its robot (grip_world.py:1511-1523).
    pub fn drives(&self, robot: &str) -> bool {
        self.bases
            .listed()
            .iter()
            .any(|base| base.robot() == robot && self.streams.streams_to(base.pair()))
    }

    /// The robots of the slot's bases, in the slot's order, each once.
    pub fn robots(&self) -> Vec<&str> {
        self.bases
            .listed()
            .iter()
            .map(Base::robot)
            .fold(Vec::new(), |mut robots, robot| {
                if !robots.contains(&robot) {
                    robots.push(robot);
                }
                robots
            })
    }

    /// `robot`'s base at `now_ns` as drivable_robots offers it, while the
    /// slot holds one: the axes its newest limits drive, its newest mode,
    /// its count and its state.
    pub fn offered(&self, robot: &str, now_ns: i64) -> Option<OfferedBase> {
        let base = self
            .bases
            .listed()
            .iter()
            .find(|base| base.robot() == robot)?;
        Some(OfferedBase {
            axes: base
                .limits()
                .map(|limits| limits.axes())
                .unwrap_or_default(),
            mode: base.mode().map(str::to_owned),
            count: self.bases.count_of(robot),
            state: base.state_at(now_ns),
        })
    }
}

#[cfg(test)]
mod tests {
    use control_core::drive_link::FollowState;

    use super::*;
    use crate::stick::testing::{MS, Reported, differential, holonomic, member, states};

    /// How often the drain steps the stick: its clock poll.
    const POLL_MS: i64 = 10;
    /// How often a surface sends a target out of rest.
    const TARGET_MS: i64 = 50;

    /// One setpoint sent: the robot of its pair, when (ms), and its axes.
    #[derive(Debug, PartialEq)]
    struct Sent {
        robot: String,
        at_ms: i64,
        axes: [f64; 3],
    }

    /// The stick as the drain runs it: stepped at each poll, the surface
    /// sending each robot's target every [`TARGET_MS`] while it is out of
    /// rest and the surface sends, each base sending a drive_states at each
    /// poll that says its `follow` and gives `limits`, and the leases
    /// letting a claim join at once while `granted`.
    struct Rig {
        stick: Stick,
        now_ns: i64,
        members: Vec<PeerMember>,
        limits: Reported,
        /// The follow_state each base's drive_states says, by robot.
        follow: Vec<(String, FollowState)>,
        /// The target the surface holds for each robot: the count it
        /// carries, its deflection, and when the surface last sent it.
        held: Vec<(String, Count, Deflection, i64)>,
        surface_sends: bool,
        granted: bool,
    }

    impl Rig {
        /// The bases of `robots`, each giving `limits` and following.
        fn with_bases(robots: &[&str], limits: Reported) -> Self {
            let mut rig = Self {
                stick: Stick::default(),
                now_ns: 0,
                members: robots.iter().map(|robot| member(robot)).collect(),
                limits,
                follow: robots
                    .iter()
                    .map(|robot| (robot.to_string(), FollowState::Following))
                    .collect(),
                held: Vec::new(),
                surface_sends: true,
                granted: true,
            };
            rig.stick.follow_pairs(&rig.members);
            rig.report_bases();
            assert_eq!(rig.stick.step(0, |_| true), []);
            rig
        }

        fn differential(robots: &[&str]) -> Self {
            Self::with_bases(robots, differential())
        }

        fn report_bases(&mut self) {
            for member in &self.members {
                let robot = member.copy.as_deref().unwrap();
                let follow = self
                    .follow
                    .iter()
                    .find(|(of, _)| of == robot)
                    .map(|(_, follow)| *follow)
                    .unwrap();
                self.stick
                    .report(&member.info, &states(follow, &self.limits), self.now_ns)
                    .unwrap();
            }
        }

        /// `robot`'s base says `follow` from now on.
        fn says(&mut self, robot: &str, follow: FollowState) {
            for (of, said) in &mut self.follow {
                if of == robot {
                    *said = follow;
                }
            }
        }

        /// `robot`'s pair leaves the slot, read at once.
        fn leaves(&mut self, robot: &str) {
            self.members
                .retain(|member| member.copy.as_deref() != Some(robot));
            self.stick.follow_pairs(&self.members);
        }

        /// `robot`'s pair joins the slot again, read at once.
        fn joins(&mut self, robot: &str) {
            self.members.push(member(robot));
            self.stick.follow_pairs(&self.members);
        }

        /// The count the stick offers for `robot`'s base now.
        fn count_of(&self, robot: &str) -> Count {
            self.stick
                .offered(robot, self.now_ns)
                .expect("the robot's base is offered")
                .count
        }

        /// The surface holds `robot`'s controls at `x`, `y` and `turn` on
        /// the count it reads for the base, and sends the target at once.
        fn hold(&mut self, robot: &str, x: f64, y: f64, turn: f64) {
            let count = self.count_of(robot);
            self.hold_on(robot, count, x, y, turn);
        }

        /// The surface holds `robot`'s controls at `x`, `y` and `turn` on
        /// `count`, and sends the target at once.
        fn hold_on(&mut self, robot: &str, count: Count, x: f64, y: f64, turn: f64) {
            let deflection = Deflection::parse(x, y, turn).unwrap();
            self.held.retain(|(of, ..)| of != robot);
            self.held
                .push((robot.to_string(), count, deflection, self.now_ns));
            self.stick
                .target(robot.to_string(), count, deflection, self.now_ns);
        }

        /// Runs the drain for `ms` and gives each setpoint it sent.
        fn run(&mut self, ms: i64) -> Vec<Sent> {
            let until_ns = self.now_ns + ms * MS;
            let mut sent = Vec::new();
            while self.now_ns < until_ns {
                self.now_ns += POLL_MS * MS;
                if self.surface_sends {
                    let now_ns = self.now_ns;
                    for (robot, count, deflection, sent_ns) in &mut self.held {
                        if *deflection != rest() && now_ns - *sent_ns >= TARGET_MS * MS {
                            self.stick
                                .target(robot.clone(), *count, *deflection, now_ns);
                            *sent_ns = now_ns;
                        }
                    }
                }
                self.report_bases();
                let granted = self.granted;
                let steps = self.stick.step(self.now_ns, |_| granted);
                sent.extend(steps.into_iter().map(|(pair, setpoint)| Sent {
                    robot: self.robot_of(&pair),
                    at_ms: self.now_ns / MS,
                    axes: setpoint.axes(),
                }));
            }
            sent
        }

        fn robot_of(&self, pair: &PeerInfo) -> String {
            self.members
                .iter()
                .find(|member| member.info == *pair)
                .and_then(|member| member.copy.clone())
                .expect("a setpoint goes to a listed pair")
        }
    }

    /// Every control at rest.
    fn rest() -> Deflection {
        Deflection::parse(0.0, 0.0, 0.0).unwrap()
    }

    fn axes(sent: &[Sent]) -> Vec<[f64; 3]> {
        sent.iter().map(|sent| sent.axes).collect()
    }

    fn times(sent: &[Sent]) -> Vec<i64> {
        sent.iter().map(|sent| sent.at_ms).collect()
    }

    fn all_to(sent: &[Sent], robot: &str) -> bool {
        !sent.is_empty() && sent.iter().all(|sent| sent.robot == robot)
    }

    fn wants(robot: &str, want: Want) -> BTreeMap<String, Want> {
        [(robot.to_owned(), want)].into()
    }

    /// Asserts that `sent` is the release burst toward `robot`: zeros 0.05
    /// s apart for 0.25 s, 6 of them, at least the 3 of the rule.
    fn assert_burst(sent: &[Sent], robot: &str) {
        assert!(all_to(sent, robot), "{sent:?}");
        assert_eq!(axes(sent), vec![[0.0; 3]; 6], "{sent:?}");
        let times = times(sent);
        assert!(
            times.windows(2).all(|pair| pair[1] - pair[0] == 50),
            "{sent:?}"
        );
    }

    // A full deflection gives the limit of its axis in its direction, from
    // the newest drive_states, and a partial one that fraction, every 0.05 s.
    #[test]
    fn a_held_deflection_streams_its_fraction_of_the_limit_at_20_hz() {
        let mut rig = Rig::differential(&["alpha"]);
        assert_eq!(rig.run(500), [], "nothing while no target drives");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        let forward = rig.run(500);
        assert_eq!(axes(&forward), vec![[0.5, 0.0, 0.0]; 10]);
        assert_eq!(
            times(&forward),
            (0..10).map(|step| 510 + 50 * step).collect::<Vec<_>>(),
            "a setpoint at each 0.05 s step, the first at the first poll"
        );
        rig.hold("alpha", -0.5, 0.0, 0.5);
        assert_eq!(rig.run(100)[0].axes, [-0.1, 0.0, 0.5]);
        rig.hold("alpha", 0.0, 0.0, -1.0);
        assert_eq!(rig.run(100)[0].axes, [0.0, 0.0, -0.8]);
        let mut rig = Rig::with_bases(&["alpha"], holonomic());
        rig.hold("alpha", 0.0, 1.0, 0.0);
        assert_eq!(rig.run(100)[0].axes, [0.0, 0.4, 0.0]);
    }

    // A target at rest on every axis ends the stream with the release
    // burst, then nothing; sideways on a base that drives no sideways streams
    // nothing and claims nothing.
    #[test]
    fn a_target_at_rest_streams_the_burst_then_nothing() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(300);
        rig.hold("alpha", 0.0, 0.0, 0.0);
        let released = rig.run(1_000);
        assert_burst(&released, "alpha");
        assert_eq!(released[0].at_ms, 310, "the burst starts at the next poll");
        assert_eq!(rig.run(1_000), []);
        rig.hold("alpha", 0.0, 1.0, 0.0);
        assert_eq!(rig.run(500), [], "sideways on a differential base rests");
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
    }

    // A base that got no stream gets no burst: a target at rest, or one
    // that grows old, sends it nothing.
    #[test]
    fn a_base_that_got_no_stream_gets_no_burst() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.hold("alpha", 0.0, 1.0, 0.0);
        assert_eq!(rig.run(1_000), [], "sideways on a differential base");
        rig.hold("alpha", 0.0, 0.0, 0.0);
        assert_eq!(rig.run(1_000), [], "a rest after no stream");
        rig.says("alpha", FollowState::FollowerGoal);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        rig.hold("alpha", 0.0, 0.0, 0.0);
        assert_eq!(rig.run(1_000), [], "a rest of a base that never followed");
    }

    // A target older than 0.25 s counts as rest: the surface that falls
    // silent gets the burst, then nothing.
    #[test]
    fn a_target_older_than_a_quarter_second_streams_the_burst_then_nothing() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        rig.surface_sends = false;
        let silent = rig.run(1_000);
        let (streamed, burst): (Vec<Sent>, Vec<Sent>) =
            silent.into_iter().partition(|sent| sent.axes != [0.0; 3]);
        assert_eq!(
            times(&streamed),
            [110, 160, 210, 260, 310],
            "the stream runs through 0.25 s after the newest target, at 100 ms"
        );
        assert_burst(&burst, "alpha");
        assert_eq!(rig.run(1_000), []);
    }

    // A hold of the base, the fleet hold or a robot stop, ends the stream
    // with the burst, which runs through the hold; a target held through it
    // drives once the base follows.
    #[test]
    fn a_hold_of_the_base_streams_the_burst_and_a_held_target_drives_once_it_follows() {
        for hold in [FollowState::FleetHold, FollowState::RobotStop] {
            let mut rig = Rig::differential(&["alpha"]);
            rig.hold("alpha", 1.0, 0.0, 0.0);
            rig.run(200);
            rig.says("alpha", hold);
            assert_burst(&rig.run(1_000), "alpha");
            assert_eq!(
                rig.stick.wanted(),
                wants("alpha", Want::Keep),
                "held by {hold:?}"
            );
            rig.says("alpha", FollowState::Following);
            assert_eq!(rig.run(50)[0].axes, [0.5, 0.0, 0.0], "{hold:?}");
        }
    }

    // A target that carries a count other than its base's drives nothing,
    // and a base it streamed to gets the burst.
    #[test]
    fn a_target_of_another_count_drives_nothing_and_ends_the_stream_with_the_burst() {
        let mut rig = Rig::differential(&["alpha"]);
        let count = rig.count_of("alpha");
        rig.hold_on("alpha", count + 1, 1.0, 0.0, 0.0);
        assert_eq!(rig.run(500), [], "a count the base never carried");
        assert_eq!(rig.stick.wanted(), BTreeMap::new(), "and claims nothing");
        rig.hold_on("alpha", count, 1.0, 0.0, 0.0);
        rig.run(200);
        rig.hold_on("alpha", count + 1, 1.0, 0.0, 0.0);
        assert_burst(&rig.run(1_000), "alpha");
    }

    // A base that leaves the slot and pairs again carries a new count: a
    // target on the count of its pair before drives nothing, one on its new
    // count drives it.
    #[test]
    fn a_base_that_pairs_again_carries_a_new_count() {
        let mut rig = Rig::differential(&["alpha"]);
        let before = rig.count_of("alpha");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(200);
        rig.leaves("alpha");
        assert_eq!(rig.run(500), [], "no pair, no setpoint");
        assert_eq!(rig.stick.wanted(), BTreeMap::new(), "no base, no claim");
        rig.joins("alpha");
        let again = rig.count_of("alpha");
        assert_ne!(again, before);
        assert_eq!(rig.run(500), [], "the held target carries the count before");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        assert_eq!(rig.run(50)[0].axes, [0.5, 0.0, 0.0]);
    }

    // Each base streams its own robot's target, and a target of a robot no
    // base is paired as drives nothing.
    #[test]
    fn each_base_streams_its_own_robots_target() {
        let mut rig = Rig::differential(&["alpha", "bravo"]);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.hold("bravo", 0.0, 0.0, 1.0);
        rig.hold_on("charlie", 1, 1.0, 0.0, 0.0);
        let sent = rig.run(100);
        let to = |robot: &str| -> Vec<[f64; 3]> {
            sent.iter()
                .filter(|sent| sent.robot == robot)
                .map(|sent| sent.axes)
                .collect()
        };
        assert_eq!(to("alpha"), vec![[0.5, 0.0, 0.0]; 2]);
        assert_eq!(to("bravo"), vec![[0.0, 0.0, 1.0]; 2]);
        assert_eq!(sent.len(), 4);
        assert_eq!(rig.stick.robots(), ["alpha", "bravo"]);
    }

    // A deflection claims the robot and waits for the leases: nothing
    // streams until they admit the claim, and a base that reports
    // follower_goal streams once it follows.
    #[test]
    fn a_claim_waits_for_the_leases_and_streams_once_admitted_and_following() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.granted = false;
        rig.says("alpha", FollowState::FollowerGoal);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        assert_eq!(rig.run(200), [], "nothing before the leases admit it");
        assert_eq!(rig.stick.wanted(), wants("alpha", Want::Drive));
        assert!(!rig.stick.drives("alpha"));
        rig.stick.admit("alpha");
        assert_eq!(rig.run(200), [], "nothing while the goal holds the base");
        assert!(!rig.stick.drives("alpha"), "admitted, and nothing streams");
        assert_eq!(rig.stick.wanted(), wants("alpha", Want::Keep));
        rig.says("alpha", FollowState::Following);
        assert_eq!(rig.run(50)[0].axes, [0.5, 0.0, 0.0]);
        assert!(rig.stick.drives("alpha"));
    }

    // The stick drives a robot while a stream goes to its base, and not
    // while the release burst alone goes there.
    #[test]
    fn the_stick_drives_a_robot_while_it_streams_and_not_through_its_burst() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        assert!(rig.stick.drives("alpha"));
        rig.hold("alpha", 0.0, 0.0, 0.0);
        assert!(!rig.run(50).is_empty(), "the burst runs");
        assert!(!rig.stick.drives("alpha"), "a burst drives nothing");
        assert_eq!(
            rig.stick.wanted(),
            wants("alpha", Want::Keep),
            "the claim keeps the robot through the burst"
        );
    }

    // A pending claim whose target rests before the leases admit it ends
    // with no burst.
    #[test]
    fn a_pending_claim_whose_target_rests_ends_with_nothing_sent() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.granted = false;
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        rig.hold("alpha", 0.0, 0.0, 0.0);
        assert_eq!(rig.run(500), []);
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
    }

    // A refused take ends the pending claim and changes the count: the
    // held target drives nothing, even while the leases admit a claim at
    // once, and a new press on the new count claims the robot again.
    #[test]
    fn a_refusal_changes_the_count_and_a_held_target_drives_nothing_after_it() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.granted = false;
        let before = rig.count_of("alpha");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        rig.stick.refuse("alpha", "stop failed: the base is busy");
        assert_eq!(rig.count_of("alpha"), before + 1);
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
        rig.granted = true;
        assert_eq!(rig.run(500), [], "the held target carries the count before");
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
        assert_eq!(
            rig.stick.reason("alpha").as_deref(),
            Some("stop failed: the base is busy; press a control again to drive the base"),
            "the cause stands until a new press"
        );
        rig.hold("alpha", 1.0, 0.0, 0.0);
        assert_eq!(rig.run(50)[0].axes, [0.5, 0.0, 0.0]);
        assert_eq!(rig.stick.reason("alpha"), None, "the new press claims it");
    }

    // A refusal while the stick drives the robot, which a failed join of a
    // hand gives, leaves the drive and its count.
    #[test]
    fn a_refusal_leaves_a_driving_claim() {
        let mut rig = Rig::differential(&["alpha"]);
        let count = rig.count_of("alpha");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(100);
        rig.stick.refuse("alpha", "stop failed: the arm is busy");
        assert!(rig.stick.drives("alpha"));
        assert_eq!(rig.count_of("alpha"), count);
        assert_eq!(rig.stick.reason("alpha"), None);
        assert_eq!(axes(&rig.run(100)), vec![[0.5, 0.0, 0.0]; 2]);
    }

    // A let-go ends the claim and changes the count: the base it streamed
    // to gets the burst, then nothing, and the stick wants the robot no more.
    #[test]
    fn a_let_go_bursts_the_base_changes_the_count_and_wants_nothing() {
        let mut rig = Rig::differential(&["alpha"]);
        let before = rig.count_of("alpha");
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(200);
        rig.stick.let_go("alpha", "the stack is halted");
        assert_eq!(rig.count_of("alpha"), before + 1);
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
        assert!(
            rig.stick
                .reason("alpha")
                .is_some_and(|why| why.starts_with("the stack is halted; "))
        );
        assert_burst(&rig.run(1_000), "alpha");
        assert_eq!(
            rig.stick.wanted(),
            BTreeMap::new(),
            "the burst claims nothing"
        );
    }

    // The claim keeps the robot through the burst, and ends with it.
    #[test]
    fn the_claim_keeps_the_robot_until_the_burst_ran_out() {
        let mut rig = Rig::differential(&["alpha"]);
        rig.hold("alpha", 1.0, 0.0, 0.0);
        rig.run(200);
        rig.hold("alpha", 0.0, 0.0, 0.0);
        let burst = rig.run(50);
        assert!(!burst.is_empty());
        assert_eq!(rig.stick.wanted(), wants("alpha", Want::Keep));
        rig.run(1_000);
        assert_eq!(rig.stick.wanted(), BTreeMap::new());
    }

    // drivable_robots gives each base its axes, its newest mode, its count
    // and its state: the follow_state while it reports, not_reporting before
    // its first drive_states and past 0.5 s with none, and unreadable with
    // the reason while its newest was dropped.
    #[test]
    fn the_bases_offered_give_axes_mode_count_and_state() {
        let mut rig = Rig::differential(&["alpha", "bravo"]);
        rig.says("bravo", FollowState::BaseMode);
        rig.run(10);
        let offered = |state: BaseState| OfferedBase {
            axes: vec![Axis::X, Axis::Turn],
            mode: Some("standing".into()),
            count: 1,
            state,
        };
        let now_ns = rig.now_ns;
        assert_eq!(
            rig.stick.offered("alpha", now_ns),
            Some(offered(BaseState::Reports(FollowState::Following)))
        );
        assert_eq!(
            rig.stick.offered("bravo", now_ns),
            Some(offered(BaseState::Reports(FollowState::BaseMode)))
        );
        assert_eq!(
            rig.stick.offered("alpha", now_ns + 500 * MS + 1),
            Some(offered(BaseState::NotReporting)),
            "past 0.5 s with no drive_states, the base does not report"
        );
        let mut unreadable = states(FollowState::Following, &differential());
        unreadable.angular_limits.max_rate = f64::NAN;
        let why = rig
            .stick
            .report(&rig.members[0].info, &unreadable, now_ns)
            .unwrap_err();
        let alpha = rig.stick.offered("alpha", now_ns).unwrap();
        assert_eq!(alpha.state.as_str(), "unreadable");
        assert!(
            why.ends_with(alpha.state.reason().unwrap()),
            "{why} gives the reason"
        );
        assert_eq!(rig.stick.offered("charlie", now_ns), None);

        let mut fresh = Stick::seeded(41);
        fresh.follow_pairs(&[member("delta")]);
        assert_eq!(
            fresh.offered("delta", 0),
            Some(OfferedBase {
                axes: Vec::new(),
                mode: None,
                count: 42,
                state: BaseState::NotReporting,
            }),
            "the count starts from the seed"
        );
    }
}
