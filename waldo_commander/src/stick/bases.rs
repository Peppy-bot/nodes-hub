//! The bases paired into the `base` slot as the stick follows them: each by
//! its robot, with its newest drive_states: whether it follows, its limits
//! and its mode, or why the stick dropped it; and each robot's count, kept
//! by its name for the node's life.

use std::collections::{BTreeMap, BTreeSet};

use control_core::drive_link::FollowState;
use control_core::stream_window::StreamWindow;
use peppygen::paired_topics::base::drive_states;
use peppygen::{PeerInfo, PeerMember};

use super::limits::BaseLimits;
use crate::robots::robot_of;

/// How long a base may send no drive_states the stick reads before it does
/// not report (ns): base_state's silence of 0.5 s, the bound drive_link's
/// window shares.
const REPORTS_WITHIN: StreamWindow<i64> = StreamWindow::new(500_000_000);

/// A base's count, as drivable_robots and drive_targets carry it.
pub type Count = u64;

/// Whether a base follows the stick, as drivable_robots gives it: the first
/// that holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BaseState {
    /// The stick dropped the base's newest drive_states, for the reason
    /// given.
    Unreadable(String),
    /// No drive_states the stick read arrived within 0.5 s, or none has
    /// yet.
    NotReporting,
    /// The follow_state of the newest drive_states read.
    Reports(FollowState),
}

impl BaseState {
    /// The name drivable_robots gives the state.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unreadable(_) => "unreadable",
            Self::NotReporting => "not_reporting",
            Self::Reports(follow) => follow.as_str(),
        }
    }

    /// Why the base's newest drive_states was dropped, while it is
    /// unreadable.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::Unreadable(reason) => Some(reason),
            Self::NotReporting | Self::Reports(_) => None,
        }
    }
}

/// What the stick keeps of a drive_states: when it arrived (ns on the
/// timeline), its follow_state, the limits of the base's motion and its
/// mode.
#[derive(Clone, Debug)]
struct Report {
    arrived_ns: i64,
    follow: FollowState,
    limits: BaseLimits,
    mode: String,
}

impl Report {
    /// The drive_states `message` that arrived at `arrived_ns`, or why the
    /// stick drops it: a follow_state none of drive_link's, or a range of
    /// its limits that is not finite or does not hold 0.
    fn parse(message: &drive_states::Message, arrived_ns: i64) -> Result<Self, String> {
        let follow =
            FollowState::parse(&message.follow_state).map_err(|unknown| unknown.to_string())?;
        let limits = BaseLimits::parse(&message.linear_limits, &message.angular_limits)?;
        Ok(Self {
            arrived_ns,
            follow,
            limits,
            mode: message.mode.clone(),
        })
    }
}

/// One base paired into the slot.
#[derive(Clone, Debug)]
pub struct Base {
    pair: PeerInfo,
    robot: String,
    /// The newest drive_states the stick read.
    report: Option<Report>,
    /// Why the newest drive_states was dropped, while no drive_states read
    /// since has replaced it.
    refusal: Option<String>,
}

impl Base {
    pub fn pair(&self) -> &PeerInfo {
        &self.pair
    }

    pub fn robot(&self) -> &str {
        &self.robot
    }

    /// The newest drive_states read while it arrived within 0.5 s of
    /// `now_ns`.
    fn reporting_at(&self, now_ns: i64) -> Option<&Report> {
        self.report
            .as_ref()
            .filter(|report| REPORTS_WITHIN.streams(Some(report.arrived_ns), now_ns))
    }

    /// Whether the base follows the stick at `now_ns`: its newest
    /// drive_states read says following and arrived within 0.5 s.
    pub fn follows_at(&self, now_ns: i64) -> bool {
        self.reporting_at(now_ns)
            .is_some_and(|report| report.follow == FollowState::Following)
    }

    /// The base's state at `now_ns`, as drivable_robots gives it.
    pub fn state_at(&self, now_ns: i64) -> BaseState {
        if let Some(refusal) = &self.refusal {
            return BaseState::Unreadable(refusal.clone());
        }
        self.reporting_at(now_ns)
            .map_or(BaseState::NotReporting, |report| {
                BaseState::Reports(report.follow)
            })
    }

    /// The base's mode in the newest drive_states read.
    pub fn mode(&self) -> Option<&str> {
        self.report.as_ref().map(|report| report.mode.as_str())
    }

    /// The limits the newest drive_states read gives.
    pub fn limits(&self) -> Option<&BaseLimits> {
        self.report.as_ref().map(|report| &report.limits)
    }
}

/// The pairs of `robot` among `bases`.
fn pairs_of<'a>(bases: &'a [Base], robot: &str) -> Vec<&'a PeerInfo> {
    bases
        .iter()
        .filter(|base| base.robot == robot)
        .map(|base| &base.pair)
        .collect()
}

/// Whether `robot` holds the same pairs in `before` and in `now`, in any
/// order.
fn same_pairs(before: &[Base], now: &[Base], robot: &str) -> bool {
    let (was, is) = (pairs_of(before, robot), pairs_of(now, robot));
    was.len() == is.len() && was.iter().all(|pair| is.contains(pair))
}

/// The bases paired into the slot, in the slot's order, and each robot's
/// count, kept by its name for the node's life: the seed the node drew at
/// its start, moved on once at each change.
#[derive(Debug, Default)]
pub struct Bases {
    listed: Vec<Base>,
    seed: Count,
    counts: BTreeMap<String, Count>,
}

impl Bases {
    /// No base yet, each robot's count starting from `seed`.
    pub fn seeded(seed: Count) -> Self {
        Self {
            seed,
            ..Self::default()
        }
    }

    /// Follows the slot's pairs `members`: a pair that joined is listed from
    /// then on, and one that left goes with what it reported. Each robot
    /// whose pairs differ from the ones listed before changes its count, so
    /// a robot that pairs again carries a count it never carried before.
    pub fn follow_pairs(&mut self, members: &[PeerMember]) {
        let before = std::mem::take(&mut self.listed);
        self.listed = members
            .iter()
            .map(|member| {
                before
                    .iter()
                    .find(|base| base.pair == member.info)
                    .map_or_else(
                        || Base {
                            pair: member.info.clone(),
                            robot: robot_of(member),
                            report: None,
                            refusal: None,
                        },
                        Base::clone,
                    )
            })
            .collect();
        let robots: BTreeSet<String> = before
            .iter()
            .chain(&self.listed)
            .map(|base| base.robot.clone())
            .collect();
        for robot in robots {
            if !same_pairs(&before, &self.listed, &robot) {
                self.change_count(&robot);
            }
        }
    }

    /// Changes the count of `robot`, so a target on its count before drives
    /// nothing.
    pub fn change_count(&mut self, robot: &str) {
        let count = self.count_of(robot).wrapping_add(1);
        self.counts.insert(robot.to_owned(), count);
    }

    /// The count of `robot`: the seed before any change.
    pub fn count_of(&self, robot: &str) -> Count {
        self.counts.get(robot).copied().unwrap_or(self.seed)
    }

    /// Reads `message`, the drive_states of `pair` that arrived at
    /// `now_ns`, and keeps it on the base as its newest, or keeps why it is
    /// dropped and gives the reason, naming the pair. A pair the stick has
    /// not listed yet is skipped: its next drive_states, after the listing,
    /// counts.
    pub fn report(
        &mut self,
        pair: &PeerInfo,
        message: &drive_states::Message,
        now_ns: i64,
    ) -> Result<(), String> {
        let read = Report::parse(message, now_ns);
        if let Some(base) = self.listed.iter_mut().find(|base| base.pair == *pair) {
            (base.report, base.refusal) = match &read {
                Ok(report) => (Some(report.clone()), None),
                Err(why) => (base.report.take(), Some(why.clone())),
            };
        }
        read.map(drop).map_err(|why| {
            format!(
                "dropped a drive_states of {}: {why}",
                pair.producer.instance_id
            )
        })
    }

    /// Every base paired, in the slot's order.
    pub fn listed(&self) -> &[Base] {
        &self.listed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stick::testing::{MS, differential, member, member_of, states};

    fn robots_and_counts(bases: &Bases) -> Vec<(&str, Count)> {
        bases
            .listed()
            .iter()
            .map(|base| (base.robot(), bases.count_of(base.robot())))
            .collect()
    }

    #[test]
    fn a_pair_that_joins_is_listed_by_its_robot_and_one_that_leaves_goes() {
        let mut bases = Bases::default();
        bases.follow_pairs(&[member("alpha"), member("bravo")]);
        assert_eq!(robots_and_counts(&bases), [("alpha", 1), ("bravo", 1)]);
        let outside = PeerMember {
            copy: None,
            ..member_of("delta", "delta_backbone_inst")
        };
        bases.follow_pairs(&[member("bravo"), outside]);
        assert_eq!(
            robots_and_counts(&bases),
            [("bravo", 1), ("delta_backbone_inst", 1)]
        );
    }

    // Each change of a robot's pairs counts once per read of the slot, kept
    // by the robot's name while it is not paired, so a pair that comes back
    // carries a count it never carried; a change for a lease counts too.
    #[test]
    fn each_change_of_a_robots_pair_counts_and_the_count_outlives_the_pair() {
        let mut bases = Bases::default();
        bases.follow_pairs(&[member("alpha"), member("bravo")]);
        bases.follow_pairs(&[member("bravo"), member("alpha")]);
        assert_eq!(
            robots_and_counts(&bases),
            [("bravo", 1), ("alpha", 1)],
            "the slot's order is no change"
        );
        bases.follow_pairs(&[member("bravo")]);
        bases.follow_pairs(&[member("bravo"), member("alpha")]);
        assert_eq!(
            robots_and_counts(&bases),
            [("bravo", 1), ("alpha", 3)],
            "alpha left and paired again"
        );
        bases.follow_pairs(&[member("bravo"), member_of("alpha", "alpha_backbone_2_inst")]);
        assert_eq!(
            robots_and_counts(&bases),
            [("bravo", 1), ("alpha", 4)],
            "a new pair of alpha in one read"
        );
        bases.change_count("bravo");
        assert_eq!(robots_and_counts(&bases), [("bravo", 2), ("alpha", 4)]);
        assert_eq!(bases.count_of("charlie"), 0, "never paired");
    }

    #[test]
    fn the_state_is_the_refusal_then_not_reporting_then_the_follow_state() {
        let mut bases = Bases::default();
        let alpha = member("alpha");
        bases.follow_pairs(std::slice::from_ref(&alpha));
        let base = |bases: &Bases| -> BaseState { bases.listed()[0].state_at(0) };
        assert_eq!(base(&bases), BaseState::NotReporting, "none yet");
        bases
            .report(
                &alpha.info,
                &states(FollowState::RobotStop, &differential()),
                0,
            )
            .unwrap();
        let reported = &bases.listed()[0];
        assert_eq!(
            reported.state_at(0),
            BaseState::Reports(FollowState::RobotStop)
        );
        assert_eq!(reported.mode(), Some("standing"));
        assert!(!reported.follows_at(0));
        assert_eq!(
            reported.state_at(500 * MS + 1),
            BaseState::NotReporting,
            "past 0.5 s it does not report"
        );
        assert_eq!(reported.mode(), Some("standing"), "the newest read's mode");

        let mut unknown = states(FollowState::Following, &differential());
        unknown.follow_state = "resting".into();
        let why = bases.report(&alpha.info, &unknown, 0).unwrap_err();
        assert!(
            why.starts_with("dropped a drive_states of alpha_backbone_inst: "),
            "{why}"
        );
        let refused = &bases.listed()[0];
        let state = refused.state_at(0);
        assert_eq!(state.as_str(), "unreadable");
        assert_eq!(
            Some(format!(
                "dropped a drive_states of alpha_backbone_inst: {}",
                state.reason().unwrap()
            )),
            Some(why)
        );
        assert_eq!(
            refused.state_at(0),
            refused.state_at(10_000 * MS),
            "a refusal stands until a drive_states is read"
        );
        assert_eq!(refused.mode(), Some("standing"), "the read before stands");
        bases
            .report(
                &alpha.info,
                &states(FollowState::Following, &differential()),
                0,
            )
            .unwrap();
        assert_eq!(
            bases.listed()[0].state_at(0),
            BaseState::Reports(FollowState::Following)
        );
        assert!(bases.listed()[0].follows_at(0));
    }
}
