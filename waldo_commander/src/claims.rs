//! Each hand's claim on the robot its targets name, as the robot's leases
//! admit, refuse or let go of it. A hand's first target toward a robot
//! starts a claim that waits for the leases and sends nothing. It drives
//! once the leases admit it at the end of the robot's take or join, or at
//! once where the leases let it join with no call: under the hands' own
//! lease, or beside another hand that drives the robot. Once the hand falls
//! silent, its release burst runs; a target during the burst drives again
//! where a new claim joins at once, and otherwise the claim ends with
//! the burst and the hand's next target starts a new one, as xr_commander's
//! lingering grips do (grip_world.py:1092-1102, 1131-1135).
//!
//! One stream of a hand's targets is one claim: a claim the leases refused
//! or let go of, or whose arm pair left the slots, stands down, sends
//! nothing but the release burst of a hand that drove, and counts the hand's
//! targets toward that robot for nothing until they fall silent for
//! [`TARGET_WINDOW`](crate::stream::TARGET_WINDOW). Its reason says so with
//! what the operator does to drive again. The next target after that starts
//! a new claim.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::leases::{RobotView, Want, with_want};
use crate::robots::Hand;
use crate::stream::{HandStream, TARGETS};
use crate::targets::{Arrival, Target};

/// Why a claim stood down when its arm pair left the slots.
const PAIR_LEFT: &str = "its arm left waldo_commander's slots";

/// Where one hand's claim on one robot is.
#[derive(Debug, PartialEq)]
enum Claim {
    /// Waiting for the leases: the hand's targets are kept and nothing is
    /// sent. `admitted` once the robot's take or join stopped the robot
    /// while it waited.
    Pending { admitted: bool },
    /// The hand drives the robot, then its release burst runs. `returned`
    /// is the newest target that arrived during the burst, which drives
    /// once the claim may join the robot at once.
    Driving { returned: Option<(Target, Instant)> },
    /// The claim stood down. `cause` is why, with what the fleet said of
    /// the robot then, until the fleet says otherwise of it. `last_target`
    /// is when the hand's newest target toward the robot arrived since.
    StoodDown {
        cause: Option<(String, RobotView)>,
        last_target: Option<Instant>,
    },
}

/// One hand's stream toward one robot, and its claim.
#[derive(Debug)]
struct Claimed {
    stream: HandStream,
    claim: Claim,
}

impl Claimed {
    /// A pending claim whose hand streams at `now` drives once the leases
    /// admitted it or it `may_join`; a driving claim whose targets returned
    /// during its burst drives them once it `may_join`.
    fn join(&mut self, now: Instant, may_join: impl FnOnce() -> bool) {
        match &mut self.claim {
            Claim::Pending { admitted } => {
                if self.stream.driving(now) && (*admitted || may_join()) {
                    self.claim = Claim::Driving { returned: None };
                }
            }
            Claim::Driving { returned } => {
                if let Some((target, at)) = returned.take_if(|_| may_join()) {
                    self.stream.take(target, at);
                }
            }
            Claim::StoodDown { .. } => {}
        }
    }
}

/// Every hand's claim on every robot, by robot and hand.
#[derive(Debug, Default)]
pub struct Claims(BTreeMap<(String, Hand), Claimed>);

impl Claims {
    /// Receives `arrival`: a first target of its hand toward its robot
    /// starts a pending claim; a target toward a robot whose claim stood
    /// down counts only as the hand still streaming; a target during a
    /// release burst waits for the claim to join again.
    pub fn receive(&mut self, arrival: Arrival) {
        let Arrival {
            robot,
            hand,
            target,
            at,
        } = arrival;
        let claimed = self.0.entry((robot, hand)).or_insert_with(|| Claimed {
            stream: HandStream::default(),
            claim: Claim::Pending { admitted: false },
        });
        match &mut claimed.claim {
            Claim::StoodDown { last_target, .. } => {
                *last_target = Some(last_target.map_or(at, |last| last.max(at)));
            }
            Claim::Driving { returned } if claimed.stream.bursting() => {
                if returned.is_none_or(|(_, last)| last <= at) {
                    *returned = Some((target, at));
                }
            }
            Claim::Pending { .. } | Claim::Driving { .. } => claimed.stream.take(target, at),
        }
    }

    /// Each claim whose robot holds no arm pair of its hand (`paired` false)
    /// stands down; each pending claim whose hand still streams at `now`
    /// drives once the leases admitted it, or once `joins_at_once` lets it
    /// join its robot with no call, `beside` a claim that drives the robot
    /// at `now`, which is another hand's; each driving claim whose targets
    /// returned during its burst drives them once `joins_at_once` lets it;
    /// each stood-down claim drops its cause once the fleet's `view` of its
    /// robot is another.
    pub fn update(
        &mut self,
        now: Instant,
        paired: impl Fn(&str, Hand) -> bool,
        joins_at_once: impl Fn(&str, bool) -> bool,
        view: impl Fn(&str) -> RobotView,
    ) {
        let driven_now: BTreeSet<String> = self
            .0
            .keys()
            .filter(|(robot, _)| self.drives(robot, now))
            .map(|(robot, _)| robot.clone())
            .collect();
        for ((robot, hand), claimed) in &mut self.0 {
            if !paired(robot, *hand) {
                stand_down(claimed, PAIR_LEFT, view(robot));
            }
            if let Claim::StoodDown { cause, .. } = &mut claimed.claim {
                cause.take_if(|(_, seen)| *seen != view(robot));
                continue;
            }
            claimed.join(now, || joins_at_once(robot, driven_now.contains(robot)));
        }
    }

    /// Whether a hand drives `robot` at `now`: its claim drives and its
    /// hand streams.
    pub fn drives(&self, robot: &str, now: Instant) -> bool {
        self.0.iter().any(|((claimed_robot, _), claimed)| {
            claimed_robot == robot
                && matches!(claimed.claim, Claim::Driving { .. })
                && claimed.stream.driving(now)
        })
    }

    /// Drops each claim that ended by the tick at `now`: a pending claim
    /// whose hand fell silent, and a driving or stood-down one whose hand
    /// fell silent and whose burst ended.
    pub fn prune(&mut self, now: Instant) {
        self.0.retain(|_, claimed| match &claimed.claim {
            Claim::Pending { .. } => claimed.stream.driving(now),
            Claim::Driving { .. } => claimed.stream.driving(now) || claimed.stream.bursting(),
            Claim::StoodDown { last_target, .. } => {
                TARGETS.streams(*last_target, now) || claimed.stream.bursting()
            }
        });
    }

    /// Each pending claim on `robot` drives at its next update while its
    /// hand streams: the robot's take or join stopped it.
    pub fn admit(&mut self, robot: &str) {
        self.on_robot(robot).for_each(|claimed| {
            if let Claim::Pending { admitted } = &mut claimed.claim {
                *admitted = true;
            }
        });
    }

    /// Each pending claim on `robot` stands down: the leases refused it for
    /// the cause `why`, while the fleet said `seen` of it.
    pub fn refuse(&mut self, robot: &str, why: &str, seen: &RobotView) {
        self.on_robot(robot)
            .filter(|claimed| matches!(claimed.claim, Claim::Pending { .. }))
            .for_each(|claimed| stand_down(claimed, why, seen.clone()));
    }

    /// Each claim on `robot` stands down: the leases let go of it for the
    /// cause `why`, while the fleet said `seen` of it.
    pub fn let_go(&mut self, robot: &str, why: &str, seen: &RobotView) {
        self.on_robot(robot)
            .for_each(|claimed| stand_down(claimed, why, seen.clone()));
    }

    /// The robots that a pending or driving claim wants, each to drive while
    /// a pending claim waits on it, else to keep.
    pub fn wanted(&self) -> BTreeMap<String, Want> {
        self.0
            .iter()
            .filter_map(|((robot, _), claimed)| match claimed.claim {
                Claim::Pending { .. } => Some((robot, Want::Drive)),
                Claim::Driving { .. } => Some((robot, Want::Keep)),
                Claim::StoodDown { .. } => None,
            })
            .fold(BTreeMap::new(), |wanted, (robot, want)| {
                with_want(wanted, robot.clone(), want)
            })
    }

    /// Why the hands cannot drive `robot` with a hand whose claim on it
    /// stood down, the left hand's first: what the operator does to drive
    /// again, after the claim's cause while it holds.
    pub fn reason(&self, robot: &str) -> Option<String> {
        self.0
            .iter()
            .find_map(|((claimed_robot, hand), claimed)| match &claimed.claim {
                Claim::StoodDown { cause, .. } if claimed_robot == robot => Some(match cause {
                    Some((why, _)) => format!("{why}; {}", to_drive_again(*hand)),
                    None => to_drive_again(*hand),
                }),
                _ => None,
            })
    }

    /// The streams that may send: each driving claim's, and each stood-down
    /// claim's, whose release burst may run.
    pub fn sending(&mut self) -> impl Iterator<Item = (&(String, Hand), &mut HandStream)> {
        self.0
            .iter_mut()
            .filter(|(_, claimed)| !matches!(claimed.claim, Claim::Pending { .. }))
            .map(|(key, claimed)| (key, &mut claimed.stream))
    }

    /// Whether a claim of `hand` on `robot` stands.
    pub fn holds(&self, key: &(String, Hand)) -> bool {
        self.0.contains_key(key)
    }

    /// The claim of `hand` on `robot`, while one stands.
    #[cfg(test)]
    fn claim(&self, robot: &str, hand: Hand) -> Option<&Claim> {
        self.0
            .get(&(robot.to_owned(), hand))
            .map(|claimed| &claimed.claim)
    }

    fn on_robot(&mut self, robot: &str) -> impl Iterator<Item = &mut Claimed> {
        self.0
            .iter_mut()
            .filter(move |((claimed_robot, _), _)| claimed_robot == robot)
            .map(|(_, claimed)| claimed)
    }
}

/// What the operator does to drive again with `hand` once its claim stood
/// down: end the hand's stream, whose targets count for nothing until they
/// stop for 0.1 s, and start a new one.
fn to_drive_again(hand: Hand) -> String {
    format!(
        "take the {} hand out of view, then bring it back",
        hand.as_str()
    )
}

/// `claimed` stands down for the cause `why`, while the fleet says `seen` of
/// its robot: a driving hand lets go, so its burst starts at the next tick,
/// and a pending one never drove, so nothing more is sent. A claim that
/// stood down already keeps its cause.
fn stand_down(claimed: &mut Claimed, why: &str, seen: RobotView) {
    let last_target = match &claimed.claim {
        Claim::StoodDown { .. } => return,
        Claim::Pending { .. } => {
            let last_target = claimed.stream.newest_arrival();
            claimed.stream = HandStream::default();
            claimed.stream.let_go();
            last_target
        }
        Claim::Driving { returned } => {
            let last_target = claimed
                .stream
                .newest_arrival()
                .max(returned.map(|(_, at)| at));
            claimed.stream.let_go();
            last_target
        }
    };
    claimed.claim = Claim::StoodDown {
        cause: Some((why.to_owned(), seen)),
        last_target,
    };
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use control_core::geometry::Pose;

    use super::*;
    use crate::leases::Down;
    use crate::stream::{Setpoints, TARGET_WINDOW};
    use crate::targets::Opening;

    const ALPHA: &str = "alpha";
    const TICK: Duration = Duration::from_millis(10);
    const PENDING: Claim = Claim::Pending { admitted: false };
    const DRIVING: Claim = Claim::Driving { returned: None };

    fn pose(x: f64) -> Pose {
        Pose::parse([x, 0.0, 0.3], [0.0, 0.0, 0.0, 1.0]).expect("a pose")
    }

    /// The arm's measured pose, which a release burst streams.
    fn measured() -> Pose {
        pose(0.4)
    }

    /// The left hand's target of alpha at `x`, arrived at `at`.
    fn arrival_at(x: f64, at: Instant) -> Arrival {
        Arrival {
            robot: ALPHA.to_owned(),
            hand: Hand::Left,
            target: Target {
                pose: pose(x),
                opening: Opening::parse(1.0).expect("an opening"),
            },
            at,
        }
    }

    fn arrival(at: Instant) -> Arrival {
        arrival_at(0.1, at)
    }

    fn right(at: Instant) -> Arrival {
        Arrival {
            hand: Hand::Right,
            ..arrival(at)
        }
    }

    fn listed() -> RobotView {
        RobotView::Listed {
            listed: true,
            others_lease: None,
            halted_by: None,
        }
    }

    /// Each claim's update at `now`, alpha paired, each claim joining at
    /// once where `joins` says so, and the end of the claims that ended by
    /// then.
    fn update_joining(claims: &mut Claims, now: Instant, joins: impl Fn(&str, bool) -> bool) {
        claims.update(now, |_, _| true, joins, |_| listed());
        claims.prune(now);
    }

    /// Each claim's update at `now`, alpha paired and joined at once when
    /// `granted`, and the end of the claims that ended by then.
    fn update(claims: &mut Claims, now: Instant, granted: bool) {
        update_joining(claims, now, |_, _| granted);
    }

    /// What each stream that may send sends at `now`.
    fn sent(claims: &mut Claims, now: Instant) -> Vec<Setpoints> {
        claims
            .sending()
            .filter_map(|(_, stream)| stream.tick(now, Some(measured()), true))
            .collect()
    }

    /// What a release burst sends.
    fn burst() -> Setpoints {
        Setpoints {
            pose: measured(),
            opening: None,
        }
    }

    fn left(claims: &Claims) -> Option<&Claim> {
        claims.claim(ALPHA, Hand::Left)
    }

    /// The left hand drove alpha from `start`, and its burst runs from the
    /// instant returned, the tick its target fell out of the window.
    fn bursting(start: Instant) -> (Claims, Instant) {
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        update(&mut claims, start, true);
        let silent = start + TARGET_WINDOW + TICK;
        claims.update(silent, |_, _| true, |_, _| true, |_| listed());
        assert_eq!(sent(&mut claims, silent), [burst()]);
        claims.prune(silent);
        (claims, silent)
    }

    #[test]
    fn a_first_target_waits_for_the_leases_and_drives_once_they_grant() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        update(&mut claims, start, false);
        assert_eq!(left(&claims), Some(&PENDING));
        assert_eq!(claims.wanted(), [(ALPHA.to_owned(), Want::Drive)].into());
        assert_eq!(sent(&mut claims, start), [], "nothing before the grant");
        update(&mut claims, start + TICK, true);
        assert_eq!(left(&claims), Some(&DRIVING));
        assert_eq!(claims.wanted(), [(ALPHA.to_owned(), Want::Keep)].into());
        assert_eq!(sent(&mut claims, start + TICK).len(), 1);
    }

    #[test]
    fn a_pending_claim_the_leases_admitted_drives_while_its_hand_streams() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.admit(ALPHA);
        update(&mut claims, start + TICK, false);
        assert_eq!(left(&claims), Some(&DRIVING), "admitted, no join at once");

        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.admit(ALPHA);
        update(&mut claims, start + TARGET_WINDOW + TICK, false);
        assert_eq!(left(&claims), None, "its hand fell silent first");
    }

    #[test]
    fn a_robot_is_one_to_drive_while_any_claim_on_it_waits() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        update(&mut claims, start, true);
        claims.receive(arrival(start + TICK));
        claims.receive(right(start + TICK));
        assert_eq!(
            claims.wanted(),
            [(ALPHA.to_owned(), Want::Drive)].into(),
            "a waiting claim makes the robot one to drive"
        );
    }

    #[test]
    fn a_driving_claim_bursts_on_the_tick_its_target_falls_out_of_the_window_and_lasts_through_it()
    {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        update(&mut claims, start, true);
        let silent = start + TARGET_WINDOW + TICK;
        claims.update(silent, |_, _| true, |_, _| true, |_| listed());
        let burst_sent = sent(&mut claims, silent);
        claims.prune(silent);
        assert_eq!(burst_sent, [burst()]);
        assert_eq!(left(&claims), Some(&DRIVING));
        assert_eq!(
            claims.wanted(),
            [(ALPHA.to_owned(), Want::Keep)].into(),
            "the burst keeps the lease"
        );
    }

    #[test]
    fn a_target_during_the_burst_drives_again_where_a_claim_joins_at_once() {
        let start = Instant::now();
        let (mut claims, silent) = bursting(start);
        claims.receive(arrival_at(0.2, silent + TICK));
        update(&mut claims, silent + TICK, true);
        let driven = sent(&mut claims, silent + TICK);
        assert_eq!(driven.len(), 1);
        assert_eq!(driven[0].pose, pose(0.2));
    }

    #[test]
    fn a_target_that_returned_before_the_newest_during_the_burst_changes_nothing() {
        let start = Instant::now();
        let (mut claims, silent) = bursting(start);
        claims.receive(arrival_at(0.2, silent + TICK * 2));
        claims.receive(arrival_at(0.3, silent + TICK));
        update(&mut claims, silent + TICK * 2, true);
        let driven = sent(&mut claims, silent + TICK * 2);
        assert_eq!(driven.len(), 1);
        assert_eq!(driven[0].pose, pose(0.2));
    }

    /// xr_commander's test_grip_world.py:892, "under an open lease alone": a
    /// hand that drove alone under another client's open lease and comes
    /// back during its burst does not drive again; its claim ends with the
    /// burst, and its next target starts a claim that waits for the leases.
    #[test]
    fn a_target_during_the_burst_drives_nothing_where_a_claim_joins_only_by_calls() {
        let start = Instant::now();
        let (mut claims, silent) = bursting(start);
        let mut now = silent;
        while claims.holds(&(ALPHA.to_owned(), Hand::Left)) {
            now += TICK;
            claims.receive(arrival_at(0.2, now));
            claims.update(now, |_, _| true, |_, _| false, |_| listed());
            for setpoints in sent(&mut claims, now) {
                assert_eq!(setpoints, burst(), "the burst alone at {now:?}");
            }
            claims.prune(now);
        }
        claims.receive(arrival_at(0.2, now + TICK));
        assert_eq!(left(&claims), Some(&PENDING));
        assert_eq!(claims.wanted(), [(ALPHA.to_owned(), Want::Drive)].into());
    }

    #[test]
    fn a_hand_joins_at_once_beside_another_hand_that_drives_the_robot_now() {
        let start = Instant::now();
        // The leases let a claim join at once only beside a drive, as under
        // another client's open lease.
        let beside_only = |_: &str, beside: bool| beside;
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.admit(ALPHA);
        update_joining(&mut claims, start, beside_only);
        claims.receive(arrival(start + TICK));
        claims.receive(right(start + TICK));
        update_joining(&mut claims, start + TICK, beside_only);
        assert_eq!(claims.claim(ALPHA, Hand::Right), Some(&DRIVING));

        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.admit(ALPHA);
        update_joining(&mut claims, start, beside_only);
        let silent = start + TARGET_WINDOW + TICK;
        claims.receive(right(silent));
        update_joining(&mut claims, silent, beside_only);
        assert_eq!(
            claims.claim(ALPHA, Hand::Right),
            Some(&PENDING),
            "nothing drives alpha beside it"
        );
    }

    #[test]
    fn a_pending_claim_whose_hand_fell_silent_before_the_grant_ends_with_no_burst() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        let silent = start + TARGET_WINDOW + TICK;
        claims.update(silent, |_, _| true, |_, _| true, |_| listed());
        assert_eq!(sent(&mut claims, silent), [], "a hand that never drove");
        claims.prune(silent);
        assert_eq!(left(&claims), None);
        assert_eq!(claims.wanted(), BTreeMap::new());
    }

    #[test]
    fn a_refused_claim_sends_nothing_and_takes_no_target_until_the_hand_falls_silent() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.refuse(ALPHA, "stop failed: the arm is busy", &listed());
        assert_eq!(claims.wanted(), BTreeMap::new());
        let streaming = start + TARGET_WINDOW;
        claims.receive(arrival(streaming));
        update(&mut claims, streaming + TICK, true);
        assert!(matches!(left(&claims), Some(Claim::StoodDown { .. })));
        assert_eq!(
            sent(&mut claims, streaming + TICK),
            [],
            "a refused hand never drove"
        );
        let silent = streaming + TARGET_WINDOW + TICK;
        update(&mut claims, silent, true);
        assert_eq!(
            left(&claims),
            None,
            "the claim ends once the hand falls silent"
        );
        claims.receive(arrival(silent));
        update(&mut claims, silent, false);
        assert_eq!(
            left(&claims),
            Some(&PENDING),
            "the next target claims again"
        );
    }

    #[test]
    fn a_driving_claim_let_go_bursts_and_stands_down_and_a_pending_one_sends_nothing() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        update(&mut claims, start, true);
        claims.receive(right(start));
        claims.let_go(ALPHA, "the stack is halted", &listed());
        assert_eq!(
            sent(&mut claims, start + TICK),
            [burst()],
            "the left hand drove and bursts; the right never drove"
        );
        assert!(matches!(left(&claims), Some(Claim::StoodDown { .. })));
        assert_eq!(claims.wanted(), BTreeMap::new());
    }

    #[test]
    fn a_claim_let_go_during_its_burst_counts_the_targets_that_returned() {
        let start = Instant::now();
        let (mut claims, silent) = bursting(start);
        claims.receive(arrival_at(0.2, silent + TICK));
        claims.let_go(ALPHA, "the stack is halted", &listed());
        let Some(Claim::StoodDown { last_target, .. }) = left(&claims) else {
            panic!("the claim stood down: {:?}", left(&claims));
        };
        assert_eq!(*last_target, Some(silent + TICK));
    }

    #[test]
    fn a_claim_whose_arm_pair_left_the_slots_stands_down() {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(arrival(start));
        claims.update(start, |_, _| false, |_, _| true, |_| listed());
        let Some(Claim::StoodDown {
            cause: Some((why, _)),
            ..
        }) = left(&claims)
        else {
            panic!("the claim stood down: {:?}", left(&claims));
        };
        assert_eq!(why, PAIR_LEFT);
        assert_eq!(claims.wanted(), BTreeMap::new());
    }

    #[test]
    fn a_stood_down_claim_says_to_take_its_hand_out_of_view_after_its_cause_until_the_fleet_says_otherwise()
     {
        let start = Instant::now();
        let mut claims = Claims::default();
        claims.receive(right(start));
        claims.receive(arrival(start));
        claims.refuse(ALPHA, "the daemon did not answer", &listed());
        let streaming = start + TICK;
        claims.receive(arrival(streaming));
        claims.receive(right(streaming));
        claims.update(streaming, |_, _| true, |_, _| true, |_| listed());
        assert_eq!(
            claims.reason(ALPHA).as_deref(),
            Some("the daemon did not answer; take the left hand out of view, then bring it back"),
            "the left hand's first"
        );
        let lost = |_: &str| RobotView::Down(Down::DaemonLost);
        claims.update(streaming, |_, _| true, |_, _| true, lost);
        claims.update(streaming, |_, _| true, |_, _| true, |_| listed());
        assert_eq!(
            claims.reason(ALPHA).as_deref(),
            Some("take the left hand out of view, then bring it back"),
            "the fleet said otherwise in between"
        );
        assert_eq!(claims.reason("bravo"), None);
    }
}
