//! What waldo_commander streams for one hand of one robot, at each tick of
//! the node: the newest target the operator's surface gave, while the
//! surface streams it, as the pose on the hand's pose_link pair and the
//! opening on its gripper_link pair; and, once the surface falls silent, the
//! release burst: the arm's measured pose, latched then and streamed for a
//! moment, so the arm stays where the hand left it.

use std::time::{Duration, Instant};

use control_core::geometry::Pose;
use control_core::release_burst::ReleaseBurst;
use control_core::stream_window::StreamWindow;

use crate::targets::{Opening, Target};

/// How long a hand's newest target keeps it driving: ten ticks of a surface
/// that sends a target at each of its 100 Hz ticks while the hand drives.
pub const TARGET_WINDOW: Duration = Duration::from_millis(100);

/// What a tick sends for one hand: the pose on its arm's pair, and the
/// opening on its gripper's pair while the hand drives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setpoints {
    pub pose: Pose,
    pub opening: Option<Opening>,
}

/// The release burst: the latched pose, sent as control_core's burst rule
/// says, on the monotonic clock, as xr_commander's runs on its own
/// (publish.py:395, base.py:430; bus.py:14-16).
#[derive(Clone, Copy, Debug)]
struct Burst {
    pose: Pose,
    release: ReleaseBurst<Instant>,
}

/// One hand's stream toward one robot.
#[derive(Debug, Default)]
pub struct HandStream {
    /// The newest target the surface gave, and when it arrived.
    newest: Option<(Target, Instant)>,
    burst: Option<Burst>,
    /// Whether [`HandStream::let_go`] ended the drive: no target drives
    /// again.
    was_let_go: bool,
}

/// Whether a target that arrived at an instant still drives at another.
pub(crate) const TARGETS: StreamWindow<Duration> = StreamWindow::new(TARGET_WINDOW);

impl HandStream {
    /// Takes a target that arrived at `arrived`. A target that arrived
    /// before the newest one, or after a let-go, changes nothing. Ends a
    /// burst under way: the hand drives again.
    pub fn take(&mut self, target: Target, arrived: Instant) {
        if self.was_let_go || self.newest.is_some_and(|(_, newest)| arrived < newest) {
            return;
        }
        self.newest = Some((target, arrived));
        self.burst = None;
    }

    /// Whether the hand drives at `now`: no let-go ended the drive, and its
    /// newest target arrived within [`TARGET_WINDOW`].
    pub fn driving(&self, now: Instant) -> bool {
        !self.was_let_go && TARGETS.streams(self.newest.map(|(_, arrived)| arrived), now)
    }

    /// Ends the drive at once, as its target falling out of the window ends
    /// it: the next tick starts the burst of a hand that drove, and no later
    /// target drives.
    pub fn let_go(&mut self) {
        self.was_let_go = true;
    }

    /// When the newest target arrived, while the hand holds one.
    pub fn newest_arrival(&self) -> Option<Instant> {
        self.newest.map(|(_, arrived)| arrived)
    }

    /// Whether the release burst still streams.
    pub fn bursting(&self) -> bool {
        self.burst.is_some()
    }

    /// What the tick at `now` sends: the newest target while the hand
    /// drives; on the tick its target falls out of the window or after its
    /// let-go, the start of
    /// the burst of `measured`, the arm's newest measured pose, when the arm
    /// has one; the latched pose while the burst runs, its last on the tick
    /// whose send completes it ([`ReleaseBurst::after_send`]), and nothing
    /// from the tick its arm's pair has left the slots (`pair_present`
    /// false), as xr_commander's burst ends (publish.py:171-173); nothing
    /// else.
    pub fn tick(
        &mut self,
        now: Instant,
        measured: Option<Pose>,
        pair_present: bool,
    ) -> Option<Setpoints> {
        if self.driving(now) {
            let (target, _) = self.newest?;
            return Some(Setpoints {
                pose: target.pose,
                opening: Some(target.opening),
            });
        }
        if self.newest.take().is_some() {
            self.burst = measured.map(|pose| Burst {
                pose,
                release: ReleaseBurst::starting_at(now),
            });
        }
        let burst = self.burst.take().filter(|_| pair_present)?;
        self.burst = burst
            .release
            .after_send(now)
            .map(|release| Burst { release, ..burst });
        Some(Setpoints {
            pose: burst.pose,
            opening: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use control_core::release_burst::{BURST_NS, BURST_SETPOINTS};

    use super::*;

    const TICK: Duration = Duration::from_millis(10);

    fn pose(x: f64) -> Pose {
        Pose::parse([x, 0.0, 0.3], [0.0, 0.0, 0.0, 1.0]).expect("a pose")
    }

    fn opening(fraction: f64) -> Opening {
        Opening::parse(fraction).expect("an opening")
    }

    fn target(x: f64, fraction: f64) -> Target {
        Target {
            pose: pose(x),
            opening: opening(fraction),
        }
    }

    #[test]
    fn a_hand_sends_its_newest_target_through_the_window_and_bursts_past_it() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 1.0), start);
        let driving = hand.tick(start + TARGET_WINDOW, Some(pose(0.4)), true);
        assert_eq!(
            driving,
            Some(Setpoints {
                pose: pose(0.1),
                opening: Some(opening(1.0))
            })
        );
        let silent = start + TARGET_WINDOW + Duration::from_nanos(1);
        let burst = hand.tick(silent, Some(pose(0.4)), true);
        assert_eq!(
            burst,
            Some(Setpoints {
                pose: pose(0.4),
                opening: None
            }),
            "the burst streams the measured pose, not the stale target"
        );
        assert!(hand.bursting());
    }

    #[test]
    fn the_burst_runs_its_course_and_the_hand_falls_silent() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 0.0), start);
        let first = start + TARGET_WINDOW + TICK;
        let sends: Vec<_> = (0..)
            .map(|step| first + TICK * step)
            .take_while(|&now| {
                now <= first + Duration::from_nanos(BURST_NS.unsigned_abs()) + TICK * 2
            })
            .map(|now| hand.tick(now, Some(pose(0.4)), true))
            .collect();
        let sent = sends.iter().filter(|send| send.is_some()).count();
        assert!(sent >= BURST_SETPOINTS as usize);
        assert_eq!(sends.last(), Some(&None), "silent once the burst ran out");
        assert!(!hand.bursting());
    }

    #[test]
    fn a_hand_with_no_measured_pose_falls_silent_without_a_burst() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 1.0), start);
        assert_eq!(hand.tick(start + TARGET_WINDOW + TICK, None, true), None);
        assert!(!hand.bursting());
    }

    #[test]
    fn a_burst_ends_once_its_pair_leaves_the_slots() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 1.0), start);
        let silent = start + TARGET_WINDOW + TICK;
        assert!(hand.tick(silent, Some(pose(0.4)), true).is_some());
        assert_eq!(hand.tick(silent + TICK, Some(pose(0.4)), false), None);
        assert!(!hand.bursting());
    }

    #[test]
    fn a_target_during_the_burst_drives_again() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 1.0), start);
        let silent = start + TARGET_WINDOW + TICK;
        assert!(hand.tick(silent, Some(pose(0.4)), true).is_some());
        hand.take(target(0.2, 0.0), silent + TICK);
        assert!(!hand.bursting());
        assert_eq!(
            hand.tick(silent + TICK * 2, Some(pose(0.4)), true),
            Some(Setpoints {
                pose: pose(0.2),
                opening: Some(opening(0.0))
            })
        );
    }

    #[test]
    fn a_target_that_arrived_before_the_newest_changes_nothing() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.2, 1.0), start + TICK);
        hand.take(target(0.1, 0.0), start);
        assert_eq!(
            hand.tick(start + TICK, None, true),
            Some(Setpoints {
                pose: pose(0.2),
                opening: Some(opening(1.0))
            })
        );
    }

    #[test]
    fn a_let_go_bursts_at_the_next_tick_and_no_later_target_drives() {
        let start = Instant::now();
        let mut hand = HandStream::default();
        hand.take(target(0.1, 1.0), start);
        hand.let_go();
        assert!(!hand.driving(start));
        let burst = hand.tick(start + TICK, Some(pose(0.4)), true);
        assert_eq!(
            burst,
            Some(Setpoints {
                pose: pose(0.4),
                opening: None
            })
        );
        hand.take(target(0.2, 0.0), start + TICK * 2);
        assert!(hand.bursting(), "a target after the let-go ends no burst");
        assert!(!hand.driving(start + TICK * 2));
    }

    #[test]
    fn a_hand_that_never_drove_sends_nothing() {
        let mut hand = HandStream::default();
        assert_eq!(hand.tick(Instant::now(), Some(pose(0.4)), true), None);
    }
}
