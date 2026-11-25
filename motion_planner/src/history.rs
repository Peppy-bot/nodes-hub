//! The robot's measured positions as the planner keeps them: each arm's joints and each
//! gripper's opening at one instant, as limb_states gives them, the lift's position, as
//! lift_states gives it, on a robot whose arms ride a lift, and the history of them that
//! the map reads at a depth frame's stamp, which may lie some tens of milliseconds before
//! the frame arrives.

use std::time::{Duration, SystemTime};

use motion_planning_core::JointHistory;

use robot_description::PerArm;

/// Each of `K` arms' joint positions at one instant.
pub type ArmJoints<const N: usize, const K: usize> = PerArm<[f64; N], K>;

/// Each arm's joint positions and each gripper's opening at one instant, and the lift's
/// position (m) on a robot whose arms ride a lift, none on a robot whose arms ride none.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured<const N: usize, const K: usize> {
    pub arms: ArmJoints<N, K>,
    pub openings: PerArm<f64, K>,
    pub lift: Option<f64>,
}

/// A stream of the measurements the history keeps, by the topic that carries it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// Each arm's joints and each gripper's opening, from limb_states.
    Limbs,
    /// The lift's position, from lift_states.
    Lift,
}

impl Stream {
    /// The topic that carries the stream.
    pub fn topic(self) -> &'static str {
        match self {
            Self::Limbs => "limb_states",
            Self::Lift => "lift_states",
        }
    }
}

/// The stream whose newest measurement is the oldest of the history's, with that
/// measurement's instant, none before the stream's first: every stream holds measurements
/// up to that instant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lagging {
    pub stream: Stream,
    pub newest: Option<SystemTime>,
}

/// The measurements of a robot of `K` arms over the history's span: each arm's joints and
/// each gripper's opening, pushed together at each stamp of limb_states, and the lift's
/// position at each stamp of lift_states on a robot whose arms ride a lift.
pub struct History<const N: usize, const K: usize> {
    arms: PerArm<JointHistory<N>, K>,
    openings: PerArm<JointHistory<1>, K>,
    /// The lift's positions, on a robot whose arms ride a lift.
    lift: Option<JointHistory<1>>,
}

impl<const N: usize, const K: usize> History<N, K> {
    /// A history that keeps the measurements of the last `span`, the lift's among them when
    /// `lifted`, on a robot whose arms ride a lift.
    pub fn new(span: Duration, lifted: bool) -> Self {
        Self {
            arms: PerArm::from_fn(|_| JointHistory::new(span)),
            openings: PerArm::from_fn(|_| JointHistory::new(span)),
            lift: lifted.then(|| JointHistory::new(span)),
        }
    }

    /// Adds each arm's joints, `arms`, and each gripper's opening, `openings`, measured at
    /// `at`, as [`JointHistory::push`] adds one.
    pub fn push_limbs(
        &mut self,
        at: SystemTime,
        arms: &ArmJoints<N, K>,
        openings: &PerArm<f64, K>,
    ) {
        for arm in PerArm::<(), K>::ids() {
            self.arms[arm].push(at, arms[arm]);
            self.openings[arm].push(at, [openings[arm]]);
        }
    }

    /// Adds the lift's position measured at `at`, as [`JointHistory::push`] adds one.
    ///
    /// # Panics
    ///
    /// On a history of a robot whose arms ride no lift: the node follows lift_states on a
    /// robot whose arms ride one alone.
    pub fn push_lift(&mut self, at: SystemTime, position: f64) {
        self.lift
            .as_mut()
            .expect("the history of a robot whose arms ride a lift")
            .push(at, [position]);
    }

    /// The newest measurement of every stream; the stream that has measured nothing yet
    /// otherwise.
    pub fn latest(&self) -> Result<Measured<N, K>, Stream> {
        let arms = PerArm::from_fn(|arm| self.arms[arm].latest().copied()).transpose();
        let openings = PerArm::from_fn(|arm| self.openings[arm].latest().map(|[opening]| *opening))
            .transpose();
        let (Some(arms), Some(openings)) = (arms, openings) else {
            return Err(Stream::Limbs);
        };
        let lift = self
            .lift
            .as_ref()
            .map(|lift| {
                lift.latest()
                    .map(|[position]| *position)
                    .ok_or(Stream::Lift)
            })
            .transpose()?;
        Ok(Measured {
            arms,
            openings,
            lift,
        })
    }

    /// The instant the newest measurement of `stream` was taken at.
    pub fn newest_of(&self, stream: Stream) -> Option<SystemTime> {
        match stream {
            Stream::Limbs => self.arms.iter().next().and_then(JointHistory::latest_at),
            Stream::Lift => self.lift.as_ref().and_then(JointHistory::latest_at),
        }
    }

    /// The instant the newest measurement of any stream was taken at.
    pub fn latest_at(&self) -> Option<SystemTime> {
        self.streams()
            .filter_map(|stream| self.newest_of(stream))
            .max()
    }

    /// The stream whose newest measurement lags the others': the first that has measured
    /// nothing yet, or else the one whose newest measurement is the oldest.
    pub fn lagging(&self) -> Lagging {
        self.streams()
            .map(|stream| Lagging {
                stream,
                newest: self.newest_of(stream),
            })
            .min_by_key(|lagging| lagging.newest)
            .expect("a history keeps the limbs' stream")
    }

    /// The measurement at `at`, each stream's interpolated between its measurements around
    /// it; `None` when `at` lies outside a stream's history.
    pub fn at(&self, at: SystemTime) -> Option<Measured<N, K>> {
        Some(Measured {
            arms: PerArm::from_fn(|arm| self.arms[arm].at(at)).transpose()?,
            openings: PerArm::from_fn(|arm| self.openings[arm].at(at).map(|[opening]| opening))
                .transpose()?,
            lift: match &self.lift {
                None => None,
                Some(lift) => Some(lift.at(at).map(|[position]| position)?),
            },
        })
    }

    /// The streams the history keeps: the limbs', then the lift's on a robot whose arms ride
    /// a lift.
    fn streams(&self) -> impl Iterator<Item = Stream> {
        std::iter::once(Stream::Limbs).chain(self.lift.is_some().then_some(Stream::Lift))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn measured(base: f64, opening: f64) -> Measured<2, 2> {
        Measured {
            arms: PerArm::new([[base, base + 1.0], [base + 2.0, base + 3.0]]),
            openings: PerArm::new([opening, 1.0 - opening]),
            lift: None,
        }
    }

    fn after(ms: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_millis(ms)
    }

    /// `history` with the limbs of `measured` pushed at `at`.
    fn push(history: &mut History<2, 2>, at: SystemTime, measured: &Measured<2, 2>) {
        history.push_limbs(at, &measured.arms, &measured.openings);
    }

    // Each value keeps its place through the history: the arms' joints and the grippers'
    // openings, the newest measurement as it was pushed.
    #[test]
    fn a_measurement_comes_back_from_the_history() {
        let mut history = History::new(Duration::from_secs(1), false);
        assert_eq!(history.latest(), Err(Stream::Limbs));
        assert_eq!(history.latest_at(), None);
        push(&mut history, after(10), &measured(0.0, 0.25));
        push(&mut history, after(20), &measured(10.0, 0.75));
        assert_eq!(history.latest(), Ok(measured(10.0, 0.75)));
        assert_eq!(history.latest_at(), Some(after(20)));
        assert_eq!(
            history.lagging(),
            Lagging {
                stream: Stream::Limbs,
                newest: Some(after(20)),
            }
        );
    }

    // A stamp between two measurements reads each value interpolated between them.
    #[test]
    fn a_stamp_between_measurements_reads_between_them() {
        let mut history = History::new(Duration::from_secs(1), false);
        push(&mut history, after(10), &measured(0.0, 0.25));
        push(&mut history, after(20), &measured(10.0, 0.75));
        assert_eq!(history.at(after(15)), Some(measured(5.0, 0.5)));
        assert_eq!(history.at(after(5)), None);
    }

    // On a robot whose arms ride a lift, a measurement holds once both streams have measured:
    // the lift's stream is the one that has measured nothing while the limbs alone have, and
    // the newest measurement then holds the lift's newest position.
    #[test]
    fn a_lifted_robots_measurement_waits_for_the_lift() {
        let mut history = History::new(Duration::from_secs(1), true);
        assert_eq!(history.latest(), Err(Stream::Limbs));
        push(&mut history, after(10), &measured(0.0, 0.25));
        assert_eq!(history.latest(), Err(Stream::Lift));
        assert_eq!(
            history.lagging(),
            Lagging {
                stream: Stream::Lift,
                newest: None,
            }
        );
        history.push_lift(after(10), 0.2);
        history.push_lift(after(20), 0.3);
        assert_eq!(
            history.latest(),
            Ok(Measured {
                lift: Some(0.3),
                ..measured(0.0, 0.25)
            })
        );
    }

    // Every stream holds measurements up to the lagging stream's newest instant, and the
    // newest of all is the latest: with the limbs measured to 30 ms and the lift to 20 ms, the
    // lift lags at 20 ms and the latest is 30 ms. A stamp the lift's history does not reach
    // reads nothing, and one both reach reads the lift interpolated.
    #[test]
    fn the_lagging_stream_names_the_instant_every_stream_reaches() {
        let mut history = History::new(Duration::from_secs(1), true);
        push(&mut history, after(10), &measured(0.0, 0.25));
        push(&mut history, after(30), &measured(20.0, 0.25));
        history.push_lift(after(10), 0.25);
        history.push_lift(after(20), 0.5);
        assert_eq!(
            history.lagging(),
            Lagging {
                stream: Stream::Lift,
                newest: Some(after(20)),
            }
        );
        assert_eq!(history.latest_at(), Some(after(30)));
        assert_eq!(history.at(after(25)), None);
        assert_eq!(
            history.at(after(15)),
            Some(Measured {
                lift: Some(0.375),
                ..measured(5.0, 0.25)
            })
        );
    }
}
