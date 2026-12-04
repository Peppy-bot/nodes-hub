//! base_state's rest: the base rests while its motion sensing is not silent and
//! each axis of the velocity of every base_states whose timestamp lies within
//! [`REST_WINDOW_NS`] of the newest lies within that axis's rest bound as
//! describe_base answers it ([`RestBounds`](crate::config::RestBounds)):
//! linear_limits' rest_velocity along x, 0 along y, and angular_limits'
//! rest_rate for the turn, the bound included. The window holds the base_states
//! of one odometry epoch, in the order of their timestamps; the control loop
//! judges the silence. [`Stillness`] reads the rest beside base_state's
//! limiter: what it commands and what it executes.

use std::collections::VecDeque;

use control_core::twist::PlanarTwist;

/// How far back from the newest base_states the rest looks (ns): base_state's
/// 0.2 s.
const REST_WINDOW_NS: i64 = 200_000_000;

/// The velocities along x and y and the turn rate (m/s, m/s, rad/s) of the
/// base_states within [`REST_WINDOW_NS`] of the newest, by timestamp (ns).
#[derive(Debug, Default)]
pub struct RestWindow {
    velocities: VecDeque<(i64, [f64; 3])>,
}

impl RestWindow {
    /// A base_states at `timestamp_ns`, no earlier than the newest, with
    /// `velocity` along x and y and its turn rate.
    pub fn note(&mut self, timestamp_ns: i64, velocity: [f64; 3]) {
        self.velocities.push_back((timestamp_ns, velocity));
        let oldest_kept_ns = timestamp_ns - REST_WINDOW_NS;
        while self
            .velocities
            .front()
            .is_some_and(|(stamp_ns, _)| *stamp_ns < oldest_kept_ns)
        {
            self.velocities.pop_front();
        }
    }

    /// Whether every velocity of the window lies within `bounds` on each
    /// axis, x, y and yaw; false for an empty window.
    pub fn rests(&self, bounds: [f64; 3]) -> bool {
        !self.velocities.is_empty()
            && self.velocities.iter().all(|(_, velocity)| {
                velocity
                    .iter()
                    .zip(bounds)
                    .all(|(value, bound)| value.abs() <= bound)
            })
    }

    /// Forget every base_states: the odometry started over.
    pub fn clear(&mut self) {
        self.velocities.clear();
    }
}

/// How the base stands at a step of the control loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stillness {
    /// base_state's rest does not hold, silent wheels included.
    Moving,
    /// base_state's rest holds while base_state's limiter has executed a
    /// velocity other than 0 through the whole of [`REST_WINDOW_NS`]: the
    /// command does not move the base, as when an obstacle holds it.
    Held,
    /// base_state's rest holds while the limiter commands a velocity it has
    /// not executed through the whole of [`REST_WINDOW_NS`]: a command within
    /// the deadband, coming down to 0 at the end of a leg or ramping up at the
    /// start of one, or one past the deadband for less than the window, at
    /// the start of a leg.
    BetweenLegs,
    /// base_state's rest holds and the limiter commands 0.
    AtRest,
}

impl Stillness {
    /// The stillness of a base whose rest holds when `rests`, the limiter
    /// commanding `command` and having executed a velocity other than 0, its
    /// command past the deadband, for `executing_ns` without a break (`None`
    /// while it executes 0).
    pub fn of(rests: bool, command: PlanarTwist, executing_ns: Option<i64>) -> Self {
        if !rests {
            return Self::Moving;
        }
        if command == PlanarTwist::ZERO {
            return Self::AtRest;
        }
        if executing_ns.is_some_and(|ns| ns >= REST_WINDOW_NS) {
            return Self::Held;
        }
        Self::BetweenLegs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// x and y take 0.002 m/s and the turn 0.004 rad/s.
    const REST: [f64; 3] = [0.002, 0.002, 0.004];

    /// `ms` milliseconds, in nanoseconds.
    fn ms(ms: i64) -> i64 {
        ms * 1_000_000
    }

    #[test]
    fn an_empty_window_does_not_rest() {
        assert!(!RestWindow::default().rests(REST));
    }

    #[test]
    fn a_velocity_on_the_bound_rests_and_one_past_it_moves() {
        let mut window = RestWindow::default();
        window.note(ms(0), [-0.002, 0.0, 0.004]);
        assert!(window.rests(REST));
        window.note(ms(10), [0.0, 0.0, -0.0041]);
        assert!(!window.rests(REST));
    }

    #[test]
    fn a_motion_counts_until_its_timestamp_leaves_the_window() {
        let mut window = RestWindow::default();
        window.note(ms(0), [0.3, 0.0, 0.0]);
        window.note(ms(100), [0.0, 0.0, 0.0]);
        window.note(ms(200), [0.0, 0.0, 0.0]);
        assert!(!window.rests(REST), "0 ms lies within 0.2 s of 200 ms");
        window.note(ms(201), [0.0, 0.0, 0.0]);
        assert!(window.rests(REST));
    }

    #[test]
    fn a_cleared_window_does_not_rest() {
        let mut window = RestWindow::default();
        window.note(ms(0), [0.0; 3]);
        window.clear();
        assert!(!window.rests(REST));
    }

    #[test]
    fn a_resting_base_is_held_once_the_limiter_has_driven_it_through_the_rest_window() {
        let zero = PlanarTwist::ZERO;
        let driving = PlanarTwist::new(0.05, 0.0, 0.0).expect("a finite twist");
        let window = Some(REST_WINDOW_NS);
        assert_eq!(Stillness::of(false, driving, window), Stillness::Moving);
        assert_eq!(Stillness::of(false, zero, None), Stillness::Moving);
        assert_eq!(Stillness::of(true, driving, window), Stillness::Held);
        assert_eq!(
            Stillness::of(true, driving, Some(REST_WINDOW_NS - 1)),
            Stillness::BetweenLegs
        );
        assert_eq!(Stillness::of(true, driving, None), Stillness::BetweenLegs);
        assert_eq!(Stillness::of(true, zero, None), Stillness::AtRest);
    }
}
