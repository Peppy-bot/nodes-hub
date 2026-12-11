//! The limits of a base's motion that a deflection scales to: the velocity
//! range of each axis, as drive_link's drive_states gives it, the axes the
//! base drives, and the velocity a deflection asks for within them. The
//! other limits a drive_states gives are its follower's to keep.

use control_core::deflection::Deflection;
use control_core::twist::PlanarTwist;
use peppygen::paired_topics::base::drive_states::{MessageAngularLimits, MessageLinearLimits};

/// One axis of a base's motion, as drivable_robots names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
    Turn,
}

impl Axis {
    /// Every axis, in drivable_robots' order.
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Turn];

    /// The name drivable_robots gives the axis.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Turn => "turn",
        }
    }
}

/// The velocities one axis takes, from its most negative to its most
/// positive: finite, the range holding 0.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Range {
    min: f64,
    max: f64,
}

impl Range {
    /// The range from `min` to `max` that drive_states gives for `name`.
    fn parse(name: &str, min: f64, max: f64) -> Result<Self, String> {
        if min.is_finite() && max.is_finite() && min <= 0.0 && max >= 0.0 {
            return Ok(Self { min, max });
        }
        Err(format!(
            "{name} runs from {min} to {max}: give a finite range that holds 0, its minimum at \
             most 0 and its maximum at least 0"
        ))
    }

    /// `fraction` of the limit in its direction: of the most positive
    /// velocity for a fraction of 0 or above, of the most negative below.
    fn scaled(self, fraction: f64) -> f64 {
        if fraction >= 0.0 {
            fraction * self.max
        } else {
            -fraction * self.min
        }
    }
}

/// The velocity ranges of a base's three axes: x and y of its linear
/// velocity and its turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseLimits {
    x: Range,
    y: Range,
    turn: Range,
}

impl BaseLimits {
    /// The velocity ranges of the limits a drive_states gives, `linear` and
    /// `angular`.
    pub fn parse(
        linear: &MessageLinearLimits,
        angular: &MessageAngularLimits,
    ) -> Result<Self, String> {
        let along = |index: usize, name: &str| {
            Range::parse(
                &format!("linear_limits along {name}"),
                linear.min_velocity[index],
                linear.max_velocity[index],
            )
        };
        Ok(Self {
            x: along(0, "x")?,
            y: along(1, "y")?,
            turn: Range::parse("angular_limits", angular.min_rate, angular.max_rate)?,
        })
    }

    /// The axes the base drives, in drivable_robots' order: each whose range
    /// is not 0 to 0.
    pub fn axes(&self) -> Vec<Axis> {
        Axis::ALL
            .into_iter()
            .filter(|axis| self.range(*axis) != Range { min: 0.0, max: 0.0 })
            .collect()
    }

    /// The range of `axis`.
    fn range(&self, axis: Axis) -> Range {
        match axis {
            Axis::X => self.x,
            Axis::Y => self.y,
            Axis::Turn => self.turn,
        }
    }

    /// The velocity `deflection` asks for: on each axis that fraction of the
    /// limit in its direction, `max_velocity` or `min_velocity` along x and
    /// along y and `max_rate` or `min_rate` for the turn.
    pub fn setpoint(&self, deflection: Deflection) -> PlanarTwist {
        PlanarTwist::new(
            self.x.scaled(deflection.x()),
            self.y.scaled(deflection.y()),
            self.turn.scaled(deflection.turn()),
        )
        .expect("a fraction from -1 to 1 of a finite limit is finite")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stick::testing::{Reported, differential, holonomic, limits};

    fn parsed((linear, angular): &Reported) -> BaseLimits {
        BaseLimits::parse(linear, angular).unwrap()
    }

    fn deflected(x: f64, y: f64, turn: f64) -> Deflection {
        Deflection::parse(x, y, turn).unwrap()
    }

    #[test]
    fn a_full_deflection_gives_the_limit_in_its_direction() {
        let base = parsed(&holonomic());
        assert_eq!(
            base.setpoint(deflected(1.0, 1.0, 1.0)).axes(),
            [0.5, 0.4, 1.0]
        );
        assert_eq!(
            base.setpoint(deflected(-1.0, -1.0, -1.0)).axes(),
            [-0.2, -0.3, -0.8]
        );
        assert_eq!(base.setpoint(deflected(0.0, 0.0, 0.0)), PlanarTwist::ZERO);
    }

    #[test]
    fn a_partial_deflection_gives_that_fraction_of_its_directions_limit() {
        let base = parsed(&holonomic());
        assert_eq!(
            base.setpoint(deflected(0.5, 0.0, 0.0)).axes(),
            [0.25, 0.0, 0.0]
        );
        assert_eq!(
            base.setpoint(deflected(-0.5, 0.0, 0.0)).axes(),
            [-0.1, 0.0, 0.0]
        );
        assert_eq!(
            base.setpoint(deflected(0.0, -0.25, 0.75)).axes(),
            [0.0, -0.075, 0.75]
        );
    }

    #[test]
    fn a_base_without_sideways_gives_no_y_whatever_the_deflection() {
        let base = parsed(&differential());
        assert_eq!(base.axes(), [Axis::X, Axis::Turn]);
        assert_eq!(parsed(&holonomic()).axes(), Axis::ALL);
        assert_eq!(
            parsed(&limits([0.0, 0.0], [0.0, 0.0], [-1.0, 1.0])).axes(),
            [Axis::Turn],
            "a base that turns alone"
        );
        assert_eq!(Axis::ALL.map(Axis::as_str), ["x", "y", "turn"]);
        assert_eq!(base.setpoint(deflected(0.0, 1.0, 0.0)), PlanarTwist::ZERO);
        assert_eq!(
            base.setpoint(deflected(0.2, -1.0, 0.0)).axes(),
            [0.1, 0.0, 0.0]
        );
    }

    #[test]
    fn every_setpoint_lies_within_the_limits() {
        let base = parsed(&holonomic());
        let fractions = [-1.0, -0.7, -0.05, 0.0, 0.3, 1.0];
        for x in fractions {
            for y in fractions {
                for turn in fractions {
                    let [vx, vy, wz] = base.setpoint(deflected(x, y, turn)).axes();
                    assert!((-0.2..=0.5).contains(&vx), "{x}: {vx}");
                    assert!((-0.3..=0.4).contains(&vy), "{y}: {vy}");
                    assert!((-0.8..=1.0).contains(&wz), "{turn}: {wz}");
                }
            }
        }
    }

    #[test]
    fn a_range_that_does_not_hold_zero_is_refused_and_the_other_limits_are_not_judged() {
        let (linear, angular) = limits([0.1, 0.5], [0.0, 0.0], [-1.0, 1.0]);
        assert_eq!(
            BaseLimits::parse(&linear, &angular).unwrap_err(),
            "linear_limits along x runs from 0.1 to 0.5: give a finite range that holds 0, its \
             minimum at most 0 and its maximum at least 0"
        );
        let (linear, angular) = limits([-0.2, 0.5], [0.0, -0.1], [-1.0, 1.0]);
        let refused = BaseLimits::parse(&linear, &angular).unwrap_err();
        assert!(
            refused.starts_with("linear_limits along y runs from 0 to -0.1"),
            "{refused}"
        );
        let (linear, angular) = limits([-0.2, 0.5], [0.0, 0.0], [-1.0, f64::INFINITY]);
        let refused = BaseLimits::parse(&linear, &angular).unwrap_err();
        assert!(
            refused.starts_with("angular_limits runs from -1 to inf"),
            "{refused}"
        );
        // An acceleration below 0 is the follower's to refuse: the ranges
        // are read.
        let (mut linear, mut angular) = limits([-0.2, 0.5], [0.0, 0.0], [-1.0, 1.0]);
        angular.max_acceleration = -1.0;
        linear.deadband = [f64::NAN, -3.0];
        assert!(BaseLimits::parse(&linear, &angular).is_ok());
    }
}
