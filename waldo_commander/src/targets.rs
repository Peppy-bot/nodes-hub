//! hand_targets' targets as the drain takes them: each message parsed into
//! the robot it names, the hand and the target, or refused with the reason.
//! A refused message counts as no target, as pose_link counts a setpoint it
//! cannot place (pairings-hub robot/pose_link.json5:9).

use std::time::Instant;

use control_core::geometry::{self, GeometryError};

use crate::robots::Hand;

/// A gripper's opening: 0 closed, 1 open.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opening(f64);

impl Opening {
    /// The opening `fraction` gives, refused outside 0 to 1.
    pub fn parse(fraction: f64) -> Result<Self, Refusal> {
        match (0.0..=1.0).contains(&fraction) {
            true => Ok(Self(fraction)),
            false => Err(Refusal::OpeningOutOfRange(fraction)),
        }
    }

    /// The opening as gripper_link's fraction.
    pub fn fraction(self) -> f64 {
        self.0
    }
}

/// What the surface asks of one hand's robot: the pose of the arm's grasp
/// point in the robot frame as it stands, and the gripper's opening.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub pose: geometry::Pose,
    pub opening: Opening,
}

/// One target as it arrived: the robot it names, its hand, the target, and
/// when it arrived on the monotonic clock.
#[derive(Clone, Debug, PartialEq)]
pub struct Arrival {
    pub robot: String,
    pub hand: Hand,
    pub target: Target,
    pub at: Instant,
}

/// Why a message is no target.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum Refusal {
    #[error("the hand `{0}` is neither `left` nor `right`")]
    UnknownHand(String),
    #[error("the pose is none: {0}")]
    NotAPose(GeometryError),
    #[error("the opening {0} lies outside 0 to 1")]
    OpeningOutOfRange(f64),
}

/// The fields of one hand_targets message.
pub struct Fields {
    pub robot: String,
    pub hand: String,
    pub position: [f64; 3],
    pub orientation: [f64; 4],
    pub opening: f64,
}

/// Parses `fields`, arrived at `at`, into an arrival: the hand by its name,
/// the pose with its orientation normalized as control_core's geometry takes
/// a pose, and the opening within 0 to 1.
pub fn parse(fields: Fields, at: Instant) -> Result<Arrival, Refusal> {
    let Fields {
        robot,
        hand,
        position,
        orientation,
        opening,
    } = fields;
    let hand = Hand::parse(&hand).ok_or(Refusal::UnknownHand(hand))?;
    let pose = geometry::Pose::parse(position, orientation).map_err(Refusal::NotAPose)?;
    let opening = Opening::parse(opening)?;
    Ok(Arrival {
        robot,
        hand,
        target: Target { pose, opening },
        at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields() -> Fields {
        Fields {
            robot: "alpha".into(),
            hand: "left".into(),
            position: [0.3, 0.1, 0.2],
            orientation: [0.0, 0.0, 0.0, 1.004],
            opening: 0.5,
        }
    }

    #[test]
    fn a_target_names_its_robot_and_hand_and_carries_a_unit_orientation() {
        let at = Instant::now();
        let arrival = parse(fields(), at).unwrap();
        assert_eq!(arrival.robot, "alpha");
        assert_eq!(arrival.hand, Hand::Left);
        let pose = arrival.target.pose;
        assert_eq!(pose.position().position(), [0.3, 0.1, 0.2]);
        assert_eq!(pose.orientation().to_xyzw(), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(arrival.target.opening.fraction(), 0.5);
        assert_eq!(arrival.at, at);
    }

    #[test]
    fn a_hand_that_is_neither_left_nor_right_is_refused() {
        let refused = parse(
            Fields {
                hand: "Left".into(),
                ..fields()
            },
            Instant::now(),
        );
        assert_eq!(refused, Err(Refusal::UnknownHand("Left".into())));
    }

    #[test]
    fn a_pose_that_is_none_is_refused() {
        let not_finite = Fields {
            position: [f64::NAN, 0.0, 0.0],
            ..fields()
        };
        assert!(matches!(
            parse(not_finite, Instant::now()),
            Err(Refusal::NotAPose(_))
        ));
        let far_from_unit = Fields {
            orientation: [0.0, 0.0, 0.0, 2.0],
            ..fields()
        };
        assert!(matches!(
            parse(far_from_unit, Instant::now()),
            Err(Refusal::NotAPose(_))
        ));
    }

    #[test]
    fn an_opening_outside_0_to_1_is_refused_and_its_ends_are_taken() {
        for opening in [0.0, 1.0] {
            assert!(
                parse(
                    Fields {
                        opening,
                        ..fields()
                    },
                    Instant::now()
                )
                .is_ok()
            );
        }
        for opening in [-0.01, 1.01] {
            assert_eq!(
                parse(
                    Fields {
                        opening,
                        ..fields()
                    },
                    Instant::now()
                ),
                Err(Refusal::OpeningOutOfRange(opening))
            );
        }
        assert!(matches!(
            parse(
                Fields {
                    opening: f64::NAN,
                    ..fields()
                },
                Instant::now()
            ),
            Err(Refusal::OpeningOutOfRange(_))
        ));
    }
}
