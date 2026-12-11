//! The robots paired into waldo_commander's slots, each with the pair it
//! holds in each slot. A pair's robot is the copy its backbone runs in, or
//! the backbone's instance id for one launched outside any copy, as
//! xr_commander names it (robots.py:26-29); a producer bound to a contract
//! slot names its robot the same way. A robot joins the stack's fleet as a
//! copy ([`JOIN_COMMAND`]).

use peppygen::{PeerInfo, PeerMember};
use peppylib::messaging::BoundMember;

/// How the operator joins a robot the commander leads, as a copy the fleet
/// listing holds: an arm robot with robot_commander=none pairs its arms, and
/// a botshare base with navigator=none pairs its base, as xr_commander says
/// it (robots.py:20-28).
pub const JOIN_COMMAND: &str = "join an OpenArm or an SO-101 with robot_commander=none, or a botshare base with navigator=none, such as with peppy stack join openarm_sim:bravo --with robot_commander=none";

/// An operator's hand, as a target names it; the left orders first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Hand {
    Left,
    Right,
}

impl Hand {
    /// Both hands, left first.
    const BOTH: [Self; 2] = [Self::Left, Self::Right];

    /// Parses the lowercased hand name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "left" => Some(Self::Left),
            "right" => Some(Self::Right),
            _ => None,
        }
    }

    /// The lowercased hand name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }
}

/// One of the four slots: a hand's arm (pose_link) or its gripper
/// (gripper_link).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Arm(Hand),
    Gripper(Hand),
}

impl Slot {
    /// Every slot, in the manifest's order.
    pub const ALL: [Self; 4] = [
        Self::Arm(Hand::Left),
        Self::Arm(Hand::Right),
        Self::Gripper(Hand::Left),
        Self::Gripper(Hand::Right),
    ];
}

/// The robot of a pair: the copy its backbone runs in, else the backbone's
/// instance id.
pub fn robot_of(member: &PeerMember) -> String {
    robot_named(member.copy.as_deref(), &member.info.producer.instance_id)
}

/// The robot of a producer bound to a contract slot: the copy its instance
/// runs in, else its instance id.
pub fn robot_of_producer(member: &BoundMember) -> String {
    robot_named(
        member.copy.as_ref().map(|copy| copy.name.as_str()),
        &member.producer.instance_id,
    )
}

fn robot_named(copy: Option<&str>, instance: &str) -> String {
    copy.unwrap_or(instance).to_owned()
}

/// One robot paired into the slots: the pair it holds in each.
#[derive(Clone, Debug, PartialEq)]
pub struct PairedRobot {
    name: String,
    pairs: Vec<(Slot, PeerInfo)>,
}

impl PairedRobot {
    /// The robot's name, as a target names it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The pair the robot holds in `slot`, if it holds one.
    pub fn pair(&self, slot: Slot) -> Option<&PeerInfo> {
        self.pairs
            .iter()
            .find(|(held, _)| *held == slot)
            .map(|(_, peer)| peer)
    }

    /// The hands whose arm slot the robot holds a pair in, left first.
    pub fn hands(&self) -> Vec<Hand> {
        Hand::BOTH
            .into_iter()
            .filter(|hand| self.pair(Slot::Arm(*hand)).is_some())
            .collect()
    }
}

/// The robots of `pairs`, each a slot and a member of it, each robot with
/// the pairs it holds, in the order they first appear.
pub fn paired_robots(pairs: impl IntoIterator<Item = (Slot, PeerMember)>) -> Vec<PairedRobot> {
    pairs.into_iter().fold(
        Vec::new(),
        |mut robots: Vec<PairedRobot>, (slot, member)| {
            let name = robot_of(&member);
            match robots.iter_mut().find(|robot| robot.name == name) {
                Some(robot) => robot.pairs.push((slot, member.info)),
                None => robots.push(PairedRobot {
                    name,
                    pairs: vec![(slot, member.info)],
                }),
            }
            robots
        },
    )
}

#[cfg(test)]
mod tests {
    use peppygen::ProducerRef;

    use super::*;

    /// The member of `slot` that the backbone of `robot` holds, launched in
    /// the copy `robot` when `in_copy`, its link on the backbone's side
    /// named for the slot.
    fn member(robot: &str, slot: Slot, in_copy: bool) -> PeerMember {
        let link = match slot {
            Slot::Arm(hand) => format!("leader_{}_arm_pose", hand.as_str()),
            Slot::Gripper(hand) => format!("leader_{}_gripper", hand.as_str()),
        };
        PeerMember {
            info: PeerInfo {
                producer: ProducerRef::new("cn-1", format!("{robot}_backbone")),
                peer_link_id: link,
            },
            copy: in_copy.then(|| robot.to_owned()),
        }
    }

    #[test]
    fn each_robot_holds_the_pairs_of_its_copy() {
        let robots = paired_robots(
            Slot::ALL
                .into_iter()
                .map(|slot| (slot, member("bravo", slot, true)))
                .chain([(
                    Slot::Arm(Hand::Right),
                    member("alpha", Slot::Arm(Hand::Right), true),
                )]),
        );
        let names: Vec<&str> = robots.iter().map(PairedRobot::name).collect();
        assert_eq!(names, ["bravo", "alpha"]);
        let alpha = &robots[1];
        assert!(alpha.pair(Slot::Arm(Hand::Right)).is_some());
        assert!(alpha.pair(Slot::Arm(Hand::Left)).is_none());
        assert!(alpha.pair(Slot::Gripper(Hand::Right)).is_none());
        assert_eq!(alpha.hands(), [Hand::Right]);
        assert_eq!(robots[0].hands(), Hand::BOTH);
    }

    #[test]
    fn a_backbone_outside_any_copy_is_named_by_its_instance_id() {
        let robots = paired_robots([(
            Slot::Arm(Hand::Left),
            member("delta", Slot::Arm(Hand::Left), false),
        )]);
        assert_eq!(robots[0].name(), "delta_backbone");
    }

    #[test]
    fn a_hand_round_trips_through_its_name() {
        for hand in Hand::BOTH {
            assert_eq!(Hand::parse(hand.as_str()), Some(hand));
        }
        assert_eq!(Hand::parse("Left"), None);
    }
}
