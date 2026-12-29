//! What the leading node commands an arm with, and which kind this instance
//! listens to.
//!
//! An arm is led in joint space (`joint_link`) or Cartesian space
//! (`pose_link`), never both: [`UpstreamMode`] is parsed once at bringup and
//! decides which listener is spawned, so nothing downstream can observe a
//! contested arm and [`Upstream`] needs no third variant. A writer on an arm
//! slot of the unfollowed kind is refused when it is linked
//! ([`UpstreamMode::admit_arm_writers`]).

use std::fmt;
use std::str::FromStr;

use peppygen::NodeRunner;
use peppygen::write_access::{
    leader_left_arm, leader_left_arm_pose, leader_right_arm, leader_right_arm_pose,
};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

/// Which kind of leader slot of an arm this instance follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpstreamMode {
    /// The `joint_link` slots: the leader has already solved the arm.
    Joints,
    /// The `pose_link` slots: the leader streams a pose, this backbone solves
    /// it.
    Pose,
}

impl UpstreamMode {
    fn label(self) -> &'static str {
        match self {
            Self::Joints => "joints",
            Self::Pose => "pose",
        }
    }

    /// The mode that follows the arm slots this one leaves alone.
    fn other(self) -> Self {
        match self {
            Self::Joints => Self::Pose,
            Self::Pose => Self::Joints,
        }
    }

    /// The contract a leader of an arm writes in this mode.
    fn contract(self) -> &'static str {
        match self {
            Self::Joints => "joint_link:v1",
            Self::Pose => "pose_link:v1",
        }
    }

    /// Refuse every writer of the arm slots this mode does not follow, at its
    /// link. A reader of those slots is linked all the same.
    pub fn admit_arm_writers(self, runner: &NodeRunner) -> peppygen::Result<()> {
        let refuse = |followed_slot| {
            let refusal = self.refusal(followed_slot);
            move |_: &_, _| Err(refusal.clone())
        };
        match self {
            Self::Joints => {
                leader_left_arm_pose::admit_writers(runner, refuse("leader_left_arm"))?;
                leader_right_arm_pose::admit_writers(runner, refuse("leader_right_arm"))
            }
            Self::Pose => {
                leader_left_arm::admit_writers(runner, refuse("leader_left_arm_pose"))?;
                leader_right_arm::admit_writers(runner, refuse("leader_right_arm_pose"))
            }
        }
    }

    /// Why a writer of the unfollowed kind is refused, and what to link in its
    /// place: a writer of `followed_slot`, the slot of the same arm that this
    /// mode follows.
    fn refusal(self, followed_slot: &str) -> String {
        format!(
            "this backbone runs with upstream_mode \"{self}\", so it follows no {unfollowed} writer: \
             link a node that writes {followed} to {followed_slot}, or start the backbone with \
             upstream_mode \"{other}\"",
            unfollowed = self.other().contract(),
            followed = self.contract(),
            other = self.other(),
        )
    }
}

/// A launcher `upstream_mode` this node has no listener for.
#[derive(Debug, thiserror::Error)]
#[error("unknown upstream_mode {0:?}: expected \"joints\" or \"pose\"")]
pub struct UnknownUpstreamMode(pub String);

impl FromStr for UpstreamMode {
    type Err = UnknownUpstreamMode;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "joints" => Ok(Self::Joints),
            "pose" => Ok(Self::Pose),
            other => Err(UnknownUpstreamMode(other.to_string())),
        }
    }
}

impl fmt::Display for UpstreamMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// One arm's latest upstream command. Both variants are parsed and finite at
/// the wire boundary, so the planner never re-validates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Upstream {
    /// Joint positions to chase directly, in the arm's fixed joint order.
    Joints(JointVec),
    /// An end-effector pose in the robot frame to step toward.
    Pose(Isometry3<f64>),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_modes_round_trip_through_their_labels() {
        for mode in [UpstreamMode::Joints, UpstreamMode::Pose] {
            assert_eq!(mode.label().parse::<UpstreamMode>().unwrap(), mode);
        }
    }

    #[test]
    fn a_refusal_names_the_mode_and_what_to_link() {
        assert_eq!(
            UpstreamMode::Joints.refusal("leader_left_arm"),
            "this backbone runs with upstream_mode \"joints\", so it follows no pose_link:v1 \
             writer: link a node that writes joint_link:v1 to leader_left_arm, or start the \
             backbone with upstream_mode \"pose\""
        );
        assert_eq!(
            UpstreamMode::Pose.refusal("leader_right_arm_pose"),
            "this backbone runs with upstream_mode \"pose\", so it follows no joint_link:v1 \
             writer: link a node that writes pose_link:v1 to leader_right_arm_pose, or start the \
             backbone with upstream_mode \"joints\""
        );
    }

    #[test]
    fn an_unknown_mode_is_refused_and_names_what_it_expected() {
        let err = "cartesian".parse::<UpstreamMode>().unwrap_err();
        assert_eq!(err.0, "cartesian");
        let shown = err.to_string();
        assert!(
            shown.contains("joints") && shown.contains("pose"),
            "{shown}"
        );
        assert!("Joints".parse::<UpstreamMode>().is_err());
        assert!("".parse::<UpstreamMode>().is_err());
    }
}
