use std::fmt;
use std::str::FromStr;

use peppygen::NodeRunner;
use peppygen::write_access::{
    leader_left_arm, leader_left_arm_pose, leader_right_arm, leader_right_arm_pose,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpstreamMode {
    Joints,
    Pose,
}

impl UpstreamMode {
    fn label(self) -> &'static str {
        match self {
            Self::Joints => "joints",
            Self::Pose => "pose",
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Joints => Self::Pose,
            Self::Pose => Self::Joints,
        }
    }

    fn contract(self) -> &'static str {
        match self {
            Self::Joints => "joint_link:v1",
            Self::Pose => "pose_link:v1",
        }
    }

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
