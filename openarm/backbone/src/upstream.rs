//! What a leader commands an arm with: joint positions (`joint_link`) or an
//! end-effector pose (`pose_link`). Both listeners run, and an arm follows the
//! newest command of either kind that the leader holding the robot streams.

use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

/// One arm's latest upstream command. Both variants are parsed and finite at
/// the wire boundary, so the planner never re-validates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Upstream {
    /// Joint positions to chase directly, in the arm's fixed joint order.
    Joints(JointVec),
    /// An end-effector pose in the robot frame to step toward.
    Pose(Isometry3<f64>),
}
