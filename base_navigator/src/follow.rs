//! The robot's tree as the navigator holds it: the followers of the transforms link, from
//! control_core's follow_tree!, which take every message of transforms and of
//! static_transforms that a publisher bound to it sends into the tree under the publisher that
//! sent it; the frame of room_map's loaded map; the message of a lookup that failed; and the
//! robot frame in odom on the floor plane.

use std::time::Duration;

use control_core::geometry::{Point, Pose};
use control_core::planar_pose::PlanarPose;
use control_core::robot_tree::{RobotTree, mobile_robot_frame, odometry_frame};
use frame_tree::{LookupError, LookupTime, Stamp};
use peppygen::consumed_topics::transforms;

control_core::follow_tree!(transforms);

/// The message of a lookup that failed, led by its failure kind, as sensor_mounts asks a
/// consumer to log a reading it cannot place.
pub(crate) fn unplaced(what: &str, error: &LookupError) -> String {
    format!("{}: {what}: {error}", error.failure_kind())
}

/// The robot frame in odom at `stamp`, on the floor plane, by `tree`, the lookup waiting up
/// to `timeout`; `when` names the time in a refusal.
pub(crate) async fn robot_in_odom(
    tree: &RobotTree,
    stamp: Stamp,
    timeout: Duration,
    when: &str,
) -> Result<PlanarPose, String> {
    let placement = tree
        .lookup_within(
            &odometry_frame(),
            &mobile_robot_frame(),
            LookupTime::At(stamp),
            timeout,
        )
        .await
        .map_err(|e| unplaced(&format!("the robot frame at {when}"), &e))?
        .placement;
    Point::parse(placement.position())
        .map(|position| Pose::new(position, placement.orientation()))
        .and_then(Pose::planar)
        .map_err(|e| format!("the robot frame in odom at {when}: {e}"))
}
