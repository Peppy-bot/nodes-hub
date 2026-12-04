//! Where the node holds the voxel map and the objects no link carries, fixed to the floor: the
//! map in the robot frame and each object in the root of its frame's chain on a fixed robot,
//! and both in odom on a robot with a mobile base, whose odometry's starts the transforms link
//! carries.

use std::time::SystemTime;

use frame_tree::{FrameName, MovingMessage};
use tokio::sync::watch;

/// base_state's odometry frame, as transforms names it.
const ODOMETRY_FRAME: &str = "odom";

/// The robot frame of a robot with a mobile base, the root link of its URDF, which base_state
/// places in odom.
const MOBILE_ROBOT_FRAME: &str = "base_footprint";

/// Where the node holds the voxel map and the objects no link carries.
#[derive(Debug, Clone, PartialEq)]
pub enum Floor {
    /// A fixed robot, or one whose launcher leaves transforms vacant: the map in the robot
    /// frame, and each object in the root of its frame's chain.
    Robot,
    /// A robot with a mobile base, its robot frame base_footprint, with transforms bound: the
    /// map and each object in odom, the frame it holds.
    Odometry(FrameName),
}

impl Floor {
    /// The floor of a robot whose robot frame is `robot`, with a publisher of its tree bound
    /// when `tree_bound`.
    pub fn of(robot: &FrameName, tree_bound: bool) -> Self {
        if tree_bound && robot.as_str() == MOBILE_ROBOT_FRAME {
            return Floor::Odometry(
                FrameName::parse(ODOMETRY_FRAME).expect("odom is a frame name"),
            );
        }
        Floor::Robot
    }
}

/// The starts of the odometry as the transforms link carries them: the start_timestamp of the
/// newest message that carries odom to base_footprint, none before the first. A new value means
/// the odometry started over, as transforms' "Starting over" says.
pub type OdometryStarts = watch::Sender<Option<SystemTime>>;

/// Notes on `starts` the start of `message` when it carries odom to base_footprint.
pub fn note_start(starts: &OdometryStarts, message: &MovingMessage) {
    let carries_the_odometry = message
        .transforms
        .iter()
        .any(|record| record.frame == ODOMETRY_FRAME && record.child_frame == MOBILE_ROBOT_FRAME);
    if carries_the_odometry {
        let start = message.start_timestamp;
        starts.send_if_modified(|held| held.replace(start) != Some(start));
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use frame_tree::TransformRecord;

    use super::*;

    fn frame(name: &str) -> FrameName {
        FrameName::parse(name).expect("a frame name")
    }

    // A robot whose robot frame is base_footprint holds its floor in odom while a publisher of
    // its tree is bound; any other robot, and one with transforms vacant, in the robot frame.
    #[test]
    fn a_robot_on_a_mobile_base_holds_its_floor_in_odom() {
        assert_eq!(
            Floor::of(&frame("base_footprint"), true),
            Floor::Odometry(frame("odom"))
        );
        assert_eq!(Floor::of(&frame("base_footprint"), false), Floor::Robot);
        assert_eq!(Floor::of(&frame("base_link"), true), Floor::Robot);
    }

    /// A message of transforms at its start `start_s`, of the transform `frame` to `child`.
    fn message(frame: &str, child: &str, start_s: u64) -> MovingMessage {
        MovingMessage {
            timestamp: SystemTime::UNIX_EPOCH + Duration::from_secs(100),
            transforms: vec![TransformRecord {
                frame: frame.to_string(),
                child_frame: child.to_string(),
                position: [0.0; 3],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }],
            start_timestamp: SystemTime::UNIX_EPOCH + Duration::from_secs(start_s),
        }
    }

    // The starts change at the first message of odom to base_footprint and at each new start
    // of it, and with no other message: a repeated start, or another transform's start.
    #[test]
    fn the_starts_change_at_each_new_start_of_the_odometry() {
        let starts = OdometryStarts::new(None);
        let mut seen = starts.subscribe();
        let at = |s: u64| Some(SystemTime::UNIX_EPOCH + Duration::from_secs(s));
        note_start(&starts, &message("odom", "base_footprint", 1));
        assert!(seen.has_changed().expect("a sender"));
        assert_eq!(*seen.borrow_and_update(), at(1));
        note_start(&starts, &message("odom", "base_footprint", 1));
        note_start(&starts, &message("base_footprint", "lift_link", 2));
        note_start(&starts, &message("map", "odom", 3));
        assert!(!seen.has_changed().expect("a sender"));
        note_start(&starts, &message("odom", "base_footprint", 4));
        assert!(seen.has_changed().expect("a sender"));
        assert_eq!(*seen.borrow_and_update(), at(4));
    }
}
