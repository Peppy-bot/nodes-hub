//! Where the node holds the voxel map and the objects no link carries, fixed to the floor: the
//! map in the robot frame and each object in the root of its frame's chain on a fixed robot,
//! and both in odom on a robot with a mobile base, until its odometry starts over.

use control_core::robot_tree::{MOBILE_ROBOT_FRAME, odometry_frame};
use frame_tree::FrameName;

/// Where the node holds the voxel map and the objects no link carries.
#[derive(Debug, Clone, PartialEq)]
pub enum Floor {
    /// A fixed robot: the map in the robot frame, and each object in the root of its frame's
    /// chain.
    Robot,
    /// A robot with a mobile base, its robot frame base_footprint, with transforms bound: the
    /// map and each object in odom.
    Odometry,
    /// A robot with a mobile base whose launcher leaves transforms vacant: the map and each
    /// object in the robot frame, as on a fixed robot, and every plan and check refused for
    /// the reason given.
    Vacant(String),
}

impl Floor {
    /// The floor of a robot whose robot frame is `robot`, with a publisher of its tree bound
    /// when `tree_bound`.
    pub fn of(robot: &FrameName, tree_bound: bool) -> Self {
        match (robot.as_str() == MOBILE_ROBOT_FRAME, tree_bound) {
            (false, _) => Floor::Robot,
            (true, true) => Floor::Odometry,
            (true, false) => Floor::Vacant(format!(
                "the robot frame is {MOBILE_ROBOT_FRAME}, a mobile base's, and the launcher \
                 leaves the planner's transforms vacant; bind transforms"
            )),
        }
    }

    /// The frame the map holds its voxels in on this floor, for a robot whose robot frame is
    /// `robot`: odom on a robot with a mobile base whose transforms are bound, the robot frame
    /// otherwise.
    pub fn map_frame(&self, robot: &FrameName) -> FrameName {
        match self {
            Floor::Odometry => odometry_frame(),
            Floor::Robot | Floor::Vacant(_) => robot.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use control_core::robot_tree::mobile_robot_frame;

    use super::*;

    fn frame(name: &str) -> FrameName {
        FrameName::parse(name).expect("a frame name")
    }

    // A robot whose robot frame is base_footprint holds its floor in odom while a publisher of
    // its tree is bound, and with transforms vacant holds it in the robot frame and names the
    // slot to bind; any other robot holds it in the robot frame.
    #[test]
    fn a_robot_on_a_mobile_base_holds_its_floor_in_odom() {
        let base = mobile_robot_frame();
        assert_eq!(Floor::of(&base, true), Floor::Odometry);
        assert_eq!(Floor::Odometry.map_frame(&base), frame("odom"));
        let Floor::Vacant(reason) = Floor::of(&base, false) else {
            panic!("a mobile base with transforms vacant");
        };
        assert!(reason.ends_with("bind transforms"), "{reason}");
        assert_eq!(Floor::Vacant(reason).map_frame(&base), base);
        let fixed = frame("base_link");
        assert_eq!(Floor::of(&fixed, true), Floor::Robot);
        assert_eq!(Floor::of(&fixed, false), Floor::Robot);
        assert_eq!(Floor::Robot.map_frame(&fixed), fixed);
    }
}
