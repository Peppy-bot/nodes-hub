//! The robot this node is built for: [`ARMS`] arms of [`ARM_DOF`] joints, each with a
//! gripper, named as the pairing slots this node serves them on ([`LIMBS`]). A model's
//! description drives this node only when its arms are these, on a fixed body or on a lift
//! on a differential base. A robot that stands on a
//! mobile base also gets the panel's drive controls ([`drives_a_base`]).

use robot_description::{Body, NoDifferentialBase, NodeArms, RobotDescription};
use srs_model::ARM_DOF;

/// The arms this node drives.
pub const ARMS: usize = 2;

/// This node's arms, in place order, each by the link ids of the pairing slots this node
/// serves the arm and its gripper on: the names the wire carries.
pub const LIMBS: NodeArms<ARM_DOF, ARMS> = NodeArms::new(
    [("left_arm", "left_gripper"), ("right_arm", "right_gripper")],
    &[Body::Fixed, Body::LiftOnDifferentialBase],
);

/// Whether the robot of `description` stands on a mobile base the panel drives: a
/// differential base, whose wheels are the two continuous joints that no group of its
/// SRDF holds. A robot with no such joint has none; one whose wheels make no
/// differential base is refused with the reason.
pub fn drives_a_base(description: &RobotDescription) -> Result<bool, NoDifferentialBase> {
    match description.differential_base() {
        Ok(_) => Ok(true),
        Err(NoDifferentialBase::WheelCount { found, .. }) if found.is_empty() => Ok(false),
        Err(refused) => Err(refused),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::driven;

    #[test]
    fn an_openarm_on_its_table_has_no_base_and_botshares_platform_has_one() {
        for model in ["openarm_v1", "openarm_v2"] {
            assert_eq!(
                drives_a_base(driven(model).description()).map_err(|e| e.to_string()),
                Ok(false),
                "{model}"
            );
        }
        assert_eq!(
            drives_a_base(driven("botshare_openarm_v2").description()).map_err(|e| e.to_string()),
            Ok(true)
        );
    }
}
