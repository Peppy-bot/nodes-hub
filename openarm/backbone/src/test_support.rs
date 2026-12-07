//! What this node's unit tests share beside arm_fixtures' robots: the arm
//! bodies of a bundled model.

use arm_fixtures::{description, meshes};
use workspace_core::surface_block::ArmBodies;

/// The arm bodies of `model`, from its bundled description and the collision meshes it
/// bundles, which the bodies' fit reads from the model's meshes folder.
pub(crate) fn arm_bodies(model: &str) -> ArmBodies {
    ArmBodies::new(description(model), &meshes(model))
        .expect("the arm bodies of the bundled description")
}
