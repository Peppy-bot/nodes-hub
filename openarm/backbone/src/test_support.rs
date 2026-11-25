//! What this node's unit tests share beside arm_control_core's test support:
//! the arm bodies of a bundled model, and the node's parameter set the tests
//! that boot a harness start it with.

use arm_control_core::test_support::{description, driven};
use workspace_core::surface_block::ArmBodies;

#[path = "../tests/helpers/params.rs"]
mod params;

pub(crate) use params::params;

/// The arm bodies of `model`, from its bundled description and the collision meshes it
/// bundles, written into a scratch directory for the bodies' fit to read.
pub(crate) fn arm_bodies(model: &str) -> ArmBodies {
    let meshes = tempfile::tempdir().expect("a scratch directory for the meshes");
    driven(model)
        .model()
        .write_meshes_to(meshes.path())
        .expect("the bundled meshes write");
    ArmBodies::new(
        description(model),
        meshes.path().to_str().expect("the meshes path is UTF-8"),
    )
    .expect("the arm bodies of the bundled description")
}
