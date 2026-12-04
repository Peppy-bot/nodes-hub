//! What this node's unit tests share beside arm_fixtures' robots:
//! the arm bodies of a bundled model, and the node's parameter set the tests
//! that boot a harness start it with.

use arm_fixtures::{description, meshes};
use workspace_core::surface_block::ArmBodies;

#[path = "../tests/helpers/params.rs"]
mod params;

pub(crate) use params::params;

/// The arm bodies of `model`, from its bundled description and the collision meshes it
/// bundles, which arm_fixtures writes once per test binary for the bodies' fit to read.
pub(crate) fn arm_bodies(model: &str) -> ArmBodies {
    ArmBodies::new(description(model), meshes(model))
        .expect("the arm bodies of the bundled description")
}
