//! Helpers for the generated node fixtures.
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use arm_control_core::fixtures::driven;
pub(crate) use arm_control_core::fixtures::{
    LEFT, RIGHT, V1, V2, bundled_arm, description, measured_at, postures,
};
use peppygen::Turn;
use peppylib::testing::MockTurns;
use workspace_core::surface_block::ArmBodies;

#[path = "../tests/helpers/params.rs"]
mod params;

pub(crate) use params::params;

/// The turn of a leader, which goes on for as long as the test.
pub(crate) fn active_turn() -> Turn {
    let turns = MockTurns::default();
    let starting = pin!(turns.start("leader"));
    match starting.poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(turn) => turn,
        Poll::Pending => unreachable!("no permit of an earlier turn is open"),
    }
}

/// The arm bodies of `model`, from its bundled description and collision meshes.
pub(crate) fn arm_bodies(model: &str) -> ArmBodies {
    let meshes = driven(model).model().directory().join("meshes");
    ArmBodies::new(
        description(model),
        meshes.to_str().expect("the meshes path is UTF-8"),
    )
    .expect("the arm bodies of the bundled description")
}
