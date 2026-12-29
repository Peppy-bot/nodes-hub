//! Fixtures shared by the backbone's integration tests.
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

pub mod fixtures;
pub mod params;

use std::time::Duration;

use control_core::fault::Fault;
use control_core::test_support::fleet::ScriptedFleet;
use peppygen::fixtures::harness::{Config, DepMocks, Harness};
use peppygen::mock::deps::{
    collision_ctrl, fleet, left_arm, left_gripper, other_transforms, perception_geometry,
    right_arm, right_gripper, robot_identity, robot_init,
};

/// The model of the tests' robot, as its initializer names it: v1 hardware.
pub const MODEL: &str = "openarm_v1";

/// The robot of the tests' fleet.
const ROBOT: &str = "alpha";

/// How long a test waits for the node's `setup` to return.
const SETUP_BUDGET: Duration = Duration::from_secs(30);

/// How often a test checks whether the node's `setup` has returned.
const SETUP_POLL: Duration = Duration::from_millis(50);

/// Every mock of the harness but the fleet's, and the fleet the test
/// scripts ([`ScriptedFleet`]).
pub struct Mocks {
    pub deps: Deps,
    pub fleet: ScriptedFleet,
}

/// The mocks of the node's dependencies on contracts: its followers, each of
/// which takes it as its writer, and the nodes it reads and asks.
pub struct Deps {
    pub left_arm: left_arm::Mock,
    pub right_arm: right_arm::Mock,
    pub left_gripper: left_gripper::Mock,
    pub right_gripper: right_gripper::Mock,
    pub collision_ctrl: Option<collision_ctrl::Mock>,
    pub other_transforms: Vec<other_transforms::Mock>,
    pub robot_init: robot_init::Mock,
    pub robot_identity: robot_identity::Mock,
    pub perception_geometry: Option<perception_geometry::Mock>,
}

/// Boots the node over the harness as `config` binds it, with the fault that
/// ends it once its setup has returned, on a fleet that lists its robot, not
/// halted, from the node's first follow and answers each move check.
pub async fn start(config: Config) -> peppygen::Result<(Harness, Mocks, Fault)> {
    let (harness, mocks, fault, fleet_mock) = start_unserved(config).await?;
    control_core::serve_fleet_changes!(fleet_mock.changes, &mocks.fleet);
    control_core::serve_fleet_check_move!(fleet_mock.check_move, &mocks.fleet);
    Ok((harness, mocks, fault))
}

/// [`start`] with the harness's fleet mock unserved, for the test to serve
/// what it scripts of it (`control_core::serve_fleet_changes!`,
/// `control_core::serve_fleet_check_move!`).
pub async fn start_unserved(
    config: Config,
) -> peppygen::Result<(Harness, Mocks, Fault, fleet::Mock)> {
    let fault = Fault::default();
    let raised = fault.clone();
    let (harness, mocks) = Harness::start_with(config, move |params, runner| {
        openarm_backbone::setup(params, runner, raised)
    })
    .await?;
    let DepMocks {
        left_arm,
        right_arm,
        left_gripper,
        right_gripper,
        collision_ctrl,
        other_transforms,
        robot_init,
        robot_identity,
        perception_geometry,
        fleet,
    } = mocks.deps;
    let mocks = Mocks {
        deps: Deps {
            left_arm: left_arm.expect("a bound left arm"),
            right_arm: right_arm.expect("a bound right arm"),
            left_gripper: left_gripper.expect("a bound left gripper"),
            right_gripper: right_gripper.expect("a bound right gripper"),
            collision_ctrl,
            other_transforms,
            robot_init,
            robot_identity,
            perception_geometry,
        },
        fleet: ScriptedFleet::open(ROBOT),
    };
    Ok((harness, mocks, fault, fleet))
}

/// Waits for the node's `setup` to return, failing the test after
/// `SETUP_BUDGET`.
pub async fn await_setup_return(harness: &Harness) {
    let deadline = tokio::time::Instant::now() + SETUP_BUDGET;
    while !harness.setup_finished() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "setup must return within {SETUP_BUDGET:?}"
        );
        tokio::time::sleep(SETUP_POLL).await;
    }
}

/// Tears the harness down once the node's `setup` has returned, so a setup
/// error reaches the caller. Teardown aborts a setup still running after the
/// shutdown grace and reports it as a clean stop.
pub async fn shutdown_once_setup_returns(harness: Harness) -> peppygen::Result<()> {
    await_setup_return(&harness).await;
    harness.shutdown().await
}
