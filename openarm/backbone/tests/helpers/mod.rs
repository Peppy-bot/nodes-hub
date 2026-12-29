//! Fixtures shared by the backbone's integration tests.
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

pub mod fixtures;
pub mod pace;
pub mod params;

use std::time::Duration;

use control_core::fault::Fault;
use control_core::test_support::fleet::ScriptedFleet;
use peppygen::fixtures::harness::{Config, DepMocks, Harness, PairingMocks};
use peppygen::mock::deps::{
    collision_ctrl, fleet, other_transforms, perception_geometry, robot_identity, robot_init,
};
use peppygen::mock::pairings::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};

use pace::{Pace, Paced};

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
    pub pairings: Pairings,
    pub fleet: ScriptedFleet,
    pace: Pace,
}

/// The mocks of the node's dependencies on contracts.
pub struct Deps {
    pub collision_ctrl: Option<collision_ctrl::Mock>,
    pub other_transforms: Vec<other_transforms::Mock>,
    pub robot_init: robot_init::Mock,
    pub robot_identity: robot_identity::Mock,
    pub perception_geometry: Option<perception_geometry::Mock>,
}

/// The mocks of the node's pairings: its leaders, and its followers on the
/// pace of its clock.
pub struct Pairings {
    pub leader_left_arm: leader_left_arm::Mock,
    pub leader_right_arm: leader_right_arm::Mock,
    pub leader_left_arm_pose: leader_left_arm_pose::Mock,
    pub leader_right_arm_pose: leader_right_arm_pose::Mock,
    pub leader_left_gripper: leader_left_gripper::Mock,
    pub leader_right_gripper: leader_right_gripper::Mock,
    pub left_arm: Arm<left_arm::joint_states::Publisher, left_arm::joint_setpoints::Subscription>,
    pub right_arm:
        Arm<right_arm::joint_states::Publisher, right_arm::joint_setpoints::Subscription>,
    pub left_gripper: Gripper<
        left_gripper::gripper_states::Publisher,
        left_gripper::gripper_setpoints::Subscription,
    >,
    pub right_gripper: Gripper<
        right_gripper::gripper_states::Publisher,
        right_gripper::gripper_setpoints::Subscription,
    >,
}

/// The mock of one arm's follower.
pub struct Arm<States, Setpoints> {
    pub joint_states: Paced<States>,
    pub joint_setpoints: Setpoints,
}

/// The mock of one gripper's follower.
pub struct Gripper<States, Setpoints> {
    pub gripper_states: Paced<States>,
    pub gripper_setpoints: Setpoints,
}

impl Pairings {
    /// `mocks`, whose followers report at `pace`.
    fn at(pace: &Pace, mocks: PairingMocks) -> Self {
        macro_rules! follower {
            ($mock:ident: $kind:ident { $states:ident, $setpoints:ident }) => {
                $kind {
                    $states: Paced {
                        publisher: mocks.$mock.$states,
                        pace: pace.clone(),
                    },
                    $setpoints: mocks.$mock.$setpoints,
                }
            };
        }
        Self {
            left_arm: follower!(left_arm: Arm { joint_states, joint_setpoints }),
            right_arm: follower!(right_arm: Arm { joint_states, joint_setpoints }),
            left_gripper: follower!(left_gripper: Gripper { gripper_states, gripper_setpoints }),
            right_gripper: follower!(right_gripper: Gripper { gripper_states, gripper_setpoints }),
            leader_left_arm: mocks.leader_left_arm,
            leader_right_arm: mocks.leader_right_arm,
            leader_left_arm_pose: mocks.leader_left_arm_pose,
            leader_right_arm_pose: mocks.leader_right_arm_pose,
            leader_left_gripper: mocks.leader_left_gripper,
            leader_right_gripper: mocks.leader_right_gripper,
        }
    }
}

/// Boots the node over the harness as `config` binds it, with the fault that
/// ends it once its setup has returned, on a fleet that lists its robot, not
/// halted, from the node's first follow and answers each move check. The
/// followers the test plays keep the pace of the node's clock ([`pace`]).
pub async fn start(config: Config) -> peppygen::Result<(Harness, Mocks, Fault)> {
    let (harness, mocks, fault, fleet_mock) = start_unserved(config).await?;
    serve_fleet(fleet_mock, &mocks.fleet);
    Ok((harness, mocks, fault))
}

/// Answers the node on `fleet_mock` as `fleet` scripts it.
pub fn serve_fleet(fleet_mock: fleet::Mock, fleet: &ScriptedFleet) {
    control_core::serve_fleet_changes!(fleet_mock.changes, fleet);
    control_core::serve_fleet_check_move!(fleet_mock.check_move, fleet);
}

/// [`start`] with the harness's fleet mock unserved, for the test to serve
/// what it scripts of it (`control_core::serve_fleet_changes!`,
/// `control_core::serve_fleet_check_move!`).
pub async fn start_unserved(
    config: Config,
) -> peppygen::Result<(Harness, Mocks, Fault, fleet::Mock)> {
    let clock = config.clock;
    let parameters = config.parameters.as_ref();
    let control_rate_hz = parameters
        .expect("a test gives every parameter")
        .control_rate_hz;
    let (mut harness, mocks, fault, fleet_mock) = boot(config).await?;
    mocks
        .pace
        .keep(&mut harness, clock, control_rate_hz)
        .await?;
    Ok((harness, mocks, fault, fleet_mock))
}

/// [`start_unserved`] with no pace kept: no follower reports, and a simulated
/// clock stands still until the test ticks it.
pub async fn boot(config: Config) -> peppygen::Result<(Harness, Mocks, Fault, fleet::Mock)> {
    let fault = Fault::default();
    let raised = fault.clone();
    let (harness, mocks) = Harness::start_with(config, move |params, runner| {
        openarm_backbone::setup(params, runner, raised)
    })
    .await?;
    let DepMocks {
        collision_ctrl,
        other_transforms,
        robot_init,
        robot_identity,
        perception_geometry,
        fleet,
    } = mocks.deps;
    let pace = Pace::of(&harness);
    let mocks = Mocks {
        deps: Deps {
            collision_ctrl,
            other_transforms,
            robot_init,
            robot_identity,
            perception_geometry,
        },
        pairings: Pairings::at(&pace, mocks.pairings),
        fleet: ScriptedFleet::open(ROBOT),
        pace,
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
