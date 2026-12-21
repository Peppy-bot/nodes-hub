//! Physical capabilities over the wire: `get_capabilities` answers locomotion,
//! arms, and sensors from the robot's bundled model on startup, whether the
//! robot is ready or not.

use std::time::Duration;

use peppygen::fixtures::exposed_services::robot_capabilities::get_capabilities;
use peppygen::fixtures::harness::Harness;
use peppygen::mock::deps::simulation::attach;

mod common;
use common::{
    an_so101_on_its_own_hardware, joining_a_simulation, on_its_own_hardware, simulation_of,
};

const WIRE: Duration = Duration::from_secs(10);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openarm_v2_serves_its_physical_capabilities() -> peppygen::Result<()> {
    let (harness, _mocks) =
        Harness::start_with(on_its_own_hardware(), robot_initializer::setup).await?;

    let caps = get_capabilities::poll(&harness, WIRE).await?;
    assert_eq!(caps.locomotion.kind, "fixed");
    assert_eq!(caps.locomotion.mount.as_deref(), Some("floor_standing"));
    assert_eq!(caps.locomotion.max_linear_speed_m_s, None);
    assert_eq!(caps.arms.len(), 2);
    assert_eq!(caps.arms[0].name, "left_arm");
    assert_eq!(caps.arms[0].dof, 7);
    assert!(caps.arms[0].has_gripper);
    assert_eq!(caps.arms[0].gripper_kind.as_deref(), Some("parallel_jaw"));
    assert_eq!(caps.arms[0].rated_payload_kg, Some(3.0));
    assert_eq!(caps.arms[0].approx_reach_m, Some(0.72));
    assert_eq!(caps.sensors.len(), 3);
    assert_eq!(caps.sensors[2].name, "chest");
    assert_eq!(caps.sensors[2].kind, "rgbd_camera");
    assert_eq!(caps.sensors[2].mounted_on, "");

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn so101_serves_its_physical_capabilities() -> peppygen::Result<()> {
    let (harness, _mocks) =
        Harness::start_with(an_so101_on_its_own_hardware(), robot_initializer::setup).await?;

    let caps = get_capabilities::poll(&harness, WIRE).await?;
    assert_eq!(caps.locomotion.kind, "fixed");
    assert_eq!(caps.locomotion.mount.as_deref(), Some("table_clamped"));
    assert_eq!(caps.arms.len(), 1);
    assert_eq!(caps.arms[0].name, "arm");
    assert_eq!(caps.arms[0].dof, 5);
    assert!(caps.arms[0].has_gripper);
    assert_eq!(caps.arms[0].gripper_kind.as_deref(), Some("single_jaw"));
    assert_eq!(caps.arms[0].rated_payload_kg, Some(0.3));
    assert_eq!(caps.arms[0].approx_reach_m, Some(0.55));
    assert_eq!(caps.sensors.len(), 1);
    assert_eq!(caps.sensors[0].name, "wrist");
    assert_eq!(caps.sensors[0].kind, "rgb_camera");
    assert_eq!(caps.sensors[0].mounted_on, "arm");

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn botshare_base_serves_capabilities_before_simulation_readiness() -> peppygen::Result<()> {
    let (harness, mut mocks) = Harness::start_with(
        joining_a_simulation("botshare_base"),
        robot_initializer::setup,
    )
    .await?;
    let mut simulation = simulation_of(&mut mocks);
    let goal = simulation.attach.next_goal(WIRE).await?;

    let caps = get_capabilities::poll(&harness, WIRE).await?;
    assert_eq!(caps.locomotion.kind, "wheeled_differential");
    assert_eq!(caps.locomotion.mount, None);
    assert_eq!(caps.locomotion.max_linear_speed_m_s, Some(0.2));
    assert_eq!(caps.locomotion.terrain.as_deref(), Some("flat_indoor"));
    assert_eq!(caps.locomotion.climbs_stairs, Some(false));
    assert_eq!(caps.locomotion.carrying_payload_kg, Some(30.0));
    assert!(caps.arms.is_empty());
    assert_eq!(caps.sensors.len(), 2);
    assert_eq!(caps.sensors[0].name, "base_camera");
    assert_eq!(caps.sensors[0].kind, "rgbd_camera");
    assert_eq!(caps.sensors[0].mounted_on, "");
    assert_eq!(caps.sensors[1].name, "lidar");
    assert_eq!(caps.sensors[1].kind, "lidar_2d");
    assert_eq!(caps.sensors[1].mounted_on, "");

    goal.refuse(attach::FailureKind::Rejected, "stopping test")
        .await?;
    let _ = harness.shutdown().await;
    Ok(())
}
