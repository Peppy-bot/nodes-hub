//! A panel that drives one side of the robot: the writer slots of the right arm
//! and its gripper are vacant. It starts, and streams the setpoints of the left
//! arm once the operator enabled it.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::Duration;

use peppygen::fixtures::harness::Config;

const PANEL_PORT: u16 = 18642;

const JOINTS: [f64; 7] = [0.1, -0.2, 0.3, 0.9, -0.1, 0.2, 0.05];

/// How long the test waits for a setpoint.
const SETPOINT_BUDGET: Duration = Duration::from_secs(10);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_side_streams_with_the_writer_slots_of_the_other_vacant() -> peppygen::Result<()> {
    let (harness, mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        right_arm_vacant: true,
        right_gripper_vacant: true,
        ..Config::default()
    })
    .await?;

    // The panel serves its page once its start is over, and subscribes before.
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    helpers::measure_left_arm(&mocks, JOINTS).await?;
    helpers::enable_left_arm(&mut ws).await;

    let mut left_arm = mocks.deps.left_arm.expect("linked");
    let (_, setpoint) = tokio::time::timeout(SETPOINT_BUDGET, left_arm.joint_setpoints.next())
        .await
        .expect("the enabled arm streams")?
        .expect("the setpoint subscription is open");
    assert!(
        helpers::approx_eq(&setpoint.positions, &JOINTS),
        "{:?}",
        setpoint.positions
    );

    harness.shutdown().await
}
