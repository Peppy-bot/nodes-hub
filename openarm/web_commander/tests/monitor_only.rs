//! A panel that drives nothing: its four writer slots are vacant, as where
//! another node drives the robot or none does. It starts, and shows what each
//! arm and each gripper measures. Here one simulation measures all four, each
//! on its own named endpoint.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::SystemTime;

use peppygen::consumed_topics::{
    observed_left_arm::joint_states as left_arm,
    observed_left_gripper::gripper_states as left_gripper,
    observed_right_arm::joint_states as right_arm,
    observed_right_gripper::gripper_states as right_gripper,
};
use peppygen::fixtures::harness::Config;

const PANEL_PORT: u16 = 18641;

/// Distinguishable per side, so a swapped endpoint cannot pass.
const LEFT_JOINTS: [f64; 7] = [0.1, -0.2, 0.3, 0.9, -0.1, 0.2, 0.05];
const RIGHT_JOINTS: [f64; 7] = [-0.1, 0.2, -0.3, 0.8, 0.1, -0.2, -0.05];
const LEFT_OPENING: f64 = 0.25;
const RIGHT_OPENING: f64 = 0.75;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_panel_with_no_writer_slot_linked_shows_what_a_simulation_measures()
-> peppygen::Result<()> {
    let endpoint = |name: &str| Some(format!("simulation/{name}"));
    let (harness, mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        left_arm_vacant: true,
        right_arm_vacant: true,
        left_gripper_vacant: true,
        right_gripper_vacant: true,
        observed_left_arm_target: endpoint("arms/alpha.left_arm"),
        observed_right_arm_target: endpoint("arms/alpha.right_arm"),
        observed_left_gripper_target: endpoint("grippers/alpha.left_gripper"),
        observed_right_gripper_target: endpoint("grippers/alpha.right_gripper"),
        ..Config::default()
    })
    .await?;

    // The panel serves its page once its start is over, and subscribes before.
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    let measured_at = SystemTime::now();
    let observed = &mocks.deps;
    observed
        .observed_left_arm
        .joint_states
        .publish(&left_arm::Message {
            timestamp: measured_at,
            positions: LEFT_JOINTS.to_vec(),
            velocities: Vec::new(),
            efforts: Vec::new(),
        })
        .await?;
    observed
        .observed_right_arm
        .joint_states
        .publish(&right_arm::Message {
            timestamp: measured_at,
            positions: RIGHT_JOINTS.to_vec(),
            velocities: Vec::new(),
            efforts: Vec::new(),
        })
        .await?;
    observed
        .observed_left_gripper
        .gripper_states
        .publish(&left_gripper::Message {
            timestamp: measured_at,
            opening: LEFT_OPENING,
            effort: 0.0,
            max_effort: 0.0,
        })
        .await?;
    observed
        .observed_right_gripper
        .gripper_states
        .publish(&right_gripper::Message {
            timestamp: measured_at,
            opening: RIGHT_OPENING,
            effort: 0.0,
            max_effort: 0.0,
        })
        .await?;

    let snapshot = ws
        .snapshot_until(helpers::SNAPSHOT_BUDGET, "every limb measured", |s| {
            ["left_arm", "right_arm"].iter().all(|name| {
                let arm = helpers::arm(s, name);
                !arm["arm"]["feedback"].is_null() && !arm["gripper"]["feedback"].is_null()
            })
        })
        .await;
    for (name, joints, opening) in [
        ("left_arm", LEFT_JOINTS, LEFT_OPENING),
        ("right_arm", RIGHT_JOINTS, RIGHT_OPENING),
    ] {
        let arm = helpers::arm(&snapshot, name);
        assert_eq!(arm["arm"]["feedback"], serde_json::json!(joints), "{name}");
        assert_eq!(arm["gripper"]["feedback"].as_f64(), Some(opening), "{name}");
    }

    harness.shutdown().await
}
