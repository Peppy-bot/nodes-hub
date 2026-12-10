//! Operator-driven consumed actions and services, end to end over the panel's
//! WebSocket (the node's real command surface): fire_arm must land a
//! move_arm_joints goal on the limb_motion mock and fire_gripper a move_gripper
//! goal, each carrying the operator's settle fields; the record button must
//! drive the recorder mock's record_episode goal through feedback, Stop
//! (= cancel with save), and result; Finish must call the recorder's
//! finish_session service.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::Duration;

use peppygen::fixtures::harness::Config;
use peppygen::mock::deps::limb_motion::{move_arm_joints, move_gripper};
use peppygen::mock::deps::recorder::{finish_session, record_episode};

const PANEL_PORT: u16 = 18634;

/// Inside the v2 left arm's URDF ranges, so the panel's clamp passes them
/// through verbatim.
const TARGET_JOINTS: [f64; 7] = [0.1, 0.1, -0.2, 0.9, 0.1, -0.1, 0.0];

/// The settle fields the operator types for the joint move.
const SETTLE_TOLERANCE_RAD: f64 = 0.2;
const SETTLE_TIMEOUT_S: f64 = 1.5;

/// The opening the operator composes for the gripper move, and the settle
/// timeout typed for it.
const GRIPPER_OPENING: f64 = 0.3;
const GRIPPER_SETTLE_TIMEOUT_S: f64 = 0.8;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn panel_commands_drive_backbone_and_recorder() -> peppygen::Result<()> {
    let (harness, mut mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        recorder_instances: 1,
        ..Config::default()
    })
    .await?;
    let _fleet = helpers::fleet::ScriptedFleet::serve(mocks.deps.fleet);

    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    let first = ws
        .next_snapshot(Duration::from_secs(10), "first snapshot")
        .await;
    assert!(
        first["recorder"].is_object(),
        "a bound recorder must show its panel"
    );
    assert_eq!(first["recorder"]["recording"], false);
    assert_eq!(first["recorder"]["finishing"], false);

    // --- fire_arm -> move_arm_joints goal on the limb_motion producer --------
    let command = serde_json::json!({
        "cmd": "fire_arm",
        "arm": "left_arm",
        "joints": TARGET_JOINTS,
        "duration_s": 0.0,
        "settle_tolerance_rad": SETTLE_TOLERANCE_RAD,
        "settle_timeout_s": SETTLE_TIMEOUT_S,
    });
    ws.send_text(&command.to_string())
        .await
        .expect("send fire_arm");

    let pending = mocks
        .deps
        .limb_motion
        .move_arm_joints
        .next_goal(Duration::from_secs(10))
        .await?;
    assert_eq!(
        pending.request.arm_name, "left_arm",
        "left arm goes out under its wire name"
    );
    assert!(
        helpers::approx_eq(&pending.request.joint_positions, &TARGET_JOINTS),
        "the goal must carry the panel's joints: {:?}",
        pending.request.joint_positions
    );
    assert_eq!(pending.request.duration_s, 0.0, "0 = fastest safe");
    assert_eq!(
        pending.request.settle_tolerances_rad, [SETTLE_TOLERANCE_RAD; 7],
        "the one settle tolerance the operator typed is held by every joint"
    );
    assert_eq!(
        pending.request.settle_timeout_s, SETTLE_TIMEOUT_S,
        "the goal must carry the operator's settle timeout as typed"
    );
    assert_eq!(
        pending.request.contact_gap_m, 0.0,
        "a panel move asks for no contact check"
    );
    let goal_joints = pending.request.joint_positions;
    // The node's goal-accept timeout is 2 s, so admit before observing state.
    let active = pending.accept().await?;

    ws.snapshot_until(Duration::from_secs(10), "left move in flight", |s| {
        helpers::arm(s, "left_arm")["arm"]["in_flight"] == true
    })
    .await;

    // The backbone judged the settle; the panel reports its verdict as it stands.
    active
        .complete(&move_arm_joints::ResultResponseData {
            final_joint_positions: goal_joints,
            ended_on_contact: false,
            action_time: 0.42,
        })
        .await?;
    ws.snapshot_until(Duration::from_secs(15), "left move done", |s| {
        helpers::arm(s, "left_arm")["arm"]["in_flight"] == false
            && s["status"]
                .as_str()
                .is_some_and(|t| t.contains("move_arm_joints (left_arm): success"))
    })
    .await;

    // --- fire_gripper -> move_gripper goal on the limb_motion producer --------
    ws.send_text(
        &serde_json::json!({
            "cmd": "fire_gripper",
            "arm": "left_arm",
            "position": GRIPPER_OPENING,
            "settle_timeout_s": GRIPPER_SETTLE_TIMEOUT_S,
        })
        .to_string(),
    )
    .await
    .expect("send fire_gripper");
    let pending = mocks
        .deps
        .limb_motion
        .move_gripper
        .next_goal(Duration::from_secs(10))
        .await?;
    assert_eq!(pending.request.gripper_name, "left_gripper");
    assert_eq!(
        (
            pending.request.opening,
            pending.request.max_effort,
            pending.request.settle_timeout_s
        ),
        (GRIPPER_OPENING, 0.0, GRIPPER_SETTLE_TIMEOUT_S),
        "the goal must carry the composed opening, no effort preference, and the operator's settle timeout"
    );
    let active = pending.accept().await?;
    ws.snapshot_until(
        Duration::from_secs(10),
        "left gripper move in flight",
        |s| helpers::arm(s, "left_arm")["gripper"]["in_flight"] == true,
    )
    .await;
    active
        .complete(&move_gripper::ResultResponseData {
            settled: true,
            final_opening: GRIPPER_OPENING,
            action_time: 0.3,
        })
        .await?;
    ws.snapshot_until(Duration::from_secs(15), "left gripper move done", |s| {
        helpers::arm(s, "left_arm")["gripper"]["in_flight"] == false
            && s["status"]
                .as_str()
                .is_some_and(|t| t.contains("move_gripper (left_gripper): success"))
    })
    .await;

    // --- record button -> record_episode goal on the recorder ---------------
    ws.send_text(r#"{"cmd":"start_recording","task":"pick the red cube"}"#)
        .await
        .expect("send start_recording");

    let recorder = &mut mocks.deps.recorder[0];
    let pending = recorder
        .record_episode
        .next_goal(Duration::from_secs(10))
        .await?;
    assert_eq!(pending.request.task, "pick the red cube");
    let active = pending.accept().await?;

    active
        .publish_feedback(&record_episode::FeedbackMessage {
            frames_recorded: 7,
            disk_free_bytes: 50_000_000_000,
        })
        .await?;
    ws.snapshot_until(Duration::from_secs(10), "recording with frames", |s| {
        s["recorder"]["recording"] == true && s["recorder"]["frames"] == 7
    })
    .await;

    // Stop = cancel-with-save: the node must request cancellation of the
    // in-flight goal, and the cancelled result, for the reason of that
    // cancel, reports the saved episode.
    ws.send_text(r#"{"cmd":"stop_recording"}"#)
        .await
        .expect("send stop_recording");
    tokio::time::timeout(Duration::from_secs(10), active.cancel_signal())
        .await
        .expect("Stop must cancel the record goal");
    let cause = active
        .cancel_cause()
        .expect("a cancelled goal has its cause");
    active
        .complete_cancelled(
            cause.reason(),
            &record_episode::ResultResponseData {
                episode_index: 3,
                frames_recorded: 7,
                video_frames_missing: 0,
            },
        )
        .await?;
    ws.snapshot_until(Duration::from_secs(15), "episode saved", |s| {
        s["recorder"]["recording"] == false
            && s["status"]
                .as_str()
                .is_some_and(|t| t.contains("episode 3 saved, 7 frames"))
    })
    .await;

    // --- finish button -> finish_session service on the recorder ------------
    ws.send_text(r#"{"cmd":"finish_session"}"#)
        .await
        .expect("send finish_session");
    let responder = mocks.deps.recorder[0]
        .finish_session
        .next_request(Duration::from_secs(10))
        .await?;
    responder
        .respond(finish_session::ResponseData {
            session: "session_007".to_string(),
        })
        .await?;
    ws.snapshot_until(Duration::from_secs(15), "session finished", |s| {
        s["recorder"]["finishing"] == false
            && s["status"]
                .as_str()
                .is_some_and(|t| t.contains("session session_007 finished"))
    })
    .await;

    harness.shutdown().await
}
