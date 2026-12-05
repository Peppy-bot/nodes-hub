//! Boot with every zero_or_more slot empty (no recorder, no motor_health, no
//! alerts producers), only the required backbone mock bound: the node must
//! come up cleanly, stream `governor_control` from its launch parameters, keep
//! every pairing setpoint stream silent while the deadmen are off, render
//! the unbound slots as unbound on its panel, and, on the OpenArm's model, which
//! stands on no mobile base and has no lift, draw no drive controls, lead no base and
//! read no lift_states.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::Duration;

use peppygen::fixtures::harness::Config;

const PANEL_PORT: u16 = 18631;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn boots_clean_with_empty_zero_or_more_slots() -> peppygen::Result<()> {
    let (mut harness, mut mocks) = helpers::start(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        ..Config::default()
    })
    .await?;

    // The governor stream has no deadman: it re-publishes the launch controls
    // at command_rate_hz from the first tick, so the very next message must
    // carry the parameters verbatim.
    let governor = tokio::time::timeout(
        Duration::from_secs(20),
        harness.emitted.governor_governor_control.next(),
    )
    .await
    .expect("governor_control must stream from boot")?
    .expect("governor_control subscription should be open");
    assert!(governor.collision_governor_enabled);
    assert!((governor.d_stop - 0.005).abs() < 1e-12);
    assert!((governor.d_safe - 0.02).abs() < 1e-12);
    assert!((governor.max_stream_ee_velocity_m_s - 0.5).abs() < 1e-12);

    // With every deadman off the command frame holds None per arm, so the
    // pairing setpoint streams must publish nothing. Bounded absence check:
    // ~20 governor ticks pass in this window while the arm stays silent.
    let quiet = tokio::time::timeout(
        Duration::from_millis(400),
        mocks.pairings.left_arm.joint_setpoints.next(),
    )
    .await;
    assert!(
        quiet.is_err(),
        "left_arm joint_setpoints must stay silent while disabled"
    );
    let quiet = tokio::time::timeout(
        Duration::from_millis(400),
        mocks.pairings.right_gripper.gripper_setpoints.next(),
    )
    .await;
    assert!(
        quiet.is_err(),
        "right_gripper gripper_setpoints must stay silent while disabled"
    );

    // The panel is the node's own surface for slot binding: an empty recorder
    // slot hides the recorder card, and the unwired health/alerts slots must
    // say "not wired" rather than implying a healthy robot.
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    let snapshot = ws
        .snapshot_until(Duration::from_secs(10), "unbound-slot snapshot", |s| {
            s.get("recorder").is_some()
        })
        .await;
    assert!(snapshot["recorder"].is_null(), "no recorder bound");
    assert_eq!(snapshot["health"]["bound"], false);
    for name in ["left_arm", "right_arm"] {
        let arm = helpers::arm(&snapshot, name);
        assert_eq!(arm["health"]["status"], "not_wired", "{name}");
        assert_eq!(arm["enabled"], false, "{name}");
    }
    assert_eq!(snapshot["alerts_bound"], false);
    assert!(snapshot["proximity"].is_null(), "no backbone report yet");

    // The OpenArm on its table stands on no mobile base: the panel draws no
    // drive controls, refuses the page's, and sends nothing on the base slot.
    assert!(snapshot["drive"].is_null(), "no base on {}", helpers::MODEL);
    ws.send_text(r#"{"cmd":"drive_controls","x":1,"y":0,"turn":0,"lift":1,"change":0}"#)
        .await
        .expect("send drive_controls");
    ws.snapshot_until(Duration::from_secs(10), "no base to drive", |s| {
        s["status"] == "this robot has no mobile base: the panel drives none"
    })
    .await;
    let quiet = tokio::time::timeout(
        Duration::from_millis(400),
        mocks.pairings.base.drive_setpoints.next(),
    )
    .await;
    assert!(
        quiet.is_err(),
        "the base slot must stay silent on a robot with no base"
    );
    // Nor does it have a lift: the panel reads no lift_states, though the launch binds
    // the slot.
    let lift_state = mocks.deps.lift_state.as_ref().expect("the slot is bound");
    assert!(
        !lift_state
            .lift_states
            .wait_for_subscriber(Duration::from_millis(400))
            .await?,
        "a robot with no lift reads no lift_states"
    );

    harness.shutdown().await
}
