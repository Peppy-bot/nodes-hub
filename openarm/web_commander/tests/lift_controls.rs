//! The lift that carries botshare's platform's arms, on a mocked lift: the arms take no
//! place before the lift's first lift_states, and then stand where its position puts
//! them, raised by its travel; a held step-up control sends one move_lift goal at a time,
//! to the next of the named states that describe_lift gives, the panel shows the goal and
//! each refusal, and a release cancels the running goal. The test sets the node's clock
//! once, so every report it sends stands while the test runs.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::{Duration, UNIX_EPOCH};

use peppygen::fixtures::harness::{Config, Mocks};
use peppygen::mock::deps::lift_motion::move_lift::{FailureKind, ResultResponseData};
use peppygen::mock::deps::lift_state::describe_lift::ResponseData;
use peppygen::mock::deps::lift_state::lift_states;
use peppylib::testing::HarnessClock;
use serde_json::{Value, json};

const PANEL_PORT: u16 = 18640;

/// botshare's platform: two OpenArm arms on its lift, on a mobile base.
const PLATFORM: &str = "botshare_openarm_v2";

/// The node's clock, which the test sets once.
const T0_NS: u64 = 1_800_000_000_000_000_000;

/// The platform's lift as its backbone describes it: 0 to 0.350 m at 0.018 m/s, its
/// named states at both limits and between them, 0.175 m apart.
const LOWER_M: f64 = 0.0;
const MIDDLE_M: f64 = 0.175;
const UPPER_M: f64 = 0.35;
const MAX_VELOCITY_M_S: f64 = 0.018;

/// How long the test waits for a goal, or for the panel to show what it awaits.
const WAIT: Duration = Duration::from_secs(10);
/// How long the lift_motion slot carries no goal to count as silent.
const SILENCE: Duration = Duration::from_millis(400);

fn platform_lift() -> ResponseData {
    let named = |name: &str, joint_position| {
        peppygen::consumed_services::lift_state::describe_lift::ResponseDataNamedStatesItem {
            name: name.to_owned(),
            joint_position,
        }
    };
    ResponseData::new(
        "lift".to_owned(),
        "lift_joint".to_owned(),
        LOWER_M,
        UPPER_M,
        MAX_VELOCITY_M_S,
        800.0,
        vec![
            named("L1000", LOWER_M),
            named("L1175", MIDDLE_M),
            named("L1350", UPPER_M),
        ],
        MIDDLE_M,
    )
}

/// The lift reports that it stands at `joint_position` (m), at rest.
async fn lift_at(mocks: &Mocks, joint_position: f64) -> peppygen::Result<()> {
    lift_state(mocks)
        .lift_states
        .publish(&lift_states::Message {
            timestamp: UNIX_EPOCH + Duration::from_nanos(T0_NS),
            joint_position,
            joint_velocity: 0.0,
        })
        .await
}

fn lift_state(mocks: &Mocks) -> &peppygen::mock::deps::lift_state::Mock {
    mocks
        .deps
        .lift_state
        .as_ref()
        .expect("the lift_state slot is bound")
}

/// The page's controls with every axis of the base at rest and the lift's at `lift`,
/// acting on the count `change`.
fn lift_control(lift: f64, change: &Value) -> String {
    json!({ "cmd": "drive_controls", "x": 0, "y": 0, "turn": 0, "lift": lift, "change": change })
        .to_string()
}

/// The robot-frame pose of the joint target of the arm `name` that `snapshot` shows.
fn pose_of(snapshot: &Value, name: &str) -> Vec<f64> {
    helpers::arm(snapshot, name)["arm"]["pose"]
        .as_array()
        .expect("a pose")
        .iter()
        .map(|value| value.as_f64().expect("a number"))
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_lift_places_the_arms_and_a_held_step_goes_one_goal_at_a_time() -> peppygen::Result<()>
{
    let (harness, mut mocks, _fault) = helpers::boot(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        clock: HarnessClock::Consumer,
        ..Config::default()
    })
    .await?;
    harness.clock.tick(T0_NS).await?;
    lift_state(&mocks)
        .describe_lift
        .enqueue_response(platform_lift())?;
    helpers::name_model(&mocks.deps.robot_identity, PLATFORM).await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;

    // Before the lift's first lift_states the arms take no place. The drive controls
    // tell the count of the base's pair once it pairs; the mocked base sends no
    // drive_states.
    let unplaced = ws
        .snapshot_until(WAIT, "the base paired", |snapshot| {
            snapshot["drive"]["line"] == "not_reporting"
        })
        .await;
    for name in ["left_arm", "right_arm"] {
        let arm = &helpers::arm(&unplaced, name)["arm"];
        assert_eq!(
            (&arm["pose"], &arm["pos_bounds"], &arm["orientation"]),
            (&Value::Null, &Value::Null, &Value::Null),
            "{name}"
        );
    }
    assert_eq!(unplaced["drive"]["rest_band"], json!(0.05));
    let change = unplaced["drive"]["change"].clone();

    // The lift at its lower limit places the arms; at its top it raises them by its
    // travel.
    lift_at(&mocks, LOWER_M).await?;
    let lowest = ws
        .snapshot_until(WAIT, "the arms placed", |snapshot| {
            !helpers::arm(snapshot, "left_arm")["arm"]["pose"].is_null()
        })
        .await;
    lift_at(&mocks, UPPER_M).await?;
    let raised = ws
        .snapshot_until(WAIT, "the arms raised", |snapshot| {
            let pose = &helpers::arm(snapshot, "left_arm")["arm"]["pose"];
            pose[2].as_f64() != helpers::arm(&lowest, "left_arm")["arm"]["pose"][2].as_f64()
        })
        .await;
    for name in ["left_arm", "right_arm"] {
        let mut expected = pose_of(&lowest, name);
        expected[2] += UPPER_M;
        let pose = pose_of(&raised, name);
        assert!(
            pose.iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-9),
            "{name}: {pose:?}, the lowest pose raised {expected:?}"
        );
    }

    // From the lower limit, a held step up goes to the middle named state, one goal at
    // a time. The press waits for the arms to stand lowered again: a press while the
    // node holds the lift at its top has no step up left and stops the held step.
    lift_at(&mocks, LOWER_M).await?;
    ws.snapshot_until(WAIT, "the arms lowered", |snapshot| {
        helpers::arm(snapshot, "left_arm")["arm"]["pose"]
            == helpers::arm(&lowest, "left_arm")["arm"]["pose"]
    })
    .await;
    ws.send_text(&lift_control(1.0, &change))
        .await
        .expect("send drive_controls");
    let lift_motion = mocks
        .deps
        .lift_motion
        .as_mut()
        .expect("the lift_motion slot is bound");
    let goal = lift_motion.move_lift.next_goal(WAIT).await?;
    assert_eq!(
        (
            goal.request.joint_position,
            goal.request.duration_s,
            goal.request.settle_tolerance_m,
            goal.request.settle_timeout_s
        ),
        (MIDDLE_M, 0.0, 0.002, MIDDLE_M / MAX_VELOCITY_M_S)
    );
    let running = goal.accept().await?;
    ws.snapshot_until(WAIT, "the step raising the lift", |snapshot| {
        snapshot["drive"]["lift_line"] == "raising"
            && snapshot["drive"]["lift_target"] == json!(MIDDLE_M)
    })
    .await;
    assert!(
        lift_motion.move_lift.next_goal(SILENCE).await.is_err(),
        "one goal at a time while held"
    );

    // Released, the node cancels the running goal.
    ws.send_text(&lift_control(0.0, &change))
        .await
        .expect("send drive_controls");
    tokio::time::timeout(WAIT, running.cancel_signal())
        .await
        .expect("the release cancels the goal");
    running
        .complete_cancelled(
            "cancelled by its caller",
            &ResultResponseData::new(0.02, 1.0),
        )
        .await?;
    ws.snapshot_until(WAIT, "the cancelled step ended", |snapshot| {
        snapshot["drive"]["lift_line"].is_null()
    })
    .await;

    // A step the lift refuses for another leader's stream shows why, and sends nothing
    // more while held.
    ws.send_text(&lift_control(1.0, &change))
        .await
        .expect("send drive_controls");
    let why = "another leader of drive_link drives the base";
    lift_motion
        .move_lift
        .next_goal(WAIT)
        .await?
        .refuse(FailureKind::LeaderStreaming, why)
        .await?;
    let refused = ws
        .snapshot_until(WAIT, "the refused step", |snapshot| {
            snapshot["drive"]["lift_line"] == "refused"
        })
        .await;
    assert_eq!(
        refused["drive"]["lift_why"],
        json!(format!("leader_streaming: {why}"))
    );
    assert!(
        lift_motion.move_lift.next_goal(SILENCE).await.is_err(),
        "nothing more while the refused step is held"
    );

    harness.shutdown().await
}
