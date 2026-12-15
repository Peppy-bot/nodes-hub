//! The joint jog steps on the instance's clock. Bound to a simulated domain that
//! ticks at 60 Hz, a held jog advances one acceleration-limited step per
//! command period of simulated time, so its setpoint moves by the jog's speed
//! cap per simulated second, and it stands while the domain sends no tick.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::{Duration, SystemTime};

use peppygen::Parameters;
use peppygen::fixtures::harness::{Config, Mocks};
use peppygen::paired_topics::observed_left_arm::joint_states;
use peppygen::paired_topics::observed_left_gripper::gripper_states;
use peppylib::testing::HarnessClock;

const PANEL_PORT: u16 = 18635;

/// The command rate the launchers give the panel
/// (launchers-hub openarm/fragments/web_commander.json5).
const COMMAND_RATE_HZ: u32 = 100;

const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// The ticks of the simulated domain in one simulated second.
const TICKS_PER_SECOND: u64 = 60;

/// The domain's first tick, which passes no simulated time.
const FIRST_TICK_NS: u64 = 1_000 * NANOS_PER_SECOND;

/// The tick by which the jog is at its speed cap, half a simulated second in,
/// and the tick one simulated second later.
const CRUISING_TICK: u64 = TICKS_PER_SECOND / 2;
const LAST_TICK: u64 = CRUISING_TICK + TICKS_PER_SECOND;

/// The left arm's measured pose, which the streamed setpoint starts from.
const START: [f64; 7] = [-2.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0];

/// The jogged joint, and its target at the far side of its range: far enough
/// that the jog never brakes within the test.
const JOGGED: usize = 0;
const JOGGED_TARGET: f64 = 1.0;

/// The gripper opening the panel sends after the arm target.
const BARRIER_OPENING: f64 = 0.3;

/// The setpoints read after the last tick, a fifth of a second of the stream.
const STANDING_SETPOINTS: usize = 20;

/// How long a test waits for the stream to carry an expected setpoint.
const SETPOINT_BUDGET: Duration = Duration::from_secs(10);

/// The simulated time the domain has passed at its `tick`-th tick after the
/// first.
fn passed_ns(tick: u64) -> u64 {
    tick * NANOS_PER_SECOND / TICKS_PER_SECOND
}

/// The command steps the node has taken once `passed_ns` of simulated time
/// passed: one per command period.
fn steps_by(passed_ns: u64) -> u64 {
    passed_ns / (NANOS_PER_SECOND / u64::from(COMMAND_RATE_HZ))
}

/// The jogged joint after `steps` command steps from rest: each step raises its
/// speed by the acceleration cap times the period, up to the speed cap, and
/// moves it by its speed times the period.
fn jogged_joint(params: &Parameters, steps: u64) -> f64 {
    let period_s = 1.0 / f64::from(params.command_rate_hz);
    (0..steps)
        .fold((START[JOGGED], 0.0_f64), |(joint, speed), _| {
            let speed = (speed + params.joint_jog_acceleration_rad_s2 * period_s)
                .min(params.joint_jog_velocity_rad_s);
            (joint + speed * period_s, speed)
        })
        .0
}

/// [`START`] with the jogged joint at `joint`.
fn pose_with_jogged(joint: f64) -> [f64; 7] {
    let mut pose = START;
    pose[JOGGED] = joint;
    pose
}

/// Reads the left arm's streamed setpoints until one holds the jogged joint at
/// `joint` and every other joint at [`START`], and answers its jogged joint.
async fn setpoint_reaches(mocks: &mut Mocks, joint: f64) -> f64 {
    let expected = pose_with_jogged(joint);
    let deadline = tokio::time::Instant::now() + SETPOINT_BUDGET;
    let mut last = None;
    loop {
        let Ok(received) =
            tokio::time::timeout_at(deadline, mocks.pairings.left_arm.joint_setpoints.next()).await
        else {
            panic!("no setpoint held {expected:?} within {SETPOINT_BUDGET:?}; last: {last:?}");
        };
        let setpoint = received
            .expect("the setpoint subscription reads")
            .expect("the setpoint subscription is open");
        if helpers::approx_eq(&setpoint.positions, &expected) {
            return setpoint.positions[JOGGED];
        }
        last = Some(setpoint.positions);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_jog_moves_its_cap_per_simulated_second() -> peppygen::Result<()> {
    let params = Parameters {
        command_rate_hz: COMMAND_RATE_HZ,
        ..helpers::test_parameters(PANEL_PORT)
    };
    let (harness, mut mocks) = helpers::start(Config {
        parameters: Some(params.clone()),
        clock: HarnessClock::Consumer,
        ..Config::default()
    })
    .await?;

    mocks
        .observed
        .observed_left_arm
        .joint_states
        .publish(&joint_states::Message {
            timestamp: SystemTime::now(),
            positions: START.to_vec(),
            velocities: Vec::new(),
            efforts: Vec::new(),
        })
        .await?;
    mocks
        .observed
        .observed_left_gripper
        .gripper_states
        .publish(&gripper_states::Message {
            timestamp: SystemTime::now(),
            opening: 0.5,
            effort: 0.0,
            max_effort: 0.0,
        })
        .await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    ws.snapshot_until(Duration::from_secs(10), "left arm measured", |s| {
        let left = helpers::arm(s, "left_arm");
        !left["arm"]["feedback"].is_null() && !left["gripper"]["feedback"].is_null()
    })
    .await;
    ws.send_text(r#"{"cmd":"set_enabled","arm":"left_arm","on":true}"#)
        .await
        .expect("send set_enabled");
    ws.snapshot_until(Duration::from_secs(10), "left arm enabled", |s| {
        helpers::arm(s, "left_arm")["enabled"] == true
    })
    .await;

    // The panel reduces its commands in order, so a snapshot that shows the
    // gripper opening sent after the arm target shows the jog armed.
    let jog = serde_json::json!({
        "cmd": "set_arm_target",
        "arm": "left_arm",
        "joints": pose_with_jogged(JOGGED_TARGET),
    });
    ws.send_text(&jog.to_string())
        .await
        .expect("send set_arm_target");
    let barrier = serde_json::json!({
        "cmd": "set_gripper_target",
        "arm": "left_arm",
        "position": BARRIER_OPENING,
    });
    ws.send_text(&barrier.to_string())
        .await
        .expect("send set_gripper_target");
    ws.snapshot_until(Duration::from_secs(10), "the jog armed", |s| {
        helpers::arm(s, "left_arm")["gripper"]["position"].as_f64() == Some(BARRIER_OPENING)
    })
    .await;

    // The first tick passes no time, so the enabled arm streams its held
    // setpoint before any step. Each tick waits for the steps it reached: a
    // tick that lands before the node took the steps of the tick before it
    // skips them.
    let mut streamed = Vec::new();
    for tick in 0..=LAST_TICK {
        harness.clock.tick(FIRST_TICK_NS + passed_ns(tick)).await?;
        let joint = jogged_joint(&params, steps_by(passed_ns(tick)));
        streamed.push(setpoint_reaches(&mut mocks, joint).await);
    }
    let (cruising, last) = (
        streamed[CRUISING_TICK as usize],
        streamed[LAST_TICK as usize],
    );
    assert!(
        (last - cruising - params.joint_jog_velocity_rad_s).abs() < 1e-9,
        "one simulated second at speed moves the joint by its speed cap: {cruising} to {last}"
    );

    for _ in 0..STANDING_SETPOINTS {
        let setpoint = tokio::time::timeout(
            SETPOINT_BUDGET,
            mocks.pairings.left_arm.joint_setpoints.next(),
        )
        .await
        .expect("the enabled arm streams")?
        .expect("the setpoint subscription is open");
        assert!(
            helpers::approx_eq(&setpoint.positions, &pose_with_jogged(last)),
            "the setpoint stands while no tick comes: {:?}",
            setpoint.positions
        );
    }

    harness.shutdown().await
}
