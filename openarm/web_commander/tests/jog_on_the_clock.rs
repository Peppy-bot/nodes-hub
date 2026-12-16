//! The joint jog and the setpoint stream step on the instance's clock, and the
//! panel's snapshot on the machine's. Bound to a simulated domain that ticks at
//! 20 Hz, a held jog advances one acceleration-limited step per command period
//! of simulated time, so its target moves by the jog's speed cap per simulated
//! second, and the stream sends one setpoint per command period of simulated
//! time, stamped with the tick that reached it. While the domain sends no tick
//! the target stands and nothing streams, and the snapshot still comes. A tick
//! that takes the domain back ends the jog with no tick after it.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::ops::RangeInclusive;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

/// One command period of simulated time.
const COMMAND_PERIOD_NS: u64 = NANOS_PER_SECOND / COMMAND_RATE_HZ as u64;

/// The ticks of the simulated domain in one simulated second.
const TICKS_PER_SECOND: u64 = 20;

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

/// How far a setpoint's joint may lie from a target the test computes.
const JOINT_TOLERANCE: f64 = 1e-9;

/// The gripper opening the panel sends after the arm target.
const BARRIER_OPENING: f64 = 0.3;

/// The jogged joint the follower measures once the domain went back, away from
/// every target of the jog.
const RESTARTED_JOINT: f64 = -0.2;

/// The snapshots read while the domain sends no tick.
const STANDING_SNAPSHOTS: usize = 3;

/// How long a test waits for a setpoint, and for a snapshot to show a target.
const SETPOINT_BUDGET: Duration = Duration::from_secs(10);
const SNAPSHOT_BUDGET: Duration = Duration::from_secs(10);

/// The simulated time the domain has passed at its `tick`-th tick after the
/// first.
fn passed_ns(tick: u64) -> u64 {
    tick * NANOS_PER_SECOND / TICKS_PER_SECOND
}

/// The command steps the node has taken once `passed_ns` of simulated time
/// passed: one per command period.
fn steps_by(passed_ns: u64) -> u64 {
    passed_ns / COMMAND_PERIOD_NS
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

/// The left arm's target joints in `snapshot`.
fn left_target(snapshot: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(helpers::arm(snapshot, "left_arm")["arm"]["joints"].clone())
        .expect("the snapshot holds the left arm's target joints")
}

/// Reads snapshots until one shows the left arm's target with the jogged joint
/// at `joint` and every other joint at [`START`], and answers its jogged joint.
async fn target_reaches(ws: &mut helpers::WsClient, joint: f64) -> f64 {
    let expected = pose_with_jogged(joint);
    let snapshot = ws
        .snapshot_until(SNAPSHOT_BUDGET, "the jogged target", |s| {
            helpers::approx_eq(&left_target(s), &expected)
        })
        .await;
    left_target(&snapshot)[JOGGED]
}

/// Reads the left arm's next setpoint and checks that it carries the stamp of
/// the tick at `tick_ns`, the tick whose step streamed it, and holds the jogged
/// joint within `jogged` and every other joint at [`START`]. The stream and the
/// jog step side by side, so a setpoint holds the target of any step between
/// the tick before and this one.
async fn next_setpoint_is_of_tick(mocks: &mut Mocks, tick_ns: u64, jogged: RangeInclusive<f64>) {
    let setpoint = tokio::time::timeout(
        SETPOINT_BUDGET,
        mocks.pairings.left_arm.joint_setpoints.next(),
    )
    .await
    .expect("each step of the stream sends a setpoint")
    .expect("the setpoint subscription reads")
    .expect("the setpoint subscription is open");
    assert_eq!(
        setpoint.timestamp,
        UNIX_EPOCH + Duration::from_nanos(tick_ns),
        "each setpoint carries the stamp of the tick whose step streamed it"
    );
    let joint = setpoint.positions[JOGGED];
    let reached = jogged.start() - JOINT_TOLERANCE..=jogged.end() + JOINT_TOLERANCE;
    assert!(
        reached.contains(&joint)
            && helpers::approx_eq(&setpoint.positions, &pose_with_jogged(joint)),
        "a setpoint holds the jogged target, within {jogged:?}: {:?}",
        setpoint.positions
    );
}

/// Publishes a measured state of the left arm, at `joints`, and of its gripper.
async fn measure_left_arm(mocks: &Mocks, joints: [f64; 7]) -> peppygen::Result<()> {
    mocks
        .observed
        .observed_left_arm
        .joint_states
        .publish(&joint_states::Message {
            timestamp: SystemTime::now(),
            positions: joints.to_vec(),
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
        .await
}

/// Waits until the panel shows the left arm and its gripper measured, enables the
/// arm, and waits until the panel shows it enabled.
async fn enable_left_arm(ws: &mut helpers::WsClient) {
    ws.snapshot_until(SNAPSHOT_BUDGET, "left arm measured", |s| {
        let left = helpers::arm(s, "left_arm");
        !left["arm"]["feedback"].is_null() && !left["gripper"]["feedback"].is_null()
    })
    .await;
    ws.send_text(r#"{"cmd":"set_enabled","arm":"left_arm","on":true}"#)
        .await
        .expect("send set_enabled");
    ws.snapshot_until(SNAPSHOT_BUDGET, "left arm enabled", |s| {
        helpers::arm(s, "left_arm")["enabled"] == true
    })
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_held_jog_and_its_stream_step_on_simulated_time_and_end_when_it_goes_back()
-> peppygen::Result<()> {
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

    measure_left_arm(&mocks, START).await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    enable_left_arm(&mut ws).await;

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

    // The first tick passes no time, so no step streams. Each later tick
    // streams one setpoint per command step it reached. The test waits for
    // them, and for the owner's target to take the same steps, before it sends
    // the next tick: a setpoint carries the stamp of the newest tick, and a
    // loop with more steps to take than 100 ms of simulated time holds takes
    // one step for them all.
    harness.clock.tick(FIRST_TICK_NS).await?;
    let mut targets = Vec::new();
    for tick in 1..=LAST_TICK {
        let tick_ns = FIRST_TICK_NS + passed_ns(tick);
        let (before, reached) = (steps_by(passed_ns(tick - 1)), steps_by(passed_ns(tick)));
        let (from, to) = (
            jogged_joint(&params, before),
            jogged_joint(&params, reached),
        );
        harness.clock.tick(tick_ns).await?;
        for _ in before..reached {
            next_setpoint_is_of_tick(&mut mocks, tick_ns, from..=to).await;
        }
        targets.push(target_reaches(&mut ws, to).await);
    }
    // The jogged joint of each tick's target, from the tick after the first.
    let target_at = |tick: u64| targets[(tick - 1) as usize];
    let (cruising, last) = (target_at(CRUISING_TICK), target_at(LAST_TICK));
    assert!(
        (last - cruising - params.joint_jog_velocity_rad_s).abs() < JOINT_TOLERANCE,
        "one simulated second at speed moves the joint by its speed cap: {cruising} to {last}"
    );

    // The snapshot steps on the machine's clock, so it comes while the domain
    // sends no tick, and shows the target standing.
    for _ in 0..STANDING_SNAPSHOTS {
        let snapshot = ws
            .next_snapshot(SNAPSHOT_BUDGET, "a standing snapshot")
            .await;
        assert!(
            helpers::approx_eq(&left_target(&snapshot), &pose_with_jogged(last)),
            "the target stands while no tick comes: {:?}",
            left_target(&snapshot)
        );
    }
    // Nothing streamed while no tick came: the next setpoint is the step of
    // the next tick.
    let next_tick_ns = FIRST_TICK_NS + passed_ns(LAST_TICK) + COMMAND_PERIOD_NS;
    let next_target = jogged_joint(&params, steps_by(passed_ns(LAST_TICK)) + 1);
    harness.clock.tick(next_tick_ns).await?;
    next_setpoint_is_of_tick(&mut mocks, next_tick_ns, last..=next_target).await;

    // The domain goes back, as when its simulation starts over, and sends no tick
    // after that one: the deadman drops and the measured poses of before are gone.
    harness.clock.tick(FIRST_TICK_NS).await?;
    ws.snapshot_until(SNAPSHOT_BUDGET, "the deadman dropped", |s| {
        let left = helpers::arm(s, "left_arm");
        left["enabled"] == false
            && left["arm"]["feedback"].is_null()
            && left["gripper"]["feedback"].is_null()
    })
    .await;
    // No setpoint comes at the next step, and once enabled again the arm streams
    // from the pose measured since.
    harness
        .clock
        .tick(FIRST_TICK_NS + COMMAND_PERIOD_NS)
        .await?;
    measure_left_arm(&mocks, pose_with_jogged(RESTARTED_JOINT)).await?;
    enable_left_arm(&mut ws).await;
    let enabled_tick_ns = FIRST_TICK_NS + 2 * COMMAND_PERIOD_NS;
    harness.clock.tick(enabled_tick_ns).await?;
    next_setpoint_is_of_tick(
        &mut mocks,
        enabled_tick_ns,
        RESTARTED_JOINT..=RESTARTED_JOINT,
    )
    .await;

    harness.shutdown().await
}
