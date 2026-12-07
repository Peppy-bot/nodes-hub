//! The drive controls of a robot that stands on a mobile base, botshare's platform, on a
//! mocked base: the panel lays the controls out from the limits that the base's
//! drive_states give (a sideways stick or none), the page's controls stream setpoints
//! within those limits at each 0.05 s step of the node's clock, and each release (a page
//! silent for 0.25 s, every control at rest, a closed socket) ends the stream with the
//! release burst, zeros every 0.05 s for 0.25 s, then nothing. The panel names the hold of
//! a base that does not follow. The test ticks the node's clock.
//!
//! One booting test per binary: `limits::init_limits` is once-per-process.

mod helpers;

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::pairings::base::{drive_setpoints, drive_states};
use peppygen::paired_topics::base::drive_states::{
    MessageAngularLimits, MessageLinearLimits, MessagePose, MessageTwist,
};
use peppylib::testing::HarnessClock;
use serde_json::{Value, json};

const PANEL_PORT: u16 = 18639;

/// botshare's platform: two OpenArm arms on a mobile base.
const PLATFORM: &str = "botshare_openarm_v2";

/// The node's clock as the test runs it: at `T0_NS` first, then one step of the stream,
/// 0.05 s, at a time.
const T0_NS: u64 = 1_800_000_000_000_000_000;
const STEP_NS: u64 = 50_000_000;
/// When the mock base's odometry started, on its clock (s).
const ODOMETRY_START_S: u64 = 1_799_999_000;

/// How long the test waits for a setpoint or for the panel to be told.
const RECV_TIMEOUT: Duration = Duration::from_secs(10);
/// How long the base slot carries nothing to count as silent.
const SILENCE: Duration = Duration::from_millis(400);
/// How long the test waits for the panel's next snapshot, which comes at 10 Hz.
const SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(5);

/// The ranges of the limits the mock base gives in its drive_states: along x, along y and
/// of its turn.
#[derive(Clone, Copy)]
struct Ranges {
    x: [f64; 2],
    y: [f64; 2],
    turn: [f64; 2],
}

/// A differential base: forward to 0.5 m/s and back to 0.2 m/s, the turn to 1 rad/s
/// counterclockwise and 0.8 rad/s clockwise.
const DIFFERENTIAL: Ranges = Ranges {
    x: [-0.2, 0.5],
    y: [0.0, 0.0],
    turn: [-0.8, 1.0],
};
/// The differential base's ranges, and sideways too.
const HOLONOMIC: Ranges = Ranges {
    y: [-0.3, 0.4],
    ..DIFFERENTIAL
};
const STILL: [f64; 3] = [0.0; 3];

/// The limits a drive_states gives for `ranges`. Each axis that moves accelerates and
/// decelerates at 1, rests within 0.01 and has no deadband; one whose range is 0 to 0 has
/// each of these 0.
fn limits(ranges: Ranges) -> (MessageLinearLimits, MessageAngularLimits) {
    let moves = |[min, max]: [f64; 2]| if min == 0.0 && max == 0.0 { 0.0 } else { 1.0 };
    let Ranges { x, y, turn } = ranges;
    (
        MessageLinearLimits {
            min_velocity: [x[0], y[0]],
            max_velocity: [x[1], y[1]],
            max_acceleration: [moves(x), moves(y)],
            max_deceleration: [moves(x), moves(y)],
            deadband: [0.0, 0.0],
            rest_velocity: [0.01 * moves(x), 0.01 * moves(y)],
        },
        MessageAngularLimits {
            min_rate: turn[0],
            max_rate: turn[1],
            max_acceleration: moves(turn),
            max_deceleration: moves(turn),
            deadband: 0.0,
            rest_rate: 0.01 * moves(turn),
        },
    )
}

/// A drive_states of a resting, standing base that says `follow_state`, stamped
/// `timestamp`, with the limits of `ranges`.
fn states_at(timestamp: SystemTime, ranges: Ranges, follow_state: &str) -> drive_states::Message {
    let (linear_limits, angular_limits) = limits(ranges);
    drive_states::Message {
        timestamp,
        odometry_start_timestamp: UNIX_EPOCH + Duration::from_secs(ODOMETRY_START_S),
        frame: "odom".into(),
        child_frame: "base_footprint".into(),
        pose: MessagePose {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
        twist: MessageTwist {
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        },
        mode: "standing".into(),
        parts_within_footprint: true,
        linear_limits,
        angular_limits,
        follow_state: follow_state.into(),
    }
}

/// The node's clock, which the test ticks.
struct TestClock<'h> {
    harness: &'h Harness,
    now_ns: u64,
}

impl<'h> TestClock<'h> {
    async fn start(harness: &'h Harness) -> peppygen::Result<Self> {
        harness.clock.tick(T0_NS).await?;
        Ok(Self {
            harness,
            now_ns: T0_NS,
        })
    }

    fn now(&self) -> SystemTime {
        UNIX_EPOCH + Duration::from_nanos(self.now_ns)
    }

    /// Moves the clock one step of the stream on.
    async fn step(&mut self) -> peppygen::Result<()> {
        self.now_ns += STEP_NS;
        self.harness.clock.tick(self.now_ns).await
    }
}

/// What the panel shows of the drive controls of a standing base, after `change` changes
/// of its pair, which drives `sideways` or not, its line `line`, with no step of the lift
/// held and control_core's rest band.
fn drive_status(change: u64, sideways: bool, line: &str) -> Value {
    json!({
        "change": change,
        "sideways": sideways,
        "line": line,
        "mode": "standing",
        "why": null,
        "lift_line": null,
        "lift_target": null,
        "lift_why": null,
        "rest_band": 0.05,
    })
}

/// Reads the panel's snapshots until its drive controls show `expected`, the mock base
/// reporting meanwhile, stamped now, `follow_state`, with its limits of `ranges`.
async fn told(
    ws: &mut helpers::WsClient,
    mocks: &Mocks,
    clock: &TestClock<'_>,
    ranges: Ranges,
    follow_state: &str,
    expected: Value,
) -> peppygen::Result<()> {
    let deadline = tokio::time::Instant::now() + RECV_TIMEOUT;
    loop {
        mocks
            .pairings
            .base
            .drive_states
            .publish(&states_at(clock.now(), ranges, follow_state))
            .await?;
        let snapshot = ws.next_snapshot(SNAPSHOT_TIMEOUT, "drive status").await;
        if snapshot["drive"] == expected {
            return Ok(());
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the panel never shows {expected}; it shows {}",
            snapshot["drive"]
        );
    }
}

/// The page's drive controls at `x`, `y` and `turn`, its control of the lift at rest,
/// acting on the count `change`.
fn controls(x: f64, y: f64, turn: f64, change: u64) -> String {
    json!({ "cmd": "drive_controls", "x": x, "y": y, "turn": turn, "lift": 0, "change": change })
        .to_string()
}

async fn next_setpoint(mocks: &mut Mocks) -> peppygen::Result<drive_setpoints::Message> {
    Ok(
        tokio::time::timeout(RECV_TIMEOUT, mocks.pairings.base.drive_setpoints.next())
            .await
            .expect("a setpoint arrives")?
            .expect("the base slot's subscription is open"),
    )
}

async fn assert_silent(mocks: &mut Mocks) {
    assert!(
        tokio::time::timeout(SILENCE, mocks.pairings.base.drive_setpoints.next())
            .await
            .is_err(),
        "the base slot must stay silent"
    );
}

/// Asserts that `setpoint` asks for `linear` and `angular` in the robot frame at the
/// latest time, within the limits of `ranges`.
fn assert_setpoint(
    setpoint: &drive_setpoints::Message,
    (linear, angular): ([f64; 3], [f64; 3]),
    ranges: Ranges,
) {
    assert_eq!(
        (setpoint.frame.as_deref(), setpoint.timestamp),
        (None, None),
        "the robot frame at the latest time"
    );
    assert_eq!(
        (setpoint.linear_velocity, setpoint.angular_velocity),
        (linear, angular)
    );
    let [x, y, z] = setpoint.linear_velocity;
    let [roll, pitch, turn] = setpoint.angular_velocity;
    let within = |[min, max]: [f64; 2], value: f64| (min..=max).contains(&value);
    assert!(within(ranges.x, x), "{setpoint:?}");
    assert!(within(ranges.y, y), "{setpoint:?}");
    assert!(within(ranges.turn, turn), "{setpoint:?}");
    assert_eq!([z, roll, pitch], [0.0; 3], "{setpoint:?}");
}

/// Asserts that the next `count` setpoints, each a step of the clock after the one before,
/// the first without a step, are zeros.
async fn assert_zeros(
    mocks: &mut Mocks,
    clock: &mut TestClock<'_>,
    count: usize,
    ranges: Ranges,
) -> peppygen::Result<()> {
    for zero in 0..count {
        if zero > 0 {
            clock.step().await?;
        }
        assert_setpoint(&next_setpoint(mocks).await?, (STILL, STILL), ranges);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_drive_controls_lead_the_base_within_its_limits_and_release_it() -> peppygen::Result<()>
{
    let (harness, mut mocks, _fault) = helpers::boot(Config {
        parameters: Some(helpers::test_parameters(PANEL_PORT)),
        clock: HarnessClock::Consumer,
        ..Config::default()
    })
    .await?;
    let mut clock = TestClock::start(&harness).await?;
    helpers::name_model(&mocks.deps.robot_identity, PLATFORM).await?;
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;

    // The base drives no sideways: the panel lays out no sideways stick.
    told(
        &mut ws,
        &mocks,
        &clock,
        DIFFERENTIAL,
        "following",
        drive_status(1, false, "following"),
    )
    .await?;
    // Forward at half, full left and full clockwise: half of forward's limit, the
    // clockwise turn's limit, and no y. The report arrives before the clock moves, so it
    // stands from now until 0.25 s pass with none.
    ws.send_text(&controls(0.5, 1.0, -1.0, 1))
        .await
        .expect("send drive_controls");
    let held = ([0.25, 0.0, 0.0], [0.0, 0.0, -0.8]);
    assert_setpoint(&next_setpoint(&mut mocks).await?, held, DIFFERENTIAL);
    for _ in 0..5 {
        clock.step().await?;
        assert_setpoint(&next_setpoint(&mut mocks).await?, held, DIFFERENTIAL);
    }
    // The page goes silent: past 0.25 s from its report, the release burst, six zeros
    // 0.05 s apart, then nothing.
    clock.step().await?;
    assert_zeros(&mut mocks, &mut clock, 6, DIFFERENTIAL).await?;
    for _ in 0..3 {
        clock.step().await?;
    }
    assert_silent(&mut mocks).await;

    // The base drives sideways now: the panel lays out the sideways stick, and the same
    // deflection asks for the leftward limit.
    told(
        &mut ws,
        &mocks,
        &clock,
        HOLONOMIC,
        "following",
        drive_status(1, true, "following"),
    )
    .await?;
    ws.send_text(&controls(0.5, 1.0, -1.0, 1))
        .await
        .expect("send drive_controls");
    let sideways = ([0.25, 0.4, 0.0], [0.0, 0.0, -0.8]);
    assert_setpoint(&next_setpoint(&mut mocks).await?, sideways, HOLONOMIC);
    clock.step().await?;
    assert_setpoint(&next_setpoint(&mut mocks).await?, sideways, HOLONOMIC);
    // Every control at rest: the release burst at once, then nothing.
    ws.send_text(&controls(0.0, 0.0, 0.0, 1))
        .await
        .expect("send drive_controls");
    assert_zeros(&mut mocks, &mut clock, 6, HOLONOMIC).await?;
    clock.step().await?;
    assert_silent(&mut mocks).await;

    // The panel's socket closes while its controls drive the base: the release burst,
    // then nothing.
    told(
        &mut ws,
        &mocks,
        &clock,
        HOLONOMIC,
        "following",
        drive_status(1, true, "following"),
    )
    .await?;
    ws.send_text(&controls(1.0, 0.0, 0.0, 1))
        .await
        .expect("send drive_controls");
    assert_setpoint(
        &next_setpoint(&mut mocks).await?,
        ([0.5, 0.0, 0.0], STILL),
        HOLONOMIC,
    );
    drop(ws);
    assert_zeros(&mut mocks, &mut clock, 6, HOLONOMIC).await?;
    clock.step().await?;
    assert_silent(&mut mocks).await;

    // A robot stop holds the base: the panel names the hold, and controls the page
    // reports stream nothing.
    let mut ws = helpers::WsClient::connect(PANEL_PORT).await;
    told(
        &mut ws,
        &mocks,
        &clock,
        HOLONOMIC,
        "robot_stop",
        drive_status(1, true, "robot_stop"),
    )
    .await?;
    ws.send_text(&controls(1.0, 0.0, 0.0, 1))
        .await
        .expect("send drive_controls");
    clock.step().await?;
    assert_silent(&mut mocks).await;

    harness.shutdown().await
}
