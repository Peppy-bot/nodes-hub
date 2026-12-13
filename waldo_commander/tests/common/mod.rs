//! The rig the harness tests drive: waldo_commander with one surface of the
//! hands and one of the stick, one robot, alpha, whose backbone
//! pairs into its left arm, left gripper and base slots and serves its robot
//! stop, control_core's scripted fleet served on the fleet mock of the
//! harness, the node its client, and alpha's stop on its robot_stop mock.
//! The generated harness binds each robot_stop mock outside any copy, so
//! alpha is the backbone's instance id, as a robot launched outside any copy
//! is named, and the fleet lists it under that name.

#![allow(dead_code)]

use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use control_core::test_support::fleet::{
    ScriptedFleet, ScriptedLease, ScriptedRobot, ScriptedStack,
};
use peppygen::fixtures::emitted_topics::robots::robots::Message as Robots;
use peppygen::fixtures::harness::{Config, DepMocks, Harness, Mocks, PairingMocks, PeerMemberSpec};
use peppygen::mock::deps::hand_targets::targets::Message as Target;
use peppygen::mock::deps::{drive_targets, hand_targets, robot_stop};
use peppygen::mock::pairings::left_arm::pose_setpoints::{
    Message as PoseSetpoint, Subscription as PoseSetpoints,
};
use peppygen::mock::pairings::left_arm::pose_states::{
    Message as PoseState, Publisher as PoseStates,
};
use peppygen::mock::pairings::{base, left_arm, left_gripper};
use peppylib::testing::HarnessClock;
use tokio::sync::oneshot;
use tokio::time::timeout;

/// How long a test waits for anything the node sends.
pub const BUDGET: Duration = Duration::from_secs(20);
/// How long a mock waits for the next request of the node.
const IDLE: Duration = Duration::from_secs(3600);
/// How often the mocks stream, the surface its targets and the arm its
/// measured poses: at 100 Hz, as the node ticks.
const PERIOD: Duration = Duration::from_millis(10);

/// The robot, as the node names a backbone outside any copy.
pub const ALPHA: &str = "alpha";
/// The name of the leases of the hands and the stick, and the reason of
/// their stops.
pub const LEASE_NAME: &str = "driven by an operator";
/// The measured position of alpha's grasp point, which a release burst
/// streams.
pub const MEASURED: [f64; 3] = [0.25, 0.1, 0.2];
pub const UPRIGHT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];
/// Where the surface puts the left hand's target.
pub const TARGET_AT: [f64; 3] = [0.3, 0.1, 0.2];
/// Where the surface puts the left hand's target of a later stream.
pub const ELSEWHERE: [f64; 3] = [0.2, 0.1, 0.2];
/// What the node asks of the operator once a stream of the left hand
/// counts for nothing.
pub const TAKE_THE_LEFT_HAND_OUT: &str = "take the left hand out of view, then bring it back";

/// The node with its surfaces, alpha's arm, gripper and base pairs, the
/// scripted fleet and alpha's stop.
pub struct Rig {
    pub harness: Harness,
    pub surface: Arc<hand_targets::Mock>,
    pub drive_surface: drive_targets::Mock,
    pub arm: left_arm::Mock,
    pub gripper: left_gripper::Mock,
    pub base: base::Mock,
    pub fleet: ScriptedFleet,
    pub stops: ScriptedStops,
}

fn alpha() -> Vec<PeerMemberSpec> {
    vec![PeerMemberSpec {
        instance_id: ALPHA.into(),
        copy: None,
    }]
}

/// The node on `clock` with its two surfaces and alpha, against a fleet that
/// lists alpha with `leases` of other clients and alpha's stop, which fails
/// its first `failing` stops.
pub async fn start(
    clock: HarnessClock,
    failing: usize,
    leases: Vec<ScriptedLease>,
) -> peppygen::Result<Rig> {
    let (harness, mocks) = Harness::start_with(
        Config {
            clock,
            hand_targets_instances: 1,
            drive_targets_instances: 1,
            robot_stop_instance_ids: vec![ALPHA.into()],
            left_arm_members: alpha(),
            left_gripper_members: alpha(),
            base_members: alpha(),
            ..Config::default()
        },
        |params, runner| waldo_commander::setup(params, runner, Fault::default()),
    )
    .await?;
    let Mocks {
        deps:
            DepMocks {
                mut hand_targets,
                mut drive_targets,
                mut robot_stop,
                fleet: fleet_mock,
            },
        pairings:
            PairingMocks {
                mut left_arm,
                mut left_gripper,
                mut base,
                ..
            },
        ..
    } = mocks;
    let core_node = harness
        .node_runner()
        .processor()
        .bound_core_node()
        .to_owned();
    let stack = ScriptedStack {
        core_node,
        client: Some(harness.instance_id().to_owned()),
        ..ScriptedStack::default()
    };
    let fleet = ScriptedFleet::launch(stack, vec![ScriptedRobot::named(ALPHA)]);
    for lease in leases {
        fleet.start_lease_of(&lease.robot, &lease.holder, &lease.name);
        if lease.open {
            fleet.open_lease(&lease.robot);
        }
    }
    control_core::serve_fleet_take!(fleet_mock.take, &fleet);
    control_core::serve_fleet_release!(fleet_mock.release, &fleet);
    control_core::serve_fleet_check_move!(fleet_mock.check_move, &fleet);
    control_core::serve_fleet_changes!(fleet_mock.changes, &fleet);
    control_core::serve_fleet_lease!(fleet_mock.lease, &fleet);
    let stops = ScriptedStops::serve(robot_stop.remove(0), failing);
    let surface = Arc::new(hand_targets.remove(0));
    assert!(surface.targets.wait_for_subscriber(BUDGET).await?);
    let drive_surface = drive_targets.remove(0);
    assert!(drive_surface.targets.wait_for_subscriber(BUDGET).await?);
    let base = base.remove(0);
    assert!(base.drive_states.wait_for_subscriber(BUDGET).await?);
    Ok(Rig {
        harness,
        surface,
        drive_surface,
        arm: left_arm.remove(0),
        gripper: left_gripper.remove(0),
        base,
        fleet,
        stops,
    })
}

/// A lease of alpha held by the director under `run 7`, open for a
/// take-over when `open`.
pub fn directors_lease(open: bool) -> ScriptedLease {
    ScriptedLease {
        robot: ALPHA.into(),
        holder: "director_inst".into(),
        name: "run 7".into(),
        open,
    }
}

/// The node's take of alpha's lease, as the fleet keeps it.
pub fn take_of_alpha() -> String {
    format!("take {ALPHA} {LEASE_NAME}")
}

/// The robots the node publishes, read until one message gives alpha with
/// `reason` (none while the hands can drive it): each robot by name with its
/// hands and reason.
pub async fn offered_with(harness: &mut Harness, reason: Option<&str>) -> peppygen::Result<Robots> {
    timeout(BUDGET, async {
        loop {
            let robots = harness
                .emitted
                .robots_robots
                .next()
                .await?
                .expect("the robots subscription is open");
            if robots
                .robots
                .iter()
                .any(|robot| robot.name == ALPHA && robot.reason.as_deref() == reason)
            {
                return peppygen::Result::Ok(robots);
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("the node offers alpha with the reason {reason:?}"))
}

type Sending = Pin<Box<dyn Future<Output = ()> + Send>>;

/// Runs `send` every [`PERIOD`] until the returned sender fires or drops.
fn every_period(send: impl Fn() -> Sending + Send + 'static) -> oneshot::Sender<()> {
    let (stop, mut stopped) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(PERIOD);
        loop {
            tokio::select! {
                _ = &mut stopped => return,
                _ = ticks.tick() => send().await,
            }
        }
    });
    stop
}

/// The surface streams the left hand's target of alpha at `position` until
/// the returned sender fires or drops.
pub fn stream_targets(surface: Arc<hand_targets::Mock>, position: [f64; 3]) -> oneshot::Sender<()> {
    let target = Target {
        robot: ALPHA.into(),
        hand: "left".into(),
        position,
        orientation: UPRIGHT,
        opening: 0.0,
    };
    every_period(move || {
        let (surface, target) = (surface.clone(), target.clone());
        Box::pin(async move {
            surface
                .targets
                .publish(&target)
                .await
                .expect("a target goes out");
        })
    })
}

/// Alpha's arm streams its measured pose at [`MEASURED`] on `states` until
/// the returned sender fires or drops.
pub fn stream_measured(states: PoseStates) -> oneshot::Sender<()> {
    let states = Arc::new(states);
    every_period(move || {
        let states = states.clone();
        Box::pin(async move {
            let state = PoseState {
                frame: "base_link".into(),
                timestamp: SystemTime::now(),
                position: MEASURED,
                orientation: UPRIGHT,
            };
            states
                .publish(&state)
                .await
                .expect("a measured pose goes out");
        })
    })
}

/// The next setpoint alpha's arm gets on `setpoints`.
pub async fn next_pose(setpoints: &mut PoseSetpoints) -> peppygen::Result<PoseSetpoint> {
    let next = timeout(BUDGET, setpoints.next())
        .await
        .expect("a setpoint reaches alpha's arm")?;
    Ok(next.expect("the arm's subscription is open"))
}

/// The position of each setpoint alpha's arm gets on `setpoints`, up to the
/// first at `position`, which it leaves out.
pub async fn positions_until(
    setpoints: &mut PoseSetpoints,
    position: [f64; 3],
) -> peppygen::Result<Vec<[f64; 3]>> {
    let mut positions = Vec::new();
    loop {
        let next = next_pose(setpoints).await?.position;
        if next == position {
            return Ok(positions);
        }
        positions.push(next);
    }
}

/// Asserts that after the arm's last setpoint at `driven` in `positions` it
/// got the measured pose alone, at least once: the release burst, and
/// nothing else.
pub fn assert_burst_after(positions: &[[f64; 3]], driven: [f64; 3]) {
    let last_driven = positions.iter().rposition(|position| *position == driven);
    let burst = &positions[last_driven.map_or(0, |last| last + 1)..];
    assert!(
        !burst.is_empty() && burst.iter().all(|position| *position == MEASURED),
        "the burst of the measured pose follows the last target, and nothing else: {positions:?}"
    );
}

/// The robot stop of one robot, on its robot_stop mock: it keeps each stop's
/// reason, fails the first `failing` stops with "the arm is busy", and
/// answers each later one.
pub struct ScriptedStops {
    reasons: Arc<Mutex<Vec<String>>>,
}

impl ScriptedStops {
    pub fn serve(mock: robot_stop::Mock, failing: usize) -> ScriptedStops {
        let reasons = Arc::new(Mutex::new(Vec::new()));
        let kept = reasons.clone();
        tokio::spawn(async move {
            let mut answered = 0;
            while let Ok((request, responder)) = mock.robot_stop_stop.next_request(IDLE).await {
                kept.lock().unwrap().push(request.reason);
                answered += 1;
                let _ = match answered <= failing {
                    true => {
                        responder
                            .respond_failure(
                                robot_stop::robot_stop_stop::FailureKind::AttemptFailed,
                                "the arm is busy",
                            )
                            .await
                    }
                    false => {
                        responder
                            .respond(robot_stop::robot_stop_stop::ResponseData::new(vec![
                                "left_arm".to_owned(),
                            ]))
                            .await
                    }
                };
            }
        });
        ScriptedStops { reasons }
    }

    /// The reason of each stop so far, in order.
    pub fn reasons(&self) -> Vec<String> {
        self.reasons.lock().unwrap().clone()
    }
}
