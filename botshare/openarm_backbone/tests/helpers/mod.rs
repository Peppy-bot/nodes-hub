//! The rig the harness tests drive, as openarm_backbone's harness drives its
//! node: the node in-process on the wall clock, told the robot's model,
//! robot_description's botshare_openarm_v2, and that the robot is ready, as the
//! robot's initializer tells it, each follower of the robot played by the mock
//! of its pairing slot, which publishes its state every [`STATE_PUMP_PERIOD`]
//! and moves to each setpoint it takes. A test waits for an outcome of its
//! scenario (a goal's result or refusal, a state reaching a value, a published
//! field) under a budget that bounds a failing test alone.
//!
//! Each integration test is its own crate, so items unused by one suite are
//! expected; the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

pub mod params;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use peppygen::fixtures::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::fixtures::exposed_services::robot_stop::stop;
use peppygen::fixtures::harness::{Config, Harness, Mocks, PairingMocks};
use peppygen::mock::deps::robot_identity;
use peppygen::mock::pairings::base;
use tokio::sync::watch;

pub use params::*;

/// How long a test waits for what the node answers: a bound on a test that
/// fails, never a pass condition.
pub const ANSWER_BUDGET: Duration = Duration::from_secs(30);

/// How long a mock pump waits parked for the node's subscription to appear;
/// only expires once the harness is gone.
const PUMP_TIMEOUT: Duration = Duration::from_secs(120);

/// A follower's state period: well inside the arms' 80 ms stale window and
/// the 0.5 s silence of the wheels and the lift.
pub const STATE_PUMP_PERIOD: Duration = Duration::from_millis(10);

/// The radius (m) of the platform's wheels, as its URDF gives them.
pub const WHEEL_RADIUS_M: f64 = 0.1;

/// The node booted over the harness, with the robot's initializer played by
/// mocks.
pub struct Rig {
    pub harness: Harness,
    /// The robot's initializer, as the node asks it for the robot.
    pub identity: robot_identity::Mock,
    /// The node's fault, which a robot it cannot run raises.
    pub fault: Fault,
    /// What the robot's initializer answers to the node's polls of its
    /// readiness.
    pub ready: Arc<AtomicBool>,
}

impl Rig {
    /// The node, its parameters the rig's, before the robot's initializer
    /// names the robot's model, and the mocks of its pairing slots. The
    /// initializer answers every readiness poll with [`Rig::ready`].
    pub async fn boot_unnamed() -> (Self, PairingMocks) {
        let fault = Fault::default();
        let raised = fault.clone();
        let (harness, mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                collision_ctrl_vacant: true,
                ..Config::default()
            },
            move |params, runner| botshare_openarm_backbone::setup(params, runner, raised.clone()),
        )
        .await
        .expect("the harness starts the node");
        let Mocks { deps, pairings, .. } = mocks;
        let ready = Arc::new(AtomicBool::new(false));
        answer_readiness(deps.robot_init.is_ready, ready.clone());
        let rig = Self {
            harness,
            identity: deps.robot_identity,
            fault,
            ready,
        };
        (rig, pairings)
    }

    /// Answer the node's ask of robot_identity's `get_identity` as the
    /// initializer of a robot of `model` does.
    pub async fn name_model(&self, model: &str) -> peppygen::Result<()> {
        use robot_identity::get_identity::ResponseData;
        self.identity
            .get_identity
            .next_request(ANSWER_BUDGET)
            .await?
            .respond(ResponseData {
                robot: "platform".to_owned(),
                model: model.to_owned(),
                core_node: "core".to_owned(),
            })
            .await
    }

    /// Answer the node's ask of robot_identity's `get_description` as the
    /// initializer of a robot of `model` built with this node's libraries
    /// does.
    pub async fn serve_description(&self, model: &str) -> peppygen::Result<()> {
        use robot_identity::get_description::ResponseData;
        let bundled = robot_description::model(model).expect("a bundled model");
        self.identity
            .get_description
            .next_request(ANSWER_BUDGET)
            .await?
            .respond(ResponseData {
                urdf: bundled.urdf().to_owned(),
                srdf: bundled.srdf().to_owned(),
                meshes: Vec::new(),
                digest: bundled.digest().to_owned(),
            })
            .await
    }

    /// Answer the node's asks of robot_identity as the initializer of a
    /// robot of `model` does.
    pub async fn identify_as(&self, model: &str) {
        self.name_model(model)
            .await
            .expect("the node asks for the robot's model");
        self.serve_description(model)
            .await
            .expect("the node asks for the robot's description");
    }

    /// The node driving the platform, the robot ready, the wheels played by
    /// a follower that stands at each setpoint ([`Wheels`]).
    pub async fn start() -> (Self, Wheels) {
        let (rig, pairings) = Self::boot_unnamed().await;
        rig.identify_as(MODEL).await;
        rig.ready.store(true, Ordering::SeqCst);
        let wheels = Wheels::spawn(pairings.base);
        (rig, wheels)
    }

    /// The fault that ended the node, once it ended it, with each error it
    /// comes from, as the node logs it.
    pub async fn ended_by(&self) -> String {
        tokio::time::timeout(
            ANSWER_BUDGET,
            self.harness.node_runner().cancellation_token().cancelled(),
        )
        .await
        .expect("a fault ends the node");
        let reason = self.fault.take().expect("the node raised its fault");
        std::iter::successors(Some(reason.as_ref() as &dyn std::error::Error), |&error| {
            error.source()
        })
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ")
    }

    pub async fn send_drive(&self, goal: &drive_base::GoalRequestData) -> drive_base::GoalHandle {
        drive_base::send_goal(
            &self.harness,
            goal,
            peppygen::DEFAULT_FEEDBACK_BOUND,
            ANSWER_BUDGET,
        )
        .await
        .expect("drive_base answers")
    }

    pub async fn send_move(&self, goal: &move_base::GoalRequestData) -> move_base::GoalHandle {
        move_base::send_goal(
            &self.harness,
            goal,
            peppygen::DEFAULT_FEEDBACK_BOUND,
            ANSWER_BUDGET,
        )
        .await
        .expect("move_base answers")
    }

    /// The robot stop, for `reason`: the parts it stopped.
    pub async fn stop(&self, reason: &str) -> Vec<String> {
        stop::poll(
            &self.harness,
            &stop::RequestData {
                reason: reason.to_string(),
            },
            ANSWER_BUDGET,
        )
        .await
        .expect("robot_stop's stop answers")
        .stopped
    }

    pub async fn shutdown(self) {
        self.harness
            .shutdown()
            .await
            .expect("the node shuts down cleanly");
    }
}

/// Answers every robot_init `is_ready` poll of the node with the value of
/// `ready` at the poll, as the robot's initializer does, until the mock's
/// session closes.
fn answer_readiness(
    service: peppygen::mock::deps::robot_init::is_ready::Service,
    ready: Arc<AtomicBool>,
) {
    use peppygen::mock::deps::robot_init::is_ready::ResponseData;
    tokio::spawn(async move {
        while let Ok(responder) = service.next_request(PUMP_TIMEOUT).await {
            let ready = ready.load(Ordering::SeqCst);
            if responder.respond(ResponseData { ready }).await.is_err() {
                break;
            }
        }
    });
}

/// The wheels, played by a follower that publishes the wheel angles every
/// [`STATE_PUMP_PERIOD`], stamped with the wall clock, the node's clock, and
/// stands at each setpoint it takes: its `positions` the angles of the newest,
/// and `setpoints` every setpoint it took, in order.
pub struct Wheels {
    pub positions: watch::Receiver<[f64; 2]>,
    setpoints: Arc<Mutex<Vec<base::joint_setpoints::Message>>>,
}

impl Wheels {
    /// The wheels played on the `base` pair's mock, which the follower holds
    /// for as long as it runs.
    pub fn spawn(pair: base::Mock) -> Self {
        let (positions_tx, positions) = watch::channel([0.0; 2]);
        let taken = Arc::new(Mutex::new(Vec::new()));
        let record = taken.clone();
        tokio::spawn(async move {
            let mut pair = pair;
            if !matches!(
                pair.joint_states.wait_for_subscriber(PUMP_TIMEOUT).await,
                Ok(true)
            ) {
                return;
            }
            let mut angles = [0.0; 2];
            let mut ticker = tokio::time::interval(STATE_PUMP_PERIOD);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let state = base::joint_states::Message {
                            timestamp: SystemTime::now(),
                            positions: angles,
                            velocities: Vec::new(),
                            efforts: Vec::new(),
                        };
                        if pair.joint_states.publish(&state).await.is_err() {
                            return;
                        }
                    }
                    received = pair.joint_setpoints.next() => match received {
                        Ok(Some(setpoint)) => {
                            angles = setpoint.positions;
                            positions_tx.send_replace(angles);
                            record.lock().expect("no panic while recording").push(setpoint);
                        }
                        Ok(None) => return,
                        Err(_) => {}
                    },
                }
            }
        });
        Self {
            positions,
            setpoints: taken,
        }
    }

    /// Every setpoint the wheels took so far.
    pub fn setpoints(&self) -> Vec<base::joint_setpoints::Message> {
        self.setpoints
            .lock()
            .expect("no panic while recording")
            .clone()
    }

    /// Wait until the wheels took a setpoint that turns them: the base's
    /// loop follows the wheels' reports.
    pub async fn turning(&self) {
        let mut positions = self.positions.clone();
        tokio::time::timeout(
            ANSWER_BUDGET,
            positions.wait_for(|angles| *angles != [0.0; 2]),
        )
        .await
        .expect("the base's loop turns the wheels")
        .expect("the wheels run");
    }
}

/// The forward speed (m/s) of a wheel setpoint's rates.
pub fn forward_speed(setpoint: &base::joint_setpoints::Message) -> f64 {
    (setpoint.velocities[0] + setpoint.velocities[1]) * WHEEL_RADIUS_M / 2.0
}

/// A velocity in the robot frame at the latest time: `linear_x` (m/s) ahead.
pub fn velocity(linear_x: f64) -> peppygen::exposed_actions::base_motion::drive_base::GoalVelocity {
    peppygen::exposed_actions::base_motion::drive_base::GoalVelocity {
        frame: None,
        timestamp: None,
        linear_velocity: [linear_x, 0.0, 0.0],
        angular_velocity: [0.0; 3],
    }
}

/// A drive_base goal at `linear_x` (m/s) ahead, held for `hold_duration_s`,
/// the base given 1 s to rest.
pub fn drive_goal(linear_x: f64, hold_duration_s: f64) -> drive_base::GoalRequestData {
    drive_base::GoalRequestData {
        velocity: velocity(linear_x),
        hold_duration_s,
        settle_timeout_s: 1.0,
    }
}

/// A move_base goal to `x` (m) ahead in the robot frame at the latest time,
/// as fast as the limits allow, within 2 cm and 0.03 rad, settled within
/// 2 s.
pub fn move_ahead_goal(x: f64) -> move_base::GoalRequestData {
    move_base::GoalRequestData {
        target: peppygen::exposed_actions::base_motion::move_base::GoalTarget {
            frame: None,
            timestamp: None,
            position: [x, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
        duration_s: 0.0,
        settle_position_tolerance_m: 0.02,
        settle_orientation_tolerance_rad: 0.03,
        settle_timeout_s: 2.0,
    }
}
