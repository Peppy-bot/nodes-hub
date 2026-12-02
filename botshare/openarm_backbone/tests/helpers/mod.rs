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
use peppygen::mock::pairings::{
    base, leader_base, leader_left_arm, leader_left_arm_pose, leader_right_arm,
    leader_right_arm_pose,
};
use robot_description::states;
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

/// The period of the setpoints of the leader of drive_link: well inside
/// drive_link's 0.5 s.
const LEADER_PERIOD: Duration = Duration::from_millis(50);

/// The radius (m) of the platform's wheels, as its URDF gives them.
const WHEEL_RADIUS_M: f64 = 0.1;

/// Plays a part on its pair's mock `$pair`, which the follower holds for as
/// long as it runs: from `$start`, it publishes `$state(positions,
/// timestamp)` on the pair's `$states` every [`STATE_PUMP_PERIOD`] and takes
/// the positions and the velocities `$setpoint(message)` of each setpoint on
/// its `$setpoints`.
macro_rules! follow {
    ($pair:expr, $states:ident, $setpoints:ident, $start:expr, $state:expr, $setpoint:expr $(,)?) => {{
        let pair = $pair;
        let start: Vec<f64> = $start;
        let (positions_tx, positions) = watch::channel(start.clone());
        let received = Arc::new(Mutex::new(Vec::new()));
        let record = received.clone();
        let rates = Arc::new(Mutex::new(Vec::new()));
        let record_rates = rates.clone();
        let reports = Arc::new(Mutex::new(Vec::new()));
        let record_reports = reports.clone();
        let silent = Arc::new(AtomicBool::new(false));
        let quiet = silent.clone();
        let reported_at = Arc::new(Mutex::new(None::<Vec<f64>>));
        let reporting_at = reported_at.clone();
        let last_ahead = Arc::new(Mutex::new(None::<Duration>));
        let ending_ahead = last_ahead.clone();
        tokio::spawn(async move {
            let mut pair = pair;
            if !matches!(
                pair.$states.wait_for_subscriber(PUMP_TIMEOUT).await,
                Ok(true)
            ) {
                return;
            }
            let mut standing = start;
            let mut ticker = tokio::time::interval(STATE_PUMP_PERIOD);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        if quiet.load(Ordering::SeqCst) {
                            continue;
                        }
                        let reported = reporting_at
                            .lock()
                            .expect("no panic while reporting")
                            .clone()
                            .unwrap_or_else(|| standing.clone());
                        let ahead = ending_ahead.lock().expect("no panic while reporting").take();
                        let timestamp = SystemTime::now() + ahead.unwrap_or_default();
                        let state = $state(&reported, timestamp);
                        record_reports.lock().expect("no panic while recording").push(Report {
                            timestamp,
                            positions: reported,
                        });
                        if pair.$states.publish(&state).await.is_err() {
                            return;
                        }
                        if ahead.is_some() {
                            quiet.store(true, Ordering::SeqCst);
                        }
                    }
                    received = pair.$setpoints.next() => match received {
                        Ok(Some(message)) => {
                            let (taken, velocities): (Vec<f64>, Vec<f64>) = $setpoint(message);
                            standing = taken;
                            positions_tx.send_replace(standing.clone());
                            record.lock().expect("no panic while recording").push(standing.clone());
                            record_rates.lock().expect("no panic while recording").push(velocities);
                        }
                        Ok(None) => return,
                        Err(_) => {}
                    },
                }
            }
        });
        Follower {
            positions,
            received,
            rates,
            reports,
            silent,
            reported_at,
            last_ahead,
        }
    }};
}

/// Plays the arm of the pair `$pair`, a module of the mocks, from `$start`.
macro_rules! follow_arm {
    ($pair:ident, $start:expr) => {
        follow!(
            $pair,
            joint_states,
            joint_setpoints,
            $start,
            |positions: &Vec<f64>, timestamp| {
                peppygen::mock::pairings::$pair::joint_states::Message {
                    timestamp,
                    positions: positions.clone(),
                    velocities: vec![0.0; positions.len()],
                    efforts: Vec::new(),
                }
            },
            |message: peppygen::mock::pairings::$pair::joint_setpoints::Message| (
                message.positions,
                message.velocities
            ),
        )
    };
}

/// Plays the gripper of the pair `$pair`, a module of the mocks, half open.
macro_rules! follow_gripper {
    ($pair:ident) => {
        follow!(
            $pair,
            gripper_states,
            gripper_setpoints,
            vec![0.5],
            |opening: &Vec<f64>, timestamp| {
                peppygen::mock::pairings::$pair::gripper_states::Message {
                    timestamp,
                    opening: opening[0],
                    effort: 0.0,
                    max_effort: 1.0,
                }
            },
            |message: peppygen::mock::pairings::$pair::gripper_setpoints::Message| (
                vec![message.opening],
                Vec::new()
            ),
        )
    };
}

/// Plays the lift of the pair `$pair`, a module of the mocks, at `$start`
/// (m), its velocity 0.
macro_rules! follow_lift {
    ($pair:ident, $start:expr) => {
        follow!(
            $pair,
            joint_states,
            joint_setpoints,
            vec![$start],
            |position: &Vec<f64>, timestamp| {
                peppygen::mock::pairings::$pair::joint_states::Message {
                    timestamp,
                    positions: [position[0]],
                    velocities: [0.0],
                    efforts: Vec::new(),
                }
            },
            |message: peppygen::mock::pairings::$pair::joint_setpoints::Message| (
                message.positions.to_vec(),
                message.velocities.to_vec()
            ),
        )
    };
}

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
        Self::boot_unnamed_with(params()).await
    }

    /// [`Rig::boot_unnamed`], the node's parameters `parameters`.
    async fn boot_unnamed_with(parameters: peppygen::Parameters) -> (Self, PairingMocks) {
        let fault = Fault::default();
        let raised = fault.clone();
        let (harness, mocks) = Harness::start_with(
            Config {
                parameters: Some(parameters),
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
    async fn name_model(&self, model: &str) -> peppygen::Result<()> {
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
    async fn serve_description(&self, model: &str) -> peppygen::Result<()> {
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
    /// a follower that stands at each setpoint ([`Wheels`]), and the arms,
    /// the grippers and the lift by followers that stand at each setpoint
    /// ([`Follower`]), each arm at Home, each gripper half open and the lift
    /// at `lift_at` (m) until their first setpoint.
    async fn start_with_lift_at(lift_at: f64) -> (Self, Wheels, Parts) {
        Self::start_with(params(), lift_at).await
    }

    /// [`Rig::start_with_lift_at`], the node's parameters `parameters`.
    pub async fn start_with(
        parameters: peppygen::Parameters,
        lift_at: f64,
    ) -> (Self, Wheels, Parts) {
        let (rig, pairings) = Self::boot_unnamed_with(parameters).await;
        rig.identify_as(MODEL).await;
        rig.ready.store(true, Ordering::SeqCst);
        let PairingMocks {
            base,
            lift,
            left_arm,
            right_arm,
            left_gripper,
            right_gripper,
            leader_left_arm,
            leader_right_arm,
            leader_left_arm_pose,
            leader_right_arm_pose,
            leader_base,
            ..
        } = pairings;
        let wheels = Wheels::spawn(base);
        let parts = Parts {
            left_arm: follow_arm!(left_arm, home("left_arm")),
            right_arm: follow_arm!(right_arm, home("right_arm")),
            left_gripper: follow_gripper!(left_gripper),
            right_gripper: follow_gripper!(right_gripper),
            lift: follow_lift!(lift, lift_at),
            leaders: Leaders {
                left_arm: leader_left_arm,
                right_arm: leader_right_arm,
                left_arm_pose: leader_left_arm_pose,
                right_arm_pose: leader_right_arm_pose,
                base: leader_base,
            },
        };
        (rig, wheels, parts)
    }

    /// The node driving the platform with its lift at its lowest
    /// ([`Rig::start_with_lift_at`]).
    pub async fn start() -> (Self, Wheels, Parts) {
        Self::start_with_lift_at(0.0).await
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
/// and `setpoints` every setpoint it took, in order. Wheels made silent
/// publish nothing from then on.
pub struct Wheels {
    pub positions: watch::Receiver<[f64; 2]>,
    setpoints: Arc<Mutex<Vec<base::joint_setpoints::Message>>>,
    silent: Arc<AtomicBool>,
}

impl Wheels {
    /// The wheels played on the `base` pair's mock, which the follower holds
    /// for as long as it runs.
    pub fn spawn(pair: base::Mock) -> Self {
        let (positions_tx, positions) = watch::channel([0.0; 2]);
        let taken = Arc::new(Mutex::new(Vec::new()));
        let record = taken.clone();
        let silent = Arc::new(AtomicBool::new(false));
        let quiet = silent.clone();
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
                        if quiet.load(Ordering::SeqCst) {
                            continue;
                        }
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
            silent,
        }
    }

    /// Stop publishing the wheels' state.
    pub fn fall_silent(&self) {
        self.silent.store(true, Ordering::SeqCst);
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

/// The leader of drive_link: setpoints of `linear_x` (m/s) ahead on
/// `leader`, the leader's pair's publisher, stamped with the wall clock, the
/// node's clock, every [`LEADER_PERIOD`], until the task is aborted.
pub fn lead_the_base(
    leader: Arc<leader_base::drive_setpoints::Publisher>,
    linear_x: f64,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(LEADER_PERIOD);
        loop {
            ticker.tick().await;
            let setpoint = leader_base::drive_setpoints::Message {
                frame: None,
                timestamp: Some(SystemTime::now()),
                linear_velocity: [linear_x, 0.0, 0.0],
                angular_velocity: [0.0; 3],
            };
            if leader.publish(&setpoint).await.is_err() {
                return;
            }
        }
    })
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

/// The Home posture of the arm `arm_name` of the platform, where the rig
/// seeds its follower.
pub fn home(arm_name: &str) -> Vec<f64> {
    posture(arm_name, states::HOME)
}

/// The posture `state` of the arm `arm_name` of the platform.
pub fn posture(arm_name: &str, state: &str) -> Vec<f64> {
    robot_description::model(MODEL)
        .expect("the bundled platform")
        .description()
        .state(arm_name, state)
        .expect("each arm's posture")
        .to_vec()
}

/// The followers of the robot's parts, and the mocks of the leaders' pairs.
pub struct Parts {
    pub left_arm: Follower,
    pub right_arm: Follower,
    pub left_gripper: Follower,
    pub right_gripper: Follower,
    pub lift: Follower,
    pub leaders: Leaders,
}

/// The mocks of the leaders' pairs of the arms and of the base.
pub struct Leaders {
    pub left_arm: leader_left_arm::Mock,
    pub right_arm: leader_right_arm::Mock,
    pub left_arm_pose: leader_left_arm_pose::Mock,
    pub right_arm_pose: leader_right_arm_pose::Mock,
    pub base: leader_base::Mock,
}

/// A part played by a follower that publishes its state every
/// [`STATE_PUMP_PERIOD`], stamped with the wall clock, the node's clock, and
/// stands at each setpoint it takes: `positions` where it stands, `received`
/// the positions of every setpoint it took, in order, `rates` their
/// velocities, and `reports` every state it recorded before publishing it, in
/// order. A follower made silent publishes nothing until it reports again;
/// one told where to report publishes that position from then on, wherever it
/// stands; one told to fall silent after a state stamped ahead publishes one
/// more state, stamped that far ahead of the wall clock, and nothing after it.
pub struct Follower {
    pub positions: watch::Receiver<Vec<f64>>,
    received: Arc<Mutex<Vec<Vec<f64>>>>,
    rates: Arc<Mutex<Vec<Vec<f64>>>>,
    reports: Arc<Mutex<Vec<Report>>>,
    silent: Arc<AtomicBool>,
    reported_at: Arc<Mutex<Option<Vec<f64>>>>,
    last_ahead: Arc<Mutex<Option<Duration>>>,
}

/// A state a follower recorded before publishing it: the positions it
/// reported, at its stamp.
struct Report {
    timestamp: SystemTime,
    positions: Vec<f64>,
}

impl Follower {
    /// The positions of every setpoint the part took so far.
    pub fn received(&self) -> Vec<Vec<f64>> {
        self.received
            .lock()
            .expect("no panic while recording")
            .clone()
    }

    /// The velocities of every setpoint the part took so far, in the order of
    /// [`Follower::received`].
    pub fn rates(&self) -> Vec<Vec<f64>> {
        self.rates.lock().expect("no panic while recording").clone()
    }

    /// The positions of the newest state the part recorded before publishing
    /// it, stamped at or before `at`.
    pub fn reported_as_of(&self, at: SystemTime) -> Vec<f64> {
        self.reports
            .lock()
            .expect("no panic while recording")
            .iter()
            .rev()
            .find(|report| report.timestamp <= at)
            .map(|report| report.positions.clone())
            .expect("the part recorded a state stamped by then")
    }

    /// Publish `positions` as the part's state from now on, wherever its
    /// setpoints stand it, as a part that lags its command or that something
    /// holds.
    pub fn report_at(&self, positions: Vec<f64>) {
        *self.reported_at.lock().expect("no panic while reporting") = Some(positions);
    }

    /// Stop publishing the part's state.
    pub fn fall_silent(&self) {
        self.silent.store(true, Ordering::SeqCst);
    }

    /// Publish one more state of the part, stamped `ahead` of the wall
    /// clock, then stop publishing its state.
    pub fn fall_silent_after_a_state_stamped(&self, ahead: Duration) {
        *self.last_ahead.lock().expect("no panic while reporting") = Some(ahead);
    }

    /// Publish the part's state again.
    pub fn report(&self) {
        self.silent.store(false, Ordering::SeqCst);
    }

    /// Wait until the part stands where `at` holds.
    pub async fn stands(&self, at: impl Fn(&[f64]) -> bool) {
        let mut positions = self.positions.clone();
        tokio::time::timeout(ANSWER_BUDGET, positions.wait_for(|standing| at(standing)))
            .await
            .expect("the node moves the part there")
            .expect("the follower runs");
    }

    /// Wait until the part took `count` setpoints.
    pub async fn took(&self, count: usize) {
        let mut positions = self.positions.clone();
        tokio::time::timeout(ANSWER_BUDGET, async {
            while self.received().len() < count {
                positions.changed().await.expect("the follower runs");
            }
        })
        .await
        .expect("the node streams to the part");
    }
}
