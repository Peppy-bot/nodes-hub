//! Drive the generated node harness from a simulation clock. The wheels report
//! one tick ahead. Their measured transforms acknowledge receipt before the tick
//! releases odometry and drive_states. Arms, jaws and lift report at the clock.

use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use control_core::test_support::fleet::ScriptedFleet;
use peppygen::consumed_topics;
use peppygen::exposed_services::limb_motion::check_arm_move::CheckArmMoveTarget;
use peppygen::fixtures::emitted_topics::{drive_link::drive_states, transforms::transforms};
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::{
    base, left_arm, left_gripper, lift, right_arm, right_gripper, robot_identity, robot_init,
};
use peppylib::testing::{HarnessClock, READINESS_TIMEOUT};
use tokio::time::timeout;

mod parameters;

pub const MODEL: &str = "openamrobot_v2";
pub const BUDGET: Duration = Duration::from_secs(30);
pub const STEP_NS: u64 = 10_000_000;
const ROBOT: &str = "alpha";

pub async fn boot(model: &str) -> peppygen::Result<(Harness, Mocks, Fault)> {
    let config = Config {
        parameters: Some(parameters::simulation()),
        clock: HarnessClock::Consumer,
        collision_ctrl_vacant: true,
        ..Config::default()
    };
    let fault = Fault::default();
    let raised = fault.clone();
    let (harness, mocks) = Harness::start_with(config, move |params, runner| {
        openamrobot_backbone::setup(params, runner, raised)
    })
    .await?;
    let identity = &mocks.deps.robot_identity;
    identity
        .get_identity
        .next_request(BUDGET)
        .await?
        .respond(robot_identity::get_identity::ResponseData {
            robot: ROBOT.into(),
            model: model.into(),
            core_node: "core".into(),
        })
        .await?;
    let description = robot_description::model(model).expect("bundled model");
    identity
        .get_description
        .next_request(BUDGET)
        .await?
        .respond(robot_identity::get_description::ResponseData {
            urdf: description.urdf().into(),
            srdf: description.srdf().into(),
            meshes: Vec::new(),
            digest: description.digest().into(),
        })
        .await?;
    Ok((harness, mocks, fault))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limb {
    LeftArm,
    RightArm,
    LeftGripper,
    RightGripper,
}

macro_rules! command_at {
    ($commands:expr, $stamp:expr) => {{
        let at = $stamp;
        timeout(BUDGET, async {
            loop {
                let (_, command) = $commands.next().await?.expect("command subscription");
                assert!(command.timestamp <= at, "missed the command at {at:?}");
                if command.timestamp == at {
                    return peppygen::Result::Ok(command);
                }
            }
        })
        .await
        .expect(concat!(
            "command at the current tick from ",
            stringify!($commands)
        ))?
    }};
}
pub(crate) use command_at;

struct Arrivals {
    left_arm: consumed_topics::left_arm::joint_states::Subscription,
    right_arm: consumed_topics::right_arm::joint_states::Subscription,
    left_gripper: consumed_topics::left_gripper::gripper_states::Subscription,
    right_gripper: consumed_topics::right_gripper::gripper_states::Subscription,
}

pub struct Rig {
    pub harness: Harness,
    pub fleet: ScriptedFleet,
    pub base: base::Mock,
    pub wheel_angle: f64,
    pub lift: lift::Mock,
    pub commanded: f64,
    left_arm: left_arm::Mock,
    right_arm: right_arm::Mock,
    pub left_command: Option<left_arm::joint_setpoints::Message>,
    pub right_command: Option<right_arm::joint_setpoints::Message>,
    pub left_gripper: left_gripper::Mock,
    right_gripper: right_gripper::Mock,
    arrivals: Arrivals,
    pub left: [f64; 7],
    pub left_velocity: f64,
    pub right: [f64; 7],
    pub position: f64,
    pub replay: Option<(Limb, SystemTime)>,
    now_ns: u64,
}

impl Rig {
    pub async fn start(position: f64) -> peppygen::Result<Self> {
        let mut rig = Self::idle(position).await?;
        rig.ready().await?;
        Ok(rig)
    }

    pub async fn idle(position: f64) -> peppygen::Result<Self> {
        let (harness, mocks, _) = boot(MODEL).await?;
        let deps = mocks.deps;
        let fleet = ScriptedFleet::open(ROBOT);
        control_core::serve_fleet_changes!(deps.fleet.changes, &fleet);
        control_core::serve_fleet_check_move!(deps.fleet.check_move, &fleet);
        deps.robot_init
            .is_ready
            .next_request(BUDGET)
            .await?
            .respond(robot_init::is_ready::ResponseData { ready: true })
            .await?;
        let description = robot_description::model(MODEL).unwrap().description();
        let home = |arm| {
            description
                .state(arm, robot_description::states::HOME)
                .unwrap()
                .try_into()
                .unwrap()
        };
        let now_ns = 1_000_000_000;
        harness.clock.tick(now_ns).await?;
        let left_arm = deps.left_arm.expect("linked left arm");
        let right_arm = deps.right_arm.expect("linked right arm");
        let left_gripper = deps.left_gripper.expect("linked left gripper");
        let right_gripper = deps.right_gripper.expect("linked right gripper");
        // Match the real listener before the test opens a second subscription
        // on the node's session to observe each delivery.
        macro_rules! arrivals {
            ($limb:ident, $topic:ident) => {{
                assert!(
                    $limb.$topic.wait_for_subscriber(READINESS_TIMEOUT).await?,
                    concat!("missing listener for ", stringify!($limb))
                );
                consumed_topics::$limb::$topic::subscribe(harness.node_runner()).await?
            }};
        }
        let arrivals = Arrivals {
            left_arm: arrivals!(left_arm, joint_states),
            right_arm: arrivals!(right_arm, joint_states),
            left_gripper: arrivals!(left_gripper, gripper_states),
            right_gripper: arrivals!(right_gripper, gripper_states),
        };
        Ok(Self {
            harness,
            fleet,
            base: deps.base,
            wheel_angle: 0.,
            lift: deps.lift,
            commanded: position,
            left_arm,
            right_arm,
            left_command: None,
            right_command: None,
            left_gripper,
            right_gripper,
            arrivals,
            left: home("left_arm"),
            left_velocity: 0.,
            right: home("right_arm"),
            position,
            replay: None,
            now_ns,
        })
    }

    pub fn now(&self) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_nanos(self.now_ns)
    }

    fn stamp(&self, limb: Limb) -> SystemTime {
        self.replay
            .filter(|(who, _)| *who == limb)
            .map_or_else(|| self.now(), |(_, stamp)| stamp)
    }

    async fn limbs(&mut self) -> peppygen::Result<()> {
        macro_rules! report {
            ($limb:ident, $topic:ident, $message:ident) => {{
                self.$limb.$topic.publish(&$message).await?;
                let (_, received) = timeout(BUDGET, self.arrivals.$limb.next())
                    .await
                    .expect(concat!("report from ", stringify!($limb)))?
                    .expect("limb subscription");
                assert_eq!(received.timestamp, $message.timestamp, stringify!($limb));
            }};
        }
        macro_rules! side {
            ($arm:ident, $jaws:ident, $arm_id:ident, $jaw_id:ident, $positions:ident, $speed:expr) => {{
                let mut velocities = vec![0.; 7];
                velocities[6] = $speed;
                let joints = $arm::joint_states::Message {
                    timestamp: self.stamp(Limb::$arm_id),
                    positions: self.$positions.to_vec(),
                    velocities,
                    efforts: Vec::new(),
                };
                let opening = $jaws::gripper_states::Message {
                    timestamp: self.stamp(Limb::$jaw_id),
                    opening: 0.25,
                    effort: 0.,
                    max_effort: 0.,
                };
                report!($arm, joint_states, joints);
                report!($jaws, gripper_states, opening);
            }};
        }
        side!(
            left_arm,
            left_gripper,
            LeftArm,
            LeftGripper,
            left,
            self.left_velocity
        );
        side!(right_arm, right_gripper, RightArm, RightGripper, right, 0.);
        Ok(())
    }

    pub fn arm_probe() -> check_arm_move::RequestData {
        check_arm_move::RequestData {
            arm_name: "left_arm".into(),
            target: CheckArmMoveTarget {
                frame: None,
                timestamp: None,
                position: [0.3, 0.2, 0.3],
                orientation: None,
            },
            duration_s: 0.,
        }
    }

    // The check takes no move slot. It reports a writer streaming either
    // the base or the left arm while the simulation clock stands still.
    pub async fn await_leader_stream(&self) -> peppygen::Result<()> {
        let probe = Self::arm_probe();
        timeout(BUDGET, async {
            loop {
                let Err(error) = check_arm_move::poll(&self.harness, &probe, BUDGET).await else {
                    continue;
                };
                return match check_arm_move::Failure::of(&error) {
                    Some(f) if f.kind == check_arm_move::FailureKind::LeaderStreaming => Ok(()),
                    _ => Err(error),
                };
            }
        })
        .await
        .expect("a writer streams the base or the left arm")
    }

    pub async fn transform(
        &mut self,
        stamp: SystemTime,
        child: &str,
    ) -> peppygen::Result<transforms::MessageTransformsItem> {
        timeout(BUDGET, async {
            loop {
                let msg = self
                    .harness
                    .emitted
                    .transforms_transforms
                    .next()
                    .await?
                    .expect("transforms");
                if msg.timestamp == stamp
                    && let Some(link) = msg
                        .transforms
                        .into_iter()
                        .find(|link| link.child_frame == child)
                {
                    return Ok(link);
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("missing {child} at {stamp:?}"))
    }

    pub async fn report_lift(&mut self, velocity: f64) -> peppygen::Result<()> {
        let timestamp = self.now();
        self.lift
            .joint_states
            .publish(&lift::joint_states::Message {
                timestamp,
                positions: [self.position],
                velocities: [velocity],
                efforts: Vec::new(),
            })
            .await?;
        let state = timeout(BUDGET, self.harness.emitted.lift_state_lift_states.next())
            .await
            .expect("lift state at measurement")?
            .expect("lift_states");
        assert_eq!(state.timestamp, timestamp);
        assert_eq!(state.joint_position, self.position);
        assert_eq!(state.joint_velocity, velocity);
        Ok(())
    }

    pub async fn step(&mut self) -> peppygen::Result<drive_states::Message> {
        self.report_lift(0.).await?;
        self.step_without_lift().await
    }

    pub async fn step_without_limbs(&mut self) -> peppygen::Result<drive_states::Message> {
        self.report_lift(0.).await?;
        self.tick().await
    }

    pub async fn step_without_lift(&mut self) -> peppygen::Result<drive_states::Message> {
        let state = self.tick_with_limbs().await?;
        // The coordinator reads both arms and grippers before it commands the
        // live arms. A follower replaying old measurements can go silent.
        if !matches!(self.replay, Some((Limb::LeftArm, _))) {
            self.left_command = Some(command_at!(self.left_arm.joint_setpoints, self.now()));
        }
        if !matches!(self.replay, Some((Limb::RightArm, _))) {
            self.right_command = Some(command_at!(self.right_arm.joint_setpoints, self.now()));
        }
        Ok(state)
    }

    // Startup and mount faults can silence both arm command streams.
    pub async fn tick_with_limbs(&mut self) -> peppygen::Result<drive_states::Message> {
        self.limbs().await?;
        self.tick().await
    }

    async fn tick(&mut self) -> peppygen::Result<drive_states::Message> {
        self.left_command = None;
        self.right_command = None;
        self.now_ns += STEP_NS;
        let timestamp = self.now();
        self.base
            .joint_states
            .publish(&base::joint_states::Message {
                timestamp,
                positions: [self.wheel_angle; 2],
                velocities: Vec::new(),
                efforts: Vec::new(),
            })
            .await?;
        self.transform(timestamp, "left_wheel_link").await?;
        self.harness.clock.tick(self.now_ns).await?;
        let lift = command_at!(self.lift.joint_setpoints, timestamp);
        assert!(lift.velocities[0].abs() <= 0.018);
        self.commanded = lift.positions[0];
        timeout(BUDGET, async {
            loop {
                let state = self
                    .harness
                    .emitted
                    .drive_link_drive_states
                    .next()
                    .await?
                    .expect("drive_states");
                if state.timestamp == timestamp {
                    return Ok(state);
                }
            }
        })
        .await
        .expect("drive state after clock tick")
    }

    pub async fn reset(&mut self) -> peppygen::Result<()> {
        self.now_ns = STEP_NS;
        self.harness.clock.tick(self.now_ns).await
    }

    pub async fn ready(&mut self) -> peppygen::Result<drive_states::Message> {
        // The coordinator starts its periodic clock after all four limbs
        // report. Keep ticking until it sends its first setpoint.
        timeout(BUDGET, async {
            loop {
                self.report_lift(0.).await?;
                self.tick_with_limbs().await?;
                tokio::select! {
                    biased;
                    command = self.right_arm.joint_setpoints.next() => {
                        command?.expect("right arm subscription");
                        return peppygen::Result::Ok(());
                    }
                    () = std::future::ready(()) => {}
                }
            }
        })
        .await
        .expect("arm coordinator startup")?;
        // Start drive requests on a 20 Hz wheel boundary.
        self.step_until(
            "all limbs contained and the base following",
            |rig, state| {
                rig.now_ns.is_multiple_of(50_000_000)
                    && state.parts_within_footprint
                    && state.follow_state == "following"
            },
        )
        .await
    }

    pub async fn step_until(
        &mut self,
        expected: &str,
        reached: impl Fn(&Self, &drive_states::Message) -> bool,
    ) -> peppygen::Result<drive_states::Message> {
        timeout(BUDGET, async {
            loop {
                let state = self.step().await?;
                if reached(self, &state) {
                    return Ok(state);
                }
            }
        })
        .await
        .unwrap_or_else(|_| panic!("waiting for {expected}"))
    }

    pub async fn advance(&mut self, steps: usize) -> peppygen::Result<drive_states::Message> {
        assert!(steps > 0);
        for _ in 1..steps {
            self.step().await?;
        }
        self.step().await
    }
}
