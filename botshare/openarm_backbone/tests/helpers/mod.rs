//! Drive the generated node harness from a simulation clock. The wheels report
//! one tick ahead. Their measured transforms acknowledge receipt before the tick
//! releases odometry and drive_states. Arms, jaws and lift report at the clock.

use std::time::{Duration, SystemTime};

use control_core::fault::Fault;
use control_core::test_support::fleet::ScriptedFleet;
use peppygen::fixtures::emitted_topics::{drive_link::drive_states, transforms::transforms};
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::{
    base, left_arm, left_gripper, lift, right_arm, right_gripper, robot_identity, robot_init,
};
use peppylib::testing::HarnessClock;
use tokio::time::timeout;

mod parameters;

pub const MODEL: &str = "botshare_openarm_v2";
pub const BUDGET: Duration = Duration::from_secs(30);
const STEP_NS: u64 = 10_000_000;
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
        botshare_openarm_backbone::setup(params, runner, raised)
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

pub struct Rig {
    pub harness: Harness,
    pub fleet: ScriptedFleet,
    pub base: base::Mock,
    pub lift: lift::Mock,
    pub commanded: f64,
    pub left_arm: left_arm::Mock,
    pub right_arm: right_arm::Mock,
    pub left_gripper: left_gripper::Mock,
    right_gripper: right_gripper::Mock,
    pub left: [f64; 7],
    pub right: [f64; 7],
    pub position: f64,
    pub replay: Option<(Limb, SystemTime)>,
    now_ns: u64,
}

impl Rig {
    pub async fn start(position: f64) -> peppygen::Result<Self> {
        let mut rig = Self::idle(position).await?;
        rig.advance(20).await?;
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
        let rig = Self {
            harness,
            fleet,
            base: deps.base,
            lift: deps.lift,
            commanded: position,
            left_arm: deps.left_arm.expect("linked left arm"),
            right_arm: deps.right_arm.expect("linked right arm"),
            left_gripper: deps.left_gripper.expect("linked left gripper"),
            right_gripper: deps.right_gripper.expect("linked right gripper"),
            left: home("left_arm"),
            right: home("right_arm"),
            position,
            replay: None,
            now_ns: 1_000_000_000,
        };
        rig.harness.clock.tick(rig.now_ns).await?;
        Ok(rig)
    }

    pub fn now(&self) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_nanos(self.now_ns)
    }

    fn stamp(&self, limb: Limb) -> SystemTime {
        self.replay
            .filter(|(who, _)| *who == limb)
            .map_or_else(|| self.now(), |(_, stamp)| stamp)
    }

    async fn limbs(&self) -> peppygen::Result<()> {
        macro_rules! report {
            ($arm:ident, $jaws:ident, $arm_id:ident, $jaw_id:ident, $positions:expr) => {
                self.$arm
                    .joint_states
                    .publish(&$arm::joint_states::Message {
                        timestamp: self.stamp(Limb::$arm_id),
                        positions: $positions.to_vec(),
                        velocities: vec![0.; 7],
                        efforts: Vec::new(),
                    })
                    .await?;
                self.$jaws
                    .gripper_states
                    .publish(&$jaws::gripper_states::Message {
                        timestamp: self.stamp(Limb::$jaw_id),
                        opening: 0.25,
                        effort: 0.,
                        max_effort: 0.,
                    })
                    .await?;
            };
        }
        report!(left_arm, left_gripper, LeftArm, LeftGripper, self.left);
        report!(right_arm, right_gripper, RightArm, RightGripper, self.right);
        Ok(())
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
        self.limbs().await?;
        self.step_without_limbs().await
    }

    pub async fn step_without_limbs(&mut self) -> peppygen::Result<drive_states::Message> {
        self.report_lift(0.).await?;
        self.tick().await
    }

    pub async fn step_without_lift(&mut self) -> peppygen::Result<drive_states::Message> {
        self.limbs().await?;
        self.tick().await
    }

    async fn tick(&mut self) -> peppygen::Result<drive_states::Message> {
        self.now_ns += STEP_NS;
        let timestamp = self.now();
        self.base
            .joint_states
            .publish(&base::joint_states::Message {
                timestamp,
                positions: [0.; 2],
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
        self.harness.clock.tick(self.now_ns).await?;
        self.now_ns += STEP_NS;
        self.harness.clock.tick(self.now_ns).await
    }

    pub async fn advance(&mut self, steps: usize) -> peppygen::Result<drive_states::Message> {
        assert!(steps > 0);
        for _ in 1..steps {
            self.step().await?;
        }
        self.step().await
    }
}
