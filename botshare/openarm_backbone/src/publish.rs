use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use control_core::geometry::pose_arrays;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::RobotTree;
use control_core::throttle::{LOG_WINDOW, Throttle};
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::emitted_topics::collision_status::collision_status;
use peppygen::emitted_topics::limb_state::limb_states;
use peppygen::emitted_topics::transforms::transforms;
use peppygen::emitted_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};
use peppygen::{LinkedPublisher, NodeRunner, ProducerRef, write_access};
use peppylib::{Payload, TopicPublisher};
use robot_description::{ArmId, PerArm, TransformsError};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use tracing::{error, warn};

use arm_control_core::publish::{ArmPort, LimbStateSnapshot};
use arm_control_core::robot::ARMS;
use arm_control_core::streams::{ArmState, GripperState};
use arm_control_core::transforms::JointTransforms;
use arm_control_core::types::limb_names;

type JointBuild = fn(SystemTime, Vec<f64>, Vec<f64>, Vec<f64>) -> peppygen::Result<Payload>;

type OpeningBuild = fn(SystemTime, f64, f64) -> peppygen::Result<Payload>;

type ApertureBuild = fn(SystemTime, f64, f64, f64) -> peppygen::Result<Payload>;

type PoseBuild = fn(String, SystemTime, [f64; 3], [f64; 4]) -> peppygen::Result<Payload>;

type StatusBuild = fn(SystemTime, f64, String, String, bool, bool) -> peppygen::Result<Payload>;

type LimbStateBuild = fn(
    String,
    SystemTime,
    Vec<String>,
    Vec<u32>,
    Vec<f64>,
    Vec<limb_states::MessageGraspPointsItem>,
    Vec<String>,
    Vec<f64>,
) -> peppygen::Result<Payload>;

enum Outlet {
    Readers(TopicPublisher),
    Follower {
        device: Option<ProducerRef>,
        publisher: Box<LinkedPublisher>,
    },
}

impl Outlet {
    async fn publish(&self, message: Payload) -> peppygen::Result<bool> {
        match self {
            Self::Readers(publisher) => publisher.publish(message).await?,
            Self::Follower { device: None, .. } => return Ok(false),
            Self::Follower {
                device: Some(device),
                publisher,
            } => publisher.publish(device, message).await?,
        }
        Ok(true)
    }
}

pub struct Slot {
    outlet: Outlet,
    what: String,
    error_log: Mutex<Throttle>,
}

impl Slot {
    pub fn readers(what: &str, publisher: TopicPublisher) -> Self {
        Self::new(what, Outlet::Readers(publisher))
    }

    pub fn follower(what: &str, device: Option<&ProducerRef>, publisher: LinkedPublisher) -> Self {
        Self::new(
            what,
            Outlet::Follower {
                device: device.cloned(),
                publisher: Box::new(publisher),
            },
        )
    }

    fn new(what: &str, outlet: Outlet) -> Self {
        Self {
            outlet,
            what: what.to_owned(),
            error_log: Mutex::new(Throttle::new(LOG_WINDOW)),
        }
    }

    fn log_throttled(&self, emit: impl FnOnce()) {
        let mut error_log = self.error_log.lock().expect("no panic while logging");
        if error_log.admit() {
            emit();
        }
    }

    // A built limb state supplies a timestamp for transforms even when its
    // publication fails. Arm commands also use the result of publishing.
    pub async fn publish(&self, message: peppygen::Result<Payload>) -> Option<bool> {
        let msg = match message {
            Ok(msg) => msg,
            Err(e) => {
                self.log_throttled(|| error!("{} build: {e}", self.what));
                return None;
            }
        };
        let sent = self.outlet.publish(msg).await;
        if let Err(e) = &sent {
            self.log_throttled(|| warn!("{} publish: {e}", self.what));
        }
        Some(sent.unwrap_or(false))
    }

    pub async fn publish_transforms(
        &self,
        tree: &RobotTree,
        publisher: &TreePublisher,
        message: Result<MovingMessage, TransformsError>,
    ) -> bool {
        let message = match message {
            Ok(message) => message,
            Err(e) => {
                self.log_throttled(|| error!("{} build: {e}", self.what));
                return false;
            }
        };
        let taken = tree.take_moving(publisher, &message);
        if let Err(e) = &taken {
            self.log_throttled(|| error!("the robot's tree refused {}: {e}", self.what));
        }
        self.publish(payload(message)).await;
        taken.is_ok()
    }
}

fn payload(message: MovingMessage) -> peppygen::Result<Payload> {
    let MovingMessage {
        timestamp,
        transforms: records,
        start_timestamp,
    } = message;
    let records = records
        .into_iter()
        .map(|t| transforms::MessageTransformsItem {
            frame: t.frame,
            child_frame: t.child_frame,
            position: t.position,
            orientation: t.orientation,
        })
        .collect();
    transforms::build_message(timestamp, records, start_timestamp)
}

struct Publisher<Build> {
    slot: Slot,
    build: Build,
}

impl<Build> Publisher<Build> {
    async fn to_readers(
        what: &str,
        declaring: impl Future<Output = peppygen::Result<TopicPublisher>>,
        build: Build,
    ) -> peppygen::Result<Self> {
        let publisher = declare(what, declaring).await?;
        Ok(Self {
            slot: Slot::readers(what, publisher),
            build,
        })
    }

    async fn to_follower(
        what: &str,
        device: Option<&ProducerRef>,
        declaring: impl Future<Output = peppygen::Result<LinkedPublisher>>,
        build: Build,
    ) -> peppygen::Result<Self> {
        let publisher = declare(what, declaring).await?;
        Ok(Self {
            slot: Slot::follower(what, device, publisher),
            build,
        })
    }
}

impl Publisher<JointBuild> {
    pub async fn send(
        &self,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> bool {
        self.emit(timestamp, |timestamp| {
            (self.build)(
                timestamp,
                positions.to_vec(),
                velocities.to_vec(),
                Vec::new(),
            )
        })
        .await
        .is_some_and(|emitted| emitted.published)
    }
}

impl Publisher<OpeningBuild> {
    pub async fn send(
        &self,
        timestamp: SystemTime,
        opening: f64,
        max_effort: Option<PositiveFinite>,
    ) {
        let max_effort = max_effort.map_or(0.0, PositiveFinite::get);
        self.emit(timestamp, |timestamp| {
            (self.build)(timestamp, opening, max_effort)
        })
        .await;
    }
}

impl Publisher<PoseBuild> {
    pub async fn send(&self, frame: &str, measured_at: SystemTime, pose: &Isometry3<f64>) {
        let (position, orientation) = pose_arrays(pose);
        self.emit(measured_at, |timestamp| {
            (self.build)(frame.to_owned(), timestamp, position, orientation)
        })
        .await;
    }
}

impl Publisher<ApertureBuild> {
    pub async fn relay(&self, measured: &GripperState) {
        self.emit(measured.timestamp, |timestamp| {
            (self.build)(
                timestamp,
                measured.fraction,
                measured.effort,
                measured.max_effort,
            )
        })
        .await;
    }
}

impl Publisher<StatusBuild> {
    pub async fn send(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) {
        self.emit(timestamp, |timestamp| {
            (self.build)(timestamp, distance, link_a, link_b, throttling, stopped)
        })
        .await;
    }
}

impl Publisher<LimbStateBuild> {
    pub async fn send(&self, frame: &str, s: &LimbStateSnapshot) -> Option<SystemTime> {
        let grasp_points = s
            .poses
            .iter()
            .map(|pose| {
                let (position, orientation) = pose_arrays(pose);
                limb_states::MessageGraspPointsItem {
                    position,
                    orientation,
                }
            })
            .collect();
        let names = limb_names();
        self.emit(s.measured_at, move |timestamp| {
            (self.build)(
                frame.to_owned(),
                timestamp,
                names.arm_names,
                names.joints_per_arm,
                s.joints.into_array().concat(),
                grasp_points,
                names.gripper_names,
                s.openings.into_array().to_vec(),
            )
        })
        .await
        .map(|emitted| emitted.timestamp)
    }
}

struct Emitted {
    timestamp: SystemTime,
    published: bool,
}

impl<Build> Publisher<Build> {
    async fn emit(
        &self,
        timestamp: SystemTime,
        build: impl FnOnce(SystemTime) -> peppygen::Result<Payload>,
    ) -> Option<Emitted> {
        let published = self.slot.publish(build(timestamp)).await?;
        Some(Emitted {
            timestamp,
            published,
        })
    }
}

pub struct Publishers {
    arm_setpoints: PerArm<Publisher<JointBuild>, ARMS>,
    gripper_setpoints: PerArm<Publisher<OpeningBuild>, ARMS>,
    arm_states: PerArm<Publisher<JointBuild>, ARMS>,
    gripper_states: PerArm<Publisher<ApertureBuild>, ARMS>,
    arm_pose_states: PerArm<Publisher<PoseBuild>, ARMS>,
    status: Publisher<StatusBuild>,
    limb_states: Publisher<LimbStateBuild>,
    transforms: Slot,
    joint_transforms: JointTransforms,
    tree: Arc<RobotTree>,
    measured_by: TreePublisher,
    robot_frame: String,
}

impl Publishers {
    pub async fn declare(
        runner: &NodeRunner,
        joint_transforms: JointTransforms,
        tree: Arc<RobotTree>,
    ) -> peppygen::Result<Self> {
        let processor = runner.processor();
        Ok(Self {
            robot_frame: joint_transforms.robot_frame().to_owned(),
            joint_transforms,
            tree,
            measured_by: TreePublisher {
                core_node: processor.bound_core_node().to_owned(),
                instance_id: processor.bound_instance_id().to_owned(),
            },
            arm_setpoints: PerArm::new([
                Publisher::to_follower(
                    "left_arm joint_setpoints",
                    write_access::left_arm::bound_producer(runner),
                    left_arm::joint_setpoints::declare_publisher(runner),
                    left_arm::joint_setpoints::build_message as JointBuild,
                )
                .await?,
                Publisher::to_follower(
                    "right_arm joint_setpoints",
                    write_access::right_arm::bound_producer(runner),
                    right_arm::joint_setpoints::declare_publisher(runner),
                    right_arm::joint_setpoints::build_message as JointBuild,
                )
                .await?,
            ]),
            gripper_setpoints: PerArm::new([
                Publisher::to_follower(
                    "left_gripper gripper_setpoints",
                    write_access::left_gripper::bound_producer(runner),
                    left_gripper::gripper_setpoints::declare_publisher(runner),
                    left_gripper::gripper_setpoints::build_message as OpeningBuild,
                )
                .await?,
                Publisher::to_follower(
                    "right_gripper gripper_setpoints",
                    write_access::right_gripper::bound_producer(runner),
                    right_gripper::gripper_setpoints::declare_publisher(runner),
                    right_gripper::gripper_setpoints::build_message as OpeningBuild,
                )
                .await?,
            ]),
            arm_states: PerArm::new([
                Publisher::to_readers(
                    "upstream left_arm joint_states",
                    leader_left_arm::joint_states::declare_publisher(runner),
                    leader_left_arm::joint_states::build_message as JointBuild,
                )
                .await?,
                Publisher::to_readers(
                    "upstream right_arm joint_states",
                    leader_right_arm::joint_states::declare_publisher(runner),
                    leader_right_arm::joint_states::build_message as JointBuild,
                )
                .await?,
            ]),
            gripper_states: PerArm::new([
                Publisher::to_readers(
                    "upstream left_gripper gripper_states",
                    leader_left_gripper::gripper_states::declare_publisher(runner),
                    leader_left_gripper::gripper_states::build_message as ApertureBuild,
                )
                .await?,
                Publisher::to_readers(
                    "upstream right_gripper gripper_states",
                    leader_right_gripper::gripper_states::declare_publisher(runner),
                    leader_right_gripper::gripper_states::build_message as ApertureBuild,
                )
                .await?,
            ]),
            arm_pose_states: PerArm::new([
                Publisher::to_readers(
                    "upstream left_arm pose_states",
                    leader_left_arm_pose::pose_states::declare_publisher(runner),
                    leader_left_arm_pose::pose_states::build_message as PoseBuild,
                )
                .await?,
                Publisher::to_readers(
                    "upstream right_arm pose_states",
                    leader_right_arm_pose::pose_states::declare_publisher(runner),
                    leader_right_arm_pose::pose_states::build_message as PoseBuild,
                )
                .await?,
            ]),
            status: Publisher::to_readers(
                "collision_status",
                collision_status::declare_publisher(runner),
                collision_status::build_message as StatusBuild,
            )
            .await?,
            limb_states: Publisher::to_readers(
                "limb_states",
                limb_states::declare_publisher(runner),
                limb_states::build_message as LimbStateBuild,
            )
            .await?,
            transforms: Slot::readers(
                "transforms",
                declare("transforms", transforms::declare_publisher(runner)).await?,
            ),
        })
    }
}

impl ArmPort for Publishers {
    async fn arm_setpoint(
        &self,
        arm: ArmId,
        at: SystemTime,
        position: &JointVec,
        velocity: &JointVec,
    ) -> bool {
        self.arm_setpoints[arm].send(at, position, velocity).await
    }

    async fn gripper_setpoint(
        &self,
        arm: ArmId,
        at: SystemTime,
        opening: f64,
        effort: Option<PositiveFinite>,
    ) {
        self.gripper_setpoints[arm].send(at, opening, effort).await;
    }

    async fn relay_arm(&self, arm: ArmId, measured: &ArmState, pose: &Isometry3<f64>) {
        self.arm_states[arm]
            .send(
                measured.timestamp,
                &measured.positions,
                &measured.velocities,
            )
            .await;
        self.arm_pose_states[arm]
            .send(&self.robot_frame, measured.timestamp, pose)
            .await;
    }

    async fn relay_gripper(&self, arm: ArmId, measured: &GripperState) {
        self.gripper_states[arm].relay(measured).await;
    }

    async fn send_status(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) {
        self.status
            .send(timestamp, distance, link_a, link_b, throttling, stopped)
            .await;
    }

    async fn send_limb_states(&self, snapshot: &LimbStateSnapshot) {
        let Some(timestamp) = self.limb_states.send(&self.robot_frame, snapshot).await else {
            return;
        };
        let message =
            self.joint_transforms
                .message_at(timestamp, &snapshot.joints, &snapshot.openings);
        self.transforms
            .publish_transforms(&self.tree, &self.measured_by, message)
            .await;
    }
}

async fn declare<Declared>(
    what: &str,
    declaring: impl Future<Output = peppygen::Result<Declared>>,
) -> peppygen::Result<Declared> {
    declaring
        .await
        .inspect_err(|e| error!("declare {what} publisher: {e}"))
}
