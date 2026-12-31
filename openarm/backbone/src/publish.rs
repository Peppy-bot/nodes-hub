//! Every publisher the backbone owns, and the one path that builds, publishes
//! and reports a message. (Peppy vocabulary throughout: a *publisher* sends on
//! a topic, either to every reader of a slot that this node implements, or, as
//! the *writer* of a slot, to the one device linked to it; "wire" below means
//! the encoded message on the transport, nothing else.)
//!
//! Each slot is its own generated module, so two slots carrying the same schema
//! expose two distinct `build_message` items. Holding the builder as a function
//! pointer lets one [`Publisher`] serve both arms, and the send path is written
//! once instead of once per slot.
//!
//! The backbone declares every slot at bringup and publishes its measured states
//! whether or not anything is linked to it. A setpoint reaches a follower only
//! under this node's write access to it. A slot that cannot be declared at all
//! is a bringup fault and takes the node down.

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
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use tracing::{error, warn};

use arm_control_core::publish::{ArmPort, LimbStateSnapshot};
use arm_control_core::robot::ARMS;
use arm_control_core::streams::{ArmState, GripperState};
use arm_control_core::transforms::JointTransforms;
use arm_control_core::types::limb_names;

/// A joint vector slot: `joint_setpoints` downstream and `joint_states`
/// upstream share this schema.
type JointBuild = fn(SystemTime, Vec<f64>, Vec<f64>, Vec<f64>) -> peppygen::Result<Payload>;

/// A commanded aperture: the opening fraction and the effort cap to relay.
type OpeningBuild = fn(SystemTime, f64, f64) -> peppygen::Result<Payload>;

/// A measured aperture: the opening fraction, the measured effort, and the
/// follower's effort ceiling.
type ApertureBuild = fn(SystemTime, f64, f64, f64) -> peppygen::Result<Payload>;

/// An end-effector pose in a frame: position and scalar-last quaternion.
type PoseBuild = fn(String, SystemTime, [f64; 3], [f64; 4]) -> peppygen::Result<Payload>;

/// The governor proximity readout: nearest-pair distance and links, plus the
/// disposition of the commanded motion.
type StatusBuild = fn(SystemTime, f64, String, String, bool, bool) -> peppygen::Result<Payload>;

/// The whole-robot state snapshot: its frame, the name tables, the joint
/// vectors flattened per the limb_state contract's slicing rule, each arm's
/// grasp point and each gripper's opening.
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

/// The transforms of one measurement, each a record of a child frame placed
/// in its parent frame, and when they all started.
type TransformsBuild =
    fn(SystemTime, Vec<transforms::MessageTransformsItem>, SystemTime) -> peppygen::Result<Payload>;

/// Whom the messages of a slot go to.
enum Outlet {
    /// Every reader of a slot this node implements.
    Readers(TopicPublisher),
    /// The device linked to a writer slot, under this node's write access to
    /// it; `None` for a slot the launch leaves vacant.
    Follower {
        device: Option<ProducerRef>,
        publisher: Box<LinkedPublisher>,
    },
}

impl Outlet {
    /// Publish `message`. Whether it went out: a vacant slot takes nothing.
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

/// One outbound slot: whom it sends to, that slot's generated
/// `build_message`, and the phrase naming it in a log line.
struct Publisher<Build> {
    outlet: Outlet,
    build: Build,
    what: String,
    /// Throttles this slot's failure logs: a failing build or wire hits every
    /// cycle, and the log must say so once per [`LOG_WINDOW`] per slot, not at
    /// the control rate. One state for both failure kinds (a message either
    /// fails to build or fails to publish, never both). A mutex only because
    /// the coordinator future must be `Send`; it is touched exclusively on
    /// error paths, by one task.
    error_log: Mutex<Throttle>,
}

impl<Build> Publisher<Build> {
    /// The publisher of a slot this node implements.
    async fn to_readers(
        what: &str,
        declaring: impl Future<Output = peppygen::Result<TopicPublisher>>,
        build: Build,
    ) -> peppygen::Result<Self> {
        let publisher = declare(what, declaring).await?;
        Ok(Self::new(what, Outlet::Readers(publisher), build))
    }

    /// The publisher of a writer slot, bound to `device`.
    async fn to_follower(
        what: &str,
        device: Option<&ProducerRef>,
        declaring: impl Future<Output = peppygen::Result<LinkedPublisher>>,
        build: Build,
    ) -> peppygen::Result<Self> {
        let outlet = Outlet::Follower {
            device: device.cloned(),
            publisher: Box::new(declare(what, declaring).await?),
        };
        Ok(Self::new(what, outlet, build))
    }

    fn new(what: &str, outlet: Outlet, build: Build) -> Self {
        Self {
            outlet,
            build,
            what: what.to_owned(),
            error_log: Mutex::new(Throttle::new(LOG_WINDOW)),
        }
    }
}

impl Publisher<JointBuild> {
    /// Publish one limb's joint vector at `timestamp`: the send time of a
    /// command, the time of the measurement of a relayed state. Efforts ride
    /// empty: this backbone neither commands nor measures them, which the
    /// contract spells as an empty list rather than a vector of zeros.
    /// Whether it was published.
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
    /// Publish one gripper's governed opening fraction and the effort cap to
    /// relay (`None` rides as the wire's 0: no preference, leaving the
    /// follower's configured ceiling in charge), sent at `timestamp`.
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
    /// Publish one arm's measured end-effector pose in `frame`, the robot
    /// frame, at `measured_at`, the time of the joints it comes from. What
    /// lets a Cartesian leader hold no kinematics of its own.
    pub async fn send(&self, frame: &str, measured_at: SystemTime, pose: &Isometry3<f64>) {
        let (position, orientation) = pose_arrays(pose);
        self.emit(measured_at, |timestamp| {
            (self.build)(frame.to_owned(), timestamp, position, orientation)
        })
        .await;
    }
}

impl Publisher<ApertureBuild> {
    /// Relay one gripper's measured state as its follower reported it, at the
    /// time its follower measured it.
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
    /// Publish the governor proximity readout at `timestamp`.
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
    /// Publish one whole-robot snapshot in `frame`, the robot frame, at the
    /// time it holds at: joint vectors concatenated in arm order, one grasp
    /// point per arm, the name tables labelling every index.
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

impl Publisher<TransformsBuild> {
    /// Publish `message`, the transforms of one measurement, under its
    /// timestamp.
    pub async fn send(&self, message: MovingMessage) {
        let records = message
            .transforms
            .into_iter()
            .map(|t| transforms::MessageTransformsItem {
                frame: t.frame,
                child_frame: t.child_frame,
                position: t.position,
                orientation: t.orientation,
            })
            .collect();
        self.emit(message.timestamp, |timestamp| {
            (self.build)(timestamp, records, message.start_timestamp)
        })
        .await;
    }
}

/// A message formed under `timestamp`, and whether it was published.
struct Emitted {
    timestamp: SystemTime,
    published: bool,
}

impl<Build> Publisher<Build> {
    /// Emit one failure line for this slot, at most once per throttle window.
    fn log_throttled(&self, emit: impl FnOnce()) {
        let mut error_log = self.error_log.lock().expect("no panic while logging");
        if error_log.admit() {
            emit();
        }
    }

    /// Build under `timestamp` and publish, naming the slot in either
    /// failure. A publish error is a transient wire condition; a build error
    /// means the message was never formed. Neither is fatal: the next tick
    /// tries again. What became of the message, once it was formed.
    async fn emit(
        &self,
        timestamp: SystemTime,
        build: impl FnOnce(SystemTime) -> peppygen::Result<Payload>,
    ) -> Option<Emitted> {
        let msg = match build(timestamp) {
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
        Some(Emitted {
            timestamp,
            published: sent.unwrap_or(false),
        })
    }
}

/// Every publisher the coordination loop owns, declared once at bringup.
pub struct Publishers {
    /// The governed joint setpoints, one per arm follower.
    arm_setpoints: PerArm<Publisher<JointBuild>, ARMS>,
    /// The governed gripper opening fractions, one per gripper follower.
    gripper_setpoints: PerArm<Publisher<OpeningBuild>, ARMS>,
    /// Each arm's measured state, relayed on its leader slot so the leading
    /// node reads the same states a follower gives the backbone.
    arm_states: PerArm<Publisher<JointBuild>, ARMS>,
    /// Each gripper's measured state, relayed on its leader slot.
    gripper_states: PerArm<Publisher<ApertureBuild>, ARMS>,
    /// Each arm's measured end-effector pose, on its Cartesian leader slot.
    arm_pose_states: PerArm<Publisher<PoseBuild>, ARMS>,
    /// The governor proximity readout, on its contract-backed topic.
    status: Publisher<StatusBuild>,
    /// The whole-robot state snapshot, on its contract-backed topic.
    limb_states: Publisher<LimbStateBuild>,
    /// The transforms of the joints each snapshot measures, on transforms.
    transforms: Publisher<TransformsBuild>,
    /// What the transforms of a snapshot are worked out from.
    joint_transforms: JointTransforms,
    /// The robot's tree, which takes each message of the transforms of a
    /// snapshot as it is published, under `measured_by`.
    tree: Arc<RobotTree>,
    /// This backbone as a publisher of the robot's tree: its core node and
    /// its instance id.
    measured_by: TreePublisher,
    /// The robot frame, which every measured pose this node publishes is in.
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
            transforms: Publisher::to_readers(
                "transforms",
                transforms::declare_publisher(runner),
                transforms::build_message as TransformsBuild,
            )
            .await?,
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

    /// Publish the operator readout: the nearest checked pair's signed distance
    /// and link names, plus the governor's disposition of the commanded motion,
    /// at `timestamp`.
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

    /// Publish one whole-robot state snapshot, then the transforms of the
    /// joints it measures under the same timestamp, which the robot's tree
    /// takes as they are published, so a command in a link the backbone
    /// measures is placed by them.
    async fn send_limb_states(&self, snapshot: &LimbStateSnapshot) {
        let Some(timestamp) = self.limb_states.send(&self.robot_frame, snapshot).await else {
            return;
        };
        let message =
            match self
                .joint_transforms
                .message_at(timestamp, &snapshot.joints, &snapshot.openings)
            {
                Ok(message) => message,
                Err(e) => {
                    return self
                        .transforms
                        .log_throttled(|| error!("transforms build: {e}"));
                }
            };
        if let Err(e) = self.tree.take_moving(&self.measured_by, &message) {
            self.transforms
                .log_throttled(|| error!("the robot's tree refused the transforms: {e}"));
        }
        self.transforms.send(message).await;
    }
}

/// Declare one publisher, naming it in the error.
async fn declare<Declared>(
    what: &str,
    declaring: impl Future<Output = peppygen::Result<Declared>>,
) -> peppygen::Result<Declared> {
    declaring
        .await
        .inspect_err(|e| error!("declare {what} publisher: {e}"))
}
