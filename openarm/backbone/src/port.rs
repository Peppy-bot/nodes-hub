//! The node's port of the coordination loop ([`Outputs`]): every publisher
//! the backbone owns, each message built from arm_control_core's under the
//! timestamp the loop gives it and published, or the reason it did not go
//! out. (Peppy vocabulary throughout: a *publisher* sends on a topic; a
//! pairing *slot* carries one direction of a pairing's two one-way streams to
//! its one *peer*; "wire" below means the encoded message on the transport,
//! nothing else.)
//!
//! Each pairing slot is its own generated module, so two slots carrying the
//! same schema expose two distinct `build_message` items. Holding the builder
//! as a function pointer lets one [`Publisher`] serve both arms of a pairing,
//! and the send path is written once for every slot.
//!
//! Publishing on an unpaired slot is a legal no-op, so the backbone declares
//! every slot at bringup and publishes regardless; a follower simply starts
//! tracking once its pair is established. A slot that cannot be declared at
//! all is a bringup fault and takes the node down.

use std::future::Future;
use std::sync::Arc;
use std::time::SystemTime;

use arm_control_core::outputs::{LimbStateSnapshot, Outputs, Publishers};
use arm_control_core::robot::ARMS;
use arm_control_core::streams::GripperState;
use arm_control_core::transforms::JointTransforms;
use arm_control_core::types::limb_names;
use control_core::geometry::pose_arrays;
use control_core::port::PortError;
use control_core::robot_tree::RobotTree;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::NodeRunner;
use peppygen::emitted_topics::collision_status::collision_status;
use peppygen::emitted_topics::limb_state::limb_states;
use peppygen::emitted_topics::transforms::transforms;
use peppygen::paired_topics::{
    leader_left_arm, leader_left_arm_pose, leader_left_gripper, leader_right_arm,
    leader_right_arm_pose, leader_right_gripper, left_arm, left_gripper, right_arm, right_gripper,
};
use peppylib::{Payload, TopicPublisher};
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;
use tracing::error;

use crate::clock;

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

/// One outbound slot: its declared publisher and that slot's generated
/// `build_message`.
pub struct Publisher<Build> {
    publisher: TopicPublisher,
    build: Build,
}

impl<Build> Publisher<Build> {
    async fn declare(
        what: &str,
        declaring: impl Future<Output = peppygen::Result<TopicPublisher>>,
        build: Build,
    ) -> peppygen::Result<Self> {
        Ok(Self {
            publisher: declare(what, declaring).await?,
            build,
        })
    }

    /// Publish `message`, or say why it was not built or not published.
    async fn publish(&self, message: peppygen::Result<Payload>) -> Result<(), PortError> {
        let message = message.map_err(|e| PortError::Build(e.to_string()))?;
        self.publisher
            .publish(message)
            .await
            .map_err(|e| PortError::Publish(e.to_string()))
    }
}

impl Publisher<JointBuild> {
    /// Publish one limb's joint vector. Efforts ride empty: this backbone
    /// neither commands nor measures them, which the contract spells as an
    /// empty list.
    async fn send(
        &self,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> Result<(), PortError> {
        self.publish((self.build)(
            timestamp,
            positions.to_vec(),
            velocities.to_vec(),
            Vec::new(),
        ))
        .await
    }
}

impl Publisher<OpeningBuild> {
    /// Publish one gripper's governed opening fraction and the effort cap to
    /// relay (`None` rides as the wire's 0: no preference, leaving the
    /// follower's configured ceiling in charge).
    async fn send(
        &self,
        timestamp: SystemTime,
        opening: f64,
        max_effort: Option<f64>,
    ) -> Result<(), PortError> {
        self.publish((self.build)(timestamp, opening, max_effort.unwrap_or(0.0)))
            .await
    }
}

impl Publisher<PoseBuild> {
    /// Publish one arm's measured end-effector pose in `frame`, the robot
    /// frame, at `timestamp`, the time of the joints it comes from. What lets
    /// a Cartesian leader hold no kinematics of its own.
    async fn send(
        &self,
        frame: &str,
        timestamp: SystemTime,
        pose: &Isometry3<f64>,
    ) -> Result<(), PortError> {
        let (position, orientation) = pose_arrays(pose);
        self.publish((self.build)(
            frame.to_owned(),
            timestamp,
            position,
            orientation,
        ))
        .await
    }
}

impl Publisher<ApertureBuild> {
    /// Relay one gripper's measured state as its follower reported it.
    async fn send(&self, timestamp: SystemTime, measured: &GripperState) -> Result<(), PortError> {
        self.publish((self.build)(
            timestamp,
            measured.fraction,
            measured.effort,
            measured.max_effort,
        ))
        .await
    }
}

impl Publisher<StatusBuild> {
    /// Publish the governor proximity readout.
    async fn send(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> Result<(), PortError> {
        self.publish((self.build)(
            timestamp, distance, link_a, link_b, throttling, stopped,
        ))
        .await
    }
}

impl Publisher<LimbStateBuild> {
    /// Publish one whole-robot snapshot in `frame`, the robot frame, at the
    /// time it holds at: joint vectors concatenated in arm order, one grasp
    /// point per arm, the name tables labelling every index.
    async fn send(&self, frame: &str, s: &LimbStateSnapshot) -> Result<(), PortError> {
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
        self.publish((self.build)(
            frame.to_owned(),
            s.measured_at,
            names.arm_names,
            names.joints_per_arm,
            s.joints.into_array().concat(),
            grasp_points,
            names.gripper_names,
            s.openings.into_array().to_vec(),
        ))
        .await
    }
}

impl Publisher<TransformsBuild> {
    /// Publish `message`, the transforms of one measurement, under its
    /// timestamp.
    async fn send(&self, message: MovingMessage) -> Result<(), PortError> {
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
        self.publish((self.build)(
            message.timestamp,
            records,
            message.start_timestamp,
        ))
        .await
    }
}

/// Every publisher the coordination loop sends on, declared once at bringup.
pub struct Port {
    /// The governed joint setpoints, one per paired arm.
    arm_setpoints: PerArm<Publisher<JointBuild>, ARMS>,
    /// The governed gripper opening fractions, one per paired gripper.
    gripper_setpoints: PerArm<Publisher<OpeningBuild>, ARMS>,
    /// Each arm's measured state, relayed up its leader slot so the leading
    /// node sees the same back-channel a follower gives the backbone.
    arm_states: PerArm<Publisher<JointBuild>, ARMS>,
    /// Each gripper's measured state, relayed up its leader slot.
    gripper_states: PerArm<Publisher<ApertureBuild>, ARMS>,
    /// Each arm's measured end-effector pose, relayed up its Cartesian leader
    /// slot in pose mode (an unpaired slot is a no-op).
    arm_pose_states: PerArm<Publisher<PoseBuild>, ARMS>,
    /// The governor proximity readout, on its contract-backed topic.
    status: Publisher<StatusBuild>,
    /// The whole-robot state snapshot, on its contract-backed topic.
    limb_states: Publisher<LimbStateBuild>,
    /// The transforms of the joints each snapshot measures, on transforms.
    transforms: Publisher<TransformsBuild>,
}

/// The coordination loop's outputs, each publisher declared on `runner`, each
/// message stamped on the runtime clock, the transforms of each snapshot
/// worked out by `joint_transforms` and taken into `tree` as this instance
/// publishes them: its core node and its instance id.
pub async fn publishers(
    runner: &NodeRunner,
    joint_transforms: JointTransforms,
    tree: Arc<RobotTree>,
) -> peppygen::Result<Publishers<Port>> {
    let processor = runner.processor();
    let port = Port {
        arm_setpoints: PerArm::new([
            Publisher::declare(
                "left_arm joint_setpoints",
                left_arm::joint_setpoints::declare_publisher(runner),
                left_arm::joint_setpoints::build_message as JointBuild,
            )
            .await?,
            Publisher::declare(
                "right_arm joint_setpoints",
                right_arm::joint_setpoints::declare_publisher(runner),
                right_arm::joint_setpoints::build_message as JointBuild,
            )
            .await?,
        ]),
        gripper_setpoints: PerArm::new([
            Publisher::declare(
                "left_gripper gripper_setpoints",
                left_gripper::gripper_setpoints::declare_publisher(runner),
                left_gripper::gripper_setpoints::build_message as OpeningBuild,
            )
            .await?,
            Publisher::declare(
                "right_gripper gripper_setpoints",
                right_gripper::gripper_setpoints::declare_publisher(runner),
                right_gripper::gripper_setpoints::build_message as OpeningBuild,
            )
            .await?,
        ]),
        arm_states: PerArm::new([
            Publisher::declare(
                "upstream left_arm joint_states",
                leader_left_arm::joint_states::declare_publisher(runner),
                leader_left_arm::joint_states::build_message as JointBuild,
            )
            .await?,
            Publisher::declare(
                "upstream right_arm joint_states",
                leader_right_arm::joint_states::declare_publisher(runner),
                leader_right_arm::joint_states::build_message as JointBuild,
            )
            .await?,
        ]),
        gripper_states: PerArm::new([
            Publisher::declare(
                "upstream left_gripper gripper_states",
                leader_left_gripper::gripper_states::declare_publisher(runner),
                leader_left_gripper::gripper_states::build_message as ApertureBuild,
            )
            .await?,
            Publisher::declare(
                "upstream right_gripper gripper_states",
                leader_right_gripper::gripper_states::declare_publisher(runner),
                leader_right_gripper::gripper_states::build_message as ApertureBuild,
            )
            .await?,
        ]),
        arm_pose_states: PerArm::new([
            Publisher::declare(
                "upstream left_arm pose_states",
                leader_left_arm_pose::pose_states::declare_publisher(runner),
                leader_left_arm_pose::pose_states::build_message as PoseBuild,
            )
            .await?,
            Publisher::declare(
                "upstream right_arm pose_states",
                leader_right_arm_pose::pose_states::declare_publisher(runner),
                leader_right_arm_pose::pose_states::build_message as PoseBuild,
            )
            .await?,
        ]),
        status: Publisher::declare(
            "collision_status",
            collision_status::declare_publisher(runner),
            collision_status::build_message as StatusBuild,
        )
        .await?,
        limb_states: Publisher::declare(
            "limb_states",
            limb_states::declare_publisher(runner),
            limb_states::build_message as LimbStateBuild,
        )
        .await?,
        transforms: Publisher::declare(
            "transforms",
            transforms::declare_publisher(runner),
            transforms::build_message as TransformsBuild,
        )
        .await?,
    };
    let measured_by = TreePublisher {
        core_node: processor.bound_core_node().to_owned(),
        instance_id: processor.bound_instance_id().to_owned(),
    };
    Ok(Publishers::new(
        port,
        clock::now_ns,
        joint_transforms,
        tree,
        measured_by,
    ))
}

impl Outputs for Port {
    async fn send_arm_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> Result<(), PortError> {
        self.arm_setpoints[arm]
            .send(timestamp, positions, velocities)
            .await
    }

    async fn send_gripper_setpoint(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        opening: f64,
        max_effort: Option<f64>,
    ) -> Result<(), PortError> {
        self.gripper_setpoints[arm]
            .send(timestamp, opening, max_effort)
            .await
    }

    async fn relay_arm_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        positions: &JointVec,
        velocities: &JointVec,
    ) -> Result<(), PortError> {
        self.arm_states[arm]
            .send(timestamp, positions, velocities)
            .await
    }

    async fn relay_arm_pose(
        &self,
        arm: ArmId,
        frame: &str,
        timestamp: SystemTime,
        pose: &Isometry3<f64>,
    ) -> Result<(), PortError> {
        self.arm_pose_states[arm].send(frame, timestamp, pose).await
    }

    async fn relay_gripper_state(
        &self,
        arm: ArmId,
        timestamp: SystemTime,
        measured: &GripperState,
    ) -> Result<(), PortError> {
        self.gripper_states[arm].send(timestamp, measured).await
    }

    async fn send_status(
        &self,
        timestamp: SystemTime,
        distance: f64,
        link_a: String,
        link_b: String,
        throttling: bool,
        stopped: bool,
    ) -> Result<(), PortError> {
        self.status
            .send(timestamp, distance, link_a, link_b, throttling, stopped)
            .await
    }

    async fn send_limb_states(
        &self,
        frame: &str,
        snapshot: &LimbStateSnapshot,
    ) -> Result<(), PortError> {
        self.limb_states.send(frame, snapshot).await
    }

    async fn send_transforms(&self, message: MovingMessage) -> Result<(), PortError> {
        self.transforms.send(message).await
    }
}

/// Declare one publisher, naming it in the error.
async fn declare(
    what: &str,
    declaring: impl Future<Output = peppygen::Result<TopicPublisher>>,
) -> peppygen::Result<TopicPublisher> {
    declaring
        .await
        .inspect_err(|e| error!("declare {what} publisher: {e}"))
}
