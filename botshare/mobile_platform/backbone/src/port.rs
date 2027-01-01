//! Generated publishers, writer turns and action contexts for the base controller.

use std::sync::Arc;
use std::time::SystemTime;

use base_control_core::config::MotionLimits;
use base_control_core::port::{
    BasePort, BaseState, Ending, GoalContext, Located, MoveContext, Outcome, WriterTurn,
};
use base_control_core::transforms::{ODOMETRY_FRAME, ROBOT_FRAME, position_and_orientation};
use control_core::drive_link::FollowState;
use control_core::robot_tree::RobotTree;
use control_core::throttle::{LOG_WINDOW, Throttle};
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::emitted_topics::base::joint_setpoints;
use peppygen::emitted_topics::base_state::base_states;
use peppygen::emitted_topics::drive_link::drive_states;
use peppygen::emitted_topics::transforms::transforms;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{LinkedPublisher, NodeRunner, ProducerRef, Result, Turn, write_access};
use peppylib::{Payload, TopicPublisher};
use robot_description::TransformsError;
use tracing::{error, warn};

use crate::failure::member_kind;

pub type BaseStatus = base_control_core::status::BaseStatus<Writer>;
pub type Event = base_control_core::control::Event<Publishers>;

#[derive(Clone)]
pub struct Writer(pub Turn);

impl WriterTurn for Writer {
    fn is_active(&self) -> bool {
        self.0.is_active()
    }

    fn try_apply(&self) -> Option<impl Sized> {
        self.0.try_apply()
    }
}

macro_rules! goal_context {
    ($name:ident, $action:ident::$final_pose:ident) => {
        pub struct $name(pub $action::GoalContext);

        impl GoalContext for $name {
            type Error = peppygen::Error;

            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            async fn finish(
                &self,
                outcome: Outcome,
                located: Located,
                action_time_s: f64,
            ) -> Result<()> {
                let (position, orientation) = position_and_orientation(located.pose);
                let final_pose = $action::$final_pose {
                    frame: ODOMETRY_FRAME.to_owned(),
                    timestamp: located.timestamp,
                    position,
                    orientation,
                };
                match outcome {
                    Outcome::Ending(Ending::Completed) => {
                        self.0.complete(final_pose, action_time_s).await
                    }
                    Outcome::Ending(Ending::Cancelled(reason)) => {
                        self.0
                            .complete_cancelled(reason, final_pose, action_time_s)
                            .await
                    }
                    Outcome::Failed(failure) => {
                        self.0
                            .fail(member_kind(failure.kind), failure.message)
                            .await
                    }
                }
            }
        }
    };
}

goal_context!(Drive, drive_base::DriveBaseResultFinalPose);
goal_context!(Move, move_base::MoveBaseResultFinalPose);

impl MoveContext for Move {
    async fn publish_feedback(&self, distance_m: f64, angle_rad: f64) -> Result<()> {
        self.0.publish_feedback(distance_m, angle_rad).await
    }
}

/// Whom a topic of the loop goes to: everyone who reads it, or the wheels,
/// under this node's write access to them.
enum Publisher {
    Readers(TopicPublisher),
    Wheels {
        device: ProducerRef,
        publisher: Box<LinkedPublisher>,
    },
}

impl Publisher {
    async fn publish(&self, message: Payload) -> Result<()> {
        match self {
            Self::Readers(publisher) => publisher.publish(message).await,
            Self::Wheels { device, publisher } => publisher.publish(device, message).await,
        }
    }
}

/// One topic the loop publishes on, named `what`, with the throttle of its
/// failure log: a message that fails to build or to publish fails at every
/// step, and the log says so once per [`LOG_WINDOW`] per topic.
struct Slot {
    publisher: Publisher,
    what: &'static str,
    error_log: Throttle,
}

impl Slot {
    fn new(what: &'static str, publisher: Publisher) -> Self {
        Self {
            publisher,
            what,
            error_log: Throttle::new(LOG_WINDOW),
        }
    }

    /// Emit one failure line for this topic, at most once per [`LOG_WINDOW`].
    fn log_throttled(&mut self, emit: impl FnOnce()) {
        if self.error_log.admit() {
            emit();
        }
    }

    /// Publish `message`, the log naming the topic and why when the message
    /// is not built or not sent.
    async fn publish(&mut self, message: Result<Payload>) {
        let what = self.what;
        let message = match message {
            Ok(message) => message,
            Err(e) => return self.log_throttled(|| error!("{what} build: {e}")),
        };
        if let Err(e) = self.publisher.publish(message).await {
            self.log_throttled(|| warn!("{what} publish: {e}"));
        }
    }
}

/// Every publisher the loop owns.
pub struct Publishers {
    wheels: Slot,
    base_states: Slot,
    drive_states: Slot,
    transforms: Slot,
    /// The robot's tree, which takes each message of the base's transforms as
    /// it is published, under `measured_by`.
    tree: Arc<RobotTree>,
    /// This base as a publisher of the robot's tree: its core node and its
    /// instance id.
    measured_by: TreePublisher,
}

impl Publishers {
    pub async fn declare(runner: &NodeRunner, tree: Arc<RobotTree>) -> Result<Self> {
        let processor = runner.processor();
        let to_readers = |what, publisher| Slot::new(what, Publisher::Readers(publisher));
        let wheels = Publisher::Wheels {
            device: write_access::base::bound_producer(runner).clone(),
            publisher: Box::new(joint_setpoints::declare_publisher(runner).await?),
        };
        Ok(Self {
            wheels: Slot::new("wheel joint_setpoints", wheels),
            base_states: to_readers("base_states", base_states::declare_publisher(runner).await?),
            drive_states: to_readers(
                "drive_states",
                drive_states::declare_publisher(runner).await?,
            ),
            transforms: to_readers("transforms", transforms::declare_publisher(runner).await?),
            tree,
            measured_by: TreePublisher {
                core_node: processor.bound_core_node().to_owned(),
                instance_id: processor.bound_instance_id().to_owned(),
            },
        })
    }

    /// The robot's tree the base's transforms go to.
    pub fn tree(&self) -> &Arc<RobotTree> {
        &self.tree
    }
}

/// `message` as the transforms topic carries it.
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

// Both topics carry the same state under distinct generated types.
// This node accepts only models whose parts fit the standalone footprint.
macro_rules! state_message {
    ($topic:ident, $state:ident $(, $field:expr)* $(,)?) => {
        $topic::build_message(
            $state.timestamp,
            $state.odometry_start,
            ODOMETRY_FRAME.to_owned(),
            ROBOT_FRAME.to_owned(),
            $topic::MessagePose {
                position: $state.position,
                orientation: $state.orientation,
            },
            $topic::MessageTwist {
                linear_velocity: $state.linear_velocity,
                angular_velocity: $state.angular_velocity,
            },
            $state.mode.to_owned(),
            true,
            $($field,)*
        )
    };
}

impl BasePort for Publishers {
    type Turn = Writer;
    type Drive = Drive;
    type Move = Move;

    fn now_ns() -> Option<i64> {
        crate::clock::now_ns()
    }

    async fn wheels(&mut self, timestamp: SystemTime, positions: [f64; 2], rates: [f64; 2]) {
        self.wheels
            .publish(joint_setpoints::build_message(
                timestamp,
                positions,
                rates,
                Vec::new(),
            ))
            .await;
    }

    async fn transforms(
        &mut self,
        message: std::result::Result<MovingMessage, TransformsError>,
    ) -> bool {
        let message = match message {
            Ok(message) => message,
            Err(e) => {
                self.transforms
                    .log_throttled(|| error!("transforms build: {e}"));
                return false;
            }
        };
        let taken = self.tree.take_moving(&self.measured_by, &message);
        if let Err(e) = &taken {
            self.transforms
                .log_throttled(|| error!("the robot's tree refused the transforms: {e}"));
        }
        self.transforms.publish(payload(message)).await;
        taken.is_ok()
    }

    async fn base_states(&mut self, state: BaseState) {
        self.base_states
            .publish(state_message!(base_states, state))
            .await;
    }

    async fn drive_states(
        &mut self,
        state: BaseState,
        limits: MotionLimits,
        follow_state: FollowState,
        motion_epoch: u64,
    ) {
        let MotionLimits {
            linear: linear_limits,
            angular: angular_limits,
        } = limits;
        let drive = state_message!(
            drive_states,
            state,
            drive_states::MessageLinearLimits {
                min_velocity: linear_limits.min_velocity,
                max_velocity: linear_limits.max_velocity,
                max_acceleration: linear_limits.max_acceleration,
                max_deceleration: linear_limits.max_deceleration,
                deadband: linear_limits.deadband,
                rest_velocity: linear_limits.rest_velocity,
            },
            drive_states::MessageAngularLimits {
                min_rate: angular_limits.min_rate,
                max_rate: angular_limits.max_rate,
                max_acceleration: angular_limits.max_acceleration,
                max_deceleration: angular_limits.max_deceleration,
                deadband: angular_limits.deadband,
                rest_rate: angular_limits.rest_rate,
            },
            follow_state.as_str().to_string(),
            motion_epoch,
        );
        self.drive_states.publish(drive).await;
    }
}
