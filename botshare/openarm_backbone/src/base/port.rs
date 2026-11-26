//! The node's port of the base's control loop ([`BasePort`]): the generated
//! publishers of joint_link's joint_setpoints, base_state's base_states,
//! drive_link's drive_states and transforms, each message built from
//! base_control_core's, and the generated goal contexts of base_motion's
//! drive_base and move_base ([`Generated`]), each goal ended and given its
//! feedback from base_control_core's ([`GoalContext`], [`MoveFeedback`]).

use std::sync::Arc;
use std::time::SystemTime;

use base_control_core::config::MotionLimits;
use base_control_core::control::{Ending, Outcome, Publishers};
use base_control_core::port::{
    BasePort, BaseState, DriveState, GoalContext, GoalEnd, MoveFeedback,
};
use control_core::odometry::WheelSetpoint;
use control_core::port::PortError;
use control_core::robot_tree::RobotTree;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::emitted_topics::base_state::base_states;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::paired_topics::base::joint_setpoints;
use peppygen::paired_topics::leader_base::drive_states;
use peppygen::{NodeRunner, Result};
use peppylib::{Payload, TopicPublisher};

use crate::generated::Generated;
use crate::transforms;

/// The publishers of the topics the base's control loop publishes on.
pub struct Port {
    wheels: TopicPublisher,
    base_states: TopicPublisher,
    drive_states: TopicPublisher,
    transforms: TopicPublisher,
}

/// The base's control loop's topics, each publisher declared on `runner` but
/// `transforms`, the node's one publisher of transforms, which the arms'
/// port shares; each message of the base's transforms taken into `tree` as
/// this instance publishes it: its core node and its instance id.
pub async fn publishers(
    runner: &NodeRunner,
    tree: Arc<RobotTree>,
    transforms: TopicPublisher,
) -> Result<Publishers<Port>> {
    let processor = runner.processor();
    let port = Port {
        wheels: joint_setpoints::declare_publisher(runner).await?,
        base_states: base_states::declare_publisher(runner).await?,
        drive_states: drive_states::declare_publisher(runner).await?,
        transforms,
    };
    let measured_by = TreePublisher {
        core_node: processor.bound_core_node().to_owned(),
        instance_id: processor.bound_instance_id().to_owned(),
    };
    Ok(Publishers::new(port, tree, measured_by))
}

/// Publish `message` on `publisher`, or say why it was not built or not
/// published.
async fn publish(
    publisher: &TopicPublisher,
    message: Result<Payload>,
) -> std::result::Result<(), PortError> {
    let message = message.map_err(|e| PortError::Build(e.to_string()))?;
    publisher
        .publish(message)
        .await
        .map_err(|e| PortError::Publish(e.to_string()))
}

impl BasePort for Port {
    type DriveContext = Generated<drive_base::GoalContext>;
    type MoveContext = Generated<move_base::GoalContext>;

    async fn send_wheel_setpoint(
        &self,
        timestamp: SystemTime,
        setpoint: WheelSetpoint,
    ) -> std::result::Result<(), PortError> {
        let message = joint_setpoints::build_message(
            timestamp,
            setpoint.positions,
            setpoint.rates,
            Vec::new(),
        );
        publish(&self.wheels, message).await
    }

    async fn send_base_state(&self, state: BaseState) -> std::result::Result<(), PortError> {
        let message = base_states::build_message(
            state.timestamp,
            state.odometry_start,
            state.frame.to_owned(),
            state.child_frame.to_owned(),
            base_states::MessagePose {
                position: state.position,
                orientation: state.orientation,
            },
            base_states::MessageTwist {
                linear_velocity: state.linear_velocity,
                angular_velocity: state.angular_velocity,
            },
            state.mode.as_str().to_owned(),
            state.parts_within_footprint,
        );
        publish(&self.base_states, message).await
    }

    async fn send_drive_state(&self, drive: DriveState) -> std::result::Result<(), PortError> {
        let DriveState {
            state,
            limits: MotionLimits { linear, angular },
            follow_state,
        } = drive;
        let message = drive_states::build_message(
            state.timestamp,
            state.odometry_start,
            state.frame.to_owned(),
            state.child_frame.to_owned(),
            drive_states::MessagePose {
                position: state.position,
                orientation: state.orientation,
            },
            drive_states::MessageTwist {
                linear_velocity: state.linear_velocity,
                angular_velocity: state.angular_velocity,
            },
            state.mode.as_str().to_owned(),
            state.parts_within_footprint,
            drive_states::MessageLinearLimits {
                min_velocity: linear.min_velocity,
                max_velocity: linear.max_velocity,
                max_acceleration: linear.max_acceleration,
                max_deceleration: linear.max_deceleration,
                deadband: linear.deadband,
                rest_velocity: linear.rest_velocity,
            },
            drive_states::MessageAngularLimits {
                min_rate: angular.min_rate,
                max_rate: angular.max_rate,
                max_acceleration: angular.max_acceleration,
                max_deceleration: angular.max_deceleration,
                deadband: angular.deadband,
                rest_rate: angular.rest_rate,
            },
            follow_state.as_str().to_owned(),
        );
        publish(&self.drive_states, message).await
    }

    async fn send_transforms(&self, message: MovingMessage) -> std::result::Result<(), PortError> {
        publish(&self.transforms, transforms::payload(message)).await
    }
}

/// base_control_core's goal context for the generated context of `$action`:
/// the control loop reads each accepted goal's cancel and ends it, its final
/// pose given as `$action`'s `$final_pose` type. Written once here because the
/// two generated contexts carry distinct types with an identical surface.
macro_rules! goal_context {
    ($action:ident::$final_pose:ident) => {
        impl GoalContext for Generated<$action::GoalContext> {
            fn cancel_reason(&self) -> Option<String> {
                self.0
                    .cancel_cause()
                    .map(|cause| cause.reason().to_string())
            }

            async fn end(&self, end: GoalEnd) -> std::result::Result<(), String> {
                let GoalEnd {
                    outcome,
                    final_pose,
                    action_time_s,
                } = end;
                let final_pose = $action::$final_pose {
                    frame: final_pose.frame.to_owned(),
                    timestamp: final_pose.timestamp,
                    position: final_pose.position,
                    orientation: final_pose.orientation,
                };
                let ended = match outcome {
                    Outcome::Ending(Ending::Completed) => {
                        self.0.complete(final_pose, action_time_s).await
                    }
                    Outcome::Ending(Ending::Cancelled(reason)) => {
                        self.0
                            .complete_cancelled(reason, final_pose, action_time_s)
                            .await
                    }
                    Outcome::Failed(failure) => {
                        let (kind, message) = failure.for_member($action::FailureKind::parse);
                        self.0.fail(kind, message).await
                    }
                };
                ended.map_err(|e| e.to_string())
            }
        }
    };
}

goal_context!(drive_base::DriveBaseResultFinalPose);
goal_context!(move_base::MoveBaseResultFinalPose);

impl MoveFeedback for Generated<move_base::GoalContext> {
    async fn publish_feedback(
        &self,
        distance_remaining_m: f64,
        angle_remaining_rad: f64,
    ) -> std::result::Result<(), String> {
        self.0
            .publish_feedback(distance_remaining_m, angle_remaining_rad)
            .await
            .map_err(|e| e.to_string())
    }
}
