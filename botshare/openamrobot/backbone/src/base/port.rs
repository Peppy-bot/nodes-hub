use std::sync::Arc;
use std::time::SystemTime;

use crate::publish::Slot;
use base_control_core::config::MotionLimits;
use base_control_core::port::{
    BasePort, BaseState, Ending, GoalContext, Located, MoveContext, Outcome, WriterTurn,
};
use base_control_core::transforms::{ODOMETRY_FRAME, ROBOT_FRAME, position_and_orientation};
use control_core::drive_link::FollowState;
use control_core::robot_tree::RobotTree;
use frame_tree::{MovingMessage, Publisher as TreePublisher};
use peppygen::emitted_topics::base::joint_setpoints;
use peppygen::emitted_topics::base_state::base_states;
use peppygen::emitted_topics::drive_link::drive_states;
use peppygen::emitted_topics::transforms::transforms;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{NodeRunner, Result, Turn, write_access};
use robot_description::TransformsError;

use super::failure::member_kind;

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

pub struct Publishers {
    wheels: Slot,
    base_states: Slot,
    drive_states: Slot,
    transforms: Slot,
    motion: crate::motion::Motion,
    tree: Arc<RobotTree>,
    measured_by: TreePublisher,
}

impl Publishers {
    pub async fn declare(
        runner: &NodeRunner,
        tree: Arc<RobotTree>,
        motion: crate::motion::Motion,
    ) -> Result<Self> {
        let processor = runner.processor();
        Ok(Self {
            wheels: Slot::follower(
                "wheel joint_setpoints",
                Some(write_access::base::bound_producer(runner)),
                joint_setpoints::declare_publisher(runner).await?,
            ),
            base_states: Slot::readers(
                "base_states",
                base_states::declare_publisher(runner).await?,
            ),
            drive_states: Slot::readers(
                "drive_states",
                drive_states::declare_publisher(runner).await?,
            ),
            transforms: Slot::readers("transforms", transforms::declare_publisher(runner).await?),
            tree,
            motion,
            measured_by: TreePublisher {
                core_node: processor.bound_core_node().to_owned(),
                instance_id: processor.bound_instance_id().to_owned(),
            },
        })
    }
}

macro_rules! state_message {
    ($topic:ident, $state:ident, $within:expr $(, $field:expr)* $(,)?) => {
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
            $within,
            $($field,)*
        )
    };
}

impl BasePort for Publishers {
    type Turn = Writer;
    type Drive = Drive;
    type Move = Move;

    fn refresh_interlock(&self) {
        self.motion.refresh_drive();
    }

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
        self.transforms
            .publish_transforms(&self.tree, &self.measured_by, message)
            .await
    }

    async fn base_states(&mut self, state: BaseState) {
        self.base_states
            .publish(state_message!(
                base_states,
                state,
                self.motion.within(state.timestamp)
            ))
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
            self.motion.within(state.timestamp),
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
