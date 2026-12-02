//! The node's port of the base's control loop ([`Port`]): base_control_core's
//! port over the node's messaging, the generated publishers of joint_link's
//! joint_setpoints, base_state's base_states, drive_link's drive_states and
//! transforms, each message built from base_control_core's, and the generated
//! goal contexts of base_motion's drive_base and move_base ([`Generated`]),
//! each goal ended and given its feedback from base_control_core's
//! ([`GoalContext`], [`MoveFeedback`]).

use base_control_core::control::{Ending, Outcome};
use base_control_core::port::{GoalContext, GoalEnd, MoveFeedback};
use peppygen::emitted_topics::base_state::base_states;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::paired_topics::base::joint_setpoints;
use peppygen::paired_topics::leader_base::drive_states;

use crate::generated::Generated;
use crate::transforms;

control_core::messaging!(pub Peppy);

base_control_core::base_port! {
    messaging: Peppy,
    context: Generated,
    drive_base: drive_base,
    move_base: move_base,
    wheels: joint_setpoints,
    base_states: base_states,
    drive_states: drive_states,
    transforms: transforms::payload,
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
