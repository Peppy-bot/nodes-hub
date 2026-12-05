//! base_navigation's four actions: each goal is checked in the contract's
//! order against what the navigator knows when it arrives
//! ([`Admission`]), refused with the kind of the earliest check it fails, or
//! accepted and handed to the control loop, where it replaces the goal in
//! flight. A refused goal leaves the goal in flight as it was. Under a test
//! rig's lockstep, an accepted goal waits at the start gate until the rig lets
//! it start, and is handed to the control loop then.

use std::sync::Arc;

use control_core::robot_tree;
use control_core::serving::{hand_over, serve_goals};
use peppygen::exposed_actions::base_navigation::{
    back_up, drive_on_heading, navigate_to_pose, spin,
};
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;

use crate::admission::Admission;
use crate::control::{AcceptedGoal, Event};
use crate::lockstep::StartGate;

/// Expose the action `$action` as `$fn_name`: check each goal with the
/// admission's `$check`, and hand an accepted one to the control loop as
/// `AcceptedGoal::$variant`, once it passed the start gate of a test rig's
/// lockstep, when the node has one. Each handler returns once its handle
/// stops, or once the control loop has ended, and logs the loop's end. Written once here
/// because the four generated action modules carry distinct types with an
/// identical surface.
macro_rules! goal_runner {
    ($fn_name:ident, $action:ident, $check:ident, $variant:ident) => {
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            admission: Admission,
            events: mpsc::Sender<Event>,
            starts: Option<StartGate>,
        ) -> Result<()> {
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            serve_goals(
                // The admitted goal passes out of the decider, which the
                // generated handle calls once per goal.
                async move |accepted| {
                    handle
                        .handle_goal_next_request(|request| {
                            let admitted = admission.$check(&request.data).map_err(|refusal| {
                                robot_tree::TargetFailure::from(refusal)
                                    .for_member($action::FailureKind::parse)
                            });
                            Ok(accepted.decide(
                                admitted,
                                $action::GoalDecision::accept,
                                $action::GoalDecision::refuse,
                            ))
                        })
                        .await
                },
                async move |(request, admitted), ctx| {
                    if let Some(starts) = &starts {
                        starts.pass().await;
                    }
                    let goal = AcceptedGoal::$variant {
                        request,
                        ctx: Box::new(ctx),
                        admitted,
                    };
                    hand_over(
                        &events,
                        Event::Goal(Box::new(goal)),
                        concat!(stringify!($action), ": the control loop is not running"),
                    )
                    .await
                },
            )
            .await
        }
    };
}

goal_runner!(run_navigate_to_pose, navigate_to_pose, navigation, Navigate);
goal_runner!(run_spin, spin, spin, Spin);
goal_runner!(
    run_drive_on_heading,
    drive_on_heading,
    drive_on_heading,
    DriveOnHeading
);
goal_runner!(run_back_up, back_up, back_up, BackUp);
