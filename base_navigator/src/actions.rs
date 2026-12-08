//! base_navigation's six actions that move the base: each goal is checked in the contract's
//! order against what the navigator knows when it arrives
//! ([`Admission`]), refused with the kind of the earliest check it fails, or
//! accepted and handed to the control loop, where it replaces the goal in
//! flight. A refused goal leaves the goal in flight as it was. Under a test
//! rig's lockstep, an accepted goal waits at the start gate until the rig lets
//! it start, and is handed to the control loop then.

use std::sync::Arc;

use peppygen::exposed_actions::base_navigation::{
    back_up, drive_on_heading, follow_path, navigate_through_poses, navigate_to_pose, spin,
};
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;
use tracing::error;

use crate::admission::Admission;
use crate::control::{AcceptedGoal, Event};
use crate::lockstep::StartGate;

/// The next goal that `$handle`, the handle of the action `$action`, takes,
/// with what `$admission`'s `$check` admitted of it, or none once the handle
/// takes no more goals: a goal that the check refuses is refused with the kind
/// and the message of its refusal. Written once here because the seven
/// generated action modules carry distinct types with an identical surface.
macro_rules! next_admitted {
    ($handle:expr, $action:ident, $admission:expr, $check:ident) => {{
        // The admitted goal passes out of the decider, which the generated
        // handle calls once per goal.
        let admitted = std::sync::Mutex::new(None);
        let accepted = $handle
            .handle_goal_next_request(|request| {
                Ok(match $admission.$check(&request.data) {
                    Ok(goal) => {
                        *control_core::sync::lock_ignoring_poison(&admitted) = Some(goal);
                        $action::GoalDecision::accept()
                    }
                    Err(refusal) => {
                        let (kind, message) =
                            control_core::robot_tree::TargetFailure::from(refusal)
                                .for_member($action::FailureKind::parse);
                        $action::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        accepted.map(|ctx| {
            let goal = control_core::sync::lock_ignoring_poison(&admitted)
                .take()
                .expect("the decider keeps the goal it accepts");
            (ctx, goal)
        })
    }};
}

pub(crate) use next_admitted;

/// Expose the action `$action` as `$fn_name`: check each goal with the
/// admission's `$check`, and hand an accepted one to the control loop as
/// `AcceptedGoal::$variant`, once it passed the start gate of a test rig's
/// lockstep, when the node has one. Written once here because the six
/// generated action modules carry distinct types with an identical surface.
macro_rules! goal_runner {
    ($fn_name:ident, $action:ident, $check:ident, $variant:ident) => {
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            admission: Admission,
            events: mpsc::Sender<Event>,
            starts: Option<StartGate>,
        ) -> Result<()> {
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                let Some((ctx, (request, admitted))) =
                    next_admitted!(handle, $action, admission, $check)
                else {
                    return Ok(());
                };
                let goal = AcceptedGoal::$variant {
                    request,
                    ctx: Box::new(ctx),
                    admitted,
                };
                if let Some(starts) = &starts {
                    starts.pass().await;
                }
                if events.send(Event::Goal(Box::new(goal))).await.is_err() {
                    error!("{}: the control loop is not running", stringify!($action));
                    return Ok(());
                }
            }
        }
    };
}

goal_runner!(run_navigate_to_pose, navigate_to_pose, navigation, Navigate);
goal_runner!(
    run_navigate_through_poses,
    navigate_through_poses,
    through_poses,
    NavigateThroughPoses
);
goal_runner!(run_follow_path, follow_path, follow_path, FollowPath);
goal_runner!(run_spin, spin, spin, Spin);
goal_runner!(
    run_drive_on_heading,
    drive_on_heading,
    drive_on_heading,
    DriveOnHeading
);
goal_runner!(run_back_up, back_up, back_up, BackUp);
