//! A generated goal context, behind the traits through which the libraries
//! read its cancel and end it: the base's port implements base_control_core's
//! for base_motion's contexts (`base::port`), each arm handler
//! arm_control_core's for its action's context (`arms::actions`), and the
//! lift's handler arm_control_core's lift context for move_lift's
//! (`lift::action`).

use std::future::Future;

use arm_control_core::planner::GoalEnd;

/// A generated goal context, behind the libraries' context traits.
pub struct Generated<C>(pub C);

/// The end a generated goal context sends, as arm_control_core's context
/// traits give it: the error of the end, in words.
pub fn goal_end<'a>(end: impl Future<Output = peppygen::Result<()>> + Send + 'a) -> GoalEnd<'a> {
    Box::pin(async move { end.await.map_err(|e| e.to_string()) })
}
