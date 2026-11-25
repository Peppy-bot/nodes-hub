//! The actions and services a caller reaches the limbs through, as this node
//! exposes them over its generated types. Each handler gives
//! arm_control_core's admission ([`arm_control_core::actions`]) the fields of
//! its generated request, field for field, answers its decision, and hands an
//! admitted goal on with its generated context behind arm_control_core's
//! context trait ([`Generated`]); the stop asks the coordinator and answers
//! what it says.

pub mod arm;
pub mod gripper;
pub mod path;
pub mod postures;
pub mod stop;

use std::future::Future;

use arm_control_core::planner::GoalEnd;

/// A generated goal context, behind the trait through which
/// arm_control_core reads its cancel and ends it: each handler module
/// implements the trait of its action for its action's context.
pub struct Generated<C>(pub C);

/// The end a generated goal context sends, as arm_control_core's context
/// traits give it: the error of the end, in words.
fn goal_end<'a>(end: impl Future<Output = peppygen::Result<()>> + Send + 'a) -> GoalEnd<'a> {
    Box::pin(async move { end.await.map_err(|e| e.to_string()) })
}
