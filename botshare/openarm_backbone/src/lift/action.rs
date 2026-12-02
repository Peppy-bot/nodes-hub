//! The move_lift handler of lift_motion: it admits each goal
//! ([`admission::admit`]), answers a refusal in move_lift's failure kinds, and
//! hands an admitted goal to the coordination loop with its generated context
//! behind arm_control_core's lift context ([`LiftContext`]), which the run of
//! the lift's goals ends.

use std::sync::{Arc, Mutex};

use arm_control_core::failure::PathFailure;
use arm_control_core::lift::{LiftContext, LiftGoal};
use arm_control_core::planner::{GoalEnd, goal_end};
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::lift_motion::move_lift;
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;
use tracing::error;

use crate::clock;
use crate::generated::Generated;
use crate::lift::admission::{self, Admitted, LiftAdmission};

impl LiftContext for Generated<move_lift::GoalContext> {
    fn cancel_reason(&self) -> Option<String> {
        self.0
            .cancel_cause()
            .map(|cause| cause.reason().to_string())
    }

    fn complete(&self, final_position: f64, action_time_s: f64) -> GoalEnd<'_> {
        goal_end(self.0.complete(final_position, action_time_s))
    }

    fn complete_cancelled(
        &self,
        reason: String,
        final_position: f64,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(
            self.0
                .complete_cancelled(reason, final_position, action_time_s),
        )
    }

    fn fail(&self, failure: PathFailure) -> GoalEnd<'_> {
        let (kind, message) = failure.for_member(move_lift::FailureKind::parse);
        goal_end(self.0.fail(kind, message))
    }
}

/// Expose `move_lift`: admit each goal on `admission`, one goal at a time,
/// and hand it to the coordination loop on `goals` with the releases of every
/// hold and claim its admission took.
pub async fn run_move_lift(
    runner: Arc<NodeRunner>,
    admission: LiftAdmission,
    goals: mpsc::Sender<LiftGoal>,
) -> Result<()> {
    let mut handle = move_lift::ActionHandle::expose(&runner).await?;
    loop {
        let admitted = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|request| {
                Ok(
                    match admission::admit(&request.data, &admission, clock::now_ns()) {
                        Ok(goal) => {
                            *lock_ignoring_poison(&admitted) = Some(goal);
                            move_lift::GoalDecision::accept()
                        }
                        Err(refusal) => {
                            move_lift::GoalDecision::refuse(refusal.kind, refusal.message)
                        }
                    },
                )
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let Admitted { request, claims } = lock_ignoring_poison(&admitted)
            .take()
            .expect("the decider keeps the goal it accepts");
        let goal = LiftGoal {
            request,
            ctx: Box::new(Generated(ctx)),
            claims,
        };
        if goals.send(goal).await.is_err() {
            error!("move_lift: the coordination loop is not running");
            return Ok(());
        }
    }
}
