//! The `move_gripper` handler the backbone exposes, over arm_control_core's
//! gripper move admission ([`arm_control_core::actions::gripper`]): it gives
//! the admission its generated request's fields, answers the admission's
//! refusal in its member's failure kinds, and hands an admitted goal to the
//! coordinator with its generated context, which the coordinator ends
//! ([`MoveGripperContext`]).

use std::sync::{Arc, Mutex};

use arm_control_core::actions::gripper::{
    GripperGoalFields, GripperGoalRequest, gripper_goal_request,
};
use arm_control_core::actions::{GRIPPER_WORDS, admit_limb};
use arm_control_core::failure::{Failure, FailureKind};
use arm_control_core::gripper_move::{EffortCap, GripperGoal, GripperReply, MoveGripperContext};
use arm_control_core::liveness::SharedReadiness;
use arm_control_core::planner::GoalEnd;
use arm_control_core::robot::ARMS;
use arm_control_core::streams::LeaderActivity;
use control_core::move_slot::MoveSlot;
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::limb_motion::move_gripper;
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use tokio::sync::mpsc;
use tracing::error;

use crate::actions::goal_end;
use crate::generated::Generated;

/// The fields of a `move_gripper` goal, as the admission takes them.
fn gripper_goal_fields(d: &move_gripper::GoalRequestData) -> GripperGoalFields<'_> {
    GripperGoalFields {
        gripper_name: &d.gripper_name,
        opening: d.opening,
        max_effort: d.max_effort,
        settle_timeout_s: d.settle_timeout_s,
    }
}

impl MoveGripperContext for Generated<move_gripper::GoalContext> {
    fn cancel_reason(&self) -> Option<String> {
        self.0
            .cancel_cause()
            .map(|cause| cause.reason().to_string())
    }

    fn complete(&self, settled: bool, final_opening: f64, action_time_s: f64) -> GoalEnd<'_> {
        goal_end(self.0.complete(settled, final_opening, action_time_s))
    }

    fn complete_cancelled(
        &self,
        reason: String,
        settled: bool,
        final_opening: f64,
        action_time_s: f64,
    ) -> GoalEnd<'_> {
        goal_end(
            self.0
                .complete_cancelled(reason, settled, final_opening, action_time_s),
        )
    }

    fn fail(&self, failure: Failure) -> GoalEnd<'_> {
        let (kind, message) = failure.for_member(move_gripper::FailureKind::parse);
        goal_end(self.0.fail(kind, message))
    }
}

/// Expose `move_gripper`: validate + claim, then hand the goal to the
/// coordinator with the release of its claim. The coordinator releases the
/// move slot when the move ends.
pub async fn run_move_gripper(
    runner: Arc<NodeRunner>,
    goal_txs: PerArm<mpsc::Sender<GripperGoal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    readiness: PerArm<SharedReadiness, ARMS>,
    activity: PerArm<LeaderActivity, ARMS>,
) -> Result<()> {
    let mut handle = move_gripper::ActionHandle::expose(&runner).await?;
    loop {
        let accepted_goal = Mutex::new(None);
        let accepted = handle
            .handle_goal_next_request(|req| {
                let admitted = gripper_goal_request(&gripper_goal_fields(&req.data))
                    .map_err(|reason| Failure::new(FailureKind::Rejected, reason))
                    .and_then(|request| {
                        let arm = request.arm;
                        let move_slot = admit_limb(
                            &readiness[arm],
                            &activity[arm],
                            &move_slots[arm],
                            &GRIPPER_WORDS,
                        )?;
                        Ok((request, move_slot))
                    });
                Ok(match admitted {
                    Ok(goal) => {
                        *lock_ignoring_poison(&accepted_goal) = Some(goal);
                        move_gripper::GoalDecision::accept()
                    }
                    Err(f) => {
                        let (kind, message) = f.for_member(move_gripper::FailureKind::parse);
                        move_gripper::GoalDecision::refuse(kind, message)
                    }
                })
            })
            .await?;
        let Some(ctx) = accepted else { return Ok(()) };
        let (
            GripperGoalRequest {
                arm,
                opening,
                max_effort,
                settle_timeout,
            },
            move_slot,
        ) = lock_ignoring_poison(&accepted_goal)
            .take()
            .expect("the decider keeps the goal it accepts");
        let goal = GripperGoal {
            opening,
            effort: EffortCap::Named(max_effort),
            settle_timeout,
            travel_timeout: None,
            reply: GripperReply::MoveGripper(Box::new(Generated(ctx))),
            move_slot,
        };
        if goal_txs[arm].send(goal).await.is_err() {
            error!("move_gripper: coordinator channel closed");
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, Instant};

    use arm_control_core::failure::stale_failure;
    use arm_control_core::gripper_move::{CommandedOpening, MeasuredOpening, service_gripper_move};
    use arm_control_core::liveness::Readiness;
    use arm_control_core::test_support::claimed_move_slot;
    use control_core::move_slot::SlotRelease;
    use peppygen::fixtures::exposed_actions::limb_motion::move_gripper as fixture;
    use peppygen::fixtures::harness::{Config, Harness};

    use crate::test_support::params;

    /// The target of the goals below: a half close from fully open.
    const MOVE_TARGET: f64 = 0.5;
    /// The settle timeout of the goals below.
    const MOVE_TIMEOUT: Duration = Duration::from_secs(2);

    /// A gripper measured fully open, delivered this tick.
    const FULLY_OPEN: MeasuredOpening = MeasuredOpening {
        frac: 1.0,
        fresh: true,
    };

    // A queued goal the coordinator ends unstarted. The goals are real: a
    // harness node exposes `move_gripper` and accepts every goal.

    /// How long the test waits on the harness for a goal or its result.
    const GOAL_TIMEOUT: Duration = Duration::from_secs(30);

    /// A harness whose node accepts every `move_gripper` goal, and the
    /// contexts of the goals it accepted.
    async fn accepting_gripper_goals() -> (Harness, mpsc::Receiver<move_gripper::GoalContext>) {
        let (contexts, accepted) = mpsc::channel(1);
        let (harness, _mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                collision_ctrl_vacant: true,
                perception_geometry_vacant: true,
                ..Default::default()
            },
            move |_parameters, runner| async move {
                let mut action = move_gripper::ActionHandle::expose(&runner).await?;
                while let Some(ctx) = action
                    .handle_goal_next_request(|_| Ok(move_gripper::GoalDecision::accept()))
                    .await?
                {
                    if contexts.send(ctx).await.is_err() {
                        break;
                    }
                }
                Ok(())
            },
        )
        .await
        .expect("start the harness");
        (harness, accepted)
    }

    /// Send a goal for the left gripper to [`MOVE_TARGET`], and give its
    /// handle and the goal the node accepted.
    async fn send_left_gripper_goal(
        harness: &Harness,
        accepted: &mut mpsc::Receiver<move_gripper::GoalContext>,
        claim: SlotRelease,
    ) -> (fixture::GoalHandle, GripperGoal) {
        let request = move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: MOVE_TARGET,
            max_effort: 0.0,
            settle_timeout_s: MOVE_TIMEOUT.as_secs_f64(),
        };
        let handle = fixture::send_goal(
            harness,
            &request,
            peppygen::DEFAULT_FEEDBACK_BOUND,
            GOAL_TIMEOUT,
        )
        .await
        .expect("send the goal");
        let ctx = accepted.recv().await.expect("the node accepts the goal");
        let goal = GripperGoal {
            opening: MOVE_TARGET,
            effort: EffortCap::Named(None),
            settle_timeout: MOVE_TIMEOUT,
            travel_timeout: None,
            reply: GripperReply::MoveGripper(Box::new(Generated(ctx))),
            move_slot: claim,
        };
        (handle, goal)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_queued_goal_failed_on_a_stale_follower_frees_the_arm_for_the_next_goal() {
        let (harness, mut accepted) = accepting_gripper_goals().await;
        let (move_slot, claim) = claimed_move_slot();
        let (queue, mut goals) = mpsc::channel(1);
        let mut mv = None;
        let start = Instant::now();

        let (stale_goal, goal) = send_left_gripper_goal(&harness, &mut accepted, claim).await;
        queue.try_send(goal).expect("queue the goal");
        service_gripper_move(
            &mut mv,
            &mut goals,
            &move_slot,
            CommandedOpening::idle(1.0),
            FULLY_OPEN,
            Readiness::Stale,
            start,
        )
        .await;
        let (stale_kind, stale_message) =
            stale_failure().for_member(move_gripper::FailureKind::parse);
        match stale_goal
            .get_result(GOAL_TIMEOUT)
            .await
            .expect("the goal ends")
            .outcome
        {
            fixture::ResultOutcome::Failed(failure) => {
                assert_eq!(failure, fixture::Failure::new(stale_kind, stale_message))
            }
            other => panic!("a goal on a stale follower fails: {other:?}"),
        }
        assert!(mv.is_none(), "no move starts");
        assert!(
            !move_slot.is_claimed(),
            "the failure releases the claim of its admission"
        );

        let claim = move_slot.claim().expect("the handler admits the next goal");
        let (_next_goal, goal) = send_left_gripper_goal(&harness, &mut accepted, claim).await;
        queue.try_send(goal).expect("queue the goal");
        service_gripper_move(
            &mut mv,
            &mut goals,
            &move_slot,
            CommandedOpening::idle(1.0),
            FULLY_OPEN,
            Readiness::Fresh,
            start + Duration::from_millis(10),
        )
        .await;
        assert!(mv.is_some(), "the next goal's move starts");
        drop(mv);
        assert!(!move_slot.is_claimed(), "the move releases the claim");
        harness.shutdown().await.expect("shut the harness down");
    }
}
