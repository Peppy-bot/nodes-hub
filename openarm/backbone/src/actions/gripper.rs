//! The `move_gripper` handler the backbone exposes, over arm_control_core's
//! gripper move admission ([`arm_control_core::actions::gripper`]): it gives
//! the admission its generated request's fields, answers the admission's
//! refusal in its member's failure kinds, and hands an admitted goal to the
//! coordinator with its generated context, which the coordinator ends.

use peppygen::exposed_actions::limb_motion::move_gripper;

use crate::generated::Generated;

arm_control_core::gripper_move_handler! {
    context: Generated,
    move_gripper: move_gripper,
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, Instant};

    use arm_control_core::failure::stale_failure;
    use arm_control_core::gripper_move::{
        CommandedOpening, EffortCap, GripperGoal, GripperReply, MeasuredOpening,
        service_gripper_move,
    };
    use arm_control_core::liveness::Readiness;
    use arm_control_core::planner::{Admitted, StepBack};
    use control_core::move_slot::MoveSlot;
    use peppygen::fixtures::exposed_actions::limb_motion::move_gripper as fixture;
    use peppygen::fixtures::harness::{Config, Harness};
    use tokio::sync::mpsc;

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
        claim: Admitted,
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
        let move_slot = MoveSlot::default();
        let claim = Admitted::claim(&move_slot).expect("a new slot is free");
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
            StepBack::default(),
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

        let claim = Admitted::claim(&move_slot).expect("the handler admits the next goal");
        let (_next_goal, goal) = send_left_gripper_goal(&harness, &mut accepted, claim).await;
        queue.try_send(goal).expect("queue the goal");
        service_gripper_move(
            &mut mv,
            &mut goals,
            &move_slot,
            CommandedOpening::idle(1.0),
            FULLY_OPEN,
            Readiness::Fresh,
            StepBack::default(),
            start + Duration::from_millis(10),
        )
        .await;
        assert!(mv.is_some(), "the next goal's move starts");
        drop(mv);
        assert!(!move_slot.is_claimed(), "the move releases the claim");
        harness.shutdown().await.expect("shut the harness down");
    }
}
