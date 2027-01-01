//! A real goal context in the gripper queue.
use crate::test_support::params;
use arm_control_core::actions::gripper::GripperGoal;
use arm_control_core::failure::stale_failure;
use arm_control_core::fixtures::{
    CommandedOpening, MeasuredOpening, gripper_goal, service_gripper_move,
};
use arm_control_core::fleet::FleetHold;
use arm_control_core::goal_queue::goal_queue;
use arm_control_core::liveness::Admission;
use control_core::halt::{FeedEvent, HaltReading};
use control_core::move_slot::{MoveSlot, SlotRelease};
use peppygen::exposed_actions::limb_motion::move_gripper;
use peppygen::fixtures::exposed_actions::limb_motion::move_gripper as fixture;
use peppygen::fixtures::harness::{Config, Harness};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
const MOVE_TARGET: f64 = 0.5;
const MOVE_TIMEOUT: Duration = Duration::from_secs(2);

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
        max_effort: None,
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
    let goal = gripper_goal(MOVE_TARGET, MOVE_TIMEOUT, crate::goals::Context(ctx), claim);
    (handle, goal)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_queued_goal_failed_on_a_stale_follower_frees_the_arm_for_the_next_goal() {
    let (harness, mut accepted) = accepting_gripper_goals().await;
    let move_slot = MoveSlot::default();
    let claim = move_slot.claim().expect("free gripper");
    let (queue, mut goals) = goal_queue(1);
    let mut mv = None;
    let start = Instant::now();
    let (fleet, _changes) = FleetHold::new();
    fleet.send(fleet.gate().follow(FeedEvent::Listing(HaltReading {
        revision: 1,
        halted_by: None,
    })));

    let (stale_goal, goal) = send_left_gripper_goal(&harness, &mut accepted, claim).await;
    queue.try_send(goal).expect("queue the goal");
    service_gripper_move(
        &mut mv,
        &mut goals,
        &move_slot,
        CommandedOpening::idle(1.0),
        MeasuredOpening {
            frac: 1.0,
            fresh: true,
        },
        Admission::Stale,
        &fleet.reader(),
        start,
    )
    .await;
    let stale = stale_failure();
    match stale_goal
        .get_result(GOAL_TIMEOUT)
        .await
        .expect("the goal ends")
        .outcome
    {
        fixture::ResultOutcome::Failed(failure) => assert_eq!(
            failure,
            fixture::Failure::new(crate::failure::member_kind(stale.kind), stale.message)
        ),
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
        MeasuredOpening {
            frac: 1.0,
            fresh: true,
        },
        Admission::Live,
        &fleet.reader(),
        start + Duration::from_millis(10),
    )
    .await;
    assert!(mv.is_some(), "the next goal's move starts");
    drop(mv);
    assert!(!move_slot.is_claimed(), "the move releases the claim");
    harness.shutdown().await.expect("shut the harness down");
}
