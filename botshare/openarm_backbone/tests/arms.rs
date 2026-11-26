//! The arms' half of the node on the wall clock, the lift at its lowest:
//! the arms' goals and postures run on the platform as openarm_backbone runs
//! them, limb_states and lift_states go out together, and one robot stop ends
//! the moves of both loops. arm_control_core's suite and openarm_backbone's
//! prove the arms' control; these prove the node runs it on the platform.

use peppygen::fixtures::exposed_actions::base_motion::drive_base;
use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_actions::postures::move_to_ready;
use robot_description::states;

mod helpers;
use helpers::{ANSWER_BUDGET, Rig, drive_goal, posture};

/// How far (rad) a settled arm joint stands from its target.
const SETTLE_TOLERANCE_RAD: f64 = 0.05;
/// How long (s) an arm move may take to settle past its planned end.
const SETTLE_TIMEOUT_S: f64 = 5.0;
/// A goal of no contact check.
const NO_CONTACT_CHECK_M: f64 = 0.0;

/// The joints of the arm `arm_name` at the posture `state`.
fn joints_at(arm_name: &str, state: &str) -> [f64; 7] {
    posture(arm_name, state)
        .try_into()
        .expect("seven joints an arm")
}

/// A move_arm_joints goal of the arm `arm_name` to `target` over
/// `duration_s`.
fn arm_goal(arm_name: &str, target: [f64; 7], duration_s: f64) -> move_arm_joints::GoalRequestData {
    move_arm_joints::GoalRequestData {
        arm_name: arm_name.to_string(),
        joint_positions: target,
        duration_s,
        settle_tolerances_rad: [SETTLE_TOLERANCE_RAD; 7],
        settle_timeout_s: SETTLE_TIMEOUT_S,
        contact_gap_m: NO_CONTACT_CHECK_M,
    }
}

async fn send_arm_goal(
    rig: &Rig,
    goal: &move_arm_joints::GoalRequestData,
) -> move_arm_joints::GoalHandle {
    move_arm_joints::send_goal(
        &rig.harness,
        goal,
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers")
}

/// Send `goal`, which the node admits: the rig waited for the arm's first
/// setpoint, which the coordination loop streams once its follower reports
/// fresh.
async fn admitted_arm_goal(
    rig: &Rig,
    goal: &move_arm_joints::GoalRequestData,
) -> move_arm_joints::GoalHandle {
    let handle = send_arm_goal(rig, goal).await;
    assert!(handle.refusal.is_none(), "{:?}", handle.refusal);
    handle
}

// A move_arm_joints goal moves the left arm from Home to Ready on the lift at
// its lowest, and completes there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_arm_moves_to_its_target_and_completes() {
    let (rig, _wheels, parts) = Rig::start().await;
    parts.left_arm.took(1).await;
    let ready = joints_at("left_arm", states::READY);
    let goal = admitted_arm_goal(&rig, &arm_goal("left_arm", ready, 1.0)).await;
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_arm_joints::ResultOutcome::Completed(data) = result.outcome else {
        panic!("the arm move completes: {:?}", result.outcome);
    };
    for (joint, (got, want)) in data.final_joint_positions.iter().zip(ready).enumerate() {
        assert!(
            (got - want).abs() <= SETTLE_TOLERANCE_RAD,
            "joint {joint}: {got} for {want}"
        );
    }
    rig.shutdown().await;
}

// move_to_ready moves both arms to Ready on the lift at its lowest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn move_to_ready_moves_both_arms_to_ready() {
    let (rig, _wheels, parts) = Rig::start().await;
    parts.left_arm.took(1).await;
    parts.right_arm.took(1).await;
    let goal = move_to_ready::send_goal(
        &rig.harness,
        &move_to_ready::GoalRequestData { duration_s: 1.0 },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_to_ready answers");
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_to_ready::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
    for (arm, follower) in [
        ("left_arm", &parts.left_arm),
        ("right_arm", &parts.right_arm),
    ] {
        let stood = follower.positions.borrow().clone();
        for (joint, (got, want)) in stood.iter().zip(joints_at(arm, states::READY)).enumerate() {
            assert!(
                (got - want).abs() <= SETTLE_TOLERANCE_RAD,
                "{arm} joint {joint}: {got} for {want}"
            );
        }
    }
    rig.shutdown().await;
}

// Each lift_states has the timestamp of a limb_states, and carries the lift's
// position where its follower stands.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_lift_states_has_the_timestamp_of_a_limb_states() {
    let (mut rig, _wheels, _parts) = Rig::start().await;
    let lift_state = tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.lift_state_lift_states.next(),
    )
    .await
    .expect("the node reports the lift once every part reports")
    .expect("lift_states receive")
    .expect("lift_states open");
    assert_eq!(lift_state.joint_position, 0.0);
    let limb_states = &mut rig.harness.emitted.limb_state_limb_states;
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let snapshot = limb_states
                .next()
                .await
                .expect("limb_states receive")
                .expect("limb_states open");
            if snapshot.timestamp == lift_state.timestamp {
                return;
            }
            assert!(
                snapshot.timestamp < lift_state.timestamp,
                "no limb_states at the lift's {:?}",
                lift_state.timestamp
            );
        }
    })
    .await
    .expect("a limb_states of the lift_states' timestamp");
    rig.shutdown().await;
}

// One robot stop during a move of an arm and a drive of the base ends both,
// cancelled for the stop, and names the arm and the base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_stop_ends_an_arm_move_and_a_drive_and_names_both() {
    let (mut rig, wheels, parts) = Rig::start().await;
    tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.base_state_base_states.next(),
    )
    .await
    .expect("the node reports the base")
    .expect("base_states receive")
    .expect("base_states open");
    parts.left_arm.took(1).await;
    let ready = joints_at("left_arm", states::READY);
    let arm = admitted_arm_goal(&rig, &arm_goal("left_arm", ready, 30.0)).await;
    let drive = rig.send_drive(&drive_goal(0.1, 30.0)).await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    wheels.turning().await;
    let moved = parts.left_arm.received().len();
    parts.left_arm.took(moved + 1).await;
    assert_eq!(rig.stop("the operator asked").await, ["base", "left_arm"]);
    match arm
        .get_result(ANSWER_BUDGET)
        .await
        .expect("a result")
        .outcome
    {
        move_arm_joints::ResultOutcome::Cancelled { reason, .. } => {
            assert_eq!(reason, "stopped: the operator asked");
        }
        other => panic!("the arm move ends cancelled: {other:?}"),
    }
    match drive
        .get_result(ANSWER_BUDGET)
        .await
        .expect("a result")
        .outcome
    {
        drive_base::ResultOutcome::Cancelled { reason, .. } => {
            assert_eq!(reason, "stopped: the operator asked");
        }
        other => panic!("the drive ends cancelled: {other:?}"),
    }
    rig.shutdown().await;
}

// Under upstream_mode "pose", a pose_link leader's setpoint moves its arm's
// grasp point there on the lift at its lowest, and pose_states relays the
// grasp point back in the robot frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_link_leader_moves_its_arms_grasp_point() {
    let (mut rig, _wheels, parts) = Rig::start_with(
        peppygen::Parameters {
            upstream_mode: "pose".to_string(),
            ..helpers::params()
        },
        0.0,
    )
    .await;
    let home = tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.limb_state_limb_states.next(),
    )
    .await
    .expect("the node reports the limbs")
    .expect("limb_states receive")
    .expect("limb_states open");
    let left = &home.grasp_points[0];
    let target = [left.position[0], left.position[1], left.position[2] + 0.02];
    let helpers::Leaders {
        left_arm_pose: mut leader,
        ..
    } = parts.leaders;
    let setpoint = peppygen::paired_topics::leader_left_arm_pose::pose_setpoints::Message {
        frame: None,
        timestamp: None,
        position: target,
        orientation: left.orientation,
    };
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            leader
                .pose_setpoints
                .publish(&setpoint)
                .await
                .expect("the leader publishes");
            let state = leader
                .pose_states
                .next()
                .await
                .expect("pose_states receive")
                .expect("pose_states open");
            assert_eq!(state.frame, home.frame, "pose_states in the robot frame");
            let off: f64 = state
                .position
                .iter()
                .zip(target)
                .map(|(got, want)| (got - want).powi(2))
                .sum::<f64>()
                .sqrt();
            if off < 0.001 {
                return;
            }
        }
    })
    .await
    .expect("the arm's grasp point reaches the leader's pose");
    rig.shutdown().await;
}
