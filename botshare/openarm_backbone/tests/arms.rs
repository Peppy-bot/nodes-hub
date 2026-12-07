//! The arms' half of the node on a clock the test steps, the lift at its
//! lowest: the arms' goals and postures run on the platform as
//! openarm_backbone runs them, limb_states and lift_states go out together,
//! one robot stop ends the moves of both loops, and an arm whose follower
//! falls silent is frozen at its stale limit. arm_control_core's suite and
//! openarm_backbone's prove the arms' control; these prove the node runs it
//! on the platform, on the node's clock.

use std::time::Duration;

use arm_control_core::liveness::stale_limit;
use node_test_support::parameters::arms::{CONTROL_RATE_HZ, FOLLOWER_STATE_RATE_HZ};
use node_test_support::within;
use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_actions::postures::move_to_ready;
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use robot_description::states;

mod helpers;
use helpers::{
    ARM_SETTLE_TOLERANCE_RAD, OUTLASTS_THE_TEST_S, Rig, STATES_S, check_the_left_arm, drive_goal,
    drive_stops_within, joints_at, left_arm_plan_s, left_arm_to_ready, start_left_arm_move,
    steps_in, steps_ns,
};

// A move_arm_joints goal moves the left arm from Home to Ready on the lift at
// its lowest, and completes there on the rig's clock: the loop's commands
// reach the target no sooner than the move's duration after the goal, the
// first of them on the first tick at or past the move's planned end, and
// the move completes on that tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_arm_moves_to_its_target_and_completes() {
    /// How long (s) the move takes at the least: the arm's limits can stretch
    /// it.
    const DURATION_S: f64 = 1.0;
    /// How near (rad) a command on the target stands to it in each joint.
    const ON_TARGET_RAD: f64 = 1e-9;
    let mut rig = Rig::start(0.0).await;
    let to_ready = left_arm_to_ready(DURATION_S);
    let from = rig.world.left_arm.stands().to_vec();
    let sent_ns = rig.world.now_ns();
    let moving = start_left_arm_move(&mut rig, &to_ready).await;
    // The loop plans the move on the tick before its first command, so the
    // first tick at or past its planned end lies the plan's steps less one
    // after that command.
    let planned_end_ns =
        moving.first_ns + steps_ns(steps_in(left_arm_plan_s(&from, &to_ready)) - 1);
    let steps = rig.world.steps_to(planned_end_ns);
    let outcome = rig.outcome_on_the_tick(steps, &moving.goal).await;
    let move_arm_joints::ResultOutcome::Completed(data) = outcome else {
        panic!("the arm move completes: {outcome:?}");
    };
    for (joint, (got, want)) in data
        .final_joint_positions
        .iter()
        .zip(to_ready.joint_positions)
        .enumerate()
    {
        assert!(
            (got - want).abs() <= ARM_SETTLE_TOLERANCE_RAD,
            "joint {joint}: {got} for {want}"
        );
    }
    let on_target_ns = rig
        .world
        .left_arm
        .taken()
        .iter()
        .find(|command| {
            command
                .positions
                .iter()
                .zip(to_ready.joint_positions)
                .all(|(got, want)| (got - want).abs() <= ON_TARGET_RAD)
        })
        .expect("a command on the target")
        .at_ns;
    assert_eq!(
        on_target_ns, planned_end_ns,
        "the first command on the target"
    );
    assert!(
        on_target_ns - sent_ns >= steps_ns(steps_in(DURATION_S)),
        "the commands reached the target {} ns after the goal",
        on_target_ns - sent_ns
    );
    rig.shutdown().await;
}

// move_to_ready moves both arms to Ready on the lift at its lowest. A posture
// ends once the coordination loop gives it the arms' grasp poses, on a tick
// the host picks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn move_to_ready_moves_both_arms_to_ready() {
    /// How long (s) the posture's moves take.
    const DURATION_S: f64 = 1.0;
    let mut rig = Rig::start(0.0).await;
    let goal = rig
        .node
        .send_to_ready(&move_to_ready::GoalRequestData {
            duration_s: DURATION_S,
        })
        .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let outcome = rig.outcome_at_the_hosts_pace(&goal).await;
    assert!(
        matches!(outcome, move_to_ready::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    for (arm, stood) in [
        ("left_arm", rig.world.left_arm.stands()),
        ("right_arm", rig.world.right_arm.stands()),
    ] {
        for (joint, (got, want)) in stood.iter().zip(joints_at(arm, states::READY)).enumerate() {
            assert!(
                (got - want).abs() <= ARM_SETTLE_TOLERANCE_RAD,
                "{arm} joint {joint}: {got} for {want}"
            );
        }
    }
    rig.shutdown().await;
}

// Each lift_states has the timestamp of a limb_states, and carries the lift's
// position where its follower stands. The node sends the limb_states of a
// time before its lift_states.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_lift_states_has_the_timestamp_of_a_limb_states() {
    let mut rig = Rig::start(0.0).await;
    let lift_state = rig
        .step_until(
            steps_in(STATES_S),
            "the node reports the lift once every part reports",
            |world| world.seen.lift_states.first().cloned(),
        )
        .await;
    assert_eq!(lift_state.joint_position, 0.0);
    let of_the_lift = rig
        .step_until(0, "a limb_states of the lift_states' timestamp", |world| {
            world
                .seen
                .limb_states
                .iter()
                .position(|snapshot| snapshot.timestamp == lift_state.timestamp)
        })
        .await;
    for snapshot in &rig.world.seen.limb_states[..of_the_lift] {
        assert!(
            snapshot.timestamp < lift_state.timestamp,
            "no limb_states at the lift's {:?}",
            lift_state.timestamp
        );
    }
    rig.shutdown().await;
}

// One robot stop during a move of an arm and a drive of the base ends both,
// cancelled for the stop, and names the arm and the base. The move and the
// drive run OUTLASTS_THE_TEST_S, through the wait at the host's pace for
// their starts and the one for the stop's answer; the stop's tick ends the
// arm's move.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_stop_ends_an_arm_move_and_a_drive_and_names_both() {
    let mut rig = Rig::start(0.0).await;
    let from = rig.world.left_arm.stands().to_vec();
    let arm = rig
        .node
        .send_arm(&left_arm_to_ready(OUTLASTS_THE_TEST_S))
        .await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    let drive = rig
        .node
        .send_drive(&drive_goal(0.1, OUTLASTS_THE_TEST_S))
        .await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    rig.pace_until("the arm's move and the drive run", |world| {
        world
            .left_arm
            .stands_off(&from)
            .and(world.wheels.stands_off(&[0.0; 2]))
    })
    .await;
    assert_eq!(rig.stop("the operator asked").await, ["base", "left_arm"]);
    assert_eq!(
        rig.cancelled_within(0, &arm).await,
        "stopped: the operator asked"
    );
    assert_eq!(
        rig.cancelled_within(drive_stops_within(), &drive).await,
        "stopped: the operator asked"
    );
    rig.shutdown().await;
}

// Under upstream_mode "pose", a pose_link leader's setpoint moves its arm's
// grasp point there on the lift at its lowest, and pose_states relays the
// grasp point back in the robot frame. Each pose setpoint reaches the arms'
// loop through the robot's tree in real time, and the leader streams
// through the wait at the host's pace for the arm to bring its grasp point
// there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_link_leader_moves_its_arms_grasp_point() {
    /// How far (m) above where it stands the leader asks the grasp point.
    const RAISED_M: f64 = 0.02;
    let mut rig = Rig::start_with(
        peppygen::Parameters {
            upstream_mode: "pose".to_string(),
            ..helpers::params()
        },
        0.0,
    )
    .await;
    let home = rig
        .step_until(steps_in(STATES_S), "the node reports the limbs", |world| {
            world.seen.limb_states.first().cloned()
        })
        .await;
    let left = &home.grasp_points[0];
    let target = [
        left.position[0],
        left.position[1],
        left.position[2] + RAISED_M,
    ];
    rig.left_grasp_point_reaches(target, left.orientation).await;
    for state in &rig.world.seen.left_pose_states {
        assert_eq!(state.frame, home.frame, "pose_states in the robot frame");
    }
    rig.shutdown().await;
}

// An arm whose follower falls silent is frozen once it went its stale limit
// without a state, on the rig's clock: the loop streams to it through the
// limit from its last state at the least, refuses a plan check of it once it
// holds it stale, sends it no setpoint from then until its follower reports
// again, and streams to it again then. The loop counts the limit from the
// tick that takes the arm's last state, and takes its state again, on the
// host's time, so the rig steps at the host's pace until the node refuses
// the check and until it reads a setpoint again. The node sends an arm's
// setpoints in order, so the first setpoint once the arm reports again shows
// every setpoint before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_arm_whose_follower_falls_silent_is_frozen_at_its_stale_limit() {
    let cycle_period = Duration::from_secs_f64(1.0 / f64::from(CONTROL_RATE_HZ));
    let limit = stale_limit(FOLLOWER_STATE_RATE_HZ, cycle_period).expect("the rig's stale limit");
    let limit_ns = i64::try_from(limit.as_nanos()).expect("a limit in nanoseconds");
    let mut rig = Rig::start(0.0).await;
    rig.world.left_arm.fall_silent();
    let last_state_ns = rig.world.left_arm.reported_last_ns();
    let error = within("a plan check of the stale arm refused", async {
        loop {
            if let Err(error) = check_the_left_arm(&mut rig).await {
                return error;
            }
        }
    })
    .await;
    let refusal = check_arm_move::Failure::of(&error)
        .unwrap_or_else(|| panic!("an error reply of check_arm_move, not {error}"));
    assert_eq!(
        (refusal.kind, refusal.message.as_str()),
        (
            check_arm_move::FailureKind::ResourceUnavailable,
            "no fresh follower state to anchor the move from"
        )
    );
    let refused_ns = rig.world.now_ns();
    rig.world.left_arm.report();
    rig.pace_until(
        "a setpoint once the arm's follower reports again",
        |world| world.left_arm.streamed_to().then_some(()),
    )
    .await;
    let streamed_ns = rig
        .world
        .left_arm
        .taken()
        .iter()
        .map(|setpoint| setpoint.at_ns)
        .filter(|at_ns| *at_ns <= refused_ns)
        .max()
        .expect("a setpoint of the arm");
    assert!(
        streamed_ns - last_state_ns >= limit_ns,
        "the loop streamed to the arm for {} ns after its last state, inside its limit",
        streamed_ns - last_state_ns
    );
    assert!(
        streamed_ns < refused_ns,
        "a setpoint stamped {streamed_ns} ns, on the tick of the refusal"
    );
    rig.shutdown().await;
}
