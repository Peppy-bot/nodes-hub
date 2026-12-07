//! The base's half of the node on a clock the test steps: what the base is,
//! its goals on the wheels, its leader on drive_link and the robot stop of
//! the base. base_control_core's own suite and botshare_backbone's prove the
//! base's control; these prove the node runs it on the platform.

use node_test_support::ANSWER_BUDGET;
use node_test_support::parameters::base::{
    LINEAR_ACCELERATION_M_S2, LINEAR_DECELERATION_M_S2, MAX_LINEAR_SPEED_M_S,
};
use peppygen::fixtures::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::fixtures::exposed_services::base_state::describe_base;

mod helpers;
use helpers::{
    DRIVE_SETTLE_TIMEOUT_S, MODEL, MOVE_POSITION_TOLERANCE_M, MOVE_SETTLE_TIMEOUT_S, Node,
    OUTLASTS_THE_TEST_S, Rig, drive_goal, drive_stops_within, limiter_steps, move_ahead_goal,
    steps_in, turning,
};

/// How far a speed the tests compare lies from the one they expect: the
/// rounding of the limiter's steps.
const SPEED_TOLERANCE_M_S: f64 = 1e-9;

/// The speed (m/s) the tests drive the base at.
const DRIVE_SPEED_M_S: f64 = 0.1;

/// How long (s) the base takes to reach [`DRIVE_SPEED_M_S`] from rest at its
/// acceleration limit.
const RAMP_S: f64 = DRIVE_SPEED_M_S / LINEAR_ACCELERATION_M_S2;

/// How far (m) ahead the tests move the base.
const MOVE_M: f64 = 0.1;

/// How long (s) a move_base of `distance_m` ahead takes by its plan, the
/// fastest move from rest to rest between the base's acceleration and
/// deceleration limits, below its fastest speed: up to the peak, sqrt(2 x
/// distance x up x down / (up + down)), and down from it, as
/// base_control_core plans it (move_control.rs:144-146).
fn move_plan_s(distance_m: f64) -> f64 {
    let (up, down) = (LINEAR_ACCELERATION_M_S2, LINEAR_DECELERATION_M_S2);
    let peak = (2.0 * distance_m * up * down / (up + down)).sqrt();
    peak / up + peak / down
}

// What the base is, answered ahead of the readiness gate: the platform's
// base, its limits as the parameters give them, and its outline on the
// floor, base_link's box.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_base_answers_the_platforms_base_before_the_robot_is_ready() {
    let (node, _pairings) = Node::boot().await;
    node.identify_as(MODEL).await;
    let base = describe_base::poll(&node.harness, ANSWER_BUDGET)
        .await
        .expect("describe_base answers before the robot is ready");
    assert_eq!(base.base_name, "base");
    assert_eq!(base.linear_limits.max_velocity, [MAX_LINEAR_SPEED_M_S, 0.0]);
    let outline: Vec<[f64; 3]> = base
        .footprint
        .points
        .iter()
        .map(|point| point.position)
        .collect();
    assert_eq!(
        outline,
        [
            [0.39, -0.29, 0.0],
            [0.39, 0.29, 0.0],
            [-0.39, 0.29, 0.0],
            [-0.39, -0.29, 0.0]
        ],
        "base_link's box, counterclockwise from its front right corner"
    );
    node.shutdown().await;
}

// A drive_base goal drives the wheels at its velocity, never faster, and
// completes once the base rests: by the time its ramp, its hold, the
// limiter's step that brings its command to 0 and its settle timeout take
// from its first command that turns the wheels (base_motion :28).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drive_base_drives_the_wheels_and_completes() {
    /// How long (s) the drive holds its velocity.
    const HOLD_S: f64 = 0.5;
    let mut rig = Rig::start(0.0).await;
    let goal = rig
        .node
        .send_drive(&drive_goal(DRIVE_SPEED_M_S, HOLD_S))
        .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    turning(&mut rig).await;
    let ends_within = limiter_steps(1) + steps_in(RAMP_S + HOLD_S + DRIVE_SETTLE_TIMEOUT_S);
    let outcome = rig.outcome_within(ends_within, &goal).await;
    assert!(
        matches!(outcome, drive_base::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    let at_the_speed = |world: &helpers::World, setpoint: &helpers::followers::Setpoint| {
        (world.forward_speed(setpoint) - DRIVE_SPEED_M_S).abs() < SPEED_TOLERANCE_M_S
    };
    rig.step_until(
        0,
        "a setpoint of the wheels at the drive's speed",
        |world| {
            world
                .wheels
                .taken()
                .iter()
                .any(|setpoint| at_the_speed(world, setpoint))
                .then_some(())
        },
    )
    .await;
    let speeds: Vec<f64> = rig
        .world
        .wheels
        .taken()
        .iter()
        .map(|setpoint| rig.world.forward_speed(setpoint))
        .collect();
    assert!(
        speeds
            .iter()
            .all(|speed| *speed <= DRIVE_SPEED_M_S + SPEED_TOLERANCE_M_S),
        "{speeds:?}"
    );
    rig.shutdown().await;
}

// A move_base goal moves the base to its target and completes there, by the
// time its plan, its settle timeout and the limiter's step that judges its
// settle take from its first command that turns the wheels, which follows
// its admission, where its plan starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_base_moves_the_base_to_its_target() {
    let mut rig = Rig::start(0.0).await;
    let goal = rig.node.send_move(&move_ahead_goal(MOVE_M)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    turning(&mut rig).await;
    let ends_within = limiter_steps(1) + steps_in(move_plan_s(MOVE_M) + MOVE_SETTLE_TIMEOUT_S);
    let outcome = rig.outcome_within(ends_within, &goal).await;
    let move_base::ResultOutcome::Completed(data) = outcome else {
        panic!("the move completes: {outcome:?}");
    };
    assert!(
        (data.final_pose.position[0] - MOVE_M).abs() <= MOVE_POSITION_TOLERANCE_M,
        "{:?}",
        data.final_pose
    );
    rig.shutdown().await;
}

// The leader of drive_link drives the base, the wheels alone reporting, and
// drive_states tells it the base follows it. Its setpoints reach the base's
// loop in real time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_leader_of_drive_link_drives_the_base() {
    let mut rig = Rig::boot(helpers::params(), 0.0).await;
    rig.world.lift.fall_silent();
    rig.world.left_arm.fall_silent();
    rig.world.right_arm.fall_silent();
    rig.world.left_gripper.fall_silent();
    rig.world.right_gripper.fall_silent();
    rig.step().await;
    rig.world.lead_the_base(Some(DRIVE_SPEED_M_S));
    turning(&mut rig).await;
    assert_eq!(rig.world.drive().follow_state, "following");
    rig.shutdown().await;
}

// A robot stop during a drive_base ends the drive cancelled for the stop and
// names the base, by the time the limiter's next step and the drive's settle
// timeout take from the stop's answer. The drive holds OUTLASTS_THE_TEST_S,
// through the waits at the host's pace for its start and for the stop's
// answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_a_drive_and_names_the_base() {
    let mut rig = Rig::start(0.0).await;
    let goal = rig
        .node
        .send_drive(&drive_goal(DRIVE_SPEED_M_S, OUTLASTS_THE_TEST_S))
        .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    turning(&mut rig).await;
    assert_eq!(rig.stop("the operator stops the robot").await, ["base"]);
    let reason = rig.cancelled_within(drive_stops_within(), &goal).await;
    assert!(reason.contains("the operator stops the robot"), "{reason}");
    rig.shutdown().await;
}

// A move_base goal whose position tolerance is finer than the drive's
// overshoot bound at the base's limits and floors, a step at the floor and the
// limiter's stop from it, is refused with `rejected`, naming the finest it
// takes (base_motion :13): on the rig's base 1 mm.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_base_finer_than_the_drives_overshoot_bound_is_rejected() {
    let rig = Rig::start(0.0).await;
    let goal = rig
        .node
        .send_move(&move_base::GoalRequestData {
            settle_position_tolerance_m: 0.0004,
            ..move_ahead_goal(MOVE_M)
        })
        .await;
    let refusal = goal.refusal.expect("a tolerance finer than the base takes");
    assert_eq!(refusal.kind, move_base::FailureKind::Rejected);
    assert_eq!(
        refusal.message,
        "settle_position_tolerance_m must be at least 0.001, the finest the base takes at its \
         linear_limits, min_forward_speed_m_s and min_backward_speed_m_s, got 0.0004"
    );
    rig.shutdown().await;
}
