//! The base's half of the node on the wall clock: what the base is, its goals
//! on the wheels, its leader on drive_link and the robot stop of the base.
//! base_control_core's own suite and botshare_backbone's prove the base's
//! control; these prove the node runs it on the platform.

use std::time::{Duration, SystemTime};

use peppygen::fixtures::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::fixtures::exposed_services::base_state::describe_base;
use peppygen::mock::pairings::leader_base;

mod helpers;
use helpers::{
    ANSWER_BUDGET, MAX_LINEAR_SPEED_M_S, MODEL, Rig, Wheels, drive_goal, forward_speed,
    move_ahead_goal,
};

/// How far a speed the tests compare lies from the one they expect: the
/// rounding of the limiter's steps.
const SPEED_TOLERANCE_M_S: f64 = 1e-9;

/// The node's first base_states once the wheels report: the base's
/// odometry, which places every goal of base_motion.
async fn first_base_state(rig: &mut Rig) {
    tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.base_state_base_states.next(),
    )
    .await
    .expect("the node reports the base once the wheels do")
    .expect("base_states receive")
    .expect("base_states open");
}

/// The node driving the platform, its wheels reporting and its odometry
/// reported, its other parts each standing where the rig starts it.
async fn started() -> (Rig, Wheels) {
    let (mut rig, wheels, _parts) = Rig::start().await;
    first_base_state(&mut rig).await;
    (rig, wheels)
}

// What the base is, answered ahead of the readiness gate: the platform's
// base, its limits as the parameters give them, and its outline on the
// floor, base_link's box.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_base_answers_the_platforms_base_before_the_robot_is_ready() {
    let (rig, _pairings) = Rig::boot_unnamed().await;
    rig.identify_as(MODEL).await;
    let base = describe_base::poll(&rig.harness, ANSWER_BUDGET)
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
    rig.shutdown().await;
}

// A drive_base goal drives the wheels at its velocity, never faster, and
// completes once the base rests.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drive_base_drives_the_wheels_and_completes() {
    let (rig, wheels) = started().await;
    let goal = rig.send_drive(&drive_goal(0.1, 0.5)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, drive_base::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
    let speeds: Vec<f64> = wheels.setpoints().iter().map(forward_speed).collect();
    assert!(
        speeds
            .iter()
            .any(|speed| (speed - 0.1).abs() < SPEED_TOLERANCE_M_S),
        "{speeds:?}"
    );
    assert!(
        speeds
            .iter()
            .all(|speed| *speed <= 0.1 + SPEED_TOLERANCE_M_S),
        "{speeds:?}"
    );
    rig.shutdown().await;
}

// A move_base goal moves the base to its target and completes there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_base_moves_the_base_to_its_target() {
    let (rig, _wheels) = started().await;
    let goal = rig.send_move(&move_ahead_goal(0.1)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_base::ResultOutcome::Completed(data) = result.outcome else {
        panic!("the move completes: {:?}", result.outcome);
    };
    assert!(
        (data.final_pose.position[0] - 0.1).abs() <= 0.02,
        "{:?}",
        data.final_pose
    );
    rig.shutdown().await;
}

/// The leader's setpoints of `linear_x` (m/s) ahead, published every 50 ms,
/// well inside drive_link's 0.5 s, until the task is aborted.
fn lead(
    leader: leader_base::drive_setpoints::Publisher,
    linear_x: f64,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(50));
        loop {
            ticker.tick().await;
            let setpoint = leader_base::drive_setpoints::Message {
                frame: None,
                timestamp: Some(SystemTime::now()),
                linear_velocity: [linear_x, 0.0, 0.0],
                angular_velocity: [0.0; 3],
            };
            if leader.publish(&setpoint).await.is_err() {
                return;
            }
        }
    })
}

// The leader of drive_link drives the base, and drive_states tells it the
// base follows it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_leader_of_drive_link_drives_the_base() {
    let (mut rig, pairings) = Rig::boot_unnamed().await;
    rig.identify_as(MODEL).await;
    rig.ready.store(true, std::sync::atomic::Ordering::SeqCst);
    let wheels = Wheels::spawn(pairings.base);
    first_base_state(&mut rig).await;
    let leader_base::Mock {
        drive_setpoints,
        mut drive_states,
        ..
    } = pairings.leader_base;
    let leading = lead(drive_setpoints, 0.1);
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = drive_states
                .next()
                .await
                .expect("drive_states receive")
                .expect("drive_states open");
            if state.follow_state == "following" {
                return;
            }
        }
    })
    .await
    .expect("the base follows its leader");
    wheels.turning().await;
    leading.abort();
    rig.shutdown().await;
}

// A robot stop during a drive_base ends the drive cancelled for the stop and
// names the base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_a_drive_and_names_the_base() {
    let (rig, wheels) = started().await;
    let goal = rig.send_drive(&drive_goal(0.1, 30.0)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    wheels.turning().await;
    assert_eq!(rig.stop("the operator stops the robot").await, ["base"]);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let drive_base::ResultOutcome::Cancelled { reason, .. } = result.outcome else {
        panic!("the stop cancels the drive: {:?}", result.outcome);
    };
    assert!(reason.contains("the operator stops the robot"), "{reason}");
    rig.shutdown().await;
}

// A move_base goal whose position tolerance is finer than the drive's
// overshoot bound at the base's limits and floors, a step at the floor and the
// limiter's stop from it, is refused with `rejected`, naming the finest it
// takes (base_motion :13): on the rig's base 1 mm.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_base_finer_than_the_drives_overshoot_bound_is_rejected() {
    let (rig, _wheels) = started().await;
    let goal = rig
        .send_move(&move_base::GoalRequestData {
            settle_position_tolerance_m: 0.0004,
            ..move_ahead_goal(0.1)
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
