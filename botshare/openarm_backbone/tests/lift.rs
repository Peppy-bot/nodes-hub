//! The lift on the wall clock: what describe_lift answers, move_lift's
//! refusals in lift_motion's order, alone and two at once, a move that
//! completes with lift_states, limb_states and the lift's transform at one
//! time, the stops of a move before and once the lift moved, a move sent on
//! the result of the last, the refusals between the lift's goals and the
//! arms', the check before the lift moves and the guard while it moves, the
//! arms on a lift whose sensing falls silent, the silence of a lift whose
//! last state is stamped ahead of the clock, a grasp point a leader holds
//! while the lift runs, and the governor at both ends of the lift.

use peppygen::exposed_actions::lift_motion::move_lift::GoalRequestData;
use peppygen::fixtures::exposed_actions::base_motion::drive_base;
use peppygen::fixtures::exposed_actions::lift_motion::move_lift;
use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_services::lift_state::describe_lift;
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use robot_description::states;

mod helpers;
use helpers::{ANSWER_BUDGET, MODEL, Parts, Rig, drive_goal, lead_the_base, posture};

/// The platform's lift's limits (m) and its fastest (m/s).
const UPPER_M: f64 = 0.35;
const MAX_VELOCITY_M_S: f64 = 0.018;
/// The period of the loop that runs the arms and the lift (s).
const CONTROL_PERIOD_S: f64 = 1.0 / helpers::CONTROL_RATE_HZ as f64;

/// move_lift's refusals while the lift's position sensing and the base's
/// motion sensing are silent, and while the base moves.
const LIFT_SILENT: &str = "the lift's position sensing is silent: retry once lift_states reports";
const BASE_SILENT: &str = "the base's motion sensing is silent: retry once base_states reports";
const BASE_MOVES: &str = "the base moves: wait until base_states reports it standing";
/// The refusal of a goal of an arm, and of a plan check, while a goal of
/// lift_motion runs.
const LIFT_GOAL_RUNS: &str =
    "a goal of lift_motion runs on the lift: wait for it to end, then retry";

/// C4's goal: to 0.200 m as fast as the lift moves, settled within 1 mm,
/// lift_motion's margin, by the move's own time past its planned end.
fn c4_goal() -> GoalRequestData {
    GoalRequestData {
        joint_position: 0.200,
        duration_s: 0.0,
        settle_tolerance_m: 0.001,
        settle_timeout_s: 11.1,
    }
}

async fn send_lift(rig: &Rig, goal: &GoalRequestData) -> move_lift::GoalHandle {
    move_lift::send_goal(
        &rig.harness,
        goal,
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_lift answers")
}

/// The refusal of `goal`, which the node refuses.
async fn refusal_of(rig: &Rig, goal: &GoalRequestData) -> move_lift::Failure {
    send_lift(rig, goal)
        .await
        .refusal
        .expect("the node refuses the goal")
}

/// Send `goal` until the node refuses it with a refusal that `changed`
/// tells from the one before, once what the scenario changed reaches the
/// node, and give that refusal. The node admits none of them.
async fn refusal_once(
    rig: &Rig,
    goal: &GoalRequestData,
    changed: impl Fn(&move_lift::Failure) -> bool,
) -> move_lift::Failure {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let refusal = refusal_of(rig, goal).await;
            if changed(&refusal) {
                return refusal;
            }
        }
    })
    .await
    .expect("the refusal changes")
}

async fn send_arm(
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

/// The node with the lift at `lift_at` (m), once its first lift_states, so
/// every part reports, and its first base_states.
async fn reporting(lift_at: f64) -> (Rig, helpers::Wheels, Parts) {
    reporting_with(helpers::params(), lift_at).await
}

/// [`reporting`], the node's parameters `parameters`.
async fn reporting_with(
    parameters: peppygen::Parameters,
    lift_at: f64,
) -> (Rig, helpers::Wheels, Parts) {
    let (mut rig, wheels, parts) = Rig::start_with(parameters, lift_at).await;
    tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.lift_state_lift_states.next(),
    )
    .await
    .expect("the node reports the lift")
    .expect("lift_states receive")
    .expect("lift_states open");
    tokio::time::timeout(
        ANSWER_BUDGET,
        rig.harness.emitted.base_state_base_states.next(),
    )
    .await
    .expect("the node reports the base")
    .expect("base_states receive")
    .expect("base_states open");
    (rig, wheels, parts)
}

/// Wait for a base_states of the mode `mode`.
async fn base_mode_reads(rig: &mut Rig, mode: &str) {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = rig
                .harness
                .emitted
                .base_state_base_states
                .next()
                .await
                .expect("base_states receive")
                .expect("base_states open");
            if state.mode == mode {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("base_states report the base {mode}"));
}

/// Wait for the base's newest base_states to report it standing, as a
/// move_lift's hold of the base reads it.
async fn standing(rig: &mut Rig) {
    base_mode_reads(rig, "standing").await;
}

/// Wait for a lift_states that reports the lift at `position` (m).
async fn lift_reads(rig: &mut Rig, position: f64) {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = rig
                .harness
                .emitted
                .lift_state_lift_states
                .next()
                .await
                .expect("lift_states receive")
                .expect("lift_states open");
            if state.joint_position == position {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("lift_states report the lift at {position} m"));
}

// describe_lift answers the platform's lift before the robot is ready: its
// name, its joint, its limits, its three named states and its step, the
// least spacing between them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_lift_answers_the_platforms_lift_before_the_robot_is_ready() {
    let (rig, _pairings) = Rig::boot_unnamed().await;
    rig.identify_as(MODEL).await;
    let lift = describe_lift::poll(&rig.harness, ANSWER_BUDGET)
        .await
        .expect("describe_lift answers before the robot is ready");
    assert_eq!(
        (lift.lift_name.as_str(), lift.joint_name.as_str()),
        ("lift", "lift_joint")
    );
    assert_eq!(
        (
            lift.lower_limit,
            lift.upper_limit,
            lift.max_velocity,
            lift.max_effort
        ),
        (0.0, UPPER_M, MAX_VELOCITY_M_S, 800.0)
    );
    let states: Vec<(&str, f64)> = lift
        .named_states
        .iter()
        .map(|state| (state.name.as_str(), state.joint_position))
        .collect();
    assert_eq!(states, [("L1000", 0.0), ("L1175", 0.175), ("L1350", 0.35)]);
    assert!(
        (lift.step_length - 0.175).abs() < 1e-12,
        "{}",
        lift.step_length
    );
    rig.shutdown().await;
}

// A target 0.002 m over the upper limit is rejected naming it and both
// limits; one 0.0005 m over runs at the limit and settles there; a duration
// of 61 s is rejected (criterion 6).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn targets_past_the_margin_and_durations_past_60_s_are_rejected() {
    let (mut rig, _wheels, _parts) = reporting(UPPER_M).await;
    standing(&mut rig).await;
    let over = send_lift(
        &rig,
        &GoalRequestData {
            joint_position: UPPER_M + 0.002,
            ..c4_goal()
        },
    )
    .await;
    let refusal = over.refusal.expect("a target past the margin");
    assert_eq!(refusal.kind, move_lift::FailureKind::Rejected);
    assert!(
        refusal.message.contains("0.352") && refusal.message.contains("0 to 0.35 m"),
        "{}",
        refusal.message
    );
    let long = send_lift(
        &rig,
        &GoalRequestData {
            duration_s: 61.0,
            ..c4_goal()
        },
    )
    .await;
    assert_eq!(
        long.refusal.expect("a duration over 60 s").kind,
        move_lift::FailureKind::Rejected
    );
    let within = send_lift(
        &rig,
        &GoalRequestData {
            joint_position: UPPER_M + 0.0005,
            ..c4_goal()
        },
    )
    .await;
    assert!(within.refusal.is_none(), "{:?}", within.refusal);
    let result = within.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Completed(data) = result.outcome else {
        panic!("the move at the limit completes: {:?}", result.outcome);
    };
    assert!(
        (data.final_joint_position - UPPER_M).abs() <= 0.001,
        "{}",
        data.final_joint_position
    );
    rig.shutdown().await;
}

// A move_lift to 0.200 m from the lowest completes (criterion 4): each
// lift_states has the timestamp of a limb_states, and the transforms at that
// time carry the lift's joint, lift_carriage_link on the column.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_lift_to_0_2_completes_and_reports_the_lift_at_the_limbs_times() {
    let (mut rig, _wheels, parts) = reporting(0.0).await;
    standing(&mut rig).await;
    let goal = send_lift(&rig, &c4_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Completed(data) = result.outcome else {
        panic!("the move completes: {:?}", result.outcome);
    };
    assert!((data.final_joint_position - 0.2).abs() <= 0.001, "{data:?}");
    let commands = parts.lift.received();
    for pair in commands.windows(2) {
        assert!(
            (pair[1][0] - pair[0][0]).abs() <= MAX_VELOCITY_M_S * CONTROL_PERIOD_S + 1e-12,
            "a step of {} m over one tick",
            pair[1][0] - pair[0][0]
        );
    }
    let lift_state = loop {
        let state = tokio::time::timeout(
            ANSWER_BUDGET,
            rig.harness.emitted.lift_state_lift_states.next(),
        )
        .await
        .expect("the node reports the lift")
        .expect("lift_states receive")
        .expect("lift_states open");
        if (state.joint_position - 0.2).abs() <= 0.001 {
            break state;
        }
    };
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
        }
    })
    .await
    .expect("a limb_states of the lift_states' timestamp");
    let transforms = &mut rig.harness.emitted.transforms_transforms;
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let message = transforms
                .next()
                .await
                .expect("transforms receive")
                .expect("transforms open");
            let carriage = message
                .transforms
                .iter()
                .find(|record| record.child_frame == "lift_carriage_link");
            if let Some(carriage) = carriage
                && message.timestamp == lift_state.timestamp
            {
                assert_eq!(carriage.frame, "lift_column_base_link");
                assert!(
                    (carriage.position[2] - (0.53 + lift_state.joint_position)).abs() < 1e-9,
                    "{carriage:?}"
                );
                return;
            }
        }
    })
    .await
    .expect("the transforms carry the lift's joint at the lift_states' time");
    rig.shutdown().await;
}

// A stop right after a move_lift's acceptance ends it cancelled for the stop,
// names the lift, and leaves the command where it was; a move_lift sent on
// the result runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_right_after_acceptance_cancels_the_move_and_the_next_runs() {
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    let goal = send_lift(&rig, &c4_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    assert_eq!(rig.stop("the operator asked").await, ["lift"]);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Cancelled { reason, .. } = result.outcome else {
        panic!("the stop cancels the move: {:?}", result.outcome);
    };
    assert_eq!(reason, "stopped: the operator asked");
    assert!(
        parts
            .lift
            .received()
            .iter()
            .all(|command| (command[0] - 0.1).abs() <= 1e-12),
        "{:?}",
        parts.lift.received()
    );
    let next = send_lift(
        &rig,
        &GoalRequestData {
            joint_position: 0.1009,
            ..c4_goal()
        },
    )
    .await;
    assert!(next.refusal.is_none(), "{:?}", next.refusal);
    let result = next.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_lift::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
    rig.shutdown().await;
}

/// How far (rad) a settled arm joint stands from its target.
const ARM_SETTLE_TOLERANCE_RAD: f64 = 0.05;

/// A move_arm_joints goal of the left arm to `target` over `duration_s`,
/// settled within [`ARM_SETTLE_TOLERANCE_RAD`] by `settle_timeout_s` past
/// its planned end, with no contact check.
fn left_arm_goal(
    target: [f64; 7],
    duration_s: f64,
    settle_timeout_s: f64,
) -> move_arm_joints::GoalRequestData {
    move_arm_joints::GoalRequestData {
        arm_name: "left_arm".to_string(),
        joint_positions: target,
        duration_s,
        settle_tolerances_rad: [ARM_SETTLE_TOLERANCE_RAD; 7],
        settle_timeout_s,
        contact_gap_m: 0.0,
    }
}

/// The left arm's joints at Ready.
fn left_ready() -> [f64; 7] {
    posture("left_arm", states::READY)
        .try_into()
        .expect("seven joints")
}

/// A move_arm_joints goal of the left arm to Ready over `duration_s`.
fn left_arm_to_ready(duration_s: f64) -> move_arm_joints::GoalRequestData {
    left_arm_goal(left_ready(), duration_s, 5.0)
}

/// Move the left arm to `target` over `duration_s`, and wait for the move
/// to complete there.
async fn move_left_arm_to(rig: &Rig, target: [f64; 7], duration_s: f64) {
    let goal = send_arm(rig, &left_arm_goal(target, duration_s, 5.0)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "the left arm reaches {target:?}: {:?}",
        result.outcome
    );
}

/// Whether the arm standing at `stood` stands farther than its settle
/// tolerance from `target` in a joint.
fn short_of(stood: &[f64], target: [f64; 7]) -> bool {
    stood
        .iter()
        .zip(target)
        .any(|(got, want)| (got - want).abs() > ARM_SETTLE_TOLERANCE_RAD)
}

/// The error reply of check_arm_move to a plan check of the left arm.
async fn check_refusal_of_the_left_arm(rig: &Rig) -> check_arm_move::Failure {
    use peppygen::exposed_services::limb_motion::check_arm_move::CheckArmMoveTarget;
    let check = check_arm_move::RequestData {
        arm_name: "left_arm".to_string(),
        target: CheckArmMoveTarget {
            frame: None,
            timestamp: None,
            position: [0.5, 0.2, 1.0],
            orientation: None,
        },
        duration_s: 1.0,
    };
    match check_arm_move::poll(&rig.harness, &check, ANSWER_BUDGET).await {
        Ok(response) => panic!("an error reply, not {response:?}"),
        Err(e) => check_arm_move::Failure::of(&e)
            .unwrap_or_else(|| panic!("an error reply of check_arm_move, not {e}")),
    }
}

// During a move_lift an arm goal and a plan check of the arm are refused in
// the lift's words (limb_motion :162), and during an arm goal a move_lift is
// refused naming the arm; during a drive_base a move_lift is refused
// precondition_failed (lift_motion :12).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lifts_goals_and_the_arms_and_the_bases_refuse_each_other() {
    let (mut rig, wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let lifting = send_lift(&rig, &c4_goal()).await;
    assert!(lifting.refusal.is_none(), "{:?}", lifting.refusal);
    let arm = send_arm(&rig, &left_arm_to_ready(1.0)).await;
    let refusal = arm.refusal.expect("an arm goal during a move_lift");
    assert_eq!(
        refusal.kind,
        move_arm_joints::FailureKind::PreconditionFailed
    );
    assert_eq!(refusal.message, LIFT_GOAL_RUNS);
    let check = check_refusal_of_the_left_arm(&rig).await;
    assert_eq!(
        (check.kind, check.message.as_str()),
        (
            check_arm_move::FailureKind::PreconditionFailed,
            LIFT_GOAL_RUNS
        )
    );
    lifting
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    lifting.get_result(ANSWER_BUDGET).await.expect("a result");

    let arm = send_arm(&rig, &left_arm_to_ready(30.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    let refused = send_lift(&rig, &c4_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during an arm goal");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_arm: "),
        "{}",
        refusal.message
    );
    arm.cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    arm.get_result(ANSWER_BUDGET).await.expect("a result");

    let drive = rig.send_drive(&drive_goal(0.1, 30.0)).await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    wheels.turning().await;
    let refused = send_lift(&rig, &c4_goal()).await;
    assert_eq!(
        refused.refusal.expect("a move_lift during a drive").kind,
        move_lift::FailureKind::PreconditionFailed
    );
    drive
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    assert!(matches!(
        drive
            .get_result(ANSWER_BUDGET)
            .await
            .expect("a result")
            .outcome,
        drive_base::ResultOutcome::Cancelled { .. }
    ));
    rig.shutdown().await;
}

/// The left arm's joints at which the governor's model measured it deepest in
/// lift_column_base_link at the lift's lowest, Must 12's check
/// (b12-streams/must12-reach-1125.log): its ee_link2 0.0914 m deep.
const LEFT_INTO_THE_COLUMN_AT_0: [f64; 7] = [
    -3.19719365234375,
    -2.575518235025149,
    -0.8952303359999999,
    1.8074369012911282,
    0.0462410217881295,
    0.24416395084205733,
    -0.06682214532871966,
];

/// A start and a target of the left arm at the lift's highest, 0.350 m,
/// whose straight joint path meets lift_column_base_link first. There the
/// grippers alone reach the column's fixed stage, at its top, whose front
/// face stands 15 mm proud of the carriage's (x 0.1800 m against 0.1648 m).
/// Measured over the bundled URDF and SRDF with python-fcl, each collision
/// element its convex hull, every pair checked that the SRDF does not
/// disable, the right arm at Home and both grippers at 0.5; a search from
/// configurations 0.002 m off the column gave the start and the path's
/// direction, and the target runs three times as far along it:
/// - At the start every pair stands 0.0400 m off or farther, the nearest
///   openarm_left_ee_link1 and the column, and the straight path from Home
///   to it keeps every pair 0.0400 m off.
/// - Along the path to the target, in joint steps of 0.001 rad, the column
///   comes within 0.02 m of ee_link1 at s = 0.0933 and within 0.005 m at
///   s = 0.1567 (0.0044 m), the first pair to; every other pair stands
///   0.0200 m off or farther up to there, the nearest lift_carriage_link.
/// - There the arm stands 0.2522 rad short of the target in its farthest
///   joint.
const LEFT_START_AT_0_35: [f64; 7] = [0.1824, -0.0418, 0.4883, 0.3603, -0.2575, 0.15, -0.0497];
const LEFT_INTO_THE_COLUMN_AT_0_35: [f64; 7] =
    [0.4815, 0.0104, 0.5705, 0.2118, -0.2158, 0.0789, -0.0917];

/// The fixed stage of the lift's column, a link of the base.
const COLUMN: &str = "lift_column_base_link";

/// How far (m) below the stop distance the nearest pair may stand: the
/// governor's floor of one probe step.
const FLOOR_SLACK_M: f64 = 0.0005;

/// The nearest pair the governor reported in `statuses` until `until`
/// gives its value, and that value: the distance (m) and the two links.
async fn nearest_until<T>(
    statuses: &mut peppygen::fixtures::emitted_topics::collision_status::collision_status::Subscription,
    until: impl std::future::Future<Output = T>,
) -> ((f64, String, String), T) {
    tokio::pin!(until);
    let mut nearest = (f64::INFINITY, String::new(), String::new());
    let value = loop {
        tokio::select! {
            value = &mut until => break value,
            status = statuses.next() => {
                let status = status.expect("collision_status receive").expect("collision_status open");
                if status.distance < nearest.0 {
                    nearest = (status.distance, status.link_a, status.link_b);
                }
            }
        }
    };
    (nearest, value)
}

/// Assert that `nearest`, the nearest pair the governor reported, is a
/// link's and the column's, at least the stop distance apart and within the
/// band.
fn assert_held_off_the_column((distance, link_a, link_b): &(f64, String, String)) {
    assert!(
        link_a == COLUMN || link_b == COLUMN,
        "the nearest pair is the column's: {link_a} and {link_b}, {distance} m"
    );
    assert!(
        (helpers::D_STOP_M - FLOOR_SLACK_M..helpers::D_SAFE_M).contains(distance),
        "held within the band, at least the stop distance from the column: {distance} m"
    );
}

/// With the lift at `lift_at` and the left arm at `start`, Home where it
/// gives none, a move_arm_joints of the left arm toward `into_the_column`
/// stops where the governor holds it: the move does not settle, the arm
/// stops short of its target, and the nearest pair the governor reports is
/// the arm's and the column's, at least the stop distance apart and within
/// the band (criterion 17). The move from Home to `start` keeps every pair
/// 0.04 m off or farther, outside the band.
async fn the_governor_holds_the_left_arm_off_the_column(
    lift_at: f64,
    start: Option<[f64; 7]>,
    into_the_column: [f64; 7],
) {
    let (mut rig, _wheels, parts) = reporting(lift_at).await;
    parts.left_arm.took(1).await;
    if let Some(start) = start {
        move_left_arm_to(&rig, start, 2.0).await;
    }
    let goal = send_arm(&rig, &left_arm_goal(into_the_column, 4.0, 1.0)).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let (nearest, result) = nearest_until(
        &mut rig.harness.emitted.collision_status_collision_status,
        goal.get_result(ANSWER_BUDGET),
    )
    .await;
    let outcome = result.expect("a result").outcome;
    assert!(
        matches!(&outcome, move_arm_joints::ResultOutcome::Failed(failure) if failure.kind == move_arm_joints::FailureKind::Timeout),
        "the held move does not settle: {outcome:?}"
    );
    assert_held_off_the_column(&nearest);
    let stood = parts.left_arm.positions.borrow().clone();
    assert!(
        short_of(&stood, into_the_column),
        "the arm reached the column: {stood:?}"
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_the_lifts_lowest_the_governor_holds_an_arm_off_the_column() {
    the_governor_holds_the_left_arm_off_the_column(0.0, None, LEFT_INTO_THE_COLUMN_AT_0).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_the_lifts_highest_the_governor_holds_an_arm_off_the_column() {
    the_governor_holds_the_left_arm_off_the_column(
        UPPER_M,
        Some(LEFT_START_AT_0_35),
        LEFT_INTO_THE_COLUMN_AT_0_35,
    )
    .await;
}

// The lift's follower falling silent mid-move fails the move
// resource_unavailable, and the lift's command stays where it was: the first
// setpoint once the follower reports again is the last one before the
// silence (lift_motion :13, :14).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lift_falling_silent_mid_move_fails_it_and_keeps_its_command() {
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    let goal = send_lift(&rig, &c4_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let moving = parts.lift.received().len();
    parts.lift.took(moving + 5).await;
    parts.lift.fall_silent();
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Failed(failure) = result.outcome else {
        panic!("the silence fails the move: {:?}", result.outcome);
    };
    assert_eq!(failure.kind, move_lift::FailureKind::ResourceUnavailable);
    let last = parts.lift.received().last().cloned().expect("a setpoint");
    let before = parts.lift.received().len();
    parts.lift.report();
    parts.lift.took(before + 1).await;
    assert_eq!(parts.lift.received()[before], last);
    rig.shutdown().await;
}

// A move_lift sent on a move_arm_joints' result runs, and so does a
// drive_base sent on that move_lift's result: each end frees every slot it
// held before its reply goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn goals_sent_on_a_result_find_their_slots_free() {
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let arm = send_arm(&rig, &left_arm_to_ready(1.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    arm.get_result(ANSWER_BUDGET).await.expect("a result");
    let lifting = send_lift(
        &rig,
        &GoalRequestData {
            joint_position: 0.1009,
            ..c4_goal()
        },
    )
    .await;
    assert!(lifting.refusal.is_none(), "{:?}", lifting.refusal);
    lifting.get_result(ANSWER_BUDGET).await.expect("a result");
    let drive = rig.send_drive(&drive_goal(0.1, 0.2)).await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    rig.shutdown().await;
}

/// Wait until the base's leader reads `follow_state` in a drive_states.
async fn follow_state_reads(
    drive_states: &mut peppygen::mock::pairings::leader_base::drive_states::Subscription,
    follow_state: &str,
) {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = drive_states
                .next()
                .await
                .expect("drive_states receive")
                .expect("drive_states open");
            if state.follow_state == follow_state {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("drive_states read {follow_state}"));
}

// While the leader of drive_link streams, a move_lift is refused
// leader_streaming; a move_lift admitted once the stream ends holds the base
// from the leader, drive_states reading follower_goal, and once it ends the
// base follows its leader again (criterion 5).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_lift_and_the_leader_of_the_base_refuse_each_other() {
    use peppygen::mock::pairings::leader_base;
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    let leader_base::Mock {
        drive_setpoints,
        mut drive_states,
        ..
    } = parts.leaders.base;
    let leader = std::sync::Arc::new(drive_setpoints);
    // The base moves on the leader's setpoints, so the node holds them, and
    // stands while the leader streams a rest.
    let moving = lead_the_base(leader.clone(), 0.1);
    base_mode_reads(&mut rig, "moving").await;
    moving.abort();
    let leading = lead_the_base(leader.clone(), 0.0);
    standing(&mut rig).await;
    let refused = send_lift(&rig, &c4_goal()).await;
    let refusal = refused
        .refusal
        .expect("a move_lift while the leader streams");
    assert_eq!(refusal.kind, move_lift::FailureKind::LeaderStreaming);
    leading.abort();

    let lifting = tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let goal = send_lift(&rig, &c4_goal()).await;
            match &goal.refusal {
                None => return goal,
                Some(refusal) if refusal.kind == move_lift::FailureKind::LeaderStreaming => {}
                Some(refusal) => panic!("refused once the stream ends: {refusal:?}"),
            }
        }
    })
    .await
    .expect("a move_lift is admitted once the leader's stream ends");
    let leading = lead_the_base(leader, 0.0);
    follow_state_reads(&mut drive_states, "follower_goal").await;
    lifting
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    lifting.get_result(ANSWER_BUDGET).await.expect("a result");
    follow_state_reads(&mut drive_states, "following").await;
    leading.abort();
    rig.shutdown().await;
}

// During a move_lift a posture is refused naming its first arm, in the
// lift's words; during a gripper goal and during a posture a move_lift is
// refused naming the limb (lift_motion :12).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lifts_goals_and_the_postures_and_the_grippers_refuse_each_other() {
    use peppygen::fixtures::exposed_actions::limb_motion::move_gripper;
    use peppygen::fixtures::exposed_actions::postures::move_to_ready;
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let to_ready = |duration_s| move_to_ready::GoalRequestData { duration_s };
    let lifting = send_lift(&rig, &c4_goal()).await;
    assert!(lifting.refusal.is_none(), "{:?}", lifting.refusal);
    let posture = move_to_ready::send_goal(
        &rig.harness,
        &to_ready(1.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_to_ready answers");
    let refusal = posture.refusal.expect("a posture during a move_lift");
    assert_eq!(refusal.kind, move_to_ready::FailureKind::PreconditionFailed);
    assert_eq!(refusal.message, format!("left_arm: {LIFT_GOAL_RUNS}"));
    lifting
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    lifting.get_result(ANSWER_BUDGET).await.expect("a result");

    let gripping = move_gripper::send_goal(
        &rig.harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: 0.0,
            settle_timeout_s: 30.0,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_gripper answers");
    assert!(gripping.refusal.is_none(), "{:?}", gripping.refusal);
    let refused = send_lift(&rig, &c4_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during a gripper goal");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_gripper: "),
        "{}",
        refusal.message
    );
    gripping
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    gripping.get_result(ANSWER_BUDGET).await.expect("a result");

    let posture = move_to_ready::send_goal(
        &rig.harness,
        &to_ready(30.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_to_ready answers");
    assert!(posture.refusal.is_none(), "{:?}", posture.refusal);
    let refused = send_lift(&rig, &c4_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during a posture");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_arm: "),
        "{}",
        refusal.message
    );
    posture
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    posture.get_result(ANSWER_BUDGET).await.expect("a result");
    rig.shutdown().await;
}

// Of two refusals that hold at once, the earlier in lift_motion's order
// refuses a move_lift (lift_motion :12): the base's silence before a goal of
// an arm, the lift's silence before the base's, a target past the margin
// before the lift's silence, and a value the goal does not take before a
// target past the margin. The lift falls silent at its command, so the arm's
// goal runs through the silences (D11). No move of this lift takes over
// 60 s, 0.350 m at 0.018 m/s taking 19.4 s, so that refusal holds alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn of_two_refusals_of_the_values_and_the_silences_the_earlier_refuses() {
    let (mut rig, wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let arm = send_arm(&rig, &left_arm_to_ready(30.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    let by_the_arm = refusal_of(&rig, &c4_goal()).await;
    assert!(
        by_the_arm.message.starts_with("left_arm: "),
        "{}",
        by_the_arm.message
    );

    wheels.fall_silent();
    let by_the_base = refusal_once(&rig, &c4_goal(), |refusal| {
        refusal.kind != move_lift::FailureKind::PreconditionFailed
    })
    .await;
    assert_eq!(
        (by_the_base.kind, by_the_base.message.as_str()),
        (move_lift::FailureKind::ResourceUnavailable, BASE_SILENT)
    );

    parts.lift.fall_silent();
    let by_the_lift =
        refusal_once(&rig, &c4_goal(), |refusal| refusal.message != BASE_SILENT).await;
    assert_eq!(
        (by_the_lift.kind, by_the_lift.message.as_str()),
        (move_lift::FailureKind::ResourceUnavailable, LIFT_SILENT)
    );

    let past_the_margin = GoalRequestData {
        joint_position: UPPER_M + 0.002,
        ..c4_goal()
    };
    let by_the_target = refusal_of(&rig, &past_the_margin).await;
    assert_eq!(by_the_target.kind, move_lift::FailureKind::Rejected);
    assert!(
        by_the_target.message.starts_with("joint_position ")
            && by_the_target.message.ends_with("0 to 0.35 m"),
        "{}",
        by_the_target.message
    );
    let by_the_value = refusal_of(
        &rig,
        &GoalRequestData {
            duration_s: 61.0,
            ..past_the_margin
        },
    )
    .await;
    assert_eq!(by_the_value.kind, move_lift::FailureKind::Rejected);
    assert!(
        by_the_value.message.contains("duration_s")
            && !by_the_value.message.contains("joint_position"),
        "{}",
        by_the_value.message
    );

    arm.cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    let outcome = arm
        .get_result(ANSWER_BUDGET)
        .await
        .expect("a result")
        .outcome;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Cancelled { .. }),
        "the arm's goal runs through the silences: {outcome:?}"
    );
    rig.shutdown().await;
}

/// The grippers' opening rate (fraction of the travel per second) of a test
/// whose gripper goal runs through it: a travel of 0.4 takes 20 s.
const SLOW_GRIPPER_RATE_FRAC_S: f64 = 0.02;

// Of two refusals that hold at once, the earlier in lift_motion's order
// refuses a move_lift (lift_motion :12): the base's motion before a goal of
// base_motion that holds the base, the leader of drive_link streaming before
// the base's motion, a goal of a gripper before the leader, and a goal of an
// arm before a goal of its gripper. The grippers open slowly, so the
// gripper's goal runs through the test.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn of_two_refusals_of_the_limbs_and_the_base_the_earlier_refuses() {
    use peppygen::fixtures::exposed_actions::limb_motion::move_gripper;
    use peppygen::mock::pairings::leader_base;
    let (mut rig, _wheels, parts) = reporting_with(
        peppygen::Parameters {
            max_gripper_rate_frac_s: SLOW_GRIPPER_RATE_FRAC_S,
            ..helpers::params()
        },
        0.1,
    )
    .await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;

    let drive = rig.send_drive(&drive_goal(0.1, 30.0)).await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    base_mode_reads(&mut rig, "moving").await;
    let by_the_motion = refusal_of(&rig, &c4_goal()).await;
    assert_eq!(
        (by_the_motion.kind, by_the_motion.message.as_str()),
        (move_lift::FailureKind::PreconditionFailed, BASE_MOVES)
    );
    drive
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    drive.get_result(ANSWER_BUDGET).await.expect("a result");
    standing(&mut rig).await;

    let leader_base::Mock {
        drive_setpoints,
        mut drive_states,
        ..
    } = parts.leaders.base;
    let leading = lead_the_base(std::sync::Arc::new(drive_setpoints), 0.1);
    follow_state_reads(&mut drive_states, "following").await;
    base_mode_reads(&mut rig, "moving").await;
    let by_the_leader = refusal_of(&rig, &c4_goal()).await;
    assert_eq!(by_the_leader.kind, move_lift::FailureKind::LeaderStreaming);

    let gripping = move_gripper::send_goal(
        &rig.harness,
        &move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: 0.0,
            settle_timeout_s: 30.0,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_gripper answers");
    assert!(gripping.refusal.is_none(), "{:?}", gripping.refusal);
    let by_the_gripper = refusal_of(&rig, &c4_goal()).await;
    assert_eq!(
        by_the_gripper.kind,
        move_lift::FailureKind::PreconditionFailed
    );
    assert!(
        by_the_gripper.message.starts_with("left_gripper: "),
        "{}",
        by_the_gripper.message
    );

    let arm = send_arm(&rig, &left_arm_to_ready(30.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    let by_the_arm = refusal_of(&rig, &c4_goal()).await;
    assert_eq!(by_the_arm.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        by_the_arm.message.starts_with("left_arm: "),
        "{}",
        by_the_arm.message
    );

    leading.abort();
    arm.cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    arm.get_result(ANSWER_BUDGET).await.expect("a result");
    gripping
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    gripping.get_result(ANSWER_BUDGET).await.expect("a result");
    rig.shutdown().await;
}

/// How far (m) behind its command the lift's follower reports in a test of
/// a lift that lags its command.
const LAG_M: f64 = 0.002;

/// The factor by which the low-pass filter of the published velocities
/// carries its last value into a tick of no step, as control_core's
/// LowPassFilter sets it from its cutoff and the loop's period.
fn velocity_filter_carry() -> f64 {
    1.0 / (1.0 + CONTROL_PERIOD_S * std::f64::consts::TAU * helpers::VELOCITY_FILTER_CUTOFF_HZ)
}

// A stop once the lift moved ends the move cancelled for the stop and names
// the lift, and the lift holds where it measures (criteria 5 and 11,
// lift_motion :14): its command steps from the last of the plan to the
// position the lift measured at the stop and stays there, the result gives
// that position, and each step of the hold asks the filtered rate of no step,
// the last velocity carried by the filter's factor a tick.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_once_the_lift_moved_holds_it_where_it_measures() {
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    let goal = send_lift(&rig, &c4_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    parts.lift.stands(|at| at[0] >= 0.1 + LAG_M).await;
    let commanded = parts.lift.positions.borrow()[0];
    let measured = commanded - LAG_M;
    parts.lift.report_at(vec![measured]);
    lift_reads(&mut rig, measured).await;
    assert_eq!(rig.stop("the operator asked").await, ["lift"]);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Cancelled { reason, data } = result.outcome else {
        panic!("the stop cancels the move: {:?}", result.outcome);
    };
    assert_eq!(reason, "stopped: the operator asked");
    assert_eq!(data.final_joint_position, measured);

    let replied = parts.lift.received().len();
    parts.lift.took(replied + 3).await;
    let commands: Vec<f64> = parts
        .lift
        .received()
        .iter()
        .map(|command| command[0])
        .collect();
    let rates: Vec<f64> = parts.lift.rates().iter().map(|rate| rate[0]).collect();
    let last_of_the_plan = commands
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .expect("a setpoint");
    let held = &commands[last_of_the_plan..];
    assert!(
        held.windows(2).all(|pair| pair[1] <= pair[0]),
        "the hold steps back to the measured position: {held:?}"
    );
    assert_eq!(commands.last().copied(), Some(measured), "{held:?}");
    assert!(
        rates[last_of_the_plan] > 0.0,
        "the plan raises the lift: {rates:?}"
    );
    let carry = velocity_filter_carry();
    for (step, pair) in rates[last_of_the_plan..].windows(2).enumerate() {
        assert!(
            (pair[1] - carry * pair[0]).abs() <= 1e-12 * pair[0].abs(),
            "hold step {step}: {} after {}, the filtered rate of no step is {}",
            pair[1],
            pair[0],
            carry * pair[0]
        );
    }
    rig.shutdown().await;
}

// The lift's sensing falling silent with the lift at its command leaves a
// move of an arm running to its end (limb_motion :17, D11): the lift stands
// where the loop commands it, so the arm's frame holds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_falling_silent_at_its_command_leaves_an_arm_move_running() {
    let (rig, _wheels, parts) = reporting(0.1).await;
    parts.left_arm.took(1).await;
    let arm = send_arm(&rig, &left_arm_to_ready(5.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    parts.lift.fall_silent();
    let by_the_lift = refusal_once(&rig, &c4_goal(), |refusal| {
        refusal.kind == move_lift::FailureKind::ResourceUnavailable
    })
    .await;
    assert_eq!(by_the_lift.message, LIFT_SILENT);
    let stood = parts.left_arm.positions.borrow().clone();
    assert!(
        short_of(&stood, left_ready()),
        "the arm's move still runs while the lift is silent: {stood:?}"
    );
    let result = arm.get_result(ANSWER_BUDGET).await.expect("a result");
    assert!(
        matches!(result.outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{:?}",
        result.outcome
    );
    rig.shutdown().await;
}

// A lift whose follower's last state is stamped ahead of the runtime clock
// is silent 0.5 s after that state arrives, as lift_state counts a
// measurement, and refuses a move_lift for its silence. The stamp lies twice
// the answer budget ahead, past every wait of the test, and so does the end
// of the arm's goal, which refuses each move_lift until the lift is silent.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_silent_after_a_last_state_stamped_ahead_refuses_a_move_lift() {
    let (rig, _wheels, parts) = reporting(0.1).await;
    parts.left_arm.took(1).await;
    let past_the_test = 2 * ANSWER_BUDGET;
    let arm = send_arm(&rig, &left_arm_to_ready(past_the_test.as_secs_f64())).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    parts.lift.fall_silent_after_a_state_stamped(past_the_test);
    let by_the_lift = refusal_once(&rig, &c4_goal(), |refusal| {
        refusal.kind == move_lift::FailureKind::ResourceUnavailable
    })
    .await;
    assert_eq!(by_the_lift.message, LIFT_SILENT);
    rig.shutdown().await;
}

/// How far (m) past the governor's stop distance from its command the lift
/// reports before it falls silent.
const PAST_THE_STOP_DISTANCE_M: f64 = 0.001;

// The lift's sensing falling silent with the lift the governor's stop
// distance or farther from its command fails a move of an arm attempt_failed
// naming the lift's silence, and the arm holds at the joints it measured
// (limb_motion :14, :17, D11): once the lift reports again, each setpoint of
// the arm stands at one of the positions it took before the failure, short of
// the move's target.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_falling_silent_away_from_its_command_fails_an_arm_move_and_holds_the_arm() {
    let (mut rig, _wheels, parts) = reporting(0.1).await;
    parts.left_arm.took(1).await;
    let arm = send_arm(&rig, &left_arm_to_ready(30.0)).await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    let moving = parts.left_arm.received().len();
    parts.left_arm.took(moving + 5).await;
    let away = 0.1 + helpers::D_STOP_M + PAST_THE_STOP_DISTANCE_M;
    parts.lift.report_at(vec![away]);
    lift_reads(&mut rig, away).await;
    parts.lift.fall_silent();
    let result = arm.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_arm_joints::ResultOutcome::Failed(failure) = result.outcome else {
        panic!("the lift's silence fails the move: {:?}", result.outcome);
    };
    assert_eq!(
        (failure.kind, failure.message.as_str()),
        (
            move_arm_joints::FailureKind::AttemptFailed,
            "the lift's position sensing fell silent with the lift away from its command: the \
             arm holds where it stands"
        )
    );
    let taken_before = parts.left_arm.received();
    parts.lift.report();
    parts.left_arm.took(taken_before.len() + 5).await;
    let taken = parts.left_arm.received();
    let held = taken.last().expect("a setpoint");
    assert!(
        taken[taken.len() - 3..]
            .iter()
            .all(|setpoint| setpoint == held),
        "the arm holds: {:?}",
        &taken[taken.len() - 3..]
    );
    assert!(
        taken_before.contains(held),
        "the arm holds at joints it measured: {held:?}"
    );
    assert!(short_of(held, left_ready()), "{held:?}");
    rig.shutdown().await;
}

/// Criterion 16's start of the left arm at the lift's lowest. Measured over
/// the bundled URDF and SRDF, distances with python-fcl as for criterion 17's
/// poses: the grasp pose of a configuration at lift 0.175 m, held over the
/// whole stroke by damped least squares (lambda 0.05, chain_kinematics'
/// DEFAULT_DLS_LAMBDA, the joints clamped to their limits) in steps of
/// 0.001 m, solved down to lift 0, gives this start, rounded to 1e-4 rad.
/// Its grasp point stands at (0.6369, 0.2658, 1.1345) m in the robot frame.
/// Holding its grasp pose while the lift rises from 0 to 0.350 m the solve
/// stays within 1e-7 m and 1e-7 rad, each joint 0.291 rad or more inside its
/// limits (the nearest joint 6), the least singular value of the Jacobian
/// 0.0752 or more, and every checked pair 0.0583 m off or farther
/// (getac_tablet_link and openarm_left_link2); the joints travel up to
/// 1.237 rad (joint 7). The straight joint path from Home to the start keeps
/// every pair 0.0583 m off.
const LEFT_HOLDING_START: [f64; 7] = [-1.194, -1.0875, 0.4326, 1.4778, 0.0378, 0.0706, -0.6409];

/// How far (m) a pose_states may stand from the grasp point its leader holds
/// while the lift runs: the lift's travel over a few ticks, 0.36 mm a tick,
/// between the measurement the arm's command is solved on and the one its
/// pose is reported on.
const HELD_POSE_TOLERANCE_M: f64 = 0.002;
/// How far (m) a pose_states with the lift at rest may stand from the grasp
/// point the robot's model puts at the positions the arm and the lift
/// reported as of its time.
const AT_REST_TOLERANCE_M: f64 = 1e-6;

/// The left arm's grasp pose in the robot frame at `joints`, the lift at
/// `lift` (m), by the robot's model: the position (m) and the orientation, a
/// unit quaternion [x, y, z, w], of forward kinematics through the lift.
fn left_grasp_pose(joints: &[f64], lift: f64) -> ([f64; 3], [f64; 4]) {
    let description = robot_description::model(MODEL)
        .expect("the bundled platform")
        .description();
    let arm = description
        .arms()
        .iter()
        .find(|arm| arm.name == "left_arm")
        .expect("the platform's left arm");
    let model = srs_model::Arm::from_description(&description, arm).expect("the left arm's model");
    let base = model
        .base_frame_at(&[lift])
        .expect("the lift alone carries the arm");
    let joints: [f64; 7] = joints.try_into().expect("seven joints");
    let pose = model.root_ee_pose(&base, &joints);
    let at = pose.translation.vector;
    let turned = pose.rotation.quaternion().coords;
    ([at.x, at.y, at.z], [turned.x, turned.y, turned.z, turned.w])
}

/// The distance (m) between `a` and `b`.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// The first pose_states of `pose_states` stamped at `from` or later.
async fn pose_state_from(
    pose_states: &mut peppygen::mock::pairings::leader_left_arm_pose::pose_states::Subscription,
    from: std::time::SystemTime,
) -> peppygen::mock::pairings::leader_left_arm_pose::pose_states::Message {
    tokio::time::timeout(ANSWER_BUDGET, async {
        loop {
            let state = pose_states
                .next()
                .await
                .expect("pose_states receive")
                .expect("pose_states open");
            if state.timestamp >= from {
                return state;
            }
        }
    })
    .await
    .expect("the node relays the arm's pose")
}

/// Assert that `state`, a pose_states of the left arm with the lift at rest,
/// stands where the robot's model puts the grasp point of the positions that
/// `arm`, the left arm's follower, and `lift`, the lift's, reported as of the
/// state's time. The lift is at rest when its newest report stands at its
/// newest setpoint.
fn assert_at_the_models_grasp_point(
    state: &peppygen::mock::pairings::leader_left_arm_pose::pose_states::Message,
    arm: &helpers::Follower,
    lift: &helpers::Follower,
) {
    let newest_report = lift.reported_as_of(std::time::SystemTime::now());
    let newest_setpoint = lift.positions.borrow().clone();
    assert_eq!(
        newest_report, newest_setpoint,
        "the lift's newest report stands off its newest setpoint: \
         assert_at_the_models_grasp_point needs the lift at rest"
    );
    let joints = arm.reported_as_of(state.timestamp);
    let lift = lift.reported_as_of(state.timestamp)[0];
    let (at, _) = left_grasp_pose(&joints, lift);
    assert!(
        distance(state.position, at) <= AT_REST_TOLERANCE_M,
        "pose_states {:?}, the model's grasp point {at:?} at lift {lift} m",
        state.position
    );
}

// A pose_link leader holds its arm's grasp point while the lift runs from 0
// to 0.350 m (criterion 16, lift_motion :9): pose_states stay on the held
// point through the stroke, the arm's joints following the lift, and at both
// ends pose_states stand where the robot's model puts the grasp point of the
// positions the arm and the lift reported as of the pose_states' time.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_grasp_point_stays_where_it_stands_while_the_lift_runs() {
    use peppygen::mock::pairings::leader_left_arm_pose;
    let (mut rig, _wheels, parts) = reporting_with(
        peppygen::Parameters {
            upstream_mode: "pose".to_string(),
            ..helpers::params()
        },
        0.0,
    )
    .await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    move_left_arm_to(&rig, LEFT_HOLDING_START, 2.0).await;
    let (held, orientation) = left_grasp_pose(&LEFT_HOLDING_START, 0.0);
    let leader_left_arm_pose::Mock {
        pose_setpoints,
        mut pose_states,
        ..
    } = parts.leaders.left_arm_pose;
    let setpoint = peppygen::paired_topics::leader_left_arm_pose::pose_setpoints::Message {
        frame: None,
        timestamp: None,
        position: held,
        orientation,
    };
    let streaming = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(helpers::STATE_PUMP_PERIOD);
        loop {
            ticker.tick().await;
            if pose_setpoints.publish(&setpoint).await.is_err() {
                return;
            }
        }
    });
    parts
        .left_arm
        .took(parts.left_arm.received().len() + 10)
        .await;
    let at_the_lowest = pose_state_from(&mut pose_states, std::time::SystemTime::now()).await;
    assert_at_the_models_grasp_point(&at_the_lowest, &parts.left_arm, &parts.lift);

    let goal = send_lift(
        &rig,
        &GoalRequestData {
            joint_position: UPPER_M,
            duration_s: 0.0,
            settle_tolerance_m: 0.001,
            settle_timeout_s: 2.0,
        },
    )
    .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET);
    tokio::pin!(result);
    let mut highest_seen = 0.0_f64;
    let outcome = loop {
        tokio::select! {
            result = &mut result => break result.expect("a result").outcome,
            state = pose_states.next() => {
                let state = state.expect("pose_states receive").expect("pose_states open");
                let off = distance(state.position, held);
                assert!(
                    off <= HELD_POSE_TOLERANCE_M,
                    "the grasp point stands {off} m off the held point with the lift at {} m",
                    parts.lift.reported_as_of(state.timestamp)[0]
                );
                highest_seen = highest_seen.max(parts.lift.positions.borrow()[0]);
            }
        }
    };
    assert!(
        matches!(outcome, move_lift::ResultOutcome::Completed(_)),
        "the stroke completes: {outcome:?}"
    );
    assert!(
        highest_seen >= UPPER_M - 0.001,
        "pose_states ran through the stroke, to the lift at {highest_seen} m"
    );

    parts
        .left_arm
        .took(parts.left_arm.received().len() + 10)
        .await;
    let at_the_highest = pose_state_from(&mut pose_states, std::time::SystemTime::now()).await;
    assert!(
        distance(at_the_highest.position, held) <= HELD_POSE_TOLERANCE_M,
        "{:?}",
        at_the_highest.position
    );
    assert_at_the_models_grasp_point(&at_the_highest, &parts.left_arm, &parts.lift);
    streaming.abort();
    rig.shutdown().await;
}

/// A pose of the left arm whose gripper a lowering lift brings onto the top
/// of the column's fixed stage, the lift at its highest, 0.350 m. Measured
/// over the bundled URDF and SRDF as criterion 17's start and target are,
/// found by Nelder-Mead from the configurations 0.002 m off the column that
/// gave that start:
/// - At lift 0.350 the nearest pair stands 0.0175 m off, lift_carriage_link
///   and openarm_left_ee_base_link, and the column 0.0441 m off ee_link1.
/// - Lowering the lift in steps of 0.0005 m, the column comes within 0.02 m
///   of ee_link1 from lift 0.3180 and within 0.005 m at lift 0.2965
///   (0.0048 m), the first pair to; every other pair stands 0.0175 m off or
///   farther over the lowering.
/// - The straight joint path from Home to the pose keeps every pair 0.0175 m
///   off or farther at lifts 0.350, 0.340, 0.330 and 0.320, the nearest at
///   the pose.
const LEFT_OVER_THE_COLUMN: [f64; 7] = [0.1243, -0.1692, 1.2343, 0.7244, 1.2529, 0.4895, 0.6353];

/// A move_lift goal that lowers the lift from its highest to 0.200 m, past
/// the lift at which [`LEFT_OVER_THE_COLUMN`] meets the column, as fast as
/// it moves, settled within 1 mm by 1 s past its planned end.
fn lowering_goal() -> GoalRequestData {
    GoalRequestData {
        joint_position: 0.2,
        duration_s: 0.0,
        settle_tolerance_m: 0.001,
        settle_timeout_s: 1.0,
    }
}

// With the left arm posed over the column's fixed stage, a move_lift whose
// lowering brings the arm onto it fails `unreachable` from the check before
// the lift moves, and leaves the lift's command where it stood (lift_motion
// :10, :13, :14).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_check_before_the_lift_moves_fails_a_lowering_onto_the_column() {
    let (mut rig, _wheels, parts) = reporting(UPPER_M).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    move_left_arm_to(&rig, LEFT_OVER_THE_COLUMN, 2.0).await;
    let goal = send_lift(&rig, &lowering_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let result = goal.get_result(ANSWER_BUDGET).await.expect("a result");
    let move_lift::ResultOutcome::Failed(failure) = result.outcome else {
        panic!("the check fails the move: {:?}", result.outcome);
    };
    assert_eq!(
        failure.kind,
        move_lift::FailureKind::Unreachable,
        "{}",
        failure.message
    );
    assert!(
        parts
            .lift
            .received()
            .iter()
            .all(|command| command[0] == UPPER_M),
        "the command stands where it stood: {:?}",
        parts.lift.received()
    );
    rig.shutdown().await;
}

/// How many periods of [`helpers::STATE_PUMP_PERIOD`] the leader of the left
/// arm takes from Home to its pose over the column: 1 s, of the 1.8 s the
/// lift takes from its highest to the band.
const LEAD_TICKS: u32 = 100;

/// The leader of the left arm's joint_link on `leader`, its pair's
/// publisher: setpoints every [`helpers::STATE_PUMP_PERIOD`] along the
/// straight joint path from `from` to `to` over `ticks` periods, then at
/// `to`, until the task is aborted.
fn lead_the_left_arm(
    leader: peppygen::mock::pairings::leader_left_arm::joint_setpoints::Publisher,
    from: [f64; 7],
    to: [f64; 7],
    ticks: u32,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(helpers::STATE_PUMP_PERIOD);
        for tick in 0_u32.. {
            ticker.tick().await;
            let along = (f64::from(tick) / f64::from(ticks)).min(1.0);
            let setpoint = peppygen::mock::pairings::leader_left_arm::joint_setpoints::Message {
                timestamp: std::time::SystemTime::now(),
                positions: from
                    .iter()
                    .zip(to)
                    .map(|(from, to)| from + (to - from) * along)
                    .collect(),
                velocities: Vec::new(),
                efforts: Vec::new(),
            };
            if leader.publish(&setpoint).await.is_err() {
                return;
            }
        }
    })
}

// The lift lowers with the arms clear, its check passed, and a joint_link
// leader then brings the left arm over the column's fixed stage, into the
// lift's way (lift_motion :9, :10): the guard judges each command of the lift
// as it judges an arm's, so as the column nears the lift's steps shrink below
// its full step in the band, the guard holds it off the column at the stop
// distance, and the goal ends `timeout` with the lift short of its target.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_leader_bringing_an_arm_into_the_lifts_way_holds_the_lift_at_the_stop_distance() {
    use peppygen::mock::pairings::leader_left_arm;
    let (mut rig, _wheels, parts) = reporting(UPPER_M).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let goal = send_lift(&rig, &lowering_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    parts.lift.stands(|at| at[0] < UPPER_M).await;
    let leader_left_arm::Mock {
        joint_setpoints, ..
    } = parts.leaders.left_arm;
    let leading = lead_the_left_arm(
        joint_setpoints,
        helpers::home("left_arm").try_into().expect("seven joints"),
        LEFT_OVER_THE_COLUMN,
        LEAD_TICKS,
    );
    let (nearest, result) = nearest_until(
        &mut rig.harness.emitted.collision_status_collision_status,
        goal.get_result(ANSWER_BUDGET),
    )
    .await;
    let outcome = result.expect("a result").outcome;
    let move_lift::ResultOutcome::Failed(failure) = outcome else {
        panic!("the held lift does not settle: {outcome:?}");
    };
    assert_eq!(
        failure.kind,
        move_lift::FailureKind::Timeout,
        "{}",
        failure.message
    );
    assert_held_off_the_column(&nearest);
    let commands: Vec<f64> = parts
        .lift
        .received()
        .iter()
        .map(|command| command[0])
        .collect();
    let full_step = MAX_VELOCITY_M_S * CONTROL_PERIOD_S;
    let steps: Vec<f64> = commands.windows(2).map(|pair| pair[0] - pair[1]).collect();
    let last_full = steps
        .iter()
        .rposition(|step| (step - full_step).abs() <= 1e-12)
        .expect("the lift lowers at its fastest first");
    let in_the_band: Vec<f64> = steps[last_full + 1..]
        .iter()
        .copied()
        .filter(|step| *step > 0.0)
        .collect();
    assert!(
        !in_the_band.is_empty() && in_the_band.iter().all(|step| *step < full_step),
        "the lift's steps shrink in the band: {in_the_band:?}"
    );
    assert!(
        in_the_band
            .last()
            .is_some_and(|step| *step < full_step / 4.0),
        "the guard holds the lift: {in_the_band:?}"
    );
    let stood = *commands.last().expect("a setpoint");
    assert!(
        stood > lowering_goal().joint_position + lowering_goal().settle_tolerance_m,
        "the lift stands short of its target: {stood} m"
    );
    leading.abort();
    rig.shutdown().await;
}
