//! The lift on the wall clock: what describe_lift answers, move_lift's
//! refusals in lift_motion's order, a move that completes with lift_states,
//! limb_states and the lift's transform at one time, a stop of a move, a
//! move sent on the result of the last, and the refusals between the lift's
//! goals and the arms'.

use peppygen::exposed_actions::lift_motion::move_lift::GoalRequestData;
use peppygen::fixtures::exposed_actions::base_motion::drive_base;
use peppygen::fixtures::exposed_actions::lift_motion::move_lift;
use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_services::lift_state::describe_lift;
use robot_description::states;

mod helpers;
use helpers::{ANSWER_BUDGET, MODEL, Parts, Rig, drive_goal, posture};

/// The platform's lift's limits (m) and its fastest (m/s).
const UPPER_M: f64 = 0.35;
const MAX_VELOCITY_M_S: f64 = 0.018;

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

/// The node with the lift at `lift_at` (m), once its first lift_states, so
/// every part reports, and its first base_states.
async fn reporting(lift_at: f64) -> (Rig, helpers::Wheels, Parts) {
    let (mut rig, wheels, parts) = Rig::start_with_lift_at(lift_at).await;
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

/// Wait for the base's newest base_states to report it standing, as a
/// move_lift's hold of the base reads it.
async fn standing(rig: &mut Rig) {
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
            if state.mode == "standing" {
                return;
            }
        }
    })
    .await
    .expect("the base stands");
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
            (pair[1][0] - pair[0][0]).abs() <= MAX_VELOCITY_M_S * 0.02 + 1e-12,
            "a step of {} m over one 20 ms tick",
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

/// A move_arm_joints goal of the left arm to Ready over `duration_s`.
fn left_arm_to_ready(duration_s: f64) -> move_arm_joints::GoalRequestData {
    move_arm_joints::GoalRequestData {
        arm_name: "left_arm".to_string(),
        joint_positions: posture("left_arm", states::READY)
            .try_into()
            .expect("seven joints"),
        duration_s,
        settle_tolerances_rad: [0.05; 7],
        settle_timeout_s: 5.0,
        contact_gap_m: 0.0,
    }
}

// During a move_lift an arm goal is refused in the lift's words, and during
// an arm goal a move_lift is refused naming the arm; during a drive_base a
// move_lift is refused precondition_failed (lift_motion :12).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lifts_goals_and_the_arms_and_the_bases_refuse_each_other() {
    let (mut rig, wheels, parts) = reporting(0.1).await;
    standing(&mut rig).await;
    parts.left_arm.took(1).await;
    let lifting = send_lift(&rig, &c4_goal()).await;
    assert!(lifting.refusal.is_none(), "{:?}", lifting.refusal);
    let arm = move_arm_joints::send_goal(
        &rig.harness,
        &left_arm_to_ready(1.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers");
    let refusal = arm.refusal.expect("an arm goal during a move_lift");
    assert_eq!(
        refusal.kind,
        move_arm_joints::FailureKind::PreconditionFailed
    );
    assert_eq!(
        refusal.message,
        "a goal of lift_motion runs on the lift: wait for it to end, then retry"
    );
    lifting
        .cancel_goal(ANSWER_BUDGET)
        .await
        .expect("the cancel answers");
    lifting.get_result(ANSWER_BUDGET).await.expect("a result");

    let arm = move_arm_joints::send_goal(
        &rig.harness,
        &left_arm_to_ready(30.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers");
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
/// lift_column_base_link at each lift end, Must 12's check
/// (b12-streams/must12-reach-1125.log): at lift 0, its ee_link2 0.0914 m deep,
/// and at 0.350 0.0197 m deep.
const LEFT_INTO_THE_COLUMN_AT_0: [f64; 7] = [
    -3.19719365234375,
    -2.575518235025149,
    -0.8952303359999999,
    1.8074369012911282,
    0.0462410217881295,
    0.24416395084205733,
    -0.06682214532871966,
];
const LEFT_INTO_THE_COLUMN_AT_0_35: [f64; 7] = [
    -2.964536181640625,
    -3.1671324035970128,
    -1.0641227519999998,
    0.1639952400785387,
    -1.0300697220135238,
    0.6467498546969647,
    -0.6960373702422143,
];

/// How far (m) below the stop distance the nearest pair may stand: the
/// governor's floor of one probe step.
const FLOOR_SLACK_M: f64 = 0.0005;

/// With the lift at `lift_at`, a move_arm_joints of the left arm toward
/// `into_the_column` stops where the governor holds it: the move does not
/// settle, the arm stops short of its target, and the nearest pair the
/// governor reports, the arm and `holding`, a link of the lift's column or
/// carriage, stays at least the stop distance apart and within the band
/// (criterion 17).
async fn the_governor_holds_the_left_arm_off_the_column(
    lift_at: f64,
    into_the_column: [f64; 7],
    holding: &str,
) {
    let (mut rig, _wheels, parts) = reporting(lift_at).await;
    parts.left_arm.took(1).await;
    let goal = move_arm_joints::send_goal(
        &rig.harness,
        &move_arm_joints::GoalRequestData {
            arm_name: "left_arm".to_string(),
            joint_positions: into_the_column,
            duration_s: 4.0,
            settle_tolerances_rad: [0.05; 7],
            settle_timeout_s: 1.0,
            contact_gap_m: 0.0,
        },
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers");
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let statuses = &mut rig.harness.emitted.collision_status_collision_status;
    let result = goal.get_result(ANSWER_BUDGET);
    tokio::pin!(result);
    let mut nearest = (f64::INFINITY, String::new(), String::new());
    let outcome = loop {
        tokio::select! {
            result = &mut result => break result.expect("a result").outcome,
            status = statuses.next() => {
                let status = status.expect("collision_status receive").expect("collision_status open");
                if status.distance < nearest.0 {
                    nearest = (status.distance, status.link_a, status.link_b);
                }
            }
        }
    };
    assert!(
        matches!(&outcome, move_arm_joints::ResultOutcome::Failed(failure) if failure.kind == move_arm_joints::FailureKind::Timeout),
        "the held move does not settle: {outcome:?}"
    );
    let (distance, link_a, link_b) = nearest;
    assert!(
        link_a == holding || link_b == holding,
        "the nearest pair is {holding}'s: {link_a} and {link_b}, {distance} m"
    );
    assert!(
        (helpers::D_STOP_M - FLOOR_SLACK_M..helpers::D_SAFE_M).contains(&distance),
        "the arm stops within the band, at least the stop distance from the column: \
         {distance} m"
    );
    let stood = parts.left_arm.positions.borrow().clone();
    let short_by = stood
        .iter()
        .zip(into_the_column)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0, f64::max);
    assert!(short_by > 0.05, "the arm reached the column: {stood:?}");
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_the_lifts_lowest_the_governor_holds_an_arm_off_the_column() {
    the_governor_holds_the_left_arm_off_the_column(
        0.0,
        LEFT_INTO_THE_COLUMN_AT_0,
        "lift_column_base_link",
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_the_lifts_highest_the_governor_holds_an_arm_off_the_column() {
    // On its way from Home toward the column at the lift's highest, the arm's
    // ee_link2 meets the carriage first, which the governor holds it off.
    the_governor_holds_the_left_arm_off_the_column(
        UPPER_M,
        LEFT_INTO_THE_COLUMN_AT_0_35,
        "lift_carriage_link",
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
    let arm = move_arm_joints::send_goal(
        &rig.harness,
        &left_arm_to_ready(1.0),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        ANSWER_BUDGET,
    )
    .await
    .expect("move_arm_joints answers");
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
    let lead = |leader: std::sync::Arc<leader_base::drive_setpoints::Publisher>| {
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(std::time::Duration::from_millis(50));
            loop {
                ticker.tick().await;
                let still = leader_base::drive_setpoints::Message {
                    frame: None,
                    timestamp: None,
                    linear_velocity: [0.0; 3],
                    angular_velocity: [0.0; 3],
                };
                if leader.publish(&still).await.is_err() {
                    return;
                }
            }
        })
    };
    let leading = lead(leader.clone());
    follow_state_reads(&mut drive_states, "following").await;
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
    let leading = lead(leader);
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
    assert_eq!(
        refusal.message,
        "left_arm: a goal of lift_motion runs on the lift: wait for it to end, then retry"
    );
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
