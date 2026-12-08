//! The lift on a clock the test steps: what describe_lift answers, move_lift's
//! refusals in lift_motion's order, alone and two at once, a move_lift before
//! the coordination loop's first tick, a move that completes with
//! lift_states, limb_states and the lift's transform at one time, the stops
//! of a move before and once the lift moved, a move sent on the result of the
//! last, a lift that stops short of its target, the refusals between the
//! lift's goals and the arms', the check before the lift moves and the guard
//! while it moves, the arms on a lift whose sensing falls silent, the silence
//! of a lift whose last state is stamped ahead of the clock, a grasp point a
//! leader holds while the lift runs, and the governor at both ends of the
//! lift.

use node_test_support::parameters::arms;
use node_test_support::{ANSWER_BUDGET, ns};
use peppygen::exposed_actions::lift_motion::move_lift::GoalRequestData;
use peppygen::fixtures::emitted_topics::collision_status::collision_status;
use peppygen::fixtures::emitted_topics::lift_state::lift_states;
use peppygen::fixtures::exposed_actions::lift_motion::move_lift;
use peppygen::fixtures::exposed_actions::limb_motion::{move_arm_joints, move_gripper};
use peppygen::fixtures::exposed_actions::postures::move_to_ready;
use peppygen::fixtures::exposed_services::lift_state::describe_lift;
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use peppygen::mock::pairings::leader_left_arm_pose::pose_states;

mod helpers;
use helpers::{
    ARM_SETTLE_TIMEOUT_S, ARM_SETTLE_TOLERANCE_RAD, LIMB_CANCEL_STEPS, MODEL, Moving, Node,
    OUTLASTS_THE_TEST_S, REACHED_M, Rig, STEP_NS, SentGoal, World, check_the_left_arm, distance,
    drive_goal, drive_stops_within, left_arm_goal, left_arm_outcome, left_arm_to_ready, left_ready,
    limiter_steps, start_left_arm_move, steps_in, steps_ns, steps_past, turning,
};

/// The platform's lift's limits (m) and its fastest (m/s).
const UPPER_M: f64 = 0.35;
const MAX_VELOCITY_M_S: f64 = 0.018;
/// The period of the loop that runs the arms and the lift (s).
const CONTROL_PERIOD_S: f64 = 1.0 / arms::CONTROL_RATE_HZ as f64;

/// How old (s) a measurement of the lift grows before the lift's position
/// sensing is silent (contracts-hub robot/lift_state.json5:10).
const LIFT_SILENCE_S: f64 = 0.5;
/// How old (s) the wheels' newest measurement grows before the base's
/// motion sensing is silent (contracts-hub robot/base_state.json5:14).
const BASE_SILENCE_S: f64 = 0.5;
/// How long (s) drive_link's leader streams past a setpoint that arrives
/// (pairings-hub robot/drive_link.json5:9).
const LEADER_WINDOW_S: f64 = 0.5;
/// How far back (s) from the newest base_states base_state's rest looks
/// (contracts-hub robot/base_state.json5:14).
const REST_WINDOW_S: f64 = 0.2;

/// How many steps a move_lift whose lift moved replies within once a cancel
/// ends it, from the cancel's answer: the loop reads the cancel on its next
/// tick and holds the lift where it measures, at most a tick's travel from
/// its command, since the lift's follower stands at each setpoint; the hold
/// replies once its command stands there, on that tick, or on the next when
/// the travel exceeds a tick's by a rounding.
const LIFT_CANCEL_STEPS: u32 = 2;

/// How many steps pass before drive_states carry what holds the base at the
/// rig's time: the base reads its holds as it publishes the states of each
/// step.
const HOLDS_SHOW_STEPS: u32 = 1;

/// move_lift's refusals while the lift's position sensing and the base's
/// motion sensing are silent, and while the base moves.
const LIFT_SILENT: &str = "the lift's position sensing is silent: retry once lift_states reports";
const BASE_SILENT: &str = "the base's motion sensing is silent: retry once base_states reports";
const BASE_MOVES: &str = "the base moves: wait until base_states reports it standing";
/// The refusal of a goal of an arm, and of a plan check, while a goal of
/// lift_motion runs.
const LIFT_GOAL_RUNS: &str =
    "a goal of lift_motion runs on the lift: wait for it to end, then retry";

/// The goal of the ticket's criterion 4: to 0.200 m as fast as the lift moves,
/// settled within 1 mm, lift_motion's margin, by the move's own time past its
/// planned end.
fn fastest_goal() -> GoalRequestData {
    GoalRequestData {
        joint_position: 0.200,
        duration_s: 0.0,
        settle_tolerance_m: 0.001,
        settle_timeout_s: 11.1,
    }
}

/// [`fastest_goal`]'s target over [`OUTLASTS_THE_TEST_S`]: a move that runs through two
/// waits at the host's pace.
fn running_goal() -> GoalRequestData {
    GoalRequestData {
        duration_s: OUTLASTS_THE_TEST_S,
        ..fastest_goal()
    }
}

/// The refusal of `goal`, which the node refuses.
async fn refusal_of(rig: &Rig, goal: &GoalRequestData) -> move_lift::Failure {
    rig.node
        .send_lift(goal)
        .await
        .refusal
        .expect("the node refuses the goal")
}

/// The refusal of [`fastest_goal`], which the node refuses, when `picks` picks
/// it.
async fn c4_refusal_where(
    rig: &Rig,
    picks: impl FnOnce(&move_lift::Failure) -> bool,
) -> Option<move_lift::Failure> {
    Some(refusal_of(rig, &fastest_goal()).await).filter(picks)
}

/// The node with the lift at `lift_at` (m), once base_states report the
/// base standing, as a move_lift's hold of the base reads it.
async fn standing_at(lift_at: f64) -> Rig {
    standing_with(helpers::params(), lift_at).await
}

/// [`standing_at`], the node's parameters `parameters`.
async fn standing_with(parameters: peppygen::Parameters, lift_at: f64) -> Rig {
    let mut rig = Rig::start_with(parameters, lift_at).await;
    rig.step_until(
        steps_in(REST_WINDOW_S),
        "base_states report the base standing",
        base_mode_is("standing"),
    )
    .await;
    rig
}

/// Whether the newest base_states report the base in the mode `mode`.
fn base_mode_is(mode: &str) -> impl FnMut(&World) -> Option<()> + '_ {
    move |world| (world.base().mode == mode).then_some(())
}

/// Step until drive_states tell the base's leader `follow_state`, which
/// holds at the rig's time.
async fn leader_reads(rig: &mut Rig, follow_state: &str) {
    rig.step_until(
        HOLDS_SHOW_STEPS,
        format!("drive_states read {follow_state}"),
        |world| (world.drive().follow_state == follow_state).then_some(()),
    )
    .await;
}

/// The first lift_states that `holds` picks: lift_states reports the lift
/// as of the limbs' states the loop has taken, which their listeners deliver
/// on the host's time, so the rig steps at the host's pace until it reads
/// one.
async fn lift_states_report(
    rig: &mut Rig,
    what: impl std::fmt::Display,
    holds: impl Fn(&lift_states::Message) -> bool,
) -> lift_states::Message {
    rig.pace_until(what, |world| {
        world
            .seen
            .lift_states
            .iter()
            .find(|state| holds(state))
            .cloned()
    })
    .await
}

/// Step at the host's pace until a lift_states reports the lift at
/// `position` (m), which its follower reports from the next step on.
async fn lift_reads(rig: &mut Rig, position: f64) {
    lift_states_report(
        rig,
        format!("lift_states report the lift at {position} m"),
        |state| state.joint_position == position,
    )
    .await;
}

/// How long (s) the node plans a move of the lift of `goal` from `from` (m)
/// over: the goal's duration, or its travel at the lift's fastest when that
/// is longer.
fn lift_plan_s(goal: &GoalRequestData, from: f64) -> f64 {
    ((goal.joint_position - from).abs() / MAX_VELOCITY_M_S).max(goal.duration_s)
}

/// Step at the host's pace until the lift's first command off `from` (m),
/// where it stood when its move was sent, and give that command's stamp
/// (ns): the loop takes a goal on a tick the host picks, judges the move
/// beside the loop, plans it on the tick the verdict lands on, a tick the
/// host picks too, and sends that command on the next.
async fn lift_leaves(rig: &mut Rig, from: f64) -> i64 {
    rig.pace_until("the lift's first command off its start", |world| {
        world.lift.stands_off(&[from])
    })
    .await
}

/// Send `goal`, a move of the lift off where its command stands that the
/// node accepts, and step at the host's pace until its first command off its
/// start ([`lift_leaves`]). The move runs over [`lift_plan_s`].
async fn start_lift_move(rig: &mut Rig, goal: &GoalRequestData) -> Moving<move_lift::GoalHandle> {
    let from = rig.world.lift.stands()[0];
    let sent = rig.node.send_lift(goal).await;
    assert!(sent.refusal.is_none(), "{:?}", sent.refusal);
    let first_ns = lift_leaves(rig, from).await;
    Moving::new(
        sent,
        first_ns,
        lift_plan_s(goal, from),
        goal.settle_timeout_s,
    )
}

/// The outcome of a move of the lift of `goal` ([`start_lift_move`],
/// [`Moving::outcome`]).
async fn lift_outcome(rig: &mut Rig, goal: &GoalRequestData) -> move_lift::ResultOutcome {
    start_lift_move(rig, goal).await.outcome(rig).await
}

// describe_lift answers the platform's lift before the robot is ready: its
// name, its joint, its limits, its three named states and its step, the
// least spacing between them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn describe_lift_answers_the_platforms_lift_before_the_robot_is_ready() {
    let (node, _pairings) = Node::boot().await;
    node.identify_as(MODEL).await;
    let lift = describe_lift::poll(&node.harness, ANSWER_BUDGET)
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
    node.shutdown().await;
}

// A move_lift sent before the coordination loop's first tick is refused
// resource_unavailable for the lift's silence, before the lift reports and
// while it reports (lift_motion :12): the admission reads the lift's silence
// as the loop judged it on its last tick, and before its first the loop
// judged nothing. The right arm stays silent, so the loop, which starts on
// the first state of each part, never ticks; the rig's first step publishes
// the wheels' state alone and gives the clock its first time, and the lift
// reports from the next.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_lift_before_the_loops_first_tick_is_refused_for_the_lifts_silence() {
    /// How many steps the lift reports on before the second goal.
    const LIFT_REPORTS: u32 = 2;
    let mut rig = Rig::boot(helpers::params(), 0.1).await;
    rig.world.right_arm.fall_silent();
    rig.step().await;
    let before_the_lift_reports = refusal_of(&rig, &fastest_goal()).await;
    for _ in 0..LIFT_REPORTS {
        rig.step().await;
    }
    // The second goal tells the loop's judgment from the lift's own stream
    // once the lift's listener has taken one of the lift's two states, which
    // nothing the node sends before the loop's first tick acknowledges: the
    // test assumes the listener takes a state within the two steps.
    let while_the_lift_reports = refusal_of(&rig, &fastest_goal()).await;
    for refusal in [before_the_lift_reports, while_the_lift_reports] {
        assert_eq!(
            (refusal.kind, refusal.message.as_str()),
            (move_lift::FailureKind::ResourceUnavailable, LIFT_SILENT)
        );
    }
    rig.shutdown().await;
}

// A target 0.002 m over the upper limit is rejected naming it and both
// limits; one 0.0005 m over runs at the limit and settles there; a duration
// of 61 s is rejected (criterion 6). The move at the limit runs from where
// the lift stands, so its command never leaves its start, and it completes
// on the tick the check's verdict lands on, a tick the host picks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn targets_past_the_margin_and_durations_past_60_s_are_rejected() {
    let mut rig = standing_at(UPPER_M).await;
    let over = rig
        .node
        .send_lift(&GoalRequestData {
            joint_position: UPPER_M + 0.002,
            ..fastest_goal()
        })
        .await;
    let refusal = over.refusal.expect("a target past the margin");
    assert_eq!(refusal.kind, move_lift::FailureKind::Rejected);
    assert!(
        refusal.message.contains("0.352") && refusal.message.contains("0 to 0.35 m"),
        "{}",
        refusal.message
    );
    let long = rig
        .node
        .send_lift(&GoalRequestData {
            duration_s: 61.0,
            ..fastest_goal()
        })
        .await;
    assert_eq!(
        long.refusal.expect("a duration over 60 s").kind,
        move_lift::FailureKind::Rejected
    );
    let within = rig
        .node
        .send_lift(&GoalRequestData {
            joint_position: UPPER_M + 0.0005,
            ..fastest_goal()
        })
        .await;
    assert!(within.refusal.is_none(), "{:?}", within.refusal);
    let outcome = rig.outcome_at_the_hosts_pace(&within).await;
    let move_lift::ResultOutcome::Completed(data) = outcome else {
        panic!("the move at the limit completes: {outcome:?}");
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
// time carry the lift's joint, lift_carriage_link on the column. The node
// sends the limb_states and the transforms of a time before its lift_states.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_lift_to_0_2_completes_and_reports_the_lift_at_the_limbs_times() {
    let mut rig = standing_at(0.0).await;
    let outcome = lift_outcome(&mut rig, &fastest_goal()).await;
    let move_lift::ResultOutcome::Completed(data) = outcome else {
        panic!("the move completes: {outcome:?}");
    };
    assert!((data.final_joint_position - 0.2).abs() <= 0.001, "{data:?}");
    for pair in rig.world.lift.taken().windows(2) {
        let step = pair[1].positions[0] - pair[0].positions[0];
        assert!(
            step.abs() <= MAX_VELOCITY_M_S * CONTROL_PERIOD_S + 1e-12,
            "a step of {step} m over one tick"
        );
    }
    let lift_state = lift_states_report(&mut rig, "a lift_states of the lift at 0.2 m", |state| {
        (state.joint_position - 0.2).abs() <= 0.001
    })
    .await;
    rig.step_until(0, "a limb_states of the lift_states' timestamp", |world| {
        world
            .seen
            .limb_states
            .iter()
            .any(|snapshot| snapshot.timestamp == lift_state.timestamp)
            .then_some(())
    })
    .await;
    let carriage = rig
        .step_until(
            0,
            "the transforms of the lift's joint at the lift_states' time",
            |world| {
                world
                    .seen
                    .transforms
                    .iter()
                    .filter(|message| message.timestamp == lift_state.timestamp)
                    .flat_map(|message| &message.transforms)
                    .find(|record| record.child_frame == "lift_carriage_link")
                    .cloned()
            },
        )
        .await;
    assert_eq!(carriage.frame, "lift_column_base_link");
    assert!(
        (carriage.position[2] - (0.53 + lift_state.joint_position)).abs() < 1e-9,
        "{carriage:?}"
    );
    rig.shutdown().await;
}

// A stop of a running move_lift whose command has not moved ends it
// cancelled for the stop and names the lift, and the lift's command stands
// where it stood through the stop and on the steps after its result; a
// move_lift sent on the result completes. The move runs to where the lift
// stands, so its command never leaves its start, over OUTLASTS_THE_TEST_S:
// it runs through the wait at the host's pace for the stop's answer. The
// loop ends the move on the tick that takes the stop, or, a goal yet to
// reach the loop, on the tick that takes the goal, each a tick the host
// picks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_before_the_lift_moved_cancels_the_move_and_the_next_runs() {
    /// How many steps after the result the test reads the lift's command on.
    const STEPS_AFTER: u32 = 3;
    let from = 0.1;
    let mut rig = standing_at(from).await;
    let goal = rig
        .node
        .send_lift(&GoalRequestData {
            joint_position: from,
            duration_s: OUTLASTS_THE_TEST_S,
            ..fastest_goal()
        })
        .await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    assert_eq!(rig.stop("the operator asked").await, ["lift"]);
    assert_eq!(
        rig.cancelled_at_the_hosts_pace(&goal).await,
        "stopped: the operator asked"
    );
    for _ in 0..STEPS_AFTER {
        rig.step().await;
    }
    let commands = rig.world.lift.taken();
    assert!(
        commands.iter().all(|command| command.positions[0] == from),
        "{commands:?}"
    );
    let outcome = lift_outcome(
        &mut rig,
        &GoalRequestData {
            joint_position: 0.1009,
            ..fastest_goal()
        },
    )
    .await;
    assert!(
        matches!(outcome, move_lift::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    rig.shutdown().await;
}

/// The outcome of a move of the left arm to `target` over `duration_s`,
/// which completes there.
async fn move_left_arm_to(rig: &mut Rig, target: [f64; 7], duration_s: f64) {
    let goal = left_arm_goal(target, duration_s, ARM_SETTLE_TIMEOUT_S);
    let outcome = left_arm_outcome(rig, &goal).await;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "the left arm reaches {target:?}: {outcome:?}"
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

/// The error reply of check_arm_move to a plan check of the left arm
/// ([`check_the_left_arm`]).
async fn check_refusal_of_the_left_arm(rig: &mut Rig) -> check_arm_move::Failure {
    match check_the_left_arm(rig).await {
        Ok(response) => panic!("an error reply, not {response:?}"),
        Err(e) => check_arm_move::Failure::of(&e)
            .unwrap_or_else(|| panic!("an error reply of check_arm_move, not {e}")),
    }
}

// During a move_lift an arm goal and a plan check of the arm are refused in
// the lift's words (limb_motion :162), and during an arm goal a move_lift is
// refused naming the arm; during a drive_base a move_lift is refused
// precondition_failed (lift_motion :12). The lift's move runs through the
// waits at the host's pace for its start and for the plan check's answer,
// and the arm's move and the drive each through the one for its start.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lifts_goals_and_the_arms_and_the_bases_refuse_each_other() {
    let mut rig = standing_at(0.1).await;
    let lifting = start_lift_move(&mut rig, &running_goal()).await;
    let arm = rig.node.send_arm(&left_arm_to_ready(1.0)).await;
    let refusal = arm.refusal.expect("an arm goal during a move_lift");
    assert_eq!(
        refusal.kind,
        move_arm_joints::FailureKind::PreconditionFailed
    );
    assert_eq!(refusal.message, LIFT_GOAL_RUNS);
    let check = check_refusal_of_the_left_arm(&mut rig).await;
    assert_eq!(
        (check.kind, check.message.as_str()),
        (
            check_arm_move::FailureKind::PreconditionFailed,
            LIFT_GOAL_RUNS
        )
    );
    lifting.goal.cancel().await;
    rig.cancelled_within(LIFT_CANCEL_STEPS, &lifting.goal).await;

    let arm = start_left_arm_move(&mut rig, &left_arm_to_ready(OUTLASTS_THE_TEST_S)).await;
    let refused = rig.node.send_lift(&fastest_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during an arm goal");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_arm: "),
        "{}",
        refusal.message
    );
    arm.goal.cancel().await;
    rig.cancelled_within(LIMB_CANCEL_STEPS, &arm.goal).await;

    let drive = rig
        .node
        .send_drive(&drive_goal(0.1, OUTLASTS_THE_TEST_S))
        .await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    turning(&mut rig).await;
    let refused = rig.node.send_lift(&fastest_goal()).await;
    assert_eq!(
        refused.refusal.expect("a move_lift during a drive").kind,
        move_lift::FailureKind::PreconditionFailed
    );
    drive.cancel().await;
    rig.cancelled_within(drive_stops_within(), &drive).await;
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

/// Read what arrives, the clock standing, until a collision_status of a
/// pair within the governor's band has arrived since the `reported_before`th
/// of the test: the node sent it before the move the governor held ended.
async fn reported_in_the_band(rig: &mut Rig, reported_before: usize) {
    rig.step_until(0, "a collision_status of a pair within the band", |world| {
        world.seen.collision_status[reported_before..]
            .iter()
            .any(|status| status.distance < arms::D_SAFE_M)
            .then_some(())
    })
    .await;
}

/// The nearest pair the governor reported in `statuses`: the distance (m)
/// and the two links.
fn nearest_of(statuses: &[collision_status::Message]) -> (f64, String, String) {
    statuses
        .iter()
        .min_by(|a, b| a.distance.total_cmp(&b.distance))
        .map(|status| {
            (
                status.distance,
                status.link_a.clone(),
                status.link_b.clone(),
            )
        })
        .expect("a collision_status")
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
        (arms::D_STOP_M - FLOOR_SLACK_M..arms::D_SAFE_M).contains(distance),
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
    let mut rig = Rig::start(lift_at).await;
    if let Some(start) = start {
        move_left_arm_to(&mut rig, start, 2.0).await;
    }
    let reported_before = rig.world.seen.collision_status.len();
    let outcome = left_arm_outcome(&mut rig, &left_arm_goal(into_the_column, 4.0, 1.0)).await;
    assert!(
        matches!(&outcome, move_arm_joints::ResultOutcome::Failed(failure) if failure.kind == move_arm_joints::FailureKind::Timeout),
        "the held move does not settle: {outcome:?}"
    );
    reported_in_the_band(&mut rig, reported_before).await;
    assert_held_off_the_column(&nearest_of(
        &rig.world.seen.collision_status[reported_before..],
    ));
    let stood = rig.world.left_arm.stands();
    assert!(
        short_of(stood, into_the_column),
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

/// The time (ns) of the loop's first tick on which it finds the lift silent
/// once its follower falls silent now: the tick more than lift_state's
/// silence past the lift's last state, which counts at its stamp.
fn lift_silent_from_ns(world: &World) -> i64 {
    world.lift.reported_last_ns() + steps_ns(steps_past(LIFT_SILENCE_S))
}

// The lift's follower falling silent mid-move fails the move
// resource_unavailable on the loop's first tick past lift_state's 0.5 s of
// silence, counted on the rig's clock from the follower's last state, and
// the lift's command stays where it was: the first setpoint once the
// follower reports again is the last one before the silence (lift_motion
// :13, :14).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lift_falling_silent_mid_move_fails_it_and_keeps_its_command() {
    let mut rig = standing_at(0.1).await;
    let lifting = start_lift_move(&mut rig, &fastest_goal()).await;
    rig.world.lift.fall_silent();
    let failed_ns = lift_silent_from_ns(&rig.world);
    let steps = rig.world.steps_to(failed_ns);
    let outcome = rig.outcome_on_the_tick(steps, &lifting.goal).await;
    let move_lift::ResultOutcome::Failed(failure) = outcome else {
        panic!("the silence fails the move: {outcome:?}");
    };
    assert_eq!(failure.kind, move_lift::FailureKind::ResourceUnavailable);
    rig.world.lift.report();
    // The loop sends a silent lift no setpoint, so each setpoint stamped at
    // or after the failure follows a state the lift reports again with,
    // which its listener delivers on the host's time; the node sends the
    // lift's setpoints in order, so the first of them shows each before it.
    let first_again = rig
        .pace_until(
            "a setpoint once the lift's follower reports again",
            |world| {
                world
                    .lift
                    .taken()
                    .iter()
                    .position(|command| command.at_ns >= failed_ns)
            },
        )
        .await;
    let taken = rig.world.lift.taken();
    assert_eq!(
        taken[first_again].positions,
        taken[first_again - 1].positions
    );
    rig.shutdown().await;
}

/// The settle tolerance (m) of a test of a lift that stops short of its
/// target, and how far (m) short it stops: outside that tolerance, and within
/// the most one tick sends, 0.18 mm, so the hold at the move's end stands the
/// command at the lift on the tick that ends the move.
const FINE_TOLERANCE_M: f64 = 0.0001;
const STOPS_SHORT_M: f64 = 0.00015;
const _: () = assert!(
    FINE_TOLERANCE_M < STOPS_SHORT_M && STOPS_SHORT_M < MAX_VELOCITY_M_S * CONTROL_PERIOD_S
);

// A lift that stops short of its target, outside the goal's settle tolerance,
// fails the move `timeout` once the goal's settle timeout passed after its
// planned end on the rig's clock (lift_motion :13). The plan's travel, 0.556 s
// at the lift's fastest, ends between two ticks, so the planned end lies
// before the first command on the target, the first tick at or past it, and
// the first tick past the settle timeout lies that timeout after that
// command.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_that_stops_short_of_its_target_fails_at_its_settle_timeout() {
    /// The goal's settle timeout (s).
    const SETTLE_TIMEOUT_S: f64 = 1.0;
    let from = 0.1;
    let target = GoalRequestData {
        joint_position: 0.11,
        duration_s: 0.0,
        settle_tolerance_m: FINE_TOLERANCE_M,
        settle_timeout_s: SETTLE_TIMEOUT_S,
    };
    let travel_s = lift_plan_s(&target, from);
    let travel_ns = (travel_s * 1e9).ceil() as i64;
    assert_ne!(
        travel_ns % STEP_NS,
        0,
        "the plan's travel ends between two ticks"
    );
    let stop_m = target.joint_position - STOPS_SHORT_M;
    let mut rig = standing_at(from).await;
    let lifting = start_lift_move(&mut rig, &target).await;
    rig.step_until(steps_in(travel_s), "the lift reaches its stop", |world| {
        (world.lift.stands()[0] >= stop_m).then_some(())
    })
    .await;
    rig.world.lift.report_at(vec![stop_m]);
    let on_target_ns = rig
        .step_until(
            steps_in(travel_s),
            "the lift's first command on its target",
            |world| {
                (world.lift.stands()[0] == target.joint_position).then(|| world.lift.took_last_ns())
            },
        )
        .await;
    let failed_ns = on_target_ns + steps_ns(steps_in(SETTLE_TIMEOUT_S));
    let steps = rig.world.steps_to(failed_ns);
    let outcome = rig.outcome_on_the_tick(steps, &lifting.goal).await;
    let move_lift::ResultOutcome::Failed(failure) = outcome else {
        panic!("the lift's stop fails the move: {outcome:?}");
    };
    assert_eq!(
        failure.kind,
        move_lift::FailureKind::Timeout,
        "{}",
        failure.message
    );
    rig.shutdown().await;
}

// A move_lift sent on a move_arm_joints' result runs, and so does a
// drive_base sent on that move_lift's result: each end frees every slot it
// held before its reply goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn goals_sent_on_a_result_find_their_slots_free() {
    let mut rig = standing_at(0.1).await;
    let outcome = left_arm_outcome(&mut rig, &left_arm_to_ready(1.0)).await;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    let outcome = lift_outcome(
        &mut rig,
        &GoalRequestData {
            joint_position: 0.1009,
            ..fastest_goal()
        },
    )
    .await;
    assert!(
        matches!(outcome, move_lift::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    let drive = rig.node.send_drive(&drive_goal(0.1, 0.2)).await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    rig.shutdown().await;
}

/// Send [`running_goal`], stepping at the host's pace while the node refuses it
/// for the leader's stream, until the node admits it, and give it with the
/// rig's time then (ns), which the admission read with the clock standing:
/// the stream ends more than drive_link's window after the base's loop took
/// the leader's last setpoint, which reaches it in real time.
async fn admitted_once_the_stream_ends(rig: &mut Rig) -> (move_lift::GoalHandle, i64) {
    rig.pace_until_asked(
        "the node admits a move_lift once the leader's stream ends",
        async |rig: &Rig| {
            let goal = rig.node.send_lift(&running_goal()).await;
            match &goal.refusal {
                None => Some((goal, rig.world.now_ns())),
                Some(refusal) if refusal.kind == move_lift::FailureKind::LeaderStreaming => None,
                Some(refusal) => panic!("refused once the stream ends: {refusal:?}"),
            }
        },
    )
    .await
}

// While the leader of drive_link streams, a move_lift is refused
// leader_streaming; a move_lift admitted once the stream ends holds the base
// from the leader, drive_states reading follower_goal, and once it ends the
// base follows its leader again (criterion 5). The leader's setpoints reach
// the base's loop in real time, and it streams through each wait at the
// host's pace; the admitted move runs through the one for its start.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_lift_and_the_leader_of_the_base_refuse_each_other() {
    let from = 0.1;
    let mut rig = standing_at(from).await;
    // The base moves on the leader's setpoints, so the node holds them, and
    // stands while the leader streams a rest.
    rig.world.lead_the_base(Some(0.1));
    rig.pace_until("base_states report the base moving", base_mode_is("moving"))
        .await;
    rig.world.lead_the_base(Some(0.0));
    rig.pace_until(
        "base_states report the base standing",
        base_mode_is("standing"),
    )
    .await;
    let refusal = refusal_of(&rig, &fastest_goal()).await;
    assert_eq!(refusal.kind, move_lift::FailureKind::LeaderStreaming);
    rig.world.lead_the_base(None);
    let last_setpoint_ns = rig.world.now_ns();

    let (lifting, admitted_ns) = admitted_once_the_stream_ends(&mut rig).await;
    // The base's loop takes the leader's last setpoint no sooner than the
    // clock reads the step before its stamp.
    let stream_ends_ns = last_setpoint_ns - STEP_NS + steps_ns(steps_past(LEADER_WINDOW_S));
    assert!(
        admitted_ns >= stream_ends_ns,
        "admitted at {admitted_ns} ns, before the stream ends at {stream_ends_ns} ns"
    );
    rig.world.lead_the_base(Some(0.0));
    leader_reads(&mut rig, "follower_goal").await;
    lift_leaves(&mut rig, from).await;
    lifting.cancel().await;
    rig.cancelled_within(LIFT_CANCEL_STEPS, &lifting).await;
    leader_reads(&mut rig, "following").await;
    rig.shutdown().await;
}

/// The grippers' opening rate (fraction of the travel per second) of a test
/// whose gripper goal runs through it: a travel of 0.4 takes 20 s.
const SLOW_GRIPPER_RATE_FRAC_S: f64 = 0.02;

/// The rig's parameters, the grippers opening at
/// [`SLOW_GRIPPER_RATE_FRAC_S`].
fn slow_gripper_params() -> peppygen::Parameters {
    peppygen::Parameters {
        max_gripper_rate_frac_s: SLOW_GRIPPER_RATE_FRAC_S,
        ..helpers::params()
    }
}

/// Send a move_gripper goal of the left gripper to 0.1 open, which the node
/// accepts, and step at the host's pace until the gripper's first setpoint
/// off where it stands: the loop takes the goal on a tick the host picks.
async fn start_left_gripper_move(rig: &mut Rig) -> move_gripper::GoalHandle {
    let from = rig.world.left_gripper.stands().to_vec();
    let gripping = rig
        .node
        .send_gripper(&move_gripper::GoalRequestData {
            gripper_name: "left_gripper".to_string(),
            opening: 0.1,
            max_effort: 0.0,
            settle_timeout_s: OUTLASTS_THE_TEST_S,
        })
        .await;
    assert!(gripping.refusal.is_none(), "{:?}", gripping.refusal);
    rig.pace_until("the left gripper's first setpoint", |world| {
        world.left_gripper.stands_off(&from)
    })
    .await;
    gripping
}

// During a move_lift a posture is refused naming its first arm, in the
// lift's words; during a gripper goal and during a posture a move_lift is
// refused naming the limb (lift_motion :12). The lift's move runs through
// the wait at the host's pace for its start; the grippers open slowly, so
// the gripper's goal runs 20 s, through the one for its start; and the
// posture runs OUTLASTS_THE_TEST_S. A posture ends once the coordination
// loop gives it the arms' grasp poses, on a tick the host picks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_lifts_goals_and_the_postures_and_the_grippers_refuse_each_other() {
    let mut rig = standing_with(slow_gripper_params(), 0.1).await;
    let to_ready = |duration_s| move_to_ready::GoalRequestData { duration_s };
    let lifting = start_lift_move(&mut rig, &running_goal()).await;
    let posture = rig.node.send_to_ready(&to_ready(1.0)).await;
    let refusal = posture.refusal.expect("a posture during a move_lift");
    assert_eq!(refusal.kind, move_to_ready::FailureKind::PreconditionFailed);
    assert_eq!(refusal.message, format!("left_arm: {LIFT_GOAL_RUNS}"));
    lifting.goal.cancel().await;
    rig.cancelled_within(LIFT_CANCEL_STEPS, &lifting.goal).await;

    let gripping = start_left_gripper_move(&mut rig).await;
    let refused = rig.node.send_lift(&fastest_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during a gripper goal");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_gripper: "),
        "{}",
        refusal.message
    );
    gripping.cancel().await;
    rig.cancelled_within(LIMB_CANCEL_STEPS, &gripping).await;

    let posture = rig.node.send_to_ready(&to_ready(OUTLASTS_THE_TEST_S)).await;
    assert!(posture.refusal.is_none(), "{:?}", posture.refusal);
    let refused = rig.node.send_lift(&fastest_goal()).await;
    let refusal = refused.refusal.expect("a move_lift during a posture");
    assert_eq!(refusal.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        refusal.message.starts_with("left_arm: "),
        "{}",
        refusal.message
    );
    posture.cancel().await;
    rig.cancelled_at_the_hosts_pace(&posture).await;
    rig.shutdown().await;
}

// Of two refusals that hold at once, the earlier in lift_motion's order
// refuses a move_lift (lift_motion :12): the base's silence before a goal of
// an arm, the lift's silence before the base's, a target past the margin
// before the lift's silence, and a value the goal does not take before a
// target past the margin. The lift falls silent at its command, so the arm's
// goal runs through the silences, and it runs OUTLASTS_THE_TEST_S
// through the wait at the host's pace for its start. No move of this lift
// takes over 60 s, 0.350 m at 0.018 m/s taking 19.4 s, so that refusal holds
// alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn of_two_refusals_of_the_values_and_the_silences_the_earlier_refuses() {
    let mut rig = standing_at(0.1).await;
    let arm = start_left_arm_move(&mut rig, &left_arm_to_ready(OUTLASTS_THE_TEST_S)).await;
    let by_the_arm = refusal_of(&rig, &fastest_goal()).await;
    assert!(
        by_the_arm.message.starts_with("left_arm: "),
        "{}",
        by_the_arm.message
    );

    // The base's control loop finds the wheels silent on its first step past
    // base_state's silence, which lies at most a step of its limiter after
    // the silence, and which it runs once it reads the clock on the host's
    // time.
    rig.world.wheels.fall_silent();
    let by_the_base = rig
        .step_until_asked(
            steps_in(BASE_SILENCE_S) + limiter_steps(1),
            "a refusal by the base's silence",
            async |rig: &Rig| {
                c4_refusal_where(rig, |refusal| {
                    refusal.kind != move_lift::FailureKind::PreconditionFailed
                })
                .await
            },
        )
        .await;
    assert_eq!(
        (by_the_base.kind, by_the_base.message.as_str()),
        (move_lift::FailureKind::ResourceUnavailable, BASE_SILENT)
    );

    rig.world.lift.fall_silent();
    let steps = rig.world.steps_to(lift_silent_from_ns(&rig.world));
    let by_the_lift = rig
        .asked_on_the_tick(
            steps,
            "a refusal by the lift's silence",
            async |rig: &Rig| c4_refusal_where(rig, |refusal| refusal.message != BASE_SILENT).await,
        )
        .await;
    assert_eq!(
        (by_the_lift.kind, by_the_lift.message.as_str()),
        (move_lift::FailureKind::ResourceUnavailable, LIFT_SILENT)
    );

    let past_the_margin = GoalRequestData {
        joint_position: UPPER_M + 0.002,
        ..fastest_goal()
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

    arm.goal.cancel().await;
    rig.cancelled_within(LIMB_CANCEL_STEPS, &arm.goal).await;
    rig.shutdown().await;
}

// Of two refusals that hold at once, the earlier in lift_motion's order
// refuses a move_lift (lift_motion :12): the base's motion before a goal of
// base_motion that holds the base, the leader of drive_link streaming before
// the base's motion, a goal of a gripper before the leader, and a goal of an
// arm before a goal of its gripper. The drive and the arm's move run
// OUTLASTS_THE_TEST_S, and the grippers open slowly, so the gripper's goal
// runs 20 s, through the waits at the host's pace for its start and for the
// arm's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn of_two_refusals_of_the_limbs_and_the_base_the_earlier_refuses() {
    let mut rig = standing_with(slow_gripper_params(), 0.1).await;

    let drive = rig
        .node
        .send_drive(&drive_goal(0.1, OUTLASTS_THE_TEST_S))
        .await;
    assert!(drive.refusal.is_none(), "{:?}", drive.refusal);
    rig.pace_until("base_states report the base moving", base_mode_is("moving"))
        .await;
    let by_the_motion = refusal_of(&rig, &fastest_goal()).await;
    assert_eq!(
        (by_the_motion.kind, by_the_motion.message.as_str()),
        (move_lift::FailureKind::PreconditionFailed, BASE_MOVES)
    );
    drive.cancel().await;
    rig.cancelled_within(drive_stops_within(), &drive).await;
    // The base comes to rest from the drive's speed within a step of its
    // limiter and its rest window, inside the drive's settle timeout, so the
    // drive ends once the base rests, which base_states report as standing.
    assert_eq!(rig.world.base().mode, "standing");

    rig.world.lead_the_base(Some(0.1));
    leader_reads(&mut rig, "following").await;
    rig.pace_until("base_states report the base moving", base_mode_is("moving"))
        .await;
    let by_the_leader = refusal_of(&rig, &fastest_goal()).await;
    assert_eq!(by_the_leader.kind, move_lift::FailureKind::LeaderStreaming);

    let gripping = start_left_gripper_move(&mut rig).await;
    let by_the_gripper = refusal_of(&rig, &fastest_goal()).await;
    assert_eq!(
        by_the_gripper.kind,
        move_lift::FailureKind::PreconditionFailed
    );
    assert!(
        by_the_gripper.message.starts_with("left_gripper: "),
        "{}",
        by_the_gripper.message
    );

    let arm = start_left_arm_move(&mut rig, &left_arm_to_ready(OUTLASTS_THE_TEST_S)).await;
    let by_the_arm = refusal_of(&rig, &fastest_goal()).await;
    assert_eq!(by_the_arm.kind, move_lift::FailureKind::PreconditionFailed);
    assert!(
        by_the_arm.message.starts_with("left_arm: "),
        "{}",
        by_the_arm.message
    );

    rig.world.lead_the_base(None);
    arm.goal.cancel().await;
    rig.cancelled_within(LIMB_CANCEL_STEPS, &arm.goal).await;
    gripping.cancel().await;
    rig.cancelled_within(LIMB_CANCEL_STEPS, &gripping).await;
    rig.shutdown().await;
}

/// How far (m) behind its command the lift's follower reports in a test of
/// a lift that lags its command.
const LAG_M: f64 = 0.002;

/// The factor by which the low-pass filter of the published velocities
/// carries its last value into a tick of no step, as control_core's
/// LowPassFilter sets it from its cutoff and the loop's period.
fn velocity_filter_carry() -> f64 {
    1.0 / (1.0 + CONTROL_PERIOD_S * std::f64::consts::TAU * arms::VELOCITY_FILTER_CUTOFF_HZ)
}

// A stop once the lift moved ends the move cancelled for the stop and names
// the lift, and the lift holds where it measures (criteria 5 and 11,
// lift_motion :14): its command steps from the last of the plan to the
// position the lift measured at the stop and stays there, the move replies
// on the tick its command stands there with that position, and each step of
// the hold asks the filtered rate of no step, the last velocity carried by
// the filter's factor a tick. The lift reports short of its command, so the
// move runs on through its settle timeout of OUTLASTS_THE_TEST_S, through
// the wait at the host's pace for the stop's answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_once_the_lift_moved_holds_it_where_it_measures() {
    /// How many setpoints of the hold after the reply the test reads.
    const HELD_SETPOINTS: u32 = 3;
    /// The ticks a hold takes past whole ticks of its travel: one, for a
    /// distance a rounding puts past a whole number of ticks' travel.
    const ROUNDING_TICKS: u32 = 1;
    let mut rig = standing_at(0.1).await;
    let lifting = start_lift_move(
        &mut rig,
        &GoalRequestData {
            settle_timeout_s: OUTLASTS_THE_TEST_S,
            ..fastest_goal()
        },
    )
    .await;
    rig.step_until(
        steps_in(LAG_M / MAX_VELOCITY_M_S),
        "the lift's command rises by the lag",
        |world| (world.lift.stands()[0] >= 0.1 + LAG_M).then_some(()),
    )
    .await;
    let measured = rig.world.lift.stands()[0] - LAG_M;
    rig.world.lift.report_at(vec![measured]);
    lift_reads(&mut rig, measured).await;
    assert_eq!(rig.stop("the operator asked").await, ["lift"]);
    // The hold steps the command back to the lift by the most a tick sends.
    let held_back_s = (rig.world.lift.stands()[0] - measured) / MAX_VELOCITY_M_S;
    rig.step_until(
        steps_in(held_back_s) + ROUNDING_TICKS,
        "the hold's command stands at the measured position",
        |world| (world.lift.stands()[0] == measured).then_some(()),
    )
    .await;
    let outcome = rig.outcome_within(0, &lifting.goal).await;
    let move_lift::ResultOutcome::Cancelled { reason, data } = outcome else {
        panic!("the stop cancels the move: {outcome:?}");
    };
    assert_eq!(reason, "stopped: the operator asked");
    assert_eq!(data.final_joint_position, measured);

    let replied = rig.world.lift.taken().len();
    for _ in 0..HELD_SETPOINTS {
        rig.step().await;
    }
    let taken = rig.world.lift.taken();
    assert_eq!(taken.len(), replied + HELD_SETPOINTS as usize);
    let commands: Vec<f64> = taken.iter().map(|command| command.positions[0]).collect();
    let rates: Vec<f64> = taken.iter().map(|command| command.velocities[0]).collect();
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
// move of an arm running to its end (limb_motion :17): the lift stands
// where the loop commands it, so the arm's frame holds. The loop finds the
// lift silent on its first tick past lift_state's 0.5 s from the lift's last
// state, early in the arm's move of 5 s, which then stands short of its
// target.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_falling_silent_at_its_command_leaves_an_arm_move_running() {
    let mut rig = Rig::start(0.1).await;
    let moving = start_left_arm_move(&mut rig, &left_arm_to_ready(5.0)).await;
    rig.world.lift.fall_silent();
    let steps = rig.world.steps_to(lift_silent_from_ns(&rig.world));
    let by_the_lift = rig
        .asked_on_the_tick(
            steps,
            "a refusal by the lift's silence",
            async |rig: &Rig| {
                c4_refusal_where(rig, |refusal| {
                    refusal.kind == move_lift::FailureKind::ResourceUnavailable
                })
                .await
            },
        )
        .await;
    assert_eq!(by_the_lift.message, LIFT_SILENT);
    let stood = rig.world.left_arm.stands();
    assert!(
        short_of(stood, left_ready()),
        "the arm's move still runs while the lift is silent: {stood:?}"
    );
    let outcome = moving.outcome(&mut rig).await;
    assert!(
        matches!(outcome, move_arm_joints::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    rig.shutdown().await;
}

// A lift whose follower's last state is stamped ahead of the runtime clock
// is silent 0.5 s after that state arrives, as lift_state counts a
// measurement, and refuses a move_lift for its silence. The state counts at
// its arrival, the tick that takes it from its listener, a tick the host
// picks, so the rig steps at the host's pace until the node refuses a
// move_lift for the silence. The stamp lies OUTLASTS_THE_TEST_S ahead of the
// clock, and the arm's goal, which refuses each move_lift until the lift is
// silent, runs OUTLASTS_THE_TEST_S, each through that wait.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_silent_after_a_last_state_stamped_ahead_refuses_a_move_lift() {
    let mut rig = Rig::start(0.1).await;
    let arm = rig
        .node
        .send_arm(&left_arm_to_ready(OUTLASTS_THE_TEST_S))
        .await;
    assert!(arm.refusal.is_none(), "{:?}", arm.refusal);
    rig.world
        .lift
        .fall_silent_after_a_state_stamped(steps_ns(steps_in(OUTLASTS_THE_TEST_S)));
    let by_the_lift = rig
        .pace_until_asked("a refusal by the lift's silence", async |rig: &Rig| {
            c4_refusal_where(rig, |refusal| {
                refusal.kind == move_lift::FailureKind::ResourceUnavailable
            })
            .await
        })
        .await;
    assert_eq!(by_the_lift.message, LIFT_SILENT);
    rig.shutdown().await;
}

/// How far (m) past the governor's stop distance from its command the lift
/// reports before it falls silent.
const PAST_THE_STOP_DISTANCE_M: f64 = 0.001;
/// How far (rad) in each joint behind its command the left arm's follower
/// reports, so the joints the arm measures are none of its setpoints.
const ARM_LAG_RAD: f64 = 0.01;

// The lift's sensing falling silent with the lift the governor's stop
// distance or farther from its command fails a move of an arm attempt_failed
// naming the lift's silence, and the arm holds at the joints it measured
// (limb_motion :14, :17): the arm's follower reports joints a lag
// behind its command, the loop fails the move on its first tick past
// lift_state's 0.5 s from the lift's last state, and from the tick after it,
// the lift reporting again, each setpoint of the arm stands at the joints
// its follower reports, short of the move's target. The move runs
// OUTLASTS_THE_TEST_S through the waits at the host's pace for its start and
// for the lift_states of the lift away from its command.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lift_falling_silent_away_from_its_command_fails_an_arm_move_and_holds_the_arm() {
    /// How many setpoints of the arm's hold the test reads.
    const HELD_SETPOINTS: u32 = 5;
    let mut rig = Rig::start(0.1).await;
    let moving = start_left_arm_move(&mut rig, &left_arm_to_ready(OUTLASTS_THE_TEST_S)).await;
    let measured: Vec<f64> = rig
        .world
        .left_arm
        .stands()
        .iter()
        .map(|joint| joint - ARM_LAG_RAD)
        .collect();
    rig.world.left_arm.report_at(measured.clone());
    let away = 0.1 + arms::D_STOP_M + PAST_THE_STOP_DISTANCE_M;
    rig.world.lift.report_at(vec![away]);
    lift_reads(&mut rig, away).await;
    rig.world.lift.fall_silent();
    let failed_ns = lift_silent_from_ns(&rig.world);
    let steps = rig.world.steps_to(failed_ns);
    let outcome = rig.outcome_on_the_tick(steps, &moving.goal).await;
    let move_arm_joints::ResultOutcome::Failed(failure) = outcome else {
        panic!("the lift's silence fails the move: {outcome:?}");
    };
    assert_eq!(
        (failure.kind, failure.message.as_str()),
        (
            move_arm_joints::FailureKind::AttemptFailed,
            "the lift's position sensing fell silent with the lift away from its command: the \
             arm holds where it stands"
        )
    );
    rig.world.lift.report();
    for _ in 0..HELD_SETPOINTS {
        rig.step().await;
    }
    let arm = &rig.world.left_arm;
    let held = arm.stands();
    let after_the_failure: Vec<&[f64]> = arm
        .taken()
        .iter()
        .filter(|setpoint| setpoint.at_ns > failed_ns)
        .map(|setpoint| setpoint.positions.as_slice())
        .collect();
    assert_eq!(after_the_failure.len(), HELD_SETPOINTS as usize);
    assert!(
        after_the_failure.iter().all(|setpoint| *setpoint == held),
        "the arm holds: {after_the_failure:?}"
    );
    assert_eq!(held, measured, "the arm holds at the joints it measured");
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
/// while the lift runs: the lift's travel over a few ticks, 0.18 mm a tick,
/// between the measurement the arm's command is solved on and the one its
/// pose is reported on.
const HELD_POSE_TOLERANCE_M: f64 = 0.002;
/// How far (m) a pose_states with the lift at rest may stand from the grasp
/// point the robot's model puts at the positions the arm and the lift
/// reported as of its time.
const AT_REST_TOLERANCE_M: f64 = 1e-6;
/// How far (m) off the held grasp point the leader first leads the arm: ten
/// times [`REACHED_M`], so a pose_states at the held point stands outside
/// the reach of that lead.
const LEAD_OFF_M: f64 = 10.0 * REACHED_M;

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

/// Assert that `state`, a pose_states of the left arm with the lift at rest,
/// stands where the robot's model puts the grasp point of the positions that
/// the left arm's follower and the lift's reported as of the state's time.
/// The lift is at rest when its newest report stands at its newest setpoint.
fn assert_at_the_models_grasp_point(state: &pose_states::Message, world: &World) {
    assert_eq!(
        world.lift.reported_as_of(world.now_ns()),
        world.lift.stands(),
        "the lift's newest report stands off its newest setpoint: \
         assert_at_the_models_grasp_point needs the lift at rest"
    );
    let at_ns = ns(state.timestamp);
    let joints = world.left_arm.reported_as_of(at_ns);
    let lift = world.lift.reported_as_of(at_ns)[0];
    let (at, _) = left_grasp_pose(joints, lift);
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
// positions the arm and the lift reported as of the pose_states' time. The
// leader first leads the arm LEAD_OFF_M off the held point, then back to
// it, so the arm follows the leader's stream before the stroke starts. The
// stroke settles within 2 s of its planned end: the loop takes every tick of
// the rig's clock, so the lift's command stands on its target at that end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_grasp_point_stays_where_it_stands_while_the_lift_runs() {
    let mut rig = standing_with(
        peppygen::Parameters {
            upstream_mode: "pose".to_string(),
            ..helpers::params()
        },
        0.0,
    )
    .await;
    move_left_arm_to(&mut rig, LEFT_HOLDING_START, 2.0).await;
    let (held, orientation) = left_grasp_pose(&LEFT_HOLDING_START, 0.0);
    rig.left_grasp_point_reaches([held[0], held[1], held[2] + LEAD_OFF_M], orientation)
        .await;
    let at_the_lowest = rig.left_grasp_point_reaches(held, orientation).await;
    assert_at_the_models_grasp_point(&at_the_lowest, &rig.world);

    let stroke = GoalRequestData {
        joint_position: UPPER_M,
        duration_s: 0.0,
        settle_tolerance_m: 0.001,
        settle_timeout_s: 2.0,
    };
    let relayed_before = rig.world.seen.left_pose_states.len();
    let outcome = lift_outcome(&mut rig, &stroke).await;
    assert!(
        matches!(outcome, move_lift::ResultOutcome::Completed(_)),
        "the stroke completes: {outcome:?}"
    );
    // pose_states run through the stroke: the stroke completes once the lift
    // reports within its settle tolerance of its target, and the loop relays
    // the arm's pose at the stamp of the arm's newest state it has taken,
    // which its listener delivers on the host's time.
    rig.pace_until("a pose_states of the lift at the stroke's end", |world| {
        world.seen.left_pose_states[relayed_before..]
            .iter()
            .any(|state| {
                world.lift.reported_as_of(ns(state.timestamp))[0]
                    >= UPPER_M - stroke.settle_tolerance_m
            })
            .then_some(())
    })
    .await;
    for state in &rig.world.seen.left_pose_states[relayed_before..] {
        let off = distance(state.position, held);
        assert!(
            off <= HELD_POSE_TOLERANCE_M,
            "the grasp point stands {off} m off the held point with the lift at {} m",
            rig.world.lift.reported_as_of(ns(state.timestamp))[0]
        );
    }

    let at_the_highest = rig.left_grasp_point_reaches(held, orientation).await;
    assert_at_the_models_grasp_point(&at_the_highest, &rig.world);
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
// :10, :13, :14). The check's verdict fails the move on the tick it lands
// on, a tick the host picks, before the move's plan starts.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_check_before_the_lift_moves_fails_a_lowering_onto_the_column() {
    let mut rig = standing_at(UPPER_M).await;
    move_left_arm_to(&mut rig, LEFT_OVER_THE_COLUMN, 2.0).await;
    let goal = rig.node.send_lift(&lowering_goal()).await;
    assert!(goal.refusal.is_none(), "{:?}", goal.refusal);
    let outcome = rig.outcome_at_the_hosts_pace(&goal).await;
    let move_lift::ResultOutcome::Failed(failure) = outcome else {
        panic!("the check fails the move: {outcome:?}");
    };
    assert_eq!(
        failure.kind,
        move_lift::FailureKind::Unreachable,
        "{}",
        failure.message
    );
    assert!(
        rig.world
            .lift
            .taken()
            .iter()
            .all(|command| command.positions[0] == UPPER_M),
        "the command stands where it stood: {:?}",
        rig.world.lift.taken()
    );
    rig.shutdown().await;
}

/// How long (s) the leader of the left arm takes from Home to its pose over
/// the column: of the 1.8 s the lift takes from its highest to the band, so
/// the arm stands over the column, a step of the leader a step of the lift,
/// with the lift 0.018 m down, above the band.
const LEAD_S: f64 = 1.0;

// The lift lowers with the arms clear, its check passed, and a joint_link
// leader then brings the left arm over the column's fixed stage, into the
// lift's way (lift_motion :9, :10): the guard judges each command of the lift
// as it judges an arm's, so as the column nears the lift's steps shrink below
// its full step in the band, the guard holds it off the column at the stop
// distance, and the goal ends `timeout` with the lift short of its target.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_leader_bringing_an_arm_into_the_lifts_way_holds_the_lift_at_the_stop_distance() {
    let mut rig = standing_at(UPPER_M).await;
    let lowering = start_lift_move(&mut rig, &lowering_goal()).await;
    rig.world.lead_the_left_arm(
        helpers::home("left_arm").try_into().expect("seven joints"),
        LEFT_OVER_THE_COLUMN,
        steps_in(LEAD_S),
    );
    let reported_before = rig.world.seen.collision_status.len();
    let outcome = lowering.outcome(&mut rig).await;
    let move_lift::ResultOutcome::Failed(failure) = outcome else {
        panic!("the held lift does not settle: {outcome:?}");
    };
    assert_eq!(
        failure.kind,
        move_lift::FailureKind::Timeout,
        "{}",
        failure.message
    );
    reported_in_the_band(&mut rig, reported_before).await;
    assert_held_off_the_column(&nearest_of(
        &rig.world.seen.collision_status[reported_before..],
    ));
    let commands: Vec<f64> = rig
        .world
        .lift
        .taken()
        .iter()
        .map(|command| command.positions[0])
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
    rig.shutdown().await;
}
