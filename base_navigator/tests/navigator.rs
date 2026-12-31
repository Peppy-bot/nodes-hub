//! The navigator booted in-process on a simulated clock the test ticks,
//! against a mock base of drive_link that executes its setpoints through
//! base_state's limiter, cameras and 2-D lidars that render boxes, and a fake
//! room_map: the refusals of a goal in base_navigation's order, the drives
//! around what the cameras see, the 2-D lidar's grid, the recoveries, a plan
//! held across steps, the replacement, the cancels and the holds, the release
//! burst after an ending, the silences, the start-over of the odometry, a clock
//! that lags the messages or leaps, and the navigations in map on room_map's
//! loaded map, their refusals and their endings, compute_path,
//! navigate_through_poses and follow_path, each judged on the node's own
//! clock.

mod helpers;

use std::f64::consts::{FRAC_PI_2, PI};
use std::time::{Duration, SystemTime};

use control_core::drive_link::{FLEET_HOLD_CAUSES, FollowState};
use control_core::test_support::{keep_the_log, logged_with};
use helpers::mock_base::{MockBase, ModeReport, Planar};
use helpers::outcome;
use helpers::room_map::{FakeMap, FakeZone, MAP_FRAME, RoomState};
use helpers::scene::{Box3, DepthLens, Scene, pit};
use helpers::*;
use peppygen::consumed_services::room_map::get_map_state;
use peppygen::exposed_actions::base_navigation::navigate_to_pose::GoalTarget;
use peppygen::fixtures::exposed_actions::base_navigation::{
    back_up, compute_path, drive_on_heading, follow_path, navigate_through_poses, navigate_to_pose,
    spin,
};
use peppygen::fixtures::exposed_services::base_navigation::get_grid;

use navigate_to_pose::{FailureKind, GoalRequestData};

/// A box ahead of the base, its near face 1.0 m out: 0.3 m deep, 0.6 m wide
/// and 0.4 m tall, which the front camera sees from where the base starts.
const BOX_AHEAD: Box3 = Box3::new([1.0, -0.3, 0.0], [1.3, 0.3, 0.4]);

/// A goal 0.7 m behind [`BOX_AHEAD`].
const BEHIND_THE_BOX: [f64; 2] = [2.0, 0.0];

/// A goal 0.1 m before [`BOX_AHEAD`]'s near face: within the padded
/// footprint's inscribed radius, 0.21 m, of it.
const AT_THE_BOX: [f64; 2] = [0.9, 0.0];

/// The side of a cell of the tests' grid (m).
const CELL_M: f64 = 0.05;

/// What a goal refused with not_localized tells its caller to call, as
/// base_navigation asks.
const TO_LOCALIZE: &str = "load_map, then set_initial_pose or reinitialize_global_localization";

/// drive_link's silence after which a base's drive_states count as stopped (s).
const DRIVE_LINK_SILENCE_S: f64 = 0.5;

/// How many steps a test leaves a source silent before a goal: twice the
/// larger of the source timeout and drive_link's silence, so the node's clock
/// has passed both whichever tick it read last when the goal arrives.
fn silent_steps() -> usize {
    helpers::mock_base::steps_in(2.0 * params().source_timeout_s.max(DRIVE_LINK_SILENCE_S))
}

/// The goal of a pen, inside it, 0.45 m from each wall.
const PEN_GOAL: [f64; 2] = [1.6, 0.0];

/// A closed pen of walls 0.2 m tall around [`PEN_GOAL`], its front wall
/// first, low enough for a camera to see over the front wall to the back one.
fn pen() -> Vec<Box3> {
    vec![
        Box3::new([1.1, -0.5, 0.0], [1.15, 0.5, 0.2]),
        Box3::new([2.05, -0.5, 0.0], [2.1, 0.5, 0.2]),
        Box3::new([1.1, -0.5, 0.0], [2.1, -0.45, 0.2]),
        Box3::new([1.1, 0.45, 0.0], [2.1, 0.5, 0.2]),
    ]
}

/// A navigation to `point` in odom heading +x, as [`goal`] gives it.
fn to(point: [f64; 2]) -> GoalRequestData {
    goal(point[0], point[1])
}

/// A wall across the way 0.1 m deep and 4.8 m wide, `gap_m` ahead of the
/// front edge of `base`, which heads along +x.
fn wall_ahead_of(base: &MockBase, gap_m: f64) -> Box3 {
    let front = base.truth.x + FOOTPRINT[0][0];
    Box3::new([front + gap_m, -2.4, 0.0], [front + gap_m + 0.1, 2.4, 0.4])
}

/// Asserts that `message` holds each of `parts`.
fn assert_names(message: &str, parts: &[&str]) {
    for part in parts {
        assert!(message.contains(part), "{message:?} does not name {part:?}");
    }
}

/// The steps of a goal in flight up to the one that ends it, and the
/// setpoints streamed from that step on: the release burst after it, if any.
async fn ending(rig: &mut Rig) -> (Vec<StepSeen>, Vec<(i64, Setpoint)>) {
    let ran = rig.run_until_ended().await;
    let after = rig.burst_after(ended_ns(&ran)).await;
    (ran, after)
}

/// The time of the last of `steps`, the one that ended a goal.
fn ended_ns(steps: &[StepSeen]) -> i64 {
    steps.last().expect("the step that ended the goal").at_ns
}

/// Asserts that `after`, the setpoints streamed from `ended_ns` on, at which
/// a goal ended, are the release burst: zero velocity until at least 3
/// setpoints and 0.25 s of the clock from the ending, then nothing.
fn assert_release_burst(ended_ns: i64, after: &[(i64, Setpoint)]) {
    assert!(
        after.iter().all(|(_, setpoint)| is_zero(setpoint)),
        "the burst streams zero velocity: {after:?}"
    );
    let completes = |index: usize| index + 1 >= 3 && after[index].0 - ended_ns >= 250_000_000;
    let done = (0..after.len())
        .find(|&index| completes(index))
        .unwrap_or_else(|| panic!("the burst streams 3 setpoints over 0.25 s: {after:?}"));
    assert_eq!(
        done + 1,
        after.len(),
        "nothing streams after the burst: {after:?}"
    );
}

/// Asserts that `streamed` holds no setpoint.
fn assert_streams_nothing(streamed: &[(i64, Setpoint)], when: &str) {
    assert!(
        streamed.is_empty(),
        "{when}: the node streamed {streamed:?}"
    );
}

/// The setpoints of `steps` that arrived, by stamp.
fn setpoints(rig: &Rig, steps: &[StepSeen]) -> Vec<Setpoint> {
    steps
        .iter()
        .filter_map(|step| rig.world.setpoint_at(step.at_ns).cloned())
        .collect()
}

/// Step until the base rests, at most `steps` steps.
async fn until_at_rest(rig: &mut Rig, steps: usize) {
    for _ in 0..steps {
        if rig.world.base.rests() {
            return;
        }
        rig.step().await;
    }
    assert!(
        rig.world.base.rests(),
        "the base rests: {:?}",
        rig.world.base.velocity
    );
}

// ---------------------------------------------------------------------------
// The refusals of a goal, in base_navigation's order.
// ---------------------------------------------------------------------------

/// The goal can spend any number of polls reaching the node. Start ticking
/// once admission has set its deadline on the simulated clock.
async fn base_timeout_refusal(rig: &mut Rig) -> navigate_to_pose::Failure {
    let target = goal(1.0, 0.0);
    let sent = navigate_to_pose::send_goal(&rig.harness, &target, FEEDBACK_KEPT, ANSWER_BUDGET);
    tokio::pin!(sent);
    let deadline = tokio::select! {
        biased;
        deadline = rig.world.lock.until_base_wait() => deadline,
        _ = &mut sent => panic!("the goal must wait for the base"),
    };
    assert_eq!(deadline, rig.world.now_ns + source_timeout_ns());
    rig.world
        .answer_stepping(&rig.harness.clock, sent)
        .await
        .refusal
        .expect("the node refuses the goal without the base")
}

// A goal that arrives before any drive_states waits up to the source
// timeout on the node's clock, then is refused with resource_unavailable
// naming what it waited for.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_before_any_drive_states_waits_the_source_timeout_then_is_refused() {
    let mut rig = Rig::booted(params(), Scene::open(), &[FRONT]).await;
    rig.world.base_reports = false;
    rig.answer_describe_base(measured());
    let sent_ns = rig.world.now_ns;
    let refusal = base_timeout_refusal(&mut rig).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["no drive_states arrived", &source_timeout_named()],
    );
    assert!(
        rig.world.now_ns - sent_ns >= source_timeout_ns(),
        "the wait ran on the node's clock up to the source timeout"
    );
    rig.shutdown().await;
}

// A goal whose describe_base read does not answer within
// source_timeout_s is refused with resource_unavailable.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_whose_describe_base_read_does_not_answer_in_the_source_timeout_is_refused() {
    let mut rig = Rig::booted(params(), Scene::open(), &[FRONT]).await;
    // The first drive_states arrives and describe_base is asked, never to
    // answer.
    rig.step().await;
    let sent_ns = rig.world.now_ns;
    let refusal = base_timeout_refusal(&mut rig).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["describe_base did not answer", &source_timeout_named()],
    );
    assert!(rig.world.now_ns - sent_ns >= source_timeout_ns());
    rig.shutdown().await;
}

// A goal for a base whose describe_base names commanded odometry is
// refused with precondition_failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_for_a_base_of_commanded_odometry_is_refused_precondition_failed() {
    let mut rig = Rig::start_with(
        params(),
        Scene::open(),
        &[FRONT],
        base_answer(LIMITS, "commanded"),
    )
    .await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed, "{refusal:?}");
    assert_names(&refusal.message, &["commanded odometry"]);
    rig.shutdown().await;
}

// Goals with a max_speed_m_s of the placeholder 0, of -0.1, one above
// describe_base's linear_limits along x and one between 0 and the deadband, a
// tolerance of 0, a NaN, an orientation that is no unit quaternion and a
// target off the floor plane are refused with rejected, each message naming
// the value, that of the placeholder saying to leave it out.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn goals_with_a_value_the_navigator_does_not_take_are_refused_rejected() {
    let mut rig = Rig::start(Scene::open()).await;
    let cases = [
        (
            GoalRequestData {
                max_speed_m_s: Some(0.0),
                ..goal(1.0, 0.0)
            },
            "`max_speed_m_s` must be above 0, got 0: leave it out for describe_base's limits alone",
        ),
        (
            GoalRequestData {
                max_speed_m_s: Some(-0.1),
                ..goal(1.0, 0.0)
            },
            "max_speed_m_s",
        ),
        (
            GoalRequestData {
                max_speed_m_s: Some(LIMITS.max_linear_m_s + 0.01),
                ..goal(1.0, 0.0)
            },
            "max_speed_m_s",
        ),
        (
            GoalRequestData {
                max_speed_m_s: Some(LIMITS.linear_deadband_m_s / 2.0),
                ..goal(1.0, 0.0)
            },
            "deadband",
        ),
        (
            GoalRequestData {
                position_tolerance_m: 0.0,
                ..goal(1.0, 0.0)
            },
            "position_tolerance_m",
        ),
        (
            GoalRequestData {
                orientation_tolerance_rad: 0.0,
                ..goal(1.0, 0.0)
            },
            "orientation_tolerance_rad",
        ),
        (
            GoalRequestData {
                max_speed_m_s: Some(f64::NAN),
                ..goal(1.0, 0.0)
            },
            "max_speed_m_s",
        ),
        (
            GoalRequestData {
                target: GoalTarget {
                    position: [f64::NAN, 0.0, 0.0],
                    ..in_odom(1.0, 0.0, 0.0)
                },
                ..goal(1.0, 0.0)
            },
            "the target",
        ),
        (
            GoalRequestData {
                target: GoalTarget {
                    orientation: [0.0, 0.0, 0.0, 2.0],
                    ..in_odom(1.0, 0.0, 0.0)
                },
                ..goal(1.0, 0.0)
            },
            "the target",
        ),
        (
            GoalRequestData {
                target: GoalTarget {
                    position: [1.0, 0.0, 0.1],
                    ..in_odom(1.0, 0.0, 0.0)
                },
                ..goal(1.0, 0.0)
            },
            "send a target in odom or the robot frame",
        ),
    ];
    for (data, names) in &cases {
        let refusal = rig.refusal(data).await;
        assert_eq!(refusal.kind, FailureKind::Rejected, "{data:?}: {refusal:?}");
        assert_names(&refusal.message, &[*names]);
    }
    rig.shutdown().await;
}

// A goal outside the grid centered on the base is refused with rejected,
// the message naming the grid's half side, and one inside it is accepted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_outside_the_grid_centered_on_the_base_is_refused_rejected() {
    let mut rig = Rig::start(Scene::open()).await;
    for (x, y) in [
        (grid_half_side_m() + 0.1, 0.0),
        (0.0, -grid_half_side_m() - 0.1),
    ] {
        let refusal = rig.refusal(&goal(x, y)).await;
        assert_eq!(
            refusal.kind,
            FailureKind::Rejected,
            "({x}, {y}): {refusal:?}"
        );
        assert_names(
            &refusal.message,
            &["outside the grid", "2.5 m", "send a nearer target"],
        );
    }
    let inside = rig.send_when_ready(&goal(2.0, 0.0)).await;
    assert!(inside.accepted, "{:?}", inside.refusal);
    rig.shutdown().await;
}

// A goal in a frame the node's tree does not hold is refused with
// unknown_frame, once the placement's wait on the node's clock ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_in_a_frame_the_tree_does_not_hold_is_refused_unknown_frame() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let kitchen = GoalRequestData {
        target: GoalTarget {
            frame: Some("kitchen".to_string()),
            ..in_odom(1.0, 0.0, 0.0)
        },
        ..goal(1.0, 0.0)
    };
    let refusal = rig.refusal_stepping(&kitchen).await;
    assert_eq!(refusal.kind, FailureKind::UnknownFrame, "{refusal:?}");
    assert_names(&refusal.message, &["kitchen"]);
    rig.shutdown().await;
}

// base_navigation's refusals: with the room_map link vacant, a goal in the
// map frame is refused with not_localized, saying that no map is loaded, why,
// to call load_map, then set_initial_pose or reinitialize_global_localization,
// or to send the target in odom or the robot frame; one off the floor plane in
// the map frame is rejected first, saying to send a planar target in map or
// the robot frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_with_the_room_map_link_vacant_is_refused_not_localized_naming_load_map() {
    let mut rig = Rig::start(Scene::open()).await;
    let in_map = |z: f64| GoalRequestData {
        target: GoalTarget {
            frame: Some("map".to_string()),
            position: [1.0, 0.0, z],
            ..in_odom(1.0, 0.0, 0.0)
        },
        ..goal(1.0, 0.0)
    };
    let refusal = rig.refusal(&in_map(0.0)).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "no map is loaded",
            "room_map link vacant",
            TO_LOCALIZE,
            "odom or the robot frame",
        ],
    );
    let lifted = rig.refusal(&in_map(0.5)).await;
    assert_eq!(lifted.kind, FailureKind::Rejected, "{lifted:?}");
    assert_names(
        &lifted.message,
        &["placed in map", "send a target in map or the robot frame"],
    );
    rig.shutdown().await;
}

// A goal with two causes gets the kind of the earlier check in
// base_navigation's order: while a robot stop holds the base, a map goal is
// refused with not_localized, a NaN speed and a target outside the grid with
// rejected, and silent drive_states with resource_unavailable, each before
// the hold's precondition_failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_with_two_causes_gets_the_kind_of_the_earlier_check() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.step().await;
    let held = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(held.kind, FailureKind::PreconditionFailed, "the hold alone");
    let in_map = GoalRequestData {
        target: GoalTarget {
            frame: Some("map".to_string()),
            ..in_odom(1.0, 0.0, 0.0)
        },
        ..goal(1.0, 0.0)
    };
    let nan_speed = GoalRequestData {
        max_speed_m_s: Some(f64::NAN),
        ..goal(1.0, 0.0)
    };
    let outside = goal(grid_half_side_m() + 0.1, 0.0);
    for (data, kind) in [
        (&in_map, FailureKind::NotLocalized),
        (&nan_speed, FailureKind::Rejected),
        (&outside, FailureKind::Rejected),
    ] {
        let refusal = rig.refusal(data).await;
        assert_eq!(refusal.kind, kind, "{data:?}: {refusal:?}");
    }
    rig.world.base_reports = false;
    rig.steps(silent_steps()).await;
    let silent = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(silent.kind, FailureKind::ResourceUnavailable, "{silent:?}");
    assert_names(&silent.message, &["drive_states"]);
    rig.shutdown().await;
}

// A goal with no drive_states in more than 0.5 s is refused with
// resource_unavailable, the message naming drive_states and what to do.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_drive_states_are_silent_is_refused_resource_unavailable() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.base_reports = false;
    rig.steps(silent_steps()).await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["sent no drive_states", "wait for the base"],
    );
    rig.shutdown().await;
}

// A goal while follow_state is base_silence is refused with
// resource_unavailable, saying to send it again 0.6 s after the
// refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_a_silence_of_the_bases_sensing_holds_it_is_refused_resource_unavailable() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.base.follow_state = FollowState::BaseSilence;
    rig.step().await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["base_silence", "more than 0.6 s after this refusal"],
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replayed_frame_expires_during_a_drive_and_a_fresh_frame_allows_a_new_goal() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    let stamp_ns = rig.world.now_ns;
    // The harness delivers inputs before ticking the node clock. Only
    // the first copy enters the grid.
    let arrived_ns = stamp_ns - STEP_NS;
    rig.world.cameras_on = false;
    while rig.world.now_ns - arrived_ns <= source_timeout_ns() {
        rig.world.publish_frames_at(stamp_ns).await;
        let step = rig.step().await;
        assert_eq!(
            step.goal_ended,
            rig.world.now_ns - arrived_ns > source_timeout_ns()
        );
    }
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
    assert_names(&failure.message, &["the depth camera front"]);
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::ResourceUnavailable);
    rig.world.cameras_on = true;
    rig.step().await;
    let fresh = rig.send_when_ready(&goal(1.0, 0.0)).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&fresh).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_the_visible_floor_stops_forward_motion_until_a_fresh_view_and_goal() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2., 0.)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    rig.world.scene = Scene::default();
    let lost = rig.step().await;
    assert!(is_zero(
        rig.world.setpoint_at(lost.at_ns).expect("a release zero")
    ));
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Blocked
    );
    rig.step().await;
    let refused = rig.refusal(&goal(1., 0.)).await;
    assert_eq!(refused.kind, FailureKind::Blocked);
    rig.world.scene = Scene::open();
    rig.step().await;
    let fresh = rig.send_when_ready(&goal(1., 0.)).await;
    rig.run_until_ended().await;
    outcome::navigate_to_pose::completed(&outcome::navigate_to_pose::result_of(&fresh).await);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_the_floor_while_braking_a_drive_allows_a_spin_or_back_up() {
    for spin in [true, false] {
        let mut rig = Rig::start(Scene::open()).await;
        let _drive = rig.send_drive_when_ready(&ahead(1.7, 0.5, None)).await;
        rig.run_until(|base| base.velocity.linear_x() > 0.48).await;
        rig.world.scene = Scene::default();
        if spin {
            let turn = rig.send_spin(&spin_by(0.2, None)).await;
            assert!(turn.accepted, "{:?}", turn.refusal);
            rig.run_until_ended().await;
            outcome::spin::completed(&outcome::spin::result_of(&turn).await);
        } else {
            let reverse = rig.send_back_up(&back(0.1, 0.15, None)).await;
            assert!(reverse.accepted, "{:?}", reverse.refusal);
            rig.run_until_ended().await;
            outcome::back_up::completed(&outcome::back_up::result_of(&reverse).await);
        }
        rig.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delayed_empty_frame_cannot_erase_a_newer_obstacle() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    let empty = rig.world.now_ns;
    rig.steps(9).await;
    rig.world.cameras_on = true;
    rig.world.scene = Scene::with(&[BOX_AHEAD]);
    rig.step().await;
    let blocked = rig.get_grid(None).await.unwrap().costs;
    assert!(blocked.contains(&254));
    rig.world.scene = Scene::open();
    for step in 1..=9 {
        rig.world.publish_frames_at(empty + step * STEP_NS).await;
    }
    let after = rig.get_grid(None).await.unwrap();
    assert!(after.costs == blocked, "the delayed burst changed the grid");
    rig.shutdown().await;
}

// A goal while a camera the grid reads is silent is refused with
// resource_unavailable, naming the camera.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_a_camera_is_silent_is_refused_resource_unavailable_naming_it() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    rig.steps(silent_steps()).await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["the depth camera front", "source_timeout_s"],
    );
    rig.shutdown().await;
}

// A goal while follow_state is fleet_hold, follower_goal or robot_stop is
// refused with precondition_failed, saying what to do, and accepted once the
// base follows again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_fleet_hold_follower_goal_or_robot_stop_is_refused_precondition_failed() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let fleet_hold = format!("{FLEET_HOLD_CAUSES}; send the goal again once the base follows");
    for (hold, says) in [
        (FollowState::FleetHold, fleet_hold.as_str()),
        (FollowState::FollowerGoal, "once that goal ends"),
        (FollowState::RobotStop, "more than 0.6 s after this refusal"),
    ] {
        rig.world.base.follow_state = hold;
        rig.step().await;
        let refusal = rig.refusal(&goal(1.0, 0.0)).await;
        assert_eq!(
            refusal.kind,
            FailureKind::PreconditionFailed,
            "{hold:?}: {refusal:?}"
        );
        assert_names(&refusal.message, &[hold.as_str(), says]);
    }
    rig.world.base.follow_state = FollowState::Following;
    rig.step().await;
    let accepted = rig.send(&goal(1.0, 0.0)).await;
    assert!(accepted.accepted, "{:?}", accepted.refusal);
    rig.shutdown().await;
}

// base_navigation's refusals (base_mode): a goal while follow_state is
// base_mode is refused with precondition_failed, naming the mode and what
// brings the base to standing; while the mode is standing, saying to send it
// again 0.6 s after the refusal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_the_bases_mode_holds_it_is_refused_naming_the_mode() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.base.follow_state = FollowState::BaseMode;
    for (mode, says) in [
        ("fallen", "walking_robot's stand"),
        ("standing", "more than 0.6 s after this refusal"),
    ] {
        rig.world.base.mode = ModeReport::Fixed(mode);
        rig.step().await;
        let refusal = rig.refusal(&goal(1.0, 0.0)).await;
        assert_eq!(
            refusal.kind,
            FailureKind::PreconditionFailed,
            "{mode}: {refusal:?}"
        );
        assert_names(&refusal.message, &["base_mode", mode, says]);
    }
    rig.shutdown().await;
}

// base_navigation's refusals (parts_within_footprint): a goal while
// drive_states reports parts_within_footprint false is refused with
// precondition_failed even while an arm goal holds the base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_a_limb_is_outside_the_footprint_is_refused_naming_move_to_home() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.base.follow_state = FollowState::FollowerGoal;
    rig.world.base.parts_within_footprint = false;
    rig.step().await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed, "{refusal:?}");
    assert_names(
        &refusal.message,
        &["parts_within_footprint false", "robot.move_to_home"],
    );

    rig.world.base.parts_within_footprint = true;
    rig.world.base.follow_state = FollowState::Following;
    rig.step().await;
    let next = rig.send_when_ready(&goal(1.0, 0.0)).await;
    rig.run_until_ended().await;
    outcome::navigate_to_pose::completed(&outcome::navigate_to_pose::result_of(&next).await);
    rig.shutdown().await;
}

// A spin whose angle_rad is above 0 while describe_base's angular_limits
// max_rate is 0, a drive_on_heading whose end lies outside the grid, a
// back_up with distance_m 0, a drive_on_heading with speed_m_s below the
// deadband and a back_up with the placeholder timeout_s 0 are refused with
// rejected.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn moves_the_base_cannot_run_are_refused_rejected() {
    let mut clockwise_only = measured();
    clockwise_only.angular_limits.max_rate = 0.0;
    let mut rig = Rig::start_with(params(), Scene::open(), &[FRONT], clockwise_only).await;
    let counterclockwise = rig.send_spin(&spin_by(1.0, None)).await;
    let refused = counterclockwise
        .refusal
        .expect("a counterclockwise spin is refused");
    assert_eq!(refused.kind, spin::FailureKind::Rejected, "{refused:?}");
    assert_names(&refused.message, &["angle_rad 1", "max_rate 0"]);
    let long = rig
        .send_drive(&ahead(grid_half_side_m() + 0.1, 0.2, None))
        .await;
    let refused = long.refusal.expect("a drive past the grid is refused");
    assert_eq!(
        refused.kind,
        drive_on_heading::FailureKind::Rejected,
        "{refused:?}"
    );
    assert_names(
        &refused.message,
        &["outside the grid", "send a shorter distance"],
    );
    let slow = rig
        .send_drive(&ahead(0.5, LIMITS.linear_deadband_m_s / 2.0, None))
        .await;
    let refused = slow.refusal.expect("a drive below the deadband is refused");
    assert_eq!(
        refused.kind,
        drive_on_heading::FailureKind::Rejected,
        "{refused:?}"
    );
    assert_names(&refused.message, &["speed_m_s", "deadband"]);
    let none = rig.send_back_up(&back(0.0, 0.1, None)).await;
    let refused = none.refusal.expect("a back-up of no distance is refused");
    assert_eq!(refused.kind, back_up::FailureKind::Rejected, "{refused:?}");
    assert_names(&refused.message, &["distance_m"]);
    let unbounded = rig.send_back_up(&back(0.3, 0.15, Some(0.0))).await;
    let refused = unbounded
        .refusal
        .expect("a back-up with the placeholder timeout_s is refused");
    assert_eq!(refused.kind, back_up::FailureKind::Rejected, "{refused:?}");
    assert_names(
        &refused.message,
        &["`timeout_s` must be above 0, got 0: leave it out for no bound"],
    );
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// Drives around what the cameras see.
// ---------------------------------------------------------------------------

// A goal within the inscribed radius of a box face the camera sees fails
// with unreachable before the base moves, streaming no setpoint, and the
// first goal that fails before it streams brings no release burst.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_at_a_seen_box_fails_unreachable_before_the_base_moves_and_streams_nothing() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    let handle = rig.send_when_ready(&to(AT_THE_BOX)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable
    );
    let sent_ns = ran[0].at_ns;
    let after = rig.burst_after(sent_ns).await;
    assert_streams_nothing(&after, "the failed navigation, and after it");
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// base_navigation's tries: a navigation whose plan finds the base in
// collision fails with start_in_collision. The odometry slips the base onto
// a box face the camera saw, the camera dark since, so no reading clears the
// footprint there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_that_starts_in_collision_fails_start_in_collision() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    rig.world.base.slip_odometry(AT_THE_BOX[0], 0.0);
    rig.step().await;
    let handle = rig.send(&goal(-1.0, 0.0)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::StartInCollision
    );
    rig.shutdown().await;
}

// A navigation drives the base around a box to a
// goal behind it, without contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_drives_around_a_seen_box_to_a_goal_behind_it_without_contact() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    let handle = rig.send_when_ready(&to(BEHIND_THE_BOX)).await;
    rig.run_checking(|base| {
        assert!(
            !touches(base, &BOX_AHEAD),
            "the base touched the box: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!(
        (x - BEHIND_THE_BOX[0]).hypot(y - BEHIND_THE_BOX[1]) < 0.2,
        "{data:?}"
    );
    rig.shutdown().await;
}

/// The chassis collision box in base_footprint, including the fixed equipment.
const BOTSHARE_FOOTPRINT: [[f64; 2]; 4] = [
    [0.424, -0.291],
    [0.424, 0.291],
    [-0.400, 0.291],
    [-0.400, -0.291],
];

/// The centered base used for the close post and the approach to the slab edge.
const CENTERED_FOOTPRINT: [[f64; 2]; 4] =
    [[0.39, -0.29], [0.39, 0.29], [-0.39, 0.29], [-0.39, -0.29]];

/// botshare's depth camera at its front, 0.144 m up, pitched 10 degrees
/// down.
const BOTSHARE_FRONT: Mount = Mount {
    carried_by: "",
    name: "front",
    position: [0.387, 0.0, 0.144],
    yaw_rad: 0.0,
    pitch_rad: 10.0 * PI / 180.0,
    lens: LENS,
};

/// The rig's measured base with the supplied footprint.
fn measured_rectangle(
    footprint: [[f64; 2]; 4],
) -> peppygen::consumed_services::base_state::describe_base::ResponseData {
    let mut answer = measured();
    answer.footprint.points = footprint
        .iter()
        .map(|&[x, y]| {
            peppygen::consumed_services::base_state::describe_base::ResponseDataFootprintPointsItem {
                position: [x, y, 0.0],
            }
        })
        .collect();
    answer
}

/// How far along odom's x the padded footprint of botshare reaches where
/// `base` stands.
fn padded_reach_x(base: &MockBase, padded: &[[f64; 2]]) -> f64 {
    let Planar { x, yaw, .. } = base.odometry;
    let (sin, cos) = yaw.sin_cos();
    padded
        .iter()
        .map(|[px, py]| x + cos * px - sin * py)
        .fold(f64::NEG_INFINITY, f64::max)
}

/// The base of `rig`, botshare's, drives to a goal 2.1 m ahead, 0.45 m inside
/// the edge of the grid centered on the start, and turns there by a quarter
/// turn to the goal's heading, -pi/2. Its padded front corners sweep beyond
/// that square during the turn, and navigation completes within tolerance.
async fn turn_at_a_goal_near_the_grids_first_edge(mut rig: Rig) {
    let quarter_turn = GoalRequestData {
        target: in_odom(2.1, 0.0, -FRAC_PI_2),
        position_tolerance_m: 0.02,
        ..goal(2.1, 0.0)
    };
    let handle = rig.send_when_ready(&quarter_turn).await;
    let padded = padded_rectangle(BOTSHARE_FOOTPRINT);
    let mut reach = f64::NEG_INFINITY;
    rig.run_checking(|base| reach = reach.max(padded_reach_x(base, &padded)))
        .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let first_edge = grid_half_side_m() + CELL_M;
    assert!(
        reach > first_edge,
        "the padded footprint reached x {reach}, inside the first square's edge at {first_edge}"
    );
    let [x, y, _] = data.final_pose.position;
    assert!((x - 2.1).hypot(y) <= 0.02, "{data:?}");
    assert!(
        (yaw_of(data.final_pose.orientation) + FRAC_PI_2).abs() <= 0.2,
        "{data:?}"
    );
    rig.shutdown().await;
}

// base_navigation's grid: botshare's base, its camera reading the floor,
// turns at a goal near the first grid's edge as
// `turn_at_a_goal_near_the_grids_first_edge` gives it: the grid centers on
// the base with each reading while the goal runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_turning_at_a_goal_near_the_grids_first_edge_completes() {
    let rig = Rig::start_with(
        params(),
        Scene::open(),
        &[BOTSHARE_FRONT],
        measured_rectangle(BOTSHARE_FOOTPRINT),
    )
    .await;
    turn_at_a_goal_near_the_grids_first_edge(rig).await;
}

fn padded_rectangle(footprint: [[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let padding = params().footprint_padding_m;
    footprint.map(|point| point.map(|axis| axis + padding * axis.signum()))
}

// The approach slows to a stop. The padded base stays clear of the wall
// through recovery, including when the camera turns away.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_obstacle_placed_ahead_of_the_moving_base_slows_it_and_stops_it_before_contact() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    let cruise = rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let cruise_m_s = setpoints(&rig, &cruise)
        .iter()
        .map(forward)
        .fold(0.0, f64::max);
    let wall = wall_ahead_of(&rig.world.base, 0.8);
    rig.world.scene.boxes.push(wall);
    let padded = padded_rectangle(FOOTPRINT);
    let mut stopped = false;
    let ran = rig
        .run_checking(|base| {
            stopped = stopped || base.velocity.linear_x() == 0.0;
            assert!(
                !outline_touches(padded, base.truth, &wall),
                "the padded base touched the wall: {:?}",
                base.truth
            )
        })
        .await;
    assert!(stopped, "the base stops before the navigation ends");
    rig.world.until_setpoint_from(ended_ns(&ran)).await;
    let speeds: Vec<f64> = setpoints(&rig, &ran).iter().map(forward).collect();
    assert!(
        speeds
            .iter()
            .any(|&speed| speed > 0.0 && speed < cruise_m_s),
        "the base slows: {speeds:?}"
    );
    assert!(speeds.contains(&0.0), "the base stops: {speeds:?}");
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert!(
        matches!(result.outcome, navigate_to_pose::ResultOutcome::Failed(_)),
        "{:?}",
        result.outcome
    );
    until_at_rest(&mut rig, 20).await;
    rig.shutdown().await;
}

const BOTSHARE_LIMITS: helpers::mock_base::Limits = helpers::mock_base::Limits {
    max_linear_m_s: 0.2,
    linear_deceleration_m_s2: 2.5,
    linear_deadband_m_s: 0.0,
    max_angular_rad_s: 0.5,
    angular_deadband_rad_s: 0.0,
    rest_velocity_m_s: 0.02,
    rest_rate_rad_s: 0.1,
    ..LIMITS
};

enum PitRig {
    Small,
    Botshare,
}
const WIDE_PIT: [[f64; 2]; 2] = [[1.0, -2.4], [2.0, 2.4]];
const NARROW_PIT: [[f64; 2]; 2] = [[0.8, -0.6], [1.6, 0.6]];

async fn navigate_around_pit(
    rig_type: PitRig,
    [min, max]: [[f64; 2]; 2],
    target: f64,
    expected: Option<FailureKind>,
) {
    let (mount, limits, footprint) = match rig_type {
        PitRig::Botshare => (BOTSHARE_BASE_CAMERA, BOTSHARE_LIMITS, BOTSHARE_FOOTPRINT),
        PitRig::Small => (FRONT, LIMITS, FOOTPRINT),
    };
    let padded = padded_rectangle(footprint);
    let mut rig = Rig::booted(params(), Scene::with_pit(min, max, 0.25), &[mount]).await;
    rig.world.base = MockBase::new(limits, ODOMETRY_STARTED_AT_NS);
    let mut answer = base_answer(limits, "measured");
    if matches!(rig_type, PitRig::Botshare) {
        answer.footprint = measured_rectangle(BOTSHARE_FOOTPRINT).footprint;
    }
    rig.answer_describe_base(answer);
    rig.step().await;
    let handle = rig.send_when_ready(&goal(target, 0.0)).await;
    rig.run_checking(|base| {
        assert!(
            !outline_touches(padded, base.truth, &pit(min, max)),
            "the padded footprint reached the drop: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    if let Some(expected) = expected {
        let failure = outcome::navigate_to_pose::failure(&result);
        assert_eq!(failure.kind, expected, "{failure:?}");
        if expected == FailureKind::AttemptFailed {
            assert_names(
                &failure.message,
                &["the target", "lies outside the grid of the floor"],
            );
        }
    } else {
        outcome::navigate_to_pose::completed(&result);
    }
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_step_down_across_the_way_ahead_is_never_driven_over() {
    navigate_around_pit(
        PitRig::Small,
        WIDE_PIT,
        2.3,
        Some(FailureKind::AttemptFailed),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_beyond_a_seen_step_down_is_reached_around_it() {
    navigate_around_pit(PitRig::Small, NARROW_PIT, 2.0, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn botshare_stays_clear_of_a_step_down_that_overlaps_the_target() {
    navigate_around_pit(
        PitRig::Botshare,
        WIDE_PIT,
        2.3,
        Some(FailureKind::Unreachable),
    )
    .await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn botshare_reaches_a_goal_with_room_to_turn_beyond_the_step_down() {
    navigate_around_pit(PitRig::Botshare, NARROW_PIT, 2.3, None).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn botshare_stays_clear_when_the_final_turn_would_cross_the_step_down() {
    navigate_around_pit(
        PitRig::Botshare,
        NARROW_PIT,
        2.0,
        Some(FailureKind::Blocked),
    )
    .await;
}

/// botshare's base camera, base_camera_joint of botshare_base.urdf: 0.387 m
/// ahead of the robot frame's origin and 0.144 m up, pitched 0.1745 rad up,
/// with the lens Waldo renders it by: 640 x 400 pixels, 313.937 pixels a unit
/// along each axis, millimeter counts from 0.17 through 20 m.
const BOTSHARE_BASE_CAMERA: Mount = Mount {
    carried_by: "",
    name: "base_camera",
    position: [0.387, 0.0, 0.144],
    yaw_rad: 0.0,
    pitch_rad: -0.1745,
    lens: DepthLens {
        width: 640,
        height: 400,
        fx: 313.9371154234981,
        fy: 313.9371154234981,
        cx: 319.5,
        cy: 199.5,
        unit_m: 0.001,
        min_depth_m: 0.17,
        max_depth_m: 20.0,
    },
};

#[test]
fn botshare_reports_no_depth_for_a_panel_inside_its_minimum_range() {
    let lens = DepthLens {
        width: 1,
        height: 1,
        cx: 0.0,
        cy: 0.0,
        ..BOTSHARE_BASE_CAMERA.lens
    };
    let optical = helpers::scene::Pose3::planar(0.0, 0.0, 0.0);
    for (near, expected) in [(0.169, 0_u16), (0.17, 170), (0.19, 190)] {
        let panel = Box3::new([-0.1, -0.1, near], [0.1, 0.1, near + 0.01]);
        let scene = Scene::with(&[panel]);
        assert_eq!(lens.render(&optical, &scene, &[]), expected.to_le_bytes());
    }
}

/// How far (rad) Waldo rests botshare's base nose-up on a slab: the turn of
/// -0.0080 rad about the base's own y axis in the orientation
/// objects.object_states gives the base there.
const WALDO_REST_PITCH_UP_RAD: f64 = 0.008;

/// around_a_drop's L in the base's start frame: two slabs whose tops lie at
/// the floor's plane, the base on the first, and the room's floor 0.2 m below.
fn around_a_drop() -> (Scene, [Box3; 2]) {
    let floor = Box3::new([-30.0, -30.0, -1.2], [30.0, 30.0, -0.2]);
    let start = Box3::new([-3.4, -0.5, -1.2], [1.1, 2.6, 0.0]);
    let end = Box3::new([1.1, -1.9, -1.2], [4.2, 2.6, 0.0]);
    let scene = Scene {
        boxes: vec![floor, start, end],
    };
    let drops = [
        pit([floor.min[0], floor.min[1]], [end.min[0], start.min[1]]),
        pit([end.min[0], floor.min[1]], [floor.max[0], end.min[1]]),
    ];
    (scene, drops)
}

/// A goal on around_a_drop's second slab, 0.475 m inside its east edge at y
/// -1.9, at the center of cell (93, 21) of the grid centered on the start.
/// The room floor's returns past that edge, 4 m and more out and past the
/// obstacle range, cross the floor's plane, placed by the level body, in
/// cells 0.025 m to 0.225 m inside the edge, (2.175, -1.675) and
/// (2.325, -1.675) among them, 0.25 m and 0.29 m from the goal: within the
/// padded footprint's inscribed radius, 0.301 m. The cells that hold the edge
/// itself, 0.025 m inside it, lie 0.45 m or more from the goal, outside it.
const NEAR_THE_EAST_EDGE: [f64; 2] = [2.175, -1.425];

// botshare's base rests 0.008 rad nose-up, as Waldo rests it, and the navigator places
// each ray of its camera by the level body. The room floor's returns past the second
// slab's east edge lie past the obstacle range and mark no drop on the slab, so the
// navigation to a goal 0.475 m inside that edge is accepted and completes there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tilted_base_reaches_a_goal_near_a_slabs_far_edge() {
    reach_slab_edge(BOTSHARE_FOOTPRINT).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_centered_tilted_base_reaches_the_same_slab_edge() {
    reach_slab_edge(CENTERED_FOOTPRINT).await;
}

async fn on_slabs(footprint: [[f64; 2]; 4]) -> (Rig, impl Fn(&MockBase)) {
    let (scene, drops) = around_a_drop();
    let mut rig = Rig::booted(params(), scene, &[BOTSHARE_BASE_CAMERA]).await;
    rig.world.body_pitch_up_rad = WALDO_REST_PITCH_UP_RAD;
    rig.answer_describe_base(measured_rectangle(footprint));
    rig.step().await;
    let padded = padded_rectangle(footprint);
    let check = move |base: &MockBase| {
        for drop in &drops {
            assert!(
                !outline_touches(padded, base.truth, drop),
                "the padded footprint reached the drop: {:?}",
                base.truth
            );
        }
    };
    (rig, check)
}

fn assert_slab_arrival(base: &MockBase) {
    let [x, y] = NEAR_THE_EAST_EDGE;
    let pose = base.truth;
    assert!((pose.x - x).hypot(pose.y - y) <= 0.1, "{pose:?}");
    assert!(pose.yaw.abs() <= 0.2, "{pose:?}");
}

async fn reach_slab_edge(footprint: [[f64; 2]; 4]) {
    let (mut rig, clear_of_drops) = on_slabs(footprint).await;
    let handle = rig.send_when_ready(&to(NEAR_THE_EAST_EDGE)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_checking(clear_of_drops).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let [x, y, _] = data.final_pose.position;
    let [goal_x, goal_y] = NEAR_THE_EAST_EDGE;
    assert!((x - goal_x).hypot(y - goal_y) <= 0.1, "{data:?}");
    assert_slab_arrival(&rig.world.base);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn through_poses_replans_before_a_newly_visible_drop() {
    let (mut rig, clear_of_drops) = on_slabs(BOTSHARE_FOOTPRINT).await;
    let [x, y] = NEAR_THE_EAST_EDGE;
    let request = through(&[floor_pose(0.0, 0.0, 0.0), floor_pose(x, y, 0.0)]);
    let handle = rig.send_through_when_ready(&request).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_checking(clear_of_drops).await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        NEAR_THE_EAST_EDGE,
    );
    assert_slab_arrival(&rig.world.base);
    rig.shutdown().await;
}

// A camera that stops publishing brings the base to rest and fails the
// navigation with resource_unavailable, naming the camera; the release burst
// follows the failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_camera_that_stops_publishing_fails_the_navigation_and_brings_the_base_to_rest() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    rig.world.cameras_on = false;
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &[FRONT.name]);
    rig.world.cameras_on = true;
    until_at_rest(&mut rig, 20).await;
    let fence_ns = rig.fence().await;
    assert_release_burst(
        ended_ns(&ran),
        &rig.world.setpoints_in(ended_ns(&ran)..fence_ns),
    );
    rig.shutdown().await;
}

// Each frame's placement by the tree: the odometry reaches the node a frame
// period after each camera's frame of the same time, and each frame waits in
// its intake for the transform of its time, so the grid still takes each one:
// a goal at a seen box is admitted and fails with unreachable.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn odometry_that_lags_the_frames_by_a_frame_period_still_places_each_frame() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    rig.world.odometry_lag_steps = 1;
    let handle = rig.send_when_ready(&to(AT_THE_BOX)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable
    );
    rig.shutdown().await;
}

// A table whose top lies above max_obstacle_height_m is driven under.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_table_whose_top_lies_above_the_obstacle_band_is_driven_under() {
    let table = Scene::table([1.0, -0.6], [2.0, 0.6], 0.55);
    let mut rig = Rig::start(Scene::with(&table)).await;
    let handle = rig.send_when_ready(&goal(1.5, 0.0)).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!((x - 1.5).hypot(y) < 0.2, "{data:?}");
    rig.shutdown().await;
}

/// Where a navigation to (2, 0) heading -pi/2 completes, and how far it
/// drove, with a camera on top of the base whose view holds `deck_half` of
/// the base's deck, or none.
async fn top_camera_drive(deck_half: Option<[f64; 3]>) -> ([f64; 3], f64, f64) {
    let mut rig = Rig::start_with(params(), Scene::open(), &[TOP], measured()).await;
    rig.world.deck_half = deck_half;
    let turn = GoalRequestData {
        target: in_odom(2.0, 0.0, -FRAC_PI_2),
        ..goal(2.0, 0.0)
    };
    let handle = rig.send_when_ready(&turn).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result).clone();
    rig.shutdown().await;
    (
        data.final_pose.position,
        yaw_of(data.final_pose.orientation),
        data.distance_driven_m,
    )
}

/// How far (m) a drive's length may differ from another's of the same goal
/// whose steps took their inputs at other steps: a voxel, well below any
/// detour around an occupied cell.
const SAME_DRIVE_M: f64 = 0.05;

// With the depth camera on top of the base, seeing the base's own deck, the
// base drives as with no deck in view: to the goal within its tolerances,
// turning to the goal's heading in place, over the same length. The deck
// that reaches the footprint's outline puts returns at the outline itself,
// inside the padding band of Nav2's 0.01 m: the grid forgets the returns
// within the unpadded outline and clears the cells the padded footprint
// covers, and this run shows whether a return left between the two marks the
// base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_camera_on_top_of_the_base_that_sees_its_deck_drives_as_with_no_deck_in_view() {
    let (_, _, unseen_m) = top_camera_drive(None).await;
    for deck_half in [None, Some(DECK_INSIDE_HALF), Some(DECK_AT_OUTLINE_HALF)] {
        let ([x, y, _], yaw, driven_m) = top_camera_drive(deck_half).await;
        assert!(
            (x - 2.0).hypot(y) <= 0.1 && (yaw + FRAC_PI_2).abs() <= 0.2,
            "the deck {deck_half:?}: the drive ends at ({x}, {y}) heading {yaw}"
        );
        assert!(
            (driven_m - unseen_m).abs() < SAME_DRIVE_M,
            "the deck {deck_half:?} changes the drive: {driven_m} m against {unseen_m} m"
        );
    }
}

// With the top camera's view holding the deck at the footprint's
// outline, at Nav2's 0.01 m padding, the drive around a box completes
// without contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_camera_on_top_of_the_base_that_sees_its_deck_drives_around_a_box_without_contact() {
    let mut rig = Rig::start_with(params(), Scene::with(&[BOX_AHEAD]), &[TOP], measured()).await;
    rig.world.deck_half = Some(DECK_AT_OUTLINE_HALF);
    let handle = rig.send_when_ready(&to(BEHIND_THE_BOX)).await;
    rig.run_checking(|base| {
        assert!(
            !touches(base, &BOX_AHEAD),
            "the base touched the box: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// Requirement, the depth frames of each camera it plans with: each feeds the
// grid, so a box only the left camera sees makes a goal at it unreachable.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_camera_feeds_the_grid_so_a_box_only_the_left_camera_sees_makes_a_goal_unreachable() {
    let left_box = Box3::new([-0.25, 1.0, 0.0], [0.25, 1.3, 0.4]);
    let mut rig = Rig::start_with(
        params(),
        Scene::with(&[left_box]),
        &[FRONT, LEFT],
        measured(),
    )
    .await;
    let handle = rig.send_when_ready(&goal(0.0, 0.9)).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable
    );
    rig.shutdown().await;
}

/// The distance to the goal of each step of a navigation to (1.8, 0) heading
/// +y within `tolerance`, where the drive_states the step read placed the
/// robot frame, as its feedback gives it, and the forward speed of the
/// step's setpoint.
async fn approach(tolerance: f64) -> Vec<(f64, f64)> {
    let mut rig = Rig::start(Scene::open()).await;
    let target = GoalRequestData {
        target: in_odom(1.8, 0.0, FRAC_PI_2),
        position_tolerance_m: tolerance,
        orientation_tolerance_rad: 0.1,
        ..goal(1.8, 0.0)
    };
    let handle = rig.send_when_ready(&target).await;
    let ran = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&ran)).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    let steps = ran
        .iter()
        .filter_map(|step| {
            let [x, y, _] = step.navigation()?.current_pose.position;
            let ahead = rig.world.setpoint_at(step.at_ns).map_or(0.0, forward);
            Some(((x - 1.8).hypot(y), ahead))
        })
        .collect();
    rig.shutdown().await;
    steps
}

// A navigation with position_tolerance_m 0.3 stops commanding forward
// motion once the robot frame's origin stands within 0.3 m of the goal, and
// one with 0.05 only within 0.05 m.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forward_motion_stops_once_the_origin_stands_within_the_position_tolerance() {
    for tolerance in [0.3, 0.05] {
        let steps = approach(tolerance).await;
        let reached = steps
            .iter()
            .position(|(distance, _)| *distance <= tolerance)
            .expect("the base reaches the position");
        assert!(
            steps[reached..].iter().all(|(_, ahead)| *ahead <= 0.0),
            "{tolerance}: forward motion at or after the step that found the base within it: {:?}",
            &steps[reached..]
        );
        if tolerance < 0.3 {
            assert!(
                steps.iter().any(|(distance, ahead)| *distance < 0.3
                    && *distance > tolerance
                    && *ahead > 0.0),
                "the navigation drives on within 0.3 m"
            );
        }
    }
}

// With max_speed_m_s 0.2 the norm of every setpoint's linear_velocity
// stays at or below 0.2 m/s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_speed_caps_the_norm_of_every_setpoints_linear_velocity() {
    let mut rig = Rig::start(Scene::open()).await;
    let slow = GoalRequestData {
        max_speed_m_s: Some(0.2),
        ..goal(2.0, 0.0)
    };
    let handle = rig.send_when_ready(&slow).await;
    let steps = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    assert_capped(&ran, 0.2);
    rig.shutdown().await;
}

/// How far (m/s) below its cap a capped drive's fastest setpoint lies at
/// most.
const NEAR_THE_CAP_M_S: f64 = 0.05;

/// Asserts that the norm of every setpoint of `ran` stays at or below
/// `cap_m_s`, and that one comes within [`NEAR_THE_CAP_M_S`] of it.
fn assert_capped(ran: &[Setpoint], cap_m_s: f64) {
    assert!(ran.iter().all(|s| speed(s) <= cap_m_s), "{ran:?}");
    assert!(
        ran.iter().any(|s| speed(s) > cap_m_s - NEAR_THE_CAP_M_S),
        "the base drives near the cap: {ran:?}"
    );
}

// base_navigation's feedback: once per step, where the robot frame stood in
// odom at the timestamp of the drive_states the step read, the path's length
// left (the straight line before any path), the angle left, the estimate of
// the time left from that drive_states' speed, and no recovery on an open
// floor.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn feedback_at_each_step_gives_the_stamped_pose_the_path_left_and_the_time_left() {
    let mut rig = Rig::start(Scene::open()).await;
    let target = [1.5, 0.0];
    let handle = rig.send_when_ready(&to(target)).await;
    let ran = rig.run_until_ended().await;
    let seen: Vec<(&StepSeen, &navigate_to_pose::Feedback)> = ran
        .iter()
        .filter_map(|step| step.navigation().map(|feedback| (step, feedback)))
        .collect();
    assert_eq!(
        seen.len() + 1,
        ran.len(),
        "feedback at each step but the last"
    );
    assert!(seen.len() > 20, "{} steps", seen.len());
    let mut distances = Vec::new();
    for (step, feedback) in &seen {
        let pose_record = &feedback.current_pose;
        assert_eq!(pose_record.frame, ODOMETRY_FRAME);
        assert!(
            ns(pose_record.timestamp) <= step.at_ns,
            "a drive_states of the step's time or before"
        );
        let (pose, velocity) = rig.world.reported_at(pose_record.timestamp);
        assert_eq!(pose_record.position, [pose.x, pose.y, 0.0]);
        assert_eq!(feedback.recoveries, 0);
        assert!(
            (0.0..=PI).contains(&feedback.angle_remaining_rad),
            "{feedback:?}"
        );
        assert!(
            feedback.distance_remaining_m >= pose.distance_to(target) - 1e-9,
            "a path is no shorter than the straight line: {feedback:?}"
        );
        let measured_m_s = velocity.linear_x().hypot(velocity.linear_y());
        let expected_s = if measured_m_s <= 0.01 || feedback.distance_remaining_m <= 0.1 {
            0.0
        } else {
            feedback.distance_remaining_m / measured_m_s
        };
        assert!(
            (feedback.estimated_time_remaining_s - expected_s).abs() < 1e-9,
            "{feedback:?} at {measured_m_s} m/s"
        );
        distances.push(feedback.distance_remaining_m);
    }
    let (_, first) = seen[0];
    let (start, _) = rig.world.reported_at(first.current_pose.timestamp);
    assert_eq!(
        first.distance_remaining_m,
        start.distance_to(target),
        "the straight line before the first path"
    );
    assert!(
        distances[0] > distances[distances.len() - 1],
        "{distances:?}"
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

/// The forward speed the navigation commands once the base's origin passes
/// 0.5 m on its way to a goal 0.6 m before a wall 2.2 m out, for a base that
/// decelerates at `deceleration`, the controller's cost regulation reaching
/// 1 cm alone.
async fn speed_past_half_a_meter(deceleration: f64) -> f64 {
    let mut settings = params();
    settings.controller.cost_scaling_dist_m = 0.01;
    settings.source_timeout_s = 0.5;
    let wall = Box3::new([2.2, -2.4, 0.0], [2.3, 2.4, 0.4]);
    let mut rig = Rig::start_with_limits(
        settings,
        Scene::with(&[wall]),
        &[FRONT],
        decelerating(deceleration),
    )
    .await;
    let _navigation = rig.send_when_ready(&goal(1.6, 0.0)).await;
    rig.run_until(|base| base.odometry.x >= 0.5).await;
    let step = rig.run_on(2).await;
    rig.world.until_setpoint_from(step[1].at_ns).await;
    let speed = rig.world.setpoint_at(step[0].at_ns).map_or(0.0, forward);
    rig.shutdown().await;
    speed
}

// A describe_base answer whose bound exceeds time_before_collision_s
// lengthens the stop's projection to that bound: under a source timeout of
// 0.5 s, decelerating at 0.5, the 3 s the turn takes to rest plus the source
// timeout slow the base before the wall, where time_before_collision_s, which
// a base decelerating at 3 keeps, its bound 1 s, leaves it at speed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_describe_base_bound_above_time_before_collision_lengthens_the_stops_projection() {
    let long = speed_past_half_a_meter(0.5).await;
    let short = speed_past_half_a_meter(3.0).await;
    assert!(long < short, "{long} m/s against {short} m/s");
    assert!(short > 0.45, "{short} m/s");
}

// ---------------------------------------------------------------------------
// The 2-D lidar: the grid of the floor read from a lidar alone.
// ---------------------------------------------------------------------------

/// The rig with the lidar over the base's origin alone before `scene`, the
/// rig's base measuring its odometry.
async fn lidar_rig(scene: Scene) -> Rig {
    Rig::start_with_lidars(params(), scene, &[], &[LIDAR], measured()).await
}

/// The lidar, which describe_sensors names carried by the left arm.
const CARRIED_LIDAR: LidarMount = LidarMount {
    carried_by: "left_arm",
    ..LIDAR
};

/// A room's four walls, 1 m tall and 0.2 m thick, from -4 m to 6 m along x
/// and -4 m to 4 m along y: the base's start and [`BEHIND_THE_BOX`] lie inside
/// it, and every ray of [`LIDAR_LENS`] from the base on its way there meets a
/// wall within its 8 m range.
const ROOM_WALLS: [Box3; 4] = [
    Box3::new([-4.0, -4.0, 0.0], [6.0, -3.8, 1.0]),
    Box3::new([-4.0, 3.8, 0.0], [6.0, 4.0, 1.0]),
    Box3::new([-4.0, -4.0, 0.0], [-3.8, 4.0, 1.0]),
    Box3::new([5.8, -4.0, 0.0], [6.0, 4.0, 1.0]),
];

/// botshare's lidar, lidar_frame on lidar_joint of botshare_base.urdf: 0.33 m
/// ahead of the robot frame's origin, 0.222 m up, facing backward.
const BOTSHARE_LIDAR: LidarMount = LidarMount {
    name: "lidar",
    position: [0.33, 0.0, 0.222],
    yaw_rad: PI,
    lens: LIDAR_LENS,
    carried_by: "",
};

fn openamrobot_settings() -> peppygen::Parameters {
    peppygen::Parameters {
        max_obstacle_height_m: 2.0,
        ..params()
    }
}

// The bottom of the box is above the lowered head and below the raised head.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openamrobot_marks_a_box_above_the_lidar_and_below_the_raised_head() {
    let high = Box3::new([2.125, -0.25, 1.35], [2.3, 0.25, 1.5]);
    let mut rig = Rig::start_with_lidars(
        openamrobot_settings(),
        Scene::with(&[high]),
        &[BOTSHARE_BASE_CAMERA],
        &[BOTSHARE_LIDAR],
        measured_rectangle(BOTSHARE_FOOTPRINT),
    )
    .await;
    rig.ready().await;
    let grid = rig.get_grid(None).await.expect("the grid in odom");
    assert_eq!(cost_at(&grid, [2.125, 0.025]), 254);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn openamrobot_frames_from_a_camera_on_the_lift_change_no_grid_cells() {
    // The carriage at full stroke, looking down 30 degrees.
    let focal = 180.0 / 26.0_f64.to_radians().tan();
    let head = Mount {
        name: "head_camera",
        carried_by: "lift",
        position: [0.30, 0.0, 1.573],
        yaw_rad: 0.0,
        pitch_rad: PI / 6.0,
        lens: DepthLens {
            height: 360,
            fx: focal,
            fy: focal,
            cy: 179.5,
            min_depth_m: 0.1,
            max_depth_m: 15.0,
            ..BOTSHARE_BASE_CAMERA.lens
        },
    };
    let mut rig = Rig::start_with(
        openamrobot_settings(),
        Scene::open(),
        &[head],
        measured_rectangle(BOTSHARE_FOOTPRINT),
    )
    .await;
    let refusal = rig
        .refusal_once(&goal(1.0, 0.0), |failure| {
            failure.message.contains("carries")
        })
        .await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(&refusal.message, &["head_camera", "\"lift\" carries"]);
    let before = rig.get_grid(None).await.unwrap().costs;
    rig.world.scene = Scene::with(&[BOX_AHEAD]);
    rig.steps(5).await;
    let after = rig.get_grid(None).await.unwrap();
    assert!(
        after.costs == before,
        "a lift camera frame changed the grid"
    );
    rig.shutdown().await;
}

// base_navigation's sensors: a 2-D lidar alone feeds the grid, so in a room
// whose walls the lidar sees, a navigation drives the base around a box the
// lidar sees to a goal behind it, without contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_alone_feeds_the_grid_and_a_box_it_sees_is_driven_around() {
    let mut rig = lidar_rig(Scene::with(&[&ROOM_WALLS[..], &[BOX_AHEAD]].concat())).await;
    let handle = rig.send_when_ready(&to(BEHIND_THE_BOX)).await;
    rig.run_checking(|base| {
        assert!(
            !touches(base, &BOX_AHEAD),
            "the base touched the box: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!(
        (x - BEHIND_THE_BOX[0]).hypot(y - BEHIND_THE_BOX[1]) < 0.2,
        "{data:?}"
    );
    rig.shutdown().await;
}

// A goal while the lidar the grid reads is silent is refused with
// resource_unavailable, naming the lidar.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_while_the_lidar_is_silent_is_refused_resource_unavailable_naming_it() {
    let mut rig = lidar_rig(Scene::open()).await;
    rig.ready().await;
    rig.world.lidars_on = false;
    rig.steps(silent_steps()).await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(&refusal.message, &["the lidar lidar", "source_timeout_s"]);
    rig.shutdown().await;
}

// A lidar that stops publishing fails the navigation in flight with
// resource_unavailable, naming the lidar.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_that_stops_publishing_fails_the_navigation_resource_unavailable_naming_it() {
    let mut rig = lidar_rig(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    rig.world.lidars_on = false;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["the lidar lidar"]);
    rig.shutdown().await;
}

// sensor_mounts' frames: a scan whose header names a frame other than the one
// describe_sensors gives the lidar is dropped, and a goal waits for the lidar,
// the refusal naming both frames; once its scans name its own frame, the
// navigator takes goals.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_scan_naming_another_frame_is_dropped_and_the_wait_says_why() {
    let mut rig = lidar_rig(Scene::open()).await;
    rig.world.scan_frame = Some("rear_lidar_frame");
    let refusal = rig
        .refusal_once(&goal(1.0, 0.0), |refusal| {
            refusal.message.contains("rear_lidar_frame")
        })
        .await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &[
            "the lidar lidar",
            "its scans arrive and are dropped",
            "\"rear_lidar_frame\"",
            "\"lidar_frame\"",
        ],
    );
    rig.world.scan_frame = None;
    rig.ready().await;
    rig.shutdown().await;
}

// base_navigation's sensors: a lidar that describe_sensors names carried by
// a part is refused, and a goal waits for it, the refusal naming the lidar,
// its carrier and what to run.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_a_part_carries_is_refused_naming_its_carrier() {
    let mut rig =
        Rig::start_with_lidars(params(), Scene::open(), &[], &[CARRIED_LIDAR], measured()).await;
    let refusal = rig
        .refusal_once(&goal(1.0, 0.0), |refusal| {
            refusal.message.contains("carries")
        })
        .await;
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &[
            "the lidar lidar",
            "\"left_arm\" carries",
            "a lidar fixed to the base",
        ],
    );
    rig.shutdown().await;
}

// base_navigation's grid, read from botshare's lidar alone: botshare's base
// turns at a goal near the first grid's edge as
// `turn_at_a_goal_near_the_grids_first_edge` gives it, its padded
// footprint's corners leaving the square the grid held when the goal was
// accepted: the grid centers on the base with each scan while the goal runs,
// where the base stood at the scan's first ray.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lidar_only_grid_rolls_with_the_base_while_a_goal_runs() {
    let rig = Rig::start_with_lidars(
        params(),
        Scene::open(),
        &[],
        &[BOTSHARE_LIDAR],
        measured_rectangle(BOTSHARE_FOOTPRINT),
    )
    .await;
    turn_at_a_goal_near_the_grids_first_edge(rig).await;
}

// ---------------------------------------------------------------------------
// Recoveries, the follow's retry, and the near-goal path.
// ---------------------------------------------------------------------------

/// The feedback's recoveries and the setpoint of each step a navigation, to
/// a pose or through poses, ran on, the step that ended it left out, every
/// setpoint stamped at or before the last of `steps` having arrived.
fn by_recoveries(rig: &Rig, steps: &[StepSeen]) -> Vec<(u32, Option<Setpoint>)> {
    steps
        .iter()
        .filter_map(|step| {
            step.recoveries()
                .map(|count| (count, rig.world.setpoint_at(step.at_ns).cloned()))
        })
        .collect()
}

/// Step the navigation in flight until it ends, then take every setpoint
/// through the step that ended it, the first of its release burst: the
/// steps.
async fn run_to_its_burst(rig: &mut Rig) -> Vec<StepSeen> {
    let steps = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    steps
}

/// `counted` as runs of the recoveries read and the setpoint streamed,
/// `count:forward/turn` or `count:none`, each with how many steps it held,
/// for a failing assertion's message.
fn timeline(counted: &[(u32, Option<Setpoint>)]) -> String {
    let label = |(count, setpoint): &(u32, Option<Setpoint>)| match setpoint {
        Some(s) => format!("{count}:{:.3}/{:.3}", forward(s), turn(s)),
        None => format!("{count}:none"),
    };
    let mut runs: Vec<(String, usize)> = Vec::new();
    for step in counted {
        let step = label(step);
        match runs.last_mut() {
            Some((last, held)) if *last == step => *held += 1,
            _ => runs.push((step, 1)),
        }
    }
    runs.iter()
        .map(|(step, held)| format!("{step} x{held}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The setpoints `counted` streamed while the feedback's recoveries was
/// `count`.
fn while_counting(counted: &[(u32, Option<Setpoint>)], count: u32) -> Vec<Setpoint> {
    counted
        .iter()
        .filter(|(at, _)| *at == count)
        .filter_map(|(_, setpoint)| setpoint.clone())
        .collect()
}

/// The values the feedback's recoveries took, in order, each once.
fn counts_taken(counted: &[(u32, Option<Setpoint>)]) -> Vec<u32> {
    let mut counts: Vec<u32> = counted.iter().map(|(count, _)| *count).collect();
    assert!(
        counts.windows(2).all(|pair| pair[0] <= pair[1]),
        "the recoveries only grow: {}",
        timeline(counted)
    );
    counts.dedup();
    counts
}

/// Asserts that the recovery wait of `counted`, which starts at the first
/// step whose recoveries read `count`, streams zero velocity at each step for
/// its 5 s: the try after the wait follows under the same count.
fn assert_the_wait(counted: &[(u32, Option<Setpoint>)], count: u32) {
    let waited = counted
        .iter()
        .skip_while(|(at, _)| *at != count)
        .take_while(|(at, setpoint)| *at == count && setpoint.as_ref().is_some_and(is_zero))
        .count();
    assert!(
        waited >= helpers::mock_base::steps_in(5.0),
        "the wait streams zero for its 5 s, one setpoint a step, {waited} steps: {}",
        timeline(counted)
    );
}

/// What a navigation whose plans find no path says when it fails.
const AFTER_THE_RECOVERIES: &str = "after the refresh, the turn, the wait and the back-up";

/// Asserts that `counted`, the steps of a navigation whose plans find no
/// path, ran the refresh, the turn, the wait and the back-up once each, in
/// order, with a try after each of the first three: the recoveries count 0
/// to 8, the tries before the turn stream nothing, the turn turns the base in
/// place counterclockwise, the wait streams zero for its 5 s, and only the
/// back-up drives backward.
fn assert_each_recovery_ran_once_in_order(counted: &[(u32, Option<Setpoint>)]) {
    assert_eq!(counts_taken(counted), (0..=8).collect::<Vec<u32>>());
    let before_the_turn: Vec<Setpoint> = (0..4)
        .flat_map(|count| while_counting(counted, count))
        .collect();
    assert!(
        before_the_turn.is_empty(),
        "the tries plan: {before_the_turn:?}"
    );
    assert!(
        while_counting(counted, 4)
            .iter()
            .any(|s| turns_in_place(s) && turn(s) > 0.0),
        "the turn turns the base in place counterclockwise"
    );
    assert_the_wait(counted, 6);
    let before_the_back_up: Vec<Setpoint> = (0..8)
        .flat_map(|count| while_counting(counted, count))
        .collect();
    assert!(
        before_the_back_up.iter().all(|s| forward(s) >= 0.0),
        "only the back-up moves the base backward"
    );
    assert!(
        while_counting(counted, 8).iter().any(|s| forward(s) < 0.0),
        "the back-up drives backward"
    );
}

// The pen closes during a follow. The replan and its retry find no path,
// and the refresh recovery stops the base as it waits for the next plan.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_refresh_after_a_failed_replan_stops_the_follow() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.world.release_plans(3);
    let _handle = rig.send_when_ready(&to(PEN_GOAL)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.0).await;
    rig.world.scene = Scene::with(&pen());
    let steps = rig.run_until_feedback(|f| f.recoveries == 2).await;
    let at = steps.last().unwrap().at_ns;
    assert_eq!(rig.world.plans_asked(), 3);
    assert!(
        rig.world
            .setpoint_at(at - STEP_NS)
            .is_some_and(|s| forward(s) > 0.0)
    );
    assert!(rig.world.setpoint_at(at).is_some_and(is_zero));
    rig.shutdown().await;
}

// A navigation whose plans find no path runs the refresh, the turn, the
// wait and the back-up, in base_navigation's order, once each, with a try
// after each of the first three, then fails with no_path. The feedback's
// recoveries counts each recovery and each retry's refresh: 1 the first
// plan's retry, 2 the refresh, 3 the retry of the try after it, 4 the turn,
// 5 the retry of the try after it, 6 the wait, 7 the retry of the try after
// it, 8 the back-up. The tries before the turn stream nothing, and no
// setpoint has a linear_velocity x below 0 before the back-up. A camera on
// each edge sees the pen whatever the base's heading.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn plans_that_find_no_path_run_each_recovery_once_in_order_then_fail_no_path() {
    let mut rig = Rig::start_with(params(), Scene::with(&pen()), &RING, measured()).await;
    let handle = rig.send_when_ready(&to(PEN_GOAL)).await;
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::NoPath, "{failure:?}");
    assert_names(&failure.message, &[AFTER_THE_RECOVERIES]);
    assert_each_recovery_ran_once_in_order(&by_recoveries(&rig, &steps));
    rig.shutdown().await;
}

// navigate_to_pose's max_speed_m_s caps the back-up recovery too: a
// navigation into the pen with max_speed_m_s 0.1, below the back-up speed of
// tests/parameters.json, 0.15 m/s, reaches its back-up, which drives backward,
// and no setpoint's linear_velocity has a norm above 0.1 m/s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_speed_caps_the_back_up_recovery() {
    let mut rig = Rig::start_with(params(), Scene::with(&pen()), &RING, measured()).await;
    let slow = GoalRequestData {
        max_speed_m_s: Some(0.1),
        ..to(PEN_GOAL)
    };
    let handle = rig.send_when_ready(&slow).await;
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::NoPath, "{failure:?}");
    let counted = by_recoveries(&rig, &steps);
    assert!(
        while_counting(&counted, 8).iter().any(|s| forward(s) < 0.0),
        "the back-up drives backward: {}",
        timeline(&counted)
    );
    let fastest = counted
        .iter()
        .filter_map(|(_, setpoint)| setpoint.as_ref())
        .map(speed)
        .fold(0.0, f64::max);
    assert!(fastest <= 0.1, "{fastest} m/s: {}", timeline(&counted));
    rig.shutdown().await;
}

// base_navigation's wait: a base that executes no motion while its path
// stays open fails the navigation with blocked after the recoveries: each
// follow makes no progress within the progress checker's time allowance, and
// the turn and the back-up run out of theirs, each 1 s here. The recoveries
// read 1 for the first follow's retry, 2 the refresh, 3 its try's retry, 4
// the turn, which fails and passes straight to the wait, 5, then 6 the retry
// of the try after the wait, 7 the back-up. The wait streams zero for its
// time and the navigation goes on after it, also on a base that never
// measures rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_base_that_executes_no_motion_fails_blocked_after_the_recoveries() {
    let quick = || {
        let mut quick = params();
        quick.movement_time_allowance_s = 1.0;
        quick.recoveries.turn_time_allowance_s = 1.0;
        quick.recoveries.back_up_time_allowance_s = 1.0;
        quick
    };
    for mode in [ModeReport::ByRest, ModeReport::Fixed("moving")] {
        let mut rig = Rig::start_with(quick(), Scene::open(), &[FRONT], measured()).await;
        rig.world.base.executes = false;
        rig.world.base.mode = mode;
        let handle = rig.send_when_ready(&goal(1.5, 0.0)).await;
        let steps = run_to_its_burst(&mut rig).await;
        let result = outcome::navigate_to_pose::result_of(&handle).await;
        let failure = outcome::navigate_to_pose::failure(&result);
        assert_eq!(failure.kind, FailureKind::Blocked, "{mode:?}: {failure:?}");
        let counted = by_recoveries(&rig, &steps);
        assert_eq!(
            counts_taken(&counted),
            (0..=7).collect::<Vec<u32>>(),
            "{mode:?}"
        );
        assert_the_wait(&counted, 5);
        let before_the_back_up: Vec<Setpoint> = (0..7)
            .flat_map(|count| while_counting(&counted, count))
            .collect();
        assert!(
            before_the_back_up.iter().all(|s| forward(s) >= 0.0),
            "{mode:?}: no setpoint has a linear_velocity x below 0 before the back-up"
        );
        assert!(
            while_counting(&counted, 7).iter().any(|s| forward(s) < 0.0),
            "{mode:?}: the back-up commands backward"
        );
        rig.shutdown().await;
    }
}

// After each recovery a try runs: a pen that opens during the wait is
// driven into by the try after the wait, and the navigation completes with
// the recoveries it ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_try_after_the_wait_drives_into_a_pen_that_opened_during_it() {
    let mut rig = Rig::start_with(params(), Scene::with(&pen()), &RING, measured()).await;
    let handle = rig.send_when_ready(&to(PEN_GOAL)).await;
    rig.run_until_feedback(|feedback| feedback.recoveries == 6)
        .await;
    rig.world.scene = Scene::with(&pen()[1..]);
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!((x - PEN_GOAL[0]).hypot(y - PEN_GOAL[1]) < 0.2, "{data:?}");
    let last = by_recoveries(&rig, &steps).last().map(|(count, _)| *count);
    assert_eq!(last, Some(6), "no recovery after the wait");
    rig.shutdown().await;
}

/// A box just behind the back edge, left of the center line: 0.03 m past the
/// padded footprint, 0.26 m from the robot frame's origin, outside the padded
/// footprint's inscribed radius, in cells the padded footprint's back left
/// corner sweeps once the base has turned about 0.5 rad counterclockwise, and
/// in the back camera's view, which hides nothing of the pen ahead.
const BOX_AT_THE_BACK_EDGE: Box3 = Box3::new([-0.31, 0.0, 0.0], [-0.26, 0.06, 0.4]);

// A turn recovery beside a box fails when its sweep meets the box, ending
// short of its angle, and the wait follows at once: the recoveries read 4 for
// the turn and 5 for the wait, with no try between, then the try after the
// wait and its retry, 6. The back-up, which the box behind the base blocks at
// its first step, ends the navigation in the step it starts, with no_path, as
// no follow ran.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_turn_recovery_whose_sweep_meets_a_box_fails_and_the_wait_follows() {
    let mut boxes = pen();
    boxes.push(BOX_AT_THE_BACK_EDGE);
    let mut rig = Rig::start_with(params(), Scene::with(&boxes), &RING, measured()).await;
    let handle = rig.send_when_ready(&to(PEN_GOAL)).await;
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let counted = by_recoveries(&rig, &steps);
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::NoPath,
        "{failure:?}: {}",
        timeline(&counted)
    );
    assert_names(&failure.message, &["the back-up"]);
    assert_eq!(
        counts_taken(&counted),
        (0..=6).collect::<Vec<u32>>(),
        "{}",
        timeline(&counted)
    );
    let wait_starts = steps
        .iter()
        .filter_map(StepSeen::navigation)
        .find(|feedback| feedback.recoveries == 5)
        .expect("the wait runs");
    let turned = yaw_of(wait_starts.current_pose.orientation);
    assert!(
        turned < 0.6,
        "the turn ends short of its 1.57 rad: {turned} rad"
    );
    assert_the_wait(&counted, 5);
    rig.shutdown().await;
}

// base_navigation's follow: a wall that appears 0.05 m before the base's front
// edge once its first plan, straight ahead, was asked leaves the controller no
// command that keeps the padded footprint off it along its arc. Once the plan
// arrives, the follow streams zero velocity for the failure tolerance, 0.3 s
// here, then fails and follows the path once more after fresh readings.
// The recovery count is 1. That follow fails the same
// way, and the refresh recovery runs, 2. The base never touches the wall.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_with_no_clear_command_fails_after_its_tolerance_then_follows_once_more() {
    let mut tolerant = params();
    tolerant.failure_tolerance_s = 0.3;
    let tolerance_s = tolerant.failure_tolerance_s;
    let mut rig = Rig::start_held_with(tolerant, Scene::open()).await;
    rig.world.release_plans(1);
    let _handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    let planned = rig.run_on(1).await;
    let wall = wall_ahead_of(&rig.world.base, 0.05);
    rig.world.scene.boxes.push(wall);
    let mut steps = planned;
    for _ in 0..DRIVE_STEPS {
        let step = rig.step().await;
        assert!(!step.goal_ended, "the navigation goes on");
        assert!(
            !touches(&rig.world.base, &wall),
            "{:?}",
            rig.world.base.truth
        );
        let count = step
            .navigation()
            .expect("the navigation's feedback")
            .recoveries;
        steps.push(step);
        if count == 2 {
            break;
        }
    }
    rig.fence().await;
    let counted = by_recoveries(&rig, &steps);
    assert_eq!(
        counts_taken(&counted),
        vec![0, 1, 2],
        "{}",
        timeline(&counted)
    );
    let followed: Vec<&(u32, Option<Setpoint>)> = counted
        .iter()
        .skip_while(|(_, setpoint)| setpoint.is_none())
        .filter(|(count, _)| *count < 2)
        .collect();
    assert!(
        followed
            .iter()
            .all(|(_, setpoint)| setpoint.as_ref().is_some_and(is_zero)),
        "zero velocity at each step of the follow and its retry: {}",
        timeline(&counted)
    );
    let tolerance_steps = helpers::mock_base::steps_in(tolerance_s);
    for count in [0, 1] {
        let zero_run = followed.iter().filter(|(at, _)| *at == count).count();
        assert!(
            zero_run > tolerance_steps,
            "follow {count} streams zero past the failure tolerance: {}",
            timeline(&counted)
        );
    }
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// The controller and the stop run apart from the planner.
// ---------------------------------------------------------------------------

// While the harness holds a plan unfinished, the controller and the stop
// send a setpoint at each 50 ms of the clock, the feedback goes out at each
// step, and a wall that the depth frames show ahead of the base slows it and
// stops it before contact, the plan still held. The first plan runs; the
// replan due a planning period into the follow is the one held. A near-goal
// distance of 0 keeps no path, so that replan is asked, and a failure
// tolerance as long as the steps after the wall keeps the follow going while
// the stop brings the base to rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn while_a_plan_is_held_each_step_sends_a_setpoint_and_a_wall_ahead_stops_the_base() {
    const AFTER_THE_WALL_S: f64 = 3.0;
    let mut held = params();
    held.near_goal_distance_m = 0.0;
    held.failure_tolerance_s = AFTER_THE_WALL_S;
    let mut rig = Rig::start_held_with(held, Scene::open()).await;
    rig.world.release_plans(1);
    let _handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    let mut cruise = rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    cruise.extend(rig.run_on(helpers::mock_base::steps_in(1.25)).await);
    let cruise_m_s = setpoints(&rig, &cruise)
        .iter()
        .map(forward)
        .fold(0.0, f64::max);
    let wall = wall_ahead_of(&rig.world.base, 0.8);
    rig.world.scene.boxes.push(wall);
    let mut speeds = Vec::new();
    let mut last_ns = rig.world.node_ns(rig.world.now_ns);
    for _ in 0..helpers::mock_base::steps_in(AFTER_THE_WALL_S) {
        let step = rig.step().await;
        assert!(!step.goal_ended, "the navigation goes on");
        assert!(step.navigation().is_some(), "feedback at each step");
        assert_eq!(
            step.at_ns - last_ns,
            STEP_NS,
            "a step at each 50 ms of the clock"
        );
        last_ns = step.at_ns;
        rig.world.until_setpoint_from(step.at_ns).await;
        let setpoint = rig
            .world
            .setpoint_at(step.at_ns)
            .expect("a setpoint at each step while the plan is held");
        speeds.push(forward(setpoint));
        assert!(
            !touches(&rig.world.base, &wall),
            "{:?}",
            rig.world.base.truth
        );
        if rig.world.base.velocity.linear_x() == 0.0 {
            break;
        }
    }
    assert_eq!(
        rig.world.base.velocity.linear_x(),
        0.0,
        "the base stops before the wall: {speeds:?}"
    );
    assert!(
        speeds
            .iter()
            .any(|&speed| speed > 0.0 && speed < cruise_m_s),
        "the base slows: {speeds:?}"
    );
    rig.shutdown().await;
}

// While the harness holds the first plan of a navigation, each step gives
// the feedback, the straight line to the goal, and streams nothing, as a
// navigation streams nothing before its first command; once the plan is let
// go, the navigation streams its first command, and no setpoint came before
// it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn while_the_first_plan_is_held_each_step_gives_feedback_and_streams_nothing() {
    let mut rig = Rig::start_held(Scene::open()).await;
    let _handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    let held = rig.run_on(helpers::mock_base::steps_in(1.5)).await;
    for step in &held {
        let feedback = step.navigation().expect("feedback at each step");
        assert_eq!(feedback.distance_remaining_m, 2.0, "the straight line");
    }
    rig.world.release_plans(1);
    let released_ns = rig.world.node_ns(rig.world.now_ns);
    let mut first_ns = None;
    for _ in 0..READY_STEPS {
        let step = rig.run_on(1).await;
        if let Some((at_ns, _)) = rig.world.setpoints_in(..).first() {
            first_ns = Some(*at_ns);
            break;
        }
        assert!(step[0].navigation().is_some(), "feedback at each step");
    }
    let first_ns = first_ns.expect("the first command once the plan finished");
    assert!(
        first_ns > released_ns,
        "the first setpoint at {first_ns} ns"
    );
    assert_streams_nothing(
        &rig.world.setpoints_in(held[0].at_ns..first_ns),
        "while the first plan is held",
    );
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// clear_grid.
// ---------------------------------------------------------------------------

// clear_grid empties the grid, so a goal at a box it held plans and moves the
// base; the box the camera sees again is marked again, and the navigation
// then fails with unreachable. The source timeout of 2.5 s keeps the dark
// camera from falling silent while the plan runs.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clear_grid_empties_the_grid_and_a_box_the_camera_sees_again_is_marked_again() {
    let mut dark = params();
    dark.source_timeout_s = 2.5;
    let mut rig = Rig::start_with(dark, Scene::with(&[BOX_AHEAD]), &[FRONT], measured()).await;
    let first = rig.send_when_ready(&to(AT_THE_BOX)).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&first).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable,
        "the grid holds the box"
    );
    rig.world.cameras_on = false;
    rig.steps(2).await;
    rig.clear_grid().await;
    let second = rig.send(&to(AT_THE_BOX)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.0).await;
    rig.world.cameras_on = true;
    rig.run_checking(|base| assert!(!touches(base, &BOX_AHEAD), "{:?}", base.truth))
        .await;
    let result = outcome::navigate_to_pose::result_of(&second).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable,
        "the box is marked again"
    );
    rig.shutdown().await;
}

/// One step of the navigation in flight, which goes on, the base clear of
/// `obstacle`: the step's feedback.
async fn step_clear_of(
    rig: &mut Rig,
    obstacle: &Box3,
    padded: [[f64; 2]; 4],
) -> navigate_to_pose::Feedback {
    let step = rig.run_on(1).await.remove(0);
    assert!(
        !outline_touches(padded, rig.world.base.truth, obstacle),
        "{:?}",
        rig.world.base.truth
    );
    step.navigation()
        .expect("a navigation's feedback at each step")
        .clone()
}

/// How much longer (m) than the straight way to [`BEHIND_THE_BOX`] a path
/// around [`BOX_AHEAD`], 0.6 m wide, is at least from where the base stands
/// in the clear_grid test, its first path and the one after the box is seen
/// again; a path through where the box stands is longer by less, its cells
/// along a line askew to the grid.
const AROUND_THE_BOX_M: f64 = 0.4;

/// How much longer than the straight way to [`BEHIND_THE_BOX`] from where
/// the drive_states its step read placed the robot frame the path of
/// `feedback` is (m).
fn detour(feedback: &navigate_to_pose::Feedback) -> f64 {
    let [x, y, _] = feedback.current_pose.position;
    let straight = (x - BEHIND_THE_BOX[0]).hypot(y - BEHIND_THE_BOX[1]);
    feedback.distance_remaining_m - straight
}

// clear_grid during a navigation empties the grid: the next plan, the camera
// dark, runs straight through where the box stands, while the stop still reads
// the camera's newest frame; once the camera sees the box again it is marked
// again, the next plan goes around it, and the navigation completes without
// contact. The source timeout of 2.5 s keeps the dark camera from falling
// silent within a planning period and the plan after it, and a near-goal
// distance of 0 keeps no path, so each planning period plans.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clear_grid_during_a_navigation_plans_on_the_emptied_grid_until_the_box_is_seen_again() {
    let padded = padded_rectangle(FOOTPRINT);
    let mut dark = params();
    dark.source_timeout_s = 2.5;
    dark.near_goal_distance_m = 0.0;
    let mut rig = Rig::start_with(dark, Scene::with(&[BOX_AHEAD]), &[FRONT], measured()).await;
    let handle = rig.send_when_ready(&to(BEHIND_THE_BOX)).await;
    let mut around = false;
    for _ in 0..helpers::mock_base::steps_in(2.0) {
        let feedback = step_clear_of(&mut rig, &BOX_AHEAD, padded).await;
        if detour(&feedback) > AROUND_THE_BOX_M {
            around = true;
            break;
        }
    }
    assert!(around, "the first path goes around the box");
    rig.world.cameras_on = false;
    rig.clear_grid().await;
    let mut straight = false;
    for _ in 0..helpers::mock_base::steps_in(2.0) {
        let feedback = step_clear_of(&mut rig, &BOX_AHEAD, padded).await;
        if detour(&feedback) < AROUND_THE_BOX_M {
            straight = true;
            break;
        }
    }
    assert!(
        straight,
        "a plan on the emptied grid runs straight through the box"
    );
    rig.world.cameras_on = true;
    let mut around_again = false;
    for _ in 0..helpers::mock_base::steps_in(2.0) {
        let feedback = step_clear_of(&mut rig, &BOX_AHEAD, padded).await;
        if detour(&feedback) > AROUND_THE_BOX_M {
            around_again = true;
            break;
        }
    }
    assert!(
        around_again,
        "the box seen again is marked again, and the path goes around it"
    );
    rig.run_checking(|base| {
        assert!(
            !outline_touches(padded, base.truth, &BOX_AHEAD),
            "{:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// How a goal ends: the replacement, the cancel, the holds, the silences and
// the release burst.
// ---------------------------------------------------------------------------

/// The stamp of the first setpoint at or after `from_ns` that is no zero,
/// stepping the goal in flight until one arrives.
async fn first_command_from(rig: &mut Rig, from_ns: i64) -> i64 {
    for _ in 0..DRIVE_STEPS {
        let command = rig
            .world
            .setpoints_in(from_ns..)
            .into_iter()
            .find(|(_, setpoint)| !is_zero(setpoint));
        if let Some((at_ns, _)) = command {
            return at_ns;
        }
        rig.run_on(1).await;
    }
    panic!("no command in {DRIVE_STEPS} steps");
}

// A second goal replaces a running navigation: the replaced navigation ends
// cancelled, its reason saying a new goal replaced it and its result where a
// drive_states the node took by then placed the robot frame, at that
// drive_states' timestamp; its burst streams zero velocity while the new goal
// plans, and the new goal's first command ends it, the base driving on into
// the new goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_goal_replaces_a_running_navigation_and_its_first_command_ends_the_burst() {
    let mut rig = Rig::start(Scene::open()).await;
    let first = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let replaced_ns = rig.world.node_ns(rig.world.now_ns);
    let second = rig.send(&goal(2.0, 0.6)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    let replaced = outcome::navigate_to_pose::result_of(&first).await;
    let (reason, data) = outcome::navigate_to_pose::cancelled(&replaced);
    assert_names(reason, &["a new goal replaced"]);
    assert!(ns(data.final_pose.timestamp) <= replaced_ns, "{data:?}");
    let (at, _) = rig.world.reported_at(data.final_pose.timestamp);
    assert_eq!(data.final_pose.position, [at.x, at.y, 0.0]);
    let command_ns = first_command_from(&mut rig, replaced_ns + 1).await;
    let burst = rig.world.setpoints_in(replaced_ns + 1..command_ns);
    assert!(
        !burst.is_empty() && burst.iter().all(|(_, setpoint)| is_zero(setpoint)),
        "the replaced goal's burst streams while the new goal plans: {burst:?}"
    );
    let driving = rig.run_on(10).await;
    rig.world.until_setpoint_from(ended_ns(&driving)).await;
    let commands = rig.world.setpoints_in(command_ns..);
    assert!(
        commands.iter().all(|(_, setpoint)| !is_zero(setpoint)),
        "the new goal's commands end the burst: {commands:?}"
    );
    assert!(
        rig.world.base.velocity.linear_x() > 0.0,
        "the base drives into the new goal"
    );
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&second).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

/// A navigation that `hold`, a follow_state other than following, ends: it
/// ends cancelled, its reason naming the hold and its result where the
/// drive_states that first reported the hold placed the robot frame, at its
/// timestamp; the ending brings no release burst, and the navigator streams
/// nothing and refuses a goal while the hold lasts, then accepts one once the
/// base follows again.
async fn a_hold_cancels_the_navigation(hold: FollowState) {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.follow_state = hold;
    let held = rig.step().await;
    let (first_report, first_ns) = (rig.world.base.odometry, rig.world.now_ns);
    if !held.goal_ended {
        rig.run_until_ended().await;
    }
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, data) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &[hold.as_str()]);
    assert_eq!(
        data.final_pose.position,
        [first_report.x, first_report.y, 0.0]
    );
    assert_eq!(ns(data.final_pose.timestamp), first_ns);
    rig.steps(10).await;
    let refused = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refused.kind, FailureKind::PreconditionFailed, "{refused:?}");
    rig.world.base.follow_state = FollowState::Following;
    rig.step().await;
    let next = rig.send_when_ready(&goal(1.0, 0.0)).await;
    assert!(next.accepted, "{:?}", next.refusal);
    let resumed_ns = first_command_from(&mut rig, held.at_ns).await;
    assert_streams_nothing(
        &rig.world.setpoints_in(held.at_ns..resumed_ns),
        &format!("{hold:?}, from its first report until the next navigation streams"),
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_before_the_first_plan_prevents_a_delayed_start() {
    let mut rig = Rig::start_held(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_on(1).await;
    rig.world.until_plans_asked(1).await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["robot_stop"]);
    rig.world.base.follow_state = FollowState::Following;
    rig.world.release_plans(1);
    rig.steps(helpers::mock_base::steps_in(1.0)).await;
    assert_streams_nothing(&rig.world.setpoints_in(..), "the stopped goal");
    rig.shutdown().await;
}

// A robot stop ends the navigation cancelled, its result where
// drive_states first reported it, and the navigator streams no setpoint
// until follow_state is following again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_cancels_the_navigation_and_nothing_streams_until_the_base_follows() {
    a_hold_cancels_the_navigation(FollowState::RobotStop).await;
}

// base_navigation's holds: the fleet hold, a halt of the stack or a base's
// node with no fleet listing, ends the navigation the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fleet_hold_cancels_the_navigation_and_nothing_streams_until_the_base_follows() {
    a_hold_cancels_the_navigation(FollowState::FleetHold).await;
}

// base_navigation's holds: a goal of the base's node, follower_goal, ends the
// navigation the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follower_goal_cancels_the_navigation_and_nothing_streams_until_the_base_follows() {
    a_hold_cancels_the_navigation(FollowState::FollowerGoal).await;
}

// A cancel during a navigation ends it cancelled at once, its result where
// the newest drive_states placed the robot frame, at its timestamp; the
// release burst follows, then nothing, and the base comes to rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_ends_the_navigation_at_once_then_the_release_burst_and_nothing() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    outcome::navigate_to_pose::cancel(&handle).await;
    let ended = rig.step().await;
    assert!(
        ended.goal_ended,
        "the cancel ends the navigation at the next step"
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (_, data) = outcome::navigate_to_pose::cancelled(&result);
    assert!(ns(data.final_pose.timestamp) <= ended.at_ns, "{data:?}");
    let (at, _) = rig.world.reported_at(data.final_pose.timestamp);
    assert_eq!(data.final_pose.position, [at.x, at.y, 0.0]);
    let after = rig.burst_after(ended.at_ns).await;
    assert_release_burst(ended.at_ns, &after);
    rig.shutdown().await;
}

// base_navigation's order of endings: a cancel comes before a new goal's
// acceptance, so a navigation whose caller cancelled it before a new goal
// arrived ends cancelled by that cancel, its result where the newest
// drive_states placed the robot frame, and the new goal replaces no goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_before_a_new_goal_ends_the_goal_by_the_cancel() {
    let mut rig = Rig::start(Scene::open()).await;
    let first = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let cancel_ns = rig.world.now_ns;
    outcome::navigate_to_pose::cancel(&first).await;
    let second = rig.send(&goal(1.0, 0.0)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    let result = outcome::navigate_to_pose::result_of(&first).await;
    let (reason, data) = outcome::navigate_to_pose::cancelled(&result);
    assert!(!reason.contains("a new goal replaced it"), "{reason}");
    assert!(ns(data.final_pose.timestamp) <= cancel_ns, "{data:?}");
    let (at, _) = rig.world.reported_at(data.final_pose.timestamp);
    assert_eq!(data.final_pose.position, [at.x, at.y, 0.0]);
    rig.shutdown().await;
}

/// A navigation driving at speed, cancelled: the step that ended it, the
/// first of its release burst.
async fn cancelled_at_speed(rig: &mut Rig, to: [f64; 2]) -> StepSeen {
    let handle = rig.send_when_ready(&goal(to[0], to[1])).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    outcome::navigate_to_pose::cancel(&handle).await;
    let ended = rig.step().await;
    assert!(ended.goal_ended, "the cancel ends the navigation");
    rig.world.until_setpoint_from(ended.at_ns).await;
    ended
}

// base_navigation's release burst: a drive_states that reports robot_stop
// during the burst ends it, short of its 3 setpoints over 0.25 s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_report_during_the_release_burst_ends_it() {
    let mut rig = Rig::start(Scene::open()).await;
    let ended = cancelled_at_speed(&mut rig, [2.0, 0.0]).await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.steps(6).await;
    rig.world.base.follow_state = FollowState::Following;
    rig.steps(2).await;
    let fence_ns = rig.fence().await;
    let burst = rig.world.setpoints_in(ended.at_ns..fence_ns);
    let span_ns = burst.last().map_or(0, |(at_ns, _)| at_ns - ended.at_ns);
    assert!(
        burst.iter().all(|(_, setpoint)| is_zero(setpoint))
            && (burst.len() < 3 || span_ns < 250_000_000),
        "the robot stop's report ends the burst: {burst:?}"
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_and_clear_between_steps_ends_the_release_burst() {
    let mut rig = Rig::start(Scene::open()).await;
    let ended = cancelled_at_speed(&mut rig, [2.0, 0.0]).await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.world.publish_drive_states(&rig.world.report()).await;
    rig.world.base.follow_state = FollowState::Following;
    rig.steps(2).await;
    let fence_ns = rig.fence().await;
    let burst = rig.world.setpoints_in(ended.at_ns..fence_ns);
    assert_eq!(burst.len(), 1, "the hold ends the release burst: {burst:?}");
    assert_eq!(burst[0].0, ended.at_ns);
    assert!(is_zero(&burst[0].1));
    rig.shutdown().await;
}

// base_navigation's release burst: a goal accepted during the burst ends it
// at its first setpoint, and the burst goes on while the goal plans.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_accepted_during_the_burst_ends_it_at_its_first_setpoint() {
    let mut rig = Rig::start(Scene::open()).await;
    let ended = cancelled_at_speed(&mut rig, [2.0, 0.0]).await;
    let second = rig.send(&goal(1.5, 0.3)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    let command_ns = first_command_from(&mut rig, ended.at_ns).await;
    let burst = rig.world.setpoints_in(ended.at_ns..command_ns);
    assert!(
        burst.len() >= 2 && burst.iter().all(|(_, setpoint)| is_zero(setpoint)),
        "the burst goes on while the new goal plans: {burst:?}"
    );
    let following = rig.run_on(5).await;
    rig.world.until_setpoint_from(ended_ns(&following)).await;
    let commands = rig.world.setpoints_in(command_ns..);
    assert!(
        commands.iter().all(|(_, setpoint)| !is_zero(setpoint)),
        "the new goal's setpoints, the burst over: {commands:?}"
    );
    rig.shutdown().await;
}

// A replacing goal whose first plan fails starts the release burst again
// from its failure: the replaced navigation ends cancelled and its burst
// streams while the new one plans; the new one fails with unreachable before
// its own first setpoint, and the burst starts again from that failure,
// 0.25 s and at least 3 setpoints, then nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replacing_goal_whose_first_plan_fails_starts_the_burst_again() {
    let side = Box3::new([1.5, 0.5, 0.0], [1.8, 0.8, 0.4]);
    let mut rig = Rig::start(Scene::with(&[side])).await;
    let first = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let second = rig.send(&goal(1.65, 0.65)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    let replaced = outcome::navigate_to_pose::result_of(&first).await;
    outcome::navigate_to_pose::cancelled(&replaced);
    let (ran, after) = ending(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&second).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable
    );
    let planning = setpoints(&rig, &ran[..ran.len() - 1]);
    assert!(
        !planning.is_empty() && planning.iter().all(is_zero),
        "the burst streams while the replacing goal plans: {planning:?}"
    );
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

// base_navigation's replacement: a goal accepted after a burst while the base
// still moves counts as before the base moves until its first setpoint, so
// its goal in collision fails it with unreachable.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_accepted_while_the_base_still_moves_counts_as_before_the_base_moves() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    cancelled_at_speed(&mut rig, [1.8, -1.2]).await;
    rig.steps(6).await;
    assert!(
        !rig.world.base.rests(),
        "the base still moves after the burst"
    );
    let second = rig.send(&to(AT_THE_BOX)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&second).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::Unreachable
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replayed_drive_states_expire_while_the_camera_and_transforms_advance() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let old = rig.world.report();
    let then = rig.world.now_ns;
    rig.world.base_reports = false;
    let mut ending = None;
    for _ in 0..20 {
        rig.world.advance();
        let current = rig.world.report();
        rig.world.publish_odometry_transform(&current).await;
        rig.world.publish_drive_states(&old).await;
        if rig
            .world
            .publish_and_see(&rig.harness.clock)
            .await
            .goal_ended
        {
            ending = Some(rig.world.now_ns - then);
            break;
        }
    }
    assert_eq!(ending, Some(11 * STEP_NS));
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
    assert_names(&failure.message, &["drive_states", "measurement"]);
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::ResourceUnavailable);
    assert_names(&refusal.message, &["drive_states", "measurement"]);
    rig.shutdown().await;
}

// A mock base whose drive_states fall silent fails the navigation with
// resource_unavailable, the navigator's setpoints falling to 0: the newest
// drive_states reported following and the navigator's stream was live, so
// the release burst follows the failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drive_states_that_fall_silent_fail_the_navigation_and_the_burst_follows() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base_reports = false;
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["sent no drive_states"]);
    rig.world.base_reports = true;
    let after = rig.burst_after(ended_ns(&ran)).await;
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

// An operator that frees the base takes the navigator's write access away:
// the navigation fails and nothing more is streamed, no release burst either,
// while the base brings itself to rest. A goal that moves the base is refused,
// and a plan, which moves nothing, is still made.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_whose_base_is_freed_fails_and_streams_nothing_more() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.free_the_base().await;
    let freed_ns = rig.world.now_ns;
    let ran = rig.run_until_ended().await;
    assert_eq!(ran.len(), 1, "the next step ends the navigation");
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["write access", "peppy node free"]);
    rig.steps(10).await;
    assert_streams_nothing(
        &rig.world.setpoints_in(freed_ns + 1..),
        "after the base was freed",
    );

    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::ResourceUnavailable);
    assert_names(&refusal.message, &["write access", "peppy node free"]);
    let plan = rig
        .send_compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await;
    assert!(plan.accepted, "{:?}", plan.refusal);
    rig.shutdown().await;
}

// A mock base whose odometry_start_timestamp changes fails the navigation
// with resource_unavailable, the setpoints falling to 0 in the burst, and
// describe_base is read again: a goal waits for that read and is refused
// while it does not answer, then accepted once it does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_odometry_start_fails_the_navigation_and_describe_base_is_read_again() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let restart_ns = rig.world.now_ns + STEP_NS;
    rig.world.base.start_odometry_over(restart_ns);
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["odometry started over"]);
    let unread = base_timeout_refusal(&mut rig).await;
    assert_eq!(unread.kind, FailureKind::ResourceUnavailable, "{unread:?}");
    assert_names(&unread.message, &["describe_base did not answer"]);
    within(
        "the read of the new start",
        rig.world
            .base_state
            .describe_base
            .next_request(ANSWER_BUDGET),
    )
    .await
    .expect("the node asks describe_base for the new start")
    .respond(measured())
    .await
    .expect("the answer goes");
    let fence_ns = rig.fence().await;
    assert_release_burst(
        ended_ns(&ran),
        &rig.world.setpoints_in(ended_ns(&ran)..fence_ns),
    );
    rig.shutdown().await;
}

/// A goal ended at `ended_ns` by a follow_state other than following, which
/// then ended: nothing streamed from that step until the fence after it.
async fn assert_no_burst_after(rig: &mut Rig, ended_ns: i64) {
    rig.world.base.follow_state = FollowState::Following;
    rig.steps(2).await;
    let fence_ns = rig.fence().await;
    assert_streams_nothing(
        &rig.world.setpoints_in(ended_ns..fence_ns),
        "from the hold's ending",
    );
}

// drive_states that report base_silence fail a navigation, and a spin with
// no timeout_s, with resource_unavailable naming the silence; the ending
// brings no burst during the hold.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_silence_of_the_bases_sensing_fails_a_navigation_and_an_unbounded_spin() {
    let mut rig = Rig::start(Scene::open()).await;
    let navigation = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.follow_state = FollowState::BaseSilence;
    let held = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&navigation).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["base_silence", "silence"]);
    rig.steps(5).await;
    assert_no_burst_after(&mut rig, ended_ns(&held)).await;
    rig.shutdown().await;

    let mut rig = Rig::start(Scene::open()).await;
    let turning = rig.send_spin_when_ready(&spin_by(PI, None)).await;
    rig.run_on(5).await;
    rig.world.base.follow_state = FollowState::BaseSilence;
    rig.run_until_ended().await;
    let result = outcome::spin::result_of(&turning).await;
    let failure = outcome::spin::failure(&result);
    assert_eq!(
        failure.kind,
        spin::FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["silence"]);
    rig.shutdown().await;
}

// drive_states that report base_mode fail a navigation and
// a spin with attempt_failed, naming the mode.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_bases_mode_holding_it_fails_a_navigation_and_a_spin_naming_the_mode() {
    let mut rig = Rig::start(Scene::open()).await;
    let navigation = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.follow_state = FollowState::BaseMode;
    rig.world.base.mode = ModeReport::Fixed("damped");
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&navigation).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::AttemptFailed, "{failure:?}");
    assert_names(&failure.message, &["base_mode", "damped"]);
    rig.shutdown().await;

    let mut rig = Rig::start(Scene::open()).await;
    let turning = rig.send_spin_when_ready(&spin_by(PI, None)).await;
    rig.run_on(5).await;
    rig.world.base.follow_state = FollowState::BaseMode;
    rig.world.base.mode = ModeReport::Fixed("damped");
    rig.run_until_ended().await;
    let result = outcome::spin::result_of(&turning).await;
    let failure = outcome::spin::failure(&result);
    assert_eq!(
        failure.kind,
        spin::FailureKind::AttemptFailed,
        "{failure:?}"
    );
    assert_names(&failure.message, &["damped"]);
    rig.shutdown().await;
}

// base_navigation's limbs: while drive_states reports following and
// parts_within_footprint false, the navigation fails with attempt_failed, the
// burst following; parts_within_footprint false during a hold ends the goal
// by its follow_state alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_limb_outside_the_footprint_fails_the_navigation_unless_a_hold_ends_it_first() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.parts_within_footprint = false;
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::AttemptFailed, "{failure:?}");
    assert_names(&failure.message, &["a limb left the footprint"]);
    rig.world.base.parts_within_footprint = true;
    let after = rig.burst_after(ended_ns(&ran)).await;
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;

    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.parts_within_footprint = false;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["robot_stop"]);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_footprint_warning_survives_the_drive_window_while_a_goal_waits_to_start() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let pending: outcome::navigate_to_pose::Sent =
        navigate_to_pose::send_goal(&rig.harness, &goal(2.0, 0.0), FEEDBACK_KEPT, ANSWER_BUDGET)
            .await
            .expect("the goal is answered")
            .into();
    assert!(pending.accepted);
    rig.world.base.parts_within_footprint = false;
    rig.step().await;
    rig.world.base.parts_within_footprint = true;
    rig.steps(silent_steps()).await;
    rig.world.lock.start_a_goal().await;
    rig.step().await;
    assert_nothing_streamed(&mut rig, "the interrupted navigation").await;
    let result = outcome::navigate_to_pose::result_of(&pending).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::AttemptFailed, "{failure:?}");
    assert_names(&failure.message, &["a limb left the footprint"]);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_footprint_warning_during_feedback_stops_the_same_step() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let held = rig.world.step_to_feedback(&rig.harness.clock).await;
    let step = rig.world.now_ns;
    for inside in [false, true] {
        rig.world.now_ns += 1;
        rig.world.base.parts_within_footprint = inside;
        rig.world.publish_drive_states(&rig.world.report()).await;
    }
    drop(held);
    assert!(rig.world.lock.until_stepped(step).await);
    rig.world.until_setpoint_from(step).await;
    let sent = rig.world.setpoints_in(step..);
    assert_eq!(sent.len(), 1);
    assert!(
        is_zero(&sent[0].1),
        "the release starts in the interrupted step"
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::AttemptFailed, "{failure:?}");
    assert_names(&failure.message, &["a limb left the footprint"]);
    rig.shutdown().await;
}

/// What happens in the step whose drive_states measures a spin's whole turn.
#[derive(Clone, Copy, Debug)]
enum AtTheTurnsEnd {
    /// The caller cancels the spin before that step.
    Cancel,
    /// That drive_states reports this follow_state.
    Holds(FollowState),
    /// That drive_states reports parts_within_footprint false.
    LimbLeaves,
    /// That drive_states reports a new odometry_start_timestamp.
    OdometryStartsOver,
}

/// The heading (rad) from which a spin of pi/2 from heading 0 has turned its
/// whole angle, within Nav2's 1e-6 rad.
const QUARTER_TURNED_RAD: f64 = FRAC_PI_2 - 1e-6;

/// A spin of pi/2 within `timeout_s`, none for no bound, `at_the_end`
/// happening in the step whose drive_states first measures its whole turn:
/// the number of the step that ended the spin from the acceptance, and the
/// spin's result. What happens there lasts, so it ends the spin by its rule
/// whichever step the node takes that drive_states at.
async fn spin_ending_with(
    timeout_s: Option<f64>,
    at_the_end: Option<AtTheTurnsEnd>,
) -> (usize, spin::ResultResponse) {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig
        .send_spin_when_ready(&spin_by(FRAC_PI_2, timeout_s))
        .await;
    let mut happened = false;
    for step in 1..=DRIVE_STEPS {
        rig.world.advance();
        if !happened && rig.world.base.odometry.yaw >= QUARTER_TURNED_RAD {
            happened = true;
            let base = &mut rig.world.base;
            match at_the_end {
                Some(AtTheTurnsEnd::Cancel) => outcome::spin::cancel(&handle).await,
                Some(AtTheTurnsEnd::Holds(hold)) => base.follow_state = hold,
                Some(AtTheTurnsEnd::LimbLeaves) => base.parts_within_footprint = false,
                Some(AtTheTurnsEnd::OdometryStartsOver) => {
                    base.odometry_start_ns = rig.world.now_ns;
                }
                None => {}
            }
        }
        let seen = rig.world.publish_and_see(&rig.harness.clock).await;
        if seen.goal_ended {
            let result = outcome::spin::result_of(&handle).await;
            rig.shutdown().await;
            return (step, result);
        }
    }
    panic!("the spin ran {DRIVE_STEPS} steps");
}

// base_navigation's order of endings within a step: in the step whose
// drive_states measures a spin's whole turn, a cancel ends the spin
// cancelled, a robot_stop report cancels it naming the hold,
// parts_within_footprint false fails it with attempt_failed, a new
// odometry_start_timestamp with resource_unavailable, and a timeout_s that
// passes in that step with timeout, each before its completion; a timeout_s
// that passes three steps later leaves it completed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ending_in_the_step_that_measures_a_spins_turn_comes_before_its_completion() {
    let (steps, completed) = spin_ending_with(None, None).await;
    outcome::spin::completed(&completed);
    let (_, cancelled) = spin_ending_with(None, Some(AtTheTurnsEnd::Cancel)).await;
    outcome::spin::cancelled(&cancelled);
    let (_, held) =
        spin_ending_with(None, Some(AtTheTurnsEnd::Holds(FollowState::RobotStop))).await;
    let (reason, _) = outcome::spin::cancelled(&held);
    assert_names(reason, &["robot_stop"]);
    let (_, limb) = spin_ending_with(None, Some(AtTheTurnsEnd::LimbLeaves)).await;
    let failure = outcome::spin::failure(&limb);
    assert_eq!(
        failure.kind,
        spin::FailureKind::AttemptFailed,
        "{failure:?}"
    );
    assert_names(&failure.message, &["a limb left the footprint"]);
    let (_, over) = spin_ending_with(None, Some(AtTheTurnsEnd::OdometryStartsOver)).await;
    let failure = outcome::spin::failure(&over);
    assert_eq!(
        failure.kind,
        spin::FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["odometry started over"]);
    let in_the_step_s = steps as f64 * DT - 0.001;
    let (_, timed_out) = spin_ending_with(Some(in_the_step_s), None).await;
    let failure = outcome::spin::failure(&timed_out);
    assert_eq!(failure.kind, spin::FailureKind::Timeout, "{failure:?}");
    let later_s = (steps + 3) as f64 * DT;
    outcome::spin::completed(&spin_ending_with(Some(later_s), None).await.1);
}

// base_navigation's endings: a goal completes at its end, a navigation once
// its goal checker finds the goal reached and a spin once the odometry
// measures its whole turn, on a base whose mode never reports it at rest, and
// the release burst follows each completion.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_completes_at_its_end_and_the_release_burst_follows() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.world.base.mode = ModeReport::Fixed("moving");
    let navigation = rig.send_when_ready(&goal(1.0, 0.0)).await;
    let (ran, after) = ending(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&navigation).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert!(
        (data.final_pose.position[0] - 1.0).abs() <= 0.1,
        "within the tolerance: {data:?}"
    );
    assert_release_burst(ended_ns(&ran), &after);
    let turning = rig.send_spin_when_ready(&spin_by(FRAC_PI_2, None)).await;
    let (ran, after) = ending(&mut rig).await;
    let result = outcome::spin::result_of(&turning).await;
    outcome::spin::completed(&result);
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// The moves: a spin, a drive_on_heading and a back_up.
// ---------------------------------------------------------------------------

/// What each of `steps` that a move ran on measured of its turn (rad) or its
/// distance (m), as its feedback gives it.
fn moved(steps: &[StepSeen]) -> Vec<f64> {
    steps
        .iter()
        .filter_map(|step| match &step.feedback {
            Some(Feedback::Spin(feedback)) => Some(feedback.angle_turned_rad),
            Some(Feedback::DriveOnHeading(feedback)) => Some(feedback.distance_traveled_m),
            Some(Feedback::BackUp(feedback)) => Some(feedback.distance_traveled_m),
            _ => None,
        })
        .collect()
}

/// Asserts that a move gave feedback at each of `steps` but the one that
/// ended it, what it measured growing and short of `end` until then.
fn assert_moved_short_of(steps: &[StepSeen], end: f64) {
    let moved = moved(steps);
    assert_eq!(
        moved.len() + 1,
        steps.len(),
        "feedback at each step: {moved:?}"
    );
    assert!(
        moved.windows(2).all(|pair| pair[0] <= pair[1]) && moved.iter().all(|&m| m < end),
        "the move measures its way to {end}: {moved:?}"
    );
}

// A replacement can arrive while the limiter still turns the base the
// other way. The spin measures the whole requested turn from acceptance.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_spin_reversing_a_turn_makes_the_requested_turn_from_its_start() {
    let mut rig = Rig::start(Scene::open()).await;
    let _left = rig.send_spin_when_ready(&spin_by(PI, None)).await;
    rig.run_until(|base| base.velocity.angular_z() > 1.4).await;
    let start = rig.world.base.truth.yaw;
    let right = rig.send_spin(&spin_by(-0.1, Some(4.0))).await;
    assert!(right.accepted, "{:?}", right.refusal);
    let steps = rig.run_until_ended().await;
    assert!(moved(&steps)[0] > 0.0);
    let result = outcome::spin::result_of(&right).await;
    let end = outcome::spin::completed(&result);
    assert!(yaw_of(end.final_pose.orientation) - start <= -0.1 + 1e-6);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_back_up_reversing_a_drive_covers_its_distance_from_its_start() {
    let mut rig = Rig::start(Scene::open()).await;
    let _drive = rig.send_drive_when_ready(&ahead(1.7, 0.5, None)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.48).await;
    let start = rig.world.base.truth.x;
    let reverse = rig.send_back_up(&back(0.05, 0.15, Some(4.0))).await;
    assert!(reverse.accepted, "{:?}", reverse.refusal);
    let steps = rig.run_until_ended().await;
    let result = outcome::back_up::result_of(&reverse).await;
    let end = outcome::back_up::completed(&result);
    assert!(start - end.final_pose.position[0] >= 0.05 - 1e-9);
    assert_moved_short_of(&steps, 0.05);
    rig.shutdown().await;
}

// The post is clear of a straight drive. Turning while the base still
// brakes from 0.5 m/s swings the front corner into it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_spin_replacing_a_drive_brakes_before_turning_beside_a_post() {
    brake_beside_post(CENTERED_FOOTPRINT, 0.312).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_offset_chassis_brakes_before_turning_beside_a_post() {
    brake_beside_post(BOTSHARE_FOOTPRINT, 0.312 + CELL_M).await;
}

async fn brake_beside_post(footprint: [[f64; 2]; 4], side: f64) {
    let post = Box3::new([0.655, side, 0.0], [0.695, side + 0.04, 0.5]);
    let padded = padded_rectangle(footprint);
    let mut rig = Rig::start_with_lidars(
        params(),
        Scene::with(&[post]),
        &[],
        &[BOTSHARE_LIDAR],
        measured_rectangle(footprint),
    )
    .await;
    let _drive = rig.send_drive_when_ready(&ahead(1.5, 0.5, None)).await;
    rig.run_until(|base| {
        assert!(
            !outline_touches(padded, base.truth, &post),
            "{:?}",
            base.truth
        );
        base.odometry.x > 0.18
    })
    .await;
    assert!(rig.world.base.velocity.linear_x() > 0.48);
    let spin = rig.send_spin(&spin_by(FRAC_PI_2, Some(1.8))).await;
    assert!(spin.accepted, "{:?}", spin.refusal);
    rig.run_checking(|base| {
        assert_eq!(base.truth.yaw, 0.0, "the base turns beside the post");
        assert!(
            !outline_touches(padded, base.truth, &post),
            "{:?}",
            base.truth
        );
    })
    .await;
    let result = outcome::spin::result_of(&spin).await;
    assert_eq!(
        outcome::spin::failure(&result).kind,
        spin::FailureKind::Timeout
    );
    assert!(rig.world.base.rests());
    assert_eq!(rig.world.base.odometry.yaw, 0.0);
    rig.shutdown().await;
}

// The base still turns through more than a right angle while it slows.
// Translation must wait for the heading it will drive along.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drive_replacing_a_spin_starts_from_the_heading_after_braking() {
    let limits = helpers::mock_base::Limits {
        angular_deceleration_rad_s2: 0.5,
        ..LIMITS
    };
    let mut rig = Rig::start_with_limits(params(), Scene::open(), &[FRONT], limits).await;
    let _spin = rig.send_spin_when_ready(&spin_by(2.0 * PI, None)).await;
    rig.run_until(|base| base.velocity.angular_z() > 1.4).await;
    let start = rig.world.base.odometry;
    let drive = rig.send_drive(&ahead(0.5, 0.3, Some(7.0))).await;
    assert!(drive.accepted, "{:?}", drive.refusal);
    let braking = rig
        .run_until(|base| base.velocity.angular_z().abs() <= limits.rest_rate_rad_s)
        .await;
    let stopped = rig.world.base.odometry;
    assert!(stopped.yaw - start.yaw > FRAC_PI_2);
    assert_eq!(stopped.distance_to([start.x, start.y]), 0.0);
    assert!(moved(&braking).iter().all(|&m| m == 0.0));
    let steps = rig.run_until_ended().await;
    assert_moved_short_of(&steps, 0.5);
    let result = outcome::drive_on_heading::result_of(&drive).await;
    let [x, y, _] = outcome::drive_on_heading::completed(&result)
        .final_pose
        .position;
    let (sin, cos) = stopped.yaw.sin_cos();
    assert!((x - stopped.x) * cos + (y - stopped.y) * sin >= 0.5 - 1e-9);
    rig.shutdown().await;
}

// Three meters fits the 5 m square on a diagonal. Braking brings the
// heading closer to +Y, where that distance leaves the square.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drive_whose_end_leaves_the_grid_while_braking_fails_rejected() {
    let mut rig = Rig::start(Scene::open()).await;
    let _spin = rig.send_spin_when_ready(&spin_by(PI, None)).await;
    rig.run_until(|base| base.odometry.yaw > 0.85).await;
    let drive = rig.send_drive(&ahead(3.0, 0.2, Some(2.0))).await;
    assert!(drive.accepted, "{:?}", drive.refusal);
    rig.run_until_ended().await;
    let result = outcome::drive_on_heading::result_of(&drive).await;
    let failure = outcome::drive_on_heading::failure(&result);
    assert_eq!(failure.kind, drive_on_heading::FailureKind::Rejected);
    assert_names(&failure.message, &["distance_m", "outside the grid"]);
    assert_eq!(rig.world.base.odometry.distance_to([0.0, 0.0]), 0.0);
    rig.shutdown().await;
}

// base_navigation's moves: a spin of pi/2 turns the base until the odometry
// measures pi/2 and completes at that step, its result where that
// drive_states placed the robot frame, at its timestamp; the base comes to
// rest after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_spin_turns_until_the_odometry_measures_its_angle_and_completes_there() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_spin_when_ready(&spin_by(FRAC_PI_2, None)).await;
    let steps = rig.run_until_ended().await;
    assert_moved_short_of(&steps, QUARTER_TURNED_RAD);
    let result = outcome::spin::result_of(&handle).await;
    let data = outcome::spin::completed(&result);
    let (end, _) = rig.world.reported_at(data.final_pose.timestamp);
    assert_eq!(data.final_pose.position, [end.x, end.y, 0.0]);
    assert!(end.yaw >= QUARTER_TURNED_RAD, "{data:?}");
    assert!(
        yaw_of(data.final_pose.orientation) >= QUARTER_TURNED_RAD,
        "{data:?}"
    );
    assert!(!rig.world.base.rests(), "the base still turns at the end");
    until_at_rest(&mut rig, 20).await;
    rig.shutdown().await;
}

// A drive_on_heading of 1 m and a back_up of 0.3 m each cover their
// distance as the odometry measures it and complete there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_drive_on_heading_and_a_back_up_cover_their_distance_and_complete_there() {
    let mut rig = Rig::start(Scene::open()).await;
    let forward_drive = rig.send_drive_when_ready(&ahead(1.0, 0.3, None)).await;
    let steps = rig.run_until_ended().await;
    assert_moved_short_of(&steps, 1.0);
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    assert!(
        ran.iter().all(|s| forward(s) >= 0.0 && turn(s) == 0.0),
        "{ran:?}"
    );
    let result = outcome::drive_on_heading::result_of(&forward_drive).await;
    let data = outcome::drive_on_heading::completed(&result);
    assert!(data.final_pose.position[0] >= 1.0 - 1e-9, "{data:?}");
    until_at_rest(&mut rig, 20).await;
    let start_x = rig.world.base.odometry.x;
    let backward_drive = rig.send_back_up(&back(0.3, 0.15, None)).await;
    assert!(backward_drive.accepted, "{:?}", backward_drive.refusal);
    let steps = rig.run_until_ended().await;
    assert_moved_short_of(&steps, 0.3);
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    assert!(ran.iter().all(|s| forward(s) <= 0.0), "{ran:?}");
    let result = outcome::back_up::result_of(&backward_drive).await;
    let data = outcome::back_up::completed(&result);
    assert!(
        start_x - data.final_pose.position[0] >= 0.3 - 1e-9,
        "{data:?}"
    );
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// A clock that lags the messages, and one that leaps.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rewind_steps_the_goal_and_its_release_burst_on_the_new_clock() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;

    rig.world.rewind_to(START_NS - STEP_NS);
    rig.world.base.start_odometry_over(rig.world.now_ns);
    let report = rig.world.report();
    rig.world.publish_drive_states(&report).await;
    let reset = rig.world.tick_and_see(&rig.harness.clock).await;
    assert!(reset.goal_ended);
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
    assert_names(&failure.message, &["odometry started over"]);
    let first = rig.world.setpoint_at(reset.at_ns).expect("a release zero");
    assert!(is_zero(first));
    assert_eq!(first.motion_epoch, rig.world.base.motion_epoch);

    rig.world.rewind_to(0);
    for step in 0..=6 {
        rig.world.now_ns = step * STEP_NS;
        rig.world.tick_and_see(&rig.harness.clock).await;
    }
    assert_release_burst(0, &rig.world.setpoints_in(..));
    rig.shutdown().await;
}

/// How far the lagging clock reads behind the messages' stamps (ns): 0.4 s,
/// most of drive_link's 0.5 s.
const CLOCK_LAG_NS: i64 = 400_000_000;

// The kickoff's clock lesson: on a clock that reads 0.4 s behind every
// message's stamp, the tree places each frame and the navigation, and the
// base drives to the goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn on_a_clock_that_lags_the_messages_a_navigation_completes() {
    let mut rig = Rig::start_lagging(Scene::with(&[BOX_AHEAD]), CLOCK_LAG_NS).await;
    let handle = rig.send_when_ready(&to(BEHIND_THE_BOX)).await;
    rig.run_checking(|base| assert!(!touches(base, &BOX_AHEAD), "{:?}", base.truth))
        .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// The kickoff's clock lesson, drive_link's deadman: the 0.5 s of silence
// count from the arrival of the newest drive_states on the node's clock,
// never from its stamp. The newest drive_states, stamped at the rig's step S,
// arrives while the node's clock reads S less a step less the lag, or a step
// later; the goal fails at the tenth or eleventh step after S, when the
// node's clock passes that arrival by more than 0.5 s; the clock passes the
// stamp by 0.5 s only at the nineteenth.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn on_a_lagging_clock_the_drive_states_deadman_counts_from_arrival() {
    let mut rig = Rig::start_lagging(Scene::open(), CLOCK_LAG_NS).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base_reports = false;
    let ran = rig.run_until_ended().await;
    assert!(
        (10..=11).contains(&ran.len()),
        "the goal ends at the tenth or eleventh silent step, at {}",
        ran.len()
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["sent no drive_states"]);
    rig.shutdown().await;
}

// The kickoff's clock lesson: a clock that leaps 0.65 s, the base's
// drive_states arriving meanwhile while it stood still, finds the newest
// arrival more than 0.5 s old: the navigation fails with resource_unavailable
// at the leap's step, and with the navigator's newest setpoint as old, its
// stream ended, no burst follows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clock_that_leaps_past_half_a_second_fails_the_navigation_with_no_burst() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let leaped = rig.leap(13).await;
    assert!(leaped.goal_ended, "the leap's step ends the navigation");
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["sent no drive_states"]);
    rig.steps(5).await;
    let fence_ns = rig.fence().await;
    assert_streams_nothing(
        &rig.world.setpoints_in(leaped.at_ns..fence_ns),
        "from the leap's step: its stream had ended",
    );
    rig.shutdown().await;
}

// The kickoff's clock lesson: a leap of 0.4 s leaves the navigation running:
// the leap's step streams a command, and the navigation completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clock_that_leaps_less_than_half_a_second_leaves_the_navigation_running() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let leaped = rig.leap(8).await;
    assert!(!leaped.goal_ended, "the navigation goes on");
    rig.world.until_setpoint_from(leaped.at_ns).await;
    assert!(
        rig.world.setpoint_at(leaped.at_ns).is_some(),
        "the leap's step streams"
    );
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// What the node logs.
// ---------------------------------------------------------------------------

// The setup logs a warning that names approach_velocity_scaling_dist
// and half the grid's side when the first exceeds the second, as Nav2's
// regulated pure pursuit warns.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_setup_warns_when_the_approach_scaling_distance_exceeds_half_the_grid() {
    keep_the_log("base_navigator", tracing::Level::INFO);
    let mut wide = params();
    wide.controller.approach_velocity_scaling_dist_m = 2.75;
    let rig = Rig::start_with(wide, Scene::open(), &[FRONT], measured()).await;
    let warned = logged_with(&[
        "approach_velocity_scaling_dist_m 2.75 m",
        "half of grid.side_m, 2.5 m",
    ]);
    assert_eq!(warned.len(), 1, "{warned:?}");
    rig.shutdown().await;
}

// Each describe_base read logs both of the stop's values, the time before a
// collision and the bound from source_timeout_s and the base's limits, and
// the larger, which the stop projects: decelerating at 0.5, the turn takes
// 3 s to rest from 1.5 rad/s, so the bound is the source timeout and 3 s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_describe_base_read_logs_both_horizons_of_the_stop() {
    const TURN_TO_REST_S: f64 = 3.0;
    keep_the_log("base_navigator", tracing::Level::INFO);
    let mut slow = base_answer(decelerating(0.5), "measured");
    slow.base_name = "slow_base".to_string();
    let mut rig = Rig::start_with(params(), Scene::open(), &[FRONT], slow).await;
    let handle = rig.send_when_ready(&goal(1.0, 0.0)).await;
    assert!(handle.accepted, "the base is read");
    let parameters = params();
    let projects_s = parameters
        .time_before_collision_s
        .max(parameters.source_timeout_s + TURN_TO_REST_S);
    let projects = format!("base slow_base: the stop projects {projects_s} s");
    let before_collision = format!(
        "time_before_collision_s {} s",
        parameters.time_before_collision_s
    );
    let logged = logged_with(&[
        &projects,
        &before_collision,
        &source_timeout_named(),
        &format!("{TURN_TO_REST_S} s to rest"),
    ]);
    assert_eq!(logged.len(), 1, "{logged:?}");
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// Navigations in map, on room_map's loaded map.
// ---------------------------------------------------------------------------

/// Where the world stands in the tests' maps: a quarter turn and a move, so a
/// map's boxes stay square to the world and a placement read the wrong way
/// round puts each cell elsewhere.
const MAP_FROM_WORLD: Planar = Planar {
    x: 1.0,
    y: -0.5,
    yaw: FRAC_PI_2,
};

/// A map turned 0.4 rad in the world and moved, which no axis of the world
/// lines up with.
const TURNED_MAP_FROM_WORLD: Planar = Planar {
    x: 1.0,
    y: -0.5,
    yaw: 0.4,
};

/// Where the base starts in a map of [`MAP_FROM_WORLD`]: the world's origin,
/// heading along the world's x, which is map's y.
const START_IN_MAP: [f64; 2] = [1.0, -0.5];

/// A goal 3 m ahead of where the base starts, along map's y, past the half
/// side of the grid of the floor.
const AHEAD_IN_MAP: [f64; 2] = [1.0, 2.5];

/// A navigation to `point` in map heading `yaw`, within 0.1 m and 0.2 rad.
fn in_map(point: [f64; 2], yaw: f64) -> GoalRequestData {
    GoalRequestData {
        target: GoalTarget {
            frame: Some(MAP_FRAME.to_string()),
            ..in_odom(point[0], point[1], yaw)
        },
        ..goal(0.0, 0.0)
    }
}

/// A navigation to [`AHEAD_IN_MAP`], heading along map's y.
fn ahead_in_map() -> GoalRequestData {
    in_map(AHEAD_IN_MAP, FRAC_PI_2)
}

/// Where the robot frame of `base` truly stands in a map placed at
/// `map_from_world`.
fn truly_in_map(base: &MockBase, map_from_world: Planar) -> Planar {
    room_map::placed(map_from_world, base.truth)
}

/// Whether the footprint at the base's true pose in the map touches `wall`.
fn touches_in_map(base: &MockBase, map_from_world: Planar, wall: &Box3) -> bool {
    footprint_touches(truly_in_map(base, map_from_world), wall)
}

#[test]
fn footprint_contact_includes_containment_and_partial_edge_contact() {
    let base = MockBase::new(LIMITS, ODOMETRY_STARTED_AT_NS);
    let inside = Box3::new([-0.01, -0.01, 0.0], [0.01, 0.01, 0.1]);
    let around = Box3::new([-0.5, -0.5, 0.0], [0.5, 0.5, 0.1]);
    assert!(touches(&base, &inside));
    assert!(touches(&base, &around));

    let front = FOOTPRINT[0][0];
    let post = |x| Box3::new([x, 0.005, 0.0], [0.3, 0.015, 0.1]);
    assert!(touches(&base, &post(-0.3)));
    assert!(touches(&base, &post(front - 0.001)));
    assert!(touches(&base, &post(front)));
    assert!(!touches(&base, &post(front.next_up())));
}

#[test]
fn footprint_contact_in_map_checks_the_rotated_edges() {
    let base = MockBase::new(LIMITS, ODOMETRY_STARTED_AT_NS);
    let map = Planar {
        x: 1.0,
        y: 0.0,
        yaw: std::f64::consts::FRAC_PI_4,
    };
    let post = |x, y| Box3::new([x, y, 0.0], [x + 0.01, y + 0.01, 0.1]);
    assert!(touches_in_map(&base, map, &post(1.26, 0.01)));
    assert!(!touches_in_map(&base, map, &post(1.19, 0.19)));
    assert!(!touches_in_map(&base, map, &post(1.19, -0.19)));
}

/// `world`, a box of the world, in a map placed at [`MAP_FROM_WORLD`], whose
/// quarter turn keeps it square.
fn map_box(world: &Box3) -> Box3 {
    let corner = |x, y| room_map::placed(MAP_FROM_WORLD, Planar { x, y, yaw: 0.0 });
    let (low, high) = (
        corner(world.min[0], world.min[1]),
        corner(world.max[0], world.max[1]),
    );
    Box3::new(
        [low.x.min(high.x), low.y.min(high.y), world.min[2]],
        [low.x.max(high.x), low.y.max(high.y), world.max[2]],
    )
}

/// get_map_state's answer: `map` loaded, or none, and whether mapping runs, a
/// set_initial_pose waits and the base is localized.
fn map_state(
    map: Option<&FakeMap>,
    mapping: bool,
    waiting: bool,
    localized: bool,
) -> get_map_state::ResponseData {
    get_map_state::ResponseData::new(
        map.map(FakeMap::described),
        mapping,
        false,
        waiting,
        localized,
    )
}

/// The rig with the cameras of `mounts` and the lidars of `lidars` before
/// `scene`, its plans running as `plans` says, its room_map link bound to a
/// fake that loaded `map` and localized the base in it, the world standing in
/// map at `map_from_world`: once the node logged the map's first grid and
/// knows the base and every sensor.
async fn room_rig(
    scene: Scene,
    mounts: &[Mount],
    lidars: &[LidarMount],
    plans: Plans,
    map: &FakeMap,
    map_from_world: Planar,
) -> Rig {
    room_rig_with(params(), scene, mounts, lidars, plans, map, map_from_world).await
}

/// [`room_rig`] with `params`.
async fn room_rig_with(
    params: peppygen::Parameters,
    scene: Scene,
    mounts: &[Mount],
    lidars: &[LidarMount],
    plans: Plans,
    map: &FakeMap,
    map_from_world: Planar,
) -> Rig {
    keep_the_log("base_navigator", tracing::Level::INFO);
    let room = RoomState::localized_in(map, map_from_world);
    let mut rig = Rig::start_in_room_with(params, scene, mounts, lidars, plans, room).await;
    rig.publish_grid(map).await;
    let first_grid = format!("the first grid of map {},", map.name);
    rig.until_logged(&[first_grid.as_str()]).await;
    rig.ready().await;
    rig
}

/// [`room_rig`] with the front camera before an open floor, each plan
/// starting at once, in a map of `occupied` named `name` placed at
/// [`MAP_FROM_WORLD`].
async fn open_room(name: &'static str, occupied: &[Box3]) -> Rig {
    let map = FakeMap::named(name, occupied);
    room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await
}

/// Asserts that the node streamed no setpoint before a fence spin sent now.
async fn assert_nothing_streamed(rig: &mut Rig, when: &str) {
    let fence_ns = rig.fence().await;
    assert_streams_nothing(&rig.world.setpoints_in(..fence_ns), when);
}

/// Asserts that a result's final pose, in `frame` at `position`, gives the
/// robot frame in map within 0.2 m of `target`, the tolerance and what the
/// base covers as it slows, and that the base truly stands there in a map
/// placed at `map_from_world`.
fn assert_reached_in_map(
    frame: &str,
    position: [f64; 3],
    rig: &Rig,
    map_from_world: Planar,
    target: [f64; 2],
) {
    assert_eq!(frame, MAP_FRAME, "{position:?}");
    let [x, y, _] = position;
    assert!((x - target[0]).hypot(y - target[1]) < 0.2, "{position:?}");
    let truly = truly_in_map(&rig.world.base, map_from_world);
    assert!(
        truly.distance_to(target) < 0.2,
        "the base truly stands at {truly:?} in map"
    );
}

/// Asserts that a feedback's pose, in `frame` at `position`, gives the robot
/// frame in map where map_poses places it at `timestamp`, the odometry of the
/// drive_states of that time placed in a map at `map_from_world`.
fn assert_placed_in_map(
    rig: &Rig,
    frame: &str,
    timestamp: SystemTime,
    position: [f64; 3],
    map_from_world: Planar,
) {
    assert_eq!(frame, MAP_FRAME);
    let (odometry, _) = rig.world.reported_at(timestamp);
    let expected = room_map::placed(map_from_world, odometry);
    let [x, y, _] = position;
    assert!(
        (x - expected.x).hypot(y - expected.y) < 1e-6,
        "{position:?} at {timestamp:?} against {expected:?}"
    );
}

// base_navigation's checks: a map-frame goal while room_map's get_map_state
// reports no map loaded is refused with not_localized, naming load_map, then
// set_initial_pose or reinitialize_global_localization, before anything
// moves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_with_no_map_loaded_is_refused_not_localized_naming_load_map() {
    let mut rig = open_room("no_map_loaded", &[]).await;
    rig.room().set(|room| {
        room.answer = map_state(None, false, false, false);
        room.estimate = None;
    });
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(&refusal.message, &["no map is loaded", TO_LOCALIZE]);
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal outside the loaded map's extent
// is refused with rejected, the message naming the extent, before anything
// moves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_outside_the_loaded_map_is_refused_rejected_naming_its_extent() {
    let mut rig = open_room("past_its_edge", &[]).await;
    let refusal = rig.refusal_stepping(&in_map([7.5, 0.0], 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::Rejected, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "outside the loaded map past_its_edge",
            "from x -3 m to 7 m and y -3 m to 3 m",
        ],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal while room_map's
// set_initial_pose waits for its scan is refused with precondition_failed,
// saying to send the goal again once it answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_while_set_initial_pose_waits_is_refused_precondition_failed() {
    let map = FakeMap::named("set_pose_waits", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.room()
        .set(|room| room.answer = map_state(Some(&map), false, true, true));
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed, "{refusal:?}");
    assert_names(
        &refusal.message,
        &["set_initial_pose waits for its scan", "once it answers"],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal while the base is not
// localized is refused with not_localized, naming set_initial_pose or
// reinitialize_global_localization and load_map, and, while a
// set_initial_pose waits, that it does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_while_the_base_is_not_localized_is_refused_naming_set_initial_pose() {
    let map = FakeMap::named("not_localized_yet", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.room()
        .set(|room| room.answer = map_state(Some(&map), false, true, false));
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "not localized in map not_localized_yet",
            "call set_initial_pose or reinitialize_global_localization",
            TO_LOCALIZE,
            "set_initial_pose waits for its scan",
        ],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal with several causes gets the
// kind of the earlier check: outside the map, rejected, before the base not
// localized, not_localized, before a set_initial_pose that waits,
// precondition_failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_with_two_causes_gets_the_kind_of_the_earlier_check() {
    let map = FakeMap::named("two_causes", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.room()
        .set(|room| room.answer = map_state(Some(&map), false, true, false));
    let outside = rig.refusal_stepping(&in_map([7.5, 0.0], 0.0)).await;
    assert_eq!(outside.kind, FailureKind::Rejected, "{outside:?}");
    let inside = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(inside.kind, FailureKind::NotLocalized, "{inside:?}");
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal while room_map's get_map_state
// gives no answer within the source timeout of the node's clock is refused
// with not_localized, as no node serves room_map, naming get_map_state and
// load_map, then set_initial_pose or reinitialize_global_localization.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_while_get_map_state_gives_no_answer_is_refused_not_localized_naming_it() {
    let mut rig = open_room("silent_mapper", &[]).await;
    rig.room().set(|room| room.answers = false);
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "room_map's get_map_state gave no answer",
            &source_timeout_named(),
            TO_LOCALIZE,
        ],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal before any grid of the loaded
// map arrived waits for one within the source timeout, as Nav2's planner waits
// for its static layer's first map, and is refused with not_localized, naming
// map_grids and load_map, then set_initial_pose or
// reinitialize_global_localization.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_before_a_grid_of_its_map_is_refused_not_localized_naming_map_grids() {
    let map = FakeMap::named("no_grid_yet", &[]);
    let room = RoomState::localized_in(&map, MAP_FROM_WORLD);
    let mut rig = Rig::start_in_room(Scene::open(), &[FRONT], &[], Plans::AtOnce, room).await;
    rig.ready().await;
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "no map_grids of map no_grid_yet arrived",
            &source_timeout_named(),
            TO_LOCALIZE,
        ],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal for which no map_poses that
// reports the base localized arrives within the source timeout is refused
// with not_localized, naming map_poses and load_map, then set_initial_pose or
// reinitialize_global_localization.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_with_no_map_poses_within_the_source_timeout_is_refused_naming_map_poses() {
    let mut rig = open_room("no_map_poses", &[]).await;
    rig.room().set(|room| room.poses_on = false);
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &[
            "no map_poses of map no_map_poses",
            &source_timeout_named(),
            TO_LOCALIZE,
        ],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's map-frame navigation: a goal in a map turned and moved in
// the world drives the base to its place in map, by map_poses; each feedback
// and the result give the robot frame in map, where map_poses places it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_drives_the_base_to_its_place_by_map_poses() {
    let map = FakeMap::named("turned_map", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        TURNED_MAP_FROM_WORLD,
    )
    .await;
    let target = [2.2, 0.3];
    let handle = rig.send_stepping(&in_map(target, 0.4)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    for feedback in ran.iter().filter_map(StepSeen::navigation) {
        let pose = &feedback.current_pose;
        assert_placed_in_map(
            &rig,
            &pose.frame,
            pose.timestamp,
            pose.position,
            TURNED_MAP_FROM_WORLD,
        );
    }
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        TURNED_MAP_FROM_WORLD,
        target,
    );
    rig.shutdown().await;
}

// base_navigation's map-frame navigation: a goal 3 m ahead, past the half
// side of the grid of the floor, 2.5 m, is planned on the loaded map's grid
// and reached.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_past_the_grid_of_the_floor_is_planned_on_the_loaded_map_and_reached() {
    let mut rig = open_room("past_the_floor_grid", &[]).await;
    assert!(
        AHEAD_IN_MAP[1] - START_IN_MAP[1] > grid_half_side_m(),
        "a goal past the grid's half side"
    );
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

/// A wall of the map across the way ahead of the base, from map's y 1.0 m to
/// 1.1 m, with a doorway from map's x 2.0 m to 3.2 m, which no camera sees.
fn wall_with_a_doorway() -> [Box3; 2] {
    [
        Box3::new([-3.0, 1.0, 0.0], [2.0, 1.1, 0.4]),
        Box3::new([3.2, 1.0, 0.0], [7.0, 1.1, 0.4]),
    ]
}

/// The steps of a map goal past [`wall_with_a_doorway`], the grid emptied by
/// clear_grid once the base comes within 0.5 m of the wall when `clear`, each
/// checked: the base never touches the wall, and the goal is reached.
async fn through_the_doorway(name: &'static str, clear: bool) {
    let walls = wall_with_a_doorway();
    let mut rig = open_room(name, &walls).await;
    let target = [1.0, 2.2];
    let handle = rig.send_stepping(&in_map(target, FRAC_PI_2)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let mut cleared = !clear;
    for _ in 0..DRIVE_STEPS {
        let step = rig.step().await;
        let base = &rig.world.base;
        for wall in &walls {
            assert!(
                !touches_in_map(base, MAP_FROM_WORLD, wall),
                "the base touched the map's wall: {:?}",
                truly_in_map(base, MAP_FROM_WORLD)
            );
        }
        if !cleared && truly_in_map(base, MAP_FROM_WORLD).y > 0.5 {
            rig.clear_grid().await;
            cleared = true;
        }
        if step.goal_ended {
            break;
        }
    }
    assert!(cleared, "the base came within 0.5 m of the wall");
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        target,
    );
    rig.shutdown().await;
}

// base_navigation's map-frame navigation counts occupied each cell the loaded
// map holds occupied: a wall only the map holds, across the way, is driven
// around through its doorway without contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_wall_only_the_loaded_map_holds_is_driven_around_through_its_doorway() {
    through_the_doorway("doorway", false).await;
}

// base_navigation's clear_grid: the cells the loaded map holds occupied stay
// occupied for a map-frame navigation, so a clearing before the map's wall
// leaves the base driving around it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn clear_grid_during_a_map_goal_keeps_the_maps_cells() {
    through_the_doorway("doorway_cleared", true).await;
}

// base_navigation's map-frame navigation: a box the loaded map does not hold,
// which the lidar alone sees, is driven around to a goal behind it, without
// contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_box_the_loaded_map_does_not_hold_is_driven_around() {
    let map = FakeMap::named("box_unmapped", &[]);
    let mut rig = room_rig(
        Scene::with(&[BOX_AHEAD]),
        &[],
        &[LIDAR],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    let behind = room_map::placed(
        MAP_FROM_WORLD,
        Planar {
            x: BEHIND_THE_BOX[0],
            y: BEHIND_THE_BOX[1],
            yaw: 0.0,
        },
    );
    let target = [behind.x, behind.y];
    let handle = rig.send_stepping(&in_map(target, behind.yaw)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_checking(|base| {
        assert!(
            !touches(base, &BOX_AHEAD),
            "the base touched the box: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        target,
    );
    rig.shutdown().await;
}

// base_navigation's tries: a map-frame navigation fails with
// start_in_collision when a cell the loaded map holds occupied lies within
// the padded footprint's inscribed radius of the robot frame's origin, under
// the footprint, before the base moves; it streams nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_while_a_map_cell_lies_within_the_inscribed_radius_fails_start_in_collision_before_the_base_moves()
 {
    let under_the_base = Box3::new([1.1, -0.6, 0.0], [1.15, -0.4, 0.4]);
    let mut rig = open_room("cell_under_the_base", &[under_the_base]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::StartInCollision, "{failure:?}");
    let after = rig.burst_after(ran[0].at_ns).await;
    assert_streams_nothing(&after, "the failed navigation, and after it");
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// base_navigation's tries: a navigation in map keeps a path shorter than
// near_goal_distance_m whose far poses lie past the grid of the floor, judged
// on the grid in map its plan ran on, where Nav2's ValidatePath judges the
// path left on the planner's global costmap: the base follows it for three
// planning periods and the node asks no plan after the first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_path_near_its_goal_past_the_grid_of_the_floor_is_kept() {
    let map = FakeMap::named("kept_past_the_floor", &[]);
    let mut rig = room_rig_with(
        params(),
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.world.release_plans(1);
    let target = [START_IN_MAP[0], START_IN_MAP[1] + 3.3];
    assert!(
        target[1] - START_IN_MAP[1] > grid_half_side_m() + 0.5,
        "the goal lies past the grid of the floor a planning period into the follow"
    );
    let handle = rig.send_stepping(&in_map(target, FRAC_PI_2)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_on(helpers::mock_base::steps_in(3.0)).await;
    assert_eq!(rig.world.plans_asked(), 1, "the path is kept");
    rig.shutdown().await;
}

// base_navigation's tries: a navigation in map judges a pose of the path it
// keeps on the grid of the floor's newest readings where the pose lies on it:
// a box that appears on the kept path inside the grid of the floor after its
// plan, which the front camera sees, makes the node plan again at a planning
// period before any recovery, and the base drives around the box to its goal
// without contact.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_box_on_a_kept_map_path_inside_the_grid_of_the_floor_is_planned_around() {
    let map = FakeMap::named("box_on_the_kept_path", &[]);
    let mut rig = room_rig_with(
        params(),
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.world.release_plans(READY_STEPS);
    let target = [START_IN_MAP[0], START_IN_MAP[1] + 3.3];
    let handle = rig.send_stepping(&in_map(target, FRAC_PI_2)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    let asked = rig.world.plans_asked();
    let ahead = rig.world.base.truth.x + 1.5;
    let on_the_path = Box3::new([ahead, -0.3, 0.0], [ahead + 0.3, 0.3, 0.4]);
    rig.world.scene.boxes.push(on_the_path);
    let mut replanned = false;
    for _ in 0..helpers::mock_base::steps_in(2.0) {
        let step = rig.step().await;
        assert!(!step.goal_ended, "the navigation goes on");
        assert!(
            !touches(&rig.world.base, &on_the_path),
            "{:?}",
            rig.world.base.truth
        );
        if rig.world.plans_asked() > asked {
            assert_eq!(
                step.navigation().map(|feedback| feedback.recoveries),
                Some(0),
                "the kept path's check asks the plan, before any recovery"
            );
            replanned = true;
            break;
        }
    }
    assert!(replanned, "a plan is asked within two planning periods");
    rig.run_checking(|base| {
        assert!(
            !touches(base, &on_the_path),
            "the base touched the box: {:?}",
            base.truth
        )
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        target,
    );
    rig.shutdown().await;
}

/// The rig of [`open_room`] in a map named `name`, a goal to [`AHEAD_IN_MAP`]
/// sent, the base driving faster than 0.2 m/s.
async fn driving_in_map(name: &'static str) -> (Rig, outcome::navigate_to_pose::Sent) {
    let mut rig = open_room(name, &[]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    (rig, handle)
}

/// Asserts that the navigation of `handle` ends, failed with not_localized,
/// its message naming each of `parts`, and brings the base to rest by the
/// release burst, nothing streaming after it.
async fn ends_not_localized(
    mut rig: Rig,
    handle: &outcome::navigate_to_pose::Sent,
    parts: &[&str],
) {
    let (ran, after) = ending(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::NotLocalized, "{failure:?}");
    assert_names(&failure.message, parts);
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_localization_during_feedback_stops_the_same_step() {
    let (mut rig, handle) = driving_in_map("lost").await;
    let held = rig.world.step_to_feedback(&rig.harness.clock).await;
    let step = rig.world.now_ns;
    rig.room().set(|room| room.unlocalized_poses = 1);
    rig.room().follow_report(rig.world.report()).await;
    rig.world.lock.until_taken().await;
    drop(held);
    assert!(rig.world.lock.until_stepped(step).await);
    rig.world.until_setpoint_from(step).await;
    let sent = rig.world.setpoints_in(step..);
    assert_eq!(sent.len(), 1);
    assert!(
        is_zero(&sent[0].1),
        "command after localization loss: {:?}",
        sent[0].1
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    assert_eq!(
        outcome::navigate_to_pose::failure(&result).kind,
        FailureKind::NotLocalized
    );
    rig.shutdown().await;
}

// Fresh drive_states and camera frames continue while the mapper repeats an old scan.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replaying_a_map_pose_does_not_keep_a_moving_base_localized() {
    let (rig, handle) = driving_in_map("replay").await;
    let old = rig.world.report();
    rig.room().set(|room| room.replay = Some(old));
    ends_not_localized(
        rig,
        &handle,
        &["no map_poses of map replay", &source_timeout_named()],
    )
    .await;
}

// base_navigation's tries: a load_map during a map-frame navigation, which
// forgets room_map's estimate and publishes the grid of the new load at once,
// brings the base to rest and fails the navigation with not_localized by that
// grid, before the source timeout passes with no map_poses, the message naming
// the change and load_map.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_map_during_a_map_goal_brings_the_base_to_rest_and_fails_not_localized() {
    let (rig, handle) = driving_in_map("loaded_again").await;
    rig.room().set(|room| room.estimate = None);
    let loaded = FakeMap::named("loaded_again", &[]).loaded_again(Duration::from_secs(1));
    rig.publish_grid(&loaded).await;
    ends_not_localized(
        rig,
        &handle,
        &[
            "the loaded map changed",
            "map loaded_again loaded again",
            "load_map",
        ],
    )
    .await;
}

// base_navigation's tries: a start_mapping during a map-frame navigation,
// whose map_poses name the new map, brings the base to rest and fails the
// navigation with not_localized, naming the new map and start_mapping.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_mapping_during_a_map_goal_brings_the_base_to_rest_and_fails_not_localized() {
    let (rig, handle) = driving_in_map("before_mapping").await;
    rig.room().set(|room| {
        if let Some(estimate) = room.estimate.as_mut() {
            estimate.map_name = "new_map";
        }
    });
    ends_not_localized(
        rig,
        &handle,
        &["map_poses names map new_map", "start_mapping"],
    )
    .await;
}

// base_navigation's tries: a remove_map of the loaded map during a map-frame
// navigation, after which room_map holds no estimate and publishes no
// map_poses, brings the base to rest and fails the navigation with
// not_localized once the source timeout passes, naming the silence and its
// causes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn remove_map_during_a_map_goal_brings_the_base_to_rest_and_fails_not_localized() {
    let (rig, handle) = driving_in_map("removed").await;
    rig.room().set(|room| room.estimate = None);
    ends_not_localized(
        rig,
        &handle,
        &[
            "no map_poses of map removed",
            &format!("longer than {}", source_timeout_named()),
            "remove_map",
            "the lidar or the mapper is silent",
        ],
    )
    .await;
}

// base_navigation's tries: a finish_mapping during a map-frame navigation
// publishes the saved map's grid, a box off the way now in it, with the
// map_load_timestamp of the mapping it finishes, and keeps room_map's
// estimate, so the navigation goes on and completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn finish_mapping_during_a_map_goal_keeps_it_going() {
    let (mut rig, handle) = driving_in_map("being_mapped").await;
    let off_the_way = Box3::new([5.0, -2.5, 0.0], [5.5, -2.0, 0.4]);
    rig.publish_grid(&FakeMap::named("being_mapped", &[off_the_way]))
        .await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

// base_navigation's tries: a load_map of the loaded map answered by a prompt
// set_initial_pose, whose map_poses go on, brings the base to rest and fails
// the navigation with not_localized by the grid of the new load, its
// map_load_timestamp new, the message naming the load.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_load_whose_map_poses_go_on_brings_the_base_to_rest_and_fails_not_localized() {
    let (rig, handle) = driving_in_map("loaded_on").await;
    let loaded = FakeMap::named("loaded_on", &[]).loaded_again(Duration::from_secs(1));
    rig.publish_grid(&loaded).await;
    ends_not_localized(
        rig,
        &handle,
        &[
            "the loaded map changed",
            "map loaded_on loaded again",
            "load_map",
        ],
    )
    .await;
}

// base_navigation's tries: a map-frame navigation whose scans stop matching
// the map, its map_poses reporting the base not localized, brings the base to
// rest and fails with not_localized, naming why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_whose_scans_stop_matching_brings_the_base_to_rest_and_fails_not_localized() {
    let (rig, handle) = driving_in_map("lost_match").await;
    rig.room().set(|room| room.unlocalized_poses = usize::MAX);
    ends_not_localized(
        rig,
        &handle,
        &[
            "reports the base not localized in map lost_match",
            "scans stop matching",
        ],
    )
    .await;
}

// base_navigation's checks: a map-frame goal sent once get_map_state reports
// the base localized, and before the first map_poses that reports it, waits
// for that map_poses within the source timeout, is admitted, and completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_before_the_first_localized_map_poses_is_admitted_and_completes() {
    let mut rig = open_room("late_map_poses", &[]).await;
    rig.room().set(|room| room.poses_on = false);
    rig.steps(2).await;
    rig.room().set(|room| {
        room.poses_on = true;
        room.unlocalized_poses = 4;
    });
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

// base_navigation's checks: once the base's odometry starts over, a
// map-frame goal sent before room_map's next map_poses waits for a map_poses
// placed in the new odometry, and plans and drives from where it places map:
// the base truly reaches its goal, 1 m from where the odometry before placed
// it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn after_an_odometry_restart_a_map_goal_waits_and_plans_from_the_new_placement() {
    let mut rig = open_room("restarted_odometry", &[]).await;
    let drive = rig.send_drive_when_ready(&ahead(1.0, 0.3, None)).await;
    assert!(drive.accepted, "{:?}", drive.refusal);
    rig.run_until_ended().await;
    until_at_rest(&mut rig, DRIVE_STEPS).await;
    rig.room().set(|room| room.poses_on = false);
    rig.answer_describe_base(measured());
    let restart_ns = rig.world.now_ns + STEP_NS;
    rig.world.base.start_odometry_over(restart_ns);
    rig.ready().await;
    rig.room().set(|room| {
        room.poses_on = true;
        room.skip_poses = 4;
    });
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

// A pose from before a restart arrives between the new drive_states and the
// new odometry transform, then again after the goal asks get_map_state.
// Only a pose carrying the new odometry's transform admits a goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_poses_of_the_odometry_before_a_restart_admits_no_goal_sent_after_it() {
    let mut rig = open_room("late_old_map_poses", &[]).await;
    let drive = rig.send_drive_when_ready(&ahead(1.0, 0.3, None)).await;
    assert!(drive.accepted, "{:?}", drive.refusal);
    rig.run_until_ended().await;
    until_at_rest(&mut rig, DRIVE_STEPS).await;
    let before_the_restart = rig.world.report();
    rig.answer_describe_base(measured());
    let restart_ns = rig.world.now_ns + STEP_NS;
    rig.world.base.start_odometry_over(restart_ns);
    rig.world.advance();
    let report = rig.world.report();
    rig.world.publish_drive_states(&report).await;
    rig.room().follow_report(before_the_restart).await;
    rig.world.publish_odometry_transform(&report).await;
    rig.world.tick_and_see(&rig.harness.clock).await;
    rig.room()
        .set(|room| room.replay = Some(before_the_restart));
    rig.ready().await;
    let sent_ns = rig.world.now_ns;
    let refusal = rig.refusal_stepping(&ahead_in_map()).await;
    assert_eq!(refusal.kind, FailureKind::NotLocalized, "{refusal:?}");
    assert_names(
        &refusal.message,
        &["no map_poses of map late_old_map_poses"],
    );
    assert_streams_nothing(
        &rig.world.setpoints_in(sent_ns..rig.world.now_ns),
        "the previous odometry pose",
    );
    rig.room().set(|room| room.replay = None);
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_odometry_restart_while_a_map_goal_waits_for_localization_refuses_it() {
    let mut rig = open_room("restart_at_admission", &[]).await;
    rig.room().set(|room| room.poses_on = false);
    let mut answered = rig.room().answered();
    answered.borrow_and_update();
    let goal = ahead_in_map();
    let refusal = {
        let sent = navigate_to_pose::send_goal(&rig.harness, &goal, FEEDBACK_KEPT, ANSWER_BUDGET);
        tokio::pin!(sent);
        tokio::select! {
            _ = &mut sent => panic!("the goal waits for a map pose"),
            changed = answered.changed() => changed.expect("the fake answers get_map_state"),
        }
        rig.answer_describe_base(measured());
        rig.world
            .base
            .start_odometry_over(rig.world.now_ns + STEP_NS);
        rig.world.step(&rig.harness.clock).await;
        get_grid::poll(
            &rig.harness,
            &get_grid::RequestData { frame: None },
            ANSWER_BUDGET,
        )
        .await
        .expect("the grid of the new odometry is ready for a reading");
        rig.world.step(&rig.harness.clock).await;
        rig.room().set(|room| room.poses_on = true);
        rig.world
            .answer_stepping(&rig.harness.clock, sent)
            .await
            .refusal
            .expect("the goal spans two starts of the odometry")
    };
    assert_eq!(
        refusal.kind,
        FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["odometry started over", "send the goal again"],
    );
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

// base_navigation's checks: a map-frame goal that waits in check 1 for the
// describe_base read of a new odometry start, 0.4 s of the clock, waits up to
// the source timeout from get_map_state's answer for a localized map_poses:
// the one 5 steps after that answer admits it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_after_a_late_describe_base_read_waits_the_source_timeout_from_get_map_state() {
    let mut rig = open_room("late_base_read", &[]).await;
    let restart_ns = rig.world.now_ns + STEP_NS;
    rig.world.base.start_odometry_over(restart_ns);
    rig.step().await;
    let read = within(
        "the node's describe_base ask at the new start",
        rig.world
            .base_state
            .describe_base
            .next_request(ANSWER_BUDGET),
    )
    .await
    .expect("the node asks describe_base at the new start");
    let mut answered = rig.room().answered();
    answered.borrow_and_update();
    let goal = ahead_in_map();
    let handle = {
        let sent = navigate_to_pose::send_goal(&rig.harness, &goal, FEEDBACK_KEPT, ANSWER_BUDGET);
        tokio::pin!(sent);
        for _ in 0..8 {
            let answer = tokio::select! {
                biased;
                handle = &mut sent => Some(handle),
                () = std::future::ready(()) => None,
            };
            assert!(answer.is_none(), "the goal waits for the read");
            rig.world.step(&rig.harness.clock).await;
        }
        rig.room().set(|room| room.skip_poses = 4);
        read.respond(measured()).await.expect("the read answers");
        within("the fake's answer of get_map_state", answered.changed())
            .await
            .expect("the fake counts its answers while it lives");
        rig.world.answer_stepping(&rig.harness.clock, sent).await
    };
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.shutdown().await;
}

// base_navigation's grid for a map-frame navigation holds what the sensors see,
// as Nav2's local costmap holds no static layer (nav2_bringup
// params/nav2_params.yaml:251): a wall only the loaded map holds, which a later
// grid of the map's load shows ahead once the base cruises on a path planned
// before that grid, the replan held, does not stop the base, which drives on
// through where the wall lies and completes at the goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_stop_and_the_follow_pass_a_wall_only_the_map_holds() {
    let empty = FakeMap::named("unseen_wall", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &empty,
        MAP_FROM_WORLD,
    )
    .await;
    rig.world.release_plans(1);
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    let front_in_map = truly_in_map(&rig.world.base, MAP_FROM_WORLD).y + FOOTPRINT[0][0];
    let wall = Box3::new(
        [-3.0, front_in_map + 0.5, 0.0],
        [7.0, front_in_map + 0.6, 0.4],
    );
    rig.publish_grid(&FakeMap::named("unseen_wall", &[wall]))
        .await;
    let mut passed_through = false;
    let mut ended = false;
    for _ in 0..DRIVE_STEPS {
        let step = rig.step().await;
        passed_through |= touches_in_map(&rig.world.base, MAP_FROM_WORLD, &wall);
        ended = step.goal_ended;
        if ended {
            break;
        }
    }
    assert!(
        ended && passed_through,
        "ended {ended}, passed through the map's wall {passed_through}"
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// base_navigation's recoveries on a map-frame navigation read the grid of the floor, which
// holds what the sensors see, as Nav2's Spin and BackUp read the local costmap
// (nav2_behaviors plugins/spin.cpp:173, include/nav2_behaviors/plugins/drive_on_heading.hpp:
// 231): in a pen of walls the loaded map alone holds, with a cell only the map holds behind
// the base, the turn covers its angle and the back-up drives backward. The plans find no
// path: 1 the first plan's retry, 2 the refresh, 3 its try's retry, 4 the turn, 5 the
// retry of the try after it, 6 the wait, 7 the retry of the try after it, 8 the back-up,
// after which the navigation fails with no_path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_turn_and_the_back_up_of_a_map_navigation_pass_cells_only_the_map_holds() {
    let walls: Vec<Box3> = pen()
        .iter()
        .chain([&BOX_AT_THE_BACK_EDGE])
        .map(map_box)
        .collect();
    let mut rig = open_room("pen_in_the_map", &walls).await;
    let goal_in_map = room_map::placed(
        MAP_FROM_WORLD,
        Planar {
            x: PEN_GOAL[0],
            y: PEN_GOAL[1],
            yaw: 0.0,
        },
    );
    let handle = rig
        .send_stepping(&in_map([goal_in_map.x, goal_in_map.y], goal_in_map.yaw))
        .await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let counted = by_recoveries(&rig, &steps);
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(
        failure.kind,
        FailureKind::NoPath,
        "{failure:?}: {}",
        timeline(&counted)
    );
    assert_names(&failure.message, &["the back-up covered its distance"]);
    assert_eq!(
        counts_taken(&counted),
        (0..=8).collect::<Vec<u32>>(),
        "{}",
        timeline(&counted)
    );
    let after_the_turn = steps
        .iter()
        .filter_map(StepSeen::navigation)
        .find(|feedback| feedback.recoveries == 5)
        .expect("a try follows the turn");
    let heading = yaw_of(after_the_turn.current_pose.orientation) - MAP_FROM_WORLD.yaw;
    let turned = heading.sin().atan2(heading.cos());
    let turn_angle_rad = params().recoveries.turn_angle_rad;
    assert!(
        turned > turn_angle_rad / 2.0,
        "the turn passes the cell only the map holds, past half its {turn_angle_rad} rad: {turned} rad"
    );
    assert!(
        while_counting(&counted, 8).iter().any(|s| forward(s) < 0.0),
        "the back-up drives backward"
    );
    assert_the_wait(&counted, 6);
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// compute_path.
// ---------------------------------------------------------------------------

/// A box across the line from the base to [`BEHIND_THE_BOX`], 0.3 m deep,
/// reaching 0.4 m left of that line and 0.2 m right of it, so the two ways
/// around it differ in length.
const OFF_THE_LINE: Box3 = Box3::new([1.0, -0.2, 0.0], [1.3, 0.4, 0.4]);

/// How far (m) a pose the planner writes at a cell's corner may lie past that
/// corner by the rounding of its arithmetic.
const CORNER_ROUNDING_M: f64 = 1e-9;

/// The poses of `data`, a compute_path's result, as a request sends them.
fn result_poses(data: &compute_path::ResultData) -> Vec<PoseRecord> {
    data.poses
        .iter()
        .map(|pose| (pose.position, pose.orientation))
        .collect()
}

/// The position of the last pose of `data`, a compute_path's result.
fn last_position(data: &compute_path::ResultData) -> [f64; 3] {
    data.poses.last().expect("a path holds a pose").position
}

/// A compute_path through `poses` in map at the latest time.
fn compute_in_map(poses: &[PoseRecord]) -> compute_path::GoalRequestData {
    compute_path::GoalRequestData {
        frame: Some(MAP_FRAME.to_string()),
        ..path_through(poses)
    }
}

/// The distance left at the first step of a follow_path of compute_path's
/// result through `poses`, the base at rest at the odometry's origin before
/// [`OFF_THE_LINE`].
async fn first_distance_of_a_computed_path(poses: &[PoseRecord]) -> f64 {
    let mut rig = Rig::start(Scene::with(&[OFF_THE_LINE])).await;
    rig.ready().await;
    let result = rig.compute(&path_through(poses)).await;
    let data = outcome::compute_path::completed(&result);
    let follow = rig
        .send_path(&path_goal(
            Some(data.frame.as_str()),
            Some(data.timestamp),
            &result_poses(data),
        ))
        .await;
    assert!(follow.accepted, "{:?}", follow.refusal);
    let first = rig.run_on(1).await.remove(0);
    let distance_m = first
        .path_follow()
        .expect("the follow's feedback")
        .distance_remaining_m;
    rig.shutdown().await;
    distance_m
}

/// The rig before [`OFF_THE_LINE`], ready, its plans held but the first: a
/// navigation sent to it takes that one plan.
async fn one_plan_before_the_box() -> Rig {
    let mut rig = Rig::start_held(Scene::with(&[OFF_THE_LINE])).await;
    rig.ready().await;
    rig.world.release_plans(1);
    rig
}

/// Step the goal in flight until a step streams a setpoint: that step.
async fn until_streaming(rig: &mut Rig) -> StepSeen {
    for _ in 0..READY_STEPS {
        let step = rig.run_on(1).await.remove(0);
        if rig.world.setpoint_at(step.at_ns).is_some() {
            return step;
        }
    }
    panic!("no step streamed in {READY_STEPS} steps");
}

// The first step of a follow_path of compute_path's result measures the
// distance a navigation to the same goal measures at the step that takes its
// first plan, to the bit. Both bases rest at the odometry's origin, the
// grid's center, before a box off the line to the goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_of_a_computed_path_measures_as_a_navigations_first_path() {
    let target = floor_pose(BEHIND_THE_BOX[0], BEHIND_THE_BOX[1], 0.0);
    let followed_m = first_distance_of_a_computed_path(&[target]).await;
    let mut rig = one_plan_before_the_box().await;
    let handle = rig.send(&to(BEHIND_THE_BOX)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let planned = until_streaming(&mut rig).await;
    let navigated_m = planned
        .navigation()
        .expect("the navigation's feedback")
        .distance_remaining_m;
    rig.shutdown().await;
    assert!(
        followed_m > BEHIND_THE_BOX[0] + CELL_M,
        "the path goes around the box: {followed_m} m"
    );
    assert_eq!(
        followed_m.to_bits(),
        navigated_m.to_bits(),
        "{followed_m} m against {navigated_m} m"
    );
}

// The same through three poses, none within the passed radius of the base,
// so the navigation's first plan drops none, as a compute_path drops none.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_of_a_computed_path_through_poses_measures_as_a_navigation_through_them() {
    let poses = [
        floor_pose(0.9, -0.9, 0.0),
        floor_pose(1.8, -0.8, 0.0),
        floor_pose(BEHIND_THE_BOX[0], BEHIND_THE_BOX[1], 0.0),
    ];
    let followed_m = first_distance_of_a_computed_path(&poses).await;
    let mut rig = one_plan_before_the_box().await;
    let handle = rig.send_through(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let planned = until_streaming(&mut rig).await;
    let feedback = planned.through_poses().expect("the navigation's feedback");
    let (navigated_m, left) = (feedback.distance_remaining_m, feedback.poses_remaining);
    rig.shutdown().await;
    assert_eq!(left, 3, "the first plan drops no pose");
    assert_eq!(
        followed_m.to_bits(),
        navigated_m.to_bits(),
        "{followed_m} m against {navigated_m} m"
    );
}

// compute_path's start: the path of a request with a start begins in the
// cell that holds the start, its corners included, where the planner writes
// a pose.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_from_a_start_begins_in_the_starts_cell() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let start = [0.52, 0.33];
    let request = path_from(
        floor_pose(start[0], start[1], 0.0),
        &[floor_pose(1.5, 0.3, 0.0)],
    );
    let result = rig.compute(&request).await;
    let data = outcome::compute_path::completed(&result);
    let [x, y, _] = data.poses[0].position;
    for (first, of_start) in [(x, start[0]), (y, start[1])] {
        let low = (of_start / CELL_M).floor() * CELL_M;
        let cell = low - CORNER_ROUNDING_M..=low + CELL_M + CORNER_ROUNDING_M;
        assert!(
            cell.contains(&first),
            "{first} m outside {cell:?}: {data:?}"
        );
    }
    rig.shutdown().await;
}

// A computed path ends at the position of the request's last pose, to the
// bit, a pose off every corner of the grid's cells.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_computed_path_ends_at_the_position_of_its_last_pose() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let result = rig
        .compute(&path_through(&[floor_pose(1.02, 0.03, 0.0)]))
        .await;
    let data = outcome::compute_path::completed(&result);
    assert_eq!(last_position(data), [1.02, 0.03, 0.0], "{data:?}");
    rig.shutdown().await;
}

// A computed path of poses sent in the robot frame, which a quarter turn
// sets apart from odom, gives odom as its frame, the timestamp of the newest
// drive_states, which its acceptance read, its poses placed in odom by that
// drive_states, and the sum of its gaps as its length.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_computed_path_gives_its_frame_its_timestamp_and_its_length() {
    let mut rig = Rig::start(Scene::open()).await;
    let turn = rig.send_spin_when_ready(&spin_by(FRAC_PI_2, None)).await;
    assert!(turn.accepted, "{:?}", turn.refusal);
    rig.run_until_ended().await;
    until_at_rest(&mut rig, DRIVE_STEPS).await;
    let ahead_of_the_base = compute_path::GoalRequestData {
        frame: None,
        ..path_through(&[floor_pose(1.0, 0.0, 0.0)])
    };
    let result = rig.compute(&ahead_of_the_base).await;
    let data = outcome::compute_path::completed(&result);
    assert_eq!(data.frame, ODOMETRY_FRAME);
    assert_eq!(
        ns(data.timestamp),
        rig.world.now_ns,
        "the newest drive_states"
    );
    let (at, _) = rig.world.reported_at(data.timestamp);
    let ahead = room_map::placed(
        at,
        Planar {
            x: 1.0,
            y: 0.0,
            yaw: 0.0,
        },
    );
    let [x, y, _] = last_position(data);
    assert!(
        (x - ahead.x).hypot(y - ahead.y) < 1e-6,
        "{data:?} against {ahead:?}"
    );
    let gaps_m: f64 = data
        .poses
        .windows(2)
        .map(|pair| {
            let ([ax, ay, _], [bx, by, _]) = (pair[0].position, pair[1].position);
            (bx - ax).hypot(by - ay)
        })
        .sum();
    assert!(
        (data.length_m - gaps_m).abs() < 1e-9,
        "{} m against {gaps_m} m",
        data.length_m
    );
    rig.shutdown().await;
}

// A robot stop during a compute_path does not end it: while its plan is
// held, drive_states report robot_stop and the node takes them, so a goal is
// refused for the hold; once the plan runs, the call is answered with its
// path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_during_a_compute_path_does_not_end_it() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let sent = rig
        .send_compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await;
    assert!(sent.accepted, "{:?}", sent.refusal);
    rig.world.until_plans_asked(1).await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.step().await;
    let held = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(held.kind, FailureKind::PreconditionFailed, "{held:?}");
    assert_names(&held.message, &["robot_stop"]);
    rig.world.release_plans(1);
    let result = outcome::compute_path::result_of(&sent).await;
    let data = outcome::compute_path::completed(&result);
    assert_eq!(last_position(data), [1.0, 0.0, 0.0], "{data:?}");
    rig.shutdown().await;
}

// A compute_path during a navigation is answered between two of its steps:
// the planner counts one plan more, the call's, the navigation's next
// feedback keeps its recoveries, and the navigation completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_during_a_navigation_is_answered_and_the_navigation_runs_on() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.world.release_plans(DRIVE_STEPS);
    let navigation = rig.send_when_ready(&goal(2.0, 0.0)).await;
    assert!(navigation.accepted, "{:?}", navigation.refusal);
    let driving = rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let recoveries = driving.last().and_then(StepSeen::recoveries);
    let asked = rig.world.plans_asked();
    let result = rig
        .compute(&path_through(&[floor_pose(1.0, 0.5, 0.0)]))
        .await;
    outcome::compute_path::completed(&result);
    assert_eq!(rig.world.plans_asked(), asked + 1, "the call's plan alone");
    let next = rig.run_on(1).await.remove(0);
    assert_eq!(next.recoveries(), recoveries, "{next:?}");
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&navigation).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// A compute_path streams nothing and moves nothing: no setpoint arrives
// before a fence sent after the call and ten steps, and the base stands where
// it stood.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_streams_nothing_and_moves_nothing() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let before = rig.world.base.truth;
    let result = rig
        .compute(&path_through(&[floor_pose(1.5, 0.0, 0.0)]))
        .await;
    outcome::compute_path::completed(&result);
    rig.steps(10).await;
    assert_eq!(rig.world.base.truth, before, "the base never moved");
    assert_nothing_streamed(&mut rig, "the compute_path, and the steps after it").await;
    rig.shutdown().await;
}

// A compute_path through a pose within the inscribed radius of a seen box
// fails with unreachable, naming the pose by its place in the request, where
// it stands in odom, and what to send.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_through_a_pose_in_collision_fails_unreachable_naming_its_place() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    rig.ready().await;
    let poses = [
        floor_pose(0.5, -0.8, 0.0),
        floor_pose(AT_THE_BOX[0], AT_THE_BOX[1], 0.0),
        floor_pose(0.0, -1.0, 0.0),
    ];
    let result = rig.compute(&path_through(&poses)).await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::Unreachable,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "poses[1], at x 0.9 m, y 0 m in odom",
            "send poses[1] clear of every obstacle",
        ],
    );
    rig.shutdown().await;
}

// A compute_path whose start lies within the inscribed radius of a seen box
// fails with start_in_collision, naming the start, where it stands, and that
// a request with no start plans from the base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_from_a_start_in_collision_fails_start_in_collision_naming_start() {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    rig.ready().await;
    let request = path_from(
        floor_pose(AT_THE_BOX[0], AT_THE_BOX[1], 0.0),
        &[floor_pose(0.0, -1.0, 0.0)],
    );
    let result = rig.compute(&request).await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::StartInCollision,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "start, at x 0.9 m, y 0 m in odom",
            "or leave start out to plan from the base",
        ],
    );
    rig.shutdown().await;
}

// A compute_path while the base stands in collision fails with
// start_in_collision, naming the base and saying to send the request again.
// The odometry slips the base onto a box face the camera saw, the camera dark
// since.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_while_the_base_stands_in_collision_fails_start_in_collision_naming_the_base()
 {
    let mut rig = Rig::start(Scene::with(&[BOX_AHEAD])).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    rig.world.base.slip_odometry(AT_THE_BOX[0], 0.0);
    rig.step().await;
    let result = rig
        .compute(&path_through(&[floor_pose(-1.0, 0.0, 0.0)]))
        .await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::StartInCollision,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "the base, at x 0.9 m, y 0 m in odom",
            "then send the request again",
        ],
    );
    rig.shutdown().await;
}

// A compute_path into a closed pen fails with no_path, and a second one with
// the rig standing, no reading between them, fails the same: the first left
// the grid as it was.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_on_a_closed_grid_fails_no_path_and_the_grid_stays_as_it_was() {
    let mut rig = Rig::start_with(params(), Scene::with(&pen()), &RING, measured()).await;
    rig.ready().await;
    let into_the_pen = path_through(&[floor_pose(PEN_GOAL[0], PEN_GOAL[1], 0.0)]);
    for call in ["first", "second"] {
        let result = rig.compute(&into_the_pen).await;
        let failure = outcome::compute_path::failure(&result);
        assert_eq!(
            failure.kind,
            compute_path::FailureKind::NoPath,
            "the {call} call: {failure:?}"
        );
        assert_names(&failure.message, &["no path joins the base to poses[0]"]);
    }
    rig.shutdown().await;
}

// The holds that refuse a goal, the fleet hold, a robot stop, a goal of the
// base's node, a mode that holds the base and a limb outside the footprint,
// neither refuse a compute_path nor keep it from its answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_while_a_hold_refuses_moves_is_answered() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    // Each hold as drive_states report it: its follow_state, the base's mode
    // and parts_within_footprint.
    let holds = [
        (
            "fleet_hold",
            FollowState::FleetHold,
            ModeReport::ByRest,
            true,
        ),
        (
            "robot_stop",
            FollowState::RobotStop,
            ModeReport::ByRest,
            true,
        ),
        (
            "follower_goal",
            FollowState::FollowerGoal,
            ModeReport::ByRest,
            true,
        ),
        (
            "base_mode",
            FollowState::BaseMode,
            ModeReport::Fixed("fallen"),
            true,
        ),
        (
            "parts_within_footprint false",
            FollowState::Following,
            ModeReport::ByRest,
            false,
        ),
    ];
    for (hold, follow_state, mode, parts_within_footprint) in holds {
        let base = &mut rig.world.base;
        base.follow_state = follow_state;
        base.mode = mode;
        base.parts_within_footprint = parts_within_footprint;
        rig.step().await;
        let refused = rig.refusal(&goal(1.0, 0.0)).await;
        assert_eq!(
            refused.kind,
            FailureKind::PreconditionFailed,
            "{hold}: {refused:?}"
        );
        assert_names(&refused.message, &[hold]);
        let result = rig
            .compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
            .await;
        outcome::compute_path::completed(&result);
    }
    rig.shutdown().await;
}

// A compute_path while a camera the grid reads is silent is refused with
// resource_unavailable, naming the camera.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_while_a_sensor_is_silent_is_refused_resource_unavailable() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    rig.steps(silent_steps()).await;
    let refusal = rig
        .send_compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await
        .refusal
        .expect("the compute_path is refused");
    assert_eq!(
        refusal.kind,
        compute_path::FailureKind::ResourceUnavailable,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["the depth camera front", "source_timeout_s"],
    );
    rig.shutdown().await;
}

// A cancel of a compute_path whose plan is held ends it cancelled, its
// result a path of no pose in odom.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_compute_path_ends_cancelled_with_no_pose() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let sent = rig
        .send_compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await;
    assert!(sent.accepted, "{:?}", sent.refusal);
    rig.world.until_plans_asked(1).await;
    outcome::compute_path::cancel(&sent).await;
    let result = outcome::compute_path::result_of(&sent).await;
    let (_, data) = outcome::compute_path::cancelled(&result);
    assert!(data.poses.is_empty(), "{data:?}");
    assert_eq!(data.length_m, 0.0, "{data:?}");
    assert_eq!(data.frame, ODOMETRY_FRAME, "{data:?}");
    rig.shutdown().await;
}

// A compute_path whose base's odometry starts over while its plan is held
// fails with resource_unavailable once the plan runs, saying to send the
// request again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_whose_odometry_starts_over_fails_resource_unavailable() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let sent = rig
        .send_compute(&path_through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await;
    assert!(sent.accepted, "{:?}", sent.refusal);
    rig.world.until_plans_asked(1).await;
    let restart_ns = rig.world.now_ns + STEP_NS;
    rig.world.base.start_odometry_over(restart_ns);
    rig.step().await;
    rig.world.release_plans(1);
    let result = outcome::compute_path::result_of(&sent).await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::ResourceUnavailable,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &["the base's odometry started over", "send the request again"],
    );
    rig.shutdown().await;
}

// A load_map during a compute_path in map, which forgets room_map's estimate
// and publishes the grid of the new load while the plan is held, fails the
// request with not_localized once the plan runs, naming the change and
// load_map.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_map_during_a_compute_path_in_map_fails_not_localized() {
    let map = FakeMap::named("loaded_while_computing", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    let ahead = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
    let sent = rig.send_compute_stepping(&compute_in_map(&[ahead])).await;
    assert!(sent.accepted, "{:?}", sent.refusal);
    rig.world.until_plans_asked(1).await;
    rig.room().set(|room| room.estimate = None);
    rig.publish_grid(&map.loaded_again(Duration::from_secs(1)))
        .await;
    rig.step().await;
    rig.world.release_plans(1);
    let result = outcome::compute_path::result_of(&sent).await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::NotLocalized,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "the loaded map changed",
            "map loaded_while_computing loaded again",
            "load_map",
        ],
    );
    rig.shutdown().await;
}

// A plan can outlast a loss of localization, a silence or a load change.
// The recovered map admits the next request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_in_map_fails_when_placement_is_interrupted_during_the_plan() {
    enum Change {
        Loss,
        Silence,
        Reload,
    }
    for change in [Change::Loss, Change::Silence, Change::Reload] {
        let map = FakeMap::named("interrupted", &[]);
        let mut rig = room_rig(
            Scene::open(),
            &[FRONT],
            &[],
            Plans::Held,
            &map,
            MAP_FROM_WORLD,
        )
        .await;
        let ahead = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
        let request = compute_in_map(&[ahead]);
        let sent = rig.send_compute_stepping(&request).await;
        assert!(sent.accepted, "{:?}", sent.refusal);
        rig.world.until_plans_asked(1).await;
        let cause = match change {
            Change::Loss => {
                rig.room().set(|room| room.unlocalized_poses = 1);
                rig.step().await;
                "not localized"
            }
            Change::Silence => {
                rig.room().set(|room| room.poses_on = false);
                rig.steps((source_timeout_ns() / STEP_NS) as usize + 1)
                    .await;
                rig.room().set(|room| room.poses_on = true);
                "source_timeout_s"
            }
            Change::Reload => {
                rig.publish_grid(&map.loaded_again(Duration::from_secs(1)))
                    .await;
                rig.step().await;
                rig.publish_grid(&map).await;
                "the loaded map changed"
            }
        };
        rig.step().await;
        rig.world.release_plans(1);
        let result = outcome::compute_path::result_of(&sent).await;
        let failure = outcome::compute_path::failure(&result);
        assert_eq!(
            failure.kind,
            compute_path::FailureKind::NotLocalized,
            "{failure:?}"
        );
        assert_names(&failure.message, &[cause, "interrupted"]);
        let next = rig.send_compute_stepping(&request).await;
        assert!(next.accepted, "{:?}", next.refusal);
        rig.world.release_plans(1);
        completed_to(&next, AHEAD_IN_MAP).await;
        rig.shutdown().await;
    }
}

/// The compute_paths sent to the ends `ends`, each accepted, in their order.
async fn computes_to(rig: &mut Rig, ends: &[[f64; 2]]) -> Vec<outcome::compute_path::Sent> {
    let mut sent = Vec::new();
    for &[x, y] in ends {
        let request = rig
            .send_compute(&path_through(&[floor_pose(x, y, 0.0)]))
            .await;
        assert!(request.accepted, "{:?}", request.refusal);
        sent.push(request);
    }
    sent
}

/// Asserts that `request` completed with a path to `end`.
async fn completed_to(request: &outcome::compute_path::Sent, [x, y]: [f64; 2]) {
    let result = outcome::compute_path::result_of(request).await;
    let data = outcome::compute_path::completed(&result);
    assert_eq!(last_position(data), [x, y, 0.0], "{data:?}");
}

// A compute_path that arrives while one runs waits in the pending slot, as
// Nav2's planner server holds a second goal of its action
// (simple_action_server.hpp:226-236): the planner is asked for the first plan
// alone, and for the second once the first plan ends; each answers its own
// path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_waits_while_one_runs_and_runs_once_its_plan_ends() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let ends = [[1.0, 0.5], [1.0, -0.5]];
    let sent = computes_to(&mut rig, &ends).await;
    rig.world.until_plans_asked(1).await;
    assert_eq!(rig.world.plans_asked(), 1, "the second request waits");
    rig.world.release_plans(1);
    completed_to(&sent[0], ends[0]).await;
    rig.world.until_plans_asked(2).await;
    rig.world.release_plans(1);
    completed_to(&sent[1], ends[1]).await;
    rig.shutdown().await;
}

// A compute_path that finds the pending slot taken replaces the request
// there, which ends cancelled with a reason that names the newer request, as
// Nav2's planner server terminates the goal it replaces
// (simple_action_server.hpp:229-234); the newer request runs once the running
// request's plan ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_third_compute_path_replaces_the_waiting_one() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let ends = [[1.0, 0.5], [1.0, -0.5], [1.5, 0.0]];
    let sent = computes_to(&mut rig, &ends).await;
    let result = outcome::compute_path::result_of(&sent[1]).await;
    let (reason, data) = outcome::compute_path::cancelled(&result);
    assert!(
        reason.contains("a newer compute_path replaced it"),
        "{reason}"
    );
    assert!(data.poses.is_empty(), "{data:?}");
    rig.world.until_plans_asked(1).await;
    rig.world.release_plans(1);
    completed_to(&sent[0], ends[0]).await;
    rig.world.until_plans_asked(2).await;
    rig.world.release_plans(1);
    completed_to(&sent[2], ends[2]).await;
    rig.shutdown().await;
}

// A cancel of the running compute_path answers at once, with its plan still
// held; its search, released, ends at its first check of the cancel, and the
// request in the pending slot then runs. The planner's count of plans ended
// at their cancel reads the first plan's end before the second plan is
// asked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_running_compute_path_hands_its_turn_on_once_its_plan_ends() {
    let mut rig = Rig::start_held(Scene::open()).await;
    rig.ready().await;
    let ends = [[1.0, 0.5], [1.0, -0.5]];
    let sent = computes_to(&mut rig, &ends).await;
    rig.world.until_plans_asked(1).await;
    outcome::compute_path::cancel(&sent[0]).await;
    let result = outcome::compute_path::result_of(&sent[0]).await;
    outcome::compute_path::cancelled(&result);
    assert_eq!(rig.world.plans_asked(), 1, "the second request waits");
    rig.world.release_plans(1);
    rig.world.until_plans_asked(2).await;
    assert_eq!(
        rig.world.plans_cancelled(),
        1,
        "the first search ended at its cancel"
    );
    rig.world.release_plans(1);
    completed_to(&sent[1], ends[1]).await;
    assert_eq!(
        rig.world.plans_cancelled(),
        1,
        "the second search ran to its path"
    );
    rig.shutdown().await;
}
// base_navigation's checks: a compute_path in map while room_map's
// set_initial_pose waits for its scan is refused with precondition_failed,
// saying to send the request again once it answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_compute_path_in_map_while_set_initial_pose_waits_is_refused_precondition_failed() {
    let map = FakeMap::named("set_pose_waits_for_a_request", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.room()
        .set(|room| room.answer = map_state(Some(&map), false, true, true));
    let ahead = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
    let refusal = rig
        .send_compute_stepping(&compute_in_map(&[ahead]))
        .await
        .refusal
        .expect("the compute_path is refused");
    assert_eq!(
        refusal.kind,
        compute_path::FailureKind::PreconditionFailed,
        "{refusal:?}"
    );
    assert_names(
        &refusal.message,
        &["room_map's set_initial_pose waits for its scan: send the request again once it answers"],
    );
    assert_nothing_streamed(&mut rig, "the refused map request").await;
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// navigate_through_poses.
// ---------------------------------------------------------------------------

/// The poses left of each step's feedback of a navigation through poses.
fn poses_remaining(steps: &[StepSeen]) -> Vec<u32> {
    steps
        .iter()
        .filter_map(StepSeen::through_poses)
        .map(|feedback| feedback.poses_remaining)
        .collect()
}

/// Asserts that `data`, a navigation through poses' result, gives the robot
/// frame within 0.1 m, the goals' position tolerance, of `pose`.
fn assert_completed_at(data: &navigate_through_poses::ResultData, pose: [f64; 2]) {
    let [x, y, _] = data.final_pose.position;
    assert!((x - pose[0]).hypot(y - pose[1]) <= 0.1, "{data:?}");
}

// navigate_through_poses drops a pose within the passed radius of the base at
// its first plan: its first feedback already counts one pose fewer, and no
// feedback counts both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_drops_a_pose_within_the_radius_at_its_first_plan() {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [floor_pose(0.5, 0.0, 0.0), floor_pose(1.5, 0.0, 0.0)];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let counts = poses_remaining(&rig.run_until_ended().await);
    assert_eq!(counts.first(), Some(&1), "{counts:?}");
    assert!(!counts.contains(&2), "{counts:?}");
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        [1.5, 0.0],
    );
    rig.shutdown().await;
}

// navigate_through_poses keeps its last pose within the passed radius of the
// base: the count never reads 0, and the goal completes at the last pose.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_keeps_its_last_pose_within_the_radius() {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [floor_pose(0.3, 0.0, 0.0), floor_pose(0.6, 0.0, 0.0)];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let counts = poses_remaining(&rig.run_until_ended().await);
    assert!(
        !counts.is_empty() && counts.iter().all(|&left| left == 1),
        "{counts:?}"
    );
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        [0.6, 0.0],
    );
    rig.shutdown().await;
}

// A pose that a box appears on once the base moves fails the navigation with
// unreachable at its next plan, naming the pose by its place in the request,
// the dropped first pose counted, and where it stands in odom; the base never
// touches the box.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_that_becomes_occupied_fails_the_navigation_unreachable_naming_its_place() {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [
        floor_pose(0.5, 0.0, 0.0),
        floor_pose(1.6, 0.0, 0.0),
        floor_pose(2.3, 0.0, 0.0),
    ];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.0).await;
    let on_the_pose = Box3::new([1.5, -0.1, 0.0], [1.7, 0.1, 0.4]);
    rig.world.scene.boxes.push(on_the_pose);
    rig.run_checking(|base| assert!(!touches(base, &on_the_pose), "{:?}", base.truth))
        .await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let failure = outcome::navigate_through_poses::failure(&result);
    assert_eq!(
        failure.kind,
        navigate_through_poses::FailureKind::Unreachable,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "poses[1], at x 1.6 m, y 0 m in odom",
            "send poses[1] clear of every obstacle",
        ],
    );
    rig.shutdown().await;
}

// A pose the grid of the floor leaves behind as the base drives fails the
// navigation with attempt_failed, naming the pose: the last pose lies 2.4 m
// behind the base, inside the grid at the acceptance, and the grid rolls off
// it once the base drove 0.1 m. The navigation plans at 1 Hz, so the next plan
// fails while the base, at 0.5 m/s at most, is still short of where the path
// handler takes the way back from the first pose.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_the_grid_leaves_behind_fails_the_navigation_naming_it() {
    let mut planning_each_second = params();
    planning_each_second.through_poses.replan_rate_hz = 1.0;
    let mut rig = Rig::start_with(planning_each_second, Scene::open(), &[FRONT], measured()).await;
    let poses = [floor_pose(2.4, 0.0, 0.0), floor_pose(-2.4, 0.0, PI)];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let failure = outcome::navigate_through_poses::failure(&result);
    assert_eq!(
        failure.kind,
        navigate_through_poses::FailureKind::AttemptFailed,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "poses[1], at x -2.4 m, y 0 m in odom, lies outside the grid of the floor",
            "send poses that stay within that reach of the base as it drives",
        ],
    );
    let way_back_x = 2.4 - grid_half_side_m() / 2.0;
    assert!(
        rig.world.base.truth.x < way_back_x,
        "the base fails short of {way_back_x} m: {:?}",
        rig.world.base.truth
    );
    rig.shutdown().await;
}

// navigate_through_poses' tries and recoveries: a navigation through a pose
// before the pen, then the pen's goal, whose leg into the pen finds no path,
// runs the timeline of a navigation into the pen, then fails with no_path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn through_poses_plans_that_find_no_path_run_the_retries_and_the_recoveries() {
    let mut rig = Rig::start_with(params(), Scene::with(&pen()), &RING, measured()).await;
    let poses = [
        floor_pose(0.8, 0.0, 0.0),
        floor_pose(PEN_GOAL[0], PEN_GOAL[1], 0.0),
    ];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = run_to_its_burst(&mut rig).await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let failure = outcome::navigate_through_poses::failure(&result);
    assert_eq!(
        failure.kind,
        navigate_through_poses::FailureKind::NoPath,
        "{failure:?}"
    );
    assert_names(&failure.message, &[AFTER_THE_RECOVERIES]);
    assert_each_recovery_ran_once_in_order(&by_recoveries(&rig, &steps));
    rig.shutdown().await;
}

// The out-and-back route: a navigation out to a pose 1.5 m ahead and back to
// the start keeps its first path, 3 m long, within the near-goal distance.
// Its path handler takes the way back once its search reaches the twin of the
// base's pose, as Nav2's controller server does 0.3 m out on that route (the
// ROS reference harness's controller_server_out_and_back): the base turns
// back short of the far pose, never drops it, and completes at the start. Its
// feedback's distance holds at the segment where the base turned back, as
// Nav2's navigators measure it (path_progress_out_and_back, 2.75 m), short of
// the 3 m of the whole path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_out_and_back_route_turns_back_short_of_its_far_pose_and_completes_at_its_start() {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [floor_pose(1.5, 0.0, 0.0), floor_pose(0.0, 0.0, PI)];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = rig.run_until_ended().await;
    let feedbacks: Vec<&navigate_through_poses::Feedback> =
        steps.iter().filter_map(StepSeen::through_poses).collect();
    let farthest_m = feedbacks
        .iter()
        .map(|feedback| feedback.current_pose.position[0])
        .fold(f64::MIN, f64::max);
    assert!(farthest_m < 0.6, "the base reached {farthest_m} m out");
    assert!(
        feedbacks
            .iter()
            .all(|feedback| feedback.poses_remaining == 2),
        "the far pose stays"
    );
    let last_m = feedbacks.last().expect("a feedback").distance_remaining_m;
    assert!(
        (2.6..2.85).contains(&last_m),
        "the last feedback reads {last_m} m"
    );
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        [0.0, 0.0],
    );
    rig.shutdown().await;
}

// A navigation through one pose counts that pose at each step and completes
// at it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_one_pose_completes_at_the_pose() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig
        .send_through_when_ready(&through(&[floor_pose(1.0, 0.0, 0.0)]))
        .await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let counts = poses_remaining(&rig.run_until_ended().await);
    assert!(
        !counts.is_empty() && counts.iter().all(|&left| left == 1),
        "{counts:?}"
    );
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        [1.0, 0.0],
    );
    rig.shutdown().await;
}

// A navigation through poses does not rest at a pose between: the poses
// before the last head across the path, and the base passes the second
// moving at more than half its top speed, heading within 0.3 rad of the
// path; it completes at the last pose, within its tolerances.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_does_not_rest_at_a_pose_between() {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [
        floor_pose(0.8, 0.0, FRAC_PI_2),
        floor_pose(1.6, 0.0, FRAC_PI_2),
        floor_pose(2.4, 0.0, 0.0),
    ];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.truth.x >= 1.6).await;
    let base = &rig.world.base;
    assert!(
        base.velocity.linear_x() > LIMITS.max_linear_m_s / 2.0 && base.truth.yaw.abs() < 0.3,
        "the base passes poses[1] moving along the path: {:?} at {:?}",
        base.velocity,
        base.truth
    );
    rig.run_until_ended().await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let data = outcome::navigate_through_poses::completed(&result);
    assert_completed_at(data, [2.4, 0.0]);
    assert!(yaw_of(data.final_pose.orientation).abs() <= 0.2, "{data:?}");
    rig.shutdown().await;
}

// navigate_through_poses' feedback counts the poses left: near_goal_distance_m
// 0 keeps no path, so the navigation plans at each planning period, 1 s here,
// and the base, at 0.5 m/s at most, covers at most 0.5 m between a plan taken
// and the next ask, less than the passed radius spans about a pose: a plan is
// asked within the radius of each pose before the last, and the count reads
// 3, then 2, then 1.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_counts_the_poses_left_in_its_feedback() {
    let mut planning_each_period = params();
    planning_each_period.near_goal_distance_m = 0.0;
    planning_each_period.through_poses.replan_rate_hz = 1.0;
    let mut rig = Rig::start_with(planning_each_period, Scene::open(), &[FRONT], measured()).await;
    let poses = [
        floor_pose(0.8, 0.0, 0.0),
        floor_pose(1.6, 0.0, 0.0),
        floor_pose(2.4, 0.0, 0.0),
    ];
    let handle = rig.send_through_when_ready(&through(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let mut counts = poses_remaining(&rig.run_until_ended().await);
    counts.dedup();
    assert_eq!(counts, [3, 2, 1]);
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    assert_completed_at(
        outcome::navigate_through_poses::completed(&result),
        [2.4, 0.0],
    );
    rig.shutdown().await;
}

// With max_speed_m_s 0.2 the norm of every setpoint's linear_velocity of a
// navigation through poses stays at or below 0.2 m/s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_speed_caps_a_navigation_through_poses() {
    let mut rig = Rig::start(Scene::open()).await;
    let slow = navigate_through_poses::GoalRequestData {
        max_speed_m_s: Some(0.2),
        ..through(&[floor_pose(1.0, 0.0, 0.0), floor_pose(2.0, 0.0, 0.0)])
    };
    let handle = rig.send_through_when_ready(&slow).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    outcome::navigate_through_poses::completed(&result);
    assert_capped(&ran, 0.2);
    rig.shutdown().await;
}

/// Where a navigation through a pose heading across its path, then a last
/// pose at (1.8, 0) heading 0.5 rad, within `tolerance_m` and 0.2 rad,
/// completes: its result's position and heading.
async fn through_to_a_turned_last_pose(tolerance_m: f64) -> ([f64; 3], f64) {
    let mut rig = Rig::start(Scene::open()).await;
    let poses = [floor_pose(0.9, 0.0, -FRAC_PI_2), floor_pose(1.8, 0.0, 0.5)];
    let within = navigate_through_poses::GoalRequestData {
        position_tolerance_m: tolerance_m,
        ..through(&poses)
    };
    let handle = rig.send_through_when_ready(&within).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let data = outcome::navigate_through_poses::completed(&result).clone();
    rig.shutdown().await;
    (
        data.final_pose.position,
        yaw_of(data.final_pose.orientation),
    )
}

// A navigation through poses reads its tolerances at its last pose: it
// completes within each run's position tolerance of the last pose, at its
// heading within 0.2 rad, and a tolerance of 0.3 m ends it farther than
// 0.05 m from the pose.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_reads_its_tolerances_at_the_last_pose() {
    for tolerance_m in [0.3, 0.05] {
        let ([x, y, _], yaw) = through_to_a_turned_last_pose(tolerance_m).await;
        let off_m = (x - 1.8).hypot(y);
        assert!(off_m <= tolerance_m, "{tolerance_m} m: {off_m} m off");
        assert!((yaw - 0.5).abs() <= 0.2, "{tolerance_m} m: heading {yaw}");
        if tolerance_m > 0.05 {
            assert!(off_m > 0.05, "{tolerance_m} m ends {off_m} m off");
        }
    }
}

// A new goal and a robot stop each end a navigation through poses cancelled,
// the reason naming what ended it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_goal_and_a_robot_stop_each_end_a_navigation_through_poses_cancelled() {
    let mut rig = Rig::start(Scene::open()).await;
    let first = rig
        .send_through_when_ready(&through(&[
            floor_pose(1.0, 0.0, 0.0),
            floor_pose(2.0, 0.0, 0.0),
        ]))
        .await;
    assert!(first.accepted, "{:?}", first.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let second = rig
        .send_through(&through(&[
            floor_pose(1.5, 0.5, 0.0),
            floor_pose(2.2, 0.5, 0.0),
        ]))
        .await;
    assert!(second.accepted, "{:?}", second.refusal);
    let replaced = outcome::navigate_through_poses::result_of(&first).await;
    let (reason, _) = outcome::navigate_through_poses::cancelled(&replaced);
    assert_names(reason, &["a new goal replaced"]);
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.follow_state = FollowState::RobotStop;
    rig.run_until_ended().await;
    let stopped = outcome::navigate_through_poses::result_of(&second).await;
    let (reason, _) = outcome::navigate_through_poses::cancelled(&stopped);
    assert_names(reason, &["robot_stop"]);
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// follow_path.
// ---------------------------------------------------------------------------

/// The gap (m) between two poses in a row of the follow tests' paths: within
/// the pose spacing of tests/parameters.json, 0.3 m, and a power of two, so a
/// place a whole number of gaps along odom's x is exact.
const GAP_M: f64 = 0.25;

/// The poses of a straight path from `from` along the heading `along`,
/// `gaps` gaps of `gap_m`, each pose heading `yaw`.
fn line(from: [f64; 2], along: f64, gap_m: f64, gaps: u32, yaw: f64) -> Vec<PoseRecord> {
    let (sin, cos) = along.sin_cos();
    (0..=gaps)
        .map(|gap| {
            let reach_m = f64::from(gap) * gap_m;
            floor_pose(from[0] + reach_m * cos, from[1] + reach_m * sin, yaw)
        })
        .collect()
}

/// A follow of `poses` in odom at the latest time.
fn follow_in_odom(poses: &[PoseRecord]) -> follow_path::GoalRequestData {
    path_goal(Some(ODOMETRY_FRAME), None, poses)
}

/// A follow of `poses` in map at the latest time.
fn follow_in_map(poses: &[PoseRecord]) -> follow_path::GoalRequestData {
    path_goal(Some(MAP_FRAME), None, poses)
}

/// A straight path from the base's place along odom's x to 2 m ahead.
fn two_meters_ahead() -> Vec<PoseRecord> {
    line([0.0, 0.0], 0.0, GAP_M, 8, 0.0)
}

// follow_path follows its path to its last pose and completes there at its
// heading: the poses before the last head across the path, the last 0.5 rad
// off the path's direction, a turn that ends within the 0.2 rad tolerance
// inside the progress time; no setpoint drives backward, and the base comes
// to rest.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_reaches_the_paths_last_pose() {
    let mut rig = Rig::start(Scene::open()).await;
    let path = [
        line([0.0, 0.0], 0.0, GAP_M, 5, FRAC_PI_2),
        vec![floor_pose(1.5, 0.0, 0.5)],
    ]
    .concat();
    let handle = rig.send_path_when_ready(&follow_in_odom(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    assert!(ran.iter().all(|s| forward(s) >= 0.0), "{ran:?}");
    let result = outcome::follow_path::result_of(&handle).await;
    let data = outcome::follow_path::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!((x - 1.5).hypot(y) <= 0.1, "{data:?}");
    assert!(
        (yaw_of(data.final_pose.orientation) - 0.5).abs() <= 0.2,
        "{data:?}"
    );
    until_at_rest(&mut rig, 20).await;
    rig.shutdown().await;
}

// follow_path joins its path at the pose nearest the base, as Nav2's path
// handler prunes a plan: a path that starts 1 m behind the base measures, at
// the follow's first step, 1.75 m of its 2.5 m, from the first pose of the
// first of the two segments that meet at the base's pose, as Nav2's
// navigators measure it, and the base never drives back to the path's start.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_joins_its_path_at_the_pose_nearest_the_base() {
    let mut rig = Rig::start(Scene::open()).await;
    let path = line([-1.0, 0.0], 0.0, GAP_M, 10, 0.0);
    let handle = rig.send_path_when_ready(&follow_in_odom(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let first = rig.run_on(1).await.remove(0);
    let feedback = first.path_follow().expect("the follow's feedback");
    assert_eq!(feedback.distance_remaining_m, 1.75, "{feedback:?}");
    rig.run_checking(|base| assert!(base.truth.x >= -0.05, "{:?}", base.truth))
        .await;
    let result = outcome::follow_path::result_of(&handle).await;
    let data = outcome::follow_path::completed(&result);
    assert!(data.distance_driven_m < 1.7, "{data:?}");
    rig.shutdown().await;
}

// With max_speed_m_s 0.2 the norm of every setpoint's linear_velocity of a
// follow_path stays at or below 0.2 m/s.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn max_speed_caps_a_follow_path() {
    let mut rig = Rig::start(Scene::open()).await;
    let slow = follow_path::GoalRequestData {
        max_speed_m_s: Some(0.2),
        ..follow_in_odom(&two_meters_ahead())
    };
    let handle = rig.send_path_when_ready(&slow).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let steps = rig.run_until_ended().await;
    rig.world.until_setpoint_from(ended_ns(&steps)).await;
    let ran = setpoints(&rig, &steps);
    let result = outcome::follow_path::result_of(&handle).await;
    outcome::follow_path::completed(&result);
    assert_capped(&ran, 0.2);
    rig.shutdown().await;
}

// A path whose poses lie the pose spacing apart is followed to its last
// pose. The shortest look-ahead is 0.25 m here, which a speed of 0.15 m/s
// keeps the look-ahead at, and the poses lie 0.25 m apart.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_path_with_poses_at_the_pose_spacing_is_followed_to_its_end() {
    let mut short = params();
    short.controller.min_lookahead_dist_m = GAP_M;
    let mut rig = Rig::start_with(short, Scene::open(), &[FRONT], measured()).await;
    let slow = follow_path::GoalRequestData {
        max_speed_m_s: Some(0.15),
        ..follow_in_odom(&line([0.0, 0.0], 0.0, GAP_M, 4, 0.0))
    };
    let handle = rig.send_path_when_ready(&slow).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::follow_path::result_of(&handle).await;
    let data = outcome::follow_path::completed(&result);
    let [x, y, _] = data.final_pose.position;
    assert!((x - 1.0).hypot(y) <= 0.1, "{data:?}");
    rig.shutdown().await;
}

// A path of two poses 1.5 m apart, farther apart than the pose spacing
// and than path_length_tolerance_m, so the goal check reads no position: the
// base stops between them, the progress time passes on the node's clock, and
// the follow fails with blocked, naming the gap, its two poses and the
// spacing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_with_poses_far_apart_fails_blocked_naming_the_gap() {
    let mut rig = Rig::start(Scene::open()).await;
    let apart = [floor_pose(0.0, 0.0, 0.0), floor_pose(1.5, 0.0, 0.0)];
    let handle = rig.send_path_when_ready(&follow_in_odom(&apart)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::Blocked,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "the follow steered toward poses[1], which lies 1.5 m from poses[0]",
            "farther apart than the pose spacing of 0.3 m",
            "send a path with poses between them",
        ],
    );
    let progress_steps = helpers::mock_base::steps_in(params().movement_time_allowance_s);
    assert!(
        ran.len() > progress_steps,
        "the progress time passes first: {} steps",
        ran.len()
    );
    let stood_x = rig.world.base.truth.x;
    assert!(0.0 < stood_x && stood_x < 1.5, "{:?}", rig.world.base.truth);
    rig.shutdown().await;
}

// follow_path makes no plan and runs no recovery: a box on its path, which
// the camera sees, fails the follow with blocked before contact, with no
// plan asked from its acceptance to its end; the box stays marked, so a
// compute_path through it straight after fails with unreachable; and the
// release burst follows the failure.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_box_on_a_followed_path_fails_blocked_with_no_plan_and_no_recovery() {
    let mut rig = Rig::start_held(Scene::with(&[BOX_AHEAD])).await;
    let handle = rig
        .send_path_when_ready(&follow_in_odom(&two_meters_ahead()))
        .await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let asked = rig.world.plans_asked();
    let ran = rig
        .run_checking(|base| assert!(!touches(base, &BOX_AHEAD), "{:?}", base.truth))
        .await;
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::Blocked,
        "{failure:?}"
    );
    assert_eq!(rig.world.plans_asked(), asked, "no plan during the follow");
    rig.world.release_plans(1);
    let through_the_box = rig
        .compute(&path_through(&[floor_pose(
            AT_THE_BOX[0],
            AT_THE_BOX[1],
            0.0,
        )]))
        .await;
    assert_eq!(
        outcome::compute_path::failure(&through_the_box).kind,
        compute_path::FailureKind::Unreachable,
        "the box stays marked"
    );
    let after = rig.burst_after(ended_ns(&ran)).await;
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

// A follow_path whose base stands in collision fails with blocked: the
// odometry slips the base onto a box face the camera saw, the camera dark
// since, so no command keeps the padded footprint off the box. The source
// timeout of 2.5 s keeps the dark camera from falling silent first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_whose_base_stands_in_collision_fails_blocked() {
    let mut dark = params();
    dark.source_timeout_s = 2.5;
    let mut rig = Rig::start_with(dark, Scene::with(&[BOX_AHEAD]), &[FRONT], measured()).await;
    rig.ready().await;
    rig.world.cameras_on = false;
    rig.world.base.slip_odometry(AT_THE_BOX[0], 0.0);
    rig.step().await;
    let away = line(AT_THE_BOX, PI, GAP_M, 3, PI);
    let handle = rig.send_path(&follow_in_odom(&away)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::Blocked,
        "{failure:?}"
    );
    rig.shutdown().await;
}

// A new goal replaces a running follow_path, which ends cancelled, its
// reason saying a new goal replaced it and its result where a drive_states
// the node took by then placed the robot frame, at that drive_states'
// timestamp.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_goal_ends_a_running_follow_path_cancelled() {
    let mut rig = Rig::start(Scene::open()).await;
    let first = rig
        .send_path_when_ready(&follow_in_odom(&two_meters_ahead()))
        .await;
    assert!(first.accepted, "{:?}", first.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    let replaced_ns = rig.world.node_ns(rig.world.now_ns);
    let second = rig.send(&goal(2.0, 0.6)).await;
    assert!(second.accepted, "{:?}", second.refusal);
    let replaced = outcome::follow_path::result_of(&first).await;
    let (reason, data) = outcome::follow_path::cancelled(&replaced);
    assert_names(reason, &["a new goal replaced"]);
    assert!(ns(data.final_pose.timestamp) <= replaced_ns, "{data:?}");
    let (at, _) = rig.world.reported_at(data.final_pose.timestamp);
    assert_eq!(data.final_pose.position, [at.x, at.y, 0.0]);
    rig.shutdown().await;
}

/// A running follow_path that `hold`, a follow_state other than following,
/// ends: it ends cancelled, its reason naming the hold and its result where
/// the drive_states that first reported the hold placed the robot frame, at
/// its timestamp; the base comes to rest, and the navigator streams nothing
/// from the hold's first report, through the hold and once the base follows
/// again.
async fn a_hold_ends_the_running_follow_path(hold: FollowState) {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig
        .send_path_when_ready(&follow_in_odom(&two_meters_ahead()))
        .await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.3).await;
    rig.world.base.follow_state = hold;
    let held = rig.step().await;
    let (first_report, first_ns) = (rig.world.base.odometry, rig.world.now_ns);
    if !held.goal_ended {
        rig.run_until_ended().await;
    }
    let result = outcome::follow_path::result_of(&handle).await;
    let (reason, data) = outcome::follow_path::cancelled(&result);
    assert_names(reason, &[hold.as_str()]);
    assert_eq!(
        data.final_pose.position,
        [first_report.x, first_report.y, 0.0]
    );
    assert_eq!(ns(data.final_pose.timestamp), first_ns);
    until_at_rest(&mut rig, 20).await;
    rig.world.base.follow_state = FollowState::Following;
    rig.step().await;
    let fence_ns = rig.fence().await;
    assert_streams_nothing(
        &rig.world.setpoints_in(held.at_ns..fence_ns),
        &format!("{hold:?}, from its first report until the fence's spin streams"),
    );
    rig.shutdown().await;
}

// A robot stop ends a running follow_path cancelled.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_ends_a_running_follow_path_cancelled() {
    a_hold_ends_the_running_follow_path(FollowState::RobotStop).await;
}

// base_navigation's holds: the fleet hold, a halt of the stack or a base's
// node with no fleet listing, ends a running follow_path the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fleet_hold_ends_a_running_follow_path_cancelled() {
    a_hold_ends_the_running_follow_path(FollowState::FleetHold).await;
}

// base_navigation's holds: a goal of the base's node, follower_goal, ends a
// running follow_path the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follower_goal_ends_a_running_follow_path_cancelled() {
    a_hold_ends_the_running_follow_path(FollowState::FollowerGoal).await;
}

// follow_path in map: a path in a map turned and moved in the world, from
// where the base stands along its heading, is followed by map_poses; each
// feedback and the result give the robot frame in map, where map_poses
// places it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_in_map_follows_by_map_poses() {
    let map = FakeMap::named("turned_path", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        TURNED_MAP_FROM_WORLD,
    )
    .await;
    let start = room_map::placed(TURNED_MAP_FROM_WORLD, Planar::default());
    let path = line([start.x, start.y], start.yaw, GAP_M, 6, start.yaw);
    let handle = rig.send_path_stepping(&follow_in_map(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    for feedback in ran.iter().filter_map(StepSeen::path_follow) {
        let pose = &feedback.current_pose;
        assert_placed_in_map(
            &rig,
            &pose.frame,
            pose.timestamp,
            pose.position,
            TURNED_MAP_FROM_WORLD,
        );
    }
    let result = outcome::follow_path::result_of(&handle).await;
    let data = outcome::follow_path::completed(&result);
    let ([x, y, _], _) = path.last().copied().expect("a path holds a pose");
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        TURNED_MAP_FROM_WORLD,
        [x, y],
    );
    rig.shutdown().await;
}

// follow_path in map follows on the grid of the floor, which holds what the
// sensors see alone, as a navigation in map does: a path through a wall only
// the loaded map holds, which no camera sees, takes the base through where the
// wall lies, and the follow completes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_in_map_passes_a_wall_only_the_map_holds() {
    let wall = Box3::new([-3.0, 1.0, 0.0], [7.0, 1.1, 0.4]);
    let mut rig = open_room("wall_across_the_path", &[wall]).await;
    let path = line(START_IN_MAP, FRAC_PI_2, GAP_M, 10, FRAC_PI_2);
    let handle = rig.send_path_stepping(&follow_in_map(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let mut passed_through = false;
    rig.run_checking(|base| passed_through |= touches_in_map(base, MAP_FROM_WORLD, &wall))
        .await;
    assert!(passed_through, "the base never reached the map's wall");
    let result = outcome::follow_path::result_of(&handle).await;
    outcome::follow_path::completed(&result);
    rig.shutdown().await;
}

// A load_map during a follow_path in map, which forgets room_map's estimate
// and publishes the grid of the new load at once, brings the base to rest
// and fails the follow with not_localized, naming the change and load_map.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn load_map_during_a_follow_path_fails_not_localized() {
    let mut rig = open_room("loaded_while_following", &[]).await;
    let to_ahead = line(START_IN_MAP, FRAC_PI_2, GAP_M, 12, FRAC_PI_2);
    let handle = rig.send_path_stepping(&follow_in_map(&to_ahead)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    rig.room().set(|room| room.estimate = None);
    let loaded = FakeMap::named("loaded_while_following", &[]).loaded_again(Duration::from_secs(1));
    rig.publish_grid(&loaded).await;
    let (ran, after) = ending(&mut rig).await;
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::NotLocalized,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "the loaded map changed",
            "map loaded_while_following loaded again",
            "load_map",
        ],
    );
    assert_release_burst(ended_ns(&ran), &after);
    rig.shutdown().await;
}

// A follow_path in map whose path lies inside the loaded map and 4 m
// from the base, so its pose nearest the base lies outside the grid of the
// floor, fails with attempt_failed at its first step, before the base moves,
// saying to send a path that starts near the base.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_followed_path_that_starts_far_from_the_base_fails_before_the_base_moves() {
    let mut rig = open_room("path_far_away", &[]).await;
    let far = line([5.0, 1.0], 0.0, GAP_M, 6, 0.0);
    let handle = rig.send_path_stepping(&follow_in_map(&far)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    assert_eq!(ran.len(), 1, "the follow ends at its first step");
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::AttemptFailed,
        "{failure:?}"
    );
    assert_names(
        &failure.message,
        &[
            "of the path's first 2.5 m, the pose nearest the base lies outside the grid of the \
             floor",
            "send a path that starts near the base, such as compute_path's result",
        ],
    );
    assert_nothing_streamed(&mut rig, "the follow that failed at its first step").await;
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// The refusals of the three members that take poses.
// ---------------------------------------------------------------------------

/// The refusals of a navigate_through_poses, a follow_path and a compute_path
/// through `poses` in `frame`, each sent while the rig steps: the member, its
/// failure's kind on the wire and its message.
async fn refusals(
    rig: &mut Rig,
    frame: &str,
    poses: &[PoseRecord],
) -> [(&'static str, &'static str, String); 3] {
    let through_them = navigate_through_poses::GoalRequestData {
        frame: Some(frame.to_string()),
        ..through(poses)
    };
    let navigation = rig
        .send_through_stepping(&through_them)
        .await
        .refusal
        .expect("navigate_through_poses refuses the goal");
    let follow = rig
        .send_path_stepping(&path_goal(Some(frame), None, poses))
        .await
        .refusal
        .expect("follow_path refuses the goal");
    let computed = compute_path::GoalRequestData {
        frame: Some(frame.to_string()),
        ..path_through(poses)
    };
    let request = rig
        .send_compute_stepping(&computed)
        .await
        .refusal
        .expect("compute_path refuses the request");
    [
        (
            "navigate_through_poses",
            navigation.kind.as_str(),
            navigation.message,
        ),
        ("follow_path", follow.kind.as_str(), follow.message),
        ("compute_path", request.kind.as_str(), request.message),
    ]
}

/// Asserts that each of `refused`, as [`refusals`] gives them, has the kind
/// `kind`, its message naming each of `parts`.
fn assert_each_refused(refused: &[(&str, &str, String)], kind: &str, parts: &[&str]) {
    for (member, refused_kind, message) in refused {
        assert_eq!(*refused_kind, kind, "{member}: {message}");
        assert_names(message, parts);
    }
}

// Each member that takes poses refuses a goal or a request whose poses hold
// no pose with rejected, saying to send at least one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn goals_and_paths_with_no_pose_are_refused_rejected() {
    let mut rig = Rig::start(Scene::open()).await;
    let refused = refusals(&mut rig, ODOMETRY_FRAME, &[]).await;
    assert_each_refused(
        &refused,
        "rejected",
        &["poses holds no pose: send at least one pose"],
    );
    rig.shutdown().await;
}

// Each member that takes poses refuses a pose outside the grid centered on
// the base with rejected, naming the pose by its place in the request and
// saying to send a nearer one; compute_path names its start the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_outside_the_grid_is_refused_rejected_naming_its_place() {
    let mut rig = Rig::start(Scene::open()).await;
    let outside = floor_pose(grid_half_side_m() + 0.1, 0.0, 0.0);
    let inside = floor_pose(1.0, 0.0, 0.0);
    let refused = refusals(&mut rig, ODOMETRY_FRAME, &[inside, outside]).await;
    assert_each_refused(
        &refused,
        "rejected",
        &[
            "poses[1], placed in odom",
            "outside the grid of the floor",
            "send a nearer pose",
        ],
    );
    let start = rig
        .send_compute(&path_from(outside, &[inside]))
        .await
        .refusal
        .expect("compute_path refuses the start");
    assert_eq!(start.kind, compute_path::FailureKind::Rejected, "{start:?}");
    assert_names(
        &start.message,
        &["start, placed in odom", "send a nearer start"],
    );
    rig.shutdown().await;
}

// Each member that takes poses refuses a pose that is not finite with
// rejected, naming it by its place in the request; compute_path names its
// start the same way.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pose_that_is_not_finite_is_refused_rejected() {
    let mut rig = Rig::start(Scene::open()).await;
    let not_finite = floor_pose(f64::NAN, 0.0, 0.0);
    let finite = floor_pose(1.0, 0.0, 0.0);
    let refused = refusals(&mut rig, ODOMETRY_FRAME, &[finite, not_finite]).await;
    assert_each_refused(&refused, "rejected", &["poses[1]: "]);
    let start = rig
        .send_compute(&path_from(not_finite, &[finite]))
        .await
        .refusal
        .expect("compute_path refuses the start");
    assert_eq!(start.kind, compute_path::FailureKind::Rejected, "{start:?}");
    assert_names(&start.message, &["start: "]);
    rig.shutdown().await;
}

// Each member that takes poses refuses poses in map while room_map's
// get_map_state reports no map loaded with not_localized, naming load_map,
// then set_initial_pose or reinitialize_global_localization, before anything
// moves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_request_with_no_loaded_map_is_refused_not_localized() {
    let mut rig = open_room("no_map_for_the_poses", &[]).await;
    rig.room().set(|room| {
        room.answer = map_state(None, false, false, false);
        room.estimate = None;
    });
    let ahead = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
    let refused = refusals(&mut rig, MAP_FRAME, &[ahead]).await;
    assert_each_refused(
        &refused,
        "not_localized",
        &["no map is loaded", TO_LOCALIZE],
    );
    assert_nothing_streamed(&mut rig, "the refused map requests").await;
    rig.shutdown().await;
}

// ---------------------------------------------------------------------------
// The zones of the loaded map.
// ---------------------------------------------------------------------------

/// The position of `pose`.
fn placed_xy(pose: Planar) -> [f64; 2] {
    [pose.x, pose.y]
}

/// A keepout zone around [`AHEAD_IN_MAP`], 0.6 m on a side.
fn zone_on_the_goal() -> FakeZone {
    let [x, y] = AHEAD_IN_MAP;
    FakeZone::keepout("goal_zone", [x - 0.3, y - 0.3], [x + 0.3, y + 0.3])
}

/// A keepout zone around [`START_IN_MAP`], 0.8 m on a side: the robot frame's
/// origin stands in it where the base starts.
fn zone_under_the_base() -> FakeZone {
    let [x, y] = START_IN_MAP;
    FakeZone::keepout("under_the_base", [x - 0.4, y - 0.4], [x + 0.4, y + 0.4])
}

/// The rig of [`open_room`] whose map, named `name`, holds `zones`, under
/// `params`.
async fn zoned_room_with(
    params: peppygen::Parameters,
    name: &'static str,
    zones: Vec<FakeZone>,
) -> (Rig, FakeMap) {
    let map = FakeMap::named(name, &[]).with_zones(zones);
    let rig = room_rig_with(
        params,
        Scene::open(),
        &[FRONT],
        &[],
        Plans::AtOnce,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    (rig, map)
}

/// [`zoned_room_with`] the tests' parameters.
async fn zoned_room(name: &'static str, zones: Vec<FakeZone>) -> (Rig, FakeMap) {
    zoned_room_with(params(), name, zones).await
}

/// Publishes `map`'s grid and steps until the node took it.
async fn publish_zones(rig: &mut Rig, map: &FakeMap) {
    rig.publish_grid(map).await;
    rig.step().await;
}

// base_navigation's zones: a map-frame goal whose pose lies in a keepout zone
// fails with unreachable before the base moves, while the base stands outside
// every keepout zone, streaming nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_map_goal_inside_a_keepout_zone_fails_unreachable_before_the_base_moves() {
    let (mut rig, _) = zoned_room("goal_in_a_zone", vec![zone_on_the_goal()]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let ran = rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::Unreachable, "{failure:?}");
    let after = rig.burst_after(ran[0].at_ns).await;
    assert_streams_nothing(&after, "the failed navigation, and after it");
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// base_navigation's override: with override_lethal_cost on and the robot
// frame's origin in a keepout zone, the zone's cells hold the lethal override
// cost, so the navigation plans its way out and the base moves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_base_in_a_keepout_zone_plans_its_way_out_with_the_override_on() {
    let (mut rig, _) = zoned_room("override_on", vec![zone_under_the_base()]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.truth.distance_to([0.0, 0.0]) > 0.1)
        .await;
    rig.shutdown().await;
}

// base_navigation's override: with override_lethal_cost off, a map-frame
// navigation whose base stands in a keepout zone fails with
// start_in_collision before the base moves. The tests' parameters hold Nav2
// bringup's override on: this test turns it off.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_base_in_a_keepout_zone_fails_start_in_collision_with_the_override_off() {
    let mut off = params();
    off.keepout_filter.override_lethal_cost = false;
    let (mut rig, _) = zoned_room_with(off, "override_off", vec![zone_under_the_base()]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::StartInCollision, "{failure:?}");
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// base_navigation's zones: a keepout zone added while a map-frame navigation
// runs holds from its next plan: once map_grids carries a zone over the goal,
// the navigation's next replan finds the goal in collision and the
// navigation fails with unreachable.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_keepout_zone_added_during_a_map_goal_holds_from_its_next_plan() {
    let (mut rig, map) = zoned_room("zone_added", Vec::new()).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until(|base| base.velocity.linear_x() > 0.2).await;
    publish_zones(&mut rig, &map.with_zones(vec![zone_on_the_goal()])).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::Unreachable, "{failure:?}");
    assert_names(&failure.message, &["target", "stands in collision"]);
    rig.shutdown().await;
}

// base_navigation's zones: a compute_path to a pose in a keepout zone fails
// with unreachable; clear_grid leaves the zone, and once map_grids carries the
// zone removed, the next compute_path to that pose finds a path.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_keepout_zone_removed_frees_its_cells_from_the_next_plan_and_clear_grid_leaves_it() {
    let (mut rig, map) = zoned_room("zone_removed", vec![zone_on_the_goal()]).await;
    let goal = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
    let kind_of = async |rig: &mut Rig| {
        let sent = rig.send_compute_stepping(&compute_in_map(&[goal])).await;
        assert!(sent.accepted, "{:?}", sent.refusal);
        let result = outcome::compute_path::result_of(&sent).await;
        match result.outcome {
            compute_path::ResultOutcome::Failed(failure) => Some(failure.kind),
            _ => None,
        }
    };
    assert_eq!(
        kind_of(&mut rig).await,
        Some(compute_path::FailureKind::Unreachable)
    );
    rig.clear_grid().await;
    rig.step().await;
    assert_eq!(
        kind_of(&mut rig).await,
        Some(compute_path::FailureKind::Unreachable),
        "clear_grid leaves the zones"
    );
    publish_zones(&mut rig, &map.with_zones(Vec::new())).await;
    assert_eq!(
        kind_of(&mut rig).await,
        None,
        "a path once the zone is removed"
    );
    rig.shutdown().await;
}

// base_navigation's override: a compute_path decides it at its plan, from where
// the robot frame's origin stands then, as each plan decides it. One accepted
// while the base stands in a keepout zone, which waits while another plans,
// plans once the base was moved out of the zone: the zone's cells are lethal
// then, and its start, where the base stood at its acceptance, in the zone,
// fails it with start_in_collision.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_waiting_compute_path_decides_the_override_where_the_base_stands_at_its_plan() {
    let map = FakeMap::named("override_at_the_plan", &[]).with_zones(vec![zone_under_the_base()]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    let ahead = floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2);
    let running = rig.send_compute_stepping(&compute_in_map(&[ahead])).await;
    assert!(running.accepted, "{:?}", running.refusal);
    rig.world.until_plans_asked(1).await;
    let [x, y] = START_IN_MAP;
    let in_the_zone = floor_pose(x, y + 0.2, FRAC_PI_2);
    let waiting = rig
        .send_compute_stepping(&compute_in_map(&[in_the_zone]))
        .await;
    assert!(waiting.accepted, "{:?}", waiting.refusal);
    // The base moved 1 m along the world's x, out of the zone, its odometry
    // measuring the move.
    let out = Planar {
        x: 1.0,
        y: 0.0,
        yaw: 0.0,
    };
    rig.world.base.truth = out;
    rig.world.base.odometry = out;
    rig.steps(READY_STEPS).await;
    rig.world.release_plans(2);
    let result = outcome::compute_path::result_of(&waiting).await;
    let failure = outcome::compute_path::failure(&result);
    assert_eq!(
        failure.kind,
        compute_path::FailureKind::StartInCollision,
        "{failure:?}"
    );
    rig.shutdown().await;
}

/// Steps a navigation to 2 m ahead of the base, its target in `frame`,
/// across the place of a keepout zone of the loaded map to its goal, and
/// asserts that the robot frame's origin crossed that place.
async fn crosses_the_place_of_a_keepout_zone(name: &'static str, frame: &str) {
    let across = FakeZone::keepout("across", [0.4, 0.3], [1.6, 0.7]);
    let (mut rig, _) = zoned_room(name, vec![across.clone()]).await;
    let ahead = GoalRequestData {
        target: GoalTarget {
            frame: Some(frame.to_string()),
            ..in_odom(2.0, 0.0, 0.0)
        },
        ..goal(0.0, 0.0)
    };
    let handle = rig.send_stepping(&ahead).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let mut crossed = false;
    rig.run_checking(|base| {
        crossed |= across.holds(placed_xy(truly_in_map(base, MAP_FROM_WORLD)));
    })
    .await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    assert!(crossed, "the robot frame's origin crossed the zone's place");
    rig.shutdown().await;
}

// base_navigation's zones: a goal in another frame holds no zone, so a
// navigation in odom drives the robot frame's origin across the place of a
// keepout zone of the loaded map to its goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_in_odom_crosses_the_place_of_a_keepout_zone() {
    crosses_the_place_of_a_keepout_zone("odom_crosses", ODOMETRY_FRAME).await;
}

// base_navigation's zones: a navigation whose target is in the robot frame,
// placed in odom at its acceptance, holds no zone either, and crosses the
// place of a keepout zone to its goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_in_the_robot_frame_crosses_the_place_of_a_keepout_zone() {
    crosses_the_place_of_a_keepout_zone("robot_frame_crosses", ROBOT_FRAME).await;
}

/// A navigation through `poses` in map, within 0.1 m and 0.2 rad of the last.
fn through_in_map(poses: &[PoseRecord]) -> navigate_through_poses::GoalRequestData {
    navigate_through_poses::GoalRequestData {
        frame: Some(MAP_FRAME.to_string()),
        ..through(poses)
    }
}

// base_navigation's zones: a navigate_through_poses in map whose later pose
// lies in a keepout zone fails with unreachable before the base moves, while
// the base stands outside every keepout zone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_navigation_through_poses_with_a_pose_in_a_keepout_zone_fails_unreachable() {
    let (mut rig, _) = zoned_room("through_a_zone", vec![zone_on_the_goal()]).await;
    let [x, y] = START_IN_MAP;
    let poses = [
        floor_pose(x, y + 1.0, FRAC_PI_2),
        floor_pose(AHEAD_IN_MAP[0], AHEAD_IN_MAP[1], FRAC_PI_2),
    ];
    let handle = rig.send_through_stepping(&through_in_map(&poses)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_ended().await;
    let result = outcome::navigate_through_poses::result_of(&handle).await;
    let failure = outcome::navigate_through_poses::failure(&result);
    assert_eq!(
        failure.kind,
        navigate_through_poses::FailureKind::Unreachable,
        "{failure:?}"
    );
    assert_names(&failure.message, &["poses[1]", "keepout zone"]);
    assert_eq!(
        rig.world.base.truth,
        Planar::default(),
        "the base never moved"
    );
    rig.shutdown().await;
}

// base_navigation's zones: the plan of a navigation through poses in map, as
// compute_path gives it through the same poses, goes around a keepout zone
// across the straight line between two poses, no pose of the path in the
// zone, and reaches the last pose.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plan_through_poses_in_map_goes_around_a_keepout_zone() {
    let [x, y] = START_IN_MAP;
    let across = FakeZone::keepout("across", [x - 0.4, y + 1.2], [x + 0.4, y + 1.6]);
    let (mut rig, _) = zoned_room("plan_around_a_zone", vec![across.clone()]).await;
    let poses = [
        floor_pose(x, y + 0.8, FRAC_PI_2),
        floor_pose(x, y + 2.4, FRAC_PI_2),
    ];
    let sent = rig.send_compute_stepping(&compute_in_map(&poses)).await;
    assert!(sent.accepted, "{:?}", sent.refusal);
    let result = outcome::compute_path::result_of(&sent).await;
    let data = outcome::compute_path::completed(&result);
    assert!(
        data.poses
            .iter()
            .all(|pose| !across.holds([pose.position[0], pose.position[1]])),
        "no pose of the path lies in the zone"
    );
    assert_eq!(last_position(data), [x, y + 2.4, 0.0]);
    rig.shutdown().await;
}

// base_navigation's zones: a keepout zone removed while a map-frame
// navigation runs frees its cells from the navigation's next plan. A zone
// across the whole map between the base and its goal leaves no path, and the
// navigation runs its recoveries; once map_grids carries the zone removed, the
// next plan finds the path, and the base reaches the goal.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_keepout_zone_removed_during_a_map_goal_frees_its_cells_from_its_next_plan() {
    let wall = FakeZone::keepout("wall", [-2.9, 0.9], [6.9, 1.2]);
    let (mut rig, map) = zoned_room("zone_removed_running", vec![wall]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_until_feedback(|feedback| feedback.recoveries > 0)
        .await;
    publish_zones(&mut rig, &map.with_zones(Vec::new())).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let data = outcome::navigate_to_pose::completed(&result);
    assert_reached_in_map(
        &data.final_pose.frame,
        data.final_pose.position,
        &rig,
        MAP_FROM_WORLD,
        AHEAD_IN_MAP,
    );
    rig.shutdown().await;
}

// base_navigation's follow_path: a follow_path in map checks no pose against
// the zones and meets a keepout zone across its path through the controller's
// check of the padded footprint: it fails with blocked, the robot frame's
// origin entering no cell of the zone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_in_map_through_a_keepout_zone_fails_blocked_outside_it() {
    let across = FakeZone::keepout("across", [0.0, 0.6], [2.0, 0.9]);
    let (mut rig, _) = zoned_room("follow_through_a_zone", vec![across.clone()]).await;
    let [x, y] = START_IN_MAP;
    let path = line([x, y], FRAC_PI_2, GAP_M, 12, FRAC_PI_2);
    let handle = rig.send_path_stepping(&follow_in_map(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_checking(|base| {
        let truly = truly_in_map(base, MAP_FROM_WORLD);
        assert!(
            !across.holds(placed_xy(truly)),
            "the origin entered the zone: {truly:?}"
        );
    })
    .await;
    let result = outcome::follow_path::result_of(&handle).await;
    let failure = outcome::follow_path::failure(&result);
    assert_eq!(
        failure.kind,
        follow_path::FailureKind::Blocked,
        "{failure:?}"
    );
    rig.shutdown().await;
}

// base_navigation's kept path: a path a navigation in map keeps is judged,
// where its poses lie past the grid of the floor, on the grid its plan ran on
// with the newest zones' keepout cells: a zone added across the kept path past
// the grid of the floor makes the navigation ask a plan at its next decision.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_kept_map_path_the_newest_zones_block_past_the_grid_of_the_floor_is_planned_again() {
    let map = FakeMap::named("kept_path_zoned", &[]);
    let mut rig = room_rig(
        Scene::open(),
        &[FRONT],
        &[],
        Plans::Held,
        &map,
        MAP_FROM_WORLD,
    )
    .await;
    rig.world.release_plans(1);
    let target = [START_IN_MAP[0], START_IN_MAP[1] + 3.3];
    let handle = rig.send_stepping(&in_map(target, FRAC_PI_2)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    rig.run_on(helpers::mock_base::steps_in(0.3)).await;
    assert_eq!(rig.world.plans_asked(), 1, "the first plan");
    // The zone lies past the grid of the floor at the next decision, a
    // planning period into the follow: the base drives less than 0.5 m by then.
    let far = START_IN_MAP[1] + grid_half_side_m() + 0.5;
    assert!(far + 0.15 < target[1], "the goal lies past the zone");
    let across = FakeZone::keepout("far_across", [0.0, far], [2.0, far + 0.15]);
    publish_zones(&mut rig, &map.with_zones(vec![across])).await;
    rig.run_on(helpers::mock_base::steps_in(1.0)).await;
    assert_eq!(rig.world.plans_asked(), 2, "the zone blocks the kept path");
    rig.shutdown().await;
}

/// The speed (m/s) of [`slow_corridor`], below the base's 0.5 m/s.
const ZONE_SPEED: f64 = 0.15;

/// How far (m) inside [`slow_corridor`]'s edges the robot frame's origin
/// stands for its setpoints to be held, and past its far edge for them to be
/// free again: the limit takes the zone at the rebuild after the origin enters
/// it and releases it at the rebuild after the origin leaves it, a step later,
/// which a base at 0.5 m/s covers in 0.025 m.
const INSIDE_M: f64 = 0.1;

/// A speed zone across the way ahead of the base, from map's y 0.5 m to 1.5 m,
/// whose far edge lies short of the approach to [`AHEAD_IN_MAP`] that the
/// controller slows on.
fn slow_corridor() -> FakeZone {
    FakeZone::speed("corridor", [-3.0, 0.5], [7.0, 1.5], ZONE_SPEED)
}

/// What a goal through [`slow_corridor`] did: how many steps the robot frame's
/// origin stood well inside it, whether a setpoint before it and one past it
/// exceeded its speed, and the base's speed when its origin entered it.
struct ThroughTheCorridor {
    steps_inside: usize,
    faster_before: bool,
    faster_after: bool,
    entry_speed_m_s: f64,
}

/// Steps the goal in flight to [`AHEAD_IN_MAP`] to its end, asserting that
/// each setpoint while the robot frame's origin stands [`INSIDE_M`] inside
/// [`slow_corridor`] is at or below its speed. A setpoint past the corridor
/// counts while the origin stands short of the controller's approach to the
/// goal.
async fn through_the_corridor(rig: &mut Rig) -> ThroughTheCorridor {
    let slow = slow_corridor();
    let [low, high] = [slow.min[1], slow.max[1]];
    let approach_starts = AHEAD_IN_MAP[1] - params().controller.approach_velocity_scaling_dist_m;
    assert!(
        high + INSIDE_M < approach_starts,
        "the base speeds up past the corridor"
    );
    let mut seen = ThroughTheCorridor {
        steps_inside: 0,
        faster_before: false,
        faster_after: false,
        entry_speed_m_s: f64::NAN,
    };
    for _ in 0..DRIVE_STEPS {
        let truly = truly_in_map(&rig.world.base, MAP_FROM_WORLD);
        if slow.holds(placed_xy(truly)) && seen.entry_speed_m_s.is_nan() {
            seen.entry_speed_m_s = rig.world.base.velocity.linear_x().abs();
        }
        let step = rig.step().await;
        let speed_m_s = rig.world.setpoint_at(step.at_ns).map_or(0.0, speed);
        if truly.y > low + INSIDE_M && truly.y < high - INSIDE_M {
            seen.steps_inside += 1;
            assert!(
                speed_m_s <= ZONE_SPEED + 1e-9,
                "{speed_m_s} m/s in the zone at {truly:?}"
            );
        }
        seen.faster_before |= truly.y < low && speed_m_s > ZONE_SPEED;
        seen.faster_after |=
            truly.y > high + INSIDE_M && truly.y < approach_starts && speed_m_s > ZONE_SPEED;
        if step.goal_ended {
            break;
        }
    }
    assert!(seen.steps_inside > 0, "the origin stood in the zone");
    seen
}

// base_navigation's speed zones: while the robot frame's origin stands in a
// speed zone, each setpoint's linear velocity is at or below the zone's speed,
// and before the zone the setpoints exceed it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_speed_zone_holds_the_setpoints_at_its_speed_while_the_origin_stands_in_it() {
    let (mut rig, _) = zoned_room("speed_zone", vec![slow_corridor()]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let seen = through_the_corridor(&mut rig).await;
    assert!(
        seen.faster_before && seen.faster_after,
        "the base exceeds the zone's speed before it and past it"
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

// base_navigation's speed zones: a follow_path in map keeps its setpoints at
// or below a speed zone's speed while the robot frame's origin stands in it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_follow_path_in_map_keeps_to_a_speed_zones_speed() {
    let (mut rig, _) = zoned_room("speed_zone_follow", vec![slow_corridor()]).await;
    let path = line(START_IN_MAP, FRAC_PI_2, GAP_M, 12, FRAC_PI_2);
    let handle = rig.send_path_stepping(&follow_in_map(&path)).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let seen = through_the_corridor(&mut rig).await;
    assert!(
        seen.faster_before && seen.faster_after,
        "the base exceeds the zone's speed before it and past it"
    );
    let result = outcome::follow_path::result_of(&handle).await;
    outcome::follow_path::completed(&result);
    rig.shutdown().await;
}

// base_navigation's speed zones: with the path lookahead on, the base slows
// before it enters a speed zone along its path: its speed when the robot
// frame's origin enters the zone is at or below the zone's speed, plus
// describe_base's rest velocity along x. The tests' parameters hold the
// lookahead off, the speed filter's default: this test turns it on.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn with_the_lookahead_the_base_slows_before_it_enters_a_speed_zone() {
    let mut ahead = params();
    ahead.speed_filter.enable_path_lookahead = true;
    let (mut rig, _) = zoned_room_with(ahead, "speed_zone_ahead", vec![slow_corridor()]).await;
    let handle = rig.send_stepping(&ahead_in_map()).await;
    assert!(handle.accepted, "{:?}", handle.refusal);
    let seen = through_the_corridor(&mut rig).await;
    assert!(
        seen.entry_speed_m_s <= ZONE_SPEED + LIMITS.rest_velocity_m_s,
        "{} m/s at the zone's edge",
        seen.entry_speed_m_s
    );
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
}

/// The cost get_grid gives at `point` of its frame.
fn cost_at(grid: &get_grid::Response, point: [f64; 2]) -> u8 {
    let [x_min, _, y_min, _] = grid.extent;
    let column = ((point[0] - x_min) / grid.cell_size_m) as u32;
    let row = ((point[1] - y_min) / grid.cell_size_m) as u32;
    grid.costs[(row * grid.columns + column) as usize]
}

// base_navigation's get_grid: in map it gives the costs the next plan reads,
// the keepout cells lethal, the loaded map's extent held, at the time of the
// answer on the node's clock; a compute_path through a cell it gives lethal
// fails unreachable, and one to a free cell finds a path. In odom the grid of
// the floor holds no zone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn get_grid_gives_the_costs_the_next_plan_reads_the_keepout_cells_lethal_in_map() {
    // A keepout zone beside the base, within the grid of the floor's reach of
    // it and clear of its footprint: 1 m along the world's x and 0.8 m to its
    // right.
    let beside_in_world = Planar {
        x: 1.0,
        y: -0.8,
        yaw: 0.0,
    };
    let beside = placed_xy(room_map::placed(MAP_FROM_WORLD, beside_in_world));
    let zone_beside = FakeZone::keepout(
        "beside",
        [beside[0] - 0.2, beside[1] - 0.2],
        [beside[0] + 0.2, beside[1] + 0.2],
    );
    let (mut rig, map) =
        zoned_room("grid_of_the_plan", vec![zone_on_the_goal(), zone_beside]).await;
    let before = wire(rig.world.now_ns);
    let grid = rig
        .get_grid(Some(MAP_FRAME))
        .await
        .expect("the grid in map");
    let after = wire(rig.world.now_ns);
    assert_eq!(grid.frame, MAP_FRAME);
    assert!(
        (before..=after).contains(&grid.timestamp),
        "{:?} within the answer",
        grid.timestamp
    );
    let [x_min, x_max, y_min, y_max] = grid.extent;
    let [mx_min, mx_max, my_min, my_max] = map.extent();
    assert!(
        x_min <= mx_min && x_max >= mx_max && y_min <= my_min && y_max >= my_max,
        "{:?} holds the map's extent",
        grid.extent
    );
    assert_eq!(grid.costs.len(), (grid.columns * grid.rows) as usize);
    assert_eq!(
        cost_at(&grid, AHEAD_IN_MAP),
        254,
        "a keepout cell is lethal"
    );
    assert_eq!(cost_at(&grid, beside), 254, "the zone beside the base");
    let free = [AHEAD_IN_MAP[0] + 1.5, AHEAD_IN_MAP[1]];
    assert_eq!(cost_at(&grid, free), 0, "a cell far from every obstacle");
    let kind_of = async |rig: &mut Rig, [x, y]: [f64; 2]| {
        let sent = rig
            .send_compute_stepping(&compute_in_map(&[floor_pose(x, y, 0.0)]))
            .await;
        let result = outcome::compute_path::result_of(&sent).await;
        match result.outcome {
            compute_path::ResultOutcome::Failed(failure) => Some(failure.kind),
            _ => None,
        }
    };
    assert_eq!(
        kind_of(&mut rig, AHEAD_IN_MAP).await,
        Some(compute_path::FailureKind::Unreachable)
    );
    assert_eq!(kind_of(&mut rig, free).await, None);
    let in_odom = rig.get_grid(None).await.expect("the grid in odom");
    assert_eq!(in_odom.frame, ODOMETRY_FRAME);
    assert!(
        in_odom.costs.iter().all(|&cost| cost == 0 || cost == 255),
        "the grid of the floor holds no zone and sees no obstacle on an open floor"
    );
    assert_ne!(
        cost_at(&in_odom, placed_xy(beside_in_world)),
        254,
        "the zone's place in odom, where the base's odometry started at the world's origin"
    );
    rig.shutdown().await;
}

// base_navigation's get_grid: one in map while no map is loaded is refused
// with not_localized, naming load_map, one while the loaded map has no extent
// with rejected, saying to ask for the grid in odom, and one while
// set_initial_pose waits with precondition_failed; one in a frame the tree
// does not hold with unknown_frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn get_grid_in_map_with_no_map_loaded_is_refused_not_localized() {
    let (mut rig, _) = zoned_room("grid_with_no_map", Vec::new()).await;
    let unknown = rig
        .get_grid(Some("nowhere"))
        .await
        .expect_err("no such frame");
    assert_eq!(
        unknown.kind,
        get_grid::FailureKind::UnknownFrame,
        "{unknown:?}"
    );
    rig.room().set(|room| {
        room.answer = map_state(None, false, false, false);
        room.estimate = None;
    });
    let refused = rig
        .get_grid(Some(MAP_FRAME))
        .await
        .expect_err("no map loaded");
    assert_eq!(
        refused.kind,
        get_grid::FailureKind::NotLocalized,
        "{refused:?}"
    );
    assert_names(&refused.message, &["no map is loaded", "load_map"]);
    let map = FakeMap::named("grid_with_no_map", &[]);
    let no_extent = get_map_state::ResponseDataMap {
        extent: None,
        ..map.described()
    };
    rig.room().set(|room| {
        room.answer = get_map_state::ResponseData::new(Some(no_extent), true, false, false, true);
    });
    let refused = rig.get_grid(Some(MAP_FRAME)).await.expect_err("no extent");
    assert_eq!(refused.kind, get_grid::FailureKind::Rejected, "{refused:?}");
    assert_names(
        &refused.message,
        &["no extent", "ask for the grid with frame odom"],
    );
    rig.room()
        .set(|room| room.answer = map_state(Some(&map), false, true, true));
    let refused = rig
        .get_grid(Some(MAP_FRAME))
        .await
        .expect_err("set_initial_pose waits");
    assert_eq!(
        refused.kind,
        get_grid::FailureKind::PreconditionFailed,
        "{refused:?}"
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fleet_halt_and_clear_between_two_drive_states_ends_the_current_goal() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    let stopped = rig.world.now_ns;
    rig.fleet.halt("operator");
    rig.world.lock.until_fleet(true).await;
    rig.fleet.clear_halt();
    rig.world.lock.until_fleet(false).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, data) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["fleet_hold"]);
    assert_eq!(ns(data.final_pose.timestamp), stopped);
    rig.steps(3).await;
    let burst = rig.world.setpoints_in(stopped + 1..);
    assert_eq!(burst.len(), 3);
    assert!(burst.iter().all(|(_, cmd)| is_zero(cmd)));
    assert!(rig.send(&goal(1.0, 0.0)).await.accepted);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fleet_halt_during_map_placement_refuses_the_goal_after_clear() {
    let mut rig = open_room("halt_at_admission", &[]).await;
    rig.room().set(|room| room.poses_on = false);
    let mut answered = rig.room().answered();
    answered.borrow_and_update();
    let goal = ahead_in_map();
    let refusal = {
        let sent = navigate_to_pose::send_goal(&rig.harness, &goal, FEEDBACK_KEPT, ANSWER_BUDGET);
        tokio::pin!(sent);
        tokio::select! {
            _ = &mut sent => panic!("the goal waits for a map pose"),
            changed = answered.changed() => changed.expect("the fake answers get_map_state"),
        }
        rig.fleet.halt("operator");
        rig.world.lock.until_fleet(true).await;
        rig.fleet.clear_halt();
        rig.world.lock.until_fleet(false).await;
        rig.room().set(|room| room.poses_on = true);
        rig.world
            .answer_stepping(&rig.harness.clock, sent)
            .await
            .refusal
            .expect("the hold interrupted placement")
    };
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed);
    assert_names(&refusal.message, &["fleet_hold", "send the goal again"]);
    assert_nothing_streamed(&mut rig, "the refused map goal").await;
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_waiting_to_start_keeps_its_first_hold_and_pose_past_the_drive_window() {
    for repeated in [false, true] {
        let mut rig = Rig::start(Scene::open()).await;
        rig.ready().await;
        let pending: outcome::navigate_to_pose::Sent = navigate_to_pose::send_goal(
            &rig.harness,
            &goal(2.0, 0.0),
            FEEDBACK_KEPT,
            ANSWER_BUDGET,
        )
        .await
        .expect("the goal is answered")
        .into();
        assert!(pending.accepted);
        rig.world.base.follow_state = FollowState::RobotStop;
        rig.world.base.odometry.x = 0.1;
        rig.step().await;
        let first = rig.world.now_ns;
        rig.world.base.follow_state = FollowState::Following;
        rig.world.base.odometry.x = 0.2;
        rig.steps(silent_steps()).await;
        if repeated {
            rig.world.base.follow_state = FollowState::FollowerGoal;
            rig.world.base.parts_within_footprint = false;
            rig.step().await;
            rig.world.base.follow_state = FollowState::Following;
            rig.world.base.parts_within_footprint = true;
            rig.step().await;
        }
        rig.world.lock.start_a_goal().await;
        // A replacement can arrive before the first control step.
        if !repeated {
            rig.steps(4).await;
        }
        assert_nothing_streamed(&mut rig, "the held navigation").await;
        let result = outcome::navigate_to_pose::result_of(&pending).await;
        let (reason, data) = outcome::navigate_to_pose::cancelled(&result);
        assert_names(reason, &["robot_stop"]);
        assert_eq!(ns(data.final_pose.timestamp), first);
        assert_eq!(data.final_pose.position, [0.1, 0.0, 0.0]);
        rig.shutdown().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_waiting_to_start_cannot_cross_a_fleet_halt_and_clear() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.ready().await;
    let pending: outcome::navigate_to_pose::Sent =
        navigate_to_pose::send_goal(&rig.harness, &goal(2.0, 0.0), FEEDBACK_KEPT, ANSWER_BUDGET)
            .await
            .expect("the goal is answered")
            .into();
    assert!(pending.accepted);
    rig.fleet.halt("operator");
    rig.world.lock.until_fleet(true).await;
    rig.fleet.clear_halt();
    rig.world.lock.until_fleet(false).await;
    rig.world.lock.start_a_goal().await;
    let result = outcome::navigate_to_pose::result_of(&pending).await;
    let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["fleet_hold"]);
    assert_nothing_streamed(&mut rig, "the cancelled goal").await;
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_the_fleet_listing_cancels_motion_and_refuses_a_new_goal() {
    let mut rig = Rig::start(Scene::open()).await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    rig.fleet.silence();
    rig.fleet.lose_follow();
    rig.world.lock.until_fleet(true).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["fleet_hold"]);
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed);
    assert_names(&refusal.message, &["fleet_hold", "peppy stack list"]);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_motion_epoch_ends_the_goal_even_when_the_base_still_reports_following() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.world.base.motion_epoch = 42;
    rig.step().await;
    let handle = rig.send_when_ready(&goal(2.0, 0.0)).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    let sent = rig.world.setpoints_in(..);
    assert!(!sent.is_empty());
    assert!(sent.iter().all(|(_, cmd)| cmd.motion_epoch == 42));
    let last = rig.world.now_ns;
    rig.world.base.motion_epoch = 43;
    rig.steps(3).await;
    let result = outcome::navigate_to_pose::result_of(&handle).await;
    let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
    assert_names(reason, &["motion_epoch"]);
    let release = rig.world.setpoints_in(last + 1..);
    assert_eq!(release.len(), 3);
    assert!(
        release
            .iter()
            .all(|(_, cmd)| cmd.motion_epoch == 43 && is_zero(cmd))
    );
    assert!(rig.send(&goal(1.0, 0.0)).await.accepted);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_zero_motion_epoch_cannot_authorize_a_goal() {
    let mut rig = Rig::start(Scene::open()).await;
    rig.world.base.motion_epoch = 0;
    rig.ready().await;
    let refusal = rig.refusal(&goal(1.0, 0.0)).await;
    assert_eq!(refusal.kind, FailureKind::PreconditionFailed);
    assert_names(&refusal.message, &["motion_epoch"]);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_waiting_to_start_observes_a_motion_epoch_change_and_odometry_reset() {
    for reset in [false, true] {
        let mut rig = Rig::start(Scene::open()).await;
        rig.ready().await;
        let pending: outcome::navigate_to_pose::Sent = navigate_to_pose::send_goal(
            &rig.harness,
            &goal(2.0, 0.0),
            FEEDBACK_KEPT,
            ANSWER_BUDGET,
        )
        .await
        .expect("the goal is answered")
        .into();
        assert!(pending.accepted);
        if reset {
            rig.answer_describe_base(measured());
            rig.world
                .base
                .start_odometry_over(rig.world.now_ns + STEP_NS);
        } else {
            rig.world.base.motion_epoch += 1;
        }
        rig.step().await;
        rig.world.lock.start_a_goal().await;
        let result = outcome::navigate_to_pose::result_of(&pending).await;
        if reset {
            let failure = outcome::navigate_to_pose::failure(&result);
            assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
            assert_names(&failure.message, &["odometry started over"]);
        } else {
            let (reason, _) = outcome::navigate_to_pose::cancelled(&result);
            assert_names(reason, &["motion_epoch"]);
        }
        assert_nothing_streamed(&mut rig, "the interrupted goal").await;
        rig.shutdown().await;
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_the_camera_hold_ends_motion_even_while_frames_arrive() {
    use peppygen::consumed_services::sensor_streams::{hold, release};
    use tokio::sync::watch;
    let mut rig = Rig::with_live_camera().await;
    let streams = rig.streams.take().unwrap();
    let (want, mut mode) = watch::channel(false);
    let (confirmed, mut seen) = watch::channel(None);
    let service = tokio::spawn(async move {
        streams
            .release
            .enqueue_response(release::ResponseData::new(3000, vec![], vec![], vec![]))
            .unwrap();
        let mut previous = None;
        loop {
            let (request, reply) = streams.hold.next_request(ANSWER_BUDGET).await.unwrap();
            // The next request follows the processing of the preceding answer.
            confirmed.send_replace(previous);
            let live = *mode.borrow_and_update();
            let sensors = if live {
                vec![hold::ResponseDataSensorsItem {
                    robot: request.robot,
                    name: FRONT.name.into(),
                    kind: "rgbd_camera".into(),
                    mode: "live".into(),
                    holders: vec![request.holder],
                    requested_hz: 15.,
                    measured_hz: 15.,
                    health: "healthy".into(),
                }]
            } else {
                Vec::new()
            };
            reply
                .respond(hold::ResponseData::new(3000, sensors, vec![], vec![]))
                .await
                .unwrap();
            previous = Some(live);
        }
    });
    rig.answer_describe_base(measured());
    rig.steps(3).await;
    let point = goal(1., 0.);
    let refused = rig.refusal(&point).await;
    assert_eq!(refused.kind, FailureKind::ResourceUnavailable);
    assert_names(&refused.message, &["live simulation"]);
    want.send(true).unwrap();
    seen.wait_for(|s| *s == Some(true)).await.unwrap();
    let first = rig.send_when_ready(&point).await;
    rig.run_until(|base| base.velocity.linear_x() > 0.1).await;
    want.send(false).unwrap();
    seen.wait_for(|s| *s == Some(false)).await.unwrap();
    assert!(rig.step().await.goal_ended);
    let result = outcome::navigate_to_pose::result_of(&first).await;
    let failure = outcome::navigate_to_pose::failure(&result);
    assert_eq!(failure.kind, FailureKind::ResourceUnavailable);
    assert_names(&failure.message, &["live simulation"]);
    rig.run_until(|base| base.velocity.linear_x() == 0.).await;
    want.send(true).unwrap();
    seen.wait_for(|s| *s == Some(true)).await.unwrap();
    let refused = rig.refusal(&point).await;
    assert_names(&refused.message, &["live simulation"]);
    rig.step().await;
    let next = rig.send_when_ready(&point).await;
    rig.run_until_ended().await;
    let result = outcome::navigate_to_pose::result_of(&next).await;
    outcome::navigate_to_pose::completed(&result);
    rig.shutdown().await;
    service.abort();
}
