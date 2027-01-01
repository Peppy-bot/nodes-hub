//! plan_cartesian_path over the generated harness, as a caller sees it: a path that checks
//! collisions waits for the camera's first depth frame and a path that does not answers
//! before it; each waypoint comes with the grasp-point pose limb_state reports there; a
//! line toward a table the camera sees ends before the table and covers its whole length with
//! collisions unchecked; a start in contact with the table or inside the clearance from it
//! fails, a cancel ends the goal cancelled, and every refusal comes at a goal's admission.

mod common;

use chain_kinematics::nalgebra::{Isometry3, Translation3, Vector3};
use control_core::geometry::pose_arrays;
use motion_planner::node::NO_DEPTH_FRAME;
use peppygen::exposed_actions::motion_planning::plan_cartesian_path::{
    GoalLinkClearancesItem, GoalWaypointsItem,
};
use peppygen::fixtures::exposed_actions::motion_planning::plan_cartesian_path::{
    CancelState, Failure, FailureKind, GoalRequestData, ResultData, ResultOutcome, send_goal,
};
use peppygen::fixtures::harness::Harness;

use common::{
    ARM_DOF, CLEAR_OR_ALLOW_WAY_OUT, LEFT, OPENARM_V2, Solid, TIMEOUT, along, arms, at_ms,
    facing_the_robot, left_ready, looking_at, over_the_table, publish_arms, render, right_ready,
    robot_frame, start_with_camera, start_without_camera, take_frame, under_a_seen_table,
    under_the_table,
};

/// A path of the left arm's grasp point from where it stands through `poses`.
fn path_through(poses: &[Isometry3<f64>], avoid_collisions: bool) -> GoalRequestData {
    GoalRequestData {
        arm_name: "left_arm".to_string(),
        start_joint_positions: None,
        link_name: "openarm_left_tcp".to_string(),
        frame: Some(robot_frame()),
        timestamp: None,
        waypoints: poses
            .iter()
            .map(|pose| {
                let (position, orientation) = pose_arrays(pose);
                GoalWaypointsItem {
                    position,
                    orientation,
                }
            })
            .collect(),
        avoid_collisions,
        link_clearances: None,
    }
}

/// The grasp point's pose with the left arm at `q`.
fn hand(q: &[f64; ARM_DOF]) -> Isometry3<f64> {
    OPENARM_V2.arms[LEFT].geometry.chain().root_ee_pose(q)
}

/// `pose` moved `m` along z, its orientation kept.
fn raised(pose: &Isometry3<f64>, m: f64) -> Isometry3<f64> {
    Isometry3::from_parts(
        Translation3::from(pose.translation.vector + Vector3::z() * m),
        pose.rotation,
    )
}

/// How a path ends without a result.
#[derive(Debug)]
enum Ended {
    /// The node refused the goal: it took nothing.
    Refused(Failure),
    /// The node took the goal and failed it.
    Failed(Failure),
}

/// How a path ends: its result, or the failure it was refused or failed with.
async fn path(harness: &Harness, goal: &GoalRequestData) -> Result<ResultData, Ended> {
    let handle = send_goal(harness, goal, peppygen::DEFAULT_FEEDBACK_BOUND, TIMEOUT)
        .await
        .expect("the goal is sent");
    if let Some(refusal) = handle.refusal {
        return Err(Ended::Refused(refusal));
    }
    match handle
        .get_result(TIMEOUT)
        .await
        .expect("the result arrives")
        .outcome
    {
        ResultOutcome::Completed(data) => Ok(data),
        ResultOutcome::Failed(failure) => Err(Ended::Failed(failure)),
        other => panic!("the path ends {other:?}"),
    }
}

/// The failure a goal is refused with; panics on any other end.
async fn refusal(harness: &Harness, goal: &GoalRequestData) -> Failure {
    match path(harness, goal).await {
        Err(Ended::Refused(failure)) => failure,
        other => panic!("the goal is refused, not {other:?}"),
    }
}

// Before the camera's first depth frame a path that checks collisions is refused, and one
// that does not covers its line, with no map stamp, each waypoint holding the grasp-point
// pose there. After the frame, the path that checks collisions answers the frame's stamp.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_path_that_checks_collisions_waits_for_a_depth_frame_and_one_that_does_not_answers()
-> peppygen::Result<()> {
    let (harness, mocks) = start_with_camera(&facing_the_robot()).await?;
    publish_arms(&mocks, at_ms(0), &arms(left_ready(), right_ready())).await?;
    let poses = [raised(&hand(&left_ready()), 0.05)];

    let refused = refusal(&harness, &path_through(&poses, true)).await;
    assert!(
        refused.kind == FailureKind::PreconditionFailed
            && refused.message.starts_with(NO_DEPTH_FRAME),
        "{refused}"
    );

    let unchecked = path(&harness, &path_through(&poses, false))
        .await
        .expect("a path");
    assert_eq!(unchecked.fraction, 1.0);
    assert_eq!(unchecked.map_stamp, None);
    assert_eq!(unchecked.start_joint_positions, left_ready().to_vec());
    for waypoint in &unchecked.waypoints {
        let q: [f64; ARM_DOF] = waypoint.joint_positions.as_slice().try_into().expect("7");
        assert_eq!(
            (waypoint.position, waypoint.orientation),
            pose_arrays(&hand(&q))
        );
    }

    let clear = common::beyond_range();
    take_frame(&harness, &mocks, at_ms(0), &clear, left_ready()).await?;
    let checked = path(&harness, &path_through(&poses, true))
        .await
        .expect("a path");
    assert_eq!(checked.fraction, 1.0);
    assert_eq!(checked.map_stamp, Some(at_ms(0)));
    harness.shutdown().await
}

// A line down toward a table the camera sees ends where the arm comes to the clearance from
// the table, past its start; with collisions unchecked it covers the whole line.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_line_toward_a_table_ends_before_it_unless_collisions_go_unchecked()
-> peppygen::Result<()> {
    let start = hand(&over_the_table());
    let here = start.translation.vector;
    let top = here.z - 0.2;
    let table: Solid = (
        [here.x - 0.2, here.y - 0.2, top - 0.1],
        [here.x + 0.2, here.y + 0.2, top],
    );
    let camera = looking_at(
        Vector3::new(here.x + 0.5, here.y, top + 0.7),
        Vector3::new(here.x, here.y, top),
    );
    let (harness, mocks) = start_with_camera(&camera).await?;
    publish_arms(&mocks, at_ms(0), &arms(over_the_table(), right_ready())).await?;
    take_frame(
        &harness,
        &mocks,
        at_ms(0),
        &render(&camera, None, &[table]),
        over_the_table(),
    )
    .await?;
    let poses = [raised(&start, -0.15)];

    let blocked = path(&harness, &path_through(&poses, true))
        .await
        .expect("a path");
    assert!(
        blocked.fraction > 0.0 && blocked.fraction < 1.0,
        "the line toward the table covers {}",
        blocked.fraction
    );

    let unchecked = path(&harness, &path_through(&poses, false))
        .await
        .expect("a path");
    assert_eq!(unchecked.fraction, 1.0);
    harness.shutdown().await
}

/// A path of the left arm's grasp point from `start` to 5 cm above where it stands there.
fn up_from(start: &[f64; ARM_DOF], avoid_collisions: bool) -> GoalRequestData {
    GoalRequestData {
        start_joint_positions: Some(start.to_vec()),
        ..path_through(&[raised(&hand(start), 0.05)], avoid_collisions)
    }
}

fn up_with_zero_gripper_clearance(start: &[f64; ARM_DOF]) -> GoalRequestData {
    let gripper = OPENARM_V2.arms[LEFT]
        .gripper_links
        .iter()
        .map(|name| GoalLinkClearancesItem {
            link_name: name.clone(),
            clearance_m: 0.0,
        })
        .collect();
    GoalRequestData {
        link_clearances: Some(gripper),
        ..up_from(start, true)
    }
}

// A start in contact with a table the camera sees fails once taken, naming the pair and the
// way out; with collisions unchecked, the same start walks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_start_in_contact_fails_unless_collisions_go_unchecked() -> peppygen::Result<()> {
    let (harness, _mocks, crossing_t) = under_a_seen_table().await?;
    let crossing = along(&under_the_table(), &over_the_table(), crossing_t);
    let Err(Ended::Failed(failed)) = path(&harness, &up_from(&crossing, true)).await else {
        panic!("a path from a start in contact fails once taken");
    };
    assert_eq!(failed.kind, FailureKind::StartInCollision, "{failed}");
    assert!(
        failed.message.contains(" overlaps the occupancy map by ")
            && failed.message.ends_with(CLEAR_OR_ALLOW_WAY_OUT),
        "{failed}"
    );
    let Err(Ended::Failed(overlap)) =
        path(&harness, &up_with_zero_gripper_clearance(&crossing)).await
    else {
        panic!("zero clearance still checks for contact");
    };
    assert_eq!(overlap.kind, FailureKind::StartInCollision, "{overlap}");
    assert!(
        path(&harness, &up_from(&crossing, false)).await.is_ok(),
        "the same start with collisions unchecked walks"
    );
    harness.shutdown().await
}

/// The steps the next test takes from where the hand crosses the table's top to over the
/// table: each turns the elbow by a few milliradians, a link's motion small beside the
/// clearance.
const LIFT_STEPS: u32 = 200;

// The first start out of contact with a table the camera sees, on the motion up from where
// the hand crosses its top, stands inside the clearance from it: a path from there fails
// once taken, naming the pair and the way out. With zero clearance on just the gripper it walks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_gripper_clearance_applies_to_the_map_for_one_cartesian_path() -> peppygen::Result<()> {
    let (harness, _mocks, crossing_t) = under_a_seen_table().await?;
    let mut out_of_contact = None;
    for step in 1..=LIFT_STEPS {
        let t = crossing_t + (1.0 - crossing_t) * f64::from(step) / f64::from(LIFT_STEPS);
        let start = along(&under_the_table(), &over_the_table(), t);
        let ended = path(&harness, &up_from(&start, true)).await;
        let in_contact =
            matches!(&ended, Err(Ended::Failed(failure)) if failure.message.contains(" overlaps "));
        if !in_contact {
            out_of_contact = Some((start, ended));
            break;
        }
    }
    let (start, failed) = match out_of_contact {
        Some((start, Err(Ended::Failed(failed)))) => (start, failed),
        other => panic!("the first start out of contact fails once taken, not {other:?}"),
    };
    assert_eq!(failed.kind, FailureKind::StartInCollision, "{failed}");
    assert!(
        failed
            .message
            .contains(" m from the map, inside the clearance ")
            && failed.message.ends_with(CLEAR_OR_ALLOW_WAY_OUT),
        "{failed}"
    );
    assert!(
        path(&harness, &up_from(&start, false)).await.is_ok(),
        "the same start with collisions unchecked walks"
    );
    let checked = path(&harness, &up_with_zero_gripper_clearance(&start))
        .await
        .expect("the gripper can lift away from the table");
    assert!(checked.map_stamp.is_some());
    assert_eq!(checked.fraction, 1.0);
    harness.shutdown().await
}

/// Lines of 1 cm the next test sends: at each step's work, a run far longer than a cancel takes
/// to arrive on any host.
const MANY_LINES: usize = 20_000;

// A cancel of a path of many lines ends the goal cancelled, its empty result in the robot frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancel_ends_the_goal_cancelled() -> peppygen::Result<()> {
    let (harness, _mocks) = start_without_camera(&arms(left_ready(), right_ready())).await?;
    let here = hand(&left_ready());
    let there = raised(&here, 0.01);
    let poses: Vec<Isometry3<f64>> = (0..MANY_LINES)
        .map(|k| if k % 2 == 0 { there } else { here })
        .collect();
    let handle = send_goal(
        &harness,
        &path_through(&poses, false),
        peppygen::DEFAULT_FEEDBACK_BOUND,
        TIMEOUT,
    )
    .await?;
    assert!(handle.accepted, "{:?}", handle.refusal);
    assert_eq!(handle.cancel_goal(TIMEOUT).await?, CancelState::Signalled);
    match handle.get_result(TIMEOUT).await?.outcome {
        ResultOutcome::Cancelled { data, .. } => assert_eq!(data.frame, robot_frame()),
        outcome => panic!("a cancelled goal, not {outcome:?}"),
    }
    harness.shutdown().await
}

// Every refusal comes at a goal's admission: rejected for a link that is not fixed to the grasp
// link and for no pose to pass through, precondition_failed for a start outside a joint limit
// by more than the start tolerance, and unknown_frame for a path in odom with transforms
// vacant.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_refusal_comes_before_acceptance() -> peppygen::Result<()> {
    let (harness, _mocks) = start_without_camera(&arms(left_ready(), right_ready())).await?;
    let unchecked = GoalRequestData {
        avoid_collisions: false,
        ..up_with_zero_gripper_clearance(&left_ready())
    };
    let refused = refusal(&harness, &unchecked).await;
    assert_eq!(refused.kind, FailureKind::Rejected, "{refused}");
    assert!(
        refused.message.contains("set avoid_collisions to true"),
        "{refused}"
    );
    let inner = GoalRequestData {
        link_name: "openarm_left_link3".to_string(),
        ..path_through(&[hand(&left_ready())], true)
    };
    let refused = refusal(&harness, &inner).await;
    assert_eq!(refused.kind, FailureKind::Rejected, "{refused}");
    let refused = refusal(&harness, &path_through(&[], true)).await;
    assert_eq!(refused.kind, FailureKind::Rejected, "{refused}");
    let mut outside = left_ready();
    outside[3] = -1.0;
    let from_outside = GoalRequestData {
        start_joint_positions: Some(outside.to_vec()),
        ..path_through(&[hand(&left_ready())], true)
    };
    let refused = refusal(&harness, &from_outside).await;
    assert_eq!(refused.kind, FailureKind::PreconditionFailed, "{refused}");
    let in_odom = GoalRequestData {
        frame: Some("odom".to_string()),
        ..path_through(&[hand(&left_ready())], true)
    };
    let refused = refusal(&harness, &in_odom).await;
    assert_eq!(
        (refused.kind, refused.message.as_str()),
        (
            FailureKind::UnknownFrame,
            "transforms is vacant: give the goal in the robot frame or leave frame out, or bind \
             transforms"
        )
    );
    harness.shutdown().await
}
