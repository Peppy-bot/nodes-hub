//! The node boots with one surface, a scripted fleet and one robot, alpha
//! (`common`).
//!
//! The node publishes alpha among the robots it drives, with the left hand,
//! and the reason it cannot drive alpha while another client leases it, then
//! none once the lease is free. A left-hand target of alpha takes alpha's
//! lease and stops its moves before the pose reaches alpha's arm pair with
//! no frame and no timestamp and the opening reaches its gripper pair; once
//! the targets stop, the arm's measured pose streams for the release burst,
//! then nothing, and the lease goes back. A stop that fails sends nothing,
//! and the robot's reason says why until the hand falls silent; the hand's
//! next stream takes alpha again. A halt, the close of the open lease the
//! hand drives under, and a lease end the daemon does not confirm each let
//! go of the hand: its burst, then nothing until its next stream, and no
//! release.
//!
//! Each test orders its waits on what the node sends: a release burst ends
//! before the next stream's first setpoint, which the test waits for. The
//! surface streams every 10 ms, and a stream holds while its targets reach
//! the node within 0.1 s of each other.

mod common;

use common::{
    ALPHA, ELSEWHERE, LEASE_NAME, Rig, TAKE_THE_LEFT_HAND_OUT, TARGET_AT, UPRIGHT,
    assert_burst_after, directors_lease, next_pose, offered_with, positions_until, start,
    stream_measured, stream_targets, take_of_alpha,
};
use peppylib::testing::HarnessClock;
use tokio::time::timeout;

/// Why the hands cannot drive alpha while the director holds its lease.
const LEASED_BY_DIRECTOR: &str =
    "leased by director_inst (run 7) until director_inst releases it or opens it for a take-over";

/// Asserts that `calls` alternate between a take and a release of alpha,
/// from a take.
fn assert_takes_alternate_with_releases(calls: &[String]) {
    let release = format!("release {ALPHA}");
    for (index, call) in calls.iter().enumerate() {
        let expected = match index % 2 {
            0 => take_of_alpha(),
            _ => release.clone(),
        };
        assert_eq!(*call, expected, "{calls:?}");
    }
}

/// Asserts that every stop so far gave the reason that names the hands, and
/// that one did.
fn assert_stopped_for_the_hands(reasons: &[String]) {
    assert!(
        !reasons.is_empty() && reasons.iter().all(|reason| reason == LEASE_NAME),
        "{reasons:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_left_hand_takes_alpha_stops_it_leads_it_and_releases_it_after_the_burst()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        mut gripper,
        fleet,
        stops,
        ..
    } = start(HarnessClock::Wall, 0, vec![directors_lease(false)]).await?;
    offered_with(&mut harness, Some(LEASED_BY_DIRECTOR)).await?;
    fleet.change(|state| state.leases.clear());
    let robots = offered_with(&mut harness, None).await?;
    let offered: Vec<(&str, Vec<&str>)> = robots
        .robots
        .iter()
        .map(|robot| {
            let hands = robot.hands.iter().map(String::as_str).collect();
            (robot.name.as_str(), hands)
        })
        .collect();
    assert_eq!(offered, [(ALPHA, vec!["left"])]);

    let _measuring = stream_measured(arm.pose_states);
    let streaming = stream_targets(surface.clone(), TARGET_AT);
    let first = next_pose(&mut arm.pose_setpoints).await?;
    let calls = fleet.calls();
    assert_eq!(
        calls.last(),
        Some(&take_of_alpha()),
        "the lease is taken before the first setpoint"
    );
    assert_stopped_for_the_hands(&stops.reasons());
    assert_eq!((first.position, first.orientation), (TARGET_AT, UPRIGHT));
    assert_eq!((first.frame, first.timestamp), (None, None));
    let opening = timeout(common::BUDGET, gripper.gripper_setpoints.next())
        .await
        .expect("the opening reaches alpha's gripper")?
        .expect("the gripper's subscription is open");
    assert_eq!((opening.opening, opening.max_effort), (0.0, 0.0));

    streaming.send(()).expect("the surface streams");
    timeout(
        common::BUDGET,
        fleet.watch().wait_for(|state| state.leases.is_empty()),
    )
    .await
    .expect("the lease goes back once the burst ran out")
    .expect("the fleet runs");
    let _streaming_again = stream_targets(surface, ELSEWHERE);
    let positions = positions_until(&mut arm.pose_setpoints, ELSEWHERE).await?;
    assert_burst_after(
        &[&[first.position], positions.as_slice()].concat(),
        TARGET_AT,
    );
    let calls = fleet.calls();
    assert!(calls.len() >= 3, "{calls:?}");
    assert_takes_alternate_with_releases(&calls);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_stop_sends_nothing_and_says_why_until_the_hand_falls_silent_then_it_takes_again()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        fleet,
        stops,
        ..
    } = start(HarnessClock::Wall, 1, Vec::new()).await?;
    offered_with(&mut harness, None).await?;

    let refused_stream = stream_targets(surface.clone(), TARGET_AT);
    let refused = format!("stop failed: the arm is busy; {TAKE_THE_LEFT_HAND_OUT}");
    offered_with(&mut harness, Some(&refused)).await?;
    refused_stream.send(()).expect("the surface streams");
    offered_with(&mut harness, None).await?;

    let _streaming = stream_targets(surface, ELSEWHERE);
    let pose = next_pose(&mut arm.pose_setpoints).await?;
    assert_eq!(
        pose.position, ELSEWHERE,
        "nothing of the refused stream went out before it"
    );
    assert_eq!(
        fleet.calls(),
        [take_of_alpha(), format!("release {ALPHA}"), take_of_alpha()]
    );
    assert_eq!(stops.reasons(), [LEASE_NAME, LEASE_NAME]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_halt_lets_go_of_the_hand_and_after_its_clear_the_hand_drives_from_its_next_stream()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        fleet,
        ..
    } = start(HarnessClock::Wall, 0, Vec::new()).await?;
    offered_with(&mut harness, None).await?;
    let _measuring = stream_measured(arm.pose_states);
    let streaming = stream_targets(surface.clone(), TARGET_AT);
    let first = next_pose(&mut arm.pose_setpoints).await?;

    let before_the_halt = fleet.calls().len();
    fleet.halt("mcp_inst");
    let halted = "the stack is halted by mcp_inst until peppy fleet clear-halt";
    offered_with(&mut harness, Some(halted)).await?;
    fleet.clear_halt();
    offered_with(&mut harness, Some(TAKE_THE_LEFT_HAND_OUT)).await?;
    streaming.send(()).expect("the surface streams");
    offered_with(&mut harness, None).await?;

    let _streaming_again = stream_targets(surface, ELSEWHERE);
    let positions = positions_until(&mut arm.pose_setpoints, ELSEWHERE).await?;
    assert_burst_after(
        &[&[first.position], positions.as_slice()].concat(),
        TARGET_AT,
    );
    let takes_and_releases: Vec<String> = fleet.calls()[before_the_halt..]
        .iter()
        .filter(|call| !call.starts_with("check_move"))
        .cloned()
        .collect();
    assert_eq!(
        takes_and_releases,
        [take_of_alpha()],
        "the halt ended the lease, and the next stream takes it"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn under_an_open_lease_the_hand_checks_the_move_stops_alpha_and_lets_go_with_no_release_when_it_closes()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        fleet,
        stops,
        ..
    } = start(HarnessClock::Wall, 0, vec![directors_lease(true)]).await?;
    offered_with(&mut harness, None).await?;
    let _measuring = stream_measured(arm.pose_states);
    let streaming = stream_targets(surface.clone(), TARGET_AT);
    let first = next_pose(&mut arm.pose_setpoints).await?;
    let check = format!("check_move {ALPHA}");
    let calls = fleet.calls();
    assert!(
        !calls.is_empty() && calls.iter().all(|call| *call == check),
        "the move is checked before the first setpoint, and no lease taken: {calls:?}"
    );
    assert_stopped_for_the_hands(&stops.reasons());

    fleet.change(|state| state.leases[0].open = false);
    offered_with(&mut harness, Some(LEASED_BY_DIRECTOR)).await?;
    streaming.send(()).expect("the surface streams");
    fleet.change(|state| state.leases[0].open = true);
    offered_with(&mut harness, None).await?;

    let _streaming_again = stream_targets(surface, ELSEWHERE);
    let positions = positions_until(&mut arm.pose_setpoints, ELSEWHERE).await?;
    assert_burst_after(
        &[&[first.position], positions.as_slice()].concat(),
        TARGET_AT,
    );
    let calls = fleet.calls();
    assert!(
        calls.len() >= 2 && calls.iter().all(|call| *call == check),
        "the next stream checks the move again, and nothing is released: {calls:?}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lease_end_the_daemon_does_not_confirm_lets_go_of_the_hand_with_no_release()
-> peppygen::Result<()> {
    let Rig {
        mut harness,
        surface,
        mut arm,
        fleet,
        ..
    } = start(HarnessClock::Wall, 0, Vec::new()).await?;
    offered_with(&mut harness, None).await?;
    let _measuring = stream_measured(arm.pose_states);
    let streaming = stream_targets(surface.clone(), TARGET_AT);
    let first = next_pose(&mut arm.pose_setpoints).await?;

    let before_the_end = fleet.calls().len();
    fleet.end_lease_of_the_hands(ALPHA, "a stack reset");
    let ended = format!("a stack reset; {TAKE_THE_LEFT_HAND_OUT}");
    offered_with(&mut harness, Some(&ended)).await?;
    streaming.send(()).expect("the surface streams");
    offered_with(&mut harness, None).await?;

    let _streaming_again = stream_targets(surface, ELSEWHERE);
    let positions = positions_until(&mut arm.pose_setpoints, ELSEWHERE).await?;
    assert_burst_after(
        &[&[first.position], positions.as_slice()].concat(),
        TARGET_AT,
    );
    assert_eq!(
        fleet.calls()[before_the_end..],
        [format!("check_move {ALPHA}"), take_of_alpha()],
        "the daemon is asked, nothing is released, and the next stream takes anew"
    );
    Ok(())
}
