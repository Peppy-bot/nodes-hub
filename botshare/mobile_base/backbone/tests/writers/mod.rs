//! The writers of drive_link: who may drive the base, what is left of a turn
//! once it ended, and what outlives it.

use peppygen::{Error, WriteAccess};

use super::*;
use helpers::Writer;

/// The speed the writers of these tests ask for (m/s), which the base reaches
/// in four steps and slows down from in two.
const SPEED: f64 = 0.2;
const REACHED_AFTER_S: f64 = 0.2;
const SLOWING: [f64; 2] = [SPEED - SLOW_DOWN, 0.0];

/// Who holds the base, by the refusal that `writer` gets.
async fn holder_named_to(writer: &mut Writer) -> String {
    match writer.acquire().await {
        Err(Error::WriteAccessHeld { holder, .. }) => holder.instance.instance_id,
        other => panic!("the base has a writer: {other:?}"),
    }
}

/// `writer` takes its turn and drives the base up to [`SPEED`] with the first
/// setpoint of the turn.
async fn drive_with(rig: &mut Rig, mut writer: Writer) {
    writer.acquire().await.expect("the base has no writer");
    rig.writer = Some(writer);
    rig.write_until_it_drives([SPEED, 0.0, 0.0], 0.0).await;
    assert_speeds(rig, &[(REACHED_AFTER_S, SPEED)]).await;
}

/// The writer of `rig`, which gives its turn back with no setpoint of rest.
async fn released(rig: &mut Rig) -> Writer {
    let mut writer = rig.writer.take().expect("a writer has its turn");
    writer.release().await;
    writer
}

async fn assert_the_base_slows_to_rest(rig: &mut Rig) {
    for speed in SLOWING {
        rig.step().await;
        let setpoint = rig.wheel_setpoint_at(rig.now_ns).await;
        assert_close(forward_speed(&setpoint), speed, "the slowing base");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drive_states_and_goals_need_no_writer() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    assert_eq!(rig.harness.devices.drive_link.writer(), None);
    assert_eq!(follow_state(&mut rig).await, "following");
    let goal = rig.send_drive(&drive_goal(0.1, 1.0)).await;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.step().await;
    assert_eq!(follow_state(&mut rig).await, "follower_goal");
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_writers_drive_the_base_in_turns() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let mut driving = rig.link_writer("headset_inst").await;
    let mut waiting = rig.link_writer("tablet_inst").await;
    for turn in 1..=4 {
        let holder = driving.mock.identity().instance.instance_id.clone();
        drive_with(&mut rig, driving).await;
        assert_eq!(
            holder_named_to(&mut waiting).await,
            holder,
            "turn {turn}: the refusal names the writer"
        );
        driving = waiting;
        waiting = released(&mut rig).await;
        assert_the_base_slows_to_rest(&mut rig).await;
    }
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_goal_is_taken_at_once_after_the_turn_of_a_streaming_writer() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let writer = rig.link_writer("headset_inst").await;
    drive_with(&mut rig, writer).await;
    released(&mut rig).await;
    let goal = rig.send_drive(&drive_goal(0.1, 1.0)).await;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_setpoint_of_an_ended_turn_drives_nothing() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let first = rig.link_writer("headset_inst").await;
    let second = rig.link_writer("tablet_inst").await;
    drive_with(&mut rig, first).await;
    rig.harness.devices.drive_link.free().await;
    let freed = rig.writer.take().expect("the writer that lost its turn");
    let late = rig.setpoint([2.0 * SPEED, 0.0, 0.0], 0.0, 0).await;
    freed.publish(&late).await;
    assert_the_base_slows_to_rest(&mut rig).await;

    drive_with(&mut rig, second).await;
    for step in 1..=3 {
        let late = rig.setpoint([0.0, 0.0, 0.0], 0.0, 0).await;
        freed.publish(&late).await;
        rig.step().await;
        let setpoint = rig.wheel_setpoint_at(rig.now_ns).await;
        assert_close(
            forward_speed(&setpoint),
            SPEED,
            &format!("the speed {step} steps after a late setpoint"),
        );
    }
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_writer_that_crashed_leaves_the_base_to_the_next_one() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let first = rig.link_writer("headset_inst").await;
    let second = rig.link_writer("tablet_inst").await;
    drive_with(&mut rig, first).await;
    rig.writer.take().expect("the driving writer").mock.crash();
    drive_with(&mut rig, second).await;
    rig.shutdown().await;
}

// The hold of a robot stop lasts until more than 0.5 s pass with no setpoint,
// whoever sends them: a new writer that streams at once waits as the one
// before it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_robot_stop_holds_the_base_across_a_change_of_writer() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let first = rig.link_writer("headset_inst").await;
    let mut second = rig.link_writer("tablet_inst").await;
    drive_with(&mut rig, first).await;
    assert_eq!(rig.stop(Some("operator")).await, ["base"]);
    released(&mut rig).await;
    second.acquire().await.expect("the base has no writer");
    rig.writer = Some(second);
    assert_the_base_slows_to_rest(&mut rig).await;

    let held_setpoint = rig.now_ns;
    rig.write([SPEED, 0.0, 0.0], 0.0).await;
    rig.until_the_writer_stream_refuses_a_goal().await;
    while rig.now_ns < held_setpoint + drive_link::WINDOW_NS {
        rig.step().await;
        assert_eq!(follow_state(&mut rig).await, "robot_stop");
    }
    rig.step().await;
    assert_eq!(follow_state(&mut rig).await, "following");
    rig.write_until_it_drives([SPEED, 0.0, 0.0], 0.0).await;
    assert_speeds(&mut rig, &[(REACHED_AFTER_S, SPEED)]).await;
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_halt_holds_the_base_across_a_change_of_writer() {
    let mut rig = Rig::start([0.0, 0.0]).await;
    let first = rig.link_writer("headset_inst").await;
    let mut second = rig.link_writer("tablet_inst").await;
    drive_with(&mut rig, first).await;
    halt_before_next_step(&rig).await;
    released(&mut rig).await;
    second
        .acquire()
        .await
        .expect("a halt takes no write access away");
    rig.writer = Some(second);
    assert_the_base_slows_to_rest(&mut rig).await;
    for _ in 0..4 {
        rig.write([SPEED, 0.0, 0.0], 0.0).await;
        rig.step().await;
        assert_eq!(follow_state(&mut rig).await, "fleet_hold");
    }

    rig.fleet.clear_halt();
    rig.until_a_goal_is_refused(drive_base::FailureKind::LeaderStreaming)
        .await;
    rig.step().await;
    assert_eq!(follow_state(&mut rig).await, "following");
    for _ in 0..4 {
        rig.write([SPEED, 0.0, 0.0], 0.0).await;
        rig.step().await;
    }
    let resumed = rig.next_wheel_setpoint().await;
    assert_close(
        forward_speed(&resumed),
        SPEED_UP,
        "the first speed after the clear",
    );
    rig.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn writers_that_take_turns_exclude_one_that_holds_the_base_while_linked() {
    let rig = Rig::start([0.0, 0.0]).await;
    let drive_link = &rig.harness.devices.drive_link;
    let on_demand = rig.link_writer("headset_inst").await;
    let refused = drive_link
        .writer_as("navigator_inst", WriteAccess::WhileLinked)
        .await
        .expect_err("a controller that takes turns is linked");
    assert!(refused.to_string().contains("headset_inst"), "{refused}");

    on_demand.mock.stop().await.expect("the controller ends");
    drive_link
        .writer_as("navigator_inst", WriteAccess::WhileLinked)
        .await
        .expect("no other controller is linked");
    let refused = drive_link
        .writer_as("tablet_inst", WriteAccess::OnDemand)
        .await
        .expect_err("the navigator holds the base while linked");
    assert!(refused.to_string().contains("navigator_inst"), "{refused}");
    rig.shutdown().await;
}
