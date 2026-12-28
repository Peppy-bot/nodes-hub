use super::*;

use peppylib::testing::MockTurns;

use crate::test_rig::{active_turn, clear_gate};

/// `ms` milliseconds on the node's clock, in nanoseconds.
fn ms(ms: i64) -> i64 {
    ms * 1_000_000
}

/// A setpoint that arrived at `at_ns`, of a writer whose turn goes on.
fn at(at_ns: i64) -> Arrival {
    Arrival {
        at_ns,
        turn: active_turn(),
    }
}

/// A follower whose wheels report from `ms(0)` on, under `gate`.
fn reporting_under(gate: HaltGate) -> Follower {
    let mut follower = Follower::new(gate);
    follower.silence_ends();
    follower
}

/// A follower whose wheels report from `ms(0)` on, in a stack that is not
/// halted.
fn reporting() -> Follower {
    reporting_under(clear_gate())
}

#[test]
fn the_silence_holds_the_base_before_the_wheels_report() {
    let mut follower = Follower::new(clear_gate());
    assert!(
        !follower.setpoint(at(ms(0)), false),
        "dropped before the wheels report"
    );
    assert_eq!(follower.state(ms(0), false), FollowState::BaseSilence);
    assert!(
        follower.streams_at(ms(0)),
        "a dropped setpoint still streams"
    );
}

#[test]
fn the_stream_lasts_until_more_than_half_a_second_passes_with_no_setpoint() {
    let mut follower = reporting();
    assert!(follower.setpoint(at(ms(100)), false));
    assert!(follower.streams_at(ms(600)), "0.5 s exactly still streams");
    assert!(!follower.streams_at(ms(601)));
}

#[test]
fn a_robot_stop_holds_until_more_than_half_a_second_passes_from_it_with_no_setpoint() {
    let mut follower = reporting();
    follower.setpoint(at(ms(0)), false);
    assert!(follower.stop(ms(100)), "the writer streamed at the stop");
    assert!(
        !follower.setpoint(at(ms(400)), false),
        "dropped during the hold"
    );
    assert_eq!(follower.state(ms(900), false), FollowState::RobotStop);
    assert_eq!(
        follower.state(ms(901), false),
        FollowState::Following,
        "0.5 s passed after the last setpoint, from the stop on"
    );
    assert!(
        follower.setpoint(at(ms(950)), false),
        "the hold ended for good"
    );
}

#[test]
fn a_robot_stop_with_no_stream_holds_for_half_a_second_from_the_stop() {
    let mut follower = reporting();
    assert!(!follower.stop(ms(100)), "the writer did not stream");
    assert!(
        !follower.setpoint(at(ms(600)), false),
        "within 0.5 s of the stop"
    );
    assert!(
        !follower.setpoint(at(ms(1_000)), false),
        "the setpoint renewed the hold"
    );
    assert!(follower.setpoint(at(ms(1_501)), false));
}

#[test]
fn a_silence_that_starts_while_the_writer_streams_holds_on_until_the_stream_ends() {
    let mut follower = reporting();
    follower.setpoint(at(ms(0)), false);
    follower.silence_starts(ms(200));
    assert!(!follower.setpoint(at(ms(400)), false));
    follower.silence_ends();
    assert!(
        !follower.setpoint(at(ms(800)), false),
        "the stream that was live at the silence goes on"
    );
    assert_eq!(follower.state(ms(1_300), false), FollowState::BaseSilence);
    assert_eq!(follower.state(ms(1_301), false), FollowState::Following);
}

#[test]
fn a_silence_that_starts_with_no_stream_holds_the_base_only_while_it_lasts() {
    let mut follower = reporting();
    follower.silence_starts(ms(200));
    assert!(!follower.setpoint(at(ms(300)), false));
    follower.silence_ends();
    assert!(follower.setpoint(at(ms(450)), false));
}

#[test]
fn the_holds_are_told_in_order_fleet_hold_base_silence_robot_stop_follower_goal() {
    let gate = clear_gate();
    let mut follower = reporting_under(gate.clone());
    assert_eq!(follower.state(ms(0), true), FollowState::FollowerGoal);
    assert!(!follower.setpoint(at(ms(0)), true), "a goal holds the base");
    follower.stop(ms(10));
    assert_eq!(follower.state(ms(20), true), FollowState::RobotStop);
    follower.silence_starts(ms(30));
    assert_eq!(follower.state(ms(40), true), FollowState::BaseSilence);
    let _ = gate.follow(control_core::halt::FeedEvent::Lost);
    assert_eq!(follower.state(ms(50), true), FollowState::FleetHold);
    assert_eq!(FollowState::FollowerGoal.as_str(), "follower_goal");
    assert_eq!(FollowState::BaseSilence.as_str(), "base_silence");
    assert_eq!(FollowState::FleetHold.as_str(), "fleet_hold");
}

// After the clock went back, the stream and the robot stop's hold last on
// from the new time, as if the setpoint and the stop came then.
#[test]
fn a_clock_that_went_back_keeps_the_stream_and_the_robot_stop_from_its_time() {
    let mut follower = reporting();
    follower.setpoint(at(ms(1_000)), false);
    follower.stop(ms(1_000));
    follower.clock_went_back(ms(1_000), ms(100));
    assert!(
        follower.streams_at(ms(600)),
        "the stream lasts 0.5 s from 100 ms"
    );
    assert!(!follower.streams_at(ms(601)));
    assert_eq!(follower.state(ms(600), false), FollowState::RobotStop);
    assert!(
        follower.setpoint(at(ms(1_101)), false),
        "the stop held until 600 ms"
    );
}

// The fleet hold drops each setpoint while the halt gate holds the base, each
// counting for the stream, and ends with the gate's hold: the next setpoint
// is followed at once, with no pause, though the stream never stopped.
#[test]
fn the_fleet_hold_drops_setpoints_while_it_holds_and_ends_with_no_pause() {
    use control_core::halt::{FeedEvent, HaltReading};
    let gate = clear_gate();
    let mut follower = reporting_under(gate.clone());
    assert!(follower.setpoint(at(ms(0)), false));
    let halted = |revision, halted_by: Option<&str>| {
        FeedEvent::Change(HaltReading {
            revision,
            halted_by: halted_by.map(str::to_string),
        })
    };
    let _ = gate.follow(halted(2, Some("mcp_inst")));
    for after in [50, 100, 150] {
        assert!(
            !follower.setpoint(at(ms(after)), false),
            "dropped at {after} ms"
        );
        assert_eq!(follower.state(ms(after), false), FollowState::FleetHold);
    }
    assert!(follower.streams_at(ms(650)), "the dropped setpoints stream");
    let _ = gate.follow(halted(3, None));
    assert_eq!(follower.state(ms(200), false), FollowState::Following);
    assert!(
        follower.setpoint(at(ms(200)), false),
        "the first setpoint after the hold"
    );
}

#[test]
fn a_report_cannot_release_a_setpoint_that_arrived_on_the_pause_boundary() {
    let mut stopped = reporting();
    stopped.stop(ms(0));
    let mut silent = reporting();
    silent.setpoint(at(ms(0)), false);
    silent.silence_starts(ms(50));
    silent.silence_ends();

    for (follower, hold) in [
        (stopped, FollowState::RobotStop),
        (silent, FollowState::BaseSilence),
    ] {
        assert_eq!(follower.state(ms(550), false), FollowState::Following);
        assert!(
            follower.clone().setpoint(at(ms(500) + 1), false),
            "{hold:?}"
        );
        for arrival in [ms(500) - 1, ms(500)] {
            let mut pending = follower.clone();
            assert!(!pending.setpoint(at(arrival), false), "{hold:?}");
            assert_eq!(pending.state(arrival + ms(500), false), hold);
            assert!(pending.setpoint(at(arrival + ms(500) + 1), false));
        }
    }
}

#[test]
fn a_clock_rewind_keeps_an_expired_stop_clear() {
    let mut follower = reporting();
    follower.stop(ms(0));
    assert_eq!(follower.state(ms(550), false), FollowState::Following);
    follower.clock_went_back(ms(550), ms(100));
    assert!(follower.setpoint(at(ms(100)), false));
}

// The writer streams no more once its turn ends, and each hold lasts on: the
// setpoints of the next writer renew it, and only a pause ends it.
#[tokio::test]
async fn the_end_of_a_turn_ends_the_stream_and_no_hold() {
    let turns = MockTurns::default();
    let mut stopped = reporting();
    let first = turns.start("first").await;
    stopped.setpoint(
        Arrival {
            at_ns: ms(0),
            turn: first.clone(),
        },
        false,
    );
    let mut silent = stopped.clone();
    assert!(stopped.stop(ms(100)));
    silent.silence_starts(ms(100));
    silent.silence_ends();

    let second = turns.start("second").await;
    let next = |at_ns| Arrival {
        at_ns,
        turn: second.clone(),
    };
    for (mut follower, hold) in [
        (stopped, FollowState::RobotStop),
        (silent, FollowState::BaseSilence),
    ] {
        assert!(!follower.streams_at(ms(200)), "{hold:?}");
        assert_eq!(follower.state(ms(200), false), hold);
        assert!(!follower.setpoint(next(ms(300)), false), "{hold:?}");
        assert!(follower.streams_at(ms(400)));
        assert_eq!(follower.state(ms(800), false), hold);
        assert!(follower.setpoint(next(ms(801)), false), "{hold:?}");
    }
}

#[tokio::test]
async fn a_robot_stop_and_a_silence_after_the_end_of_a_turn_find_no_stream() {
    let turns = MockTurns::default();
    let mut follower = reporting();
    follower.setpoint(
        Arrival {
            at_ns: ms(0),
            turn: turns.start("first").await,
        },
        false,
    );
    turns.end().await;
    follower.silence_starts(ms(100));
    follower.silence_ends();
    assert_eq!(follower.state(ms(100), false), FollowState::Following);
    assert!(!follower.stop(ms(100)));
}
