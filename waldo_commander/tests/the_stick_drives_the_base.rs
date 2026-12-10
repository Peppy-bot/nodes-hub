//! The stick on the harness's simulated node clock (`common`): alpha's base
//! pairs into the base slot and sends drive_states when a test says, the
//! drive surface sends alpha's targets, and the clock moves only when a test
//! ticks it, a step of the stream at a time. Each test waits for what the
//! node sends, so the node's polls of the clock never decide what it sees.

mod common;

use std::time::{Duration, SystemTime};

use common::{
    ALPHA, BUDGET, LEASE_NAME, Rig, TARGET_AT, directors_lease, next_pose, start, stream_targets,
};
use peppygen::fixtures::emitted_topics::robots::robots::MessageRobotsItemBase as OfferedBase;
use peppygen::fixtures::harness::Harness;
use peppygen::mock::deps::drive_targets::targets::Message as DriveTarget;
use peppygen::mock::pairings::base::drive_setpoints::Message as DriveSetpoint;
use peppygen::paired_topics::base::drive_states::{
    Message as DriveStates, MessageAngularLimits, MessageLinearLimits, MessagePose, MessageTwist,
};
use peppylib::testing::HarnessClock;
use tokio::time::timeout;

/// The time of the clock's first tick, in ns since the Unix epoch.
const FIRST_TICK_NS: u64 = 1_000_000_000_000;
/// One step of the stream, 0.05 s, in ns.
const STEP_NS: u64 = 50_000_000;
/// The velocity a full forward deflection asks of alpha's base: the most
/// positive of its range along x.
const FULL_FORWARD: [f64; 3] = [0.5, 0.0, 0.0];
/// What the stick asks of the operator after a refusal or a let-go, which
/// ends alpha's reason until a press on the new count.
const PRESS_AGAIN: &str = "press a control again to drive the base";
/// The zeros of the release burst: 0.25 s of them at a step's spacing, the
/// first at the rest.
const BURST_ZEROS: usize = 6;

/// The stick's side of the rig: the clock's time, the follow_state alpha's
/// base reports, and the deflection the surface holds on its count.
struct Drive {
    rig: Rig,
    now_ns: u64,
    follow: &'static str,
}

impl Drive {
    /// The rig on the simulated clock, the fleet holding `leases`, once the
    /// node offers alpha's base with a reason such that `settled` holds: it
    /// read the clock's first tick and the fleet listing, and reads what the
    /// base and the surface send from then on. Gives the base offered.
    async fn start(
        leases: Vec<common::Lease>,
        settled: impl Fn(Option<&str>) -> bool,
    ) -> peppygen::Result<(Drive, OfferedBase)> {
        let mut rig = start(HarnessClock::Consumer, 0, leases).await?;
        rig.harness.clock.tick(FIRST_TICK_NS).await?;
        let (offered, _) = offered_until(&mut rig.harness, |_, reason| settled(reason)).await?;
        let drive = Drive {
            rig,
            now_ns: FIRST_TICK_NS,
            follow: "following",
        };
        Ok((drive, offered))
    }

    /// Alpha's base reports, a differential base's limits, `follow`.
    async fn report(&self) -> peppygen::Result<()> {
        self.rig
            .base
            .drive_states
            .publish(&states(self.follow))
            .await
    }

    /// The surface sends alpha's target on `count` at `x` forward.
    async fn press(&self, count: u64, x: f64) -> peppygen::Result<()> {
        let target = DriveTarget {
            robot: ALPHA.into(),
            count,
            x,
            y: 0.0,
            turn: 0.0,
        };
        self.rig.drive_surface.targets.publish(&target).await
    }

    /// One step of the stream: alpha's base reports, the surface sends the
    /// target on `count` at `x` forward, and the clock moves 0.05 s on.
    async fn step(&mut self, count: u64, x: f64) -> peppygen::Result<()> {
        self.report().await?;
        self.press(count, x).await?;
        self.now_ns += STEP_NS;
        self.rig.harness.clock.tick(self.now_ns).await
    }

    /// The next setpoint alpha's base gets.
    async fn next_setpoint(&mut self) -> peppygen::Result<DriveSetpoint> {
        let next = timeout(BUDGET, self.rig.base.drive_setpoints.next())
            .await
            .expect("a setpoint reaches alpha's base")?;
        Ok(next.expect("the base's subscription is open"))
    }
}

/// A drive_states of a standing differential base that says `follow`.
fn states(follow: &str) -> DriveStates {
    let stamp = SystemTime::UNIX_EPOCH + Duration::from_nanos(FIRST_TICK_NS);
    DriveStates {
        timestamp: stamp,
        odometry_start_timestamp: stamp,
        frame: "odom".into(),
        child_frame: "base_footprint".into(),
        pose: MessagePose {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
        twist: MessageTwist {
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        },
        mode: "standing".into(),
        parts_within_footprint: true,
        linear_limits: MessageLinearLimits {
            min_velocity: [-0.2, 0.0],
            max_velocity: [0.5, 0.0],
            max_acceleration: [1.0, 0.0],
            max_deceleration: [1.0, 0.0],
            deadband: [0.0, 0.0],
            rest_velocity: [0.01, 0.0],
        },
        angular_limits: MessageAngularLimits {
            min_rate: -0.8,
            max_rate: 1.0,
            max_acceleration: 1.0,
            max_deceleration: 1.0,
            deadband: 0.0,
            rest_rate: 0.01,
        },
        follow_state: follow.into(),
    }
}

/// Alpha's entry of the robots the node publishes, read until one gives
/// alpha's base and reason such that `wanted` holds: the base and the
/// reason.
async fn offered_until(
    harness: &mut Harness,
    wanted: impl Fn(&OfferedBase, Option<&str>) -> bool,
) -> peppygen::Result<(OfferedBase, Option<String>)> {
    timeout(BUDGET, async {
        loop {
            let robots = harness
                .emitted
                .robots_robots
                .next()
                .await?
                .expect("the robots subscription is open");
            let found = robots.robots.into_iter().find_map(|robot| {
                let base = robot.base.filter(|_| robot.name == ALPHA)?;
                wanted(&base, robot.reason.as_deref()).then_some((base, robot.reason))
            });
            if let Some(found) = found {
                return peppygen::Result::Ok(found);
            }
        }
    })
    .await
    .expect("the node offers alpha's base as the test waits for")
}

/// Whether the node holds alpha's lease, as the fleet keeps it.
async fn until_the_node_holds_alpha(rig: &Rig, holds: bool) {
    let node = rig.harness.instance_id().to_owned();
    let mut watched = rig.fleet.watch();
    timeout(
        BUDGET,
        watched.wait_for(|state| {
            state
                .leases
                .iter()
                .any(|lease| lease.robot == ALPHA && lease.holder == node)
                == holds
        }),
    )
    .await
    .expect("the fleet's lease of alpha is as the test waits for")
    .expect("the fleet runs");
}

/// The takes of alpha the node asked of the fleet so far.
fn takes(rig: &Rig) -> usize {
    rig.fleet
        .calls()
        .iter()
        .filter(|call| call.starts_with(&format!("take {ALPHA}")))
        .count()
}

/// AC2: robots gives the base not_reporting before its first drive_states,
/// unreadable with the reason for a range that does not hold 0, then its
/// axes, mode and follow_state; a deflection on a base that reports
/// follower_goal takes the lease and stops the goal through robot_stop, and
/// streams once the base follows: the limit of its axis, a setpoint each
/// 0.05 s; a rest gives the release burst, and the lease is released once
/// it ran out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_deflection_takes_the_lease_stops_the_goal_streams_the_limit_and_rests_with_the_burst()
-> peppygen::Result<()> {
    let (mut drive, fresh) = Drive::start(Vec::new(), |reason| reason.is_none()).await?;
    assert_eq!(
        (fresh.state.as_str(), fresh.axes.len(), fresh.mode),
        ("not_reporting", 0, None)
    );

    let mut unreadable = states("following");
    unreadable.angular_limits.max_rate = f64::NAN;
    drive.rig.base.drive_states.publish(&unreadable).await?;
    let (dropped, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "unreadable").await?;
    let why = dropped.reason.expect("an unreadable base gives the reason");
    assert!(
        why.starts_with("angular_limits runs from -0.8 to NaN"),
        "{why}"
    );

    drive.follow = "follower_goal";
    drive.report().await?;
    let (held, _) = offered_until(&mut drive.rig.harness, |base, _| {
        base.state == "follower_goal"
    })
    .await?;
    assert_eq!(held.axes, ["x", "turn"]);
    assert_eq!(held.mode.as_deref(), Some("standing"));
    assert_eq!(held.reason, None);

    drive.press(held.count, 1.0).await?;
    until_the_node_holds_alpha(&drive.rig, true).await;
    drive.follow = "following";
    drive.report().await?;
    let first = drive.next_setpoint().await?;
    assert_eq!(
        drive.rig.stops.reasons(),
        [LEASE_NAME],
        "the take stopped the goal before the stream"
    );
    assert_eq!(
        (first.frame, first.timestamp),
        (None, None),
        "in the robot frame at the latest time"
    );
    assert_eq!(first.linear_velocity, FULL_FORWARD);
    assert_eq!(first.angular_velocity, [0.0; 3]);
    for _ in 0..3 {
        drive.step(held.count, 1.0).await?;
        assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    }

    drive.press(held.count, 0.0).await?;
    let mut zeros = vec![drive.next_setpoint().await?.linear_velocity];
    while zeros.len() < BURST_ZEROS {
        drive.step(held.count, 0.0).await?;
        zeros.push(drive.next_setpoint().await?.linear_velocity);
    }
    assert_eq!(zeros, vec![[0.0; 3]; BURST_ZEROS]);
    until_the_node_holds_alpha(&drive.rig, false).await;
    assert_eq!(
        drive.rig.fleet.calls().last().map(String::as_str),
        Some("release alpha")
    );
    Ok(())
}

/// AC2: a take that another client's lease refuses changes the count, and
/// robots names that client in alpha's reason; once that lease ends, a
/// press on the new count takes alpha and drives it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_that_another_lease_refuses_changes_the_count() -> peppygen::Result<()> {
    let (mut drive, _) = Drive::start(vec![directors_lease(false)], |reason| {
        reason.is_some_and(|why| why.contains("director_inst"))
    })
    .await?;
    drive.report().await?;
    let (leased, reason) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    drive.press(leased.count, 1.0).await?;
    let (refused, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.count != leased.count).await?;
    assert_eq!(refused.count, leased.count.wrapping_add(1));
    assert_eq!(takes(&drive.rig), 1, "the refused take");
    assert!(reason.is_some_and(|why| why.contains("director_inst")));

    // Once the lease ends, alpha's reason is the stick's: the refusal's
    // cause, with what to do, until a press on the new count.
    drive.rig.fleet.change(|state| state.leases.clear());
    let (_, kept) = offered_until(&mut drive.rig.harness, |_, reason| {
        reason.is_some_and(|why| why.ends_with(PRESS_AGAIN))
    })
    .await?;
    let kept = kept.expect("the stick keeps the refusal's cause");
    assert!(kept.contains("director_inst"), "{kept}");
    drive.step(refused.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    assert_eq!(takes(&drive.rig), 2);
    offered_until(&mut drive.rig.harness, |_, reason| reason.is_none()).await?;
    Ok(())
}

/// AC2: a halt lets go of alpha and changes the count: the base it streamed
/// to gets the burst and no velocity after it, and robots gives the halt in
/// alpha's reason; a press on the new count during the halt takes nothing
/// and changes the count again; after the halt, a press on the newest count
/// takes alpha again.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_halt_changes_the_count_and_bursts_the_base() -> peppygen::Result<()> {
    let (mut drive, _) = Drive::start(Vec::new(), |reason| reason.is_none()).await?;
    drive.report().await?;
    let (following, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);

    drive.rig.fleet.halt("operator_inst");
    let (halted, reason) = offered_until(&mut drive.rig.harness, |base, _| {
        base.count != following.count
    })
    .await?;
    assert_eq!(halted.count, following.count.wrapping_add(1));
    let reason = reason.expect("a halt gives alpha a reason");
    assert!(reason.contains("halted by operator_inst"), "{reason}");
    // The clock stood still since the one setpoint of the press, so the
    // next setpoint is the first zero of the burst, sent at the let-go.
    assert_eq!(drive.next_setpoint().await?.linear_velocity, [0.0; 3]);

    let takes_before = takes(&drive.rig);
    drive.press(halted.count, 1.0).await?;
    let (refused, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.count != halted.count).await?;
    assert_eq!(refused.count, halted.count.wrapping_add(1));
    assert_eq!(takes(&drive.rig), takes_before, "the halt refuses at once");
    for _ in 1..BURST_ZEROS {
        drive.step(halted.count, 1.0).await?;
        assert_eq!(drive.next_setpoint().await?.linear_velocity, [0.0; 3]);
    }

    drive.rig.fleet.clear_halt();
    offered_until(&mut drive.rig.harness, |_, reason| {
        reason.is_some_and(|why| why.ends_with(PRESS_AGAIN))
    })
    .await?;
    drive.press(refused.count, 1.0).await?;
    until_the_node_holds_alpha(&drive.rig, true).await;
    assert_eq!(takes(&drive.rig), takes_before + 1);
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    Ok(())
}

/// AC2: a lease of alpha the node loses, which the daemon does not confirm
/// it still holds, lets go of alpha and changes the count, so the
/// deflection held through it drives nothing after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lease_the_node_loses_changes_the_count() -> peppygen::Result<()> {
    let (mut drive, _) = Drive::start(Vec::new(), |reason| reason.is_none()).await?;
    drive.report().await?;
    let (following, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);

    drive
        .rig
        .fleet
        .end_lease_of_the_node(ALPHA, "the stack was reset");
    let (lost, _) = offered_until(&mut drive.rig.harness, |base, _| {
        base.count != following.count
    })
    .await?;
    assert_eq!(lost.count, following.count.wrapping_add(1));
    // The clock stood still since the one setpoint of the press, so the
    // next setpoint is the first zero of the burst, sent at the let-go; the
    // deflection held on the count before takes nothing and drives nothing.
    assert_eq!(drive.next_setpoint().await?.linear_velocity, [0.0; 3]);
    for _ in 1..BURST_ZEROS {
        drive.step(following.count, 1.0).await?;
        assert_eq!(drive.next_setpoint().await?.linear_velocity, [0.0; 3]);
    }
    assert_eq!(takes(&drive.rig), 1);
    Ok(())
}

/// AC2: a hand and the stick drive alpha under one lease. The stick joins
/// the hand that drives alpha at once, with no take and no stop of its own,
/// and the lease stays while the stick drives once the hand let go; it goes
/// back once the stick's burst ran out.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_stick_joins_a_hand_and_the_lease_goes_back_after_both() -> peppygen::Result<()> {
    let (mut drive, _) = Drive::start(Vec::new(), |reason| reason.is_none()).await?;
    drive.report().await?;
    let (following, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    let hand = stream_targets(drive.rig.surface.clone(), TARGET_AT);
    assert_eq!(
        next_pose(&mut drive.rig.arm.pose_setpoints).await?.position,
        TARGET_AT
    );

    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    assert_eq!(takes(&drive.rig), 1, "the stick joins the hand's lease");
    assert_eq!(drive.rig.stops.reasons(), [LEASE_NAME], "and stops nothing");

    hand.send(()).expect("the surface streams");
    for _ in 0..10 {
        drive.step(following.count, 1.0).await?;
        assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    }
    assert!(
        !drive
            .rig
            .fleet
            .calls()
            .contains(&format!("release {ALPHA}")),
        "the lease stays while the stick drives"
    );

    drive.press(following.count, 0.0).await?;
    let mut zeros = vec![drive.next_setpoint().await?.linear_velocity];
    while zeros.len() < BURST_ZEROS {
        drive.step(following.count, 0.0).await?;
        zeros.push(drive.next_setpoint().await?.linear_velocity);
    }
    assert_eq!(zeros, vec![[0.0; 3]; BURST_ZEROS]);
    until_the_node_holds_alpha(&drive.rig, false).await;
    assert_eq!(takes(&drive.rig), 1);
    Ok(())
}

/// AC2: a hand joins the stick that drives alpha at once, with no take and
/// no stop of its own, and the lease stays through the stick's burst while
/// the hand drives; it goes back once the hand let go too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_hand_joins_the_stick_and_the_lease_stays_through_the_sticks_burst()
-> peppygen::Result<()> {
    let (mut drive, _) = Drive::start(Vec::new(), |reason| reason.is_none()).await?;
    drive.report().await?;
    let (following, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    until_the_node_holds_alpha(&drive.rig, true).await;

    let hand = stream_targets(drive.rig.surface.clone(), TARGET_AT);
    assert_eq!(
        next_pose(&mut drive.rig.arm.pose_setpoints).await?.position,
        TARGET_AT
    );
    assert_eq!(takes(&drive.rig), 1, "the hand joins the stick's lease");
    assert_eq!(drive.rig.stops.reasons(), [LEASE_NAME], "and stops nothing");

    drive.press(following.count, 0.0).await?;
    let mut zeros = vec![drive.next_setpoint().await?.linear_velocity];
    while zeros.len() < BURST_ZEROS {
        drive.step(following.count, 0.0).await?;
        zeros.push(drive.next_setpoint().await?.linear_velocity);
    }
    assert_eq!(zeros, vec![[0.0; 3]; BURST_ZEROS]);

    // The lease stayed while the hand drove: the stick, pressed again, joins
    // it at once, with no second take.
    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    assert_eq!(
        takes(&drive.rig),
        1,
        "the lease stays while the hand drives"
    );
    assert_eq!(drive.rig.stops.reasons(), [LEASE_NAME]);

    hand.send(()).expect("the surface streams");
    drive.press(following.count, 0.0).await?;
    let mut zeros = vec![drive.next_setpoint().await?.linear_velocity];
    while zeros.len() < BURST_ZEROS {
        drive.step(following.count, 0.0).await?;
        zeros.push(drive.next_setpoint().await?.linear_velocity);
    }
    assert_eq!(zeros, vec![[0.0; 3]; BURST_ZEROS]);
    until_the_node_holds_alpha(&drive.rig, false).await;
    assert_eq!(takes(&drive.rig), 1);
    Ok(())
}

/// Under another client's open lease, a hand that comes while the stick's
/// burst alone goes to alpha joins as a hand joins with nothing driving the
/// robot: it asks check_move and stops alpha before its first setpoint, as
/// a grip of xr_commander joins beside no engaged grip
/// (grip_world.py:1511-1523).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn under_an_open_lease_a_hand_beside_the_sticks_burst_checks_and_stops_first()
-> peppygen::Result<()> {
    let (mut drive, _) =
        Drive::start(vec![directors_lease(true)], |reason| reason.is_none()).await?;
    drive.report().await?;
    let (following, _) =
        offered_until(&mut drive.rig.harness, |base, _| base.state == "following").await?;
    drive.press(following.count, 1.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, FULL_FORWARD);
    assert_eq!(drive.rig.stops.reasons(), [LEASE_NAME]);

    // The rest starts the burst; the clock stands still, so the burst runs
    // while the hand comes.
    drive.press(following.count, 0.0).await?;
    assert_eq!(drive.next_setpoint().await?.linear_velocity, [0.0; 3]);
    let _hand = stream_targets(drive.rig.surface.clone(), TARGET_AT);
    assert_eq!(
        next_pose(&mut drive.rig.arm.pose_setpoints).await?.position,
        TARGET_AT
    );
    assert_eq!(
        drive.rig.stops.reasons(),
        [LEASE_NAME, LEASE_NAME],
        "the hand's join stopped alpha before its first setpoint"
    );
    let checks = drive
        .rig
        .fleet
        .calls()
        .iter()
        .filter(|call| *call == &format!("check_move {ALPHA}"))
        .count();
    assert_eq!(
        checks, 2,
        "the stick's take and the hand's join each checked"
    );
    Ok(())
}
