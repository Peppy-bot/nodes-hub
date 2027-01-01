//! Contract-level checks of the combined base, lift and limb coordinator.

mod helpers;

use std::error::Error;
use std::time::Duration;

use control_core::drive_link;
use helpers::{BUDGET, Limb, MODEL, Rig, STEP_NS, boot, command_at};
use peppygen::fixtures::consumed_topics::{
    drive_link::drive_setpoints, leader_left_arm::joint_setpoints,
};
use peppygen::fixtures::exposed_actions::{
    base_motion::drive_base,
    lift_motion::move_lift,
    limb_motion::{move_arm_joints, move_gripper},
};
use peppygen::fixtures::exposed_services::{
    lift_state::describe_lift, limb_motion::check_arm_move, robot_stop::stop,
};
use peppygen::{DEFAULT_FEEDBACK_BOUND, WriteAccess};
use tokio::time::timeout;

// Five 100 Hz reports span one 20 Hz wheel command.
const WHEEL_STEP: usize = 5;
const WRIST_VIBRATION_RAD_S: f64 = 0.0266;

fn target(joint_position: f64) -> move_lift::GoalRequestData {
    move_lift::GoalRequestData {
        joint_position,
        duration_s: 0.,
        settle_tolerance_m: 0.000001,
        settle_timeout_s: 1.,
    }
}

fn open_left_gripper() -> move_gripper::GoalRequestData {
    move_gripper::GoalRequestData {
        gripper_name: "left_gripper".into(),
        opening: 1.,
        max_effort: None,
        settle_timeout_s: 1.,
    }
}

fn arm(name: &str, mut joints: [f64; 7]) -> move_arm_joints::GoalRequestData {
    joints[6] += 0.05;
    move_arm_joints::GoalRequestData {
        arm_name: name.into(),
        joint_positions: joints,
        duration_s: 2.,
        settle_tolerances_rad: [0.01; 7],
        settle_timeout_s: 1.,
        contact_gap_m: None,
    }
}

impl Rig {
    async fn move_lift(&self, position: f64) -> peppygen::Result<move_lift::GoalHandle> {
        move_lift::send_goal(
            &self.harness,
            &target(position),
            DEFAULT_FEEDBACK_BOUND,
            BUDGET,
        )
        .await
    }

    async fn travel(&mut self, request: f64, expected: f64) -> peppygen::Result<()> {
        let goal = self.move_lift(request).await?;
        assert!(goal.accepted, "{:?}", goal.refusal);
        for _ in 0..8 {
            self.step().await?;
            assert!((self.commanded - self.position).abs() <= 0.018 * 0.01 + f64::EPSILON);
            self.position = self.commanded;
        }
        let result = goal.get_result(BUDGET).await?.outcome;
        let move_lift::ResultOutcome::Completed(data) = result else {
            panic!("lift travel: {result:?}");
        };
        assert_eq!(data.final_joint_position, expected);
        assert!(data.action_time.is_finite() && data.action_time >= 0.);
        assert_eq!(self.position, expected);
        Ok(())
    }

    async fn wait_for_wrist_motion(
        &mut self,
        moved: impl Fn(f64, f64) -> bool,
    ) -> peppygen::Result<()> {
        timeout(BUDGET, async {
            loop {
                let drive = self.step().await?;
                let left = self.left_command.as_ref().expect("live left arm");
                let right = self.right_command.as_ref().expect("live right arm");
                if moved(
                    left.positions[6] - self.left[6],
                    right.positions[6] - self.right[6],
                ) {
                    assert_eq!(drive.follow_state, "follower_goal");
                    return Ok(());
                }
            }
        })
        .await
        .expect("commanded wrist motion")
    }

    async fn move_gripper(
        &self,
        request: &move_gripper::GoalRequestData,
    ) -> peppygen::Result<move_gripper::GoalHandle> {
        let send =
            || move_gripper::send_goal(&self.harness, request, DEFAULT_FEEDBACK_BOUND, BUDGET);
        let goal = send().await?;
        assert!(goal.accepted, "{:?}", goal.refusal);
        // This server enqueues the accepted goal before answering the next request.
        assert_eq!(
            send().await?.refusal.expect("gripper busy").kind,
            move_gripper::FailureKind::PreconditionFailed
        );
        Ok(goal)
    }

    async fn assert_arm_refusal(
        &self,
        kind: move_arm_joints::FailureKind,
        cause: &str,
    ) -> peppygen::Result<()> {
        let request = arm("left_arm", self.left);
        let goal =
            move_arm_joints::send_goal(&self.harness, &request, DEFAULT_FEEDBACK_BOUND, BUDGET)
                .await?;
        let refusal = goal.refusal.expect("arm refusal");
        assert_eq!(refusal.kind, kind, "{}", refusal.message);
        assert!(refusal.message.contains(cause), "{}", refusal.message);
        let error = check_arm_move::poll(&self.harness, &Self::arm_probe(), BUDGET)
            .await
            .expect_err("plan check refusal");
        let failure = check_arm_move::Failure::of(&error).expect("arm refusal");
        assert_eq!(failure.kind.as_str(), kind.as_str());
        assert_eq!(failure.message, refusal.message);
        Ok(())
    }

    async fn start_arm_move(&mut self) -> peppygen::Result<move_arm_joints::GoalHandle> {
        let request = arm("left_arm", self.left);
        let goal =
            move_arm_joints::send_goal(&self.harness, &request, DEFAULT_FEEDBACK_BOUND, BUDGET)
                .await?;
        assert!(goal.accepted, "{:?}", goal.refusal);
        self.wait_for_wrist_motion(|left, _| left > 0.).await?;
        Ok(goal)
    }

    async fn navigator(
        &self,
    ) -> peppygen::Result<(peppylib::testing::MockWriter, drive_setpoints::Publisher)> {
        let writer = self
            .harness
            .devices
            .drive_link
            .writer_as("navigator", WriteAccess::WhileLinked)
            .await?;
        let publisher = drive_setpoints::Publisher::declare(&writer).await?;
        Ok((writer, publisher))
    }

    fn forward(&self, motion_epoch: u64) -> drive_setpoints::Message {
        drive_setpoints::Message {
            frame: None,
            timestamp: Some(self.now()),
            linear_velocity: [0.1, 0., 0.],
            angular_velocity: [0.; 3],
            motion_epoch,
        }
    }

    async fn drive(&self) -> peppygen::Result<drive_base::GoalHandle> {
        let goal = drive_base::GoalRequestData {
            velocity: peppygen::exposed_actions::base_motion::drive_base::GoalVelocity {
                frame: None,
                timestamp: None,
                linear_velocity: [0.1, 0., 0.],
                angular_velocity: [0.; 3],
            },
            hold_duration_s: 1.,
            settle_timeout_s: 1.,
        };
        drive_base::send_goal(&self.harness, &goal, DEFAULT_FEEDBACK_BOUND, BUDGET).await
    }

    async fn stop(&self) -> peppygen::Result<Vec<String>> {
        let request = stop::RequestData {
            reason: Some("operator".into()),
        };
        Ok(stop::poll(&self.harness, &request, BUDGET).await?.stopped)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn base_only_model_is_refused_with_the_supported_model() -> peppygen::Result<()> {
    let (harness, _mocks, fault) = boot("botshare_base").await?;
    timeout(
        BUDGET,
        harness.node_runner().cancellation_token().cancelled(),
    )
    .await
    .expect("incompatible model ends the node");
    let reason = fault.take().expect("startup fault");
    let source: &(dyn Error + 'static) = reason.as_ref();
    let message = std::iter::successors(Some(source), |&error| error.source())
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(": ");
    assert!(
        message.contains("botshare_base") && message.contains(MODEL),
        "{message}"
    );
    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn controller_free_start_reports_all_parts_and_refuses_incompatible_pose_writer()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.2).await?;
    let drive = rig.ready().await?;
    assert!(rig.harness.devices.drive_link.writer().is_none());
    assert_eq!(drive.follow_state, "following");
    assert!(drive.parts_within_footprint);
    let base = timeout(BUDGET, rig.harness.emitted.base_state_base_states.next())
        .await
        .expect("base state")?
        .unwrap();
    assert_eq!(base.mode, "standing");
    assert_eq!(
        base.odometry_start_timestamp,
        drive.odometry_start_timestamp
    );
    let limbs = timeout(BUDGET, rig.harness.emitted.limb_state_limb_states.next())
        .await
        .expect("limb state")?
        .unwrap();
    assert_eq!(limbs.arm_names, ["left_arm", "right_arm"]);
    assert_eq!(limbs.joint_positions, [rig.left, rig.right].concat());
    assert_eq!(limbs.gripper_openings, [0.25; 2]);

    let lift = describe_lift::poll(&rig.harness, BUDGET).await?;
    assert_eq!(lift.lift_name, "lift");
    assert_eq!(lift.joint_name, "lift_joint");
    assert_eq!((lift.lower_limit, lift.upper_limit), (0., 0.35));
    assert_eq!((lift.max_velocity, lift.max_effort), (0.018, 800.));
    assert_eq!(lift.step_length, 0.175);
    let states = lift
        .named_states
        .into_iter()
        .map(|s| (s.name, s.joint_position))
        .collect::<Vec<_>>();
    assert_eq!(
        states,
        [
            ("L1000".into(), 0.),
            ("L1175".into(), 0.175),
            ("L1350".into(), 0.35)
        ]
    );

    let device = &rig.harness.devices.leader_left_arm_pose;
    let refusal = device
        .writer_as("operator", WriteAccess::OnDemand)
        .await
        .expect_err("joint mode refuses pose commands");
    let peppygen::Error::WriteAccessRefused { reason, .. } = refusal else {
        panic!("expected a refusal with a reason: {refusal}");
    };
    assert!(
        reason.contains("upstream_mode")
            && reason.contains("joints")
            && reason.contains("leader_left_arm"),
        "{reason}"
    );
    assert!(device.writer().is_none());
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lift_refuses_invalid_requests_and_clamps_a_half_millimeter_overrun() -> peppygen::Result<()>
{
    let mut rig = Rig::start(0.349).await?;
    let refusal = rig
        .move_lift(0.352)
        .await?
        .refusal
        .expect("outside the stroke");
    assert_eq!(refusal.kind, move_lift::FailureKind::Rejected);
    assert!(
        refusal.message.contains("0 and 0.35"),
        "{}",
        refusal.message
    );
    for goal in [
        move_lift::GoalRequestData {
            duration_s: 61.,
            ..target(0.35)
        },
        move_lift::GoalRequestData {
            settle_tolerance_m: 0.,
            ..target(0.35)
        },
    ] {
        let handle =
            move_lift::send_goal(&rig.harness, &goal, DEFAULT_FEEDBACK_BOUND, BUDGET).await?;
        assert_eq!(
            handle.refusal.unwrap().kind,
            move_lift::FailureKind::Rejected
        );
    }
    rig.travel(0.3505, 0.35).await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lift_reaches_the_measured_height_and_moves_the_carriage_by_the_urdf_offset()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.199).await?;
    rig.travel(0.2, 0.2).await?;
    rig.report_lift(0.).await?;
    let frame = rig.transform(rig.now(), "lift_carriage_link").await?;
    assert_eq!(frame.frame, "lift_column_base_link");
    assert_eq!(frame.position, [0., 0., 0.53 + 0.2]);
    assert_eq!(frame.orientation, [0., 0., 0., 1.]);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lift_holds_drive_and_one_stop_cancels_and_holds_the_measured_height()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let goal = rig.move_lift(0.2).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    assert_eq!(rig.advance(5).await?.follow_state, "follower_goal");
    assert!(rig.commanded > rig.position);
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::PreconditionFailed
    );
    rig.position = rig.commanded;
    rig.report_lift(0.018).await?;
    rig.step_without_lift().await?;
    assert_eq!(rig.stop().await?, ["lift"]);
    let result = goal.get_result(BUDGET).await?.outcome;
    let move_lift::ResultOutcome::Cancelled { reason, data } = result else {
        panic!("expected stop to cancel the lift: {result:?}");
    };
    assert_eq!(reason, "stopped: operator");
    assert_eq!(data.final_joint_position, rig.position);
    for _ in 0..10 {
        rig.step().await?;
        assert_eq!(rig.commanded, rig.position);
    }
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn losing_the_lift_turn_ends_travel_even_on_a_paused_clock() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let goal = rig.move_lift(0.2).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.advance(5).await?;
    assert!(rig.commanded > rig.position);
    rig.lift.device.free().await;
    let end = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&end, move_lift::ResultOutcome::Failed(f) if f.kind == move_lift::FailureKind::ResourceUnavailable),
        "{end:?}"
    );
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::ResourceUnavailable
    );
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::ResourceUnavailable
    );
    rig.lift
        .device
        .link(
            &rig.harness.node_producer_ref(),
            "lift",
            WriteAccess::WhileLinked,
        )
        .await?;
    let runner = rig.harness.node_runner();
    let lift = peppygen::write_access::lift::bound_producer(runner);
    assert!(
        timeout(
            BUDGET,
            peppygen::write_access::lift::wait_linked(runner, lift)
        )
        .await
        .expect("lift relink")?
    );
    rig.position = 0.125;
    rig.step().await?;
    assert_eq!(rig.commanded, rig.position);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn drive_goal_excludes_the_lift_and_stops_at_the_wheels() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let goal = rig.drive().await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::PreconditionFailed
    );
    let _writer = send_held_arm_command(&rig).await?;
    rig.advance(10).await?;
    assert!(
        command_at!(rig.base.joint_setpoints, rig.now())
            .velocities
            .iter()
            .all(|v| *v > 0.)
    );
    assert_eq!(rig.stop().await?, ["base"]);
    // Losing the lift hold during braking must preserve the stop result.
    rig.position = 0.0011;
    rig.advance(5).await?;
    assert_eq!(
        command_at!(rig.base.joint_setpoints, rig.now()).velocities,
        [0.; 2]
    );
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, drive_base::ResultOutcome::Cancelled {reason,..} if reason=="stopped: operator"),
        "{result:?}"
    );
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn driving_tolerates_vibration_but_stops_on_lift_drift() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let goal = rig.drive().await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    // The same server queues the accepted goal before answering another request.
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::PreconditionFailed
    );
    rig.advance(WHEEL_STEP).await?;
    assert!(
        command_at!(rig.base.joint_setpoints, rig.now())
            .velocities
            .iter()
            .all(|v| *v > 0.)
    );

    // Waldo reports a brief carriage and wrist vibration as the wheels accelerate.
    rig.left_velocity = WRIST_VIBRATION_RAD_S;
    rig.position += 0.000108;
    rig.report_lift(0.011856).await?;
    for _ in 0..WHEEL_STEP {
        rig.step_without_lift().await?;
    }
    assert!(
        command_at!(rig.base.joint_setpoints, rig.now())
            .velocities
            .iter()
            .all(|v| *v > 0.)
    );
    rig.left_velocity = 0.;
    // A single out-of-band report must stop the drive even if the next
    // report returns to the hold before the wheels take another command.
    rig.position = 0.1011;
    rig.step().await?;
    rig.position = 0.1;
    rig.advance(WHEEL_STEP - 1).await?;
    assert_eq!(
        command_at!(rig.base.joint_setpoints, rig.now()).velocities,
        [0.; 2]
    );
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, drive_base::ResultOutcome::Failed(f)
            if f.kind == drive_base::FailureKind::PreconditionFailed),
        "{result:?}"
    );
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn simultaneous_drive_and_lift_admit_exactly_one_group() -> peppygen::Result<()> {
    let rig = Rig::start(0.).await?;
    let (drive, lift) = tokio::try_join!(rig.drive(), rig.move_lift(0.2))?;
    assert_ne!(drive.accepted, lift.accepted);
    if drive.accepted {
        assert_eq!(
            lift.refusal.unwrap().kind,
            move_lift::FailureKind::PreconditionFailed
        );
    } else {
        assert_eq!(
            drive.refusal.unwrap().kind,
            drive_base::FailureKind::PreconditionFailed
        );
    }
    assert_eq!(rig.stop().await?.len(), 1);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn late_drive_writer_blocks_arm_and_lift_moves_until_its_turn_ends() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let writer = rig
        .harness
        .devices
        .drive_link
        .writer_as("controller", WriteAccess::WhileLinked)
        .await?;
    let publisher = drive_setpoints::Publisher::declare(&writer).await?;
    let turn = rig
        .harness
        .devices
        .drive_link
        .turn()
        .expect("writer has the turn");
    let motion_epoch = rig.advance(5).await?.motion_epoch;
    let command = rig.forward(motion_epoch);
    publisher.publish(&command).await?;
    rig.await_leader_stream().await?;
    rig.advance(5).await?;
    rig.report_lift(0.003).await?;
    rig.assert_arm_refusal(move_arm_joints::FailureKind::LeaderStreaming, "base")
        .await?;
    for _ in 0..5 {
        assert_eq!(rig.step_without_lift().await?.follow_state, "following");
    }
    assert!(
        command_at!(rig.base.joint_setpoints, rig.now())
            .velocities
            .iter()
            .all(|v| *v > 0.)
    );
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::LeaderStreaming
    );
    writer.stop().await?;
    assert!(rig.harness.devices.drive_link.writer().is_none());
    publisher.publish_in_turn(turn, &command).await?;
    rig.advance(5).await?;
    assert_eq!(
        command_at!(rig.base.joint_setpoints, rig.now()).velocities,
        [0.; 2]
    );
    let lift = rig.move_lift(0.2).await?;
    assert!(lift.accepted, "{:?}", lift.refusal);
    assert_eq!(rig.stop().await?, ["lift"]);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_a_navigator_that_drove_keeps_the_base_through_wrist_vibration_at_rest()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let (writer, publisher) = rig.navigator().await?;
    let motion_epoch = rig.advance(WHEEL_STEP).await?.motion_epoch;
    let zero = drive_setpoints::Message {
        frame: None,
        timestamp: None,
        linear_velocity: [0.; 3],
        angular_velocity: [0.; 3],
        motion_epoch,
    };
    let start = rig.now();
    publisher
        .publish(&drive_setpoints::Message {
            timestamp: Some(start),
            angular_velocity: [0., 0., 0.3],
            ..zero.clone()
        })
        .await?;
    rig.await_leader_stream().await?;
    rig.advance(WHEEL_STEP).await?;
    let [left, right] = command_at!(rig.base.joint_setpoints, rig.now()).velocities;
    assert!(left * right < 0.);

    // Keep the clock still until the zero reaches the node. Its wheel command
    // must precede the expiry of the turn setpoint.
    let mut arrivals = peppygen::consumed_topics::drive_link::drive_setpoints::subscribe(
        rig.harness.node_runner(),
    )
    .await?;
    let expires = start + Duration::from_nanos(drive_link::WINDOW_NS as u64);
    publisher.publish(&zero).await?;
    let (_, delivered) = timeout(BUDGET, arrivals.next())
        .await
        .expect("zero delivery")?
        .expect("drive setpoint");
    assert_eq!(delivered.angular_velocity, zero.angular_velocity);
    drop(arrivals);
    loop {
        let state = rig.advance(WHEEL_STEP).await?;
        assert!(rig.now() < expires);
        if command_at!(rig.base.joint_setpoints, rig.now()).velocities == [0.; 2] {
            assert_eq!(state.mode, "standing");
            break;
        }
    }
    rig.left_velocity = WRIST_VIBRATION_RAD_S;
    for _ in 0..WHEEL_STEP {
        let state = rig.step().await?;
        assert!(state.parts_within_footprint);
        assert_eq!(state.follow_state, "following");
    }
    rig.assert_arm_refusal(move_arm_joints::FailureKind::LeaderStreaming, "base")
        .await?;
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::LeaderStreaming
    );
    writer.stop().await?;
    assert_eq!(rig.advance(WHEEL_STEP).await?.follow_state, "follower_goal");
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::PreconditionFailed
    );
    let (_next, publisher) = rig.navigator().await?;
    publisher.publish(&zero).await?;
    rig.await_leader_stream().await?;
    for _ in 0..WHEEL_STEP {
        assert_eq!(rig.step().await?.follow_state, "follower_goal");
    }
    rig.left_velocity = 0.;
    rig.step_until("settled wrist", |_, state| {
        state.follow_state == "following"
    })
    .await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn both_arms_and_a_gripper_move_together_and_share_one_stop() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let left = arm("left_arm", rig.left);
    let right = arm("right_arm", rig.right);
    let grip = open_left_gripper();
    let (left, right, grip) = tokio::try_join!(
        move_arm_joints::send_goal(&rig.harness, &left, DEFAULT_FEEDBACK_BOUND, BUDGET),
        move_arm_joints::send_goal(&rig.harness, &right, DEFAULT_FEEDBACK_BOUND, BUDGET),
        rig.move_gripper(&grip),
    )?;
    assert!(left.accepted, "{:?}", left.refusal);
    assert!(right.accepted, "{:?}", right.refusal);
    rig.wait_for_wrist_motion(|left, right| left > 0. && right > 0.)
        .await?;
    assert!(command_at!(rig.left_gripper.gripper_setpoints, rig.now()).opening > 0.25);
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::PreconditionFailed
    );
    assert_eq!(rig.stop().await?, ["left_arm", "left_gripper", "right_arm"]);
    for goal in [left, right] {
        let result = goal.get_result(BUDGET).await?.outcome;
        assert!(
            matches!(&result, move_arm_joints::ResultOutcome::Cancelled { reason, .. } if reason == "stopped: operator"),
            "{result:?}"
        );
    }
    let result = grip.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_gripper::ResultOutcome::Cancelled { reason, .. } if reason == "stopped: operator"),
        "{result:?}"
    );
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_old_home_sample_cannot_clear_a_newer_extended_arm() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let home = rig.left;
    let at_home = rig.now();
    rig.step().await?;
    rig.left[1] = -1.;
    rig.step_until("left arm outside the footprint", |_, state| {
        !state.parts_within_footprint
    })
    .await?;
    rig.left = home;
    rig.replay = Some((Limb::LeftArm, at_home));
    let replayed = rig.advance(3).await?;
    assert!(!replayed.parts_within_footprint);
    assert_eq!(replayed.follow_state, "follower_goal");
    rig.replay = None;
    rig.step_until("fresh home sample", |_, state| {
        state.parts_within_footprint && state.follow_state == "following"
    })
    .await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_stop_holds_the_drive_writer_and_arm_in_either_order() -> peppygen::Result<()> {
    // A setpoint stamped at the stop can arrive one stream window later.
    // Its arrival holds the stop for another full window, including the last tick.
    const WINDOW_TICKS: u64 = drive_link::WINDOW_NS as u64 / STEP_NS;
    const LATEST_RELEASE_TICK: u64 = 2 * WINDOW_TICKS + 1;

    enum Order {
        Arm,
        Drive,
        StopBeforeMotion,
    }
    for order in [Order::Arm, Order::Drive, Order::StopBeforeMotion] {
        let mut rig = Rig::start(0.).await?;
        let (_writer, publisher) = rig.navigator().await?;
        let epoch = rig.advance(5).await?.motion_epoch;
        let request = arm("left_arm", rig.left);
        if matches!(order, Order::Drive) {
            publisher.publish(&rig.forward(epoch)).await?;
            rig.await_leader_stream().await?;
            rig.advance(10).await?;
            assert!(
                command_at!(rig.base.joint_setpoints, rig.now())
                    .velocities
                    .iter()
                    .all(|v| *v > 0.)
            );
        }
        let goal =
            move_arm_joints::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, BUDGET)
                .await?;
        if matches!(order, Order::Drive) {
            assert_eq!(
                goal.refusal.unwrap().kind,
                move_arm_joints::FailureKind::LeaderStreaming
            );
            assert_eq!(rig.stop().await?, ["base"]);
        } else {
            assert!(goal.accepted, "{:?}", goal.refusal);
            publisher.publish(&rig.forward(epoch)).await?;
            if matches!(order, Order::Arm) {
                rig.wait_for_wrist_motion(|left, _| left > 0.).await?;
            }
            assert!(rig.stop().await?.iter().any(|name| name == "left_arm"));
            let result = goal.get_result(BUDGET).await?.outcome;
            assert!(
                matches!(&result, move_arm_joints::ResultOutcome::Cancelled { reason, .. } if reason == "stopped: operator"),
                "{result:?}"
            );
        }

        publisher.publish(&rig.forward(epoch)).await?;
        for tick in 1..=LATEST_RELEASE_TICK {
            let state = rig.step().await?;
            assert_eq!(
                rig.left_command.as_ref().expect("live left arm").positions,
                rig.left
            );
            if tick <= WINDOW_TICKS {
                assert_eq!(state.follow_state, "robot_stop");
            }
            if tick == LATEST_RELEASE_TICK {
                assert_eq!(state.follow_state, "following");
                assert_eq!(state.mode, "standing");
            }
        }

        // Idle wheels can be silent. The first new command bounds the interval
        // in which every wheel command must be zero.
        let resumed = rig.now();
        publisher.publish(&rig.forward(epoch)).await?;
        rig.await_leader_stream().await?;
        rig.advance(10).await?;
        timeout(BUDGET, async {
            loop {
                let (_, command) = rig
                    .base
                    .joint_setpoints
                    .next()
                    .await?
                    .expect("wheel command");
                if command.timestamp > resumed {
                    assert!(command.velocities.iter().all(|v| *v > 0.));
                    return peppygen::Result::Ok(());
                }
                assert_eq!(command.velocities, [0.; 2]);
            }
        })
        .await
        .expect("a fresh navigation command reaches the wheels")?;
        rig.harness.shutdown().await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replaying_older_states_from_any_one_limb_loses_containment_until_it_reports_again()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    for limb in [
        Limb::LeftArm,
        Limb::RightArm,
        Limb::LeftGripper,
        Limb::RightGripper,
    ] {
        rig.replay = Some((limb, rig.now() - Duration::from_millis(30)));
        let drive = rig.advance(15).await?;
        assert!(!drive.parts_within_footprint, "{limb:?}");
        assert_eq!(drive.follow_state, "follower_goal", "{limb:?}");
        assert_eq!(
            rig.move_lift(0.2).await?.refusal.unwrap().kind,
            move_lift::FailureKind::ResourceUnavailable,
            "{limb:?}"
        );
        rig.replay = None;
        rig.step_until(
            &format!("containment after a fresh {limb:?} report"),
            |_, state| state.parts_within_footprint && state.follow_state == "following",
        )
        .await?;
    }
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fleet_halt_cancels_the_lift_and_refuses_a_new_move() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let goal = rig.move_lift(0.2).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.advance(5).await?;
    rig.fleet.halt("operator");
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_lift::ResultOutcome::Cancelled { reason, .. } if reason.contains("operator")),
        "{result:?}"
    );
    assert_eq!(rig.step().await?.follow_state, "fleet_hold");
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::Halted
    );

    rig.report_lift(0.015).await?;
    rig.assert_arm_refusal(move_arm_joints::FailureKind::Halted, "operator")
        .await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn measured_lift_motion_blocks_arm_and_drive_goals_before_the_next_control_tick()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    rig.report_lift(0.015).await?;
    rig.assert_arm_refusal(move_arm_joints::FailureKind::PreconditionFailed, "lift")
        .await?;
    let drive = rig.drive().await?;
    let refusal = drive
        .refusal
        .expect("the newest lift measurement excludes drive");
    assert_eq!(refusal.kind, drive_base::FailureKind::PreconditionFailed);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resetting_the_clock_prevents_replay_of_the_lift_trajectory_and_drive_commands()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let lift = rig.move_lift(0.2).await?;
    assert!(lift.accepted, "{:?}", lift.refusal);
    let before = rig.advance(5).await?;
    assert!(rig.commanded > 0.);
    rig.reset().await?;
    let result = lift.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_lift::ResultOutcome::Failed(failure) if failure.kind == move_lift::FailureKind::ResourceUnavailable),
        "{result:?}"
    );
    rig.position = 0.125;
    let after = rig.ready().await?;
    assert_ne!(before.motion_epoch, after.motion_epoch);
    assert_eq!(rig.commanded, rig.position);
    assert_eq!(after.follow_state, "following");

    let writer = rig
        .harness
        .devices
        .drive_link
        .writer_as("operator", WriteAccess::WhileLinked)
        .await?;
    let publisher = drive_setpoints::Publisher::declare(&writer).await?;
    publisher.publish(&rig.forward(before.motion_epoch)).await?;
    rig.advance(10).await?;
    let goal = rig.move_lift(0.2).await?;
    assert!(
        goal.accepted,
        "the old motion epoch must not take the base: {:?}",
        goal.refusal
    );
    assert_eq!(rig.stop().await?, ["lift"]);
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wheels_and_lift_reporting_without_limbs_do_not_authorize_motion() -> peppygen::Result<()> {
    let mut rig = Rig::idle(0.1).await?;
    let state = rig.step_without_limbs().await?;
    assert!(!state.parts_within_footprint);
    assert_eq!(state.follow_state, "follower_goal");
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::ResourceUnavailable
    );
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::ResourceUnavailable
    );
    rig.ready().await?;
    rig.harness.shutdown().await
}

async fn send_arm_command(rig: &Rig) -> peppygen::Result<peppylib::testing::MockWriter> {
    let writer = rig
        .harness
        .devices
        .leader_left_arm
        .writer_as("operator", WriteAccess::WhileLinked)
        .await?;
    let publisher = joint_setpoints::Publisher::declare(&writer).await?;
    let mut joints = rig.left;
    joints[6] += 0.05;
    publisher
        .publish(&joint_setpoints::Message {
            timestamp: rig.now(),
            positions: joints.to_vec(),
            velocities: Vec::new(),
            efforts: Vec::new(),
        })
        .await?;
    Ok(writer)
}

async fn send_held_arm_command(rig: &Rig) -> peppygen::Result<peppylib::testing::MockWriter> {
    let writer = send_arm_command(rig).await?;
    // Keep the clock still until the refusal acknowledges the command's arrival.
    timeout(BUDGET, async {
        loop {
            match rig
                .drive()
                .await?
                .refusal
                .expect("another goal holds the base")
                .kind
            {
                drive_base::FailureKind::PreconditionFailed => continue,
                drive_base::FailureKind::LeaderStreaming => return peppygen::Result::Ok(()),
                kind => panic!("unexpected drive refusal: {kind:?}"),
            }
        }
    })
    .await
    .expect("the arm command arrived")?;
    Ok(writer)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_held_arm_command_counts_until_the_window_ends_without_replaying() -> peppygen::Result<()>
{
    let mut rig = Rig::start(0.).await?;
    let lift = rig.move_lift(0.0001).await?;
    assert!(lift.accepted, "{:?}", lift.refusal);
    let _writer = send_held_arm_command(&rig).await?;

    rig.advance(2).await?;
    rig.position = rig.commanded;
    rig.advance(2).await?;
    let result = lift.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(result, move_lift::ResultOutcome::Completed(_)),
        "{result:?}"
    );
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::LeaderStreaming
    );
    // Four 10 ms steps have passed. The stream still owns the arm at 250 ms.
    rig.advance(21).await?;
    assert_eq!(
        rig.left_command.as_ref().expect("live left arm").positions,
        rig.left
    );
    let goal = arm("left_arm", rig.left);
    let blocked =
        move_arm_joints::send_goal(&rig.harness, &goal, DEFAULT_FEEDBACK_BOUND, BUDGET).await?;
    assert_eq!(
        blocked.refusal.expect("the writer still owns the arm").kind,
        move_arm_joints::FailureKind::LeaderStreaming
    );
    rig.step().await?;
    rig.start_arm_move().await?;
    rig.stop().await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_between_ticks_holds_the_arm_despite_a_setpoint_during_its_move()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let mut request = arm("left_arm", rig.left);
    request.joint_positions[6] = rig.left[6] - 0.05;
    let goal =
        move_arm_joints::send_goal(&rig.harness, &request, DEFAULT_FEEDBACK_BOUND, BUDGET).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.wait_for_wrist_motion(|left, _| left < 0.).await?;

    let _writer = send_held_arm_command(&rig).await?;
    goal.cancel_goal(BUDGET).await?;
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(result, move_arm_joints::ResultOutcome::Cancelled { .. }),
        "{result:?}"
    );
    rig.advance(5).await?;
    assert_eq!(
        rig.left_command.as_ref().expect("live left arm").positions,
        rig.left
    );
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn manual_arm_control_excludes_both_lift_and_drive() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let writer = send_arm_command(&rig).await?;
    rig.await_leader_stream().await?;
    rig.wait_for_wrist_motion(|left, _| left > 0.).await?;
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::LeaderStreaming
    );
    assert_eq!(
        rig.drive().await?.refusal.unwrap().kind,
        drive_base::FailureKind::LeaderStreaming
    );
    writer.stop().await?;
    rig.ready().await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lift_stops_when_one_arm_leaves_home() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    let goal = rig.move_lift(0.2).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.advance(5).await?;
    assert!(rig.commanded > rig.position);
    rig.left[6] += 0.25;
    rig.step_until("lift holding the measured position", |rig, _| {
        rig.commanded == rig.position
    })
    .await?;
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_lift::ResultOutcome::Failed(failure) if failure.kind == move_lift::FailureKind::PreconditionFailed),
        "{result:?}"
    );
    assert_eq!(rig.commanded, rig.position);
    assert_eq!(
        rig.move_lift(0.2).await?.refusal.unwrap().kind,
        move_lift::FailureKind::PreconditionFailed
    );
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lifting_and_stopping_preserve_a_grippers_closing_command_and_effort()
-> peppygen::Result<()> {
    let mut rig = Rig::start(0.).await?;
    // An object keeps the jaws at 0.25 through the squeeze and the lift.
    let squeeze = move_gripper::GoalRequestData {
        gripper_name: "left_gripper".into(),
        opening: 0.,
        max_effort: Some(1.5),
        settle_timeout_s: 1.,
    };
    let grip = rig.move_gripper(&squeeze).await?;
    rig.advance(10).await?;
    let closing = command_at!(rig.left_gripper.gripper_setpoints, rig.now());
    assert_eq!((closing.opening, closing.max_effort), (0., 1.5));
    rig.advance(30).await?;
    let result = grip.get_result(BUDGET).await?.outcome;
    let move_gripper::ResultOutcome::Completed(data) = result else {
        panic!("the jaws stopped short: {result:?}");
    };
    assert!(data.settled);
    assert_eq!(data.final_opening, 0.25);
    let lift = rig.move_lift(0.2).await?;
    assert!(lift.accepted, "{:?}", lift.refusal);
    rig.advance(10).await?;
    assert!(rig.commanded > rig.position);
    assert_eq!(rig.stop().await?, ["lift"]);
    // The next explicit opening delimits the stream without an idle-time guess.
    let stopped = rig.now();
    let open = move_gripper::GoalRequestData {
        opening: 1.,
        ..squeeze
    };
    let _release = rig.move_gripper(&open).await?;
    rig.advance(5).await?;
    timeout(BUDGET, async {
        loop {
            let (_, command) = rig
                .left_gripper
                .gripper_setpoints
                .next()
                .await?
                .expect("gripper_setpoints");
            if command.timestamp > stopped && command.opening > 0. {
                break;
            }
            assert_eq!((command.opening, command.max_effort), (0., 1.5));
        }
        peppygen::Result::Ok(())
    })
    .await
    .expect("opening after the stop")?;
    rig.harness.shutdown().await
}

async fn assert_mount_failure(
    goal: move_arm_joints::GoalHandle,
    kind: move_arm_joints::FailureKind,
    part: &str,
) -> peppygen::Result<()> {
    let result = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_arm_joints::ResultOutcome::Failed(failure) if failure.kind == kind && failure.message.contains(part)),
        "{result:?}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn arm_motion_fails_when_only_the_lift_falls_silent() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let goal = rig.start_arm_move().await?;
    // The lift stays fresh through 500 ms. The next tick blocks arm output.
    rig.report_lift(0.).await?;
    for _ in 0..50 {
        rig.step_without_lift().await?;
    }
    rig.tick_with_limbs().await?;
    assert_mount_failure(
        goal,
        move_arm_joints::FailureKind::ResourceUnavailable,
        "lift",
    )
    .await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn arm_motion_fails_when_the_lift_starts_moving() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let grip = rig.move_gripper(&open_left_gripper()).await?;
    let goal = rig.start_arm_move().await?;
    assert!(command_at!(rig.left_gripper.gripper_setpoints, rig.now()).opening > 0.25);
    rig.report_lift(0.015).await?;
    rig.tick_with_limbs().await?;
    let result = grip.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(&result, move_gripper::ResultOutcome::Failed(failure)
        if failure.kind == move_gripper::FailureKind::AttemptFailed && failure.message.contains("lift")),
        "{result:?}"
    );
    assert_mount_failure(goal, move_arm_joints::FailureKind::AttemptFailed, "lift").await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn arm_motion_fails_when_the_wheels_start_turning() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let goal = rig.start_arm_move().await?;
    for _ in 0..10 {
        rig.wheel_angle += 0.01;
        rig.report_lift(0.).await?;
        rig.tick_with_limbs().await?;
    }
    rig.report_lift(0.).await?;
    assert_eq!(rig.tick_with_limbs().await?.mode, "moving");
    assert_mount_failure(goal, move_arm_joints::FailureKind::AttemptFailed, "base").await?;
    rig.harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fleet_halt_holds_the_measured_lift_even_after_settling() -> peppygen::Result<()> {
    let mut rig = Rig::start(0.1).await?;
    let target = move_lift::GoalRequestData {
        settle_tolerance_m: 0.002,
        ..target(0.101)
    };
    let goal = move_lift::send_goal(&rig.harness, &target, DEFAULT_FEEDBACK_BOUND, BUDGET).await?;
    assert!(goal.accepted, "{:?}", goal.refusal);
    rig.advance(8).await?;
    let outcome = goal.get_result(BUDGET).await?.outcome;
    assert!(
        matches!(outcome, move_lift::ResultOutcome::Completed(_)),
        "{outcome:?}"
    );
    assert_eq!(rig.commanded, target.joint_position);
    rig.fleet.halt("operator");
    let hold = command_at!(rig.lift.joint_setpoints, rig.now());
    assert_eq!(hold.positions, [rig.position]);
    assert_eq!(hold.velocities, [0.0]);
    rig.harness.shutdown().await
}
