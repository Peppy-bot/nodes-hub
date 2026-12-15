//! Always-on command publisher. Reads the owner's latest `CommandFrame` and streams
//! each enabled arm's setpoint and its gripper's opening on that limb's pairing
//! slot toward the backbone (the slot is the limb, so no id demux), plus the
//! operator's governor controls on `governor_control`. The backbone governs each
//! stream and re-streams the governed value the followers track. An arm with
//! `None` in the frame has its deadman off, so nothing is published and the
//! backbone holds that arm at its last governed setpoint. Re-publishing every
//! step (even an unchanged frame) keeps the stream trivially fresh for a
//! backbone that starts or re-pairs mid-session.
//!
//! The owner is the sole writer of state and the sole jog integrator; these tasks only
//! forward the latest frame. Each limb's stream runs its own publish task on its own
//! steps of the instance's clock, the clock the jog steps on, owning its pairing
//! slot's publisher and a clone of the frame receiver. Honez publish resolves
//! synchronously, and each task publishes on its own step, so no limb's setpoint
//! waits behind another's.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use control_core::report_once::ReportOnce;
use control_core::setpoint_stream::{SetpointSink, stream_setpoints};
use peppygen::NodeRunner;
use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::governor::governor_control;
use peppygen::paired_topics::{left_arm, left_gripper, right_arm, right_gripper};
use peppylib::runtime::CancellationToken;
use peppylib::{Payload, TopicPublisher};
use robot_description::{ArmId, PerArm};
use srs_model::JointVec;
use tokio::sync::watch;
use tracing::error;

use crate::robot::ARMS;
use crate::state::{GovernorSettings, Limb, UiState};

type BuildJointSetpoint = fn(SystemTime, Vec<f64>, Vec<f64>, Vec<f64>) -> peppygen::Result<Payload>;
type BuildGripperSetpoint = fn(SystemTime, f64, f64) -> peppygen::Result<Payload>;

/// Each arm's pairing slot message builder, in place order.
const BUILD_ARM_SETPOINT: PerArm<BuildJointSetpoint, ARMS> = PerArm::new([
    left_arm::joint_setpoints::build_message,
    right_arm::joint_setpoints::build_message,
]);
/// Each gripper's pairing slot message builder, in its arm's place order.
const BUILD_GRIPPER_SETPOINT: PerArm<BuildGripperSetpoint, ARMS> = PerArm::new([
    left_gripper::gripper_setpoints::build_message,
    right_gripper::gripper_setpoints::build_message,
]);

/// The setpoints to stream this tick. `None` for an arm means its deadman is off, so
/// the publisher emits nothing and the backbone holds the last setpoint. Recomputed
/// every command tick and read by the publisher tasks on their own cadence.
#[derive(Clone, Copy, Debug)]
pub struct CommandFrame {
    pub arms: PerArm<Option<JointVec>, ARMS>,
    pub grippers: PerArm<Option<GripperFrame>, ARMS>,
    pub governor: GovernorSettings,
}

/// One gripper's streamed setpoint: the opening fraction and the operator's
/// effort cap in its wire encoding (0 = no preference).
#[derive(Clone, Copy, Debug)]
pub struct GripperFrame {
    pub opening: f64,
    pub max_effort: f64,
}

impl CommandFrame {
    pub(crate) fn from_state(s: &UiState) -> Self {
        let joints = |arm: ArmId| s.arm_active(arm).then_some(s.arms[arm].joints);
        let grip = |arm: ArmId| {
            s.arm_active(arm).then_some(GripperFrame {
                opening: s.grippers[arm].opening,
                max_effort: s.grippers[arm].max_effort.unwrap_or(0.0),
            })
        };
        Self {
            arms: PerArm::from_fn(joints),
            grippers: PerArm::from_fn(grip),
            governor: s.governor,
        }
    }
}

/// Streams each limb's setpoints until shutdown, its arm's and its gripper's each on
/// its own steps of `command_period` on the instance's `clock`.
pub async fn run(
    runner: Arc<NodeRunner>,
    clock: PeppyClock,
    command_period: Duration,
    token: CancellationToken,
    frame_rx: watch::Receiver<CommandFrame>,
) {
    // A failed publisher declaration leaves the node serving UI/health but unable to
    // command anything, so cancel the node to restart it rather than returning quietly.
    // One publisher per pairing slot; publishing while unbound is a legal no-op,
    // so a monitor-only deployment simply streams nothing.
    let (left_arm_pub, right_arm_pub, left_gripper_pub, right_gripper_pub) = match tokio::try_join!(
        left_arm::joint_setpoints::declare_publisher(&runner),
        right_arm::joint_setpoints::declare_publisher(&runner),
        left_gripper::gripper_setpoints::declare_publisher(&runner),
        right_gripper::gripper_setpoints::declare_publisher(&runner),
    ) {
        Ok(pubs) => pubs,
        Err(e) => {
            error!("declare pairing setpoint publishers: {e}");
            return token.cancel();
        }
    };
    let publishers = PerArm::new([
        (left_arm_pub, left_gripper_pub),
        (right_arm_pub, right_gripper_pub),
    ]);
    let governor_pub = match governor_control::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => {
            error!("declare governor_control publisher: {e}");
            return token.cancel();
        }
    };

    let mut tasks = tokio::task::JoinSet::new();

    // Governor controls: a latched setting. The topic retains the newest
    // message, so a backbone that starts later reads the setting in force
    // and the operator need not touch a control to resend it.
    tasks.spawn(stream_governor_control(
        governor_pub,
        frame_rx.clone(),
        token.clone(),
    ));
    let steps = || {
        clock
            .steps(command_period)
            .expect("Launch::parse's period_from_hz refuses a zero period")
    };
    for (arm, (arm_pub, gripper_pub)) in PerArm::<(), ARMS>::ids().zip(publishers) {
        // Arm: stream the 7-joint setpoint while enabled (None in the frame =
        // disabled). Velocities and efforts stay empty: the backbone shapes its
        // own velocity feedforward over the governed stream.
        let build_arm = BUILD_ARM_SETPOINT[arm];
        let arm_rx = frame_rx.clone();
        let mut arm_steps = steps();
        tasks.spawn(stream_setpoints(
            SetpointPublisher(arm_pub),
            async move || arm_steps.next_step().await,
            cancelled(token.clone()),
            Limb::Arm.name_of(arm).to_owned(),
            move || {
                let joints = arm_rx.borrow().arms[arm]?;
                Some(
                    peppygen::clock::now()
                        .and_then(|timestamp| {
                            build_arm(timestamp, joints.to_vec(), Vec::new(), Vec::new())
                        })
                        .map_err(|e| e.to_string()),
                )
            },
        ));
        // Gripper: stream the opening fraction and the operator's effort cap
        // while enabled (mirror of the arm stream above).
        let build_gripper = BUILD_GRIPPER_SETPOINT[arm];
        let gripper_rx = frame_rx.clone();
        let mut gripper_steps = steps();
        tasks.spawn(stream_setpoints(
            SetpointPublisher(gripper_pub),
            async move || gripper_steps.next_step().await,
            cancelled(token.clone()),
            Limb::Gripper.name_of(arm).to_owned(),
            move || {
                let frame = gripper_rx.borrow().grippers[arm]?;
                Some(
                    peppygen::clock::now()
                        .and_then(|timestamp| {
                            build_gripper(timestamp, frame.opening, frame.max_effort)
                        })
                        .map_err(|e| e.to_string()),
                )
            },
        ));
    }
    // join_next surfaces tasks in completion order, so a panicked stream is seen
    // immediately. A dead channel would silently hold its limb while the node reports
    // healthy, which is worse than a restart: cancel the node.
    while let Some(result) = tasks.join_next().await {
        if let Err(e) = result {
            error!("command stream task died: {e}; cancelling the node");
            token.cancel();
        }
    }
}

/// Publish the operator's governor controls whenever they change, until
/// shutdown.
///
/// The first frame always goes out, so the retained message exists before
/// the operator touches anything. A frame that repeats the setting in force
/// publishes nothing: each message is a change the backbone governs by until
/// the next, and the topic holds the last one for whoever subscribes later.
async fn stream_governor_control(
    publisher: TopicPublisher,
    mut frame_rx: watch::Receiver<CommandFrame>,
    token: CancellationToken,
) {
    let mut sent: Option<GovernorSettings> = None;
    let publish_failures = ReportOnce::default();
    loop {
        let governor = frame_rx.borrow_and_update().governor;
        if !sent
            .as_ref()
            .is_some_and(|last| last.same_setting(&governor))
        {
            let built = governor_control::build_message(
                governor.collision_enabled,
                governor.d_stop,
                governor.d_safe,
                governor.max_stream_ee_velocity_m_s,
                governor.max_gripper_rate_frac_s,
            )
            .map_err(|e| e.to_string());
            let result = match built {
                Ok(msg) => publisher.publish(msg).await.map_err(|e| e.to_string()),
                Err(e) => Err(e),
            };
            match result {
                // Only a delivered setting is recorded, so a failed publish
                // is sent again on the next frame.
                Ok(()) => {
                    sent = Some(governor);
                    publish_failures.clear();
                }
                Err(e) => {
                    if publish_failures.first_of_run() {
                        error!("governor control publish failing: {e}");
                    }
                }
            }
        }
        tokio::select! {
            _ = token.cancelled() => return,
            changed = frame_rx.changed() => {
                if changed.is_err() {
                    return;
                }
            }
        }
    }
}

/// One pairing slot's publisher, as the sink of its setpoint stream.
struct SetpointPublisher(TopicPublisher);

impl SetpointSink for SetpointPublisher {
    type Message = Payload;

    async fn send(&self, message: Payload) -> Result<(), String> {
        self.0.publish(message).await.map_err(|e| e.to_string())
    }
}

/// Resolves once `token` is cancelled.
async fn cancelled(token: CancellationToken) {
    token.cancelled().await;
}
