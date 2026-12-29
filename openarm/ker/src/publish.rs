//! Always-on command publisher, the same shape as the commander's: for each
//! arm, one task streams the arm setpoint at command_rate_hz on that limb's
//! joint_link slot and one streams the commanded gripper opening on its
//! gripper_link slot (the slot is the limb, so no id demux), each stamped
//! with the time the reader received its frame; the backbone governs
//! everything before it reaches a motor. A step publishes nothing
//! when the newest sample is missing or stale, or its arm is not engaged, so
//! that limb holds at its last governed setpoints: skipping is the deadman. Re-publishing an
//! unchanged sample every step keeps the stream trivially fresh for a backbone
//! that starts mid-session. A vacant slot has no task.
//!
//! Each limb's stream runs its own publish task on its own steps of the
//! machine's clock, which a leader arm streams on, owning its slot's
//! publisher. Each task publishes on its own step, so no limb's setpoint
//! waits behind another's.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use control_core::setpoint_stream::{SetpointSink, stream_setpoints};
use peppygen::clock::PeppyClock;
use peppygen::emitted_topics::{left_arm, left_gripper, right_arm, right_gripper};
use peppygen::{LinkedPublisher, NodeRunner, ProducerRef, write_access};
use peppylib::Payload;
use peppylib::runtime::CancellationToken;
use robot_description::{ArmId, PerArm};
use tokio::sync::watch;

use crate::reader::KerSample;
use crate::robot::{ARMS, LIMBS};

type BuildJointSetpoint = fn(SystemTime, Vec<f64>, Vec<f64>, Vec<f64>) -> peppygen::Result<Payload>;
type BuildGripperSetpoint = fn(SystemTime, f64, f64) -> peppygen::Result<Payload>;

/// Each arm's setpoint message builder, in place order.
const BUILD_ARM_SETPOINT: PerArm<BuildJointSetpoint, ARMS> = PerArm::new([
    left_arm::joint_setpoints::build_message,
    right_arm::joint_setpoints::build_message,
]);
/// Each gripper's setpoint message builder, in place order.
const BUILD_GRIPPER_SETPOINT: PerArm<BuildGripperSetpoint, ARMS> = PerArm::new([
    left_gripper::gripper_setpoints::build_message,
    right_gripper::gripper_setpoints::build_message,
]);

/// Why the publisher stopped commanding. The supervisor decides what that
/// means for the node; this only reports.
#[derive(Debug, thiserror::Error)]
pub enum PublishFault {
    #[error("declare the setpoint publishers")]
    Declare(#[source] peppygen::Error),

    #[error("a command stream task died")]
    StreamTask(#[source] tokio::task::JoinError),
}

pub async fn run(
    runner: Arc<NodeRunner>,
    rx: watch::Receiver<Option<KerSample>>,
    command_period: Duration,
    stale_timeout: Duration,
    token: CancellationToken,
) -> Result<(), PublishFault> {
    // A failed publisher declaration leaves the node connected to the device
    // but unable to command anything.
    let (left_arm_pub, right_arm_pub, left_gripper_pub, right_gripper_pub) = tokio::try_join!(
        left_arm::joint_setpoints::declare_publisher(&runner),
        right_arm::joint_setpoints::declare_publisher(&runner),
        left_gripper::gripper_setpoints::declare_publisher(&runner),
        right_gripper::gripper_setpoints::declare_publisher(&runner),
    )
    .map_err(PublishFault::Declare)?;
    let arm_sinks = PerArm::new([
        SetpointPublisher::to(
            write_access::left_arm::bound_producer(&runner),
            left_arm_pub,
        ),
        SetpointPublisher::to(
            write_access::right_arm::bound_producer(&runner),
            right_arm_pub,
        ),
    ]);
    let gripper_sinks = PerArm::new([
        SetpointPublisher::to(
            write_access::left_gripper::bound_producer(&runner),
            left_gripper_pub,
        ),
        SetpointPublisher::to(
            write_access::right_gripper::bound_producer(&runner),
            right_gripper_pub,
        ),
    ]);

    let mut tasks = tokio::task::JoinSet::new();
    let limb_steps = || {
        PeppyClock::wall()
            .steps(command_period)
            .expect("parse_config's period_from_hz refuses a zero period")
    };

    // Arm: velocities and efforts stay empty; the backbone shapes its own
    // velocity feedforward over the governed stream.
    for (arm, sink) in PerArm::<(), ARMS>::ids().zip(arm_sinks) {
        let Some(sink) = sink else { continue };
        let build_arm = BUILD_ARM_SETPOINT[arm];
        let sample_rx = rx.clone();
        let mut steps = limb_steps();
        tasks.spawn(stream_setpoints(
            sink,
            async move || steps.next_step().await,
            cancelled(token.clone()),
            LIMBS.arm_name(arm).to_owned(),
            move || {
                let sample = streamable(&sample_rx, stale_timeout, arm)?;
                Some(sample.captured.and_then(|timestamp| {
                    build_arm(
                        timestamp,
                        sample.joints[arm].to_vec(),
                        Vec::new(),
                        Vec::new(),
                    )
                    .map_err(|e| e.to_string())
                }))
            },
        ));
    }
    // Gripper: stream the commanded opening while its arm streams. The KER's
    // trigger carries no effort source: max_effort 0 (no preference) leaves
    // the gripper's own ceiling in charge.
    for (arm, sink) in PerArm::<(), ARMS>::ids().zip(gripper_sinks) {
        let Some(sink) = sink else { continue };
        let build_gripper = BUILD_GRIPPER_SETPOINT[arm];
        let sample_rx = rx.clone();
        let mut steps = limb_steps();
        tasks.spawn(stream_setpoints(
            sink,
            async move || steps.next_step().await,
            cancelled(token.clone()),
            LIMBS.gripper_name(arm).to_owned(),
            move || {
                let sample = streamable(&sample_rx, stale_timeout, arm)?;
                Some(sample.captured.and_then(|timestamp| {
                    build_gripper(timestamp, sample.gripper_openings[arm], 0.0)
                        .map_err(|e| e.to_string())
                }))
            },
        ));
    }
    // join_next surfaces tasks in completion order, so a panicked stream is
    // seen immediately. A dead channel would silently hold its limb while the
    // node reports healthy, which is worse than a restart.
    while let Some(result) = tasks.join_next().await {
        result.map_err(PublishFault::StreamTask)?;
    }
    // With every slot vacant there is no stream, and the end of this function
    // is the end of the node.
    token.cancelled().await;
    Ok(())
}

/// The newest sample if `arm` should stream: present, that arm engaged, and
/// fresher than the stale timeout. `None` skips the step, which holds the limb.
fn streamable(
    rx: &watch::Receiver<Option<KerSample>>,
    stale_timeout: Duration,
    arm: ArmId,
) -> Option<KerSample> {
    let sample = rx.borrow().clone()?;
    (sample.engaged[arm] && sample.received_at.elapsed() < stale_timeout).then_some(sample)
}

/// The sink of one limb's setpoint stream: the device linked to its slot,
/// which takes a setpoint while this node has the write access to it.
struct SetpointPublisher {
    device: ProducerRef,
    publisher: LinkedPublisher,
}

impl SetpointPublisher {
    /// `None` for a vacant slot.
    fn to(device: Option<&ProducerRef>, publisher: LinkedPublisher) -> Option<Self> {
        device.cloned().map(|device| Self { device, publisher })
    }
}

impl SetpointSink for SetpointPublisher {
    type Message = Payload;

    async fn send(&self, message: Payload) -> Result<(), String> {
        self.publisher
            .publish(&self.device, message)
            .await
            .map_err(|e| e.to_string())
    }
}

/// Resolves once `token` is cancelled.
async fn cancelled(token: CancellationToken) {
    token.cancelled().await;
}

#[cfg(test)]
mod tests {
    use std::time::{Instant, UNIX_EPOCH};

    use peppygen::fixtures::harness::{Config, Harness, Mocks};
    use peppylib::testing::HarnessClock;
    use peppylib::write_access::WriteAccess;
    use tokio::sync::oneshot;

    use super::*;
    use crate::engage::fixtures::{BOTH_ENGAGED, STALE};
    use crate::node::fixtures::params;
    use crate::robot::ARM_DOF;
    use crate::robot::fixtures::{LEFT, RIGHT};

    const RIGHT_ENGAGED: PerArm<bool, ARMS> = PerArm::new([false, true]);
    /// Distinguishable per arm, so a swapped accessor cannot pass.
    const LEFT_OPENING: f64 = 0.25;
    const RIGHT_OPENING: f64 = 0.75;
    const LEFT_JOINTS: [f64; ARM_DOF] = [0.1; ARM_DOF];
    const RIGHT_JOINTS: [f64; ARM_DOF] = [0.2; ARM_DOF];

    /// The command period of [`params`]' 100 Hz.
    const COMMAND_PERIOD: Duration = Duration::from_millis(10);
    /// A stale window longer than the test, so its one sample streams throughout.
    const NEVER_STALE: Duration = Duration::from_secs(3600);
    /// When a test sample's frame was received, and the instance's clock's one
    /// tick after it, at which the clock then stands.
    const CAPTURED_AT_NS: u64 = 1_000_000_000_000;
    const STANDING_AT_NS: u64 = CAPTURED_AT_NS + 5_000_000;
    /// The setpoints read while the instance's clock stands.
    const SETPOINTS: usize = 5;
    /// How long the test waits for each setpoint.
    const SETPOINT_BUDGET: Duration = Duration::from_secs(10);

    fn sample(engaged: PerArm<bool, ARMS>, age: Duration) -> KerSample {
        KerSample {
            joints: PerArm::new([LEFT_JOINTS, RIGHT_JOINTS]),
            gripper_openings: PerArm::new([LEFT_OPENING, RIGHT_OPENING]),
            engaged,
            received_at: Instant::now() - age,
            captured: Ok(UNIX_EPOCH + Duration::from_nanos(CAPTURED_AT_NS)),
        }
    }

    #[test]
    fn streams_only_fresh_samples_for_an_engaged_arm() {
        let (tx, rx) = watch::channel(None);
        assert!(streamable(&rx, STALE, RIGHT).is_none(), "no sample yet");

        tx.send(Some(sample(RIGHT_ENGAGED, Duration::ZERO)))
            .unwrap();
        assert!(streamable(&rx, STALE, RIGHT).is_some());
        assert!(
            streamable(&rx, STALE, LEFT).is_none(),
            "an unengaged arm holds"
        );

        tx.send(Some(sample(RIGHT_ENGAGED, STALE))).unwrap();
        assert!(streamable(&rx, STALE, RIGHT).is_none(), "stale holds");

        tx.send(None).unwrap();
        assert!(streamable(&rx, STALE, RIGHT).is_none(), "device loss holds");
    }

    #[test]
    fn the_stale_window_holds_at_its_own_edge() {
        let (tx, rx) = watch::channel(None);
        tx.send(Some(sample(
            BOTH_ENGAGED,
            STALE - Duration::from_millis(100),
        )))
        .unwrap();
        assert!(
            streamable(&rx, STALE, LEFT).is_some(),
            "inside the window still streams"
        );

        tx.send(Some(sample(
            BOTH_ENGAGED,
            STALE + Duration::from_millis(100),
        )))
        .unwrap();
        assert!(
            streamable(&rx, STALE, LEFT).is_none(),
            "past the window holds"
        );
    }

    #[test]
    fn each_arm_reads_its_own_values() {
        let (tx, rx) = watch::channel(None);
        tx.send(Some(sample(BOTH_ENGAGED, Duration::ZERO))).unwrap();
        let left = streamable(&rx, STALE, LEFT).expect("engaged");
        let right = streamable(&rx, STALE, RIGHT).expect("engaged");
        assert_eq!(left.gripper_openings[LEFT], LEFT_OPENING);
        assert_eq!(right.gripper_openings[RIGHT], RIGHT_OPENING);
        assert_eq!(left.joints[LEFT], LEFT_JOINTS);
        assert_eq!(right.joints[RIGHT], RIGHT_JOINTS);
    }

    /// A node under `config` that streams the samples of `samples`.
    async fn start(
        config: Config,
        samples: watch::Receiver<Option<KerSample>>,
    ) -> peppygen::Result<(Harness, Mocks)> {
        Harness::start_with(
            Config {
                parameters: Some(params()),
                ..config
            },
            move |_parameters, runner| async move {
                peppygen::clock::init(&runner).await?;
                let token = runner.cancellation_token().clone();
                tokio::spawn(run(runner, samples, COMMAND_PERIOD, NEVER_STALE, token));
                Ok(())
            },
        )
        .await
    }

    /// The setpoint `next` gives, which the stream owes within the budget.
    async fn setpoint<T>(
        next: impl Future<Output = peppygen::Result<Option<T>>>,
    ) -> peppygen::Result<T> {
        let setpoint = tokio::time::timeout(SETPOINT_BUDGET, next)
            .await
            .expect("an engaged arm streams")?;
        Ok(setpoint.expect("the setpoint subscription is open"))
    }

    // The KER streams on the machine's clock: while the instance's clock
    // stands at its first tick, an engaged arm streams on, each setpoint stamped
    // with the time its frame was received, before that tick.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_engaged_arm_streams_its_captures_while_the_instance_clock_stands_still()
    -> peppygen::Result<()> {
        let (_, samples) = watch::channel(Some(sample(BOTH_ENGAGED, Duration::ZERO)));
        let on_simulated_time = Config {
            clock: HarnessClock::Consumer,
            ..Config::default()
        };
        let (harness, mocks) = start(on_simulated_time, samples).await?;
        let mut left_arm = mocks.deps.left_arm.expect("linked");

        harness.clock.tick(STANDING_AT_NS).await?;
        for _ in 0..SETPOINTS {
            let (_, setpoint) = setpoint(left_arm.joint_setpoints.next()).await?;
            assert_eq!(
                setpoint.timestamp,
                UNIX_EPOCH + Duration::from_nanos(CAPTURED_AT_NS),
                "a setpoint is stamped with its frame's capture"
            );
        }
        harness.shutdown().await
    }

    // The left arm has no backbone as the KER starts to stream: the right arm
    // streams all the same, and the left one under the turn of its link as
    // soon as that link is up.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_arm_streams_as_soon_as_its_link_is_up() -> peppygen::Result<()> {
        let (sample_tx, samples) = watch::channel(None);
        let (harness, mocks) = start(Config::default(), samples).await?;
        let mut left_arm = mocks.deps.left_arm.expect("linked");
        let mut right_arm = mocks.deps.right_arm.expect("linked");
        left_arm.device.free().await;

        sample_tx.send_replace(Some(sample(BOTH_ENGAGED, Duration::ZERO)));
        let (_, right) = setpoint(right_arm.joint_setpoints.next()).await?;
        assert_eq!(right.positions, RIGHT_JOINTS);

        left_arm
            .device
            .link(
                &harness.node_producer_ref(),
                "left_arm",
                WriteAccess::WhileLinked,
            )
            .await?;
        let (turn, left) = setpoint(left_arm.joint_setpoints.next()).await?;
        assert_eq!(Some(turn), left_arm.device.turn());
        assert_eq!(left.positions, LEFT_JOINTS);
        harness.shutdown().await
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn one_side_streams_with_the_slots_of_the_other_vacant() -> peppygen::Result<()> {
        let (_, samples) = watch::channel(Some(sample(BOTH_ENGAGED, Duration::ZERO)));
        let right_alone = Config {
            left_arm_vacant: true,
            left_gripper_vacant: true,
            ..Config::default()
        };
        let (harness, mocks) = start(right_alone, samples).await?;
        let mut right_arm = mocks.deps.right_arm.expect("linked");
        let mut right_gripper = mocks.deps.right_gripper.expect("linked");

        let (_, arm) = setpoint(right_arm.joint_setpoints.next()).await?;
        assert_eq!(arm.positions, RIGHT_JOINTS);
        let (_, gripper) = setpoint(right_gripper.gripper_setpoints.next()).await?;
        assert_eq!(gripper.opening, RIGHT_OPENING);
        harness.shutdown().await
    }

    // The end of the publisher ends the node, so with nothing to drive it
    // waits for the node's own end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn with_every_slot_vacant_the_publisher_ends_only_once_cancelled() -> peppygen::Result<()>
    {
        let all_vacant = Config {
            parameters: Some(params()),
            left_arm_vacant: true,
            left_gripper_vacant: true,
            right_arm_vacant: true,
            right_gripper_vacant: true,
            ..Config::default()
        };
        let (runner_tx, runner_rx) = oneshot::channel();
        let (harness, _mocks) = Harness::start_with(all_vacant, |_parameters, runner| async move {
            let _ = runner_tx.send(runner);
            Ok(())
        })
        .await?;
        let runner = runner_rx.await.expect("the setup ran");

        let token = CancellationToken::new();
        let (_, samples) = watch::channel(None);
        let publisher = run(runner, samples, COMMAND_PERIOD, NEVER_STALE, token.clone());
        let ended_once_cancelled = async {
            publisher.await.expect("no stream died");
            token.is_cancelled()
        };
        let (ended_once_cancelled, ()) = tokio::join!(ended_once_cancelled, async {
            token.cancel();
        });
        assert!(ended_once_cancelled);
        harness.shutdown().await
    }
}
