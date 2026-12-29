//! Stream plumbing for the `arm` slot, which implements joint_link: a listener
//! that keeps the latest governed setpoint of the arm's writer in a watch channel
//! for the control loop, and the publisher through which the control loop sends
//! each measured joint state it reads to every consumer, with a writer or without
//! one. Both run for the life of the node.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::latched_log::LatchedLog;
use control_core::receiving::receive;
use control_core::throttle::Throttle;
use openarm_can::{ARM_DOF, ArmState};
use peppygen::consumed_topics::arm::joint_setpoints;
use peppygen::emitted_topics::arm::joint_states;
use peppygen::{NodeRunner, Turn};
use peppylib::TopicPublisher;
use peppylib::runtime::CancellationToken;
use srs_model::JointVec;
use tokio::sync::watch;
use tracing::{error, warn};

use crate::health::HealthSample;

/// At most one reject warning in this window, so a persistently malformed
/// setpoint stream is visible in the log without flooding it at the stream
/// rate. Every bad message still clears the target; only the warn throttles.
const REJECT_WARN_PERIOD: Duration = Duration::from_secs(1);

/// The latest governed setpoint for this arm: the position/velocity the MIT loop
/// tracks. Produced by the backbone, already collision-governed and rate-limited.
#[derive(Clone, Copy)]
pub struct GovernedSetpoint {
    pub q_des: JointVec,
    pub dq_des: JointVec,
    /// When it arrived, which tells the control loop how long the stream has been silent.
    pub received: Instant,
}

/// The control loop's connections to the streams: the inbound governed
/// setpoint (latest), the publisher of each measured joint state, and the
/// health channel feeding its publisher.
pub struct StreamWiring {
    pub governed: watch::Receiver<Option<GovernedSetpoint>>,
    pub states: StatePublisher,
    pub health: watch::Sender<Option<HealthSample>>,
}

/// The `joint_states` publisher, through which the control loop sends each measured
/// joint state in the tick that reads it.
pub struct StatePublisher {
    publisher: TopicPublisher,
    publish_warn: LatchedLog,
}

impl StatePublisher {
    /// Declares the publisher on the `arm` slot.
    pub async fn declare(runner: &NodeRunner) -> peppygen::Result<Self> {
        Ok(Self {
            publisher: joint_states::declare_publisher(runner).await?,
            publish_warn: LatchedLog::warn("joint_states publish"),
        })
    }

    /// Publishes `state`, stamped with `captured`, the time of the receive pass
    /// that read it, when every motor's state frame decoded in that pass. A pass
    /// in which a motor stayed silent publishes nothing, so each message holds
    /// one capture of every joint, and a silent bus sends none.
    pub async fn publish(&self, state: &ArmState, captured: peppygen::Result<SystemTime>) {
        if state.passes_since_state.iter().any(|&passes| passes > 0) {
            return;
        }
        let published = async {
            let joints = joint_states::build_message(
                captured?,
                state.positions.to_vec(),
                state.velocities.to_vec(),
                state.torques.to_vec(),
            )?;
            self.publisher.publish(joints).await
        }
        .await;
        match published {
            Ok(()) => self.publish_warn.success(),
            Err(e) => self.publish_warn.failure(e),
        }
    }
}

/// Receive the `joint_setpoints` of the arm's writer until the subscription
/// closes or `token` cancels, folding each message into `latest` via
/// [`apply_setpoint`]. The end of a turn leaves `latest` as it is, so the arm
/// holds its last target until the first setpoint of the next turn. One held
/// subscription, looped: no re-subscribe gap, so a setpoint is never dropped
/// between receives.
pub async fn run_governed_setpoint_listener(
    runner: Arc<NodeRunner>,
    latest: watch::Sender<Option<GovernedSetpoint>>,
    token: CancellationToken,
) {
    let mut subscription = match joint_setpoints::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("joint_setpoints subscribe: {e}"),
    };
    let mut reject_warn = Throttle::new(REJECT_WARN_PERIOD);
    receive(
        "joint_setpoints",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(turn, msg)| {
            apply_setpoint(&latest, &mut reject_warn, &turn, &msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Fold one setpoint received in `turn` into the watch: publish it when it parses,
/// otherwise clear the target (so the control loop holds the measured pose
/// rather than tracking a stale target) and warn with the reason. A setpoint whose
/// turn ended changes nothing, whether it parses or not.
fn apply_setpoint(
    latest: &watch::Sender<Option<GovernedSetpoint>>,
    reject_warn: &mut Throttle,
    turn: &Turn,
    msg: &joint_setpoints::Message,
) {
    let target = parse_setpoint(msg);
    let Some(permit) = turn.try_apply() else {
        return;
    };
    latest.send_replace(target.as_ref().ok().copied());
    drop(permit);
    if let Err(reason) = target
        && reject_warn.admit()
    {
        warn!("joint_setpoints: clearing target: {reason}");
    }
}

/// Parse a wire setpoint into a governed target: exactly [`ARM_DOF`] positions
/// and velocities, all finite, and no efforts. Inbound efforts are rejected
/// outright because an ungoverned torque feedforward would bypass the
/// backbone's collision governor.
fn parse_setpoint(msg: &joint_setpoints::Message) -> Result<GovernedSetpoint, String> {
    let q_des: JointVec = msg
        .positions
        .as_slice()
        .try_into()
        .map_err(|_| format!("expected {ARM_DOF} positions, got {}", msg.positions.len()))?;
    let dq_des: JointVec = msg.velocities.as_slice().try_into().map_err(|_| {
        format!(
            "expected {ARM_DOF} velocities, got {}",
            msg.velocities.len()
        )
    })?;
    if !msg.efforts.is_empty() {
        return Err(format!(
            "rejected {} efforts (torque feedforward would bypass the governor)",
            msg.efforts.len()
        ));
    }
    if !q_des.iter().chain(dq_des.iter()).all(|v| v.is_finite()) {
        return Err("non-finite values".to_string());
    }
    Ok(GovernedSetpoint {
        q_des,
        dq_des,
        received: Instant::now(),
    })
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use peppygen::WriteAccess;
    use peppygen::fixtures::consumed_topics::arm::joint_setpoints::Publisher;
    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::testing::{HarnessClock, MockTurns};

    use super::*;
    use crate::node::fixtures::params;

    /// The instance's clock at the first capture, and between captures.
    const FIRST_CAPTURE_NS: u64 = 1_000_000_000_000;
    const PASS_NS: u64 = 10_000_000;
    /// How far the clock moves between a capture and its publish.
    const PUBLISH_LAG_NS: u64 = 4_000_000;
    /// How long the tests wait for each message.
    const MESSAGE_BUDGET: Duration = Duration::from_secs(10);
    /// The motor that stays silent in one pass.
    const SILENT_JOINT: usize = 3;

    fn setpoint_msg(
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>,
    ) -> joint_setpoints::Message {
        joint_setpoints::Message {
            timestamp: SystemTime::now(),
            positions,
            velocities,
            efforts,
        }
    }

    /// A setpoint with every joint at `position`, at rest.
    fn rest_at(position: f64) -> joint_setpoints::Message {
        setpoint_msg(vec![position; ARM_DOF], vec![0.0; ARM_DOF], vec![])
    }

    /// What `msg` makes of a valid target, both of one turn.
    async fn after_a_valid_target(msg: joint_setpoints::Message) -> Option<GovernedSetpoint> {
        let (tx, rx) = watch::channel(None);
        let turn = MockTurns::default().start("writer").await;
        apply(&tx, &turn, &rest_at(0.1));
        assert!(rx.borrow().is_some(), "valid setpoint should be published");
        apply(&tx, &turn, &msg);
        *rx.borrow()
    }

    fn apply(
        latest: &watch::Sender<Option<GovernedSetpoint>>,
        turn: &Turn,
        msg: &joint_setpoints::Message,
    ) {
        apply_setpoint(latest, &mut Throttle::new(REJECT_WARN_PERIOD), turn, msg);
    }

    /// The position every joint is driven to.
    fn target_of(latest: &watch::Receiver<Option<GovernedSetpoint>>) -> Option<JointVec> {
        latest.borrow().map(|setpoint| setpoint.q_des)
    }

    #[tokio::test]
    async fn a_valid_setpoint_replaces_the_target() {
        let target = after_a_valid_target(rest_at(0.2))
            .await
            .expect("valid 7/7/empty setpoint is published");
        assert_eq!(target.q_des, [0.2; ARM_DOF]);
        assert_eq!(target.dq_des, [0.0; ARM_DOF]);
    }

    #[tokio::test]
    async fn a_setpoint_that_does_not_parse_clears_the_target_until_a_valid_one() {
        let mut bad_position = vec![0.0; ARM_DOF];
        bad_position[0] = f64::NAN;
        let mut bad_velocity = vec![0.0; ARM_DOF];
        bad_velocity[3] = f64::INFINITY;
        let valid = || vec![0.0; ARM_DOF];
        let cases = [
            (
                "a non-finite position",
                setpoint_msg(bad_position, valid(), vec![]),
            ),
            (
                "a non-finite velocity",
                setpoint_msg(valid(), bad_velocity, vec![]),
            ),
            (
                "short positions",
                setpoint_msg(vec![0.1; ARM_DOF - 1], valid(), vec![]),
            ),
            (
                "long velocities",
                setpoint_msg(valid(), vec![0.0; ARM_DOF + 1], vec![]),
            ),
            // Effort feedforward is ungoverned torque, so any efforts entry is
            // rejected even when positions and velocities are well-formed.
            ("an effort", setpoint_msg(valid(), valid(), vec![0.5])),
        ];
        for (case, msg) in cases {
            assert!(after_a_valid_target(msg).await.is_none(), "{case}");
        }
    }

    // The pause is between the receipt of a setpoint and its use.
    #[tokio::test]
    async fn a_setpoint_paused_across_a_change_of_writer_changes_nothing() {
        let (tx, rx) = watch::channel(None);
        let turns = MockTurns::default();
        let first = turns.start("first").await;
        apply(&tx, &first, &rest_at(0.1));
        let paused = [rest_at(0.9), rest_at(f64::NAN)];

        let second = turns.start("second").await;
        for late in &paused {
            apply(&tx, &first, late);
            assert_eq!(target_of(&rx), Some([0.1; ARM_DOF]), "before a setpoint");
        }
        apply(&tx, &second, &rest_at(0.2));
        for late in &paused {
            apply(&tx, &first, late);
            assert_eq!(target_of(&rx), Some([0.2; ARM_DOF]), "after a setpoint");
        }
    }

    /// The position of the next target the listener gives the control loop.
    async fn next_target(
        latest: &mut watch::Receiver<Option<GovernedSetpoint>>,
    ) -> Option<JointVec> {
        tokio::time::timeout(MESSAGE_BUDGET, latest.changed())
            .await
            .expect("the setpoint reaches the control loop")
            .expect("the listener runs");
        latest.borrow_and_update().map(|setpoint| setpoint.q_des)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_target_outlives_its_turn_until_the_first_setpoint_of_the_next()
    -> peppygen::Result<()> {
        let (harness, _mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                ..Config::default()
            },
            |_parameters, _runner| async { Ok(()) },
        )
        .await?;
        let (tx, mut latest) = watch::channel(None);
        let token = CancellationToken::new();
        let listener = tokio::spawn(run_governed_setpoint_listener(
            harness.node_runner().clone(),
            tx,
            token.clone(),
        ));
        let arm = &harness.devices.arm;
        let first = arm.writer_as("first", WriteAccess::OnDemand).await?;
        let second = arm.writer_as("second", WriteAccess::OnDemand).await?;
        let of_first = Publisher::declare(&first).await?;
        let of_second = Publisher::declare(&second).await?;

        let grant = first.acquire().await?;
        of_first.publish(&rest_at(0.1)).await?;
        assert_eq!(next_target(&mut latest).await, Some([0.1; ARM_DOF]));

        let ended = grant.turn();
        grant.release().await;
        let _grant = second.acquire().await?;
        for late in [rest_at(0.9), rest_at(f64::NAN)] {
            of_first.publish_in_turn(ended, &late).await?;
        }
        assert_eq!(target_of(&latest), Some([0.1; ARM_DOF]));
        of_second.publish(&rest_at(0.2)).await?;
        assert_eq!(next_target(&mut latest).await, Some([0.2; ARM_DOF]));

        token.cancel();
        listener.await.expect("the listener ends at the cancel");
        assert_eq!(target_of(&latest), Some([0.2; ARM_DOF]));
        harness.shutdown().await
    }

    /// A receive pass's state with every joint at `position`, in which every
    /// motor's state frame decoded.
    fn read_whole(position: f64) -> ArmState {
        ArmState {
            positions: [position; ARM_DOF],
            ..ArmState::default()
        }
    }

    /// [`read_whole`] with one motor silent since the pass before.
    fn read_with_a_silent_motor(position: f64) -> ArmState {
        let mut state = read_whole(position);
        state.passes_since_state[SILENT_JOINT] = 1;
        state
    }

    // Each pass's state goes out once, in order, stamped with the time the pass
    // read it while the clock moves on before the publish, and a pass with a
    // silent motor sends nothing: the state after it is the next on the wire. No
    // node is linked to the arm.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_whole_read_is_published_once_in_order_stamped_at_its_capture()
    -> peppygen::Result<()> {
        let (mut harness, _mocks) = Harness::start_with(
            Config {
                parameters: Some(params()),
                clock: HarnessClock::Consumer,
                ..Config::default()
            },
            |_parameters, runner| async move { peppygen::clock::init(&runner).await.map(drop) },
        )
        .await?;
        let states = StatePublisher::declare(harness.node_runner()).await?;
        let passes = [
            read_whole(0.1),
            read_with_a_silent_motor(0.2),
            read_whole(0.3),
            read_whole(0.4),
        ];
        let capture_ns = |pass: usize| FIRST_CAPTURE_NS + pass as u64 * PASS_NS;
        for (pass, state) in passes.iter().enumerate() {
            harness.clock.tick(capture_ns(pass)).await?;
            let captured = peppygen::clock::now();
            harness
                .clock
                .tick(capture_ns(pass) + PUBLISH_LAG_NS)
                .await?;
            states.publish(state, captured).await;
        }

        // Every pass but the one with a silent motor, in order.
        for pass in [0, 2, 3] {
            let next = harness.emitted.arm_joint_states.next();
            let message = tokio::time::timeout(MESSAGE_BUDGET, next)
                .await
                .expect("each whole read is published")?
                .expect("the state subscription is open");
            assert_eq!(message.positions, passes[pass].positions, "pass {pass}");
            assert_eq!(
                message.timestamp,
                UNIX_EPOCH + Duration::from_nanos(capture_ns(pass)),
                "pass {pass} is stamped at its capture"
            );
        }
        assert_eq!(harness.devices.arm.writer(), None);
        harness.shutdown().await
    }
}
