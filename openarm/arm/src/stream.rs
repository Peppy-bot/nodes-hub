//! Stream plumbing for the real-arm follower: a listener that keeps the latest
//! governed setpoint from the paired backbone (the `backbone` slot of joint_link)
//! in a watch channel for the control loop, and the publisher through which the
//! control loop sends each measured joint state it reads to the paired backbone
//! on the pairing's `joint_states` (the exclusive command loop the governor
//! anchors on; any monitor observes the pairing). All run for the life of the
//! node.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::latched_log::LatchedLog;
use control_core::receiving::receive;
use control_core::throttle::Throttle;
use openarm_can::{ARM_DOF, ArmState};
use peppygen::NodeRunner;
use peppygen::paired_topics::backbone;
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

/// The pairing's `joint_states` publisher, through which the control loop sends
/// each measured joint state in the tick that reads it.
pub struct StatePublisher {
    publisher: TopicPublisher,
    publish_warn: LatchedLog,
}

impl StatePublisher {
    /// Declares the publisher on the pairing with the backbone.
    pub async fn declare(runner: &NodeRunner) -> peppygen::Result<Self> {
        Ok(Self {
            publisher: backbone::joint_states::declare_publisher(runner).await?,
            publish_warn: LatchedLog::warn("paired state publish"),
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
            let joints = backbone::joint_states::build_message(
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

/// Receive the paired backbone's `joint_setpoints` until the subscription
/// closes or `token` cancels, folding each message into `latest` via
/// [`apply_setpoint`]. The slot delivers only the paired peer's messages, so
/// there is no arm_id filter; subscribing while unpaired is legal (the slot
/// stays silent until a backbone pairs). One held subscription, looped: no
/// re-subscribe gap, so a setpoint is never dropped between receives.
pub async fn run_governed_setpoint_listener(
    runner: Arc<NodeRunner>,
    latest: watch::Sender<Option<GovernedSetpoint>>,
    token: CancellationToken,
) {
    let mut subscription = match backbone::joint_setpoints::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("joint_setpoints subscribe: {e}"),
    };
    let mut reject_warn = Throttle::new(REJECT_WARN_PERIOD);
    receive(
        "joint_setpoints",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(_, msg)| {
            apply_setpoint(&latest, &mut reject_warn, &msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Fold one received setpoint into the watch: publish it when it parses,
/// otherwise clear the target (so the control loop holds the measured pose
/// rather than tracking a stale target) and warn with the reason.
fn apply_setpoint(
    latest: &watch::Sender<Option<GovernedSetpoint>>,
    reject_warn: &mut Throttle,
    msg: &backbone::joint_setpoints::Message,
) {
    match parse_setpoint(msg) {
        Ok(setpoint) => {
            latest.send_replace(Some(setpoint));
        }
        Err(reason) => {
            if reject_warn.admit() {
                warn!("joint_setpoints: clearing target: {reason}");
            }
            latest.send_replace(None);
        }
    }
}

/// Parse a wire setpoint into a governed target: exactly [`ARM_DOF`] positions
/// and velocities, all finite, and no efforts. Inbound efforts are rejected
/// outright because an ungoverned torque feedforward would bypass the
/// backbone's collision governor.
fn parse_setpoint(msg: &backbone::joint_setpoints::Message) -> Result<GovernedSetpoint, String> {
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

    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::testing::HarnessClock;

    use super::*;
    use crate::node::fixtures::params;

    /// The instance's clock at the first capture, and between captures.
    const FIRST_CAPTURE_NS: u64 = 1_000_000_000_000;
    const PASS_NS: u64 = 10_000_000;
    /// How far the clock moves between a capture and its publish.
    const PUBLISH_LAG_NS: u64 = 4_000_000;
    /// How long the test waits for each state.
    const STATE_BUDGET: Duration = Duration::from_secs(10);
    /// The motor that stays silent in one pass.
    const SILENT_JOINT: usize = 3;

    fn setpoint_msg(
        positions: Vec<f64>,
        velocities: Vec<f64>,
        efforts: Vec<f64>,
    ) -> backbone::joint_setpoints::Message {
        backbone::joint_setpoints::Message {
            timestamp: SystemTime::now(),
            positions,
            velocities,
            efforts,
        }
    }

    fn valid_msg() -> backbone::joint_setpoints::Message {
        setpoint_msg(vec![0.1; ARM_DOF], vec![0.0; ARM_DOF], vec![])
    }

    #[test]
    fn valid_setpoint_publishes_the_target() {
        let (tx, rx) = watch::channel::<Option<GovernedSetpoint>>(None);
        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        let target = rx.borrow().expect("valid 7/7/empty setpoint is published");
        assert_eq!(target.q_des, [0.1; ARM_DOF]);
        assert_eq!(target.dq_des, [0.0; ARM_DOF]);
    }

    #[test]
    fn non_finite_setpoint_clears_the_target() {
        let (tx, rx) = watch::channel::<Option<GovernedSetpoint>>(None);
        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        assert!(rx.borrow().is_some(), "valid setpoint should be published");
        // A non-finite value in either positions or velocities clears the target so
        // the control loop holds; a valid setpoint after a clear republishes.
        let mut bad_pos = vec![0.0; ARM_DOF];
        bad_pos[0] = f64::NAN;
        apply_setpoint(
            &tx,
            &mut Throttle::new(REJECT_WARN_PERIOD),
            &setpoint_msg(bad_pos, vec![0.0; ARM_DOF], vec![]),
        );
        assert!(
            rx.borrow().is_none(),
            "non-finite position must clear the target"
        );

        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        assert!(
            rx.borrow().is_some(),
            "valid setpoint must republish after a clear"
        );
        let mut bad_vel = vec![0.0; ARM_DOF];
        bad_vel[3] = f64::INFINITY;
        apply_setpoint(
            &tx,
            &mut Throttle::new(REJECT_WARN_PERIOD),
            &setpoint_msg(vec![0.1; ARM_DOF], bad_vel, vec![]),
        );
        assert!(
            rx.borrow().is_none(),
            "non-finite velocity must clear the target"
        );
    }

    #[test]
    fn dimension_mismatch_clears_the_target() {
        let (tx, rx) = watch::channel::<Option<GovernedSetpoint>>(None);
        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        assert!(rx.borrow().is_some(), "valid setpoint should be published");
        apply_setpoint(
            &tx,
            &mut Throttle::new(REJECT_WARN_PERIOD),
            &setpoint_msg(vec![0.1; ARM_DOF - 1], vec![0.0; ARM_DOF], vec![]),
        );
        assert!(
            rx.borrow().is_none(),
            "short positions must clear the target"
        );

        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        assert!(rx.borrow().is_some());
        apply_setpoint(
            &tx,
            &mut Throttle::new(REJECT_WARN_PERIOD),
            &setpoint_msg(vec![0.1; ARM_DOF], vec![0.0; ARM_DOF + 1], vec![]),
        );
        assert!(
            rx.borrow().is_none(),
            "long velocities must clear the target"
        );
    }

    #[test]
    fn non_empty_efforts_clear_the_target() {
        let (tx, rx) = watch::channel::<Option<GovernedSetpoint>>(None);
        apply_setpoint(&tx, &mut Throttle::new(REJECT_WARN_PERIOD), &valid_msg());
        assert!(rx.borrow().is_some(), "valid setpoint should be published");
        // Effort feedforward is ungoverned torque, so any efforts entry is
        // rejected even when positions and velocities are well-formed.
        apply_setpoint(
            &tx,
            &mut Throttle::new(REJECT_WARN_PERIOD),
            &setpoint_msg(vec![0.1; ARM_DOF], vec![0.0; ARM_DOF], vec![0.5]),
        );
        assert!(
            rx.borrow().is_none(),
            "non-empty efforts must clear the target"
        );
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
    // silent motor sends nothing: the state after it is the next on the wire.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_whole_read_is_published_once_in_order_stamped_at_its_capture()
    -> peppygen::Result<()> {
        let (harness, mut mocks) = Harness::start_with(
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
            let message =
                tokio::time::timeout(STATE_BUDGET, mocks.pairings.backbone.joint_states.next())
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
        harness.shutdown().await
    }
}
