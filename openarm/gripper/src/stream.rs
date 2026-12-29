//! Stream plumbing for the `gripper` slot, which implements gripper_link:
//!
//! - A listener for the opening setpoints of the gripper's writer that keeps the
//!   latest one in a watch channel for the follow loop. A setpoint whose opening
//!   is non-finite, or whose effort cap the wire cannot carry, is dropped rather
//!   than driving the gripper.
//! - The gripper_states publisher, through which the follow loop sends the
//!   measured opening, effort, and effort ceiling of each reading it receives,
//!   regardless of mode, to every consumer, with a writer or without one.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::SystemTime;

use control_core::latched_log::LatchedLog;
use control_core::receiving::receive;
use openarm_can::GripperState;
use peppygen::consumed_topics::gripper::gripper_setpoints;
use peppygen::emitted_topics::gripper::gripper_states;
use peppygen::{NodeRunner, Turn};
use peppylib::TopicPublisher;
use peppylib::runtime::CancellationToken;
use tokio::sync::watch;
use tracing::{error, warn};

use crate::hardware::{MaxEffortNm, WireState};

/// The latest streamed setpoint for this gripper: the opening the follow
/// loop drives toward.
#[derive(Clone, Copy)]
pub struct GripperSetpoint {
    pub opening: f64,
    /// Commanded effort cap; `None` when the wire carried no preference (0),
    /// so the configured ceiling applies.
    pub max_effort: Option<MaxEffortNm>,
}

/// Keep the latest setpoint of the gripper's writer in `latest` until the
/// subscription closes or `token` cancels. The end of a turn leaves `latest` as it
/// is, so the gripper keeps its grip until the first setpoint of the next turn.
pub async fn run_setpoint_listener(
    runner: Arc<NodeRunner>,
    latest: watch::Sender<Option<GripperSetpoint>>,
    token: CancellationToken,
) {
    let mut subscription = match gripper_setpoints::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => {
            error!(error = %e, "gripper_setpoints subscribe");
            return;
        }
    };
    receive(
        "gripper_setpoints",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(turn, msg)| {
            apply_setpoint(&latest, &turn, &msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Make one setpoint received in `turn` the latest, unless it does not parse or
/// its turn ended.
fn apply_setpoint(
    latest: &watch::Sender<Option<GripperSetpoint>>,
    turn: &Turn,
    msg: &gripper_setpoints::Message,
) {
    let setpoint = match parse_setpoint(msg) {
        Ok(setpoint) => setpoint,
        Err(reason) => return warn!("gripper_setpoints: dropping a setpoint, {reason}"),
    };
    let Some(_permit) = turn.try_apply() else {
        return;
    };
    latest.send_replace(Some(setpoint));
}

/// Parse a wire setpoint: a finite opening, and an effort cap that the wire can
/// carry.
fn parse_setpoint(msg: &gripper_setpoints::Message) -> Result<GripperSetpoint, String> {
    if !msg.opening.is_finite() {
        return Err(format!("opening must be finite, got {}", msg.opening));
    }
    Ok(GripperSetpoint {
        opening: msg.opening,
        max_effort: MaxEffortNm::parse(msg.max_effort)?,
    })
}

/// The `gripper_states` publisher, through which the follow loop sends each reading
/// of the motor in the tick that receives it.
pub struct StatePublisher {
    publisher: TopicPublisher,
    publish_warn: LatchedLog,
}

impl StatePublisher {
    /// Declares the publisher on the `gripper` slot.
    pub async fn declare(runner: &NodeRunner) -> peppygen::Result<Self> {
        Ok(Self {
            publisher: gripper_states::declare_publisher(runner).await?,
            publish_warn: LatchedLog::warn("gripper_states publish"),
        })
    }

    /// Publishes `reading`, the wire form of `state`, stamped with `captured`, the
    /// time of the receive pass that read it, when the motor's state frame decoded
    /// in that pass: a silent bus sends nothing. A non-finite reading is skipped,
    /// as the command paths skip a non-finite value.
    pub async fn publish(
        &self,
        state: &GripperState,
        reading: WireState,
        captured: peppygen::Result<SystemTime>,
    ) {
        if state.passes_since_state > 0 {
            return;
        }
        if !reading.opening.is_finite() || !reading.effort.is_finite() {
            return warn!(
                "gripper_states: skipping a non-finite motor sample, opening {}, effort {}",
                reading.opening, reading.effort
            );
        }
        let published = match captured.and_then(|timestamp| {
            gripper_states::build_message(
                timestamp,
                reading.opening,
                reading.effort,
                reading.max_effort,
            )
        }) {
            Ok(msg) => self.publisher.publish(msg).await,
            Err(e) => Err(e),
        };
        match published {
            Ok(()) => self.publish_warn.success(),
            Err(e) => self.publish_warn.failure(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use peppygen::WriteAccess;
    use peppygen::fixtures::consumed_topics::gripper::gripper_setpoints::Publisher;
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

    fn setpoint_msg(opening: f64, max_effort: f64) -> gripper_setpoints::Message {
        gripper_setpoints::Message {
            timestamp: SystemTime::now(),
            opening,
            max_effort,
        }
    }

    /// The opening the follow loop drives toward.
    fn target_of(latest: &watch::Receiver<Option<GripperSetpoint>>) -> Option<f64> {
        latest.borrow().map(|setpoint| setpoint.opening)
    }

    #[tokio::test]
    async fn a_setpoint_the_wire_cannot_carry_leaves_the_target_as_it_is() {
        let (tx, rx) = watch::channel(None);
        let turn = MockTurns::default().start("writer").await;
        apply_setpoint(&tx, &turn, &setpoint_msg(0.1, 0.0));
        for (opening, max_effort) in [(f64::NAN, 0.0), (0.9, f64::INFINITY), (0.9, -1.0)] {
            apply_setpoint(&tx, &turn, &setpoint_msg(opening, max_effort));
            assert_eq!(target_of(&rx), Some(0.1), "{opening}, {max_effort}");
        }
    }

    // The pause is between the receipt of a setpoint and its use.
    #[tokio::test]
    async fn a_setpoint_paused_across_a_change_of_writer_changes_nothing() {
        let (tx, rx) = watch::channel(None);
        let turns = MockTurns::default();
        let first = turns.start("first").await;
        apply_setpoint(&tx, &first, &setpoint_msg(0.1, 0.0));
        let paused = setpoint_msg(0.9, 0.0);

        let second = turns.start("second").await;
        apply_setpoint(&tx, &first, &paused);
        assert_eq!(target_of(&rx), Some(0.1), "before a setpoint of the second");
        apply_setpoint(&tx, &second, &setpoint_msg(0.2, 0.0));
        apply_setpoint(&tx, &first, &paused);
        assert_eq!(target_of(&rx), Some(0.2), "after a setpoint of the second");
    }

    /// The opening of the next target the listener gives the follow loop.
    async fn next_target(latest: &mut watch::Receiver<Option<GripperSetpoint>>) -> Option<f64> {
        tokio::time::timeout(MESSAGE_BUDGET, latest.changed())
            .await
            .expect("the setpoint reaches the follow loop")
            .expect("the listener runs");
        latest.borrow_and_update().map(|setpoint| setpoint.opening)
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
        let listener = tokio::spawn(run_setpoint_listener(
            harness.node_runner().clone(),
            tx,
            token.clone(),
        ));
        let gripper = &harness.devices.gripper;
        let first = gripper.writer_as("first", WriteAccess::OnDemand).await?;
        let second = gripper.writer_as("second", WriteAccess::OnDemand).await?;
        let of_first = Publisher::declare(&first).await?;
        let of_second = Publisher::declare(&second).await?;

        let grant = first.acquire().await?;
        of_first.publish(&setpoint_msg(0.1, 0.0)).await?;
        assert_eq!(next_target(&mut latest).await, Some(0.1));

        let ended = grant.turn();
        grant.release().await;
        let _grant = second.acquire().await?;
        of_first
            .publish_in_turn(ended, &setpoint_msg(0.9, 0.0))
            .await?;
        assert_eq!(target_of(&latest), Some(0.1));
        of_second.publish(&setpoint_msg(0.2, 0.0)).await?;
        assert_eq!(next_target(&mut latest).await, Some(0.2));

        token.cancel();
        listener.await.expect("the listener ends at the cancel");
        assert_eq!(target_of(&latest), Some(0.2));
        harness.shutdown().await
    }

    /// A receive pass's reading at `opening`, and the motor state behind it,
    /// silent for `passes_since_state` passes.
    fn read(opening: f64, passes_since_state: u32) -> (GripperState, WireState) {
        let state = GripperState {
            passes_since_state,
            ..GripperState::default()
        };
        let reading = WireState {
            opening,
            effort: 0.0,
            max_effort: 0.0,
        };
        (state, reading)
    }

    // Each pass's reading goes out once, in order, stamped with the time the pass
    // read it while the clock moves on before the publish, and a pass in which
    // the motor stayed silent sends nothing: the reading after it is the next on
    // the wire. No node is linked to the gripper.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_received_reading_is_published_once_in_order_stamped_at_its_capture()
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
        // Each pass's opening, and the passes its motor has been silent for.
        let passes = [(0.1, 0), (0.2, 1), (0.3, 0), (0.4, 0)];
        let capture_ns = |pass: usize| FIRST_CAPTURE_NS + pass as u64 * PASS_NS;
        for (pass, &(opening, passes_since_state)) in passes.iter().enumerate() {
            let (state, reading) = read(opening, passes_since_state);
            harness.clock.tick(capture_ns(pass)).await?;
            let captured = peppygen::clock::now();
            harness
                .clock
                .tick(capture_ns(pass) + PUBLISH_LAG_NS)
                .await?;
            states.publish(&state, reading, captured).await;
        }

        // Every pass but the silent one, in order.
        for pass in [0, 2, 3] {
            let next = harness.emitted.gripper_gripper_states.next();
            let message = tokio::time::timeout(MESSAGE_BUDGET, next)
                .await
                .expect("each received reading is published")?
                .expect("the state subscription is open");
            assert_eq!(message.opening, passes[pass].0, "pass {pass}");
            assert_eq!(
                message.timestamp,
                UNIX_EPOCH + Duration::from_nanos(capture_ns(pass)),
                "pass {pass} is stamped at its capture"
            );
        }
        assert_eq!(harness.devices.gripper.writer(), None);
        harness.shutdown().await
    }
}
