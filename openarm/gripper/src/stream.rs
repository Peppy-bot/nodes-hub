//! Stream plumbing for the gripper, both directions of the gripper_link
//! pairing with the backbone (its `backbone` slot):
//!
//! - A listener for the streamed opening setpoints that keeps the latest one
//!   in a watch channel for the follow loop. Subscribing while unpaired is
//!   legal: the subscription stays silent until a backbone pairs, and only
//!   the paired peer's messages surface, so there is no gripper_id filter. A
//!   setpoint whose opening is non-finite, or whose effort cap the wire
//!   cannot carry, is dropped rather than driving the gripper.
//! - The gripper_states publisher, through which the follow loop sends the
//!   measured opening, effort, and effort ceiling of each reading it receives,
//!   regardless of mode, on the pairing's `gripper_states` topic (a legal no-op
//!   while unpaired; any monitor observes the pairing).

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::SystemTime;

use control_core::latched_log::LatchedLog;
use control_core::receiving::receive;
use openarm_can::GripperState;
use peppygen::NodeRunner;
use peppygen::paired_topics::backbone;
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

/// Keep the latest setpoint the paired backbone streams in `latest` until
/// the subscription closes or `token` cancels.
pub async fn run_setpoint_listener(
    runner: Arc<NodeRunner>,
    latest: watch::Sender<Option<GripperSetpoint>>,
    token: CancellationToken,
) {
    let mut subscription = match backbone::gripper_setpoints::subscribe(&runner).await {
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
        async move |(_peer, msg)| {
            if !msg.opening.is_finite() {
                warn!(
                    "gripper_setpoints: dropping a setpoint with a non-finite opening {}",
                    msg.opening
                );
                return ControlFlow::Continue(());
            }
            let max_effort = match MaxEffortNm::parse(msg.max_effort) {
                Ok(max_effort) => max_effort,
                Err(reason) => {
                    warn!("gripper_setpoints: dropping a setpoint, {reason}");
                    return ControlFlow::Continue(());
                }
            };
            latest.send_replace(Some(GripperSetpoint {
                opening: msg.opening,
                max_effort,
            }));
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// The pairing's `gripper_states` publisher, through which the follow loop sends
/// each reading of the motor in the tick that receives it.
pub struct StatePublisher {
    publisher: TopicPublisher,
    publish_warn: LatchedLog,
}

impl StatePublisher {
    /// Declares the publisher on the pairing with the backbone.
    pub async fn declare(runner: &NodeRunner) -> peppygen::Result<Self> {
        Ok(Self {
            publisher: backbone::gripper_states::declare_publisher(runner).await?,
            publish_warn: LatchedLog::warn("paired gripper_states publish"),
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
            backbone::gripper_states::build_message(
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

    use peppygen::fixtures::harness::{Config, Harness};
    use peppylib::testing::HarnessClock;

    use super::*;
    use crate::node::fixtures::params;

    /// The instance's clock at the first capture, and between captures.
    const FIRST_CAPTURE_NS: u64 = 1_000_000_000_000;
    const PASS_NS: u64 = 10_000_000;
    /// How far the clock moves between a capture and its publish.
    const PUBLISH_LAG_NS: u64 = 4_000_000;
    /// How long the test waits for each reading.
    const READING_BUDGET: Duration = Duration::from_secs(10);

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
    // the wire.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn each_received_reading_is_published_once_in_order_stamped_at_its_capture()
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
            let message = tokio::time::timeout(
                READING_BUDGET,
                mocks.pairings.backbone.gripper_states.next(),
            )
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
        harness.shutdown().await
    }
}
