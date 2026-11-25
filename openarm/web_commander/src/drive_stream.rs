//! The drive controls' task: it follows the `base` slot's pair, reads the base's
//! drive_states, takes the page's controls from the owner and sends the stream's setpoints,
//! all on the node's clock, and tells the owner what the panel shows whenever it changes.
//! It is the one sender on the slot. A failed declaration of the slot's publisher or
//! subscription cancels the node, as the command stream's does.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;

use control_core::drive_controls::{Timeline, VelocityRanges};
use control_core::latched_log::LatchedLog;
use control_core::receiving;
use control_core::twist::PlanarTwist;
use peppygen::NodeRunner;
use peppygen::paired_topics::base::drive_setpoints;
use peppygen::paired_topics::base::drive_states::{
    self, MessageAngularLimits, MessageLinearLimits,
};
use peppylib::TopicPublisher;
use peppylib::runtime::CancellationToken;
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;
use tracing::error;

use crate::drive::{DriveStatus, Driver, PageEvent};
use crate::owner::Feedback;

/// How often the task reads the node's clock, in wall time: a fifth of a stream step, so a
/// setpoint leaves within 0.01 s of its step on a clock that runs at the wall's rate or
/// slower.
const CLOCK_POLL: Duration = Duration::from_millis(10);

/// The node's clock now (ns since the Unix epoch), `None` while it has given no time.
fn node_clock_ns() -> Option<i64> {
    peppygen::clock::now_ns()
        .ok()
        .and_then(|ns| i64::try_from(ns).ok())
}

/// The velocity ranges of the limits a drive_states gives, `linear` and `angular`.
fn velocity_ranges(linear: &MessageLinearLimits, angular: &MessageAngularLimits) -> VelocityRanges {
    VelocityRanges {
        min_velocity: linear.min_velocity,
        max_velocity: linear.max_velocity,
        min_rate: angular.min_rate,
        max_rate: angular.max_rate,
    }
}

/// Runs the drive controls until `token` cancels: the page's events arrive on `page`, and
/// each change of what the panel shows goes to the owner on `feedback`.
pub async fn run(
    runner: Arc<NodeRunner>,
    mut page: mpsc::UnboundedReceiver<PageEvent>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    let (publisher, mut states) = match tokio::try_join!(
        drive_setpoints::declare_publisher(&runner),
        drive_states::subscribe(&runner),
    ) {
        Ok(declared) => declared,
        Err(e) => {
            error!("declare the base slot's drive_setpoints and drive_states: {e}");
            return token.cancel();
        }
    };
    // Each drive_states, with the pair it came on, as it arrives.
    let (arrivals, mut arrived) = mpsc::unbounded_channel();
    let receiving_token = token.clone();
    tokio::spawn(async move {
        receiving::receive(
            "drive_states",
            receiving_token.cancelled(),
            async move || states.next().await,
            async move |received| match arrivals.send(received) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            },
        )
        .await;
    });
    let mut timeline = Timeline::default();
    let mut driver = Driver::default();
    let mut told: Option<DriveStatus> = None;
    let unreadable_states = LatchedLog::warn("reading the base's drive_states");
    let pair_reads = LatchedLog::warn("reading the base slot's pair");
    let sends = LatchedLog::warn("sending drive_setpoints");
    let mut tick = tokio::time::interval(CLOCK_POLL);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = token.cancelled() => return,
            event = page.recv() => {
                let Some(event) = event else {
                    return;
                };
                driver.page(event, timeline.at(node_clock_ns()));
            }
            received = arrived.recv() => {
                let Some((pair, message)) = received else {
                    return;
                };
                let Some(now_ns) = timeline.at(node_clock_ns()) else {
                    continue;
                };
                let ranges = velocity_ranges(&message.linear_limits, &message.angular_limits);
                match driver.report(&pair, &message.follow_state, &ranges, &message.mode, now_ns) {
                    Ok(()) => unreadable_states.success(),
                    Err(e) => unreadable_states.failure(e),
                }
            }
            _ = tick.tick() => {
                let Some(now_ns) = timeline.at(node_clock_ns()) else {
                    continue;
                };
                match drive_setpoints::paired(&runner) {
                    Ok(paired) => {
                        pair_reads.success();
                        driver.follow_pair(paired);
                    }
                    Err(e) => {
                        pair_reads.failure(e);
                        continue;
                    }
                }
                for setpoint in driver.step(now_ns) {
                    match send(&publisher, setpoint).await {
                        Ok(()) => sends.success(),
                        Err(e) => sends.failure(e),
                    }
                }
                let status = driver.status(now_ns);
                if told.as_ref() == Some(&status) {
                    continue;
                }
                if feedback.send(Feedback::Drive(status.clone())).await.is_err() {
                    return;
                }
                told = Some(status);
            }
        }
    }
}

/// Sends `setpoint` to the slot's pair as drive_link's leader: in the robot frame at the
/// latest time, a setpoint with no frame and no timestamp, its linear velocity [x, y, 0]
/// and its angular velocity [0, 0, turn].
async fn send(publisher: &TopicPublisher, setpoint: PlanarTwist) -> Result<(), String> {
    let [x, y, turn] = setpoint.axes();
    let payload = drive_setpoints::build_message(None, None, [x, y, 0.0], [0.0, 0.0, turn])
        .map_err(|e| e.to_string())?;
    publisher.publish(payload).await.map_err(|e| e.to_string())
}
