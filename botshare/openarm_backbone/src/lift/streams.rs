//! The lift's measured state on the `lift` pair: each measurement of one
//! finite position and one finite velocity, as arm_control_core parses a
//! part's joint_states ([`parse_joint_state`]), goes into the watch the
//! coordination loop reads every tick. A measurement it does not parse is
//! dropped, and the stream logs at most one dropped measurement per
//! [`LOG_WINDOW`].

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Instant;

use arm_control_core::lift::LiftState;
use arm_control_core::streams::parse_joint_state;
use control_core::receiving::receive;
use control_core::throttle::{LOG_WINDOW, Throttle};
use peppygen::NodeRunner;
use peppygen::paired_topics::lift::joint_states;
use tokio::sync::watch;
use tracing::error;

use crate::base::streams::warn_dropped;

/// The lift's measurement of one message, or why it is dropped.
fn lift_state(message: joint_states::Message) -> Result<LiftState, &'static str> {
    let parsed = parse_joint_state::<1>(
        message.timestamp,
        message.positions.to_vec(),
        message.velocities.to_vec(),
    )?;
    Ok(LiftState {
        position: parsed.positions[0],
        velocity: parsed.velocities[0],
        timestamp: parsed.timestamp,
    })
}

/// Receive the lift's measured state until the node cancels, keeping the
/// newest in `latest`.
pub async fn run_lift_state_listener(
    runner: Arc<NodeRunner>,
    latest: watch::Sender<Option<LiftState>>,
) {
    let mut subscription = match joint_states::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("lift joint_states subscribe: {e}"),
    };
    let mut drop_log = Throttle::new(LOG_WINDOW);
    receive(
        "lift joint_states",
        runner.cancellation_token().cancelled(),
        async move || subscription.next().await,
        async move |(_peer, message): (peppygen::PeerInfo, joint_states::Message)| {
            match lift_state(message) {
                Ok(state) => {
                    latest.send_replace(Some(state));
                }
                Err(reason) => warn_dropped(
                    &mut drop_log,
                    Instant::now(),
                    format_args!("lift joint_states: dropping a measurement of {reason}"),
                ),
            }
            ControlFlow::Continue(())
        },
    )
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::SystemTime;

    fn measured(position: f64, velocity: f64) -> joint_states::Message {
        joint_states::Message {
            timestamp: SystemTime::UNIX_EPOCH,
            positions: [position],
            velocities: [velocity],
            efforts: Vec::new(),
        }
    }

    // A measurement of a finite position and velocity is the lift's state at
    // its stamp; one of a value that is not finite is dropped.
    #[test]
    fn a_finite_measurement_is_the_lifts_state_and_another_is_dropped() {
        assert_eq!(
            lift_state(measured(0.2, -0.01)),
            Ok(LiftState {
                position: 0.2,
                velocity: -0.01,
                timestamp: SystemTime::UNIX_EPOCH,
            })
        );
        assert_eq!(
            lift_state(measured(f64::NAN, 0.0)),
            Err("non-finite values")
        );
        assert_eq!(
            lift_state(measured(0.2, f64::INFINITY)),
            Err("non-finite values")
        );
    }
}
