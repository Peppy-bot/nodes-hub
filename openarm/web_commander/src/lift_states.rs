//! The position of the lift that carries the arms, on a robot whose arms ride one.
//! Consumes lift_state's lift_states and reports each measured position to the owner,
//! which stands the arms' bases where it puts them. A position that is not finite is
//! dropped.

use std::sync::Arc;

use control_core::drive_controls::NotAPosition;
use peppygen::NodeRunner;
use peppygen::consumed_topics::lift_state::lift_states;
use peppylib::messaging::ProducerRef;
use peppylib::runtime::CancellationToken;
use tokio::sync::mpsc;
use tracing::error;

use crate::consumer;
use crate::owner::Feedback;

pub async fn run(
    runner: Arc<NodeRunner>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    let mut subscription = match lift_states::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => {
            error!(error = %e, "lift_states subscribe");
            return;
        }
    };
    forward_positions(async move || subscription.next().await, feedback, token).await;
}

/// Forward the position each message `next_message` receives measures to the owner,
/// through the shared consumer loop.
async fn forward_positions(
    next_message: impl AsyncFnMut() -> peppygen::Result<Option<(ProducerRef, lift_states::Message)>>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
) {
    consumer::forward_parsed(
        "lift_states",
        token,
        feedback,
        next_message,
        |_producer, msg| measured(msg),
    )
    .await;
}

/// The position one lift_states measures.
fn measured(msg: &lift_states::Message) -> Result<Feedback, String> {
    let position = msg.joint_position;
    if !position.is_finite() {
        return Err(NotAPosition(position).to_string());
    }
    Ok(Feedback::LiftMeasured(position))
}

#[cfg(test)]
mod tests {
    use std::time::SystemTime;

    use super::*;

    fn message(joint_position: f64) -> lift_states::Message {
        lift_states::Message {
            timestamp: SystemTime::UNIX_EPOCH,
            joint_position,
            joint_velocity: 0.0,
        }
    }

    #[tokio::test]
    async fn each_finite_position_reaches_the_owner_and_another_is_dropped() {
        let (feedback, mut owner) = mpsc::channel(2);
        let mut messages = vec![message(0.35), message(f64::NAN)].into_iter();
        let next_message = async || {
            Ok(messages
                .next()
                .map(|msg| (ProducerRef::new("core", "backbone_inst"), msg)))
        };
        forward_positions(next_message, feedback, CancellationToken::default()).await;
        let Some(Feedback::LiftMeasured(position)) = owner.recv().await else {
            panic!("the owner gets the lift's position");
        };
        assert_eq!(position, 0.35);
        assert!(
            owner.recv().await.is_none(),
            "a position that is not finite stops here"
        );
        assert_eq!(
            measured(&message(f64::INFINITY)).err().as_deref(),
            Some("a lift_states gives a joint_position of inf: a finite position (m)")
        );
    }
}
