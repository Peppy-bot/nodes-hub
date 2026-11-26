//! The transforms the backbone measures as the generated transforms topic
//! carries them: the messages of the base's transforms
//! ([`base_control_core::transforms`]) and of the arms' and the lift's joints
//! ([`arm_control_core::transforms`]), each a payload of transforms.

use frame_tree::MovingMessage;
use peppygen::NodeRunner;
use peppygen::emitted_topics::transforms::transforms;
use peppylib::{Payload, TopicPublisher};

pub async fn declare_publisher(runner: &NodeRunner) -> peppygen::Result<TopicPublisher> {
    transforms::declare_publisher(runner).await
}

/// `message` as the transforms topic carries it.
pub fn payload(message: MovingMessage) -> peppygen::Result<Payload> {
    let MovingMessage {
        timestamp,
        transforms: records,
        start_timestamp,
    } = message;
    let records = records
        .into_iter()
        .map(|t| transforms::MessageTransformsItem {
            frame: t.frame,
            child_frame: t.child_frame,
            position: t.position,
            orientation: t.orientation,
        })
        .collect();
    transforms::build_message(timestamp, records, start_timestamp)
}
