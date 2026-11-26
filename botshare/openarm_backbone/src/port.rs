//! The one send of the node's ports (`base::port`, `arms::port`,
//! `lift::port`): a message built for a generated publisher, published, or
//! why it was not built or not published.

use control_core::port::PortError;
use peppylib::{Payload, TopicPublisher};

/// Publish `message` on `publisher`, or say why it was not built or not
/// published.
pub async fn publish(
    publisher: &TopicPublisher,
    message: peppygen::Result<Payload>,
) -> Result<(), PortError> {
    let message = message.map_err(|e| PortError::Build(e.to_string()))?;
    publisher
        .publish(message)
        .await
        .map_err(|e| PortError::Publish(e.to_string()))
}
