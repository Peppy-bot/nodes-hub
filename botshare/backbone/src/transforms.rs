//! The transforms the base measures as the generated transforms topic carries
//! them: base_control_core's messages of the base's transforms
//! ([`base_control_core::transforms`]), each a payload of transforms.

use peppygen::emitted_topics::transforms::transforms;

pub use transforms::declare_publisher;

control_core::transforms_payload!(transforms);
