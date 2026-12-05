//! The transforms the backbone measures as the generated transforms topic
//! carries them: arm_control_core's messages of the arms' joints
//! ([`arm_control_core::transforms`]), each a payload of transforms.

use peppygen::emitted_topics::transforms::transforms;

pub use transforms::declare_publisher;

control_core::transforms_payload!(transforms);
