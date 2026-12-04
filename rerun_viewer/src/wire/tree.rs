//! The followers of the transforms link: every message of transforms and of
//! static_transforms that a publisher bound to it sends, taken into the robot's tree under
//! the publisher that sent it, by control_core's followers.

use peppygen::consumed_topics::transforms;

control_core::follow_tree!(transforms);
