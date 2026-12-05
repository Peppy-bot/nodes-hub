//! The followers of the other_transforms link: every message of transforms and of
//! static_transforms that a publisher bound to it sends, taken into the robot's tree under
//! the publisher that sent it, by control_core's followers.

use peppygen::consumed_topics::other_transforms;

control_core::follow_tree!(other_transforms);
