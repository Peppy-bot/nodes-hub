//! The postures contract's handlers (move_to_ready, move_to_home), over
//! arm_control_core's posture moves ([`arm_control_core::actions::postures`]):
//! each admits its goal there, runs it there with its generated context, and
//! ends it, a goal that completes or ends cancelled with the grasp pose of
//! each arm the coordinator measures then.

use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};

use crate::clock::now_ns;
use crate::generated::Generated;

arm_control_core::posture_handlers! {
    context: Generated,
    clock: now_ns,
    move_to_ready: [move_to_ready, MoveToReadyResultGraspPointsItem],
    move_to_home: [move_to_home, MoveToHomeResultGraspPointsItem],
}
