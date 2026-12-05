//! The `execute_joint_path` handler of limb_motion, over arm_control_core's
//! joint path admission ([`arm_control_core::actions::path`]): it gives the
//! admission its generated goal's fields, answers the admission's refusal in
//! its member's failure kinds, and runs each accepted goal on its own task,
//! ending the goal from how its path ends.

use peppygen::exposed_actions::limb_motion::execute_joint_path;

use crate::generated::Generated;

arm_control_core::joint_path_handler! {
    context: Generated,
    execute_joint_path: execute_joint_path,
}
