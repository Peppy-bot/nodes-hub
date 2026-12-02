//! The node's parameters as arm_control_core takes them ([`ArmParams`]),
//! field for field from the generated [`Parameters`].

use arm_control_core::config::ArmParams;
use peppygen::Parameters;

/// `params`, the node's generated parameters, as arm_control_core parses
/// them: the per-joint caps of each kind in joint order.
pub fn arm_params(params: &Parameters) -> ArmParams {
    arm_control_core::arm_params!(params)
}
