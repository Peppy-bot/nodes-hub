//! The node's parameters as each library takes its own: the base's as
//! base_control_core does ([`BaseParams`]) and the arms' as arm_control_core
//! does ([`ArmParams`]), field for field from the generated [`Parameters`].
//! stop_answer_timeout_s, cache_window_s and lookup_timeout_s go to both.

use arm_control_core::config::ArmParams;
use base_control_core::config::BaseParams;
use peppygen::Parameters;

/// `params`, the node's generated parameters, as base_control_core parses
/// them: linear_limits along x with its rest_velocity apart, and
/// angular_limits, its min_rate and max_rate the range of the turn.
pub fn base_params(params: &Parameters) -> BaseParams {
    base_control_core::base_params!(params)
}

/// `params`, the node's generated parameters, as arm_control_core parses
/// them: the per-joint caps of each kind in joint order.
pub fn arm_params(params: &Parameters) -> ArmParams {
    arm_control_core::arm_params!(params)
}
