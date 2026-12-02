//! The node's parameters as base_control_core takes them ([`BaseParams`]),
//! field for field from the generated [`Parameters`].

use base_control_core::config::BaseParams;
use peppygen::Parameters;

/// `params`, the node's generated parameters, as base_control_core parses
/// them: linear_limits along x with its rest_velocity apart, and
/// angular_limits, its min_rate and max_rate the range of the turn.
pub fn base_params(params: &Parameters) -> BaseParams {
    base_control_core::base_params!(params)
}
