//! The node's parameters as base_control_core takes them ([`BaseParams`]),
//! field for field from the generated [`Parameters`].

use base_control_core::config::{AxisSpec, BaseParams};
use peppygen::Parameters;

/// `params`, the node's generated parameters, as base_control_core parses
/// them: linear_limits along x with its rest_velocity apart, and
/// angular_limits, its min_rate and max_rate the range of the turn.
pub fn base_params(params: &Parameters) -> BaseParams {
    let (linear, angular) = (&params.linear_limits, &params.angular_limits);
    BaseParams {
        linear: AxisSpec {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
        },
        rest_velocity: linear.rest_velocity,
        angular: AxisSpec {
            min_velocity: angular.min_rate,
            max_velocity: angular.max_rate,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
        },
        smoothing_frequency_hz: params.smoothing_frequency_hz,
        velocity_rolling_window_size: params.velocity_rolling_window_size,
        rotate_to_heading_min_angle_rad: params.rotate_to_heading_min_angle_rad,
        min_turn_rate_rad_s: params.min_turn_rate_rad_s,
        min_forward_speed_m_s: params.min_forward_speed_m_s,
        min_backward_speed_m_s: params.min_backward_speed_m_s,
        stop_answer_timeout_s: params.stop_answer_timeout_s,
        cache_window_s: params.cache_window_s,
        lookup_timeout_s: params.lookup_timeout_s,
    }
}
