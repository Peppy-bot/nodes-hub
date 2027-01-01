//! The base settings from the node's generated parameters.

use base_control_core::config::{AxisSpec, BaseAxes, BaseParameters, ConfigError, Parameters};

pub fn parse(params: &peppygen::Parameters) -> Result<BaseParameters, ConfigError> {
    let (linear, angular) = (&params.linear_limits, &params.angular_limits);
    let axes = BaseAxes {
        linear: AxisSpec {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
        },
        angular: AxisSpec {
            min_velocity: angular.min_rate,
            max_velocity: angular.max_rate,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
        },
    };
    BaseParameters::parse(&Parameters {
        axes,
        rest_velocity: linear.rest_velocity,
        smoothing_frequency_hz: params.smoothing_frequency_hz,
        velocity_rolling_window_size: params.velocity_rolling_window_size,
        rotate_to_heading_min_angle_rad: params.rotate_to_heading_min_angle_rad,
        min_turn_rate_rad_s: params.min_turn_rate_rad_s,
        min_forward_speed_m_s: params.min_forward_speed_m_s,
        min_backward_speed_m_s: params.min_backward_speed_m_s,
        stop_answer_timeout_s: params.stop_answer_timeout_s,
        cache_window_s: params.cache_window_s,
        lookup_timeout_s: params.lookup_timeout_s,
    })
}
