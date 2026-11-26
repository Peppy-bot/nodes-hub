//! The node's parameters as each library takes its own: the base's as
//! base_control_core does ([`BaseParams`]) and the arms' as arm_control_core
//! does ([`ArmParams`]), field for field from the generated [`Parameters`].
//! stop_answer_timeout_s, cache_window_s and lookup_timeout_s go to both.

use arm_control_core::config::ArmParams;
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

/// `params`, the node's generated parameters, as arm_control_core parses
/// them: the per-joint caps of each kind in joint order.
pub fn arm_params(params: &Parameters) -> ArmParams {
    ArmParams {
        control_rate_hz: params.control_rate_hz,
        follower_state_rate_hz: params.follower_state_rate_hz,
        max_joint_velocity_rad_s: [
            params.max_joint_velocity_rad_s_1,
            params.max_joint_velocity_rad_s_2,
            params.max_joint_velocity_rad_s_3,
            params.max_joint_velocity_rad_s_4,
            params.max_joint_velocity_rad_s_5,
            params.max_joint_velocity_rad_s_6,
            params.max_joint_velocity_rad_s_7,
        ],
        max_joint_acceleration_rad_s2: [
            params.max_joint_acceleration_rad_s2_1,
            params.max_joint_acceleration_rad_s2_2,
            params.max_joint_acceleration_rad_s2_3,
            params.max_joint_acceleration_rad_s2_4,
            params.max_joint_acceleration_rad_s2_5,
            params.max_joint_acceleration_rad_s2_6,
            params.max_joint_acceleration_rad_s2_7,
        ],
        max_stream_ee_velocity_m_s: params.max_stream_ee_velocity_m_s,
        start_tolerance_rad: params.start_tolerance_rad,
        stop_answer_timeout_s: params.stop_answer_timeout_s,
        velocity_filter_cutoff_hz: params.velocity_filter_cutoff_hz,
        upstream_mode: params.upstream_mode.clone(),
        d_stop_m: params.d_stop_m,
        d_safe_m: params.d_safe_m,
        max_gripper_rate_frac_s: params.max_gripper_rate_frac_s,
        collision_governor_enabled: params.collision_governor_enabled,
        cache_window_s: params.cache_window_s,
        lookup_timeout_s: params.lookup_timeout_s,
    }
}
