//! The node's parameters as arm_control_core takes them ([`ArmParams`]),
//! field for field from the generated [`Parameters`].

use arm_control_core::config::ArmParams;
use peppygen::Parameters;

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
