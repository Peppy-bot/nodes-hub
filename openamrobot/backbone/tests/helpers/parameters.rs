//! Control settings of the combined simulation, with the node defaults for omitted arguments.

use peppygen::Parameters;
use peppygen::parameters::{angular_limits::AngularLimits, linear_limits::LinearLimits};

pub fn simulation() -> Parameters {
    Parameters {
        angular_limits: AngularLimits {
            min_rate: -0.5,
            max_rate: 0.5,
            max_acceleration: 3.0,
            max_deceleration: 3.0,
            deadband: 0.0,
        },
        linear_limits: LinearLimits {
            min_velocity: -0.2,
            max_velocity: 0.2,
            max_acceleration: 1.0,
            max_deceleration: 2.5,
            deadband: 0.0,
            rest_velocity: 0.02,
        },
        smoothing_frequency_hz: 20.0,
        velocity_rolling_window_size: 10,
        rotate_to_heading_min_angle_rad: 0.785,
        min_turn_rate_rad_s: 0.4,
        min_forward_speed_m_s: 0.1,
        min_backward_speed_m_s: 0.1,
        upstream_mode: "joints".into(),
        control_rate_hz: 100,
        follower_stale_timeout_s: 0.1,
        d_stop_m: 0.005,
        d_safe_m: 0.02,
        start_tolerance_rad: 0.05,
        collision_governor_enabled: true,
        max_stream_ee_velocity_m_s: 0.5,
        lookup_timeout_s: 0.1,
        stop_answer_timeout_s: 1.5,
        max_joint_velocity_rad_s_1: 16.754666,
        max_joint_velocity_rad_s_2: 16.754666,
        max_joint_velocity_rad_s_3: 5.445426,
        max_joint_velocity_rad_s_4: 5.445426,
        max_joint_velocity_rad_s_5: 20.943946,
        max_joint_velocity_rad_s_6: 20.943946,
        max_joint_velocity_rad_s_7: 20.943946,
        max_joint_acceleration_rad_s2_1: 0.5,
        max_joint_acceleration_rad_s2_2: 0.5,
        max_joint_acceleration_rad_s2_3: 0.5,
        max_joint_acceleration_rad_s2_4: 0.5,
        max_joint_acceleration_rad_s2_5: 0.5,
        max_joint_acceleration_rad_s2_6: 0.5,
        max_joint_acceleration_rad_s2_7: 0.5,
        max_gripper_rate_frac_s: 6.0,
        velocity_filter_cutoff_hz: 15.0,
        cache_window_s: 10.0,
    }
}
