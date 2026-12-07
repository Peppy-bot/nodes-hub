//! The node's parameter set for the integration tests: node_test_support's
//! arms' parameters, which arm_control_core's unit tests run too.

use node_test_support::parameters::{CACHE_WINDOW_S, LOOKUP_TIMEOUT_S, arms};

/// The node's full parameter set (most have no schema default, so every test
/// passes them explicitly).
pub fn params() -> peppygen::Parameters {
    let [v1, v2, v3, v4, v5, v6, v7] = arms::MAX_JOINT_VELOCITY_RAD_S;
    let [a1, a2, a3, a4, a5, a6, a7] = arms::MAX_JOINT_ACCELERATION_RAD_S2;
    peppygen::Parameters {
        collision_governor_enabled: arms::COLLISION_GOVERNOR_ENABLED,
        control_rate_hz: arms::CONTROL_RATE_HZ,
        d_safe_m: arms::D_SAFE_M,
        d_stop_m: arms::D_STOP_M,
        follower_state_rate_hz: arms::FOLLOWER_STATE_RATE_HZ,
        max_stream_ee_velocity_m_s: arms::MAX_STREAM_EE_VELOCITY_M_S,
        max_gripper_rate_frac_s: arms::MAX_GRIPPER_RATE_FRAC_S,
        max_joint_velocity_rad_s_1: v1,
        max_joint_velocity_rad_s_2: v2,
        max_joint_velocity_rad_s_3: v3,
        max_joint_velocity_rad_s_4: v4,
        max_joint_velocity_rad_s_5: v5,
        max_joint_velocity_rad_s_6: v6,
        max_joint_velocity_rad_s_7: v7,
        max_joint_acceleration_rad_s2_1: a1,
        max_joint_acceleration_rad_s2_2: a2,
        max_joint_acceleration_rad_s2_3: a3,
        max_joint_acceleration_rad_s2_4: a4,
        max_joint_acceleration_rad_s2_5: a5,
        max_joint_acceleration_rad_s2_6: a6,
        max_joint_acceleration_rad_s2_7: a7,
        start_tolerance_rad: arms::START_TOLERANCE_RAD,
        stop_answer_timeout_s: arms::STOP_ANSWER_TIMEOUT_S,
        upstream_mode: arms::UPSTREAM_MODE.to_string(),
        velocity_filter_cutoff_hz: arms::VELOCITY_FILTER_CUTOFF_HZ,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}
