//! The parameters of the robot the tests run, the one source of the harness
//! rig's (`tests/helpers/rig.rs`) and of the unit tests' (`src/test_support.rs`):
//! node_test_support's base parameters, which botshare_backbone's tests run,
//! and its arms' parameters, which openarm_backbone's tests run, the arms' stop
//! answer timeout for both loops.

use node_test_support::parameters::{CACHE_WINDOW_S, LOOKUP_TIMEOUT_S, arms, base};

/// The model of the tests' robot, as its initializer names it.
pub const MODEL: &str = "botshare_openarm_v2";

/// The parameters of the robot the tests run.
pub fn params() -> peppygen::Parameters {
    use peppygen::parameters::{angular_limits::AngularLimits, linear_limits::LinearLimits};
    let [v1, v2, v3, v4, v5, v6, v7] = arms::MAX_JOINT_VELOCITY_RAD_S;
    let [a1, a2, a3, a4, a5, a6, a7] = arms::MAX_JOINT_ACCELERATION_RAD_S2;
    peppygen::Parameters {
        linear_limits: LinearLimits {
            min_velocity: -base::MAX_LINEAR_SPEED_M_S,
            max_velocity: base::MAX_LINEAR_SPEED_M_S,
            max_acceleration: base::LINEAR_ACCELERATION_M_S2,
            max_deceleration: base::LINEAR_DECELERATION_M_S2,
            deadband: base::LINEAR_DEADBAND_M_S,
            rest_velocity: base::REST_LINEAR_M_S,
        },
        angular_limits: AngularLimits {
            min_rate: -base::MAX_ANGULAR_SPEED_RAD_S,
            max_rate: base::MAX_ANGULAR_SPEED_RAD_S,
            max_acceleration: base::ANGULAR_ACCELERATION_RAD_S2,
            max_deceleration: base::ANGULAR_DECELERATION_RAD_S2,
            deadband: base::ANGULAR_DEADBAND_RAD_S,
        },
        smoothing_frequency_hz: base::SMOOTHING_FREQUENCY_HZ,
        velocity_rolling_window_size: base::VELOCITY_ROLLING_WINDOW_SIZE,
        rotate_to_heading_min_angle_rad: base::ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        min_turn_rate_rad_s: base::MIN_TURN_RATE_RAD_S,
        min_forward_speed_m_s: base::MIN_FORWARD_SPEED_M_S,
        min_backward_speed_m_s: base::MIN_BACKWARD_SPEED_M_S,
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
        upstream_mode: arms::UPSTREAM_MODE.to_string(),
        velocity_filter_cutoff_hz: arms::VELOCITY_FILTER_CUTOFF_HZ,
        stop_answer_timeout_s: arms::STOP_ANSWER_TIMEOUT_S,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}
