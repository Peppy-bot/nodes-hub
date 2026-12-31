pub use base_control_core::test_support::*;

/// The parameters of the base the tests run.
pub fn params() -> peppygen::Parameters {
    use peppygen::parameters::{angular_limits::AngularLimits, linear_limits::LinearLimits};
    peppygen::Parameters {
        linear_limits: LinearLimits {
            min_velocity: -MAX_LINEAR_SPEED_M_S,
            max_velocity: MAX_LINEAR_SPEED_M_S,
            max_acceleration: LINEAR_ACCELERATION_M_S2,
            max_deceleration: LINEAR_DECELERATION_M_S2,
            deadband: LINEAR_DEADBAND_M_S,
            rest_velocity: REST_LINEAR_M_S,
        },
        angular_limits: AngularLimits {
            min_rate: -MAX_ANGULAR_SPEED_RAD_S,
            max_rate: MAX_ANGULAR_SPEED_RAD_S,
            max_acceleration: ANGULAR_ACCELERATION_RAD_S2,
            max_deceleration: ANGULAR_DECELERATION_RAD_S2,
            deadband: ANGULAR_DEADBAND_RAD_S,
        },
        smoothing_frequency_hz: SMOOTHING_FREQUENCY_HZ,
        velocity_rolling_window_size: 1,
        rotate_to_heading_min_angle_rad: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        min_turn_rate_rad_s: MIN_TURN_RATE_RAD_S,
        min_forward_speed_m_s: MIN_FORWARD_SPEED_M_S,
        min_backward_speed_m_s: MIN_BACKWARD_SPEED_M_S,
        stop_answer_timeout_s: STOP_ANSWER_TIMEOUT_S,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}
