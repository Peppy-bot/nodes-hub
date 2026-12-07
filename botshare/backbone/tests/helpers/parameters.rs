//! The parameters of the base the tests run, the one source of the harness
//! rig's (`tests/helpers/mod.rs`) and of the unit tests' (`src/test_support.rs`):
//! node_test_support's base parameters, which base_control_core's unit tests
//! run too.

use node_test_support::parameters::{CACHE_WINDOW_S, LOOKUP_TIMEOUT_S, base};

/// The parameters of the base the tests run.
pub fn params() -> peppygen::Parameters {
    use peppygen::parameters::{angular_limits::AngularLimits, linear_limits::LinearLimits};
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
        stop_answer_timeout_s: base::STOP_ANSWER_TIMEOUT_S,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}
