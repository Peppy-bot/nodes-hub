//! The parameters of the robot the tests run, the one source of the harness
//! rig's (`tests/helpers/mod.rs`) and of the unit tests' (`src/test_rig.rs`):
//! the base's as botshare_backbone's tests give them, and the arms' as
//! openarm_backbone's tests give them.

/// The model of the tests' robot, as its initializer names it.
pub const MODEL: &str = "botshare_openarm_v2";

pub const MAX_LINEAR_SPEED_M_S: f64 = 0.5;
pub const MAX_ANGULAR_SPEED_RAD_S: f64 = 1.5;
/// The base's acceleration and deceleration limits, each pair apart, so a
/// ramp up tells itself from a ramp down.
pub const LINEAR_ACCELERATION_M_S2: f64 = 1.0;
pub const LINEAR_DECELERATION_M_S2: f64 = 2.0;
pub const ANGULAR_ACCELERATION_RAD_S2: f64 = 3.0;
pub const ANGULAR_DECELERATION_RAD_S2: f64 = 4.0;
pub const LINEAR_DEADBAND_M_S: f64 = 0.005;
pub const ANGULAR_DEADBAND_RAD_S: f64 = 0.01;
/// The rest velocity: botshare_sim's, botshare's measured odometry noise
/// floor (trans_stopped_velocity), below the slowest speed the tests drive
/// at, 0.1 m/s.
pub const REST_LINEAR_M_S: f64 = 0.02;
/// The limiter's rate: a step every 50 ms.
pub const SMOOTHING_FREQUENCY_HZ: f64 = 20.0;
/// Nav2's regulated pure pursuit's default `rotate_to_heading_min_angle`,
/// as the launcher gives it.
pub const ROTATE_TO_HEADING_MIN_ANGLE_RAD: f64 = 0.785;
/// The slowest turn rate and drive speeds a move commands, each above its
/// deadband and below one step of the deceleration, so the limiter stops each
/// within a step.
pub const MIN_TURN_RATE_RAD_S: f64 = 0.03;
pub const MIN_FORWARD_SPEED_M_S: f64 = 0.02;
pub const MIN_BACKWARD_SPEED_M_S: f64 = 0.02;

/// Control rate of the arms and the lift: 20 ms cycle (Nyquist 25 Hz, above
/// the 15 Hz velocity-filter default).
pub const CONTROL_RATE_HZ: u32 = 50;
/// Declared follower rate of the arms and grippers: four of its periods make
/// an 80 ms stale window, above the 10 ms state pumps even on a loaded
/// machine.
pub const FOLLOWER_STATE_RATE_HZ: u32 = 50;
/// The cutoff of the low-pass filter of the arms' and the lift's published
/// velocities: the parameter's default.
pub const VELOCITY_FILTER_CUTOFF_HZ: f64 = 15.0;
/// The governor's band (m), the launchers' values.
pub const D_STOP_M: f64 = 0.005;
pub const D_SAFE_M: f64 = 0.02;

/// How long a stop waits for the loops (s): a hang guard, which loops ticking
/// at their rates never run out.
pub const STOP_ANSWER_TIMEOUT_S: f64 = 5.0;
/// How long the tests' tree keeps each moving transform (s): a stamp older
/// than this before the newest of its frame has no value.
pub const CACHE_WINDOW_S: f64 = 10.0;
/// How long a placement waits for the tests' tree (s): long enough for a
/// transform the test publishes before its goal to reach the tree.
pub const LOOKUP_TIMEOUT_S: f64 = 1.0;

/// The parameters of the robot the tests run: joints-mode upstream, the
/// launchers' collision band, and a permissive EE cap so streamed chases
/// converge fast. The start tolerance of a joint path is 0.01 rad.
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
        collision_governor_enabled: true,
        control_rate_hz: CONTROL_RATE_HZ,
        d_safe_m: D_SAFE_M,
        d_stop_m: D_STOP_M,
        follower_state_rate_hz: FOLLOWER_STATE_RATE_HZ,
        max_stream_ee_velocity_m_s: 2.0,
        max_gripper_rate_frac_s: 6.0,
        max_joint_velocity_rad_s_1: 16.754666,
        max_joint_velocity_rad_s_2: 16.754666,
        max_joint_velocity_rad_s_3: 5.445426,
        max_joint_velocity_rad_s_4: 5.445426,
        max_joint_velocity_rad_s_5: 20.943946,
        max_joint_velocity_rad_s_6: 20.943946,
        max_joint_velocity_rad_s_7: 20.943946,
        max_joint_acceleration_rad_s2_1: 5.0,
        max_joint_acceleration_rad_s2_2: 5.0,
        max_joint_acceleration_rad_s2_3: 5.0,
        max_joint_acceleration_rad_s2_4: 5.0,
        max_joint_acceleration_rad_s2_5: 5.0,
        max_joint_acceleration_rad_s2_6: 5.0,
        max_joint_acceleration_rad_s2_7: 5.0,
        start_tolerance_rad: 0.01,
        upstream_mode: "joints".to_string(),
        velocity_filter_cutoff_hz: VELOCITY_FILTER_CUTOFF_HZ,
        stop_answer_timeout_s: STOP_ANSWER_TIMEOUT_S,
        cache_window_s: CACHE_WINDOW_S,
        lookup_timeout_s: LOOKUP_TIMEOUT_S,
    }
}
