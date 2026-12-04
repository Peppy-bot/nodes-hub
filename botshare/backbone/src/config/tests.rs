use super::*;

use std::f64::consts::PI;

use control_core::odometry::WheelGeometry;

use crate::test_rig::{
    ANGULAR_DEADBAND_RAD_S, BOTSHARE_SIM_AXES, BOTSHARE_SIM_SLOWEST, LINEAR_DEADBAND_M_S,
    REST_LINEAR_M_S, SMOOTHING_FREQUENCY_HZ, params as parameters, params_with,
};

/// What spoils one parameter of a base the node takes.
type Spoil = fn(&mut Parameters);

/// Asserts that every spoil of `spoiled` is refused as `refused` says.
fn assert_refused(spoiled: &[(&str, Spoil)], refused: fn(&ConfigError, &str) -> bool) {
    for (field, spoil) in spoiled {
        let mut params = parameters();
        spoil(&mut params);
        match BaseParameters::parse(&params) {
            Err(error) => assert!(refused(&error, field), "{field}: {error:?}"),
            Ok(_) => panic!("{field} is taken"),
        }
    }
}

// The parameters with the bundled base's model: the limiter's step, the
// axes, the rest velocity, the wheels and the outline of the model.
#[test]
fn a_base_of_well_formed_parameters_is_configured_for_the_bundled_base() {
    let parameters = BaseParameters::parse(&parameters()).expect("the parameters are taken");
    let config = parameters
        .configure("botshare_base", SystemTime::UNIX_EPOCH)
        .expect("the bundled base");
    assert_eq!(config.step_ns, 50_000_000);
    assert_eq!(config.move_axes.linear.positive.speed, 0.5);
    assert_eq!(config.rest.velocity, REST_LINEAR_M_S);
    assert_eq!(
        config.wheels,
        WheelGeometry::parse(0.4, 0.1, 0.1).expect("a wheel geometry")
    );
    assert_eq!(config.footprint.points().len(), 4);
    let refused = parameters
        .configure("so101", SystemTime::UNIX_EPOCH)
        .expect_err("an arm");
    assert!(
        refused
            .to_string()
            .starts_with("model so101 is no differential base this node drives: "),
        "{refused}"
    );
}

// base_state's rest bound of the turn rate is the turn of the two wheels each
// at the rest velocity, twice rest_velocity over the wheel separation: 0.1
// rad/s for the bundled base's 0.4 m track at 0.02 m/s.
#[test]
fn the_rest_rate_is_the_turn_of_both_wheels_at_the_rest_velocity() {
    let mut params = parameters();
    params.linear_limits.rest_velocity = 0.02;
    let rest = BaseParameters::parse(&params)
        .expect("the parameters are taken")
        .configure("botshare_base", SystemTime::UNIX_EPOCH)
        .expect("the bundled base")
        .rest;
    assert_eq!(rest.velocity, 0.02);
    assert!((rest.rate - 0.1).abs() < 1e-15, "{rest:?}");
    assert_eq!(rest.bounds(), [0.02, 0.0, rest.rate]);
}

#[test]
fn a_positive_number_not_above_zero_is_refused_by_name() {
    assert_refused(
        &[
            ("linear_limits.rest_velocity", |p| {
                p.linear_limits.rest_velocity = 0.0
            }),
            ("linear_limits.rest_velocity", |p| {
                p.linear_limits.rest_velocity = -0.1
            }),
            ("rotate_to_heading_min_angle_rad", |p| {
                p.rotate_to_heading_min_angle_rad = 0.0
            }),
        ],
        |error, field| matches!(error, ConfigError::NotPositive { name, .. } if *name == field),
    );
}

// move_base's turns and drives command at least their floor until they reach
// their end: a floor of 0 or below, or not finite, is refused by name, the
// message giving Nav2's default of the same floor, BackUp's for the drive
// backward.
#[test]
fn a_floor_not_above_zero_is_refused_by_name() {
    assert_refused(
        &[
            ("min_turn_rate_rad_s", |p| p.min_turn_rate_rad_s = 0.0),
            ("min_turn_rate_rad_s", |p| p.min_turn_rate_rad_s = f64::NAN),
            ("min_forward_speed_m_s", |p| p.min_forward_speed_m_s = 0.0),
            ("min_forward_speed_m_s", |p| {
                p.min_forward_speed_m_s = f64::INFINITY
            }),
            ("min_backward_speed_m_s", |p| p.min_backward_speed_m_s = 0.0),
            ("min_backward_speed_m_s", |p| {
                p.min_backward_speed_m_s = -0.1
            }),
        ],
        |error, field| matches!(error, ConfigError::FloorNotPositive { name, .. } if *name == field),
    );
    let refusal = |spoil: Spoil| {
        let mut params = parameters();
        spoil(&mut params);
        BaseParameters::parse(&params)
            .expect_err("a floor of 0")
            .to_string()
    };
    assert_eq!(
        refusal(|p| p.min_turn_rate_rad_s = 0.0),
        "parameter min_turn_rate_rad_s: move_base's turns and drives command at least their \
         floor until they reach their end, so give min_turn_rate_rad_s above 0, such as Spin's \
         min_rotational_vel in Nav2's defaults, 0.4"
    );
    assert!(
        refusal(|p| p.min_forward_speed_m_s = 0.0)
            .ends_with("such as DriveOnHeading's minimum_speed in Nav2's defaults, 0.1")
    );
    assert!(
        refusal(|p| p.min_backward_speed_m_s = 0.0)
            .ends_with("such as BackUp's minimum_speed in Nav2's defaults, 0.1")
    );
}

// Each floor is the node's slowest speed of its way, raised to just above the
// deadband and held to the way's speed; the finest yaw tolerance is a step at
// the floor and the stop from it: at the rig's 0.03 rad/s, below the 0.2
// rad/s step of its deceleration, 1.5 mrad.
#[test]
fn the_move_axes_are_floored_at_the_slowest_speeds() {
    let mut params = parameters();
    params.min_backward_speed_m_s = 0.8;
    let axes = BaseParameters::parse(&params)
        .expect("the parameters are taken")
        .move_axes;
    assert_eq!(
        (axes.linear.positive.floor, axes.linear.negative.floor),
        (0.02, 0.5)
    );
    assert_eq!(
        (axes.angular.positive.floor, axes.angular.negative.floor),
        (0.03, 0.03)
    );
    assert!((axes.finest.yaw - 0.0015).abs() < 1e-15, "{axes:?}");
}

// move_base's drive turns toward its target again past
// rotate_to_heading_min_angle_rad, and its turn toward the target comes to
// rest within the finest yaw tolerance of it, so an angle below twice the
// finest yaw is refused, naming both: at the rig's 0.03 rad/s, 1.5 mrad and 3
// mrad. At a floor of 0.4 rad/s the rig's turn steps 0.02 rad and stops from
// it in a step at 0.2 rad/s, 0.01 rad, whose sums land the finest a few units
// in the last place above 0.03 rad: 0.06 rad is taken, and an angle past the
// slack below it is refused, naming it. At botshare_sim's limits and floors,
// a finest yaw of 0.0375 rad, the launcher's 0.785 rad and 0.075 rad are
// taken, and an angle past the slack below 0.075 rad is refused.
#[test]
fn a_rotate_to_heading_angle_below_twice_the_finest_yaw_is_refused() {
    let refusal = |min_turn_rate: f64, angle: f64| {
        let mut params = parameters();
        params.min_turn_rate_rad_s = min_turn_rate;
        params.rotate_to_heading_min_angle_rad = angle;
        BaseParameters::parse(&params).map(|taken| taken.rotate_to_heading_min_angle_rad)
    };
    let refused = refusal(0.03, 0.001).expect_err("below twice the finest yaw");
    assert!(
        matches!(refused, ConfigError::AimBelowFinestYaw { angle, .. } if angle == 0.001),
        "{refused:?}"
    );
    let message = |finest: &str, least: &str, angle: &str| {
        format!(
            "parameter rotate_to_heading_min_angle_rad: move_base's drive turns toward its \
             target again past this bearing, and its turn toward the target comes to rest within \
             {finest} rad of it at smoothing_frequency_hz, angular_limits and \
             min_turn_rate_rad_s, so give rotate_to_heading_min_angle_rad of at least twice \
             that, {least}, so the drive holds its bearing, got {angle}"
        )
    };
    assert_eq!(refused.to_string(), message("0.0015", "0.003", "0.001"));
    assert_eq!(refusal(0.4, 0.06).expect("twice the finest yaw"), 0.06);
    assert_eq!(
        refusal(0.4, 0.059_999_999_9)
            .expect_err("past the slack")
            .to_string(),
        message("0.03", "0.06", "0.0599999999")
    );
    let botshare_sim = |angle: f64| {
        BaseParameters::parse(&Parameters {
            rotate_to_heading_min_angle_rad: angle,
            ..params_with(&BOTSHARE_SIM_AXES, BOTSHARE_SIM_SLOWEST)
        })
        .map(|taken| taken.rotate_to_heading_min_angle_rad)
    };
    assert_eq!(botshare_sim(0.785).expect("the launcher's"), 0.785);
    assert_eq!(botshare_sim(0.075).expect("twice the finest yaw"), 0.075);
    assert_eq!(
        botshare_sim(0.074_999_999_9)
            .expect_err("past the slack")
            .to_string(),
        message("0.0375", "0.075", "0.0749999999")
    );
}

// A turn at its floor that comes to rest past its end by more than 0.25 rad,
// Nav2's default goal yaw tolerance (nav2_controller/plugins/
// simple_goal_checker.cpp:55), is refused. On a deceleration of two floors a
// step the turn stops from its floor within the step, so it comes to rest a
// step at the floor past its end: a floor whose step is 0.24999975 rad is
// taken, its finest yaw that step, and one whose step is 0.25000025 rad is
// refused.
#[test]
fn a_turn_overshoot_past_nav2s_goal_yaw_tolerance_is_refused() {
    let dt = 1.0 / SMOOTHING_FREQUENCY_HZ;
    let stepping = |step: f64| {
        let floor = step / dt;
        let mut params = parameters();
        params.min_turn_rate_rad_s = floor;
        params.angular_limits.min_rate = -2.0 * floor;
        params.angular_limits.max_rate = 2.0 * floor;
        params.angular_limits.max_deceleration = 2.0 * floor / dt;
        params.rotate_to_heading_min_angle_rad = PI;
        BaseParameters::parse(&params).map(|taken| taken.move_axes.finest.yaw)
    };
    let taken = stepping(0.249_999_75).expect("just within 0.25 rad");
    assert!((taken - 0.249_999_75).abs() < 1e-15, "{taken}");
    let refused = stepping(0.250_000_25).expect_err("just past 0.25 rad");
    assert!(
        matches!(refused, ConfigError::TurnOvershootPastNav2GoalYaw { .. }),
        "{refused:?}"
    );
}

// The refusal of a turn floor past Nav2's default goal yaw tolerance gives
// the fastest floor whose overshoot bound lies within it, to type in its
// place, and names each other way to shorten the bound. On the rig's turn,
// slowed by 0.2 rad/s a step, a floor of 1.5 rad/s steps 0.075 rad and stops
// in 0.245 rad, 0.32 rad. The fastest floor within 0.25 rad, 1.3142857 rad/s,
// shows as 1.31428571, which is taken.
#[test]
fn a_turn_floor_past_nav2s_goal_yaw_tolerance_is_refused_naming_the_fastest_taken() {
    let turning_at = |min_turn_rate: f64| {
        let mut params = parameters();
        params.min_turn_rate_rad_s = min_turn_rate;
        BaseParameters::parse(&params)
    };
    assert_eq!(
        turning_at(1.5).expect_err("past 0.25 rad").to_string(),
        "parameter min_turn_rate_rad_s: a move_base turn at its floor comes to rest up to 0.32 \
         rad past its end at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, past \
         0.25 rad, Nav2's default goal yaw tolerance, within which the base must come to rest, so \
         give a min_turn_rate_rad_s of at most 1.31428571, or a smaller angular_limits deadband \
         while min_turn_rate_rad_s lies below it, a higher smoothing_frequency_hz, or a larger \
         angular_limits max_deceleration while the floor lies above one step of it"
    );
    assert!(turning_at(1.314_285_71).is_ok());
}

// A leg along a way whose fastest speed lies above 0 and within its axis's
// deadband commands at most that speed, which base_state's limiter executes
// as 0: each such way is refused by the parameter that sets its speed, a
// speed of the deadband itself among them, and the message says what to
// give.
#[test]
fn a_way_whose_speed_lies_within_its_deadband_is_refused_by_name() {
    assert_refused(
        &[
            ("linear_limits.max_velocity", |p| {
                p.linear_limits.max_velocity = 0.004
            }),
            ("linear_limits.max_velocity", |p| {
                p.linear_limits.max_velocity = LINEAR_DEADBAND_M_S
            }),
            ("linear_limits.min_velocity", |p| {
                p.linear_limits.min_velocity = -0.004
            }),
            ("angular_limits.max_rate", |p| {
                p.angular_limits.max_rate = ANGULAR_DEADBAND_RAD_S
            }),
            ("angular_limits.min_rate", |p| {
                p.angular_limits.min_rate = -0.005
            }),
        ],
        |error, field| matches!(error, ConfigError::DeadWay { way, .. } if way.parameter() == field),
    );
    let mut slow_back = parameters();
    slow_back.linear_limits.min_velocity = -0.004;
    assert_eq!(
        BaseParameters::parse(&slow_back)
            .expect_err("a drive backward within the deadband")
            .to_string(),
        "parameter linear_limits.min_velocity: move_base's legs that way command at most 0.004 \
         in magnitude, which base_state's limiter executes as 0 within the deadband of 0.005, so \
         give a min_velocity below -0.005, or 0 for a base that does not drive backward"
    );
    let mut slow_clockwise = parameters();
    slow_clockwise.angular_limits.min_rate = -0.005;
    assert!(
        BaseParameters::parse(&slow_clockwise)
            .expect_err("a turn clockwise within the deadband")
            .to_string()
            .ends_with("so give a min_rate below -0.01"),
    );
}

// A stop timeout below 0, too small for a timer to hold, or past what one
// holds is refused naming the parameter, then why.
#[test]
fn a_stop_answer_timeout_no_timer_holds_is_refused() {
    for seconds in [-1.0, 1e-10, 1e300] {
        let mut params = parameters();
        params.stop_answer_timeout_s = seconds;
        let refused = BaseParameters::parse(&params).expect_err("no timer holds it");
        assert_eq!(refused.to_string(), "parameter stop_answer_timeout_s");
        assert!(
            std::error::Error::source(&refused)
                .is_some_and(|why| why.to_string().contains(&format!("{seconds:e}"))
                    || why.to_string().contains(&seconds.to_string())),
            "{refused:?}"
        );
    }
}

#[test]
fn an_axis_that_describe_base_does_not_allow_is_refused_by_name() {
    assert_refused(
        &[
            ("linear_limits", |p| p.linear_limits.min_velocity = 0.1),
            ("linear_limits", |p| p.linear_limits.max_acceleration = 0.0),
            ("angular_limits", |p| p.angular_limits.deadband = 1.5),
        ],
        |error, field| matches!(error, ConfigError::Axis { name, .. } if *name == field),
    );
    assert_refused(
        &[
            ("angular_limits.max_deceleration", |p| {
                p.angular_limits.max_deceleration = -1.0
            }),
            ("linear_limits.deadband", |p| {
                p.linear_limits.deadband = -0.01
            }),
            ("angular_limits.max_acceleration", |p| {
                p.angular_limits.max_acceleration = f64::NAN
            }),
        ],
        |error, field| {
            matches!(error, ConfigError::NotNonNegative { axis, limit, .. }
                if format!("{axis}.{limit}") == field)
        },
    );
}

// move_base drives a base ahead and turns it the shorter way: a base that
// cannot drive ahead, or turns one way alone, is refused, a range of 0 to 0
// with the rig's other limits among them, before the limiter judges those
// limits; a base that cannot drive backward is taken, its profile's backward
// speed 0.
#[test]
fn a_base_that_cannot_drive_ahead_or_turn_both_ways_is_refused() {
    assert_refused(
        &[
            ("linear_limits", |p| {
                p.linear_limits.min_velocity = -0.5;
                p.linear_limits.max_velocity = 0.0;
            }),
            ("linear_limits", |p| {
                p.linear_limits.min_velocity = 0.0;
                p.linear_limits.max_velocity = 0.0;
            }),
        ],
        |error, _| matches!(error, ConfigError::NoForward),
    );
    assert_refused(
        &[
            ("angular_limits", |p| p.angular_limits.min_rate = 0.0),
            ("angular_limits", |p| {
                p.angular_limits.min_rate = -1.5;
                p.angular_limits.max_rate = 0.0;
            }),
            ("angular_limits", |p| {
                p.angular_limits.min_rate = 0.0;
                p.angular_limits.max_rate = 0.0;
            }),
        ],
        |error, _| matches!(error, ConfigError::OneWayTurn),
    );
    let mut ahead_only = parameters();
    ahead_only.linear_limits.min_velocity = 0.0;
    let taken = BaseParameters::parse(&ahead_only).expect("a base that drives ahead alone");
    let profile = taken.move_axes.linear;
    assert_eq!((profile.positive.speed, profile.negative.speed), (0.5, 0.0));
}

// The limiter steps at a whole number of hertz from 20 to 1000 whose period
// is a whole number of milliseconds; the step is that period.
#[test]
fn a_limiter_frequency_without_a_period_of_whole_milliseconds_is_refused() {
    assert_refused(
        &[
            ("smoothing_frequency_hz", |p| {
                p.smoothing_frequency_hz = 19.9
            }),
            ("smoothing_frequency_hz", |p| {
                p.smoothing_frequency_hz = 30.0
            }),
            ("smoothing_frequency_hz", |p| {
                p.smoothing_frequency_hz = 1_000.1
            }),
        ],
        |error, _| {
            matches!(
                error,
                ConfigError::Smoothing(LimiterError::Frequency(hz))
                    if [19.9, 30.0, 1_000.1].contains(hz)
            )
        },
    );
    assert_refused(
        &[("smoothing_frequency_hz", |p| p.smoothing_frequency_hz = 0.0)],
        |error, field| matches!(error, ConfigError::NotPositive { name, .. } if *name == field),
    );
    for (frequency_hz, step_ns) in [(20.0, 50_000_000), (1_000.0, 1_000_000)] {
        let mut params = parameters();
        params.smoothing_frequency_hz = frequency_hz;
        let taken = BaseParameters::parse(&params).expect("a frequency the limiter steps at");
        assert_eq!(taken.step_ns, step_ns, "{frequency_hz} Hz");
    }
}

#[test]
fn an_empty_window_is_refused() {
    assert_refused(
        &[("velocity_rolling_window_size", |p| {
            p.velocity_rolling_window_size = 0
        })],
        |error, _| matches!(error, ConfigError::EmptyWindow),
    );
}
