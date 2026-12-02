use super::*;

use std::f64::consts::PI;

use control_core::limiter::Limiter;
use control_core::time::nanoseconds;
use hegel::TestCase;
use hegel::generators as gs;

use crate::config::{AxisSpec, BaseAxes, BaseParameters, SlowestSpeeds};
use crate::test_rig::{
    AXES, BOTSHARE_SIM_AXES, MIN_BACKWARD_SPEED_M_S, MIN_FORWARD_SPEED_M_S, MIN_TURN_RATE_RAD_S,
    ROTATE_TO_HEADING_MIN_ANGLE_RAD, botshare_sim_move_axes, move_axes, params, params_with,
};

/// The profiles of the rig's axes, floored at the rig's slowest speeds.
const LINEAR: AxisProfile = AxisProfile {
    positive: Way {
        speed: 0.5,
        floor: 0.02,
    },
    negative: Way {
        speed: 0.5,
        floor: 0.02,
    },
    acceleration: 1.0,
    deceleration: 2.0,
};
const ANGULAR: AxisProfile = AxisProfile {
    positive: Way {
        speed: 1.5,
        floor: 0.03,
    },
    negative: Way {
        speed: 1.5,
        floor: 0.03,
    },
    acceleration: 3.0,
    deceleration: 4.0,
};

const TOLERANCES: Tolerances = Tolerances {
    position: 0.02,
    yaw: 0.03,
};
/// The velocity limiter's rate (Hz) and its step (s, ns).
const FREQUENCY_HZ: f64 = 20.0;
const DT: f64 = 0.05;
const STEP_NS: i64 = 50_000_000;
/// How long after its planned end, and after the legs its drive's aim adds, a
/// move through the limiter comes to rest within its tolerances at the latest
/// (s) ([`LimitedRun::start`]).
const TAIL_S: f64 = 10.0;

fn pose(x: f64, y: f64, yaw: f64) -> PlanarPose {
    PlanarPose::new(x, y, yaw).expect("a finite pose")
}

/// The steering of the move to `target` along `plan` within `tolerances`, its
/// drive steered as on the rig ([`MoveAxes::steering`]).
fn rig_controller(target: PlanarPose, plan: MovePlan, tolerances: Tolerances) -> MoveController {
    let steering = move_axes(&AXES).steering(tolerances.yaw, ROTATE_TO_HEADING_MIN_ANGLE_RAD);
    MoveController::new(target, plan, tolerances, steering)
}

/// The steering of the fastest move to `target` within [`TOLERANCES`].
fn fastest_move_to(target: PlanarPose) -> MoveController {
    let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 0.0);
    rig_controller(target, plan, TOLERANCES)
}

/// The command of `controller` at `pose` on a base whose limiter reached
/// `velocity`, the last command, at once; `velocity` takes the command.
fn command_reached(
    controller: &mut MoveController,
    pose: PlanarPose,
    velocity: &mut PlanarTwist,
) -> PlanarTwist {
    *velocity = controller.command(pose, *velocity, DT);
    *velocity
}

#[test]
fn the_profiles_are_those_of_the_axes() {
    let axes = move_axes(&AXES);
    assert_eq!(axes.linear, LINEAR);
    assert_eq!(axes.angular, ANGULAR);
}

// A floor is the node's slowest speed, raised to just above the deadband and
// held to the way's speed, as Spin clamps its rate (spin.cpp:125).
#[test]
fn a_floor_is_the_slowest_speed_above_the_deadband_within_the_ways_speed() {
    assert_eq!(leg_floor(0.4, 0.0, 0.5), 0.4);
    assert_eq!(leg_floor(0.001, 0.01, 1.5), 0.01 * (1.0 + ABOVE_DEADBAND));
    assert_eq!(leg_floor(0.6, 0.0, 0.5), 0.5);
    assert_eq!(leg_floor(0.1, 0.0, 0.0), 0.0);
    let slow_back = AxisSpec {
        min_velocity: -0.05,
        ..BOTSHARE_SIM_AXES.linear
    }
    .profile(0.1, 0.1);
    assert_eq!(
        (slow_back.positive.floor, slow_back.negative.floor),
        (0.1, 0.05)
    );
}

// At 3 rad/s^2 over steps of 0.05 s the limiter slows a turn by 0.15 rad/s a
// step: from 0.4 rad/s it turns at 0.25 and 0.10 rad/s, 0.0175 rad; from
// 0.3 rad/s at 0.15 rad/s, 0.0075 rad; from 0.15 rad/s it stops in the step.
#[test]
fn a_stopping_distance_is_the_limiters_steps_to_rest() {
    let angular = botshare_sim_move_axes().angular;
    let close = |speed: f64, distance: f64| {
        let stopping = angular.stopping_distance(speed, DT);
        assert!((stopping - distance).abs() < 1e-15, "{speed}: {stopping}");
    };
    close(0.4, 0.0175);
    close(0.3, 0.0075);
    close(0.15, 0.0);
    close(0.0, 0.0);
    close(-0.4, -0.0175);
}

// A turn runs while at least Spin's 1e-6 rad of it remains, and ends once
// less remains or it passed its angle (spin.cpp:118-122).
#[test]
fn a_turn_ends_once_less_than_spins_end_remains() {
    let controller = fastest_move_to(pose(0.0, 0.0, 0.5));
    let runs = |turning: Turning, angle: f64| controller.turn(turning, angle, DT).is_some();
    assert!(runs(Turning::Counterclockwise, TURN_END_RAD));
    assert!(!runs(Turning::Counterclockwise, 0.999 * TURN_END_RAD));
    assert!(!runs(Turning::Counterclockwise, -0.01));
    assert!(runs(Turning::Clockwise, -TURN_END_RAD));
    assert!(!runs(Turning::Clockwise, 0.01));
}

// A drive runs while its target lies ahead along the way it drives, and ends
// once the target lies 0 or less ahead that way (drive_on_heading.hpp:131-134):
// the way the limiter moves the base, and toward the target from rest.
#[test]
fn a_drive_ends_once_its_target_lies_0_or_less_ahead_along_its_way() {
    let controller = fastest_move_to(pose(1.0, 0.0, 0.0));
    let runs = |ahead: f64, speed: f64| controller.drive(ahead, speed, DT).is_some();
    assert!(
        runs(1e-9, 0.0) && runs(-1e-9, 0.0) && !runs(0.0, 0.0),
        "from rest"
    );
    assert!(
        runs(1e-9, 0.1) && !runs(0.0, 0.1) && !runs(-0.01, 0.1),
        "ahead"
    );
    assert!(
        runs(-1e-9, -0.1) && !runs(0.0, -0.1) && !runs(0.01, -0.1),
        "backward"
    );
}

// At botshare_sim's limits and 20 Hz a turn at its 0.4 rad/s floor turns
// 0.02 rad a step and stops from it in 0.0175 rad, at 0.25 and 0.10 rad/s,
// and a drive at its 0.1 m/s floor drives 5 mm a step and stops within the
// step, below the 0.125 m/s step of the deceleration: the finest tolerances,
// which their sums land a few units in the last place above 0.0375 rad and
// 5 mm. The rig's floors, 0.03 rad/s and 0.02 m/s, lie below a step of its
// decelerations: 1.5 mrad and 1 mm. Each decimal is no finer than its finest
// and shows it, and a value past the slack below it is finer.
#[test]
fn the_finest_tolerances_are_a_step_at_the_floor_and_the_stop_from_it() {
    let taken = |finest: Tolerances, position: f64, yaw: f64| {
        for (finest, decimal) in [(finest.position, position), (finest.yaw, yaw)] {
            assert!(!finer_than(decimal, finest), "{decimal} of {finest}");
            assert!(
                finer_than(decimal * (1.0 - 2.0 * FINEST_SLACK), finest),
                "past the slack of {finest}"
            );
            assert_eq!(shown_finest(finest), decimal, "{finest}");
        }
    };
    taken(botshare_sim_move_axes().finest, 0.005, 0.0375);
    taken(move_axes(&AXES).finest, 0.001, 0.0015);
}

// A drive comes to rest at most its overshoot bound, the finest position
// tolerance, past its end, and the sums of its steps can land it a few units
// in the last place past the bound. At a position tolerance exactly at the
// finest, a target behind the base by a millionth of a millionth more than
// the bound lies within the drive's own overshoot, and the base turns toward
// it; one behind by a hundredth more than the bound lies past it, and the
// base, once its drive has come to rest, backs up to it.
#[test]
fn a_drive_backs_up_only_to_a_target_past_its_own_overshoot() {
    let finest = move_axes(&AXES).finest.position;
    let tolerances = Tolerances {
        position: finest,
        yaw: PI,
    };
    let backs_up = |past: f64| {
        backs_up_after_passing(
            tolerances,
            ROTATE_TO_HEADING_MIN_ANGLE_RAD,
            pose(-0.01, 0.0, 0.0),
            pose(past, 0.0, 0.0),
        )
    };
    assert!(!backs_up(finest * (1.0 + 1e-12)), "its own overshoot");
    assert!(backs_up(finest * 1.01), "past its own overshoot");
}

// A drive backs up to a target past its own overshoot bound, 1 mm on the
// rig, however coarse the move's position tolerance: within 5 cm and an aim
// of a half turn, a target the drive passed by 1 cm and lies 6 cm abeam of,
// 6.08 cm away and so outside the tolerance, is backed up to.
#[test]
fn a_drive_backs_up_past_its_overshoot_within_a_coarser_tolerance() {
    let coarse = Tolerances {
        position: 0.05,
        yaw: PI,
    };
    assert!(backs_up_after_passing(
        coarse,
        PI,
        pose(-0.1, -0.06, 0.0),
        pose(0.01, -0.06, 0.0)
    ));
}

/// Whether the rig's base backs up within a few commands once it stands at
/// `passed`, its limiter carrying the drive the move started at `start`, on
/// a move to the goal frame's origin within `tolerances` and
/// `rotate_to_heading_min_angle` (rad).
fn backs_up_after_passing(
    tolerances: Tolerances,
    rotate_to_heading_min_angle: f64,
    start: PlanarPose,
    passed: PlanarPose,
) -> bool {
    let axes = move_axes(&AXES);
    let target = PlanarPose::IDENTITY;
    let plan = plan_move(target, tolerances.position, axes.linear, axes.angular, 0.0);
    let steering = axes.steering(tolerances.yaw, rotate_to_heading_min_angle);
    let mut controller = MoveController::new(target, plan, tolerances, steering);
    let mut velocity = PlanarTwist::ZERO;
    command_reached(&mut controller, start, &mut velocity);
    (0..4)
        .map(|_| command_reached(&mut controller, passed, &mut velocity))
        .any(|command| command.linear_x() < 0.0)
}

// The drive's aim is the yaw tolerance, at least twice the finest yaw and at
// most the rotate-to-heading angle: on botshare_sim, whose finest yaw is
// 0.0375 rad, a yaw tolerance at the finest aims within 0.075 rad, a wider
// one within itself, and a free heading within the launcher's 0.785 rad.
#[test]
fn the_drives_aim_is_the_yaw_tolerance_at_least_twice_the_finest_yaw() {
    let axes = botshare_sim_move_axes();
    assert_eq!(shown_finest(axes.least_aim()), 0.075);
    let aim = |yaw_tolerance: f64| axes.aim(yaw_tolerance, ROTATE_TO_HEADING_MIN_ANGLE_RAD);
    assert_eq!(aim(axes.finest.yaw), axes.least_aim());
    assert_eq!(aim(0.2), 0.2);
    assert_eq!(aim(PI), ROTATE_TO_HEADING_MIN_ANGLE_RAD);
}

// A finest shows rounded up to 9 significant digits from half the slack below
// it, a value no finer than it: 1.2345678941 shows as 1.23456790, above it,
// where its nearest 9 digits lie past the slack. 0, and a finest whose scale
// or rounding is not finite, show as themselves.
#[test]
fn a_finest_shows_as_nine_digits_no_finer_than_it() {
    let finest = 1.234_567_894_1;
    assert!(finer_than(1.234_567_89, finest));
    assert_eq!(shown_finest(finest), 1.234_567_9);
    assert!(!finer_than(shown_finest(finest), finest));
    assert_eq!(shown_finest(0.0), 0.0);
    assert_eq!(shown_finest(5e-324), 5e-324, "a scale past f64's range");
    assert!(shown_finest(f64::NAN).is_nan());
}

#[test]
fn a_long_move_cruises_between_its_ramps() {
    // 0.5 s up over 0.125 m, 0.25 s down over 0.0625 m, the rest at 0.5 m/s.
    let time = LINEAR.travel_time(2.0);
    assert!((time - (0.5 + 0.25 + (2.0 - 0.1875) / 0.5)).abs() < 1e-12);
}

#[test]
fn a_short_move_peaks_below_the_speed() {
    let distance = 0.06;
    let peak = (2.0 * distance * 1.0 * 2.0 / 3.0_f64).sqrt();
    assert!(peak < LINEAR.positive.speed);
    assert!((LINEAR.travel_time(distance) - (peak + peak / 2.0)).abs() < 1e-12);
}

#[test]
fn a_plan_is_floored_at_the_fastest_the_limits_allow() {
    let target = pose(1.0, 0.5, PI / 2.0);
    let fastest = plan_move(target, 0.02, LINEAR, ANGULAR, 0.0);
    assert_eq!(fastest.linear, LINEAR);
    let slower = plan_move(target, 0.02, LINEAR, ANGULAR, 3.0 * fastest.duration_s);
    assert!((slower.duration_s - 3.0 * fastest.duration_s).abs() < 1e-12);
    assert!((slower.linear.positive.speed - LINEAR.positive.speed / 3.0).abs() < 1e-12);
    assert!((slower.linear.negative.speed - LINEAR.negative.speed / 3.0).abs() < 1e-12);
    assert!((slower.angular.positive.speed - ANGULAR.positive.speed / 3.0).abs() < 1e-12);
    assert_eq!(
        (slower.linear.acceleration, slower.linear.deceleration),
        (LINEAR.acceleration, LINEAR.deceleration)
    );
    assert_eq!(
        (slower.linear.positive.floor, slower.angular.negative.floor),
        (LINEAR.positive.floor, ANGULAR.negative.floor)
    );
}

// Each leg goes at the speed of its way: on a base that drives ahead at
// 0.5 m/s and backward at 0.05 m/s, a target 5 m ahead is driven to at
// 0.5 m/s, and a drive of 5 m backward takes the backward speed.
#[test]
fn each_leg_goes_at_the_speed_of_its_way() {
    let slow_back = AxisProfile {
        negative: Way {
            speed: 0.05,
            ..LINEAR.negative
        },
        ..LINEAR
    };
    let plan = plan_move(pose(5.0, 0.0, 0.0), 0.02, slow_back, ANGULAR, 0.0);
    assert!(
        (plan.duration_s - LINEAR.travel_time(5.0)).abs() < 1e-12,
        "{plan:?}"
    );
    let backward = slow_back.travel_time(-5.0);
    let at_back_speed = AxisProfile {
        positive: Way {
            speed: 0.05,
            ..LINEAR.positive
        },
        ..LINEAR
    };
    assert!((backward - at_back_speed.travel_time(5.0)).abs() < 1e-12);
    assert!(backward > 90.0, "{backward} s");
}

// A base that cannot drive backward turns toward a target it drove past,
// and commands no backward speed. One that drives backward backs up to a
// target that lies behind it past the drive's overshoot bound, once the
// limiter has brought the drive ahead to rest.
#[test]
fn a_base_that_cannot_drive_backward_turns_toward_a_target_it_passed() {
    let ahead_only = AxisProfile {
        negative: Way {
            speed: 0.0,
            ..LINEAR.negative
        },
        ..LINEAR
    };
    let target = pose(1.0, 0.0, 0.0);
    let plan = plan_move(target, TOLERANCES.position, ahead_only, ANGULAR, 0.0);
    let mut controller = rig_controller(target, plan, TOLERANCES);
    let mut velocity = PlanarTwist::ZERO;
    let driving = command_reached(&mut controller, pose(0.0, 0.0, 0.0), &mut velocity);
    assert!(driving.linear_x() > 0.0, "{driving:?}");
    let past = command_reached(&mut controller, pose(1.1, 0.0, 0.0), &mut velocity);
    assert!(past.linear_x() >= 0.0, "{past:?}");
    assert!(
        matches!(controller.leg, Some(Leg::TurnToward(_))),
        "{:?}",
        controller.leg
    );
    let mut reversing = fastest_move_to(target);
    let mut velocity = PlanarTwist::ZERO;
    command_reached(&mut reversing, pose(0.0, 0.0, 0.0), &mut velocity);
    let passed = pose(1.1, 0.0, 0.0);
    let stopping = command_reached(&mut reversing, passed, &mut velocity);
    assert_eq!(
        (reversing.leg, stopping),
        (Some(Leg::Drive), PlanarTwist::ZERO)
    );
    let backing = command_reached(&mut reversing, passed, &mut velocity);
    assert!(
        backing.linear_x() < 0.0,
        "a base that reverses backs up: {backing:?}"
    );
}

#[test]
fn a_target_within_the_position_tolerance_is_a_turn_in_place() {
    assert_eq!(legs(pose(0.01, 0.0, 1.0), 0.02), [0.0, 0.0, 1.0]);
}

// On steps of 0.05 s at 4 rad/s^2 the limiter slows a turn by 0.2 rad/s a
// step: 0.2 rad/s covers 0.01 rad in one step, 0.1 rad/s 0.005 rad, and
// 0.8, 0.6, 0.4 and 0.2 rad/s 0.1 rad.
#[test]
fn a_stopping_speed_stops_on_the_end_on_the_limiters_steps() {
    assert!((ANGULAR.stopping_speed(0.01, DT) - 0.2).abs() < 1e-12);
    assert!((ANGULAR.stopping_speed(0.005, DT) - 0.1).abs() < 1e-12);
    assert!((ANGULAR.stopping_speed(0.1, DT) - 0.8).abs() < 1e-12);
}

// An axis that takes the stopping speed of what remains each step, through
// the limiter's deceleration of deceleration x dt a step, ends on the end:
// each step's stopping speed lies within one step of the deceleration below
// the last, so the limiter follows it, and the last step covers what
// remained.
#[hegel::test]
fn an_axis_on_its_stopping_speed_stops_on_the_end(tc: TestCase) {
    let start: f64 = tc.draw(gs::floats().min_value(1e-6).max_value(5.0));
    let step = LINEAR.deceleration * DT;
    let mut remaining = start;
    let mut speed = LINEAR.stopping_speed(remaining, DT);
    for _ in 0..100_000 {
        let command = LINEAR.stopping_speed(remaining, DT);
        assert!(
            command >= speed - step * (1.0 + 1e-9),
            "{command} after {speed}"
        );
        speed = command;
        remaining -= speed * DT;
        if remaining <= 1e-12 * start {
            break;
        }
    }
    assert!(
        remaining.abs() <= 1e-9 * start,
        "{remaining} of {start} left"
    );
}

// Spin (spin.cpp:124-125, 130): vel = sqrt(2 x rotational_acc_lim x
// remaining_yaw), clamped to [min_rotational_vel, max_rotational_vel],
// signed as the commanded turn; here the stopping speed on the limiter's
// steps, the leg's speed and the axis's floor.
#[test]
fn the_turn_rate_is_nav2_spins() {
    assert_eq!(ANGULAR.turn_rate(Turning::Counterclockwise, 0.5, DT), 1.5);
    assert!((ANGULAR.turn_rate(Turning::Clockwise, 0.1, DT) + 0.8).abs() < 1e-12);
    // 1 urad over the step is 20 urad/s, below the 30 mrad/s floor.
    assert_eq!(
        ANGULAR.turn_rate(Turning::Clockwise, 1e-6, DT),
        -ANGULAR.negative.floor
    );
}

// DriveOnHeading (drive_on_heading.hpp:142-164), dt = 1 / cycle_frequency:
// command_speed clamped to the last command plus or minus the acceleration
// and deceleration over dt, capped by the stopping speed, floored at
// minimum_speed; here the leg's speed from the limiter's velocity, the
// stopping speed on the limiter's steps and the axis's floor.
#[test]
fn the_drive_velocity_is_nav2_drive_on_headings() {
    // From rest 2 m ahead: up by 1 x 0.05.
    assert_eq!(LINEAR.drive_velocity(2.0, 0.0, DT), 0.05);
    // At the speed 4 cm ahead: 0.35, 0.25, 0.15 and 0.05 m/s a step cover
    // 4 cm.
    assert!((LINEAR.drive_velocity(0.04, 0.5, DT) - 0.35).abs() < 1e-12);
    // Past the speed, as after a scaled plan: down by 2 x 0.05.
    let slow = LINEAR.scaled(0.2);
    assert!((slow.drive_velocity(2.0, 0.5, DT) - 0.4).abs() < 1e-15);
    // From rest 1 m behind: back by 1 x 0.05.
    assert_eq!(LINEAR.drive_velocity(-1.0, 0.0, DT), -0.05);
    // Driving ahead at 0.3 m/s with the target 1 m behind: down by the
    // acceleration toward the reverse, 0.3 - 1 x 0.05.
    assert!((LINEAR.drive_velocity(-1.0, 0.3, DT) - 0.25).abs() < 1e-15);
    // At 0.3 m/s 4 mm ahead: the whole of it in one step, 0.08 m/s.
    assert!((LINEAR.drive_velocity(0.004, 0.3, DT) - 0.08).abs() < 1e-15);
    // 10 nm ahead: 0.2 um/s over the step, below the 20 mm/s floor.
    assert_eq!(LINEAR.drive_velocity(1e-8, 0.0, DT), LINEAR.positive.floor);
}

#[test]
fn a_target_behind_is_turned_toward_before_the_drive() {
    let mut controller = fastest_move_to(pose(-1.0, 0.0, 0.0));
    let first = controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT);
    assert_eq!(first.linear_x(), 0.0);
    assert_eq!(first.angular_z(), 1.5);
}

#[test]
fn a_target_ahead_within_the_yaw_tolerance_of_the_heading_is_driven_to_at_once() {
    // A bearing of 25 mrad, within the 30 mrad tolerance.
    let mut controller = fastest_move_to(pose(2.0, 0.05, 0.0));
    let first = controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT);
    assert_eq!((first.linear_x(), first.angular_z()), (0.05, 0.0));
}

#[test]
fn a_drive_whose_bearing_leaves_the_yaw_tolerance_turns_toward_the_target_again() {
    let mut controller = fastest_move_to(pose(2.0, 0.0, 0.0));
    let mut velocity = PlanarTwist::ZERO;
    command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
    // 1 m on, slipped 2 cm to the left: a bearing of 20 mrad, within the
    // 30 mrad tolerance, and the drive goes on, at 0.1 m/s.
    let aimed = command_reached(&mut controller, pose(1.0, 0.02, 0.0), &mut velocity);
    assert_eq!((aimed.linear_x(), aimed.angular_z()), (0.1, 0.0));
    // 4 cm to the left: the drive comes down by 2 m/s^2 over the step, to
    // 0, and the base then turns clockwise toward the target.
    let off = pose(1.0, 0.04, 0.0);
    assert_eq!(
        command_reached(&mut controller, off, &mut velocity),
        PlanarTwist::ZERO
    );
    let turning = command_reached(&mut controller, off, &mut velocity);
    assert_eq!(turning.linear_x(), 0.0);
    assert!(turning.angular_z() < 0.0);
    // The turn runs until the heading points at the target; its rate then
    // comes down to 0 by 4 rad/s^2 over each step, and the drive goes on.
    let bearing = (-0.04f64).atan2(1.0);
    let short = command_reached(
        &mut controller,
        pose(1.0, 0.04, bearing / 2.0),
        &mut velocity,
    );
    assert!(short.angular_z() < 0.0);
    let aimed_again = pose(1.0, 0.04, bearing - 1e-5);
    let mut last = short;
    let resumed = loop {
        let command = command_reached(&mut controller, aimed_again, &mut velocity);
        if command.linear_x() != 0.0 {
            break command;
        }
        assert!(
            command.angular_z().abs() <= (last.angular_z().abs() - 0.2).max(0.0) + 1e-12,
            "{command:?} after {last:?}"
        );
        last = command;
    };
    assert_eq!(resumed.angular_z(), 0.0);
    assert!(resumed.linear_x() > 0.0);
}

#[test]
fn a_drive_runs_to_its_end_within_the_position_tolerance() {
    let mut controller = fastest_move_to(pose(1.0, 0.0, 0.5));
    let mut velocity = PlanarTwist::ZERO;
    command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
    // 1 cm short, within the 2 cm tolerance: the drive goes on to the
    // target before the turn to its yaw.
    let near = command_reached(&mut controller, pose(0.99, 0.0, 0.0), &mut velocity);
    assert!(near.linear_x() > 0.0);
}

#[test]
fn a_drive_with_its_heading_free_turns_toward_a_target_past_the_rotate_to_heading_angle() {
    let free = Tolerances {
        position: 0.02,
        yaw: PI,
    };
    let target = pose(1.0, 0.0, 0.0);
    let plan = plan_move(target, free.position, LINEAR, ANGULAR, 0.0);
    let mut controller = rig_controller(target, plan, free);
    let mut velocity = PlanarTwist::ZERO;
    let first = command_reached(&mut controller, PlanarPose::IDENTITY, &mut velocity);
    assert!(first.linear_x() > 0.0);
    // Turned 0.78 rad off the target, within 0.785 rad: the drive goes on.
    let within = command_reached(&mut controller, pose(0.0, 0.0, 0.78), &mut velocity);
    assert_eq!(within.angular_z(), 0.0);
    assert!(within.linear_x() > 0.0);
    // 0.79 rad off: the drive comes down to 0, and the base turns toward the
    // target.
    let past = pose(0.0, 0.0, 0.79);
    assert_eq!(
        command_reached(&mut controller, past, &mut velocity),
        PlanarTwist::ZERO
    );
    let turning = command_reached(&mut controller, past, &mut velocity);
    assert_eq!(turning.linear_x(), 0.0);
    assert!(turning.angular_z() < 0.0);
}

#[test]
fn the_turn_to_the_yaw_runs_past_the_yaw_tolerance_to_its_end() {
    let target = pose(0.0, 0.0, 0.5);
    let mut controller = fastest_move_to(target);
    let at_rest = PlanarTwist::ZERO;
    assert!(
        controller
            .command(PlanarPose::IDENTITY, at_rest, DT)
            .angular_z()
            > 0.0
    );
    // 10 mrad short of the yaw at rest, within the 30 mrad tolerance: still
    // turning.
    let near = controller.command(pose(0.0, 0.0, 0.49), at_rest, DT);
    assert!(near.angular_z() > 0.0);
    // 1 mrad past it: the turn ends.
    assert_eq!(
        controller.command(pose(0.0, 0.0, 0.501), near, DT),
        PlanarTwist::ZERO
    );
    // Within the yaw tolerance the base stays.
    assert_eq!(
        controller.command(pose(0.0, 0.0, 0.52), at_rest, DT),
        PlanarTwist::ZERO
    );
    // Past it, it turns back.
    assert!(
        controller
            .command(pose(0.0, 0.0, 0.54), at_rest, DT)
            .angular_z()
            < 0.0
    );
}

#[test]
fn a_heading_left_free_reaches_the_position_alone() {
    let free = Tolerances {
        position: 0.02,
        yaw: PI,
    };
    let target = pose(1.0, 0.0, 2.0);
    let plan = plan_move(target, free.position, LINEAR, ANGULAR, 0.0);
    let mut controller = rig_controller(target, plan, free);
    assert_eq!(
        controller.command(pose(0.99, 0.0, 0.0), PlanarTwist::ZERO, DT),
        PlanarTwist::ZERO
    );
    assert!(controller.within_tolerances(pose(0.99, 0.0, 0.0)));
}

#[test]
fn a_slow_plan_commands_the_floor() {
    // 0.1 m in 60 s peaks at about 3.3 mm/s, below the 20 mm/s floor.
    let target = pose(0.1, 0.0, 0.0);
    let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 60.0);
    let mut controller = rig_controller(target, plan, TOLERANCES);
    assert_eq!(
        controller.command(PlanarPose::IDENTITY, PlanarTwist::ZERO, DT),
        PlanarTwist::new(LINEAR.positive.floor, 0.0, 0.0).unwrap()
    );
}

// Every command of a drive keeps the leg's scaled speed and grows from the
// last by at most the acceleration over the step, or stands at the floor.
#[test]
fn a_drive_keeps_its_scaled_speed_and_the_acceleration() {
    let target = pose(2.0, 0.0, 0.0);
    let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 20.0);
    let mut controller = rig_controller(target, plan, TOLERANCES);
    let dt = 0.02;
    let mut pose = PlanarPose::IDENTITY;
    let mut last = 0.0;
    for _ in 0..2000 {
        let velocity = PlanarTwist::new(last, 0.0, 0.0).expect("a finite command");
        let command = controller.command(pose, velocity, dt).linear_x();
        assert!(command <= plan.linear.positive.speed + 1e-12, "{command}");
        assert!(
            command - last <= LINEAR.acceleration * dt + 1e-12 || command == LINEAR.positive.floor,
            "from {last} to {command}"
        );
        last = command;
        pose = self::pose(pose.x() + command * dt, pose.y(), pose.yaw());
    }
}

/// `pose` moved by `velocity` for `dt` (s): the turn, then the drive along
/// the new heading, each axis standing still at a speed below its part of
/// `stuck_below`, [along x, of the turn].
fn moved(pose: PlanarPose, velocity: PlanarTwist, stuck_below: [f64; 2], dt: f64) -> PlanarPose {
    let moving = |value: f64, below: f64| if value.abs() < below { 0.0 } else { value };
    let linear = moving(velocity.linear_x(), stuck_below[0]);
    let yaw = pose.yaw() + moving(velocity.angular_z(), stuck_below[1]) * dt;
    self::pose(
        pose.x() + linear * dt * yaw.cos(),
        pose.y() + linear * dt * yaw.sin(),
        normalize_angle(yaw),
    )
}

/// A move the tests run through the limiter: to `target` within
/// `tolerances`, asked for `duration_s`, its drive turning toward the target
/// again past `rotate_to_heading_min_angle` (rad).
#[derive(Clone, Copy, Debug)]
struct LimitedMove {
    target: PlanarPose,
    duration_s: f64,
    tolerances: Tolerances,
    rotate_to_heading_min_angle: f64,
}

/// How a run through the limiter falls short of resting within its
/// tolerances, and where the base stands then.
#[derive(Debug)]
enum Unsettled {
    /// Outside the tolerances, executing 0 on both axes, for more steps in a
    /// row than its axes spend below their deadbands ([`idle_steps`]).
    Idle(PlanarPose),
    /// Outside the tolerances, or moving, at the run's horizon.
    Late(PlanarPose),
}

/// `run` planned and steered along `move_axes` through the limiter of
/// `axes`, a step of [`DT`] at a time, on a base that executes what the
/// limiter gives and stands still below `stuck_below` ([`moved`]), up to its
/// horizon of `steps` steps.
struct LimitedRun {
    controller: MoveController,
    limiter: Limiter,
    planned_s: f64,
    steps: i64,
    idle_steps: u32,
    stuck_below: [f64; 2],
    pose: PlanarPose,
    now_ns: i64,
}

/// The slowest floor of the ways `axis` moves.
fn slowest_floor(axis: AxisProfile) -> f64 {
    [axis.positive, axis.negative]
        .into_iter()
        .filter(|way| way.speed > 0.0)
        .map(|way| way.floor)
        .fold(f64::INFINITY, f64::min)
}

/// The most steps in a row a base on `axes` executes 0 on both axes between
/// legs: the ramp of each axis from rest up to its deadband, the tail of each
/// stop below it, and the steps a leg ends and the next starts on.
fn idle_steps(axes: &BaseAxes) -> u32 {
    let below_deadband = |spec: AxisSpec| {
        let steps = |rate: f64| (spec.deadband / (rate * DT)).ceil() as u32;
        steps(spec.max_acceleration) + steps(spec.max_deceleration)
    };
    below_deadband(axes.linear) + below_deadband(axes.angular) + 2
}

impl LimitedRun {
    /// The run of `run`, its drive steered as the node steers it
    /// ([`MoveAxes::steering`]), its horizon TAIL_S past its planned end and the
    /// time the slowest floor of each axis takes over the legs the drive's
    /// aim adds past the plan: a half turn toward the target, a half turn back
    /// to its yaw, and the target's distance.
    fn start(
        axes: &BaseAxes,
        move_axes: &MoveAxes,
        stuck_below: [f64; 2],
        run: LimitedMove,
    ) -> Self {
        let plan = plan_move(
            run.target,
            run.tolerances.position,
            move_axes.linear,
            move_axes.angular,
            run.duration_s,
        );
        let distance = run.target.x().hypot(run.target.y());
        let after_end_s = TAIL_S
            + 2.0 * PI / slowest_floor(move_axes.angular)
            + distance / slowest_floor(move_axes.linear);
        let steering = move_axes.steering(run.tolerances.yaw, run.rotate_to_heading_min_angle);
        Self {
            controller: MoveController::new(run.target, plan, run.tolerances, steering),
            limiter: axes
                .limiter_settings(FREQUENCY_HZ)
                .expect("the test's axes")
                .start(),
            planned_s: plan.duration_s,
            steps: ((plan.duration_s + after_end_s) / DT).ceil() as i64,
            idle_steps: idle_steps(axes),
            stuck_below,
            pose: PlanarPose::IDENTITY,
            now_ns: 0,
        }
    }

    /// This run with the base rolling ahead at `speed` (m/s) as the move
    /// starts, as on a move admitted the moment a leader's stream ends: the
    /// limiter held at `speed` over two seconds of steps before the start,
    /// longer than its ramp to `speed` takes, the base where it stands.
    fn rolling(mut self, speed: f64) -> Self {
        let roll = PlanarTwist::new(speed, 0.0, 0.0).expect("a finite speed");
        for step in -40..=0 {
            let now_ns = step * STEP_NS;
            self.limiter.take_setpoint(roll, now_ns);
            self.limiter.tick(now_ns);
        }
        assert_eq!(self.limiter.last_velocity(), roll, "the limiter at {speed}");
        self
    }

    /// Whether the run has not yet reached its horizon.
    fn before_horizon(&self) -> bool {
        self.now_ns < self.steps * STEP_NS
    }

    /// One step: the move's command at the pose, the limiter at the velocity
    /// of its last step, and the base moved by what the limiter executes past
    /// its deadband, which this gives.
    fn step(&mut self) -> PlanarTwist {
        self.now_ns += STEP_NS;
        let command = self
            .controller
            .command(self.pose, self.limiter.last_velocity(), DT);
        self.limiter.take_setpoint(command, self.now_ns);
        let executed = self.limiter.tick(self.now_ns).unwrap_or(PlanarTwist::ZERO);
        self.pose = moved(self.pose, executed, self.stuck_below, DT);
        executed
    }

    /// Whether, at or after the planned end, the base rests within both
    /// tolerances.
    fn settled(&self) -> bool {
        self.now_ns >= nanoseconds(self.planned_s)
            && self.limiter.last_velocity() == PlanarTwist::ZERO
            && self.controller.within_tolerances(self.pose)
    }

    /// Steps the run until, at or after the planned end, the base rests
    /// within both tolerances: unsettled once it stands outside them
    /// executing 0 on both axes for more than its idle steps in a row, or at
    /// the horizon.
    fn settle(mut self) -> Result<(), Unsettled> {
        let mut idle = 0;
        while self.before_horizon() {
            let executed = self.step();
            let outside = !self.controller.within_tolerances(self.pose);
            idle = if outside && executed == PlanarTwist::ZERO {
                idle + 1
            } else {
                0
            };
            if idle > self.idle_steps {
                return Err(Unsettled::Idle(self.pose));
            }
            if self.settled() {
                return Ok(());
            }
        }
        Err(Unsettled::Late(self.pose))
    }

    /// The farthest pose the base reaches the way it first moves along the
    /// axis `along` of a velocity: the pose before the step at which the
    /// limiter's velocity along it comes to 0 or turns the other way, as it
    /// does once the leg ends, whether the base comes to rest or the next leg
    /// turns it back. None when it does not move along the axis by the
    /// horizon.
    fn farthest(mut self, along: fn(PlanarTwist) -> f64) -> Option<PlanarPose> {
        let mut way = None;
        while self.before_horizon() {
            let before = self.pose;
            let executed = along(self.step());
            way = way.or((executed != 0.0).then_some(executed.signum()));
            if way.is_some_and(|way| way * along(self.limiter.last_velocity()) <= 0.0) {
                return Some(before);
            }
        }
        None
    }
}

/// Asserts that `run` through the limiter of `axes` comes to rest within its
/// tolerances ([`LimitedRun::settle`]).
fn assert_settles(axes: &BaseAxes, move_axes: &MoveAxes, stuck_below: [f64; 2], run: LimitedMove) {
    let moving = format!("{run:?} on {axes:?}, stuck below {stuck_below:?},");
    match LimitedRun::start(axes, move_axes, stuck_below, run).settle() {
        Ok(()) => {}
        Err(Unsettled::Idle(pose)) => {
            panic!("{moving} stands still at {pose:?} outside its tolerances")
        }
        Err(Unsettled::Late(pose)) => panic!("{moving} stands at {pose:?} at its horizon"),
    }
}

/// The rig's axes, with their deadbands or none, as the launcher's simulated
/// base gives.
fn any_rig_axes(tc: &TestCase) -> BaseAxes {
    match tc.draw(gs::booleans()) {
        true => AXES,
        false => BaseAxes {
            linear: AxisSpec {
                deadband: 0.0,
                ..AXES.linear
            },
            angular: AxisSpec {
                deadband: 0.0,
                ..AXES.angular
            },
        },
    }
}

/// A target within `reach` (m) along x and y of the robot frame, at any
/// heading.
fn target_within(tc: &TestCase, reach: f64) -> PlanarPose {
    pose(
        tc.draw(gs::floats().min_value(-reach).max_value(reach)),
        tc.draw(gs::floats().min_value(-reach).max_value(reach)),
        tc.draw(gs::floats().min_value(-PI).max_value(PI)),
    )
}

/// A move along `move_axes`: its tolerances from the finest the axes take up
/// to 5 cm, or twice the finest, and past a half turn, its target within 3 m
/// or within four position tolerances of the robot frame, any duration up to
/// 60 s, and a rotate-to-heading angle from the least the node takes, twice
/// the finest yaw, up to a half turn.
fn drawn_move(tc: &TestCase, move_axes: &MoveAxes) -> LimitedMove {
    let finest = move_axes.finest;
    let tolerances = Tolerances {
        position: tc.draw(
            gs::floats()
                .min_value(finest.position)
                .max_value(0.05_f64.max(2.0 * finest.position)),
        ),
        yaw: tc.draw(gs::floats().min_value(finest.yaw).max_value(3.5)),
    };
    let reach = match tc.draw(gs::booleans()) {
        true => 3.0,
        false => 4.0 * tolerances.position,
    };
    LimitedMove {
        target: target_within(tc, reach),
        duration_s: tc.draw(gs::floats().min_value(0.0).max_value(60.0)),
        tolerances,
        rotate_to_heading_min_angle: tc
            .draw(gs::floats().min_value(move_axes.least_aim()).max_value(PI)),
    }
}

/// A deadband of `spec`: a whole number of steps of its acceleration or
/// deceleration up to four, on which the limiter's ramp lands, or any up to
/// four steps of its acceleration.
fn drawn_deadband(tc: &TestCase, spec: AxisSpec) -> f64 {
    if tc.draw(gs::booleans()) {
        let steps: u32 = tc.draw(gs::integers().min_value(0).max_value(4));
        let rate = match tc.draw(gs::booleans()) {
            true => spec.max_acceleration,
            false => spec.max_deceleration,
        };
        return f64::from(steps) * (rate / FREQUENCY_HZ);
    }
    tc.draw(
        gs::floats()
            .min_value(0.0)
            .max_value(4.0 * spec.max_acceleration * DT),
    )
}

// A drive toward a target 0.5 mm ahead and 0.9 mm to the left, 1.03 mm away,
// outside the rig's finest position tolerance, 1 mm, at a bearing of 1.06
// rad, within an aim of 1.2 rad, runs at the rig's 0.02 m/s floor, 1 mm a
// step, and passes the target, which then lies 0.5 mm behind, within the
// position tolerance, and 0.9 mm abeam. The base turns toward the target and
// drives to it, and never backs up: a drive backs up only to a target behind
// the base past its overshoot bound, 1 mm on the rig.
#[test]
fn a_drive_that_passes_a_target_abeam_turns_toward_it() {
    let axes = move_axes(&AXES);
    let run = LimitedMove {
        target: pose(0.0005, 0.0009, 0.0),
        duration_s: 0.0,
        tolerances: Tolerances {
            position: axes.finest.position,
            yaw: PI,
        },
        rotate_to_heading_min_angle: 1.2,
    };
    let mut limited = LimitedRun::start(&AXES, &axes, [0.0; 2], run);
    while !limited.settled() {
        assert!(
            limited.before_horizon(),
            "{run:?} stands at {:?}",
            limited.pose
        );
        let executed = limited.step();
        assert!(
            executed.linear_x() >= 0.0,
            "{run:?} backs up at {:?}",
            limited.pose
        );
    }
}

// A move admitted the moment a leader's stream ends starts with the limiter
// still carrying the base ahead. On the rig's limits at 0.5 m/s, toward a
// target 13 mm ahead within 2 cm, the base rolls past the target and out of
// the tolerance: the limiter brings it to rest, and it backs up to the target
// and rests there, its heading held, the base never turning.
#[test]
fn a_base_rolling_past_its_target_backs_up_to_it() {
    let axes = move_axes(&AXES);
    let run = LimitedMove {
        target: pose(0.013, 0.0, 0.0),
        duration_s: 0.0,
        tolerances: Tolerances {
            position: 0.02,
            yaw: 0.05,
        },
        rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
    };
    let mut limited = LimitedRun::start(&AXES, &axes, [0.0; 2], run).rolling(0.5);
    let mut backed_up = false;
    while !limited.settled() {
        assert!(
            limited.before_horizon(),
            "{run:?} rolling at 0.5 m/s stands at {:?}",
            limited.pose
        );
        let executed = limited.step();
        assert_eq!(
            executed.angular_z(),
            0.0,
            "{run:?} turns at {:?}",
            limited.pose
        );
        backed_up |= executed.linear_x() < 0.0;
    }
    assert!(backed_up, "{run:?} rests at {:?}", limited.pose);
}

/// The rig's base turning at up to 1 rad/s, at 1 rad/s^2 each way, with a
/// deadband of 0.2 rad/s: the limiter's ramp from rest executes from its
/// fourth step, at 0.2 rad/s.
const DEADBAND_OF_FOUR_STEPS: BaseAxes = BaseAxes {
    angular: AxisSpec {
        min_velocity: -1.0,
        max_velocity: 1.0,
        max_acceleration: 1.0,
        max_deceleration: 1.0,
        deadband: 0.2,
    },
    ..AXES
};

// A turn of 0.5 rad in place through a deadband of four steps of the
// acceleration, its floor raised to just above the deadband, 0.2 rad/s: the
// finest yaw tolerance is a step at the floor, 0.01 rad, and the stop from
// it at 0.15, 0.1 and 0.05 rad/s, 0.015 rad, each step counted though the
// limiter executes those below the deadband as 0. The base rests within that
// tolerance.
#[test]
fn a_turn_through_a_deadband_of_several_steps_rests_within_its_tolerances() {
    let axes = move_axes(&DEADBAND_OF_FOUR_STEPS);
    assert!((axes.finest.yaw - 0.025).abs() < 1e-6, "{axes:?}");
    let run = LimitedMove {
        target: pose(0.0, 0.0, 0.5),
        duration_s: 0.0,
        tolerances: axes.finest,
        rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
    };
    assert_settles(&DEADBAND_OF_FOUR_STEPS, &axes, [0.0; 2], run);
}

/// The rig's base turning at 1.7 rad/s^2 up and 0.85 rad/s^2 down, with a
/// deadband of 0.17 rad/s, two steps of the acceleration and four of the
/// deceleration at 20 Hz: the limiter's ramp from rest comes to
/// 0.16999999999999998 rad/s on its second step, a unit in the last place
/// below the deadband, and executes 0 there.
const DEADBAND_ON_THE_STEP_LATTICE: BaseAxes = BaseAxes {
    angular: AxisSpec {
        max_acceleration: 1.7,
        max_deceleration: 0.85,
        deadband: 0.17,
        ..AXES.angular
    },
    ..AXES
};

// A turn of 0.0095 rad from rest through DEADBAND_ON_THE_STEP_LATTICE at a
// floor of 0.4 rad/s ramps until a step executes, passes its end, and comes
// past it by at most the finest yaw tolerance: a step at the floor, 0.02 rad,
// and the stop from it at 0.0425 rad/s a step, 0.084375 rad. The move is
// given a yaw tolerance below the turn, finer than the node takes, so that
// the turn runs.
#[test]
fn a_turn_through_a_deadband_on_the_limiters_step_lattice_moves_and_passes_its_end_within_its_finest()
 {
    let slowest = SlowestSpeeds {
        turn_rate: 0.4,
        forward: MIN_FORWARD_SPEED_M_S,
        backward: MIN_BACKWARD_SPEED_M_S,
    };
    let axes = DEADBAND_ON_THE_STEP_LATTICE.move_axes(slowest, DT);
    assert!((axes.finest.yaw - 0.104_375).abs() < 1e-12, "{axes:?}");
    let run = LimitedMove {
        target: pose(0.0, 0.0, 0.0095),
        duration_s: 0.0,
        tolerances: Tolerances {
            position: axes.finest.position,
            yaw: 0.001,
        },
        rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
    };
    let past = LimitedRun::start(&DEADBAND_ON_THE_STEP_LATTICE, &axes, [0.0; 2], run)
        .farthest(|velocity| velocity.angular_z())
        .map(|farthest| farthest.yaw() - run.target.yaw());
    assert!(
        past.is_some_and(|past| (0.0..=axes.finest.yaw).contains(&past)),
        "{run:?} comes {past:?} rad past its end"
    );
}

// On the rig's limits without deadbands and every floor at 0.5, a turn at its
// floor passes its end by up to the finest yaw, 0.045 rad. A move asked for 4
// s to a target 0.5 m to the left within 0.125 m and that yaw tolerance turns
// toward the target, which then lies within the finest yaw of the heading,
// and its drive, aimed within twice that, holds its bearing: the base rests
// within its tolerances by TAIL_S past its planned end.
#[test]
fn a_drive_aimed_within_twice_the_finest_yaw_holds_its_bearing() {
    let axes = BaseAxes {
        linear: AxisSpec {
            deadband: 0.0,
            ..AXES.linear
        },
        angular: AxisSpec {
            deadband: 0.0,
            ..AXES.angular
        },
    };
    let slowest = SlowestSpeeds {
        turn_rate: 0.5,
        forward: 0.5,
        backward: 0.5,
    };
    let move_axes = axes.move_axes(slowest, DT);
    assert!(
        (move_axes.finest.yaw - 0.045).abs() < 1e-12,
        "{move_axes:?}"
    );
    let run = LimitedMove {
        target: pose(0.0, 0.5, 1.0),
        duration_s: 4.0,
        tolerances: Tolerances {
            position: 0.125,
            yaw: move_axes.finest.yaw,
        },
        rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
    };
    let mut limited = LimitedRun::start(&axes, &move_axes, [0.0; 2], run);
    let settled_by_ns = nanoseconds(limited.planned_s + TAIL_S);
    while !limited.settled() {
        assert!(
            limited.now_ns < settled_by_ns,
            "{run:?} stands at {:?} {TAIL_S} s after its planned end",
            limited.pose
        );
        limited.step();
    }
}

// A turn floor of 1 urad/s on an axis without a deadband turns 50 nrad a step
// at 20 Hz, below Spin's end: the node takes the base, its finest yaw
// tolerance is Spin's end, and a turn of more than it runs to its end, the
// base resting within it.
#[test]
fn the_finest_yaw_tolerance_is_at_least_spins_end() {
    let mut slow_turn = params();
    slow_turn.min_turn_rate_rad_s = 1e-6;
    slow_turn.angular_limits.deadband = 0.0;
    let axes = BaseParameters::parse(&slow_turn)
        .expect("the node takes the base")
        .move_axes;
    assert_eq!(axes.finest.yaw, TURN_END_RAD);
    let without_deadband = BaseAxes {
        angular: AxisSpec {
            deadband: 0.0,
            ..AXES.angular
        },
        ..AXES
    };
    for yaw in [5e-7, 1.5e-6, 1e-5, -3e-6] {
        let run = LimitedMove {
            target: pose(0.0, 0.0, yaw),
            duration_s: 0.0,
            tolerances: axes.finest,
            rotate_to_heading_min_angle: ROTATE_TO_HEADING_MIN_ANGLE_RAD,
        };
        assert_settles(&without_deadband, &axes, [0.0; 2], run);
    }
}

// On the rig's limits, with their deadbands or none, any move comes to rest
// within both tolerances ([`drawn_move`], [`LimitedRun::settle`]).
#[hegel::test]
fn a_move_through_the_limiter_rests_within_its_tolerances(tc: TestCase) {
    let axes = any_rig_axes(&tc);
    let move_axes = move_axes(&axes);
    let run = drawn_move(&tc, &move_axes);
    assert_settles(&axes, &move_axes, [0.0; 2], run);
}

// While the base stands outside its tolerances, it moves again within the
// steps its axes spend below their deadbands, and it comes to rest within its
// tolerances ([`LimitedRun::settle`]): on the rig's limits with each
// deadband drawn ([`drawn_deadband`]), floors from the rig's slowest speeds
// up to the speed, each raised to just above the deadband ([`leg_floor`]),
// on the limits the node takes ([`BaseParameters::parse`]), and any move
// ([`drawn_move`]).
#[hegel::test(test_cases = 500)]
fn a_base_outside_its_tolerances_moves_again_and_rests_within_them(tc: TestCase) {
    let axes = BaseAxes {
        linear: AxisSpec {
            deadband: drawn_deadband(&tc, AXES.linear),
            ..AXES.linear
        },
        angular: AxisSpec {
            deadband: drawn_deadband(&tc, AXES.angular),
            ..AXES.angular
        },
    };
    let floor =
        |slowest: f64, fastest: f64| tc.draw(gs::floats().min_value(slowest).max_value(fastest));
    let slowest = SlowestSpeeds {
        turn_rate: floor(MIN_TURN_RATE_RAD_S, axes.angular.max_velocity),
        forward: floor(MIN_FORWARD_SPEED_M_S, axes.linear.max_velocity),
        backward: floor(MIN_BACKWARD_SPEED_M_S, axes.linear.max_velocity),
    };
    let Ok(taken) = BaseParameters::parse(&params_with(&axes, slowest)) else {
        tc.reject()
    };
    let run = drawn_move(&tc, &taken.move_axes);
    assert_settles(&axes, &taken.move_axes, [0.0; 2], run);
}

// On botshare_sim's floors, above a step of the deceleration, any move comes
// to rest within both tolerances ([`drawn_move`]), on a base that executes
// what the limiter gives, or one that stands still below 0.01 m/s and 0.05
// rad/s, the turn at which Isaac Sim's botshare base stands.
#[hegel::test]
fn a_move_on_floors_above_a_step_of_the_deceleration_rests_within_its_tolerances(tc: TestCase) {
    let axes = botshare_sim_move_axes();
    let run = drawn_move(&tc, &axes);
    let stuck_below = match tc.draw(gs::booleans()) {
        true => [0.01, 0.05],
        false => [0.0; 2],
    };
    assert_settles(&BOTSHARE_SIM_AXES, &axes, stuck_below, run);
}

// A leg comes past its end by at most the finest tolerance of its axis
// ([`LimitedRun::farthest`]), a turn also no more than Spin's end short of
// it: on drawn speeds, accelerations, decelerations, deadbands
// ([`drawn_deadband`]) and floors up to the speed, on the limits the node
// takes ([`BaseParameters::parse`]), for any duration up to 60 s, a turn in
// place through up to 3 rad or a drive ahead of up to 3 m. The move is given
// tolerances below the leg, finer than the node takes, so that the leg runs.
#[hegel::test(test_cases = 500)]
fn a_leg_comes_to_rest_past_its_end_within_its_finest_tolerance(tc: TestCase) {
    let axis = |fastest: f64| {
        let speed = tc.draw(gs::floats().min_value(fastest / 10.0).max_value(fastest));
        let spec = AxisSpec {
            min_velocity: -speed,
            max_velocity: speed,
            max_acceleration: tc.draw(gs::floats().min_value(0.5).max_value(5.0)),
            max_deceleration: tc.draw(gs::floats().min_value(0.5).max_value(5.0)),
            deadband: 0.0,
        };
        AxisSpec {
            deadband: drawn_deadband(&tc, spec),
            ..spec
        }
    };
    let (linear, angular) = (axis(1.0), axis(3.0));
    let floor = |spec: AxisSpec| {
        tc.draw(
            gs::floats()
                .min_value(spec.max_velocity / 100.0)
                .max_value(spec.max_velocity),
        )
    };
    let slowest = SlowestSpeeds {
        turn_rate: floor(angular),
        forward: floor(linear),
        backward: floor(linear),
    };
    let drawn = peppygen::Parameters {
        rotate_to_heading_min_angle_rad: PI,
        ..params_with(&BaseAxes { linear, angular }, slowest)
    };
    let Ok(taken) = BaseParameters::parse(&drawn) else {
        tc.reject()
    };
    let finest = taken.move_axes.finest;
    let turning = tc.draw(gs::booleans());
    let target = match turning {
        true => {
            let yaw: f64 = tc.draw(gs::floats().min_value(1e-5).max_value(3.0));
            pose(0.0, 0.0, if tc.draw(gs::booleans()) { yaw } else { -yaw })
        }
        false => pose(
            tc.draw(gs::floats().min_value(1e-6).max_value(3.0)),
            0.0,
            0.0,
        ),
    };
    let run = LimitedMove {
        target,
        duration_s: tc.draw(gs::floats().min_value(0.0).max_value(60.0)),
        tolerances: Tolerances {
            position: 1e-9,
            yaw: 1e-9,
        },
        rotate_to_heading_min_angle: PI,
    };
    let along: fn(PlanarTwist) -> f64 = match turning {
        true => |velocity| velocity.angular_z(),
        false => |velocity| velocity.linear_x(),
    };
    let farthest = LimitedRun::start(&taken.axes, &taken.move_axes, [0.0; 2], run)
        .farthest(along)
        .unwrap_or_else(|| panic!("{run:?} on {:?} does not move", taken.axes));
    let (past, most, least) = match turning {
        true => (
            target.yaw().signum() * normalize_angle(farthest.yaw() - target.yaw()),
            finest.yaw,
            -TURN_END_RAD,
        ),
        false => (farthest.x() - target.x(), finest.position, 0.0),
    };
    assert!(
        past >= least && past <= most + 1e-12,
        "{run:?} on {:?} comes {past} past its end, the finest {most}",
        taken.axes
    );
}

// A move that starts while the limiter still carries the base ahead brings
// that speed down at the deceleration before its turn starts, as it brings
// down a leg of its own.
#[test]
fn a_move_started_rolling_ahead_winds_the_roll_down_before_it_turns() {
    let target = pose(0.0, 0.0, 1.57);
    let plan = plan_move(target, TOLERANCES.position, LINEAR, ANGULAR, 0.0);
    let rolling = PlanarTwist::new(0.3, 0.0, 0.0).unwrap();
    let mut controller = rig_controller(target, plan, TOLERANCES);
    let first = controller.command(PlanarPose::IDENTITY, rolling, DT);
    assert_eq!(first.angular_z(), 0.0, "{first:?}");
    assert!(
        (first.linear_x() - (0.3 - LINEAR.deceleration * DT)).abs() < 1e-12,
        "{first:?}"
    );
}

// A move that has not completed by the end of its settle timeout names each
// tolerance the base stands past with its value, then what to do by how the
// base stands, each value to send the least that takes where the base stands,
// rounded up.
#[test]
fn an_unsettled_move_names_the_bounds_it_misses_and_what_to_do() {
    let controller = fastest_move_to(pose(2.0, 0.0, 0.0));
    let still = PlanarTwist::ZERO;
    let creeping = PlanarTwist::new(0.004, 0.0, 0.0).expect("a finite twist");
    let driving = PlanarTwist::new(0.05, 0.0, 0.0).expect("a finite twist");
    let ramping = PlanarTwist::new(0.001, 0.0, 0.0).expect("a finite twist");
    assert_eq!(
        controller.unsettled(pose(1.9636, 0.0, 0.0), still, still, Stillness::AtRest),
        "the base stands 0.036 m and 0.000 rad from the target at the end of its settle timeout, \
         past settle_position_tolerance_m 0.020, with the base at rest: send a \
         settle_position_tolerance_m of at least 0.0364"
    );
    assert_eq!(
        controller.unsettled(pose(1.95, 0.0, 0.05), still, still, Stillness::AtRest),
        "the base stands 0.050 m and 0.050 rad from the target at the end of its settle timeout, \
         past settle_position_tolerance_m 0.020 and past settle_orientation_tolerance_rad 0.030, \
         with the base at rest: send a settle_position_tolerance_m of at least 0.05 and a \
         settle_orientation_tolerance_rad of at least 0.05"
    );
    assert_eq!(
        controller.unsettled(pose(1.95, 0.0, 0.0), still, creeping, Stillness::Moving),
        "the base stands 0.050 m and 0.000 rad from the target at the end of its settle timeout, \
         past settle_position_tolerance_m 0.020, while the base has not come to rest, measuring \
         0.004 m/s along x and 0.000 rad/s: send a longer settle_timeout_s, or a \
         settle_position_tolerance_m of at least 0.05"
    );
    assert_eq!(
        controller.unsettled(pose(1.99, 0.0, 0.0), creeping, creeping, Stillness::Moving),
        "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
         within both tolerances, while the base has not come to rest, measuring 0.004 m/s along \
         x and 0.000 rad/s: send a longer settle_timeout_s"
    );
    assert_eq!(
        controller.unsettled(pose(1.964, 0.0, 0.0), driving, still, Stillness::Held),
        "the base stands 0.036 m and 0.000 rad from the target at the end of its settle timeout, \
         past settle_position_tolerance_m 0.020, and the base rests while move_base drives it at \
         0.050 m/s along x and 0.000 rad/s, so something holds it, such as an obstacle: clear its \
         way and send the move again"
    );
    assert_eq!(
        controller.unsettled(pose(1.99, 0.0, 0.0), driving, still, Stillness::Held),
        "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
         within both tolerances, and the base rests while move_base drives it at 0.050 m/s along \
         x and 0.000 rad/s, so something holds it, such as an obstacle: clear its way and send \
         the move again"
    );
    assert_eq!(
        controller.unsettled(pose(1.99, 0.0, 0.0), ramping, still, Stillness::BetweenLegs),
        "the base stands 0.010 m and 0.000 rad from the target at the end of its settle timeout, \
         within both tolerances, and the base rests at the start or the end of a leg of \
         move_base, its command 0.001 m/s along x and 0.000 rad/s: send a longer settle_timeout_s"
    );
}
