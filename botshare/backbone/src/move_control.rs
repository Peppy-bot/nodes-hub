//! move_base on a differential base: the turn toward the target, the drive
//! to it and the turn to the target yaw, planned against describe_base's limits,
//! then steered each step on the base's odometry through base_state's
//! limiter.
//!
//! The plan times each leg as the fastest move from rest to rest under the
//! axis's speed, acceleration and deceleration limits. A longer requested
//! duration scales each leg's speed by the fastest duration over the
//! requested one, and the planned end lies at the requested duration.
//!
//! A turn commands Nav2 1.5.2's Spin rate (nav2_behaviors plugins/spin.cpp,
//! `Spin::onCycleUpdate`, lines 124-125): the speed from which the
//! deceleration stops it on its angle, at most the leg's speed, and at least
//! the node's `min_turn_rate_rad_s`, Spin's min_rotational_vel, within the
//! axis's speed the way it turns. The drive commands Nav2 1.5.2's
//! DriveOnHeading velocity (nav2_behaviors include/nav2_behaviors/plugins/
//! drive_on_heading.hpp, `DriveOnHeading::onCycleUpdate`, lines 142-164):
//! angular 0, the leg's speed reached from the limiter's velocity by at most
//! acceleration x dt and deceleration x dt a step, at most the speed from
//! which the deceleration stops the base on the distance that remains along
//! the heading, and at least the node's `min_forward_speed_m_s` ahead and
//! `min_backward_speed_m_s` backward, DriveOnHeading's and BackUp's
//! minimum_speed, within the axis's speed that way. The drive ramps from the
//! limiter's velocity, where DriveOnHeading ramps from its own last command,
//! `last_vel_` (drive_on_heading.hpp:142, :175). That speed is
//! [`AxisProfile::stopping_speed`], Spin's and DriveOnHeading's
//! sqrt(2 x deceleration x remaining) taken on the limiter's steps. Each
//! floor is at least just above the axis's deadband, below which base_state's
//! limiter executes the axis as 0 ([`leg_floor`]).
//!
//! A leg ends on its measured progress, as Spin and DriveOnHeading end. A
//! turn ends once less than [`TURN_END_RAD`] of it remains on the odometry,
//! a turn past its angle included (spin.cpp:118-122), and a drive once the
//! odometry has covered its distance along the heading, its target 0 or less
//! ahead along the way it drives (drive_on_heading.hpp:131-134). The leg then
//! commands 0 on its axis, as Spin and DriveOnHeading stop the robot
//! (spin.cpp:120, drive_on_heading.hpp:132), and base_state's limiter brings
//! the base to rest at the deceleration. A leg on its stopping speed stops on
//! its end, and a leg at its floor passes its end by at most the step it
//! measured past it and the limiter's stop from the floor
//! ([`AxisProfile::overshoot_bound`]). A leg that ends with the base outside
//! the tolerances starts again from where the base stands. move_base refuses
//! a tolerance finer than the overshoot bound of its axis, and a yaw
//! tolerance finer than [`TURN_END_RAD`] ([`MoveAxes`]).
//!
//! Each leg runs to its end, and a leg on the other axis starts once the
//! last has come to 0. The drive starts when its target lies ahead, and the
//! base turns toward the target otherwise. The drive holds its aim: once the
//! target's bearing leaves the yaw tolerance, held to at least twice the
//! finest yaw and at most the node's `rotate_to_heading_min_angle_rad`
//! ([`MoveAxes::aim`]), the base turns toward the target again and drives
//! on. A base that drives backward backs up to a target that lies behind it
//! past the drive's overshoot bound.

use std::f64::consts::PI;

use control_core::chase::rate_limited;
use control_core::planar_pose::PlanarPose;
use control_core::twist::PlanarTwist;
use frame_tree::arithmetic::normalize_angle;

use crate::rest::Stillness;

/// How far above its deadband a floored command stands, as a share of the
/// deadband: past the rounding of the limiter's sums, which can land a
/// command of exactly the deadband just below it. Each step's sum rounds by
/// at most half a unit in the last place of the axis's speed, 2^-53 of it,
/// and the error of a ramp grows by that at most each step, so this margin
/// covers 1e-6 x 2^53 (about 9e9) steps' roundings times the deadband over
/// the speed: for a deadband a thousandth of the speed, nine million steps,
/// two and a half hours of ramping at the limiter's fastest rate, 1 kHz.
const ABOVE_DEADBAND: f64 = 1e-6;

/// The slowest speed (a magnitude) a leg commands toward a way whose fastest
/// speed is `fastest`: `slowest`, the node's minimum that way, at least just
/// above the axis's `deadband` and at most `fastest`, as Spin clamps its rate
/// between min_rotational_vel and max_rotational_vel (spin.cpp:125).
pub fn leg_floor(slowest: f64, deadband: f64, fastest: f64) -> f64 {
    slowest.max(deadband * (1.0 + ABOVE_DEADBAND)).min(fastest)
}

/// One way an axis moves: the speed of a leg that way and its floor, the
/// slowest speed such a leg commands while it runs ([`leg_floor`]), each a
/// magnitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Way {
    pub speed: f64,
    pub floor: f64,
}

/// The limits of one axis of the base that move_base plans and steers
/// under: the way toward the axis's positive direction (ahead, or
/// counterclockwise) and the way toward its negative one, and its
/// acceleration and deceleration, each above 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisProfile {
    pub positive: Way,
    pub negative: Way,
    pub acceleration: f64,
    pub deceleration: f64,
}

impl AxisProfile {
    /// The way toward the axis's positive direction when `positive`, and
    /// toward its negative one otherwise.
    fn way(&self, positive: bool) -> Way {
        if positive {
            self.positive
        } else {
            self.negative
        }
    }

    /// This profile with each way's speed times `scale`, its floors kept.
    fn scaled(&self, scale: f64) -> Self {
        let scaled = |way: Way| Way {
            speed: way.speed * scale,
            ..way
        };
        Self {
            positive: scaled(self.positive),
            negative: scaled(self.negative),
            ..*self
        }
    }

    /// The duration (s) of the fastest move over `distance` from rest to
    /// rest, toward the axis's negative direction when negative: a ramp up,
    /// a cruise at that way's speed when the distance allows one, and a
    /// ramp down.
    pub fn travel_time(&self, distance: f64) -> f64 {
        let Self {
            acceleration,
            deceleration,
            ..
        } = *self;
        let speed = self.way(distance >= 0.0).speed;
        let distance = distance.abs();
        if distance == 0.0 {
            return 0.0;
        }
        let ramps = speed * speed / (2.0 * acceleration) + speed * speed / (2.0 * deceleration);
        if distance >= ramps {
            return speed / acceleration + speed / deceleration + (distance - ramps) / speed;
        }
        let peak =
            (2.0 * distance * acceleration * deceleration / (acceleration + deceleration)).sqrt();
        peak / acceleration + peak / deceleration
    }

    /// The distance the axis covers, signed as `speed`, while base_state's
    /// limiter brings `speed` to rest, slowing it by one step of the
    /// deceleration, `a` = deceleration x `dt`, at each step of `dt` (s): a
    /// step at each of the magnitudes |speed| - a, |speed| - 2a, ... above 0.
    /// The limiter executes a step below the axis's deadband as 0, so the
    /// base covers at most this.
    fn stopping_distance(&self, speed: f64, dt: f64) -> f64 {
        let step = self.deceleration * dt;
        let magnitude = speed.abs();
        let steps = ((magnitude / step).ceil() - 1.0).max(0.0);
        speed.signum() * dt * steps * (magnitude - step * (steps + 1.0) / 2.0)
    }

    /// How far past its end a leg along the axis comes to rest at most, over
    /// steps of `dt` (s): one step at its way's floor and base_state's
    /// limiter's stop from the floor, the longer of each way the axis moves.
    /// A leg commands its stopping speed, or its floor where that is faster,
    /// and the limiter follows that command down a step of the deceleration
    /// at a time: on its stopping speed a leg stops on its end, and at its
    /// floor it passes its end by at most the step it measured past it and
    /// the stop ([`AxisProfile::stopping_distance`]).
    fn overshoot_bound(&self, dt: f64) -> f64 {
        [self.positive, self.negative]
            .into_iter()
            .filter(|way| way.speed > 0.0)
            .map(|way| way.floor * dt + self.stopping_distance(way.floor, dt))
            .fold(0.0, f64::max)
    }

    /// The fastest floor (a magnitude) whose overshoot bound over steps of
    /// `dt` (s) is at most `bound` ([`AxisProfile::overshoot_bound`]): a step
    /// at a floor f and the limiter's stop from it cover the speeds f, f - a,
    /// ... above 0 a step each, the distance from which the stopping speed
    /// stops the axis ([`AxisProfile::stopping_speed`]).
    pub fn fastest_floor_within(&self, bound: f64, dt: f64) -> f64 {
        self.stopping_speed(bound, dt)
    }

    /// The speed (a magnitude) from which base_state's limiter, slowing the
    /// axis by one step of the deceleration, `a` = deceleration x `dt`, at
    /// each step of `dt` (s), covers exactly `remaining`: the first of the
    /// speeds f + n a, ..., f + a, f, with 0 < f <= a, that cover it a step
    /// each. On the next step what remains takes the speed one `a` lower, so
    /// the limiter follows it and the axis stops on the end: Spin's and
    /// DriveOnHeading's sqrt(2 x deceleration x remaining), taken on the
    /// limiter's steps.
    fn stopping_speed(&self, remaining: f64, dt: f64) -> f64 {
        let step = self.deceleration * dt;
        // What remains in steps of `a` covered over one `dt`: the speeds n a,
        // ..., a cover n (n + 1) / 2 of them.
        let steps = remaining / (step * dt);
        let triangle = |n: f64| n * (n + 1.0) / 2.0;
        let mut n = (((1.0 + 8.0 * steps).sqrt() - 1.0) / 2.0).floor();
        while n > 0.0 && triangle(n) >= steps {
            n -= 1.0;
        }
        while triangle(n + 1.0) < steps {
            n += 1.0;
        }
        let last = step * (steps - triangle(n)) / (n + 1.0);
        last + n * step
    }

    /// Spin's rate (rad/s), signed, of a turn going `turning` with
    /// `remaining` (rad) of it left, over a step of `dt` (s).
    fn turn_rate(&self, turning: Turning, remaining: f64, dt: f64) -> f64 {
        let way = self.way(turning == Turning::Counterclockwise);
        let rate = self.stopping_speed(remaining, dt).min(way.speed);
        turning.sign() * rate.max(way.floor)
    }

    /// DriveOnHeading's velocity (m/s), signed, toward a target `ahead` (m)
    /// along the heading, behind the base when negative, base_state's
    /// limiter at `speed` (m/s), over a step of `dt` (s).
    fn drive_velocity(&self, ahead: f64, speed: f64, dt: f64) -> f64 {
        let forward = ahead >= 0.0;
        let way = self.way(forward);
        let direction = drive_direction(ahead);
        let (lowest, highest) = if forward {
            (
                speed - self.deceleration * dt,
                speed + self.acceleration * dt,
            )
        } else {
            (
                speed - self.acceleration * dt,
                speed + self.deceleration * dt,
            )
        };
        let ramped = (direction * way.speed).clamp(lowest, highest);
        let to_stop = self.stopping_speed(ahead.abs(), dt);
        let capped = if to_stop < ramped.abs() {
            direction * to_stop
        } else {
            ramped
        };
        if capped.abs() < way.floor {
            direction * way.floor
        } else {
            capped
        }
    }
}

/// The direction a drive toward a target `ahead` (m) along the heading goes:
/// 1 ahead, -1 back toward a target behind the base.
fn drive_direction(ahead: f64) -> f64 {
    if ahead >= 0.0 { 1.0 } else { -1.0 }
}

/// What remains of a turn (rad) below which it ends: Spin's
/// (spin.cpp:118-122). A move's yaw tolerance is at least this, exactly
/// ([`MoveAxes::finer_yaw`]), so a heading outside it leaves its turn more
/// than this.
const TURN_END_RAD: f64 = 1e-6;

/// How far below the finest a value lies, as a share of the finest, and is
/// still taken: past the rounding of the sums that give the finest, which
/// lands botshare_sim's 5 mm at 0.005000000000000001.
const FINEST_SLACK: f64 = 1e-9;
/// The significant digits a refusal shows the finest with.
const SHOWN_DIGITS: i32 = 9;
/// Nav2 1.5.2's default goal yaw tolerance (rad), the most the finest yaw
/// of a base the node takes reaches ([`MoveAxes`]): SimpleGoalChecker's
/// yaw_goal_tolerance (nav2_controller/plugins/simple_goal_checker.cpp:55,
/// :91; nav2_bringup/params/nav2_params.yaml:122). A turn at its floor that
/// passes its end by more than this can leave the heading outside Nav2's
/// default goal.
pub const NAV2_GOAL_YAW_TOLERANCE_RAD: f64 = 0.25;

/// Whether `value` is finer than `finest`: below it by more than
/// [`FINEST_SLACK`] of it.
pub fn finer_than(value: f64, finest: f64) -> bool {
    value < finest - finest * FINEST_SLACK
}

/// Whether `value` lies past `bound`: above it by more than [`FINEST_SLACK`]
/// of it, past the rounding of the sums that give the bound and of those
/// that land within it.
fn lies_past(value: f64, bound: f64) -> bool {
    value > bound + bound * FINEST_SLACK
}

/// `finest` as a refusal shows it: rounded up to [`SHOWN_DIGITS`]
/// significant digits from half [`FINEST_SLACK`] below it, a value no finer
/// than `finest` ([`finer_than`]), the other half of the slack covering the
/// rounding of the scaling ([`shown_rounded`]).
pub fn shown_finest(finest: f64) -> f64 {
    shown_rounded(finest, f64::ceil)
}

/// `largest` as a refusal shows it: rounded down to [`SHOWN_DIGITS`]
/// significant digits from half [`FINEST_SLACK`] below it, a value below
/// `largest` by more than the rounding of the sums that give it
/// ([`shown_rounded`]).
pub fn shown_largest(largest: f64) -> f64 {
    shown_rounded(largest, f64::floor)
}

/// `value` at [`SHOWN_DIGITS`] significant digits, `round` taking half
/// [`FINEST_SLACK`] below it to a whole number of the last digit's units. A
/// value of 0, or one whose scale or rounding is not finite, shows as
/// itself.
fn shown_rounded(value: f64, round: fn(f64) -> f64) -> f64 {
    if value == 0.0 {
        return value;
    }
    let from = value - value * FINEST_SLACK / 2.0;
    let scale = 10f64.powi(SHOWN_DIGITS - 1 - from.log10().floor() as i32);
    let shown = round(from * scale) / scale;
    if scale.is_finite() && shown.is_finite() {
        shown
    } else {
        value
    }
}

/// The axes move_base plans and steers along, and the finest tolerances a
/// move along them takes: the overshoot bound of each axis
/// ([`AxisProfile::overshoot_bound`]), the yaw's at least [`TURN_END_RAD`],
/// within which no turn runs.
///
/// Proved: each leg runs and moves the base until its measured end, since it
/// commands at least its floor, above its deadband. A leg that starts at
/// rest, or from the end of another leg, passes its end by at most its axis's
/// bound, a turn also ending less than [`TURN_END_RAD`] short of it. A leg
/// the limiter starts faster, as on a move admitted the moment a leader's
/// stream ends while the base still rolls, passes it farther: the README's
/// move_base section names that start. A base at rest outside its
/// tolerances always has a leg that runs. Within the position tolerance, a
/// heading outside the yaw tolerance leaves more than [`TURN_END_RAD`] of its
/// turn. Outside it, the drive runs toward
/// a target ahead within its aim, at least twice the finest yaw
/// ([`MoveAxes::aim`]); a target ahead past the aim lies at a bearing past
/// the finest yaw, and a target with no part ahead at a bearing of at least
/// π/2, and the turn toward it runs, or, on a base that drives backward, the
/// drive backs up to a target behind the base past the drive's overshoot
/// bound ([`DriveSteering`]). A turn toward the target ends with the target
/// within the finest yaw of the heading, so within half the aim and ahead of
/// the base: the drive starts, and it holds its bearing until it grows by at
/// least the finest yaw. A drive comes to rest within its overshoot bound
/// past its end, so no drive reverses after its own end, and the base turns
/// toward a target it passed abeam.
///
/// Measured: a turn toward the target and the drive close to about P /
/// cos(Y) of the target, P the finest position tolerance and Y the finest
/// yaw, since the drive goes straight at a bearing of up to Y. While Y is at
/// most 0.25 rad, the most the node takes ([`NAV2_GOAL_YAW_TOLERANCE_RAD`]),
/// P / cos(Y) is at most 1.032 P. The properties of the unit tests draw
/// limits, deadbands, floors and moves over the domain the node takes, up to
/// that yaw, and each move settles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoveAxes {
    pub linear: AxisProfile,
    pub angular: AxisProfile,
    pub finest: Tolerances,
}

impl MoveAxes {
    /// The least aim of the drive (rad): twice the finest yaw. A turn toward
    /// the target comes to rest within the finest yaw of it, so the drive
    /// starts with at least the finest yaw of bearing to spare.
    pub fn least_aim(&self) -> f64 {
        2.0 * self.finest.yaw
    }

    /// The drive's aim (rad), the largest bearing at which it goes on toward
    /// its target: the yaw tolerance `yaw_tolerance`, at least
    /// [`MoveAxes::least_aim`] and at most `rotate_to_heading_min_angle`, as
    /// Nav2's regulated pure pursuit turns in place toward its path past its
    /// rotate_to_heading_min_angle.
    pub fn aim(&self, yaw_tolerance: f64, rotate_to_heading_min_angle: f64) -> f64 {
        yaw_tolerance
            .max(self.least_aim())
            .min(rotate_to_heading_min_angle)
    }

    /// How a move's drive holds its target with a yaw tolerance of
    /// `yaw_tolerance` (rad) and the node's `rotate_to_heading_min_angle`
    /// (rad): its aim ([`MoveAxes::aim`]), and its overshoot bound, the
    /// finest position tolerance.
    pub fn steering(&self, yaw_tolerance: f64, rotate_to_heading_min_angle: f64) -> DriveSteering {
        DriveSteering {
            aim: self.aim(yaw_tolerance, rotate_to_heading_min_angle),
            overshoot: self.finest.position,
        }
    }

    /// Whether a position tolerance of `position` (m) is finer than the
    /// finest ([`finer_than`]).
    pub fn finer_position(&self, position: f64) -> bool {
        finer_than(position, self.finest.position)
    }

    /// The finest position tolerance as a refusal shows it
    /// ([`shown_finest`]).
    pub fn shown_finest_position(&self) -> f64 {
        shown_finest(self.finest.position)
    }

    /// Whether a yaw tolerance of `yaw` (rad) is finer than the finest:
    /// below it by more than [`FINEST_SLACK`] of it, past the rounding of the
    /// overshoot bound ([`finer_than`]), or below [`TURN_END_RAD`] at all,
    /// within which no turn runs.
    pub fn finer_yaw(&self, yaw: f64) -> bool {
        finer_than(yaw, self.finest.yaw) || yaw < TURN_END_RAD
    }

    /// The finest yaw tolerance as a refusal shows it ([`shown_finest`]).
    pub fn shown_finest_yaw(&self) -> f64 {
        shown_finest(self.finest.yaw)
    }

    /// The axes `linear` and `angular` under base_state's limiter stepping
    /// every `dt` (s).
    pub fn new(linear: AxisProfile, angular: AxisProfile, dt: f64) -> Self {
        Self {
            linear,
            angular,
            finest: Tolerances {
                position: linear.overshoot_bound(dt),
                yaw: angular.overshoot_bound(dt).max(TURN_END_RAD),
            },
        }
    }
}

/// How a move's drive holds its target ([`MoveAxes::steering`]): its aim
/// (rad), the largest bearing at which it goes on toward the target, and its
/// overshoot bound (m), the most it comes to rest past its end, past which a
/// target behind the base is backed up to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriveSteering {
    pub aim: f64,
    pub overshoot: f64,
}

/// How close a move has to come: the robot frame's origin within
/// `position` (m) of the target's, its heading within `yaw` (rad).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    pub position: f64,
    pub yaw: f64,
}

/// The planned motion of a move: the limits each leg runs under, the speed
/// of each scaled to the requested duration, and how long the motion takes
/// (s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovePlan {
    pub linear: AxisProfile,
    pub angular: AxisProfile,
    pub duration_s: f64,
}

/// The legs of a move from the goal's frame's origin to `target`: the turn
/// toward it, the drive ahead to it and the turn to its yaw (rad, m, rad),
/// each turn the shorter way, clockwise when negative. A target within
/// `position_tolerance` of the origin is a turn in place.
fn legs(target: PlanarPose, position_tolerance: f64) -> [f64; 3] {
    let distance = target.x().hypot(target.y());
    if distance <= position_tolerance {
        return [0.0, 0.0, normalize_angle(target.yaw())];
    }
    let bearing = target.y().atan2(target.x());
    [bearing, distance, normalize_angle(target.yaw() - bearing)]
}

/// Plan the move to `target` under the base's linear and angular limits,
/// each leg at the speed of the way it goes, taking `requested_s` (s),
/// floored at the fastest the limits allow.
pub fn plan_move(
    target: PlanarPose,
    position_tolerance: f64,
    linear: AxisProfile,
    angular: AxisProfile,
    requested_s: f64,
) -> MovePlan {
    let [turn_toward, drive, turn_to_yaw] = legs(target, position_tolerance);
    let fastest = angular.travel_time(turn_toward)
        + linear.travel_time(drive)
        + angular.travel_time(turn_to_yaw);
    let duration_s = requested_s.max(fastest);
    let scale = if fastest > 0.0 {
        fastest / duration_s
    } else {
        1.0
    };
    MovePlan {
        linear: linear.scaled(scale),
        angular: angular.scaled(scale),
        duration_s,
    }
}

/// The way a turn goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turning {
    Counterclockwise,
    Clockwise,
}

impl Turning {
    /// The way that turns through `angle` (rad), counterclockwise when
    /// positive.
    fn through(angle: f64) -> Self {
        if angle >= 0.0 {
            Self::Counterclockwise
        } else {
            Self::Clockwise
        }
    }

    fn sign(self) -> f64 {
        match self {
            Self::Counterclockwise => 1.0,
            Self::Clockwise => -1.0,
        }
    }

    /// What remains (rad) of a turn going this way with `error` (rad) to
    /// turn through: negative once the turn passes its angle.
    fn remaining(self, error: f64) -> f64 {
        self.sign() * error
    }
}

/// The leg a move is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leg {
    TurnToward(Turning),
    Drive,
    TurnToYaw(Turning),
    /// Within both tolerances of the target: the move commands rest.
    Arrived,
}

/// Where the target stands from a pose of the robot frame.
#[derive(Clone, Copy, Debug)]
struct Offset {
    /// From the robot frame's origin to the target's (m).
    distance: f64,
    /// The angle from the heading to the target's origin (rad).
    bearing: f64,
    /// How far ahead along the heading the target's origin stands (m),
    /// behind when negative.
    ahead: f64,
    /// The shorter angle from the heading to the target yaw (rad).
    yaw: f64,
}

impl Offset {
    fn of(target: PlanarPose, pose: PlanarPose) -> Self {
        let (dx, dy) = (target.x() - pose.x(), target.y() - pose.y());
        let [ahead, _] = pose.apply_inverse([target.x(), target.y()]);
        Self {
            distance: pose.distance_to(target),
            bearing: normalize_angle(dy.atan2(dx) - pose.yaw()),
            ahead,
            yaw: pose.yaw_to(target),
        }
    }
}

/// The steering of one move, in the goal's frame.
#[derive(Debug)]
pub struct MoveController {
    target: PlanarPose,
    plan: MovePlan,
    tolerances: Tolerances,
    /// How the drive holds its target ([`MoveAxes::steering`]).
    steering: DriveSteering,
    /// The leg of the last command, none before the first.
    leg: Option<Leg>,
}

impl MoveController {
    pub fn new(
        target: PlanarPose,
        plan: MovePlan,
        tolerances: Tolerances,
        steering: DriveSteering,
    ) -> Self {
        Self {
            target,
            plan,
            tolerances,
            steering,
            leg: None,
        }
    }

    /// The distance (m) and the magnitude of the shorter angle (rad) from
    /// `pose` to the target.
    pub fn remaining(&self, pose: PlanarPose) -> (f64, f64) {
        (
            pose.distance_to(self.target),
            pose.yaw_to(self.target).abs(),
        )
    }

    /// Why the move has not completed by the end of its settle timeout, with
    /// the robot frame at `pose`, the base commanded `command`, measured at
    /// `measured` and standing as `stillness` says, and what to do: each
    /// tolerance the base stands past, with its value, then by how the base
    /// stands. A base that has not come to rest needs a longer
    /// settle_timeout_s, or looser tolerances where it stands past them; one
    /// held while move_base drives it, a clear way; one at the start or the
    /// end of a leg, a longer settle_timeout_s; and one at rest, looser
    /// tolerances. Each value to send is the least that takes
    /// where the base stands ([`shown_finest`]). A base at rest within both
    /// tolerances at the end of its settle has completed instead.
    pub fn unsettled(
        &self,
        pose: PlanarPose,
        command: PlanarTwist,
        measured: PlanarTwist,
        stillness: Stillness,
    ) -> String {
        let (distance, yaw) = self.remaining(pose);
        let missed: Vec<(&str, f64, f64)> = [
            (
                "settle_position_tolerance_m",
                self.tolerances.position,
                distance,
            ),
            ("settle_orientation_tolerance_rad", self.tolerances.yaw, yaw),
        ]
        .into_iter()
        .filter(|(_, tolerance, value)| value > tolerance)
        .collect();
        debug_assert!(
            stillness != Stillness::AtRest || !missed.is_empty(),
            "a move at rest within both tolerances at the end of its settle completes"
        );
        let bounds = if missed.is_empty() {
            "within both tolerances".to_string()
        } else {
            missed
                .iter()
                .map(|(name, tolerance, _)| format!("past {name} {tolerance:.3}"))
                .collect::<Vec<_>>()
                .join(" and ")
        };
        let looser = missed
            .iter()
            .map(|(name, _, value)| format!("a {name} of at least {}", shown_finest(*value)))
            .collect::<Vec<_>>()
            .join(" and ");
        let motion = match stillness {
            Stillness::Moving if missed.is_empty() => format!(
                "while the base has not come to rest, measuring {:.3} m/s along x and {:.3} \
                 rad/s: send a longer settle_timeout_s",
                measured.linear_x(),
                measured.angular_z()
            ),
            Stillness::Moving => format!(
                "while the base has not come to rest, measuring {:.3} m/s along x and {:.3} \
                 rad/s: send a longer settle_timeout_s, or {looser}",
                measured.linear_x(),
                measured.angular_z()
            ),
            Stillness::Held => format!(
                "and the base rests while move_base drives it at {:.3} m/s along x and {:.3} \
                 rad/s, so something holds it, such as an obstacle: clear its way and send the \
                 move again",
                command.linear_x(),
                command.angular_z()
            ),
            Stillness::BetweenLegs => format!(
                "and the base rests at the start or the end of a leg of move_base, its command \
                 {:.3} m/s along x and {:.3} rad/s: send a longer settle_timeout_s",
                command.linear_x(),
                command.angular_z()
            ),
            Stillness::AtRest => format!("with the base at rest: send {looser}"),
        };
        format!(
            "the base stands {distance:.3} m and {yaw:.3} rad from the target at the end of its \
             settle timeout, {bounds}, {motion}"
        )
    }

    /// Whether `pose` stands within both tolerances of the target.
    pub fn within_tolerances(&self, pose: PlanarPose) -> bool {
        let (distance, yaw) = self.remaining(pose);
        distance <= self.tolerances.position && yaw <= self.tolerances.yaw
    }

    /// Spin's rate (rad/s) of a turn going `turning` toward `angle` (rad)
    /// from the heading, over a step of `dt` (s): none once less than
    /// [`TURN_END_RAD`] of it remains, past its angle included, as Spin ends
    /// (spin.cpp:118-122).
    fn turn(&self, turning: Turning, angle: f64, dt: f64) -> Option<f64> {
        let remaining = turning.remaining(angle);
        (remaining >= TURN_END_RAD).then(|| self.plan.angular.turn_rate(turning, remaining, dt))
    }

    /// DriveOnHeading's velocity (m/s) toward a target `ahead` (m) along the
    /// heading, behind the base when negative, base_state's limiter at
    /// `speed` (m/s), over a step of `dt` (s): none once the drive has
    /// covered its distance, its target 0 or less ahead along the way it
    /// drives, as DriveOnHeading ends (drive_on_heading.hpp:131-134). The
    /// drive goes the way the limiter moves the base, and toward the target
    /// from rest.
    fn drive(&self, ahead: f64, speed: f64, dt: f64) -> Option<f64> {
        let direction = if speed == 0.0 {
            drive_direction(ahead)
        } else {
            speed.signum()
        };
        (direction * ahead > 0.0).then(|| self.plan.linear.drive_velocity(ahead, speed, dt))
    }

    /// The leg the base is on with the target at `offset`, base_state's
    /// limiter at `velocity`, over a step of `dt` (s), and the leg's command
    /// along its axis: m/s along x on the drive and rad/s about z on a turn,
    /// 0 on a leg that ended and on arrival. A drive runs to its end
    /// ([`MoveController::drive`]), the target ahead, while its bearing lies
    /// within the aim. A turn toward the target passes its end by at most the
    /// finest yaw, and the aim is at least twice that, so the drive starts
    /// on a bearing it holds ([`MoveAxes::aim`]). Within the position
    /// tolerance: the turn to the yaw, which starts while the heading lies
    /// outside the yaw tolerance and runs to its end. Outside it: the turn
    /// toward the target, which runs to its end, and the drive, which starts
    /// when it runs with the target ahead and goes on while its bearing lies
    /// within the same bound, while it runs and while the limiter brings its
    /// speed to 0 after its end. On a base that drives backward, the drive
    /// goes on with its rear toward a target that lies behind the base past
    /// the drive's overshoot bound ([`DriveSteering`]), beyond the rounding of
    /// the sums that land a drive within it ([`lies_past`]). Each drive comes
    /// to rest within that bound past its end, so no drive reverses after its
    /// own end, and a base that passed its target farther, as one that
    /// started rolling or whose odometry lags, backs up to it. A base the
    /// limiter still moves along x after an arrival, or before the move's
    /// first leg, as on a move admitted while it rolls, is on its drive: the
    /// limiter brings that motion to 0 and the base backs up to a target it
    /// rolled past.
    fn next_leg(&self, offset: Offset, velocity: PlanarTwist, dt: f64) -> (Leg, f64) {
        let (tolerances, aim) = (self.tolerances, self.steering.aim);
        let turn = |leg: fn(Turning) -> Leg, turning: Turning, angle: f64| {
            self.turn(turning, angle, dt)
                .map(|command| (leg(turning), command))
        };
        let started_turn = |leg: fn(Turning) -> Leg, angle: f64| {
            let turning = Turning::through(angle);
            turn(leg, turning, angle).unwrap_or((leg(turning), 0.0))
        };
        let drive = self
            .drive(offset.ahead, velocity.linear_x(), dt)
            .map(|command| (Leg::Drive, command));
        let on_drive = match self.leg {
            Some(Leg::Drive) => true,
            Some(Leg::Arrived) | None => velocity.linear_x() != 0.0,
            Some(Leg::TurnToward(_) | Leg::TurnToYaw(_)) => false,
        };
        let aimed_ahead = offset.ahead > 0.0 && offset.bearing.abs() <= aim;
        if on_drive
            && aimed_ahead
            && let Some(driving) = drive
        {
            return driving;
        }
        if offset.distance <= tolerances.position {
            if let Some(Leg::TurnToYaw(turning)) = self.leg
                && let Some(kept) = turn(Leg::TurnToYaw, turning, offset.yaw)
            {
                return kept;
            }
            if offset.yaw.abs() <= tolerances.yaw {
                return (Leg::Arrived, 0.0);
            }
            return started_turn(Leg::TurnToYaw, offset.yaw);
        }
        if let Some(Leg::TurnToward(turning)) = self.leg
            && let Some(kept) = turn(Leg::TurnToward, turning, offset.bearing)
        {
            return kept;
        }
        let steering = if offset.ahead >= 0.0 {
            offset.bearing
        } else {
            normalize_angle(offset.bearing + PI)
        };
        let backs_up = self.plan.linear.negative.speed > 0.0
            && lies_past(-offset.ahead, self.steering.overshoot);
        let drives_that_way = offset.ahead >= 0.0 || backs_up;
        if on_drive && steering.abs() <= aim && drives_that_way {
            if let Some(driving) = drive {
                return driving;
            }
            if velocity.linear_x() != 0.0 {
                return (Leg::Drive, 0.0);
            }
        }
        if aimed_ahead && let Some(driving) = drive {
            return driving;
        }
        started_turn(Leg::TurnToward, offset.bearing)
    }

    /// The velocity to command at `pose`, base_state's limiter at `velocity`,
    /// over a step of `dt` (s): zero on arrival, `pose` within both
    /// tolerances with no leg running on to its end ([`MoveController::next_leg`]),
    /// and on the axis of a leg that ended. A leg on one axis
    /// starts once the limiter's velocity on the other has come to 0, the
    /// other brought down by its deceleration over each step meanwhile, so
    /// each leg runs on one axis through base_state's limiter, which scales
    /// the axes together.
    pub fn command(&mut self, pose: PlanarPose, velocity: PlanarTwist, dt: f64) -> PlanarTwist {
        let (leg, along) = self.next_leg(Offset::of(self.target, pose), velocity, dt);
        let (speed, rate) = (velocity.linear_x(), velocity.angular_z());
        let (linear_x, angular_z) = match leg {
            Leg::Drive => (along, 0.0),
            Leg::TurnToward(_) | Leg::TurnToYaw(_) => (0.0, along),
            Leg::Arrived => (0.0, 0.0),
        };
        let MovePlan {
            linear, angular, ..
        } = self.plan;
        let wound_down =
            |last: f64, axis: AxisProfile| rate_limited(last, 0.0, axis.deceleration, dt);
        let (linear_x, angular_z) = if angular_z != 0.0 && speed != 0.0 {
            (wound_down(speed, linear), 0.0)
        } else if linear_x != 0.0 && rate != 0.0 {
            (0.0, wound_down(rate, angular))
        } else {
            (linear_x, angular_z)
        };
        self.leg = Some(leg);
        PlanarTwist::new(linear_x, 0.0, angular_z).expect("a command of finite poses")
    }
}

#[cfg(test)]
mod tests;
