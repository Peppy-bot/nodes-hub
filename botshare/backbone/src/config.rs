//! What the node runs on: its parameters, parsed once at setup ([`BaseParameters`]),
//! the limits of the base's motion along x and of its turn, linear_limits and
//! angular_limits as describe_base answers them and base_state's limiter
//! holds every velocity to, the axes as move_base plans and steers along them,
//! each way floored at the node's slowest turn rate and drive speeds
//! ([`MoveAxes`]), the rest velocity, and the odometry's window; and, once
//! the robot's initializer names the robot's model, the model's base
//! ([`BaseModel`]) with them ([`BaseConfig`]): the wheel geometry and the
//! odometry it starts from, the rest bounds the geometry gives the rest
//! velocity ([`RestBounds`]), and the outline; and from the limits and the
//! rest bounds, linear_limits and angular_limits as describe_base answers
//! them and drive_states carries them ([`MotionLimits`]). A launch with a
//! value the node cannot run on is refused at setup, by parameter name.

use std::num::NonZeroUsize;
use std::time::{Duration, SystemTime};

use control_core::drive_link;
use control_core::footprint::Footprint;
use control_core::limiter::{AxisLimits, AxisLimitsParams, Limiter, LimiterError, LimiterParams};
use control_core::non_negative_finite::{NonNegativeFinite, NotNonNegativeFinite};
use control_core::odometry::{Odometry, WheelGeometry};
use control_core::positive_finite::{NotPositiveFinite, PositiveFinite};
use control_core::time::{SecondsParameterError, duration_parameter, seconds, wait_parameter};
use peppygen::Parameters;

use crate::model::{BaseModel, BundledBase, ModelError};
use crate::move_control::{
    AxisProfile, MoveAxes, NAV2_GOAL_YAW_TOLERANCE_RAD, Way, finer_than, leg_floor, shown_finest,
    shown_largest,
};
use crate::transforms::JointTransforms;

/// A parameter the node cannot run on.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("parameter {name}")]
    NotPositive {
        name: &'static str,
        #[source]
        source: NotPositiveFinite,
    },
    /// A floor of move_base's turn or drive, `example` the Nav2 default of
    /// the same floor.
    #[error(
        "parameter {name}: move_base's turns and drives command at least their floor until they reach their end, so give {name} above 0, such as {example}"
    )]
    FloorNotPositive {
        name: &'static str,
        example: &'static str,
        #[source]
        source: NotPositiveFinite,
    },
    #[error("parameter {axis}.{limit}")]
    NotNonNegative {
        axis: &'static str,
        limit: &'static str,
        #[source]
        source: NotNonNegativeFinite,
    },
    #[error("parameter {name}")]
    Axis {
        name: &'static str,
        #[source]
        source: LimiterError,
    },
    #[error(
        "parameter linear_limits: move_base drives the base ahead, so give linear_limits a max_velocity above 0"
    )]
    NoForward,
    #[error(
        "parameter angular_limits: move_base turns the base the shorter way, so give angular_limits a min_rate below 0 and a max_rate above 0"
    )]
    OneWayTurn,
    /// A way move_base moves the base whose fastest speed, `speed` (a
    /// magnitude), lies above 0 and within its axis's `deadband`.
    #[error(
        "parameter {}: move_base's legs that way command at most {speed} in magnitude, which base_state's limiter executes as 0 within the deadband of {deadband}, so give {}",
        .way.parameter(),
        .way.taken(*.deadband)
    )]
    DeadWay {
        way: WayLimit,
        speed: f64,
        deadband: f64,
    },
    #[error("parameter smoothing_frequency_hz")]
    Smoothing(#[source] LimiterError),
    /// The overshoot bound of a turn at its floor, `overshoot` as a refusal
    /// shows it ([`shown_finest`]), past Nav2's default goal yaw tolerance
    /// ([`NAV2_GOAL_YAW_TOLERANCE_RAD`]), and `largest`, the fastest floor
    /// whose bound lies within it ([`AxisProfile::fastest_floor_within`]), as
    /// a refusal shows it ([`shown_largest`]): a min_turn_rate_rad_s of at
    /// most that, above the deadband, is taken. Each other way it names to
    /// shorten the bound, a step at the floor and the limiter's stop from it,
    /// shortens it under its condition.
    #[error(
        "parameter min_turn_rate_rad_s: a move_base turn at its floor comes to rest up to {overshoot} rad past its end at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, past {most} rad, Nav2's default goal yaw tolerance, within which the base must come to rest, so give a min_turn_rate_rad_s of at most {largest}, or a smaller angular_limits deadband while min_turn_rate_rad_s lies below it, a higher smoothing_frequency_hz, or a larger angular_limits max_deceleration while the floor lies above one step of it",
        most = NAV2_GOAL_YAW_TOLERANCE_RAD
    )]
    TurnOvershootPastNav2GoalYaw { overshoot: f64, largest: f64 },
    /// `finest` and `least`, twice it, as a refusal shows them
    /// ([`shown_finest`], [`MoveAxes::least_aim`]).
    #[error(
        "parameter rotate_to_heading_min_angle_rad: move_base's drive turns toward its target again past this bearing, and its turn toward the target comes to rest within {finest} rad of it at smoothing_frequency_hz, angular_limits and min_turn_rate_rad_s, so give rotate_to_heading_min_angle_rad of at least twice that, {least}, so the drive holds its bearing, got {angle}"
    )]
    AimBelowFinestYaw { angle: f64, finest: f64, least: f64 },
    #[error("parameter velocity_rolling_window_size must be at least 1")]
    EmptyWindow,
    #[error(transparent)]
    Seconds(#[from] SecondsParameterError),
}

/// A way move_base moves the base, by the limit of its fastest speed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WayLimit {
    /// Ahead: linear_limits' max_velocity.
    Ahead,
    /// Backward: linear_limits' min_velocity.
    Backward,
    /// Counterclockwise: angular_limits' max_rate.
    Counterclockwise,
    /// Clockwise: angular_limits' min_rate.
    Clockwise,
}

impl WayLimit {
    const ALL: [Self; 4] = [
        Self::Ahead,
        Self::Backward,
        Self::Counterclockwise,
        Self::Clockwise,
    ];

    /// The way's fastest speed (a magnitude) on `axes`, and its axis's
    /// deadband.
    fn speed_and_deadband(self, axes: &BaseAxes) -> (f64, f64) {
        let BaseAxes { linear, angular } = *axes;
        match self {
            Self::Ahead => (linear.max_velocity, linear.deadband),
            Self::Backward => (-linear.min_velocity, linear.deadband),
            Self::Counterclockwise => (angular.max_velocity, angular.deadband),
            Self::Clockwise => (-angular.min_velocity, angular.deadband),
        }
    }

    /// The parameter that sets the way's fastest speed.
    fn parameter(self) -> &'static str {
        match self {
            Self::Ahead => "linear_limits.max_velocity",
            Self::Backward => "linear_limits.min_velocity",
            Self::Counterclockwise => "angular_limits.max_rate",
            Self::Clockwise => "angular_limits.min_rate",
        }
    }

    /// What the node takes for the way's limit on an axis whose deadband is
    /// `deadband`.
    fn taken(self, deadband: f64) -> String {
        match self {
            Self::Ahead => format!("a max_velocity above {deadband}"),
            Self::Backward => format!(
                "a min_velocity below -{deadband}, or 0 for a base that does not drive backward"
            ),
            Self::Counterclockwise => format!("a max_rate above {deadband}"),
            Self::Clockwise => format!("a min_rate below -{deadband}"),
        }
    }
}

/// The limits of one axis of the base's motion, as describe_base answers them
/// (m/s and m/s^2 along x or y, rad/s and rad/s^2 for the turn): its range, its
/// acceleration, deceleration and deadband.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisSpec {
    pub min_velocity: f64,
    pub max_velocity: f64,
    pub max_acceleration: f64,
    pub max_deceleration: f64,
    pub deadband: f64,
}

impl AxisSpec {
    /// The axis a differential base does not move along, y: its range,
    /// acceleration, deceleration and deadband are 0.
    pub const STILL: AxisSpec = AxisSpec {
        min_velocity: 0.0,
        max_velocity: 0.0,
        max_acceleration: 0.0,
        max_deceleration: 0.0,
        deadband: 0.0,
    };

    /// The axis `name` as base_state's limiter takes it: control_core's
    /// limiter checks the range, the acceleration, the deceleration and the
    /// deadband.
    fn limits(&self, name: &'static str) -> Result<AxisLimits, ConfigError> {
        let non_negative = |limit, value| {
            NonNegativeFinite::parse(value).map_err(|source| ConfigError::NotNonNegative {
                axis: name,
                limit,
                source,
            })
        };
        AxisLimits::parse(AxisLimitsParams {
            min_velocity: self.min_velocity,
            max_velocity: self.max_velocity,
            max_acceleration: non_negative("max_acceleration", self.max_acceleration)?,
            max_deceleration: non_negative("max_deceleration", self.max_deceleration)?,
            deadband: non_negative("deadband", self.deadband)?,
        })
        .map_err(|source| ConfigError::Axis { name, source })
    }

    /// The fastest the axis moves each way, with its acceleration and
    /// deceleration, and the floor of each way from the node's slowest speed
    /// toward the axis's positive direction, `slowest_positive`, and toward
    /// its negative one, `slowest_negative`, and from the deadband: the
    /// profile move_base plans and steers a leg along it with.
    pub fn profile(&self, slowest_positive: f64, slowest_negative: f64) -> AxisProfile {
        let way = |speed: f64, slowest: f64| Way {
            speed,
            floor: leg_floor(slowest, self.deadband, speed),
        };
        AxisProfile {
            positive: way(self.max_velocity, slowest_positive),
            negative: way(-self.min_velocity, slowest_negative),
            acceleration: self.max_acceleration,
            deceleration: self.max_deceleration,
        }
    }
}

/// The slowest turn rate (rad/s) and drive speeds (m/s) move_base commands,
/// each a magnitude: the node's min_turn_rate_rad_s, min_forward_speed_m_s
/// and min_backward_speed_m_s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlowestSpeeds {
    pub turn_rate: f64,
    pub forward: f64,
    pub backward: f64,
}

/// The axes a differential base moves along: ahead along x (`linear`) and
/// its turn about +z (`angular`). It stands still along y,
/// [`AxisSpec::STILL`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaseAxes {
    pub linear: AxisSpec,
    pub angular: AxisSpec,
}

impl BaseAxes {
    /// base_state's limiter of the base, stepping at `frequency_hz`: each
    /// axis within its limits, and to rest once the leader sends nothing for
    /// [`drive_link::WINDOW_NS`].
    pub fn limiter_settings(&self, frequency_hz: f64) -> Result<LimiterSettings, ConfigError> {
        let smoothing_frequency_hz =
            PositiveFinite::parse(frequency_hz).map_err(|source| ConfigError::NotPositive {
                name: "smoothing_frequency_hz",
                source,
            })?;
        let velocity_timeout_s = NonNegativeFinite::parse(seconds(drive_link::WINDOW_NS))
            .expect("drive_link's stream gap is a finite time of at least 0");
        LimiterSettings::parse(LimiterParams {
            linear_x: self.linear.limits("linear_limits")?,
            linear_y: AxisLimits::STILL,
            angular_z: self.angular.limits("angular_limits")?,
            smoothing_frequency_hz,
            velocity_timeout_s,
        })
        .map_err(ConfigError::Smoothing)
    }

    /// The axes as move_base plans and steers along them under base_state's
    /// limiter stepping every `dt` (s), each way floored at `slowest`.
    pub fn move_axes(&self, slowest: SlowestSpeeds, dt: f64) -> MoveAxes {
        MoveAxes::new(
            self.linear.profile(slowest.forward, slowest.backward),
            self.angular.profile(slowest.turn_rate, slowest.turn_rate),
            dt,
        )
    }
}

/// base_state's rest bounds of the base, as describe_base answers them: the
/// largest magnitude of the measured velocity along x (m/s) and of the
/// measured turn rate (rad/s) at which the base counts as at rest; along y,
/// which a differential base does not move along, 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RestBounds {
    velocity: f64,
    rate: f64,
}

impl RestBounds {
    /// The rest bounds of a differential base on `wheels` whose wheels each
    /// measure at most `rest_velocity` (m/s) along the floor while the base
    /// stands. The odometry reads the velocity along x as the mean of the two
    /// wheel speeds and the turn rate from their difference, so a reading
    /// that keeps each wheel within ±`rest_velocity` gives a velocity within
    /// `rest_velocity` and a turn rate within the one of the two wheels at
    /// `rest_velocity` in opposite directions
    /// ([`WheelGeometry::turn_rate_at_opposite_wheel_speeds`]).
    fn of_wheels(rest_velocity: f64, wheels: &WheelGeometry) -> Self {
        Self {
            velocity: rest_velocity,
            rate: wheels.turn_rate_at_opposite_wheel_speeds(rest_velocity),
        }
    }

    /// The rest bound of each axis of base_states' velocity: x, y and the turn.
    pub fn bounds(&self) -> [f64; 3] {
        [self.velocity, 0.0, self.rate]
    }
}

/// The limits of the base's motion as describe_base answers them and
/// drive_states carries them: linear_limits and angular_limits.
pub struct MotionLimits {
    pub linear: LinearLimits,
    pub angular: AngularLimits,
}

/// linear_limits: each limit an x, y pair (m/s, m/s^2).
pub struct LinearLimits {
    pub min_velocity: [f64; 2],
    pub max_velocity: [f64; 2],
    pub max_acceleration: [f64; 2],
    pub max_deceleration: [f64; 2],
    pub deadband: [f64; 2],
    pub rest_velocity: [f64; 2],
}

/// angular_limits: the limits of the turn about +z (rad/s, rad/s^2).
pub struct AngularLimits {
    pub min_rate: f64,
    pub max_rate: f64,
    pub max_acceleration: f64,
    pub max_deceleration: f64,
    pub deadband: f64,
    pub rest_rate: f64,
}

/// base_state's limiter of the base as the node's parameters set it, which
/// control_core's [`Limiter::parse`] took at setup, and the period of its
/// steps on the node's clock (ns).
#[derive(Clone, Debug)]
pub struct LimiterSettings {
    params: LimiterParams,
    period_ns: i64,
}

impl LimiterSettings {
    fn parse(params: LimiterParams) -> Result<Self, LimiterError> {
        let period_ns = Limiter::parse(params.clone())?.period_ns();
        Ok(Self { params, period_ns })
    }

    /// A limiter of these settings at rest, before its first step.
    pub fn start(&self) -> Limiter {
        Limiter::parse(self.params.clone()).expect("settings the limiter took at setup parse again")
    }
}

/// The node's parameters, parsed.
#[derive(Debug)]
pub struct BaseParameters {
    pub axes: BaseAxes,
    /// The axes as move_base plans and steers along them, each way floored at
    /// the node's slowest turn rate and drive speeds.
    pub move_axes: MoveAxes,
    /// linear_limits' rest_velocity (m/s): the largest speed each wheel
    /// measures along the floor while the base stands.
    rest_velocity: f64,
    pub limiter: LimiterSettings,
    /// One step of base_state's limiter on the node's clock (ns).
    pub step_ns: i64,
    odometry_window: NonZeroUsize,
    rotate_to_heading_min_angle_rad: f64,
    stop_answer_timeout: Duration,
    /// How long the robot's tree keeps each moving transform.
    pub cache_window: Duration,
    /// How long a placement waits for the robot's tree.
    pub lookup_timeout: Duration,
}

/// Everything the node runs on: its parameters and its model's base.
#[derive(Debug)]
pub struct BaseConfig {
    /// The bundled model the base is built from.
    pub model: &'static robot_description::Model,
    pub axes: BaseAxes,
    /// The axes as move_base plans and steers along them.
    pub move_axes: MoveAxes,
    /// base_state's rest bounds, the turn rate's from the wheel geometry
    /// ([`RestBounds::of_wheels`]).
    pub rest: RestBounds,
    pub wheels: WheelGeometry,
    /// The odometry at the origin of the odometry frame, its rolling window
    /// parsed: the odometry every odometry frame begins from.
    pub odometry: Odometry,
    pub limiter: LimiterSettings,
    /// The outline's corners, counterclockwise from the front right one.
    pub footprint: Footprint,
    /// The wheel joints, whose transforms the node publishes, each started
    /// when the node started.
    pub joint_transforms: JointTransforms,
    /// One step of base_state's limiter on the node's clock (ns).
    pub step_ns: i64,
    /// The fastest a wheel turns (rad/s) within the base's limits, the
    /// fastest forward speed and turn rate together
    /// ([`WheelGeometry::fastest_wheel_rate`]).
    pub fastest_wheel_rate: f64,
    /// The largest bearing (rad) at which move_base's drive goes on toward
    /// its target, whatever the yaw tolerance.
    pub rotate_to_heading_min_angle_rad: f64,
    /// How long robot_stop's stop waits for the control loop.
    pub stop_answer_timeout: Duration,
}

impl BaseConfig {
    /// How far (rad) a moving wheel's measured angle may lie from its last
    /// setpoint for its next setpoint to start from that setpoint: the
    /// wheel's travel over one limiter step at the fastest wheel rate.
    pub fn anchor_bound_rad(&self) -> f64 {
        self.fastest_wheel_rate * seconds(self.step_ns)
    }

    /// The farthest (rad) a wheel turns between two measurements `dt_s`
    /// (s) apart: at the fastest wheel rate over that time, and over what it
    /// lags its setpoint at most, the anchor bound and one limiter step of
    /// travel.
    pub fn wheel_reach_rad(&self, dt_s: f64) -> f64 {
        self.fastest_wheel_rate * dt_s + 2.0 * self.anchor_bound_rad()
    }

    /// The base's limits along x, along y ([`AxisSpec::STILL`]) and of its
    /// turn, each with its rest bound ([`RestBounds::bounds`]).
    pub fn motion_limits(&self) -> MotionLimits {
        let (x, y, turn) = (self.axes.linear, AxisSpec::STILL, self.axes.angular);
        let [rest_x, rest_y, rest_rate] = self.rest.bounds();
        MotionLimits {
            linear: LinearLimits {
                min_velocity: [x.min_velocity, y.min_velocity],
                max_velocity: [x.max_velocity, y.max_velocity],
                max_acceleration: [x.max_acceleration, y.max_acceleration],
                max_deceleration: [x.max_deceleration, y.max_deceleration],
                deadband: [x.deadband, y.deadband],
                rest_velocity: [rest_x, rest_y],
            },
            angular: AngularLimits {
                min_rate: turn.min_velocity,
                max_rate: turn.max_velocity,
                max_acceleration: turn.max_acceleration,
                max_deceleration: turn.max_deceleration,
                deadband: turn.deadband,
                rest_rate,
            },
        }
    }
}

fn positive(name: &'static str, value: f64) -> Result<f64, ConfigError> {
    PositiveFinite::parse(value)
        .map(PositiveFinite::get)
        .map_err(|source| ConfigError::NotPositive { name, source })
}

/// Nav2 1.5.2's default floors (nav2_bringup params/nav2_params.yaml): Spin's
/// min_rotational_vel (:455), BackUp's minimum_speed (:439) and
/// DriveOnHeading's (:444).
const NAV2_TURN_FLOOR: &str = "Spin's min_rotational_vel in Nav2's defaults, 0.4";
const NAV2_BACKUP_FLOOR: &str = "BackUp's minimum_speed in Nav2's defaults, 0.1";
const NAV2_DRIVE_FLOOR: &str = "DriveOnHeading's minimum_speed in Nav2's defaults, 0.1";

/// A floor of move_base's turn or drive, `name`, above 0, as the Nav2
/// default `example` is.
fn floor(name: &'static str, value: f64, example: &'static str) -> Result<f64, ConfigError> {
    PositiveFinite::parse(value)
        .map(PositiveFinite::get)
        .map_err(|source| ConfigError::FloorNotPositive {
            name,
            example,
            source,
        })
}

impl BaseParameters {
    pub fn parse(params: &Parameters) -> Result<Self, ConfigError> {
        let (linear, angular) = (&params.linear_limits, &params.angular_limits);
        let axes = BaseAxes {
            linear: AxisSpec {
                min_velocity: linear.min_velocity,
                max_velocity: linear.max_velocity,
                max_acceleration: linear.max_acceleration,
                max_deceleration: linear.max_deceleration,
                deadband: linear.deadband,
            },
            angular: AxisSpec {
                min_velocity: angular.min_rate,
                max_velocity: angular.max_rate,
                max_acceleration: angular.max_acceleration,
                max_deceleration: angular.max_deceleration,
                deadband: angular.deadband,
            },
        };
        let rest_velocity = positive("linear_limits.rest_velocity", linear.rest_velocity)?;
        // What move_base asks of the axes comes first, so an axis of range 0
        // to 0 is told what range to give before the limiter judges its other
        // limits.
        if axes.linear.max_velocity <= 0.0 {
            return Err(ConfigError::NoForward);
        }
        if axes.angular.min_velocity >= 0.0 || axes.angular.max_velocity <= 0.0 {
            return Err(ConfigError::OneWayTurn);
        }
        let limiter = axes.limiter_settings(params.smoothing_frequency_hz)?;
        let dead_way = WayLimit::ALL.into_iter().find_map(|way| {
            let (speed, deadband) = way.speed_and_deadband(&axes);
            (speed > 0.0 && speed <= deadband).then_some(ConfigError::DeadWay {
                way,
                speed,
                deadband,
            })
        });
        if let Some(refused) = dead_way {
            return Err(refused);
        }
        let step_ns = limiter.period_ns;
        let odometry_window = NonZeroUsize::new(params.velocity_rolling_window_size as usize)
            .ok_or(ConfigError::EmptyWindow)?;
        let slowest = SlowestSpeeds {
            turn_rate: floor(
                "min_turn_rate_rad_s",
                params.min_turn_rate_rad_s,
                NAV2_TURN_FLOOR,
            )?,
            forward: floor(
                "min_forward_speed_m_s",
                params.min_forward_speed_m_s,
                NAV2_DRIVE_FLOOR,
            )?,
            backward: floor(
                "min_backward_speed_m_s",
                params.min_backward_speed_m_s,
                NAV2_BACKUP_FLOOR,
            )?,
        };
        let dt = seconds(step_ns);
        let move_axes = axes.move_axes(slowest, dt);
        let finest_yaw = move_axes.finest.yaw;
        if finest_yaw.is_nan() || finest_yaw > NAV2_GOAL_YAW_TOLERANCE_RAD {
            let largest = move_axes
                .angular
                .fastest_floor_within(NAV2_GOAL_YAW_TOLERANCE_RAD, dt);
            return Err(ConfigError::TurnOvershootPastNav2GoalYaw {
                overshoot: shown_finest(finest_yaw),
                largest: shown_largest(largest),
            });
        }
        let rotate_to_heading_min_angle_rad = positive(
            "rotate_to_heading_min_angle_rad",
            params.rotate_to_heading_min_angle_rad,
        )?;
        let least_aim = move_axes.least_aim();
        if finer_than(rotate_to_heading_min_angle_rad, least_aim) {
            return Err(ConfigError::AimBelowFinestYaw {
                angle: rotate_to_heading_min_angle_rad,
                finest: shown_finest(finest_yaw),
                least: shown_finest(least_aim),
            });
        }
        let stop_answer_timeout =
            duration_parameter("stop_answer_timeout_s", params.stop_answer_timeout_s)?;
        let cache_window = duration_parameter("cache_window_s", params.cache_window_s)?;
        let lookup_timeout = wait_parameter("lookup_timeout_s", params.lookup_timeout_s)?;
        Ok(Self {
            axes,
            move_axes,
            rest_velocity,
            limiter,
            step_ns,
            odometry_window,
            rotate_to_heading_min_angle_rad,
            stop_answer_timeout,
            cache_window,
            lookup_timeout,
        })
    }

    /// The node's configuration for a robot of `model`, the node started at
    /// `started` on the wall clock: these parameters with the model's base
    /// ([`BaseModel::of`]).
    pub fn configure(&self, model: &str, started: SystemTime) -> Result<BaseConfig, ModelError> {
        let BundledBase {
            model: bundled,
            base,
        } = BaseModel::of(model)?;
        let odometry = Odometry::new(base.wheels, self.odometry_window);
        let fastest = |axis: AxisSpec| axis.max_velocity.max(-axis.min_velocity);
        let fastest_wheel_rate = base
            .wheels
            .fastest_wheel_rate(fastest(self.axes.linear), fastest(self.axes.angular));
        Ok(BaseConfig {
            model: bundled,
            axes: self.axes,
            move_axes: self.move_axes,
            rest: RestBounds::of_wheels(self.rest_velocity, &base.wheels),
            wheels: base.wheels,
            odometry,
            limiter: self.limiter.clone(),
            footprint: base.footprint,
            joint_transforms: JointTransforms::new(base.description, base.wheel_joints, started),
            step_ns: self.step_ns,
            fastest_wheel_rate,
            rotate_to_heading_min_angle_rad: self.rotate_to_heading_min_angle_rad,
            stop_answer_timeout: self.stop_answer_timeout,
        })
    }
}

#[cfg(test)]
mod tests;
