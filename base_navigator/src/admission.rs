//! A goal of base_navigation checked in the contract's order, against what
//! the navigator knows when it arrives. A goal with several causes gets the
//! kind of the earliest check, and a check that several of its poses fail
//! names the first of them:
//!
//! 1. it waits up to the source timeout for describe_base's read of the newest
//!    odometry start, the first drive_states included, and is refused with
//!    `resource_unavailable` when the wait runs out or the answer describes a
//!    base the navigator cannot drive, and with `precondition_failed` while
//!    the answer names commanded odometry;
//! 2. `rejected` for a value it does not take, each action's own, a list of
//!    no pose among them;
//! 3. poses in the map frame, a navigate_to_pose's target being its one pose
//!    ([`map_admission`]): `rejected` for a pose off the floor plane;
//!    `not_localized` while no node serves room_map to the navigator, and
//!    while get_map_state gives no answer within the source timeout on the
//!    node's clock, as base_navigation reads no node serving room_map as no
//!    map loaded; `rejected` for a pose outside the
//!    loaded map's extent, or on a map with no extent yet; `not_localized`
//!    while no map is loaded or the base is not localized in it;
//!    `precondition_failed` while room_map's set_initial_pose waits; and
//!    `not_localized` when, within the source timeout of get_map_state's
//!    answer on the node's clock, no fresh map_poses reports the base
//!    localized in its current odometry after get_map_state is asked, or
//!    there is no grid. Both must match the map load get_map_state gives.
//!    Each `not_localized` names
//!    load_map, then set_initial_pose or reinitialize_global_localization;
//! 4. poses in another frame: each placed in odom by the robot's tree at the
//!    goal's timestamp, and refused with the lookup's kind, then `rejected`
//!    when a placed pose is not planar or lies outside the grid centered on
//!    the base;
//! 5. `resource_unavailable` while the newest drive_states has expired by
//!    measurement or arrival, while it reports base_silence, and while a sensor
//!    the grid reads is silent, the refusal naming each that holds;
//! 6. `resource_unavailable` while the navigator has no write access to the
//!    base;
//! 7. `precondition_failed` while the newest drive_states reports base_mode,
//!    parts_within_footprint false, fleet_hold, robot_stop or follower_goal.
//!
//! A compute_path moves no base and passes the checks 6 and 7.
//!
//! base_navigation's `leader_streaming` holds while another writer drives the
//! base; the navigator is its only writer for as long as it is linked.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime};

use control_core::drive_link::{FLEET_HOLD_CAUSES, FollowState};
use control_core::geometry::{GeometryError, Pose, Stamped, pose_off_the_floor};
use control_core::node_clock::NodeClock;
use control_core::planar_pose::PlanarPose;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{Placer, Unplaced};
use control_core::sync::{lock_ignoring_poison, wait_for};
use control_core::time::{seconds, wait_from_secs};
use frame_tree::arithmetic::normalize_angle;
use navigation_core::goals::{Goals, NoGoals};
use peppygen::exposed_actions::base_navigation::{
    back_up, compute_path, drive_on_heading, follow_path, navigate_through_poses, navigate_to_pose,
    spin,
};

use crate::access::NO_WRITE_ACCESS;
use crate::base::{Base, BaseReads, OdometrySource, fastest};
use crate::clock;
use crate::config::{NavigatorConfig, duration_ns};
use crate::drive::{FollowGoal, NavigationGoal, NavigationRequest, RunFrame};
use crate::failure::{
    Failure, FailureKind, NavigationFailure, NavigationKind, TargetFailure, of_navigation,
};
use crate::follow::{MAP_FRAME, odometry_frame};
use crate::following::FollowRequest;
use crate::grid::GridSlot;
use crate::link::{DriveWatch, Link, Received};
use crate::planning::{Path, Sent};
use crate::recovery::{Direction, SpinRequest, StraightRequest, check_drive_end};
use crate::room_map::{LoadedMap, MapRun, MapState, RoomLink};
use crate::sensors::Sensors;

/// What a goal refused with `not_localized` tells its caller to call, as
/// base_navigation asks.
const TO_LOCALIZE: &str =
    "call load_map, then set_initial_pose or reinitialize_global_localization";

/// What a goal or a request in map refused while room_map's set_initial_pose
/// waits tells the caller that `sent` it.
fn set_initial_pose_waits(sent: Sent) -> String {
    format!("room_map's set_initial_pose waits for its scan: send the {sent} again once it answers")
}

/// How long after a refusal for a hold that lasts on after its cause the
/// caller sends again what it `sent`, as base_navigation says: the hold ends
/// more than 0.5 s after the navigator's newest setpoint, and the base
/// reports following at its next drive_states, at most 0.1 s later.
fn after_a_hold(sent: Sent) -> String {
    format!("send the {sent} again more than 0.6 s after this refusal")
}

/// A goal the checks admit: the base it drives, and the newest drive_states
/// when it was accepted.
#[derive(Clone, Debug)]
pub struct Admitted {
    pub accepted: Instant,
    pub watch: DriveWatch,
    pub clearance: Clearance,
    pub base: Arc<Base>,
    pub at: Received,
}

/// One uninterrupted interval when the navigator's fleet listing is clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clearance(pub u64);

/// What the goals' checks and the control loop share: the fleet's clearance,
/// whether the navigator has the write access to the base, the navigator's
/// settings, the node's clock, drive_states, the grid of the floor and its
/// sensors, and the room_map link, none while it is vacant.
#[derive(Clone)]
pub struct Shared {
    pub fleet: tokio::sync::watch::Receiver<Option<Clearance>>,
    pub access: tokio::sync::watch::Receiver<bool>,
    pub config: Arc<NavigatorConfig>,
    pub clock: NodeClock,
    pub link: Arc<Mutex<Link>>,
    pub grid: Arc<Mutex<GridSlot>>,
    pub sensors: Arc<Sensors>,
    pub room: Option<Arc<RoomLink>>,
}

/// What a goal is checked against: what it shares with the control loop,
/// describe_base's reads, and the robot's tree.
#[derive(Clone)]
pub struct Admission {
    pub shared: Shared,
    pub base_reads: BaseReads,
    pub placer: Arc<Placer>,
}

fn rejected(message: impl Into<String>) -> Failure {
    Failure::new(FailureKind::Rejected, message)
}

fn precondition_failed(message: impl Into<String>) -> Failure {
    Failure::new(FailureKind::PreconditionFailed, message)
}

fn resource_unavailable(message: impl Into<String>) -> Failure {
    Failure::new(FailureKind::ResourceUnavailable, message)
}

pub(crate) fn check_odometry(at: &Received, start: SystemTime, sent: Sent) -> Result<(), Failure> {
    if at.state.odometry_start != start {
        return Err(resource_unavailable(format!(
            "the base's odometry started over: send the {sent} again"
        )));
    }
    Ok(())
}

/// `value` of `field`, a finite number.
fn finite(field: &str, value: f64) -> Result<f64, Failure> {
    if value.is_finite() {
        return Ok(value);
    }
    Err(rejected(format!(
        "{field} must be a finite number, got {value}"
    )))
}

/// `value` of `field`, a positive finite number.
fn positive(field: &str, value: f64) -> Result<PositiveFinite, Failure> {
    PositiveFinite::parse_field(field, value).map_err(rejected)
}

/// `value` of `field`, a field a goal may leave out for `when_absent`: none
/// when it does, else a positive finite number.
fn positive_if_given(
    field: &str,
    value: Option<f64>,
    when_absent: &str,
) -> Result<Option<PositiveFinite>, Failure> {
    PositiveFinite::parse_optional_field(field, value, when_absent).map_err(rejected)
}

/// A goal's `timeout_s` in nanoseconds: none when the goal leaves it out, no
/// bound; refused at or below 0 and when not finite.
fn timeout(timeout_s: Option<f64>) -> Result<Option<i64>, Failure> {
    let secs = positive_if_given("timeout_s", timeout_s, "no bound")?;
    Ok(secs.map(|secs| {
        duration_ns(wait_from_secs(secs.get()).expect("a finite number above 0 is a wait"))
    }))
}

/// The refusal of the pose `name` that, in `frame`, the frame it runs in, lies
/// off the floor plane, naming the part, its value there, and what to send.
fn off_the_floor(name: PoseName, refusal: &GeometryError, frame: &str) -> Failure {
    rejected(pose_off_the_floor(
        &name.to_string(),
        name.noun(),
        refusal,
        frame,
    ))
}

/// How a refusal or a failure names the poses of a goal or a request:
/// navigate_to_pose's one pose is the target, and a pose of a list goes by
/// its place in `poses`, from 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoseNames {
    Target,
    Poses,
}

impl PoseNames {
    /// The name of the pose at `place`.
    pub fn at(self, place: usize) -> PoseName {
        match self {
            Self::Target => PoseName::Target,
            Self::Poses => PoseName::Pose(place),
        }
    }
}

/// The name of one pose of a goal or a request: navigate_to_pose's target, a
/// pose of `poses` by its place, or a compute_path's `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoseName {
    Target,
    Pose(usize),
    Start,
}

impl PoseName {
    /// What a message calls a pose of this kind when it says what to send.
    fn noun(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Pose(_) => "pose",
            Self::Start => "start",
        }
    }
}

impl fmt::Display for PoseName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Target => f.write_str("the target"),
            Self::Pose(place) => write!(f, "poses[{place}]"),
            Self::Start => f.write_str("start"),
        }
    }
}

/// A pose of a goal or a request as sent, with its name.
struct NamedPose {
    name: PoseName,
    position: [f64; 3],
    orientation: [f64; 4],
}

/// The poses `$poses` of a goal or a request as sent, named by their places.
macro_rules! named_poses {
    ($poses:expr) => {
        $poses
            .iter()
            .enumerate()
            .map(|(place, pose)| NamedPose {
                name: PoseName::Pose(place),
                position: pose.position,
                orientation: pose.orientation,
            })
            .collect::<Vec<NamedPose>>()
    };
}

/// The goal's `max_speed_m_s` held to describe_base's limits along x: none
/// when the goal leaves it out, the base's limits alone.
fn max_speed(max_speed_m_s: Option<f64>, base: &Base) -> Result<Option<PositiveFinite>, Failure> {
    let Some(speed) = positive_if_given(
        "max_speed_m_s",
        max_speed_m_s,
        "describe_base's limits alone",
    )?
    else {
        return Ok(None);
    };
    let largest = fastest(&base.linear_x);
    let deadband = base.linear_x.deadband();
    if speed.get() < deadband || speed.get() > largest {
        return Err(rejected(format!(
            "max_speed_m_s must lie from describe_base's linear_limits deadband along x, \
             {deadband} m/s, to the larger magnitude of its velocities along x, {largest} m/s, \
             got {speed} m/s"
        )));
    }
    Ok(Some(speed))
}

/// The controller's speed: the base's forward limit, at most the goal's
/// `max_speed`.
fn navigation_speed(max_speed: Option<PositiveFinite>, base: &Base) -> PositiveFinite {
    let forward = base.forward_speed_m_s();
    let speed = max_speed.map_or(forward, |cap| cap.get().min(forward));
    PositiveFinite::parse(speed).expect("a positive speed up to a positive forward limit")
}

/// The pose `name` on the floor plane in `frame`, the frame it runs in, its
/// heading in [-pi, pi]; refused when it lies off the floor plane.
fn planar_pose(name: PoseName, pose: Pose, frame: &str) -> Result<PlanarPose, Failure> {
    let planar = pose.planar().map_err(|e| off_the_floor(name, &e, frame))?;
    Ok(
        PlanarPose::new(planar.x(), planar.y(), normalize_angle(planar.yaw()))
            .expect("a finite heading wraps to a finite heading"),
    )
}

fn not_localized(message: impl Into<String>) -> NavigationFailure {
    NavigationFailure::new(NavigationKind::NotLocalized, message)
}

/// What a refusal of `poses` as a whole calls them when it says what to send:
/// navigate_to_pose's target, or the poses of a list.
fn noun_of_all(poses: &[(PoseName, PlanarPose)]) -> &'static str {
    match poses.first() {
        Some((PoseName::Target, _)) => "target",
        Some((PoseName::Pose(_) | PoseName::Start, _)) | None => "poses",
    }
}

/// What a refusal of `poses` in map says to send outside map.
fn send_outside_map(poses: &[(PoseName, PlanarPose)]) -> String {
    format!("send the {} in odom or the robot frame", noun_of_all(poses))
}

/// What a refusal of a get_grid in map says to ask outside map.
const GRID_OUTSIDE_MAP: &str = "ask for the grid with frame odom";

/// The refusal of a map-frame goal, request or get_grid while the room_map
/// link is vacant, saying `outside_map`, what to send outside map.
fn no_room_map(outside_map: &str) -> NavigationFailure {
    not_localized(format!(
        "no map is loaded: no node serves room_map to the navigator, its room_map link vacant: \
         launch the navigator with a room mapper bound to room_map, {TO_LOCALIZE}; or \
         {outside_map}"
    ))
}

/// The loaded map `map` that `poses` in map run on: refused with `rejected`
/// while the map has no extent, its mapping having read no scan, saying
/// `outside_map`, what to send outside map, and for the first pose outside
/// its extent, a closed rectangle.
fn on_the_map(
    poses: &[(PoseName, PlanarPose)],
    map: &LoadedMap,
    outside_map: &str,
) -> Result<MapRun, NavigationFailure> {
    let name = &map.load.map_name;
    let Some(extent) = map.extent else {
        return Err(of_navigation(rejected(format!(
            "the loaded map {name} has no extent yet: its mapping has read no scan: drive the \
             base until get_map_state gives the map's extent, or {outside_map}"
        ))));
    };
    let outside = poses
        .iter()
        .find(|(_, pose)| !extent.contains([pose.x(), pose.y()]));
    if let Some((pose_name, pose)) = outside {
        let ([x, y], noun) = ([pose.x(), pose.y()], pose_name.noun());
        let ([x_min, y_min], [x_max, y_max]) = (extent.min(), extent.max());
        return Err(of_navigation(rejected(format!(
            "{pose_name}, at x {x} m, y {y} m in map, lies outside the loaded map {name}, from x \
             {x_min} m to {x_max} m and y {y_min} m to {y_max} m: send a {noun} inside it"
        ))));
    }
    Ok(MapRun {
        admitted_after: 0,
        load: map.load.clone(),
        extent,
        cell_size_m: map.cell_size_m,
    })
}

/// The checks of `poses` in map against get_map_state's `state`, in
/// base_navigation's order: `rejected` for a pose outside the loaded map
/// ([`on_the_map`]); `not_localized` while no map is loaded or the
/// base is not localized; `precondition_failed` while room_map's
/// set_initial_pose waits. Each `not_localized` names load_map, then
/// set_initial_pose or reinitialize_global_localization, and says, while a
/// set_initial_pose waits, that it does, to the caller that `sent` the poses.
pub fn map_admission(
    poses: &[(PoseName, PlanarPose)],
    state: &MapState,
    sent: Sent,
    outside_map: &str,
) -> Result<MapRun, NavigationFailure> {
    let map = state
        .map
        .as_ref()
        .map(|map| on_the_map(poses, map, outside_map))
        .transpose()?;
    let waits = if state.waiting {
        format!("; {}", set_initial_pose_waits(sent))
    } else {
        String::new()
    };
    let Some(map) = map else {
        return Err(not_localized(format!(
            "no map is loaded: {TO_LOCALIZE}{waits}"
        )));
    };
    if !state.localized {
        return Err(not_localized(format!(
            "the base is not localized in map {}: call set_initial_pose or \
             reinitialize_global_localization; for another map, {TO_LOCALIZE}{waits}",
            map.load.map_name
        )));
    }
    if state.waiting {
        return Err(of_navigation(precondition_failed(set_initial_pose_waits(
            sent,
        ))));
    }
    Ok(map)
}

/// The poses of a goal or a request as checks 2 to 4 place them: its goals
/// and a compute_path's start, in the frame they run in, and that frame.
struct PlacedPoses {
    goals: Goals,
    start: Option<PlanarPose>,
    frame: RunFrame,
}

impl PlacedPoses {
    /// The poses of `goals` and `start`, named, placed in `frame`.
    fn of(
        goals: Goals<(PoseName, PlanarPose)>,
        start: Option<(PoseName, PlanarPose)>,
        frame: RunFrame,
    ) -> Self {
        Self {
            goals: goals.map(|(_, pose)| pose),
            start: start.map(|(_, pose)| pose),
            frame,
        }
    }
}

/// What a goal that follows a path gives of its end, as sent.
struct Ends {
    position_tolerance_m: f64,
    orientation_tolerance_rad: f64,
    max_speed_m_s: Option<f64>,
}

/// A goal that follows a path, as the checks admit it: its poses in the frame
/// they run in, that frame, the end of its follow, its speed cap, and the base
/// and the drive_states it is admitted on.
struct PathGoal {
    poses: Goals,
    frame: RunFrame,
    follow: FollowRequest,
    max_speed_m_s: Option<PositiveFinite>,
    admitted: Admitted,
}

impl PathGoal {
    /// The navigation through the goal's poses, named by `names`, that
    /// plans again each `replan_period_ns`.
    fn navigation(self, names: PoseNames, replan_period_ns: i64) -> (NavigationGoal, Admitted) {
        let goal = NavigationGoal {
            request: NavigationRequest {
                goals: self.poses,
                names,
                follow: self.follow,
                max_speed_m_s: self.max_speed_m_s,
                replan_period_ns,
            },
            frame: self.frame,
        };
        (goal, self.admitted)
    }
}

/// A get_grid the checks admit: the frame of the goal whose grid it gives,
/// map or odom, the base whose footprint that grid inflates around, and the
/// newest drive_states when it was answered.
#[derive(Debug)]
pub struct GridRequest {
    pub frame: RunFrame,
    pub base: Arc<Base>,
    pub at: Received,
}

/// A compute_path the checks admit: its start, when the request gives one,
/// and its poses, in the frame they run in, that frame, the base it plans
/// for, and the newest drive_states when it was accepted.
#[derive(Debug)]
pub struct ComputeGoal {
    pub start: Option<PlanarPose>,
    pub goals: Goals,
    pub frame: RunFrame,
    pub base: Arc<Base>,
    pub at: Received,
}

impl Shared {
    pub fn forward_view(&self) -> Result<(), Failure> {
        if lock_ignoring_poison(&self.grid)
            .grid_mut()
            .is_some_and(|grid| grid.obscured())
        {
            return Err(Failure::new(
                FailureKind::Blocked,
                "The forward depth camera lost sight of a nearby surface. Check the path and camera, then send a new goal when the view clears.",
            ));
        }
        Ok(())
    }
}

impl Admission {
    /// Check 3: `poses` in map: the map they run on, and the load of that
    /// map they are admitted on. Its wait for a map_poses and a grid
    /// runs up to the source timeout from get_map_state's answer, on the
    /// node's clock.
    fn map_run(
        &self,
        poses: &[(PoseName, PlanarPose)],
        sent: Sent,
        outside_map: &str,
    ) -> Result<MapRun, NavigationFailure> {
        let Some(room) = &self.shared.room else {
            return Err(no_room_map(outside_map));
        };
        let clock = &self.shared.clock;
        let source_timeout_ns = self.shared.config.stop.source_timeout_ns();
        let (state, query) = wait_for(room.state(clock, source_timeout_ns))
            .map_err(|why| not_localized(format!("{why}; then {TO_LOCALIZE}")))?;
        let answered_ns = clock::now_ns(clock);
        let mut map = map_admission(poses, &state, sent, outside_map)?;
        let deadline_ns = answered_ns.saturating_add(source_timeout_ns);
        map.admitted_after = wait_for(room.map.admitted_load(
            &map.load,
            query,
            &self.shared.link,
            clock,
            deadline_ns,
        ))
        .map_err(|waits| {
            not_localized(format!(
                "{waits}, within source_timeout_s {} s of get_map_state's answer: room_map holds \
                 no estimate, or the lidar or the mapper is silent; {TO_LOCALIZE}",
                seconds(source_timeout_ns)
            ))
        })?;
        Ok(map)
    }

    /// Check 1: describe_base's read for the newest start of the odometry,
    /// and the newest drive_states, for the caller that `sent` a goal or a
    /// request.
    fn base(&self, sent: Sent) -> Result<(Arc<Base>, Received), Failure> {
        let (base, newest) = self.base_read(sent)?;
        if base.odometry == OdometrySource::Commanded {
            return Err(precondition_failed(format!(
                "describe_base names commanded odometry: a {sent} of base_navigation needs a \
                 base that measures its motion"
            )));
        }
        Ok((base, newest))
    }

    /// describe_base's read for the newest start of the odometry, waited for
    /// within the source timeout, and the newest drive_states.
    fn base_read(&self, sent: Sent) -> Result<(Arc<Base>, Received), Failure> {
        let mut reads = self.base_reads.clone();
        let (base, start) = wait_for(reads.newest(self.shared.config.stop.source_timeout_ns()))?;
        Ok((base, self.newest_drive_states(start, sent)?.0))
    }

    /// The newest drive_states in the odometry of the describe_base read.
    fn newest_drive_states(
        &self,
        start: SystemTime,
        sent: Sent,
    ) -> Result<(Received, DriveWatch), Failure> {
        let (at, watch) = lock_ignoring_poison(&self.shared.link)
            .watch()
            .expect("describe_base is read once drive_states arrived");
        check_odometry(&at, start, sent)?;
        Ok((at, watch))
    }

    /// Capture both independently delivered stop signals before a goal can wait.
    fn motion_clearance(&self) -> (Option<Clearance>, u64) {
        let fleet = *self.shared.fleet.borrow();
        let start = lock_ignoring_poison(&self.shared.link)
            .newest()
            .map_or(0, |at| at.motion_start);
        (fleet, start)
    }

    /// Checks 5 to 7: drive_states, the sensors, the write access to the base
    /// and the holds, with the newest drive_states the goal is admitted at.
    fn follows(
        &self,
        base: Arc<Base>,
        start: SystemTime,
        (before, motion_start): (Option<Clearance>, u64),
    ) -> Result<Admitted, Failure> {
        let accepted = Instant::now();
        let (at, watch) = self.fresh(Sent::Goal, start, accepted)?;
        if !*self.shared.access.borrow() {
            return Err(resource_unavailable(NO_WRITE_ACCESS));
        }
        Self::holds(&at)?;
        let clearance = before.filter(|_| before == *self.shared.fleet.borrow()).ok_or_else(|| {
            precondition_failed("fleet_hold interrupted navigation or the navigator has no clear fleet listing. Check `peppy stack list` and send the goal again once the stack is clear.")
        })?;
        if at.state.motion_epoch == 0 || motion_start != at.motion_start {
            return Err(precondition_failed(
                "drive_states reports a missing or changed motion_epoch. Check the base and send the goal again once it follows with a nonzero motion_epoch.",
            ));
        }
        Ok(Admitted {
            accepted,
            watch,
            base,
            at,
            clearance,
        })
    }

    /// Check 5: the newest drive_states, refused with `resource_unavailable`
    /// while the report has expired, reports silent motion sensing, or
    /// a sensor sends no reading, in words for the caller that `sent` a goal
    /// or a request.
    fn fresh(
        &self,
        sent: Sent,
        start: SystemTime,
        accepted: Instant,
    ) -> Result<(Received, DriveWatch), Failure> {
        let now_ns = clock::now_ns(&self.shared.clock);
        let (at, watch) = self.newest_drive_states(start, sent)?;
        if !self.shared.sensors.cameras_live_since(accepted) {
            return Err(resource_unavailable(crate::streams::WAITING));
        }
        let state = at.state;
        let silent = lock_ignoring_poison(&self.shared.grid)
            .silent_sensors(now_ns, self.shared.sensors.count().get());
        let waits: Vec<String> = [
            at.stale_reason(now_ns)
                .map(|reason| format!("{reason}: wait for the base to send a current report")),
            (state.follow == FollowState::BaseSilence).then(|| {
                format!(
                    "drive_states reports follow_state base_silence, a silence of the base's \
                     motion sensing that holds the base: {}",
                    after_a_hold(sent)
                )
            }),
            (!silent.is_empty()).then(|| {
                format!(
                    "the navigator waits for {}",
                    self.shared
                        .sensors
                        .waits(&silent, self.shared.config.stop.source_timeout_s.get())
                )
            }),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !waits.is_empty() {
            return Err(resource_unavailable(waits.join("; ")));
        }
        Ok((at, watch))
    }

    /// Check 7: whether the base may move, by the drive_states `at`: refused
    /// with `precondition_failed` under a hold of the base's mode, a limb
    /// outside the footprint, the fleet hold, a robot stop, or a goal of the
    /// base's node.
    fn holds(at: &Received) -> Result<(), Failure> {
        let state = at.state;
        if state.follow == FollowState::BaseMode {
            let mode = state.mode.as_str();
            return Err(precondition_failed(match state.mode.to_standing() {
                Some(what) => format!(
                    "drive_states reports follow_state base_mode, the base's mode {mode} holding \
                     it: {what}, then send the goal again"
                ),
                None => format!(
                    "drive_states reports follow_state base_mode while the base's mode is \
                     {mode}: {}",
                    after_a_hold(Sent::Goal)
                ),
            }));
        }
        if !state.parts_within_footprint {
            return Err(precondition_failed(
                "drive_states reports parts_within_footprint false, a limb outside the base's \
                 footprint: bring the limbs home with postures' move_to_home, then send the \
                 goal again",
            ));
        }
        match state.follow {
            FollowState::FleetHold => Err(precondition_failed(format!(
                "drive_states reports follow_state fleet_hold: {FLEET_HOLD_CAUSES}; send the goal \
                 again once the base follows"
            ))),
            FollowState::RobotStop => Err(precondition_failed(format!(
                "drive_states reports follow_state robot_stop, a robot stop that holds the base: \
                 {}",
                after_a_hold(Sent::Goal)
            ))),
            FollowState::FollowerGoal => Err(precondition_failed(
                "drive_states reports follow_state follower_goal, a goal of the base's node that \
                 holds the base: send the goal again once that goal ends",
            )),
            FollowState::Following => Ok(()),
            FollowState::BaseMode => unreachable!("base_mode is refused before the limbs"),
            FollowState::BaseSilence => {
                unreachable!("check 5 refuses base_silence before check 7 runs")
            }
        }
    }

    /// The poses `poses`, parsed, in `frame` at `timestamp`: refused with
    /// `rejected` for a list of none, and for the first that is no pose.
    fn stamped(
        &self,
        frame: Option<&str>,
        timestamp: Option<SystemTime>,
        poses: &[NamedPose],
    ) -> Result<Goals<(PoseName, Stamped<Pose>)>, Failure> {
        Goals::new(poses.iter().collect())
            .map_err(|NoGoals| rejected("poses holds no pose: send at least one pose"))?
            .try_map(|named| self.stamped_pose(frame, timestamp, named))
    }

    /// The pose `named`, parsed, in `frame` at `timestamp`: refused with
    /// `rejected` when it is no pose.
    fn stamped_pose(
        &self,
        frame: Option<&str>,
        timestamp: Option<SystemTime>,
        named: &NamedPose,
    ) -> Result<(PoseName, Stamped<Pose>), Failure> {
        Pose::parse(named.position, named.orientation)
            .and_then(|pose| Stamped::parse(self.placer.frame_of(frame), timestamp, pose))
            .map(|stamped| (named.name, stamped))
            .map_err(|e| rejected(format!("{}: {e}", named.name)))
    }

    /// Checks 2 to 4 of `goals` and a compute_path's `start`, each check over
    /// the goals in their order, then the start, and the frame they run in.
    /// Poses in map: each on the floor plane, each inside the loaded map, and
    /// the map's run. Poses in another frame: each placed in odom by the
    /// robot's tree, each on the floor plane, and each inside the grid of the
    /// floor centered on the base at `base_at`. The refusals speak to the
    /// caller that `sent` the poses.
    fn placed(
        &self,
        goals: Goals<(PoseName, Stamped<Pose>)>,
        start: Option<(PoseName, Stamped<Pose>)>,
        base_at: [f64; 2],
        sent: Sent,
    ) -> Result<PlacedPoses, TargetFailure> {
        let navigation = |failure: Failure| TargetFailure::from(of_navigation(failure));
        let in_map = goals
            .poses()
            .first()
            .is_some_and(|(_, stamped)| stamped.frame().as_str() == MAP_FRAME);
        if in_map {
            let on_the_floor = |(name, stamped): (PoseName, Stamped<Pose>)| {
                planar_pose(name, *stamped.value(), MAP_FRAME).map(|pose| (name, pose))
            };
            let goals = goals.try_map(on_the_floor).map_err(navigation)?;
            let start = start.map(on_the_floor).transpose().map_err(navigation)?;
            let every: Vec<(PoseName, PlanarPose)> =
                goals.poses().iter().copied().chain(start).collect();
            let run = self.map_run(&every, sent, &send_outside_map(&every))?;
            return Ok(PlacedPoses::of(goals, start, RunFrame::Map(run)));
        }
        let odom = odometry_frame();
        let in_odom = |(name, stamped): (PoseName, Stamped<Pose>)| {
            self.placer
                .place_in_now(&stamped, &odom)
                .map(|placed| (name, placed.value))
                .map_err(|e| Unplaced::of(name, &e))
        };
        let goals = goals.try_map(in_odom)?;
        let start = start.map(in_odom).transpose()?;
        let on_the_floor = |(name, pose): (PoseName, Pose)| {
            planar_pose(name, pose, odom.as_str()).map(|pose| (name, pose))
        };
        let goals = goals.try_map(on_the_floor).map_err(navigation)?;
        let start = start.map(on_the_floor).transpose().map_err(navigation)?;
        let grid = &self.shared.config.grid;
        let half_side_m = grid.half_side_m();
        let outside = goals
            .poses()
            .iter()
            .chain(&start)
            .find(|(_, pose)| !grid.square_holds(base_at, [pose.x(), pose.y()]));
        if let Some((name, pose)) = outside {
            return Err(navigation(rejected(format!(
                "{name}, placed in odom at x {} m, y {} m, lies outside the grid of the floor \
                 centered on the base, {half_side_m} m from it along odom's x and y: send a \
                 nearer {}",
                pose.x(),
                pose.y(),
                name.noun()
            ))));
        }
        Ok(PlacedPoses::of(goals, start, RunFrame::Odometry))
    }

    /// The checks of a goal that follows a path, in base_navigation's order:
    /// check 1, its poses and its values, checks 2 to 4 of its poses, then
    /// checks 5 and 6. It gives the poses in the frame they run in, that
    /// frame, the end of the follow, the goal's speed cap, and what the goal
    /// is admitted on.
    fn path_goal(
        &self,
        frame: Option<&str>,
        timestamp: Option<SystemTime>,
        poses: &[NamedPose],
        ends: Ends,
    ) -> Result<PathGoal, TargetFailure> {
        let navigation = |failure: Failure| TargetFailure::from(of_navigation(failure));
        let before = self.motion_clearance();
        let (base, newest) = self.base(Sent::Goal).map_err(navigation)?;
        let stamped = self.stamped(frame, timestamp, poses).map_err(navigation)?;
        let position_tolerance_m =
            positive("position_tolerance_m", ends.position_tolerance_m).map_err(navigation)?;
        let orientation_tolerance_rad =
            positive("orientation_tolerance_rad", ends.orientation_tolerance_rad)
                .map_err(navigation)?;
        let max_speed_m_s = max_speed(ends.max_speed_m_s, &base).map_err(navigation)?;
        let follow = FollowRequest {
            position_tolerance_m,
            orientation_tolerance_rad,
            speed_m_s: navigation_speed(max_speed_m_s, &base),
        };
        let base_at = [newest.state.pose.x(), newest.state.pose.y()];
        let placed = self.placed(stamped, None, base_at, Sent::Goal)?;
        let admitted = self
            .follows(base, newest.state.odometry_start, before)
            .map_err(navigation)?;
        self.shared.forward_view().map_err(navigation)?;
        Ok(PathGoal {
            poses: placed.goals,
            frame: placed.frame,
            follow,
            max_speed_m_s,
            admitted,
        })
    }

    /// A navigate_to_pose goal, checked in base_navigation's order.
    pub fn navigation(
        &self,
        data: &navigate_to_pose::GoalRequestData,
    ) -> Result<(NavigationGoal, Admitted), TargetFailure> {
        let target = &data.target;
        let poses = [NamedPose {
            name: PoseName::Target,
            position: target.position,
            orientation: target.orientation,
        }];
        let ends = Ends {
            position_tolerance_m: data.position_tolerance_m,
            orientation_tolerance_rad: data.orientation_tolerance_rad,
            max_speed_m_s: data.max_speed_m_s,
        };
        let goal = self.path_goal(target.frame.as_deref(), target.timestamp, &poses, ends)?;
        let replan_period_ns = self.shared.config.replan_period_ns;
        Ok(goal.navigation(PoseNames::Target, replan_period_ns))
    }

    /// A navigate_through_poses goal, checked as a navigate_to_pose's is,
    /// each of its poses as the target.
    pub fn through_poses(
        &self,
        data: &navigate_through_poses::GoalRequestData,
    ) -> Result<(NavigationGoal, Admitted), TargetFailure> {
        let ends = Ends {
            position_tolerance_m: data.position_tolerance_m,
            orientation_tolerance_rad: data.orientation_tolerance_rad,
            max_speed_m_s: data.max_speed_m_s,
        };
        let poses = named_poses!(data.poses);
        let goal = self.path_goal(data.frame.as_deref(), data.timestamp, &poses, ends)?;
        let replan_period_ns = self.shared.config.through_poses.replan_period_ns;
        Ok(goal.navigation(PoseNames::Poses, replan_period_ns))
    }

    /// A follow_path goal, checked as a navigate_through_poses' is, its
    /// poses the path.
    pub fn follow_path(
        &self,
        data: &follow_path::GoalRequestData,
    ) -> Result<(FollowGoal, Admitted), TargetFailure> {
        let ends = Ends {
            position_tolerance_m: data.position_tolerance_m,
            orientation_tolerance_rad: data.orientation_tolerance_rad,
            max_speed_m_s: data.max_speed_m_s,
        };
        let poses = named_poses!(data.poses);
        let checked = self.path_goal(data.frame.as_deref(), data.timestamp, &poses, ends)?;
        let goal = FollowGoal {
            path: Path::through(checked.poses),
            follow: checked.follow,
            frame: checked.frame,
        };
        Ok((goal, checked.admitted))
    }

    /// A compute_path request, checked as a navigate_through_poses' is up to
    /// check 5, its `start`, when given, as one more pose: the holds of the
    /// base do not refuse it.
    pub fn compute_path(
        &self,
        data: &compute_path::GoalRequestData,
    ) -> Result<ComputeGoal, TargetFailure> {
        let navigation = |failure: Failure| TargetFailure::from(of_navigation(failure));
        let (base, newest) = self.base(Sent::Request).map_err(navigation)?;
        let (frame, timestamp) = (data.frame.as_deref(), data.timestamp);
        let through = named_poses!(data.poses);
        let goals = self
            .stamped(frame, timestamp, &through)
            .map_err(navigation)?;
        let start = data
            .start
            .as_ref()
            .map(|start| {
                let named = NamedPose {
                    name: PoseName::Start,
                    position: start.position,
                    orientation: start.orientation,
                };
                self.stamped_pose(frame, timestamp, &named)
            })
            .transpose()
            .map_err(navigation)?;
        let base_at = [newest.state.pose.x(), newest.state.pose.y()];
        let placed = self.placed(goals, start, base_at, Sent::Request)?;
        let (at, _) = self
            .fresh(Sent::Request, newest.state.odometry_start, Instant::now())
            .map_err(navigation)?;
        Ok(ComputeGoal {
            start: placed.start,
            goals: placed.goals,
            frame: placed.frame,
            base,
            at,
        })
    }

    /// A get_grid, checked as base_navigation states: the read of describe_base
    /// waited for as a goal waits for it; for the map frame, the checks of a
    /// navigation in map ([`map_admission`]) with no pose; for any other frame,
    /// the frame placed in odom by the robot's tree at the latest time,
    /// refused with the lookup's kind.
    pub fn get_grid(&self, frame: Option<&str>) -> Result<GridRequest, TargetFailure> {
        let navigation = |failure: Failure| TargetFailure::from(of_navigation(failure));
        let (base, newest) = self.base_read(Sent::Request).map_err(navigation)?;
        let frame = self.placer.frame_of(frame);
        let run = if frame == MAP_FRAME {
            RunFrame::Map(self.map_run(&[], Sent::Request, GRID_OUTSIDE_MAP)?)
        } else {
            let origin = Pose::parse([0.0; 3], [0.0, 0.0, 0.0, 1.0])
                .and_then(|origin| Stamped::parse(frame, None, origin))
                .map_err(|e| navigation(rejected(format!("frame {frame:?}: {e}"))))?;
            self.placer
                .place_in_now(&origin, &odometry_frame())
                .map_err(|e| Unplaced::of(format!("frame {frame:?}"), &e))?;
            RunFrame::Odometry
        };
        Ok(GridRequest {
            frame: run,
            base,
            at: self
                .newest_drive_states(newest.state.odometry_start, Sent::Request)
                .map_err(navigation)?
                .0,
        })
    }

    /// A spin goal, checked in base_navigation's order.
    pub fn spin(&self, data: &spin::GoalRequestData) -> Result<(SpinRequest, Admitted), Failure> {
        let before = self.motion_clearance();
        let (base, newest) = self.base(Sent::Goal)?;
        let angle_rad = finite("angle_rad", data.angle_rad)?;
        let timeout_ns = timeout(data.timeout_s)?;
        let (clockwise, counterclockwise) = base.angular.velocity_range();
        if (angle_rad > 0.0 && counterclockwise == 0.0) || (angle_rad < 0.0 && clockwise == 0.0) {
            return Err(rejected(format!(
                "angle_rad {angle_rad} turns the base the way describe_base's angular_limits \
                 give a rate of 0, min_rate {clockwise} and max_rate {counterclockwise} rad/s: \
                 send a turn the base executes"
            )));
        }
        let admitted = self.follows(base, newest.state.odometry_start, before)?;
        Ok((
            SpinRequest {
                angle_rad,
                timeout_ns,
            },
            admitted,
        ))
    }

    /// A drive_on_heading (`Forward`) or a back_up (`Backward`) of
    /// `distance_m` at `speed_m_s` within `timeout_s`, checked in
    /// base_navigation's order.
    fn straight(
        &self,
        direction: Direction,
        distance_m: f64,
        speed_m_s: f64,
        timeout_s: Option<f64>,
    ) -> Result<(StraightRequest, Admitted), Failure> {
        let before = self.motion_clearance();
        let (base, newest) = self.base(Sent::Goal)?;
        let distance = positive("distance_m", distance_m)?;
        let speed = positive("speed_m_s", speed_m_s)?;
        let timeout_ns = timeout(timeout_s)?;
        let deadband = base.linear_x.deadband();
        let limit = direction.fastest_m_s(&base);
        if speed.get() < deadband || speed.get() > limit {
            let (name, bound) = match direction {
                Direction::Forward => ("max_velocity", "drive_on_heading"),
                Direction::Backward => ("the magnitude of min_velocity", "back_up"),
            };
            return Err(rejected(format!(
                "speed_m_s of a {bound} must lie from describe_base's linear_limits deadband along \
                 x, {deadband} m/s, to {name} along x, {limit} m/s, got {} m/s",
                speed.get()
            )));
        }
        check_drive_end(
            newest.state.pose.yaw(),
            distance.get(),
            self.shared.config.grid.half_side_m(),
        )
        .map_err(rejected)?;
        let admitted = self.follows(base, newest.state.odometry_start, before)?;
        if matches!(direction, Direction::Forward) {
            self.shared.forward_view()?;
        }
        Ok((
            StraightRequest {
                distance_m: distance,
                speed_m_s: speed,
                timeout_ns,
            },
            admitted,
        ))
    }

    /// A drive_on_heading goal, checked in base_navigation's order.
    pub fn drive_on_heading(
        &self,
        data: &drive_on_heading::GoalRequestData,
    ) -> Result<(StraightRequest, Admitted), Failure> {
        self.straight(
            Direction::Forward,
            data.distance_m,
            data.speed_m_s,
            data.timeout_s,
        )
    }

    /// A back_up goal, checked in base_navigation's order.
    pub fn back_up(
        &self,
        data: &back_up::GoalRequestData,
    ) -> Result<(StraightRequest, Admitted), Failure> {
        self.straight(
            Direction::Backward,
            data.distance_m,
            data.speed_m_s,
            data.timeout_s,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::{Duration, SystemTime};

    use control_core::robot_tree::RobotTree;
    use frame_tree::arithmetic::quaternion_of_yaw;
    use frame_tree::{MovingMessage, Publisher, TransformRecord};
    use hegel::TestCase;
    use hegel::generators as gs;
    use navigation_core::saved_grid::MapExtent;
    use tokio::sync::watch;

    use crate::base::BaseRead;
    use crate::base::tests::answer;
    use crate::config::tests::config;
    use crate::follow::{ROBOT_FRAME, robot_frame};
    use crate::grid::tests::grid;
    use crate::link::Mode;
    use crate::link::tests::state;
    use crate::room_map::MapLoad;
    use crate::sensors::tests::{camera_slot, sensors_of};

    const NOW_NS: i64 = 10_000_000_000;

    fn lab() -> MapLoad {
        MapLoad {
            map_name: "lab".to_string(),
            loaded_at: SystemTime::UNIX_EPOCH,
        }
    }

    /// The holds a test reports, at most one: drive_states carry one
    /// follow_state.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Hold {
        None,
        BaseSilence,
        BaseMode,
        Fleet,
        RobotStop,
    }

    /// The causes a test sets: each true breaks one check of the order.
    #[derive(Clone, Copy, Debug)]
    struct Causes {
        no_read: bool,
        commanded: bool,
        rejected: bool,
        map: bool,
        silent_link: bool,
        silent_sensor: bool,
        no_write_access: bool,
        parts_outside: bool,
        hold: Hold,
    }

    /// The kind of each cause, in base_navigation's order.
    fn earliest(c: Causes) -> Option<navigate_to_pose::FailureKind> {
        use navigate_to_pose::FailureKind as K;
        [
            (c.no_read, K::ResourceUnavailable),
            (c.commanded, K::PreconditionFailed),
            (c.rejected, K::Rejected),
            (c.map, K::NotLocalized),
            (c.silent_link, K::ResourceUnavailable),
            (c.hold == Hold::BaseSilence, K::ResourceUnavailable),
            (c.silent_sensor, K::ResourceUnavailable),
            (c.no_write_access, K::ResourceUnavailable),
            (c.hold == Hold::BaseMode, K::PreconditionFailed),
            (c.parts_outside, K::PreconditionFailed),
            (c.hold == Hold::Fleet, K::PreconditionFailed),
            (c.hold == Hold::RobotStop, K::PreconditionFailed),
        ]
        .into_iter()
        .find_map(|(set, kind)| set.then_some(kind))
    }

    /// The tree of a base whose odometry places the robot frame at x 1 m,
    /// y 2 m, heading 0.5 rad in odom.
    fn placer() -> Arc<Placer> {
        let tree = RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window");
        let backbone = Publisher {
            core_node: "core".to_owned(),
            instance_id: "backbone".to_owned(),
        };
        let stamp = SystemTime::UNIX_EPOCH + Duration::from_secs(10);
        tree.take_moving(
            &backbone,
            &MovingMessage {
                timestamp: stamp,
                transforms: vec![TransformRecord::new(
                    "odom",
                    ROBOT_FRAME,
                    [1.0, 2.0, 0.0],
                    quaternion_of_yaw(0.5),
                )],
                start_timestamp: SystemTime::UNIX_EPOCH,
            },
        )
        .expect("odom to the robot frame");
        Arc::new(Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO))
    }

    fn admission(c: Causes) -> Admission {
        // The clock keeps its tick once its feed is gone.
        let (clock, feed) = NodeClock::simulation();
        feed.tick(NOW_NS as u64);
        let mut described = answer(1.0);
        if c.commanded {
            described.odometry_source = "commanded".to_string();
        }
        let base = Arc::new(Base::parse(&described, &config()).expect("a base"));
        let mut newest = state(0, 10, 1.0, FollowState::Following);
        newest.pose = PlanarPose::new(1.0, 2.0, 0.5).unwrap();
        newest.follow = match c.hold {
            Hold::None => FollowState::Following,
            Hold::BaseSilence => FollowState::BaseSilence,
            Hold::BaseMode => FollowState::BaseMode,
            Hold::Fleet => FollowState::FleetHold,
            Hold::RobotStop => FollowState::RobotStop,
        };
        if c.hold == Hold::BaseMode {
            newest.mode = Mode::Damped;
        }
        newest.parts_within_footprint = !c.parts_outside;
        let mut link = Link::default();
        let arrived_ns = if c.silent_link {
            NOW_NS - 500_000_001
        } else {
            NOW_NS
        };
        link.take(newest, arrived_ns);
        let (_, starts) = watch::channel(Some(newest.odometry_start));
        let read = (!c.no_read).then(|| BaseRead {
            odometry_start: newest.odometry_start,
            answer: Ok(base.clone()),
        });
        let (_, reads) = watch::channel(read);
        let mut live = grid();
        let reading_ns = if c.silent_sensor {
            NOW_NS - config().stop.source_timeout_ns() - 1
        } else {
            NOW_NS
        };
        live.insert_depth_frame(
            0,
            &Vec::new().into(),
            PlanarPose::IDENTITY,
            frame_tree::Transform::IDENTITY,
            PositiveFinite::parse(4.0).unwrap(),
            reading_ns,
        )
        .expect("source 0");
        let mut slot = GridSlot::default();
        slot.set(live);
        Admission {
            shared: Shared {
                fleet: watch::channel(Some(Clearance(1))).1,
                access: watch::channel(!c.no_write_access).1,
                config: Arc::new(config()),
                clock: clock.clone(),
                link: Arc::new(Mutex::new(link)),
                grid: Arc::new(Mutex::new(slot)),
                sensors: Arc::new(sensors_of(vec![camera_slot("front")])),
                room: None,
            },
            base_reads: BaseReads {
                reporter: Default::default(),
                starts,
                reads,
                clock,
            },
            placer: placer(),
        }
    }

    /// A navigation 1 m ahead of the robot frame, in the frame `frame`.
    fn goal(frame: Option<&str>, max_speed_m_s: Option<f64>) -> navigate_to_pose::GoalRequestData {
        navigate_to_pose::GoalRequestData {
            target: navigate_to_pose::GoalTarget {
                frame: frame.map(str::to_owned),
                timestamp: None,
                position: [1.0, 0.0, 0.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            },
            position_tolerance_m: 0.1,
            orientation_tolerance_rad: 0.2,
            max_speed_m_s,
        }
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime")
    }

    // A goal with several causes gets the kind of the earliest check,
    // and a goal with none is admitted, its target placed in odom.
    #[hegel::test]
    fn a_goal_with_several_causes_gets_the_kind_of_the_earliest(tc: TestCase) {
        let draw = || tc.draw(gs::booleans());
        let index: usize = tc.draw(gs::integers().min_value(0).max_value(4));
        let hold = [
            Hold::None,
            Hold::BaseSilence,
            Hold::BaseMode,
            Hold::Fleet,
            Hold::RobotStop,
        ][index];
        let causes = Causes {
            no_read: draw(),
            commanded: draw(),
            rejected: draw(),
            map: draw(),
            silent_link: draw(),
            silent_sensor: draw(),
            no_write_access: draw(),
            parts_outside: draw(),
            hold,
        };
        let admission = admission(causes);
        let data = goal(
            causes.map.then_some(MAP_FRAME),
            causes.rejected.then_some(-0.1),
        );
        let admitted = runtime().block_on(async { admission.navigation(&data) });
        let refused = admitted
            .as_ref()
            .err()
            .cloned()
            .map(|refusal| refusal.for_member(navigate_to_pose::FailureKind::parse));
        assert_eq!(
            refused.as_ref().map(|(kind, _)| *kind),
            earliest(causes),
            "{causes:?}: {refused:?}"
        );
        if let Ok((goal, _)) = admitted {
            let expected = [1.0 + 0.5_f64.cos(), 2.0 + 0.5_f64.sin()];
            let target = goal.request.goals.last();
            assert!(
                (target.x() - expected[0]).abs() < 1e-9 && (target.y() - expected[1]).abs() < 1e-9,
                "the target 1 m ahead of the robot frame, in odom: {goal:?}"
            );
            assert_eq!(goal.frame, RunFrame::Odometry);
        }
    }

    #[test]
    fn motion_clearance_allows_a_first_report_but_no_intervening_epoch() {
        let admission = admission(NO_CAUSE);
        let link = &admission.shared.link;
        let (base, first) = runtime()
            .block_on(async { admission.base(Sent::Goal) })
            .unwrap();
        *lock_ignoring_poison(link) = Link::default();
        let before = admission.motion_clearance();
        let at = first.state;
        lock_ignoring_poison(link).take(at, NOW_NS);
        let check = |before| admission.follows(base.clone(), at.odometry_start, before);
        check(before).expect("a first report");
        let held = crate::link::DriveState {
            follow: FollowState::FleetHold,
            motion_epoch: 0,
            ..at
        };
        lock_ignoring_poison(link).take(held, NOW_NS);
        lock_ignoring_poison(link).take(at, NOW_NS);
        let refused = check(before).expect_err("a late report cannot restore an interrupted epoch");
        assert_eq!(refused.kind, FailureKind::PreconditionFailed);
        check(admission.motion_clearance()).expect("a new goal in a clear interval");
    }

    // The refusals of a hold say when to send the goal again, that of a map
    // target with the room_map link vacant says what to launch and to call,
    // and that of resources names each the goal waits for.
    #[test]
    fn the_refusals_say_what_to_do() {
        let message = |causes: Causes, frame: Option<&str>| {
            let admission = admission(causes);
            let data = goal(frame, None);
            runtime()
                .block_on(async { admission.navigation(&data) })
                .expect_err("a refusal")
                .for_member(navigate_to_pose::FailureKind::parse)
                .1
        };
        let stop = message(
            Causes {
                hold: Hold::RobotStop,
                ..NO_CAUSE
            },
            None,
        );
        assert!(stop.ends_with(&after_a_hold(Sent::Goal)), "{stop}");
        let fleet = message(
            Causes {
                hold: Hold::Fleet,
                ..NO_CAUSE
            },
            None,
        );
        assert!(
            fleet.contains(FLEET_HOLD_CAUSES)
                && fleet.ends_with("send the goal again once the base follows"),
            "{fleet}"
        );
        let silence = message(
            Causes {
                hold: Hold::BaseSilence,
                ..NO_CAUSE
            },
            None,
        );
        assert!(silence.ends_with(&after_a_hold(Sent::Goal)), "{silence}");
        let mode = message(
            Causes {
                hold: Hold::BaseMode,
                ..NO_CAUSE
            },
            None,
        );
        assert!(
            mode.contains("damped") && mode.contains("emergency stop"),
            "{mode}"
        );
        let map = message(NO_CAUSE, Some(MAP_FRAME));
        for part in [
            "no map is loaded",
            "room_map link vacant",
            TO_LOCALIZE,
            "send the target in odom or the robot frame",
        ] {
            assert!(map.contains(part), "{part}: {map}");
        }
        let sensor = message(
            Causes {
                silent_sensor: true,
                ..NO_CAUSE
            },
            None,
        );
        assert!(sensor.contains("the depth camera front"), "{sensor}");
        let every_resource = message(
            Causes {
                silent_link: true,
                silent_sensor: true,
                hold: Hold::BaseSilence,
                ..NO_CAUSE
            },
            None,
        );
        for cause in [
            "no drive_states for",
            "base_silence",
            "the depth camera front",
        ] {
            assert!(every_resource.contains(cause), "{cause}: {every_resource}");
        }
    }

    /// The map state a test draws: each true breaks one check of a map-frame
    /// goal, `loaded` and `localized` false break one each.
    #[derive(Clone, Copy, Debug)]
    struct MapCauses {
        loaded: bool,
        extent: bool,
        outside: bool,
        waiting: bool,
        localized: bool,
    }

    /// The kind of the earliest check `c` breaks, in base_navigation's order.
    fn map_earliest(c: MapCauses) -> Option<navigate_to_pose::FailureKind> {
        use navigate_to_pose::FailureKind as K;
        [
            (c.loaded && (!c.extent || c.outside), K::Rejected),
            (!c.loaded || !c.localized, K::NotLocalized),
            (c.waiting, K::PreconditionFailed),
        ]
        .into_iter()
        .find_map(|(set, kind)| set.then_some(kind))
    }

    // base_navigation's checks of a map-frame goal against get_map_state's
    // answer: a goal with several causes gets the kind of the earliest of
    // rejected, not_localized and precondition_failed, each message naming
    // what to do, every not_localized load_map, then set_initial_pose or
    // reinitialize_global_localization, and that a set_initial_pose waits
    // while one does; a goal with none runs on the loaded map, a point on its
    // extent's edge inside it.
    #[hegel::test]
    fn a_map_goal_gets_the_kind_of_the_earliest_check_of_the_map_state(tc: TestCase) {
        use navigate_to_pose::FailureKind as K;
        let draw = || tc.draw(gs::booleans());
        let c = MapCauses {
            loaded: draw(),
            extent: draw(),
            outside: draw(),
            waiting: draw(),
            localized: draw(),
        };
        let index: usize = tc.draw(gs::integers().min_value(0).max_value(2));
        let [x, y] = if c.outside {
            [[2.001, 0.0], [0.0, -3.001], [-5.0, 5.0]][index]
        } else {
            [[-1.0, -3.0], [2.0, 0.5], [0.5, -1.0]][index]
        };
        let extent = MapExtent::parse([-1.0, 2.0, -3.0, 0.5]).unwrap();
        let cell_size_m = PositiveFinite::parse(0.05).unwrap();
        let state = MapState {
            map: c.loaded.then(|| LoadedMap {
                load: lab(),
                cell_size_m,
                extent: c.extent.then_some(extent),
            }),
            waiting: c.waiting,
            localized: c.localized,
        };
        let target = [(PoseName::Target, PlanarPose::new(x, y, 0.0).unwrap())];
        let admitted = map_admission(&target, &state, Sent::Goal, &send_outside_map(&target));
        let refused = admitted
            .as_ref()
            .err()
            .map(|failure| (K::from(failure.kind), failure.message.clone()));
        assert_eq!(
            refused.as_ref().map(|(kind, _)| *kind),
            map_earliest(c),
            "{c:?}: {refused:?}"
        );
        match (refused, admitted) {
            (Some((K::NotLocalized, message)), _) => {
                assert!(message.contains(TO_LOCALIZE), "{message}");
                assert_eq!(
                    message.contains(&set_initial_pose_waits(Sent::Goal)),
                    c.waiting,
                    "{message}"
                );
            }
            (Some((K::Rejected, message)), _) => {
                let names = if c.extent {
                    "from x -1 m to 2 m and y -3 m to 0.5 m"
                } else {
                    "until get_map_state gives the map's extent"
                };
                assert!(message.contains(names), "{message}");
            }
            (Some((K::PreconditionFailed, message)), _) => {
                assert_eq!(message, set_initial_pose_waits(Sent::Goal));
            }
            (None, Ok(map)) => assert_eq!(
                map,
                MapRun {
                    admitted_after: 0,
                    load: lab(),
                    extent,
                    cell_size_m,
                }
            ),
            other => panic!("{c:?}: {other:?}"),
        }
    }

    // A check of poses in map runs over every pose: a list whose first pose lies
    // inside the loaded map and a later one outside it is refused with
    // rejected, naming the first pose outside it.
    #[test]
    fn a_later_pose_outside_the_loaded_map_is_rejected_naming_its_place() {
        let state = MapState {
            map: Some(LoadedMap {
                load: lab(),
                cell_size_m: PositiveFinite::parse(0.05).unwrap(),
                extent: Some(MapExtent::parse([-1.0, 2.0, -3.0, 0.5]).unwrap()),
            }),
            waiting: false,
            localized: true,
        };
        let poses = [(0.5, -1.0), (2.5, 0.0), (-5.0, 5.0)]
            .iter()
            .enumerate()
            .map(|(place, &(x, y))| (PoseName::Pose(place), PlanarPose::new(x, y, 0.0).unwrap()))
            .collect::<Vec<_>>();
        let refused = map_admission(&poses, &state, Sent::Goal, &send_outside_map(&poses))
            .expect_err("a refusal");
        assert_eq!(refused.kind, NavigationKind::Goal(FailureKind::Rejected));
        assert_eq!(
            refused.message,
            "poses[1], at x 2.5 m, y 0 m in map, lies outside the loaded map lab, from x -1 m to \
             2 m and y -3 m to 0.5 m: send a pose inside it"
        );
    }

    // A refusal of poses in map that says to send them in another frame names
    // navigate_to_pose's target, or a list's poses.
    #[test]
    fn a_refusal_to_send_poses_in_another_frame_names_the_target_or_the_poses() {
        let no_extent = LoadedMap {
            load: lab(),
            cell_size_m: PositiveFinite::parse(0.05).unwrap(),
            extent: None,
        };
        let pose = PlanarPose::new(0.5, -1.0, 0.0).unwrap();
        for (name, noun) in [(PoseName::Target, "target"), (PoseName::Pose(0), "poses")] {
            let poses = [(name, pose)];
            let what_to_send = format!("send the {noun} in odom or the robot frame");
            let vacant = no_room_map(&send_outside_map(&poses)).message;
            assert!(vacant.ends_with(&what_to_send), "{vacant}");
            let unmapped = on_the_map(&poses, &no_extent, &send_outside_map(&poses))
                .expect_err("a refusal")
                .message;
            assert!(unmapped.ends_with(&what_to_send), "{unmapped}");
        }
    }

    // A target off the floor in the map frame is rejected before not_localized,
    // naming the part and what to send: a planar target in map or the robot
    // frame.
    #[test]
    fn a_map_target_off_the_floor_is_rejected_naming_the_part() {
        let refusal = off_the_floor(
            PoseName::Target,
            &GeometryError::OffFloor { z: 0.2 },
            MAP_FRAME,
        );
        assert_eq!(refusal.kind, FailureKind::Rejected);
        assert_eq!(
            refusal.message,
            "the target's position, placed in map, lies 0.2 m above the floor plane: send a \
             target in map or the robot frame with a position [x, y, 0] and an orientation \
             [0, 0, sin(yaw/2), cos(yaw/2)]"
        );
    }

    // A goal that leaves out max_speed_m_s sets no cap and drives at the
    // forward limit; a speed of 0 or below, inside the deadband or above the
    // limits is rejected.
    #[test]
    fn a_navigation_speed_is_held_to_the_limits_along_x() {
        let base = Base::parse(&answer(1.0), &config()).expect("a base");
        let speed = |max_speed_m_s| {
            max_speed(max_speed_m_s, &base).map(|cap| {
                (
                    cap.map(PositiveFinite::get),
                    navigation_speed(cap, &base).get(),
                )
            })
        };
        assert_eq!(speed(None), Ok((None, 0.5)));
        assert_eq!(speed(Some(0.3)), Ok((Some(0.3), 0.3)));
        for refused in [0.0, -0.1, 0.01, 0.51, f64::NAN] {
            assert!(max_speed(Some(refused), &base).is_err(), "{refused}");
        }
    }

    // A navigate_to_pose, a navigate_through_poses and a follow_path that
    // leave out max_speed_m_s drive at describe_base's forward limit, one that
    // gives it drives at most at it, and one that gives the placeholder 0 is
    // refused with rejected, the message saying to leave it out.
    #[test]
    fn a_goal_leaves_out_max_speed_m_s_for_the_bases_limits_alone() {
        let admission = admission(NO_CAUSE);
        let ahead = [([1.0, 0.0, 0.0], LEVEL)];
        let speeds = |max_speed_m_s: Option<f64>| {
            runtime().block_on(async {
                [
                    admission
                        .navigation(&goal(None, max_speed_m_s))
                        .map(|(goal, _)| goal.request.follow.speed_m_s.get()),
                    admission
                        .through_poses(&navigate_through_poses::GoalRequestData {
                            max_speed_m_s,
                            ..through(&ahead)
                        })
                        .map(|(goal, _)| goal.request.follow.speed_m_s.get()),
                    admission
                        .follow_path(&follow_path::GoalRequestData {
                            max_speed_m_s,
                            ..path(&ahead)
                        })
                        .map(|(goal, _)| goal.follow.speed_m_s.get()),
                ]
                .map(|admitted| admitted.map_err(refusal))
            })
        };
        let zero = (
            navigate_to_pose::FailureKind::Rejected,
            "`max_speed_m_s` must be above 0, got 0: leave it out for describe_base's limits alone"
                .to_string(),
        );
        for (max_speed_m_s, expected) in [
            (None, Ok(0.5)),
            (Some(0.3), Ok(0.3)),
            (Some(0.0), Err(zero)),
        ] {
            for admitted in speeds(max_speed_m_s) {
                assert_eq!(admitted, expected, "{max_speed_m_s:?}");
            }
        }
        let cap = |max_speed_m_s| {
            runtime()
                .block_on(async { admission.navigation(&goal(None, max_speed_m_s)) })
                .expect("admitted")
                .0
                .request
                .max_speed_m_s
                .map(PositiveFinite::get)
        };
        assert_eq!((cap(None), cap(Some(0.3))), (None, Some(0.3)));
    }

    // A straight drive whose end leaves the grid centered on the base is
    // rejected; a timeout left out sets no bound, and one of 0 or below or not
    // finite is rejected.
    #[test]
    fn a_straight_drive_ends_inside_the_grid_and_takes_its_timeout() {
        let half = config().grid.half_side_m();
        assert!(check_drive_end(0.5, 2.0, half).is_ok());
        assert!(check_drive_end(0.5, 3.0, half).is_err());
        assert_eq!(timeout(None), Ok(None));
        assert_eq!(timeout(Some(1.5)), Ok(Some(1_500_000_000)));
        for refused in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(timeout(Some(refused)).is_err(), "{refused}");
        }
    }

    // A spin, a drive_on_heading and a back_up that leave out timeout_s run
    // with no bound, one that gives it runs within it, and one that gives the
    // placeholder 0 is refused with rejected, the message saying to leave it
    // out.
    #[test]
    fn a_move_leaves_out_timeout_s_for_no_bound() {
        let admission = admission(NO_CAUSE);
        let timeouts = |timeout_s: Option<f64>| {
            runtime().block_on(async {
                [
                    admission
                        .spin(&spin::GoalRequestData {
                            angle_rad: 1.0,
                            timeout_s,
                        })
                        .map(|(turn, _)| turn.timeout_ns),
                    admission
                        .drive_on_heading(&drive_on_heading::GoalRequestData {
                            distance_m: 0.5,
                            speed_m_s: 0.2,
                            timeout_s,
                        })
                        .map(|(drive, _)| drive.timeout_ns),
                    admission
                        .back_up(&back_up::GoalRequestData {
                            distance_m: 0.5,
                            speed_m_s: 0.2,
                            timeout_s,
                        })
                        .map(|(drive, _)| drive.timeout_ns),
                ]
            })
        };
        let zero = rejected("`timeout_s` must be above 0, got 0: leave it out for no bound");
        for (timeout_s, expected) in [
            (None, Ok(None)),
            (Some(1.5), Ok(Some(1_500_000_000))),
            (Some(0.0), Err(zero)),
        ] {
            for admitted in timeouts(timeout_s) {
                assert_eq!(admitted, expected, "{timeout_s:?}");
            }
        }
    }

    /// No cause: every check passes.
    const NO_CAUSE: Causes = Causes {
        no_read: false,
        commanded: false,
        rejected: false,
        map: false,
        silent_link: false,
        silent_sensor: false,
        no_write_access: false,
        parts_outside: false,
        hold: Hold::None,
    };

    #[test]
    fn a_request_refuses_a_read_from_before_the_odometry_restart() {
        let admission = admission(NO_CAUSE);
        let restarted = state(1, 10, 0.0, FollowState::Following);
        lock_ignoring_poison(&admission.shared.link).take(restarted, NOW_NS);
        let refusal = runtime()
            .block_on(async { admission.base_read(Sent::Request) })
            .expect_err("the read describes the base before the restart");
        assert_eq!(refusal.kind, FailureKind::ResourceUnavailable);
        assert!(refusal.message.contains("send the request again"));
    }

    const LEVEL: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

    /// A navigate_through_poses through `poses`, each a position and an
    /// orientation in the robot frame.
    fn through(poses: &[([f64; 3], [f64; 4])]) -> navigate_through_poses::GoalRequestData {
        navigate_through_poses::GoalRequestData {
            frame: None,
            timestamp: None,
            poses: poses
                .iter()
                .map(
                    |&(position, orientation)| navigate_through_poses::GoalPosesItem {
                        position,
                        orientation,
                    },
                )
                .collect(),
            position_tolerance_m: 0.1,
            orientation_tolerance_rad: 0.2,
            max_speed_m_s: None,
        }
    }

    /// A follow_path of `poses`, as [`through`] takes them.
    fn path(poses: &[([f64; 3], [f64; 4])]) -> follow_path::GoalRequestData {
        follow_path::GoalRequestData {
            frame: None,
            timestamp: None,
            poses: poses
                .iter()
                .map(|&(position, orientation)| follow_path::GoalPosesItem {
                    position,
                    orientation,
                })
                .collect(),
            position_tolerance_m: 0.1,
            orientation_tolerance_rad: 0.2,
            max_speed_m_s: None,
        }
    }

    /// A compute_path through `poses`, as [`through`] takes them, from `start`.
    fn request(
        poses: &[([f64; 3], [f64; 4])],
        start: Option<([f64; 3], [f64; 4])>,
    ) -> compute_path::GoalRequestData {
        compute_path::GoalRequestData {
            frame: None,
            timestamp: None,
            poses: poses
                .iter()
                .map(|&(position, orientation)| compute_path::GoalPosesItem {
                    position,
                    orientation,
                })
                .collect(),
            start: start.map(|(position, orientation)| compute_path::GoalStart {
                position,
                orientation,
            }),
        }
    }

    /// The kind's name and the message of `refusal`.
    fn refusal(refusal: TargetFailure) -> (navigate_to_pose::FailureKind, String) {
        refusal.for_member(navigate_to_pose::FailureKind::parse)
    }

    // A navigate_through_poses of one pose is admitted as the navigation to
    // that pose is, but for the name of its pose and its planning period.
    #[test]
    fn a_goal_of_one_pose_is_admitted_as_the_navigation_to_it() {
        let admission = admission(NO_CAUSE);
        let (to_pose, through_one) = runtime().block_on(async {
            (
                admission.navigation(&goal(None, None)).expect("admitted").0,
                admission
                    .through_poses(&through(&[([1.0, 0.0, 0.0], LEVEL)]))
                    .expect("admitted")
                    .0,
            )
        });
        assert_eq!(through_one.request.names, PoseNames::Poses);
        assert_eq!(
            through_one.request.replan_period_ns,
            admission.shared.config.through_poses.replan_period_ns
        );
        let renamed = NavigationGoal {
            request: NavigationRequest {
                names: to_pose.request.names,
                replan_period_ns: to_pose.request.replan_period_ns,
                ..through_one.request
            },
            ..through_one
        };
        assert_eq!(renamed, to_pose);
    }

    // Each check runs over the poses in their order before the next check
    // starts, so a refusal names the first pose that fails the earliest
    // check: a pose that is no pose before one off the floor, and one off the
    // floor before one outside the grid.
    #[test]
    fn a_refusal_names_the_first_pose_that_fails_the_earliest_check() {
        let admission = admission(NO_CAUSE);
        let near = ([1.0, 0.0, 0.0], LEVEL);
        let far = ([9.0, 0.0, 0.0], LEVEL);
        let raised = ([1.0, 0.0, 0.5], LEVEL);
        let no_pose = ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]);
        let message = |poses: &[([f64; 3], [f64; 4])]| {
            let refused = runtime()
                .block_on(async { admission.through_poses(&through(poses)) })
                .expect_err("a refusal");
            let (kind, message) = refusal(refused);
            assert_eq!(kind, navigate_to_pose::FailureKind::Rejected, "{message}");
            message
        };
        let parsed_first = message(&[far, raised, no_pose]);
        assert!(parsed_first.starts_with("poses[2]: "), "{parsed_first}");
        let floor_before_grid = message(&[far, near, raised]);
        assert!(
            floor_before_grid.starts_with("poses[2]'s position, placed in odom, lies 0.5 m above"),
            "{floor_before_grid}"
        );
        assert!(
            floor_before_grid.contains("send a pose in odom or the robot frame"),
            "{floor_before_grid}"
        );
        let outside = message(&[near, far]);
        assert!(
            outside.starts_with("poses[1], placed in odom at x ")
                && outside.ends_with("send a nearer pose"),
            "{outside}"
        );
    }

    // A goal or a request with no pose is refused with rejected, a request's
    // list of no pose before its start, which here is no pose either.
    #[test]
    fn a_list_of_no_pose_is_refused_rejected() {
        let admission = admission(NO_CAUSE);
        let no_rotation = ([0.5, 0.0, 0.0], [0.0; 4]);
        let refused = runtime().block_on(async {
            [
                admission.through_poses(&through(&[])).map(|_| ()),
                admission.follow_path(&path(&[])).map(|_| ()),
                admission.compute_path(&request(&[], None)).map(|_| ()),
                admission
                    .compute_path(&request(&[], Some(no_rotation)))
                    .map(|_| ()),
            ]
        });
        for admitted in refused {
            assert_eq!(
                refusal(admitted.expect_err("a refusal")),
                (
                    navigate_to_pose::FailureKind::Rejected,
                    "poses holds no pose: send at least one pose".to_string()
                )
            );
        }
    }

    // A follow_path is admitted with its poses as its path, placed in odom,
    // and the end its goal gives.
    #[test]
    fn a_follow_path_is_admitted_with_its_poses_as_its_path() {
        let admission = admission(NO_CAUSE);
        let poses = [([0.5, 0.0, 0.0], LEVEL), ([1.0, 0.0, 0.0], LEVEL)];
        let (goal, _) = runtime()
            .block_on(async { admission.follow_path(&path(&poses)) })
            .expect("admitted");
        assert_eq!(goal.frame, RunFrame::Odometry);
        let last = goal.path.poses()[1];
        let expected = [1.0 + 0.5_f64.cos(), 2.0 + 0.5_f64.sin()];
        assert!(
            (last.x() - expected[0]).abs() < 1e-9 && (last.y() - expected[1]).abs() < 1e-9,
            "the path's last pose 1 m ahead of the robot frame, in odom: {goal:?}"
        );
        assert_eq!(goal.path.poses().len(), 2);
        assert_eq!(goal.follow.position_tolerance_m.get(), 0.1);
    }

    // A compute_path names its start in a refusal, and takes it out of the
    // poses it plans through.
    #[test]
    fn a_compute_paths_start_is_named_and_kept_apart_from_its_poses() {
        let admission = admission(NO_CAUSE);
        let near = ([1.0, 0.0, 0.0], LEVEL);
        let compute =
            |start| runtime().block_on(async { admission.compute_path(&request(&[near], start)) });
        let no_pose = compute(Some(([0.0; 3], [0.0, 0.0, 0.0, 2.0]))).expect_err("a refusal");
        assert!(refusal(no_pose).1.starts_with("start: "));
        let far = compute(Some(([9.0, 0.0, 0.0], LEVEL))).expect_err("a refusal");
        let far = refusal(far).1;
        assert!(
            far.starts_with("start, placed in odom at x ") && far.ends_with("send a nearer start"),
            "{far}"
        );
        let with_start = compute(Some(([0.5, 0.0, 0.0], LEVEL))).expect("admitted");
        assert_eq!(with_start.goals.poses().len(), 1);
        let start = with_start.start.expect("the request's start");
        let expected = [1.0 + 0.5 * 0.5_f64.cos(), 2.0 + 0.5 * 0.5_f64.sin()];
        assert!(
            (start.x() - expected[0]).abs() < 1e-9 && (start.y() - expected[1]).abs() < 1e-9,
            "the start 0.5 m ahead of the robot frame, in odom: {start:?}"
        );
        let without = compute(None).expect("admitted");
        assert_eq!((without.start, without.goals.poses().len()), (None, 1));
    }

    // A hold that refuses a move does not refuse a compute_path, and a
    // silence of the base or of a sensor refuses both.
    #[test]
    fn a_compute_path_is_admitted_under_each_hold_that_refuses_a_move() {
        let near = [([1.0, 0.0, 0.0], LEVEL)];
        let kinds = |causes: Causes| {
            let admission = admission(causes);
            runtime().block_on(async {
                let moved = admission
                    .through_poses(&through(&near))
                    .err()
                    .map(|refused| refusal(refused).0);
                let computed = admission
                    .compute_path(&request(&near, None))
                    .err()
                    .map(|refused| refusal(refused).0);
                (moved, computed)
            })
        };
        use navigate_to_pose::FailureKind as K;
        let holds = [
            Causes {
                hold: Hold::BaseMode,
                ..NO_CAUSE
            },
            Causes {
                hold: Hold::Fleet,
                ..NO_CAUSE
            },
            Causes {
                hold: Hold::RobotStop,
                ..NO_CAUSE
            },
            Causes {
                parts_outside: true,
                ..NO_CAUSE
            },
        ];
        for hold in holds {
            assert_eq!(kinds(hold), (Some(K::PreconditionFailed), None), "{hold:?}");
        }
        let silences = [
            Causes {
                hold: Hold::BaseSilence,
                ..NO_CAUSE
            },
            Causes {
                silent_link: true,
                ..NO_CAUSE
            },
            Causes {
                silent_sensor: true,
                ..NO_CAUSE
            },
        ];
        for silence in silences {
            assert_eq!(
                kinds(silence),
                (Some(K::ResourceUnavailable), Some(K::ResourceUnavailable)),
                "{silence:?}"
            );
        }
    }

    // A refusal that says to send again names what its caller sent: a
    // compute_path's says the request, where a goal's says the goal.
    #[test]
    fn a_compute_paths_refusals_name_the_request() {
        let near = [([1.0, 0.0, 0.0], LEVEL)];
        let refused = |causes: Causes| {
            let admission = admission(causes);
            let refusal = runtime()
                .block_on(async { admission.compute_path(&request(&near, None)) })
                .expect_err("a refusal");
            refusal.for_member(navigate_to_pose::FailureKind::parse).1
        };
        let silence = refused(Causes {
            hold: Hold::BaseSilence,
            ..NO_CAUSE
        });
        assert!(
            silence.ends_with("send the request again more than 0.6 s after this refusal"),
            "{silence}"
        );
        let commanded = refused(Causes {
            commanded: true,
            ..NO_CAUSE
        });
        assert!(
            commanded.contains("a request of base_navigation needs a base that measures"),
            "{commanded}"
        );
        assert_eq!(
            set_initial_pose_waits(Sent::Request),
            "room_map's set_initial_pose waits for its scan: send the request again once it \
             answers"
        );
    }
}
