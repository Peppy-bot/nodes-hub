//! The node: its state, the followers of the arms' joint positions, of the lift's position
//! and of the depth frames, and the action and the services of motion_planning, the
//! planning scene's among them.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use camera_core::depth_camera::{
    self, DepthCameraError, DepthExtrinsics, DepthIntrinsics, HeaderMismatch, read_depth_camera,
};
use camera_core::encoding::DEPTH_ENCODING;
use chain_kinematics::nalgebra::{Isometry3, Point3};
use chain_kinematics::{BaseFrame, ChainFrame};
use collision_geometry::chain::BodyGeometry;
use control_core::fault::Fault;
use control_core::geometry::{Placed, Pose, Stamped, pose_arrays};
use control_core::latched_log::LatchedLog;
use control_core::node_clock::NodeClock;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{PlaceError, PlacedValue, RobotTree};
use control_core::sync::{take_newest, wait_for};
use control_core::{asking, receiving, serving};
use frame_tree::{FrameName, LookupTime, Stamp, Transform};
use motion_planning_core::{
    Arm, ArmGoal, Arms, AttachRequest, CartesianFailure, CartesianRequest, CheckFailure,
    CheckRequest, Collisions, Contact, DepthCamera, Goal, Holder, IkGoalSampler, ObjectRequest,
    PathCheck, PathFault, PathOrientation, PlanFailure, PlanRequest, PlanningScene, Reference,
    RobotLinks, RobotPart, Scene, SceneError, SelfModel, StartFault, cartesian_path, check_path,
    insert_cut_out, iteration_bound, plan_path, start_inside_limits,
};
use occupancy_map::{Bounds, DistanceField, MapError, Scan, VoxelMap};
use ompl_bridge::PLANNING_THREADS;
use peppygen::consumed_services::camera::depth_stream_info;
use peppygen::consumed_services::geometry::{get_depth_intrinsics, get_depth_to_color_extrinsics};
use peppygen::consumed_services::identity::{get_description, get_identity};
use peppygen::consumed_topics::camera::depth_stream;
use peppygen::consumed_topics::lift_state::lift_states;
use peppygen::consumed_topics::limb_state::limb_states;
use peppygen::consumed_topics::transforms::transforms;
// Named apart from the occupancy_map crate, which holds the map itself.
use peppygen::emitted_topics::motion_planning::occupancy_map as occupancy_map_topic;
use peppygen::exposed_actions::motion_planning::plan_cartesian_path;
use peppygen::exposed_actions::motion_planning::plan_joint_path::{
    self, FailureKind, GoalRequestData, PlanJointPathResultArmsItem,
    PlanJointPathResultArmsItemWaypointsItem,
};
use peppygen::exposed_services::motion_planning::{
    apply_attached_collision_object, apply_collision_objects, check_joint_path,
    clear_occupancy_map, describe_arms, get_planning_scene, set_allowed_collision,
};
use peppygen::{NodeRunner, Parameters, ProducerRef, Result};
use peppylib::TopicPublisher;
use robot_description::{ArmId, OnShape, PerArm, RobotDescription, on_shape};
use tokio::sync::watch;
use tokio::time::MissedTickBehavior;
use tracing::{error, info};

use crate::clock::node_clock;
use crate::config::Config;
use crate::fingers::{FingerFault, riders_of_the_arms, with_held_objects};
use crate::floor::Floor;
use crate::follow::follow_tree;
use crate::history::{ArmJoints, History, Lagging, Measured, Stream};
use crate::intake::robot_mask;
use crate::own_body::OwnBody;
use crate::request::{
    ArmGoals, ArmStarts, CartesianQuery, CheckQuery, PlanQuery, RequestError, listed,
    parse_cartesian, parse_check, parse_plan,
};
use crate::robot::{ArmModel, RobotModel, bases_at, model};
use crate::scene::{
    ObjectEntry, UnplacedObjects, attach_request, origin, place_objects, quoted, read_objects,
    scene_response,
};

/// Bounds every call to another node.
const SERVICE_TIMEOUT: Duration = Duration::from_secs(5);
/// How long the initializer may take to answer the robot's description, which carries
/// every collision mesh of the model.
const DESCRIPTION_TIMEOUT: Duration = Duration::from_secs(10);
/// How long after a check is asked a walk of a run or of an arc of its path may start: a
/// check with a walk left then fails with timeout, under the 15 s the robot's MCP endpoint
/// waits on check_joint_path. The map's copy, its distance field and the checks of the
/// waypoints before the walks run to their end.
const CHECK_TIME: Duration = Duration::from_secs(10);
/// How long the history keeps joint positions: longer than any camera's delay.
const HISTORY_SPAN: Duration = Duration::from_secs(2);
/// The pause before asking the camera again for its description.
const RETRY: Duration = Duration::from_secs(1);
/// The seed of every plan, joined by the map's stamp: the same request from the same
/// start on the same map gives the same path when no part of the plan ends at its
/// deadline. An `rrt_star` plan plans until its deadline, so its path depends on how far
/// it got by then.
const PLAN_SEED: u32 = 1;

/// Why a plan or a check is refused while the camera has given the map no frame; the
/// refusal names what the map waits on after it.
pub const NO_DEPTH_FRAME: &str = "the map has taken in no depth frame since the planner \
                                  started, the map was cleared or the odometry started over";
/// What the map waits on while no fault holds the camera's frames back.
const AWAITING_FRAME: &str = "no depth frame has reached the map yet";
/// Why a plan, a check or an attach is refused before the arms' joint positions are
/// measured.
const NO_JOINTS: &str = "no joint positions of the arms have been measured yet; ask again \
                         once limb_state publishes every arm's joints and every gripper's opening";
/// Why a plan, a check or an attach is refused on a robot whose arms ride a lift before the
/// lift's position is measured.
const NO_LIFT: &str = "no position of the lift that carries the arms has been measured yet; ask \
                       again once lift_state publishes lift_states";
/// What the node logs on a robot whose arms ride no lift and whose launcher binds lift_state.
const LIFT_UNUSED: &str = "lift_state is bound, and no arm of the robot rides a lift: the \
                           planner reads no lift_states";
/// What the node logs on a robot whose launcher linked no depth camera.
const NO_CAMERA: &str = "no depth camera is linked to the planner: plans and checks keep \
                         the clearance from the planning scene's objects and from the robot's \
                         own body alone";
/// What a refusal of a start where a pair of the robot's own bodies touches tells the
/// caller to do.
const OWN_BODY_WAY_OUT: &str = "move the arms to the home posture with move_to_home and \
                                plan from there";
/// What a refusal of a start where a body touches the map or an object, or stands inside
/// the clearance from it, tells the caller to do.
const CLEAR_OR_ALLOW_WAY_OUT: &str = "move the arms clear first, or allow the pair with \
                                      set_allowed_collision";

/// The links of the depth camera the map reads. The transforms link, bound to every
/// publisher of the robot's tree, is bound too.
struct CameraLinks {
    /// rgbd_camera: the depth frames and their stream's description.
    camera: ProducerRef,
    /// camera_geometry: the depth lens and the depth frame's offset.
    geometry: ProducerRef,
}

/// The depth camera's slots, as the launcher bound them.
enum CameraSlots {
    /// The camera's slots bound.
    Linked(CameraLinks),
    /// The camera and geometry slots vacant: the map stays empty.
    Vacant,
    /// Any other binding: the map waits on a camera it cannot read, for the reason
    /// given.
    Mixed(String),
}

/// The depth camera's slots, as the launcher bound them: camera and geometry decide
/// whether the map reads a camera, and a camera the map reads needs transforms bound too.
fn camera_slots(runner: &NodeRunner) -> CameraSlots {
    let slots = [
        ("camera", depth_stream_info::bound_producer(runner)),
        ("geometry", get_depth_intrinsics::bound_producer(runner)),
    ];
    let tree_bound = tree_bound(runner);
    let names = |bound: bool| -> Vec<&str> {
        slots
            .iter()
            .filter(|(_, producer)| producer.is_some() == bound)
            .map(|(name, _)| *name)
            .chain((tree_bound == bound).then_some("transforms"))
            .collect()
    };
    match (slots.map(|(_, producer)| producer), tree_bound) {
        ([Some(camera), Some(geometry)], true) => CameraSlots::Linked(CameraLinks {
            camera: camera.clone(),
            geometry: geometry.clone(),
        }),
        ([None, None], _) => CameraSlots::Vacant,
        _ => CameraSlots::Mixed(format!(
            "the launcher binds the planner's {} and leaves its {} vacant; bind camera, \
             geometry and transforms, or leave camera and geometry vacant",
            listed(&names(true), "and"),
            listed(&names(false), "and")
        )),
    }
}

/// Whether the launcher binds a publisher of the robot's tree to the transforms slot.
fn tree_bound(runner: &NodeRunner) -> bool {
    !transforms::bound_producers(runner).is_empty()
}

/// The lift_state slot, as the launcher bound it for the robot's model.
#[derive(Debug, Clone, PartialEq)]
enum LiftSlot {
    /// The arms ride no lift, and the slot is vacant: the node reads no lift_states.
    Unused,
    /// The arms ride no lift, and the slot is bound: the node reads no lift_states.
    Ignored,
    /// The arms ride a lift, and the slot is bound: the node follows lift_states.
    Followed,
    /// The arms ride a lift, and the slot is vacant: every plan, check and attach is
    /// refused for the reason given.
    Vacant(String),
}

/// Whether the launcher binds a producer of lift_states to the lift_state slot.
fn lift_bound(runner: &NodeRunner) -> bool {
    lift_states::bound_producer(runner).is_some()
}

/// The lift_state slot, bound or not, for a model whose arms ride the lift on `lift_joint`,
/// none where they ride no lift.
fn lift_slot(lift_joint: Option<&str>, bound: bool) -> LiftSlot {
    match (lift_joint, bound) {
        (None, false) => LiftSlot::Unused,
        (None, true) => LiftSlot::Ignored,
        (Some(_), true) => LiftSlot::Followed,
        (Some(joint), false) => LiftSlot::Vacant(format!(
            "the arms ride the lift on {joint}, and the launcher leaves the planner's \
             lift_state vacant; bind lift_state"
        )),
    }
}

/// The map in the map's frame over its bounds, the stamp of the last depth frame it took
/// in, what it waits on while it has none, the instant of the newest joint positions measured
/// when it was last cleared: a frame stamped at or before that instant marks nothing, and the
/// start of the odometry its voxels and the objects no link carries stand in on a robot with a
/// mobile base: a frame or an object placed in another start goes in nowhere
/// (`Map::stands_in`).
struct Map {
    voxels: VoxelMap,
    /// The region of the map's frame the voxels cover: on a robot with a mobile base, the
    /// window rolled toward where the robot frame stood at the last frame the map took in
    /// (`window`, `Map::roll_toward`).
    bounds: Bounds,
    stamp: Option<SystemTime>,
    waiting: Waiting,
    cleared_at: Option<SystemTime>,
    /// None on a fixed robot, and on a mobile base until the map takes a start: the first the
    /// odometry gives (`empty_on_a_new_start`), or the start of the first frame or object it
    /// compares (`Map::stands_in`).
    odometry_start: Option<SystemTime>,
}

/// The odometry a depth frame or an object is placed in, read before it is placed
/// (`Node::odometry_start`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum OdometryStart {
    /// A robot whose world stands in its robot frame's chain: no odometry moves it.
    Unmoved,
    /// A robot with a mobile base whose odometry the robot's tree holds no start of yet.
    Unstarted,
    /// A robot with a mobile base, its odometry since this start.
    Started(SystemTime),
}

/// What the map waits on while it holds no frame.
#[derive(Debug, PartialEq)]
enum Waiting {
    /// A frame, which the reason given may hold back for a while.
    Passing(String),
    /// A fault that ends the map's intake for good, for the reason given.
    Lasting(String),
}

impl Waiting {
    fn reason(&self) -> &str {
        match self {
            Self::Passing(reason) | Self::Lasting(reason) => reason,
        }
    }
}

impl Map {
    /// Notes that the map waits on `waiting` while it holds no frame; a lasting fault
    /// stays.
    fn wait_on(&mut self, waiting: Waiting) {
        if !matches!(self.waiting, Waiting::Lasting(_)) {
            self.waiting = waiting;
        }
    }

    /// Empties the map: it waits on its next frame, or on the fault that holds the camera's
    /// frames back while it held none, or on a lasting fault.
    fn empty(&mut self) {
        self.voxels.clear();
        if self.stamp.take().is_some() {
            self.wait_on(Waiting::Passing(AWAITING_FRAME.to_string()));
        }
    }

    /// Empties the map at the odometry's new start `start`, its voxels standing in odom as the
    /// start before placed them: it waits on its next frame, naming the start, unless a
    /// lasting fault holds it.
    fn start_over(&mut self, start: Stamp) {
        self.voxels.clear();
        self.stamp = None;
        self.wait_on(Waiting::Passing(format!(
            "the odometry started over at {start}, and no depth frame has reached the map since"
        )));
    }

    /// Whether a frame or an object placed in the odometry `start` stands in the start the
    /// map holds. On a robot with a mobile base, one read before the odometry's first start
    /// stands in none; while the map holds no start, it takes `start` as its own, so a later
    /// start other than `start` empties what it admits (`empty_on_a_new_start`).
    fn stands_in(&mut self, start: OdometryStart) -> bool {
        match start {
            OdometryStart::Unmoved => true,
            OdometryStart::Unstarted => false,
            OdometryStart::Started(start) => *self.odometry_start.get_or_insert(start) == start,
        }
    }

    /// Rolls the map toward a robot frame standing at `center` in odom, by whole voxels of
    /// `voxel` (`Bounds::rolled_toward`), keeping the voxels both regions hold, as
    /// base_navigator's grid rolls (`LiveGrid::roll_toward`); refused when the map cannot hold
    /// its new region.
    fn roll_toward(
        &mut self,
        center: [f64; 2],
        voxel: PositiveFinite,
    ) -> std::result::Result<(), MapError> {
        let bounds = self.bounds.rolled_toward(center, voxel);
        if bounds == self.bounds {
            return Ok(());
        }
        self.voxels = self.voxels.recentered(bounds)?;
        self.bounds = bounds;
        Ok(())
    }
}

/// The region of the map's frame the map holds at start, for `around`, the box of the
/// parameters in the robot frame: the box itself on a robot whose map stands in the robot frame;
/// on a robot with a mobile base the square along odom's axes about odom's origin, where the
/// robot frame stood at the odometry's start, over the box's heights (`Bounds::square_around`),
/// its half side the farthest horizontal corner of the box from the robot frame's origin and
/// one voxel of `voxel` more. The square keeps its size and rolls with the robot by whole voxels
/// (`Map::roll_toward`), as Nav2's rolling costmap does (Nav2 1.5.2, nav2_costmap_2d
/// layered_costmap.cpp:144-148, costmap_2d.cpp:353-361), its center within a voxel of the robot
/// frame along each axis, which the voxel more covers, so it holds the box about the robot frame
/// at every heading: a turn in place keeps the map.
fn window(floor: &Floor, around: &Bounds, voxel: PositiveFinite) -> Bounds {
    if *floor != Floor::Odometry {
        return *around;
    }
    let corner_reach = [around.min[0], around.max[0]]
        .into_iter()
        .flat_map(|x| [around.min[1], around.max[1]].map(|y| x.hypot(y)))
        .fold(0.0, f64::max);
    Bounds::square_around(
        [0.0, 0.0],
        corner_reach + voxel.get(),
        [around.min[2], around.max[2]],
    )
}

/// Why the map cannot roll over its window about a robot frame standing at `position` in odom:
/// past the voxel tree, the robot frame's distance from odom's origin and the voxel size that
/// bounds the tree named; else the map's refusal.
fn unrolled(error: MapError, position: [f64; 2]) -> String {
    match error {
        MapError::OutsideTree {
            voxel_m, reach_m, ..
        } => format!(
            "the robot frame stands {:.2} m from odom's origin, and the map's window about it \
             reaches past the {reach_m} m from that origin the voxel tree holds at voxel_size_m \
             {voxel_m}: give a larger voxel_size_m",
            position[0].hypot(position[1])
        ),
        error => error.to_string(),
    }
}

/// What the node holds.
struct Node<const N: usize, const D: usize, const K: usize> {
    config: Config,
    /// The robot frame, the URDF's root link: the frame of the plans and of the planning
    /// scene they meet, and of the robot cut out of each depth frame.
    frame: FrameName,
    /// Where the node holds the map and the objects no link carries.
    floor: Floor,
    /// The robot's tree, which places each goal, request and object at its timestamp and
    /// the camera at the stamp of each depth frame.
    tree: Arc<RobotTree>,
    /// Whether the launcher binds a publisher of the robot's tree to the transforms slot: with
    /// none, the tree holds no transform, and the robot frame is the root of its own chain.
    tree_bound: bool,
    /// The clock of the robot's tree, which times an answer whose robot frame holds at every
    /// time (`report_time`).
    clock: NodeClock,
    arms: PerArm<ArmModel<N>, K>,
    /// The robot's body around its arms, which the map cuts out of each frame where the lift
    /// held it then.
    body: BodyGeometry,
    /// The robot's own body, its grippers at the openings it was built with.
    own: OwnBody<N, K>,
    /// The lift_state slot as the launcher bound it for the robot's model.
    lift_slot: LiftSlot,
    /// The collision objects, the objects attached to the arms' grasp links, and the
    /// pairs allowed to touch, with where each object no link carries stands on the floor.
    scene: Mutex<HeldScene>,
    map: Mutex<Map>,
    /// The measured joint positions and gripper openings, and the lift's measured position
    /// on a robot whose arms ride a lift, which a depth frame waits on until they reach its
    /// stamp.
    history: watch::Sender<History<N, K>>,
    /// How many times the history has restarted on a clock that stepped back.
    restarts: AtomicU64,
    /// The starts of the odometry the robot's tree holds (`RobotTree::odometry_starts`).
    odometry_start: watch::Receiver<Option<SystemTime>>,
    /// Whether the launcher bound a slot of the depth camera.
    camera_linked: bool,
}

/// The planning scene as the node holds it: the scene, and where each object no link carries
/// stands on the floor, by its id: in odom on a robot with a mobile base, and in the root of
/// its frame's chain on a fixed robot, the frames that hold still across a move of the robot
/// (`Floor`). The scene holds each such object in the map's frame where the last `Placements`
/// moved it.
struct HeldScene {
    scene: PlanningScene,
    on_floor: BTreeMap<String, Stamped<Pose>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The robot frame placed in itself, the map's frame on a fixed robot: the identity, which
/// holds at every time.
fn robot_frame_in_itself() -> PlacedValue<Isometry3<f64>> {
    PlacedValue {
        value: Isometry3::identity(),
        time: None,
    }
}

/// `value` in `frame` at the latest time.
fn at_latest<T>(frame: &FrameName, value: T) -> Stamped<T> {
    Stamped::parse(frame.as_str(), None, value).expect("a frame name names a frame")
}

/// The pose in the robot frame of the grasp link `link` with the arms at `arms` on their
/// bases at `bases`.
///
/// # Panics
///
/// When `link` is no arm's grasp link: the scene attaches objects to grasp links alone.
fn grasp_pose<const N: usize, const K: usize>(
    models: &PerArm<ArmModel<N>, K>,
    bases: &PerArm<BaseFrame, K>,
    arms: &ArmJoints<N, K>,
    link: &str,
) -> Isometry3<f64> {
    let arm = models
        .iter()
        .find(|arm| arm.grasp_link == link)
        .expect("the scene attaches objects to grasp links alone");
    arm.geometry
        .chain()
        .root_ee_pose(&bases[arm.id], &arms[arm.id])
}

impl<const N: usize, const D: usize, const K: usize> Node<N, D, K> {
    /// The planning scene and the map, held together: every holder of both takes them
    /// here, the scene first.
    fn scene_and_map(&self) -> (MutexGuard<'_, HeldScene>, MutexGuard<'_, Map>) {
        let scene = lock(&self.scene);
        (scene, lock(&self.map))
    }

    /// Notes the passing fault the map waits on while it holds no frame.
    fn wait_on(&self, reason: impl Into<String>) {
        lock(&self.map).wait_on(Waiting::Passing(reason.into()));
    }

    /// Notes the lasting fault that ends the map's intake: the map waits on it for good.
    fn wait_on_lasting(&self, reason: impl Into<String>) {
        lock(&self.map).wait_on(Waiting::Lasting(reason.into()));
    }

    /// How long a lookup of the robot's tree waits for the tree to answer it: the lookup
    /// timeout with a publisher of the tree bound, and none with no publisher bound, since no
    /// message can then fill the tree, so a value in a frame other than the robot frame is
    /// refused with unknown_frame at once.
    fn lookup_timeout(&self) -> Duration {
        if self.tree_bound {
            self.config.lookup_timeout
        } else {
            Duration::ZERO
        }
    }

    /// `stamped` in `target` at the latest time, placed by the robot's tree at its timestamp
    /// within `lookup_timeout`, or the failure of the placement.
    fn place_in<T: Placed>(
        &self,
        stamped: &Stamped<T>,
        target: &FrameName,
    ) -> std::result::Result<T, PlaceError> {
        wait_for(self.tree.place(stamped, target, self.lookup_timeout())).map(|placed| placed.value)
    }

    /// `stamped` on the floor, placed by the robot's tree at its timestamp within
    /// `lookup_timeout` and stamped there at the latest time, or the failure of the
    /// placement: in odom on a robot with a mobile base, where the tree places its frame at its
    /// time, so a later start of map to odom leaves it where it stood on the floor; on a fixed
    /// robot in the root of its frame's chain. With no publisher of the tree bound, a value in
    /// the robot frame stands in the robot frame, the root of its own chain, at once, as a
    /// lookup of the robot frame in itself places it; a bound tree that holds no transform of
    /// the robot frame refuses it with unknown_frame.
    fn place_on_floor<T: Placed + Clone>(
        &self,
        stamped: &Stamped<T>,
    ) -> std::result::Result<Stamped<T>, PlaceError> {
        if self.floor != Floor::Odometry {
            if !self.tree_bound && *stamped.frame() == self.frame {
                return Ok(at_latest(&self.frame, stamped.value().clone()));
            }
            return wait_for(self.tree.place_in_root(stamped, self.lookup_timeout()));
        }
        let odom = self.map_frame();
        let found = wait_for(self.tree.lookup_within(
            &odom,
            stamped.frame(),
            stamped.time(),
            self.lookup_timeout(),
        ))?;
        Ok(at_latest(
            &odom,
            stamped.value().placed_by(&found.placement)?,
        ))
    }

    /// `stamped` in the robot frame at the latest time, placed by the robot's tree at its
    /// timestamp within `lookup_timeout`, or the failure of the placement: on a robot with a
    /// mobile base on the floor first (`place_on_floor`), so a goal stamped before map to odom
    /// starts over stands where it stood on the floor; on a fixed robot through the root of
    /// its frame's chain (`RobotTree::place`).
    fn place_in_robot<T: Placed + Clone>(
        &self,
        stamped: &Stamped<T>,
    ) -> std::result::Result<T, PlaceError> {
        match self.floor {
            Floor::Odometry => self.place_in(&self.place_on_floor(stamped)?, &self.frame),
            Floor::Robot | Floor::Vacant(_) => self.place_in(stamped, &self.frame),
        }
    }

    /// The frame the map holds its voxels in (`Floor::map_frame`).
    fn map_frame(&self) -> FrameName {
        self.floor.map_frame(&self.frame)
    }

    /// Where the robot frame stands in the map's frame at `at`, waiting up to `timeout` for
    /// the robot's tree to place it, with the time of its place in the tree's answer, or the
    /// failure of the placement: on a robot with a mobile base where the odometry places it
    /// (`RobotTree::robot_in_odom`), and the identity at every time otherwise, the map standing
    /// in the robot frame.
    async fn robot_in_map(
        &self,
        at: LookupTime,
        timeout: Duration,
    ) -> std::result::Result<PlacedValue<Isometry3<f64>>, PlaceError> {
        if self.floor != Floor::Odometry {
            return Ok(robot_frame_in_itself());
        }
        let placed = self.tree.robot_in_odom(at, timeout).await?;
        Ok(PlacedValue {
            value: Isometry3::from(placed.value),
            time: placed.time,
        })
    }

    /// `robot_in_map` at the latest time, waiting in place up to `lookup_timeout`: at once on
    /// a fixed robot, where no lookup waits.
    fn robot_in_map_now(&self) -> std::result::Result<PlacedValue<Isometry3<f64>>, PlaceError> {
        match self.floor {
            Floor::Odometry => {
                wait_for(self.robot_in_map(LookupTime::Latest, self.lookup_timeout()))
            }
            Floor::Robot | Floor::Vacant(_) => Ok(robot_frame_in_itself()),
        }
    }

    /// The odometry a depth frame or an object is placed in now: on a robot with a mobile base
    /// the newest start the robot's tree holds (`RobotTree::odometry_starts`), or none yet.
    fn odometry_start(&self) -> OdometryStart {
        match self.floor {
            Floor::Odometry => self
                .odometry_start
                .borrow()
                .map_or(OdometryStart::Unstarted, OdometryStart::Started),
            Floor::Robot | Floor::Vacant(_) => OdometryStart::Unmoved,
        }
    }

    /// `refusal` of a request whose `record` the tree could not place: with `transforms`
    /// vacant the tree holds no frame, so a lookup it fails is of a frame other than the robot
    /// frame, and the record is refused for that.
    fn refusal_of(&self, record: Record, refusal: PlacingRefusal) -> PlacingRefusal {
        if self.tree_bound {
            return refusal;
        }
        match refusal {
            PlacingRefusal::Unplaced(PlaceError::Lookup(_)) => PlacingRefusal::Vacant(record),
            PlacingRefusal::UnplacedObjects(objects)
                if matches!(*objects.error, PlaceError::Lookup(_)) =>
            {
                PlacingRefusal::Vacant(record)
            }
            refusal => refusal,
        }
    }

    /// The robot frame's origin at the latest time.
    fn robot_origin(&self) -> Stamped<Pose> {
        at_latest(&self.frame, origin())
    }

    /// The timestamp of a report in the robot frame at `time`, the time of the robot frame's
    /// place in an answer of the robot's tree: that time, or the time of the answer on the
    /// node's clock for a place that holds at every time, which holds then too.
    fn report_time(&self, time: Option<Stamp>) -> SystemTime {
        time.unwrap_or_else(|| Stamp::from_nanos(self.clock.now_ns()))
            .time()
    }

    /// The timestamp of a report in the robot frame as the planner holds it now: the time of
    /// the robot frame's newest place in the robot's tree (`report_time`).
    async fn robot_frame_timestamp(&self) -> SystemTime {
        let placed = self
            .tree
            .place(&self.robot_origin(), &self.frame, Duration::ZERO)
            .await
            .expect("a frame places in itself");
        self.report_time(placed.time)
    }

    /// The newest measurement; the stream that has measured nothing yet otherwise.
    fn latest(&self) -> std::result::Result<Measured<N, K>, Stream> {
        self.history.borrow().latest()
    }

    /// The robot's own body with the grippers at the openings of `measured` and the lift at
    /// its position, or as it was built when nothing is measured.
    fn own_at(&self, measured: Option<&Measured<N, K>>) -> OwnBody<N, K> {
        let mut own = self.own.clone();
        if let Some(measured) = measured {
            own.set_openings(&measured.openings);
            own.set_lift(measured.lift);
        }
        own
    }

    /// The refusal of a plan, a check or an attach while `unmeasured` has measured nothing:
    /// the arms' joints, or the lift's position, which a vacant lift_state never measures.
    fn unmeasured(&self, unmeasured: Stream) -> Refusal {
        Refusal::PreconditionFailed(match (unmeasured, &self.lift_slot) {
            (Stream::Limbs, _) => NO_JOINTS.to_string(),
            (Stream::Lift, LiftSlot::Vacant(reason)) => reason.clone(),
            (Stream::Lift, _) => NO_LIFT.to_string(),
        })
    }

    /// `latest`, or the refusal of a plan, a check or an attach while a stream it holds has
    /// measured nothing.
    fn measured(
        &self,
        latest: std::result::Result<Measured<N, K>, Stream>,
    ) -> std::result::Result<Measured<N, K>, Refusal> {
        latest.map_err(|unmeasured| self.unmeasured(unmeasured))
    }
}

/// Starts the node: its parameters parsed, then, once the robot's identity names its
/// model, its state, the followers and the servers, each on its own task. The
/// initializer that serves the identity may start after this node.
pub async fn setup(params: Parameters, runner: Arc<NodeRunner>, fault: Fault) -> Result<()> {
    let config = Config::parse(&params).map_err(|e| peppygen::Error::Node(e.into()))?;
    let token = runner.cancellation_token().clone();
    let serve = serve_once_identified(runner, config, fault.clone());
    tokio::spawn(
        fault.raise_on_panic("the start for the robot's model", serve, move || {
            token.cancel()
        }),
    );
    Ok(())
}

/// Holds the robot's tree, then asks the robot's identity until it names the model and
/// describes it, and starts the node for the shape of its arms. A tree the node cannot
/// follow, a description the planner cannot read or plan for, meshes it cannot write, or a
/// model that fails to start, raises `fault`.
async fn serve_once_identified(runner: Arc<NodeRunner>, config: Config, fault: Fault) {
    let followed = match robot_tree(&runner, &config, fault.clone()).await {
        Ok(on_its_clock) => on_its_clock,
        Err(e) => {
            return fault.raise(format!("the robot's tree: {e}"), || {
                runner.cancellation_token().cancel()
            });
        }
    };
    let Some(served) = identify(&runner).await else {
        return;
    };
    let Identified {
        model_id,
        description,
        meshes,
    } = match read(served) {
        Ok(identified) => identified,
        Err(e) => return fault.raise(e, || runner.cancellation_token().cancel()),
    };
    let meshes_dir = match meshes.path().to_str() {
        Some(dir) => dir,
        None => {
            return fault.raise(
                "the robot's meshes are written to a directory whose path is not UTF-8",
                || runner.cancellation_token().cancel(),
            );
        }
    };
    let serve = Serve {
        runner: runner.clone(),
        config,
        fault: fault.clone(),
        followed,
        model_id: model_id.clone(),
        description: &description,
        meshes_dir,
    };
    if let Err(e) = on_shape(&description, serve) {
        fault.raise(format!("the motion planner for {model_id}: {e}"), || {
            runner.cancellation_token().cancel()
        });
    }
}

/// The node's serving of the robot of model `model_id`, whose description is
/// `description`, its collision meshes read from `meshes_dir`, at the shape of its arms.
struct Serve<'d> {
    runner: Arc<NodeRunner>,
    config: Config,
    fault: Fault,
    followed: Followed,
    model_id: String,
    description: &'d RobotDescription,
    meshes_dir: &'d str,
}

impl OnShape for Serve<'_> {
    type Output = ();

    fn on_shape<const N: usize, const D: usize, const K: usize>(self) {
        let model = model::<N, D, K>(self.description, self.meshes_dir);
        let slots = camera_slots(&self.runner);
        let linked = !matches!(slots, CameraSlots::Vacant);
        let started = model.map_err(|e| e.to_string()).and_then(|model| {
            start(
                self.config,
                self.followed,
                &self.model_id,
                model,
                linked,
                tree_bound(&self.runner),
                lift_bound(&self.runner),
            )
            .map_err(|e| e.to_string())
        });
        serve_robot(self.runner, self.fault, self.model_id, started, slots);
    }
}

/// Serves the node `started` for the robot of model `model_id`, with its followers and
/// servers, the camera's map as the launcher bound its `slots`, and the lift's position as
/// it bound the lift_state slot. A model that failed to build, or to start, raises `fault`.
fn serve_robot<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    fault: Fault,
    model_id: String,
    started: std::result::Result<Node<N, D, K>, String>,
    slots: CameraSlots,
) {
    let node = match started {
        Ok(node) => Arc::new(node),
        Err(e) => {
            return fault.raise(format!("the motion planner for {model_id}: {e}"), || {
                runner.cancellation_token().cancel()
            });
        }
    };
    tokio::spawn(follow_limb_states(runner.clone(), node.clone()));
    match &node.floor {
        Floor::Odometry => {
            tokio::spawn(follow_odometry(node.clone()));
        }
        Floor::Vacant(reason) => error!("transforms: {reason}"),
        Floor::Robot => {}
    }
    match &node.lift_slot {
        LiftSlot::Followed => {
            tokio::spawn(follow_lift_states(runner.clone(), node.clone()));
        }
        LiftSlot::Vacant(reason) => error!("lift: {reason}"),
        LiftSlot::Ignored => info!("{LIFT_UNUSED}"),
        LiftSlot::Unused => {}
    }
    match slots {
        CameraSlots::Linked(links) => {
            tokio::spawn(follow_depth(runner.clone(), node.clone(), links));
        }
        CameraSlots::Vacant => info!("{NO_CAMERA}"),
        CameraSlots::Mixed(reason) => {
            error!("depth camera: {reason}");
            node.wait_on_lasting(reason);
        }
    }
    tokio::spawn(serve_descriptions(runner.clone(), node.clone()));
    tokio::spawn(serve_clear(runner.clone(), node.clone()));
    tokio::spawn(serve_objects(runner.clone(), node.clone()));
    tokio::spawn(serve_attachments(runner.clone(), node.clone()));
    tokio::spawn(serve_allowed_pairs(runner.clone(), node.clone()));
    tokio::spawn(serve_scene(runner.clone(), node.clone()));
    tokio::spawn(publish_map(runner.clone(), node.clone()));
    tokio::spawn(serve_checks(runner.clone(), node.clone()));
    tokio::spawn(serve_cartesian_paths(runner.clone(), node.clone()));
    tokio::spawn(serve_plans(runner, node));
}

/// The robot as its identity gives it: the id of its model, its description, and the
/// collision meshes the description's URDF names, written to a directory of their own.
struct Identified {
    model_id: String,
    description: RobotDescription,
    meshes: tempfile::TempDir,
}

/// What the robot's identity answers: the id of its model and the description it serves.
struct Served {
    model_id: String,
    description: get_description::ResponseData,
}

/// What the robot's identity answers, or none once the node is cancelled: each ask waits
/// up to `SERVICE_TIMEOUT` for the model's name and `DESCRIPTION_TIMEOUT` for its
/// description, and the loop asks until the initializer answers.
async fn identify(runner: &Arc<NodeRunner>) -> Option<Served> {
    let asker = runner.clone();
    asking::ask(
        "robot_identity",
        runner.cancellation_token().cancelled(),
        async move || ask_identity(&asker).await,
    )
    .await
}

/// One ask of the robot's identity for its model's name and description.
async fn ask_identity(runner: &NodeRunner) -> std::result::Result<Served, String> {
    let model_id = get_identity::poll(
        runner,
        get_identity::bound_producer(runner),
        SERVICE_TIMEOUT,
    )
    .await
    .map_err(|e| format!("get_identity: {e}"))?
    .data
    .model;
    let description = get_description::poll(
        runner,
        get_description::bound_producer(runner),
        DESCRIPTION_TIMEOUT,
    )
    .await
    .map_err(|e| format!("get_description: {e}"))?
    .data;
    Ok(Served {
        model_id,
        description,
    })
}

/// The robot as its identity describes it: the description `served` read, and the
/// collision meshes its URDF names written to a directory of their own. Refused naming
/// the model when the description does not read or the meshes cannot be written.
fn read(served: Served) -> std::result::Result<Identified, String> {
    let Served {
        model_id,
        description: served,
    } = served;
    let description = RobotDescription::parse(&served.urdf, &served.srdf)
        .map_err(|e| format!("the description of {model_id}: {e}"))?;
    let meshes = tempfile::tempdir().map_err(|e| format!("a directory for the meshes: {e}"))?;
    robot_description::write_meshes(
        meshes.path(),
        served
            .meshes
            .iter()
            .map(|mesh| (mesh.name.as_str(), mesh.data.as_slice())),
    )
    .map_err(|e| format!("the meshes of {model_id}: {e}"))?;
    Ok(Identified {
        model_id,
        description,
        meshes,
    })
}

/// The node at start: the model of the robot of model `model_id`, the robot's tree, its
/// clock and the odometry's starts, `followed`, filled by a publisher of the tree when
/// `tree_bound`, its floor (`Floor::of`), an empty scene of the robot's links, an empty map in
/// the map's frame over the box of the parameters, which reads a camera when `camera_linked`,
/// and an empty history, which holds the lift's position on a robot whose arms ride a lift,
/// followed from lift_state when `lift_bound`.
fn start<const N: usize, const D: usize, const K: usize>(
    config: Config,
    followed: Followed,
    model_id: &str,
    model: RobotModel<N, D, K>,
    camera_linked: bool,
    tree_bound: bool,
    lift_bound: bool,
) -> std::result::Result<Node<N, D, K>, Box<dyn std::error::Error + Send + Sync>> {
    let RobotModel {
        frame,
        arms,
        body,
        own,
        lift_joint,
    } = model;
    let Followed {
        tree,
        clock,
        odometry_start,
    } = followed;
    let floor = Floor::of(&frame, tree_bound);
    let lift_slot = lift_slot(lift_joint.as_deref(), lift_bound);
    let links = RobotLinks::new(
        arms.iter()
            .flat_map(|arm| arm.link_names.iter().cloned())
            .chain(body.link_names().map(str::to_string)),
        arms.iter().map(|arm| arm.grasp_link.to_string()),
    );
    let map_frame = floor.map_frame(&frame);
    let bounds = window(&floor, &config.bounds, config.voxel_size);
    let voxels = VoxelMap::new(map_frame.clone(), config.voxel_size, bounds)?;
    info!(
        "motion planner: {}, {} m voxels in {}, clearance {} m, {} attempts",
        model_id,
        config.voxel_size.get(),
        map_frame,
        config.min_clearance_m,
        config.planning_attempts
    );
    let history = History::new(HISTORY_SPAN, lift_joint.is_some());
    Ok(Node {
        config,
        frame,
        floor,
        tree,
        tree_bound,
        clock,
        arms,
        body,
        own,
        lift_slot,
        scene: Mutex::new(HeldScene {
            scene: PlanningScene::new(links),
            on_floor: BTreeMap::new(),
        }),
        map: Mutex::new(Map {
            voxels,
            bounds,
            stamp: None,
            waiting: Waiting::Passing(AWAITING_FRAME.to_string()),
            cleared_at: None,
            odometry_start: None,
        }),
        history: watch::Sender::new(history),
        restarts: AtomicU64::new(0),
        odometry_start,
        camera_linked,
    })
}

/// Records each limb_states message; a run of messages that lack an arm's joints logs
/// once.
async fn follow_limb_states<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    let mut subscription = match limb_states::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("limb_states subscribe: {e}"),
    };
    let malformed = LatchedLog::warn("limb_states");
    receiving::receive(
        "limb_states",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(_producer, message)| {
            record(&node, &message, &malformed);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Records one limb_states message in the history, at its stamp: each arm's joint
/// positions and each gripper's opening.
fn record<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    message: &limb_states::Message,
    malformed: &LatchedLog,
) {
    let limbs = arms_of(&node.arms, message).zip(openings_of(&node.arms, message));
    match limbs {
        Some((arms, openings)) => {
            push_limbs(node, message.timestamp, &arms, &openings);
            malformed.success();
        }
        None => malformed.failure(format!(
            "a message holds no {N} finite joint positions for each arm, or no opening for each \
             gripper"
        )),
    }
}

/// Records each lift_states message; a run of messages whose position is not finite logs
/// once.
async fn follow_lift_states<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    let mut subscription = match lift_states::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("lift_states subscribe: {e}"),
    };
    let malformed = LatchedLog::warn("lift_states");
    receiving::receive(
        "lift_states",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(_producer, message)| {
            record_lift(&node, &message, &malformed);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Records one lift_states message in the history, at its stamp: the lift's position.
fn record_lift<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    message: &lift_states::Message,
    malformed: &LatchedLog,
) {
    if !message.joint_position.is_finite() {
        return malformed.failure(format!(
            "a message holds the lift's position {}, which is not finite",
            message.joint_position
        ));
    }
    push_lift(node, message.timestamp, message.joint_position);
    malformed.success();
}

/// Records each arm's joints, `arms`, and each gripper's opening, `openings`, in the
/// history at `at` (`push_stamped`).
fn push_limbs<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    at: SystemTime,
    arms: &ArmJoints<N, K>,
    openings: &PerArm<f64, K>,
) {
    push_stamped(node, Stream::Limbs, at, |history| {
        history.push_limbs(at, arms, openings)
    });
}

/// Records the lift's position, `position`, in the history at `at` (`push_stamped`).
fn push_lift<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    at: SystemTime,
    position: f64,
) {
    push_stamped(node, Stream::Lift, at, |history| {
        history.push_lift(at, position)
    });
}

/// Records a measurement of `stream` in the history at `at` by `push`. A stamp before the
/// stream's newest restarts its history on a clock that stepped back, and clears the map at
/// that stamp; the frames that wait for measurements on the clock before it are dropped
/// (`WaitingFrames`).
fn push_stamped<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    stream: Stream,
    at: SystemTime,
    push: impl FnOnce(&mut History<N, K>),
) {
    let stepped_back = node
        .history
        .borrow()
        .newest_of(stream)
        .is_some_and(|newest| at < newest);
    if stepped_back {
        node.restarts.fetch_add(1, Ordering::SeqCst);
    }
    node.history.send_modify(push);
    if stepped_back {
        clear(node);
        info!(
            "{} stepped back to {at:?}: the joint history restarts and the map is cleared",
            stream.topic()
        );
    }
}

/// Each arm of `models`' joint positions in a limb_states message, each finite.
fn arms_of<const N: usize, const K: usize>(
    models: &PerArm<ArmModel<N>, K>,
    message: &limb_states::Message,
) -> Option<ArmJoints<N, K>> {
    let mut offset = 0;
    let mut found: PerArm<Option<[f64; N]>, K> = PerArm::from_fn(|_| None);
    for (name, &count) in message.arm_names.iter().zip(&message.joints_per_arm) {
        let count = count as usize;
        let values = message.joint_positions.get(offset..offset + count)?;
        offset += count;
        if let Some(arm) = PerArm::<(), K>::ids().find(|arm| models[*arm].name == *name) {
            found[arm] = <[f64; N]>::try_from(values)
                .ok()
                .filter(|q| q.iter().all(|v| v.is_finite()));
        }
    }
    found.transpose()
}

/// Each gripper of `models`' opening in a limb_states message.
fn openings_of<const N: usize, const K: usize>(
    models: &PerArm<ArmModel<N>, K>,
    message: &limb_states::Message,
) -> Option<PerArm<f64, K>> {
    let mut found: PerArm<Option<f64>, K> = PerArm::from_fn(|_| None);
    for (name, &opening) in message.gripper_names.iter().zip(&message.gripper_openings) {
        if let Some(arm) = PerArm::<(), K>::ids().find(|arm| models[*arm].gripper_name == *name) {
            found[arm] = Some(opening);
        }
    }
    found.transpose()
}

/// The depth camera as the map reads it, as its geometry and its stream describe it.
struct DepthStream {
    /// The camera's geometry: its frame, its color optical frame, which each depth frame
    /// names, the depth optical frame in it, the lens, the depth model and the alignment
    /// each depth frame carries.
    geometry: depth_camera::DepthCamera,
    /// Meters per depth count.
    depth_unit: f32,
}

impl DepthStream {
    /// The depth stream of the camera whose color optical frame stands at `color_in_map`
    /// in the map's frame.
    fn depth_at(&self, color_in_map: &Transform) -> DepthCamera {
        DepthCamera::new(
            color_in_map,
            &self.geometry.depth_in_color,
            self.geometry.lens,
            self.geometry.depth_model,
            self.depth_unit,
        )
    }

    /// Admits a depth frame of `header`, whose alignment and frame are those the geometry
    /// describes; refused naming both values otherwise.
    fn admits(
        &self,
        header: &depth_stream::MessageHeader,
    ) -> std::result::Result<(), HeaderMismatch> {
        self.geometry
            .admits_frame(&header.align_mode, &header.frame)
    }
}

/// The depth camera's description, asked for until the camera describes itself; `None` once
/// the node's shutdown ends the asking. The map waits on each failed ask meanwhile.
async fn discover_camera<const N: usize, const D: usize, const K: usize>(
    runner: &Arc<NodeRunner>,
    node: &Node<N, D, K>,
    links: &CameraLinks,
) -> Option<DepthStream> {
    let token = runner.cancellation_token().clone();
    let passing = LatchedLog::warn("depth camera");
    loop {
        match describe_camera(runner, links).await {
            Ok(camera) => {
                passing.success();
                node.wait_on(AWAITING_FRAME);
                return Some(camera);
            }
            Err(reason) => {
                node.wait_on(format!("the depth camera: {reason}; asking again"));
                passing.failure(reason);
            }
        }
        tokio::select! {
            _ = token.cancelled() => return None,
            _ = tokio::time::sleep(RETRY) => {}
        }
    }
}

/// The depth stream of the camera that geometry and camera describe.
async fn describe_camera(
    runner: &Arc<NodeRunner>,
    links: &CameraLinks,
) -> std::result::Result<DepthStream, String> {
    let intrinsics = get_depth_intrinsics::poll(runner, &links.geometry, SERVICE_TIMEOUT)
        .await
        .map_err(|e| format!("get_depth_intrinsics: {e}"))?
        .data;
    let extrinsics = get_depth_to_color_extrinsics::poll(runner, &links.geometry, SERVICE_TIMEOUT)
        .await
        .map_err(|e| format!("get_depth_to_color_extrinsics: {e}"))?
        .data;
    let geometry = parse_depth_camera(&intrinsics, &extrinsics).map_err(|e| e.to_string())?;
    let info = depth_stream_info::poll(runner, &links.camera, SERVICE_TIMEOUT)
        .await
        .map_err(|e| format!("depth_stream_info: {e}"))?
        .data;
    info!(
        "depth camera in {}: depth {}x{}, align_mode {:?}",
        geometry.frame,
        geometry.lens.width(),
        geometry.lens.height(),
        geometry.align_mode
    );
    Ok(DepthStream {
        geometry,
        depth_unit: info.depth_unit,
    })
}

/// The depth camera `intrinsics` and `extrinsics` describe, read by camera_core.
fn parse_depth_camera(
    intrinsics: &get_depth_intrinsics::ResponseData,
    extrinsics: &get_depth_to_color_extrinsics::ResponseData,
) -> std::result::Result<depth_camera::DepthCamera, DepthCameraError> {
    let depth_to_color = &extrinsics.depth_to_color;
    read_depth_camera(
        &DepthIntrinsics {
            width: intrinsics.width,
            height: intrinsics.height,
            fx: intrinsics.fx,
            fy: intrinsics.fy,
            cx: intrinsics.cx,
            cy: intrinsics.cy,
            distortion_model: &intrinsics.distortion_model,
            distortion: &intrinsics.distortion,
            depth_model: &intrinsics.depth_model,
            align_mode: &intrinsics.align_mode,
        },
        &DepthExtrinsics {
            frame: &depth_to_color.frame,
            position: depth_to_color.position,
            orientation: depth_to_color.orientation,
            align_mode: &extrinsics.align_mode,
        },
    )
}

/// The newest depth frame that has arrived, as the intake takes it.
type Newest = Option<Arc<depth_stream::Message>>;

/// Receives the depth camera's frames, each in place of the one before it, and takes the
/// newest into the map whenever the intake is free, each placed by the robot's tree at its
/// stamp by the frame its header names.
async fn follow_depth<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
    links: CameraLinks,
) {
    let token = runner.cancellation_token().clone();
    let mut subscription = match depth_stream::subscribe(&runner).await {
        Ok(subscription) => subscription,
        Err(e) => return error!("depth_stream subscribe: {e}"),
    };
    let (newest, frames) = watch::channel::<Newest>(None);
    tokio::spawn(take_frames(runner.clone(), node, links, frames));
    receiving::receive(
        "depth_stream",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(_producer, frame)| {
            newest.send_replace(Some(Arc::new(frame)));
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// The robot's tree, its clock, and the starts of the odometry its messages carry, as the
/// node follows them from the transforms link.
struct Followed {
    tree: Arc<RobotTree>,
    clock: NodeClock,
    odometry_start: watch::Receiver<Option<SystemTime>>,
}

/// The robot's tree on the planner's clock, its cache window `config`'s, filled by the
/// followers of the transforms link when the launcher binds a publisher to it, and empty
/// otherwise, with that clock and the starts of the odometry it holds
/// (`RobotTree::odometry_starts`). The end of a simulation clock's ticks raises `fault`.
async fn robot_tree(runner: &Arc<NodeRunner>, config: &Config, fault: Fault) -> Result<Followed> {
    let clock = node_clock(runner, fault).await?;
    let tree = RobotTree::new(config.cache_window, clock.clone())
        .map_err(|e| peppygen::Error::Node(e.into()))?;
    let tree = Arc::new(tree);
    let odometry_start = tree.odometry_starts();
    if tree_bound(runner) {
        follow_tree(runner, tree.clone()).await?;
    }
    Ok(Followed {
        tree,
        clock,
        odometry_start,
    })
}

/// Empties the map each time the odometry starts over, on a robot with a mobile base, from
/// its first start on (`empty_on_a_new_start`), until the followers of the transforms link
/// end.
async fn follow_odometry<const N: usize, const D: usize, const K: usize>(node: Arc<Node<N, D, K>>) {
    let mut starts = node.odometry_start.clone();
    loop {
        let start = *starts.borrow_and_update();
        tokio::task::block_in_place(|| empty_on_a_new_start(&node, start));
        if starts.changed().await.is_err() {
            return;
        }
    }
}

/// Takes `start`, the newest start of the odometry, into `node`: a start that reaches a map
/// holding none empties nothing, and a start other than the one the map's voxels stand in
/// empties the map, as `clear_occupancy_map` does, the map then waiting on its next frame
/// naming the start (`Map::start_over`), and drops the objects no link carries, as a remove of
/// each does, since odom then stands elsewhere on the floor; the objects attached to a link
/// stay. The node logs it once at info, naming the start as the robot's tree names a time and
/// the dropped objects to apply again, and, on a robot whose camera the map reads, that the
/// next depth frame fills the map again from the new start.
fn empty_on_a_new_start<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    start: Option<SystemTime>,
) {
    let Some(start) = start else {
        return;
    };
    let named = Stamp::from_time(start).expect("a start the robot's tree holds fits a stamp");
    let (dropped, fills_again) = {
        let (mut held, mut map) = node.scene_and_map();
        let Some(before) = map.odometry_start.replace(start) else {
            return;
        };
        if before == start {
            return;
        }
        map.start_over(named);
        let fills_again = node.camera_linked && !matches!(map.waiting, Waiting::Lasting(_));
        let ids: Vec<String> = held.on_floor.keys().cloned().collect();
        let removes: Vec<ObjectRequest> = ids
            .iter()
            .map(|id| ObjectRequest::Remove { id: id.clone() })
            .collect();
        held.scene
            .apply_collision_objects(&removes, &mut map.voxels)
            .expect("the scene holds each object the node holds on the floor");
        held.on_floor.clear();
        (ids, fills_again)
    };
    let refill = if fills_again {
        ", and the next depth frame fills it again"
    } else {
        ""
    };
    let objects = match dropped.as_slice() {
        [] => String::new(),
        ids => format!(
            "; the planning scene drops the objects no link carries, {}: apply them again with \
             apply_collision_objects",
            quoted(ids)
        ),
    };
    info!("the odometry started over at {named}: the occupancy map is emptied{refill}{objects}");
}

/// A depth frame placed in the map's frame at its stamp: where the robot's tree places the
/// camera's color optical frame and the robot frame there then, and the start of the odometry
/// the node had noted before it asked the tree (`Node::odometry_start`).
struct PlacedFrame {
    color_in_map: Transform,
    robot_in_map: Isometry3<f64>,
    stamp: Stamp,
    odometry_start: OdometryStart,
}

/// How a depth frame's wait for the robot's tree ends.
enum Placing {
    /// The tree places the frame in the map's frame at its stamp.
    Placed(PlacedFrame),
    /// A newer frame arrived while the frame waited, and takes its place.
    Replaced,
    /// The tree cannot place the camera at the frame's stamp once the wait ran out.
    Failed(String),
}

/// Where the robot's tree of `node` places the frame that `frame`'s header names, and the
/// robot frame, in the map's frame at its stamp, waiting up to the lookup timeout on the
/// planner's clock, as tf2's message filter holds a message until the tree covers its time,
/// and as MoveIt's point cloud updater places a cloud in its map frame at the cloud's stamp
/// (moveit2 2.15.2, pointcloud_octomap_updater.cpp:250-265); a frame newer than those
/// `arrivals` has seen ends the wait. A frame the tree does not place is skipped, the reason
/// naming the lookup's failure kind.
async fn place_camera<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    frame: &depth_stream::Message,
    arrivals: &mut watch::Receiver<Newest>,
) -> Placing {
    let stamp = match Stamp::from_time(frame.header.timestamp) {
        Ok(stamp) => stamp,
        Err(e) => return Placing::Failed(format!("its stamp: {e}")),
    };
    let camera = match FrameName::parse(&frame.header.frame) {
        Ok(camera) => camera,
        Err(e) => return Placing::Failed(format!("its header's frame: {e}")),
    };
    let odometry_start = node.odometry_start();
    let (at, wait) = (LookupTime::At(stamp), node.config.lookup_timeout);
    let lookups = async {
        let found = node
            .tree
            .lookup_within(&node.map_frame(), &camera, at, wait)
            .await?;
        let robot = node.robot_in_map(at, wait).await?;
        Ok::<_, PlaceError>((found, robot.value))
    };
    let found = tokio::select! {
        biased;
        found = lookups => found,
        () = newer_frame(arrivals) => return Placing::Replaced,
    };
    let placed = found
        .map_err(|e| format!("{}: {e}", e.failure_kind()))
        .and_then(|(found, robot_in_map)| {
            Transform::new(found.placement.position(), found.placement.orientation())
                .map(|color_in_map| (color_in_map, robot_in_map))
                .map_err(|e| e.to_string())
        });
    match placed {
        Ok((color_in_map, robot_in_map)) => Placing::Placed(PlacedFrame {
            color_in_map,
            robot_in_map,
            stamp,
            odometry_start,
        }),
        Err(reason) => Placing::Failed(format!(
            "the robot's tree places no frame {camera} in {} at its stamp: {reason}",
            node.map_frame()
        )),
    }
}

/// Resolves once a frame arrives that `arrivals` has not seen; never once the follower of
/// the frames has ended.
async fn newer_frame(arrivals: &mut watch::Receiver<Newest>) {
    if arrivals.changed().await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Takes the frames of `frames` into the map, one at a time, once the camera has
/// described itself: of the frames that wait for the joint positions at their stamps,
/// the newest whose joint positions are measured (`WaitingFrames`), once the robot's tree
/// places the frame its header names at its stamp (`place_camera`). A frame whose
/// alignment or frame the description does not describe asks the camera again.
async fn take_frames<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
    links: CameraLinks,
    frames: watch::Receiver<Newest>,
) {
    let token = runner.cancellation_token().clone();
    let Some(camera) = discover_camera(&runner, &node, &links).await else {
        return;
    };
    let mut intake = Intake::new(node.clone(), camera);
    let mut waiting = WaitingFrames::new(node.clone(), frames);
    loop {
        let next = tokio::select! {
            _ = token.cancelled() => None,
            frame = waiting.next() => frame,
        };
        let Some(frame) = next else {
            return;
        };
        if let Err(mismatch) = intake.camera.admits(&frame.header) {
            intake.skip(format!("{mismatch}; asking the camera again"));
            tokio::select! {
                _ = token.cancelled() => return,
                _ = tokio::time::sleep(RETRY) => {}
            }
            let Some(camera) = discover_camera(&runner, &node, &links).await else {
                return;
            };
            intake.camera = camera;
            continue;
        }
        if intake.took_recently(frame.header.timestamp) {
            continue;
        }
        let mut arrivals = waiting.frames.clone();
        let placing = tokio::select! {
            _ = token.cancelled() => return,
            placing = place_camera(&node, &frame, &mut arrivals) => placing,
        };
        match placing {
            Placing::Placed(placed) => {
                tokio::task::block_in_place(|| intake.take(&frame, &placed));
            }
            Placing::Replaced => {}
            Placing::Failed(reason) => intake.skip(reason),
        }
    }
}

/// The depth frames that wait for the joint positions of `node` at their stamps: the
/// oldest frame that has arrived since the intake last took one, and the newest that
/// arrived after it. A frame between the two is never taken.
struct WaitingFrames<const N: usize, const D: usize, const K: usize> {
    node: Arc<Node<N, D, K>>,
    frames: watch::Receiver<Newest>,
    history: watch::Receiver<History<N, K>>,
    /// The history's restarts the waiting frames were stamped after.
    restarts: u64,
    oldest: Option<Arc<depth_stream::Message>>,
    newest: Option<Arc<depth_stream::Message>>,
}

impl<const N: usize, const D: usize, const K: usize> WaitingFrames<N, D, K> {
    fn new(node: Arc<Node<N, D, K>>, frames: watch::Receiver<Newest>) -> Self {
        Self {
            history: node.history.subscribe(),
            restarts: node.restarts.load(Ordering::SeqCst),
            node,
            frames,
            oldest: None,
            newest: None,
        }
    }

    /// The newest waiting frame whose stamp the newest joint positions have reached, once
    /// one has: so a frame comes while the joint positions lag the camera by more than a
    /// frame interval. The joint positions reach a stamp once every stream of the history
    /// does, the lift's among them on a robot whose arms ride one. Meanwhile the map waits on
    /// the oldest waiting frame. A restart of the history drops the frames that wait. `None`
    /// once the follower of the frames or the history has ended.
    async fn next(&mut self) -> Option<Arc<depth_stream::Message>> {
        loop {
            self.drop_on_restart();
            self.note_arrived()?;
            let lagging = self.history.borrow_and_update().lagging();
            if let Some(frame) = self.take_measured(lagging.newest) {
                self.note_handed_off(lagging);
                return Some(frame);
            }
            self.note_waiting(lagging);
            let arrived = tokio::select! {
                frame = next_frame(&mut self.frames) => Some(frame?),
                changed = self.history.changed() => {
                    changed.ok()?;
                    None
                }
            };
            if let Some(frame) = arrived {
                self.arrive(frame);
            }
        }
    }

    /// Notes the frame that has arrived since the last one noted, if one has; `None` once
    /// the follower of the frames has ended.
    fn note_arrived(&mut self) -> Option<()> {
        if self.frames.has_changed().is_err() {
            return None;
        }
        let (newest, arrived) = take_newest(&mut self.frames);
        if arrived && let Some(frame) = newest {
            self.arrive(frame);
        }
        Some(())
    }

    /// Drops the waiting frames when the history has restarted since they arrived: they
    /// are stamped on the clock before the restart.
    fn drop_on_restart(&mut self) {
        let restarts = self.node.restarts.load(Ordering::SeqCst);
        if restarts != self.restarts {
            self.restarts = restarts;
            self.newest = None;
            if self.oldest.take().is_some() {
                self.node.wait_on(AWAITING_FRAME);
            }
        }
    }

    /// Notes on the map what it waits on once a frame is handed to the intake: the frame
    /// that still waits, or else the next frame. The intake notes a frame it skips.
    fn note_handed_off(&self, lagging: Lagging) {
        match self.oldest {
            Some(_) => self.note_waiting(lagging),
            None => self.node.wait_on(AWAITING_FRAME),
        }
    }

    /// Notes on the map that the oldest waiting frame, if one waits, waits for the joint
    /// positions at its stamp, and how far the newest message of the `lagging` stream lags
    /// it.
    fn note_waiting(&self, lagging: Lagging) {
        let Some(oldest) = &self.oldest else {
            return;
        };
        let topic = lagging.stream.topic();
        let lag = match lagging.newest {
            Some(newest) => format!(
                "{:?} after the newest {topic} message",
                oldest
                    .header
                    .timestamp
                    .duration_since(newest)
                    .unwrap_or(Duration::ZERO)
            ),
            None => format!("and no {topic} message has arrived"),
        };
        self.node.wait_on(format!(
            "a depth frame waits for the joint positions at its stamp, {lag}"
        ));
    }

    /// Notes `frame`'s arrival: the oldest waiting frame when none waits, else the newest.
    fn arrive(&mut self, frame: Arc<depth_stream::Message>) {
        if self.oldest.is_none() {
            self.oldest = Some(frame);
        } else {
            self.newest = Some(frame);
        }
    }

    /// The newest waiting frame stamped at or before `measured_at`: the newest frame,
    /// the oldest then dropped, or else the oldest, the newest then the oldest.
    fn take_measured(
        &mut self,
        measured_at: Option<SystemTime>,
    ) -> Option<Arc<depth_stream::Message>> {
        let measured_at = measured_at?;
        let measured = |frame: &Arc<depth_stream::Message>| frame.header.timestamp <= measured_at;
        if self.newest.as_ref().is_some_and(measured) {
            self.oldest = None;
            return self.newest.take();
        }
        if self.oldest.as_ref().is_some_and(measured) {
            return std::mem::replace(&mut self.oldest, self.newest.take());
        }
        None
    }
}

/// The newest frame of `frames` once a frame arrives after the last one taken from it;
/// a frame the next replaces before the intake takes it is never taken. `None` once the
/// follower of the frames has ended.
async fn next_frame(frames: &mut watch::Receiver<Newest>) -> Option<Arc<depth_stream::Message>> {
    loop {
        frames.changed().await.ok()?;
        if let Some(frame) = frames.borrow_and_update().clone() {
            return Some(frame);
        }
    }
}

/// The map's intake of the depth camera's frames.
struct Intake<const N: usize, const D: usize, const K: usize> {
    node: Arc<Node<N, D, K>>,
    camera: DepthStream,
    /// The robot's own body, whose grippers the intake puts at each frame's openings.
    own: OwnBody<N, K>,
    /// The stamp of the last frame the map took in.
    taken: Option<SystemTime>,
    /// The frames the map skips.
    skipped: LatchedLog,
}

impl<const N: usize, const D: usize, const K: usize> Intake<N, D, K> {
    fn new(node: Arc<Node<N, D, K>>, camera: DepthStream) -> Self {
        Self {
            own: node.own.clone(),
            node,
            camera,
            taken: None,
            skipped: LatchedLog::warn("depth frame intake"),
        }
    }

    /// Whether a frame stamped `at` comes within a frame interval after the last one the
    /// map took in.
    fn took_recently(&self, at: SystemTime) -> bool {
        self.taken.is_some_and(|t| {
            at.duration_since(t)
                .is_ok_and(|d| d < self.node.config.frame_interval)
        })
    }

    /// Takes `frame`, `placed` in the map's frame at its stamp, into the map, on a robot with a
    /// mobile base the map rolled toward where the robot frame stood then (`Map::roll_toward`),
    /// with
    /// the robot cut out where it stood then, the lift where it stood then, its grippers at
    /// their openings then and the objects attached to its grasp links held there, and the
    /// planning scene's other objects where the robot's tree places them in the map's frame
    /// then (`placements`), unless the camera took it at or before the newest joint positions
    /// measured when the map was last cleared, or the odometry started over since the frame
    /// was placed (`Map::stands_in`), whenever it arrives. A frame of another encoding than
    /// `DEPTH_ENCODING`, whose objects the tree cannot place, or whose window the map cannot
    /// hold (`unrolled`), is skipped. The caller leaves out a frame the intake
    /// `took_recently`.
    fn take(&mut self, frame: &depth_stream::Message, placed: &PlacedFrame) {
        let node = &self.node;
        if frame.encoding != DEPTH_ENCODING {
            return self.skip(format!(
                "it is encoded {:?}; the map reads {DEPTH_ENCODING:?} depth frames",
                frame.encoding
            ));
        }
        let at = frame.header.timestamp;
        let Some(measured) = node.history.borrow().at(at) else {
            return self.skip("no joint positions were measured at its stamp");
        };
        let depth = self.camera.depth_at(&placed.color_in_map);
        let points = match depth.points(&frame.data) {
            Ok(points) => points,
            Err(e) => return self.skip(e.to_string()),
        };
        self.own.set_openings(&measured.openings);
        self.own.set_lift(measured.lift);
        let fingers = match riders_of_the_arms(&self.own, &node.arms) {
            Ok(fingers) => fingers,
            Err(e) => return self.skip(format!("the robot's fingers: {e}")),
        };
        let objects = match placements(node, LookupTime::At(placed.stamp)) {
            Ok(objects) => objects,
            Err(e) => {
                return self.skip(format!(
                    "the robot's tree places no object of the planning scene in {} at its stamp: \
                     {}: {e}",
                    node.map_frame(),
                    e.error.failure_kind()
                ));
            }
        };
        let (mut held, mut map) = node.scene_and_map();
        if map.cleared_at.is_some_and(|cleared| at <= cleared)
            || !map.stands_in(placed.odometry_start)
        {
            return;
        }
        let robot = placed.robot_in_map.translation.vector;
        let position = [robot.x, robot.y];
        if node.floor == Floor::Odometry
            && let Err(e) = map.roll_toward(position, node.config.voxel_size)
        {
            drop((held, map));
            return self.skip(format!(
                "the map's window about the robot at its stamp: {}",
                unrolled(e, position)
            ));
        }
        objects.move_into(&mut held);
        let scene = &held.scene;
        let bases = bases_at(&node.arms, measured.lift);
        let carried = fingers
            .map(|arm, fingers| with_held_objects(fingers, &node.arms[arm], &bases[arm], scene));
        let robot = robot_mask(
            &node.arms,
            &node.body,
            &measured,
            &carried,
            scene,
            node.config.padding,
        );
        let root = Transform::try_from(&placed.robot_in_map)
            .expect("the tree places the robot frame at finite numbers");
        insert_cut_out(
            &mut map.voxels,
            &Scan {
                frame: &node.map_frame(),
                sensor: depth.sensor,
                points: &points,
                max_range_m: node.config.max_range_m,
            },
            &robot,
            root,
        )
        .expect("the map and every scan stand in the map's frame");
        map.stamp = Some(at);
        self.taken = Some(at);
        self.skipped.success();
    }

    /// Skips a frame for `reason`, which the map waits on while it holds no frame.
    fn skip(&self, reason: impl Into<String>) {
        let reason = format!("a depth frame was skipped: {}", reason.into());
        self.node.wait_on(reason.clone());
        self.skipped.failure(reason);
    }
}

/// Why a request is refused, or ends with no answer: it does not parse or the planning
/// scene refuses it, the planner cannot plan or check yet, a check runs past
/// `CHECK_TIME`, or a finger of the robot's own body does not fit its arm, which the robot's
/// model refuses at start.
#[derive(Debug, PartialEq)]
enum Refusal {
    Rejected(String),
    PreconditionFailed(String),
    TimedOut(String),
    AttemptFailed(String),
}

impl From<SceneError> for Refusal {
    /// The scene refuses a request with rejected. An attach or a detach whose grasp link
    /// stands where no measurement places it yet is refused as a plan or a check is before
    /// that measurement (`apply_attachment`).
    fn from(error: SceneError) -> Self {
        Self::Rejected(error.to_string())
    }
}

/// Gives the failure of each member `$member`, the plan's goal and each service, for a
/// refusal: the kind of the same name.
macro_rules! member_failures {
    ($($member:ident),+) => {$(
        impl From<Refusal> for $member::Failure {
            fn from(refusal: Refusal) -> Self {
                use $member::{Failure, FailureKind};
                match refusal {
                    Refusal::Rejected(message) => Failure::new(FailureKind::Rejected, message),
                    Refusal::PreconditionFailed(message) => {
                        Failure::new(FailureKind::PreconditionFailed, message)
                    }
                    Refusal::TimedOut(message) => Failure::new(FailureKind::Timeout, message),
                    Refusal::AttemptFailed(message) => {
                        Failure::new(FailureKind::AttemptFailed, message)
                    }
                }
            }
        }
    )+};
}

member_failures!(
    plan_joint_path,
    plan_cartesian_path,
    check_joint_path,
    apply_collision_objects,
    apply_attached_collision_object,
    set_allowed_collision,
    get_planning_scene
);

/// Why a request whose records the planner places by its tree is refused: as any request,
/// with the failure kind of a placement the tree could not make, of a record of the request
/// or of objects of the planning scene or the request, named by their ids, or, with
/// `transforms` vacant, for a record of the request in a frame other than the robot frame.
#[derive(Debug)]
enum PlacingRefusal {
    Refused(Refusal),
    Unplaced(PlaceError),
    UnplacedObjects(UnplacedObjects),
    Vacant(Record),
}

/// What a request places by the tree: a goal of plan_joint_path or plan_cartesian_path, or an
/// object of apply_collision_objects.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Record {
    Goal,
    Object,
}

impl Record {
    /// The message of the refusal of this record in a frame other than the robot frame with
    /// `transforms` vacant, refused with unknown_frame.
    fn vacant_message(self) -> String {
        let record = match self {
            Record::Goal => "goal",
            Record::Object => "object",
        };
        format!(
            "transforms is vacant: give the {record} in the robot frame or leave frame out, or \
             bind transforms"
        )
    }
}

impl From<Refusal> for PlacingRefusal {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

impl From<UnplacedObjects> for PlacingRefusal {
    fn from(unplaced: UnplacedObjects) -> Self {
        Self::UnplacedObjects(unplaced)
    }
}

impl From<RequestError> for PlacingRefusal {
    fn from(error: RequestError) -> Self {
        match error {
            RequestError::Rejected(message) => Self::Refused(Refusal::Rejected(message)),
            RequestError::Unplaced(error) => Self::Unplaced(error),
        }
    }
}

/// Gives the failure of each member `$member` that places the records of its requests, for
/// a refusal: a refusal of any request as `member_failures` gives it, a record, or objects
/// of the scene or the request, the tree cannot place with the failure kind of their placement
/// (`PlaceError::failure_kind`): the lookup's, as transform_lookup names it, or rejected for a
/// value the tree places past the finite numbers, and a record with `transforms` vacant with
/// unknown_frame. The message of objects names them and the cause.
macro_rules! placing_failures {
    ($($member:ident),+) => {$(
        impl From<PlacingRefusal> for $member::Failure {
            fn from(refusal: PlacingRefusal) -> Self {
                use $member::{Failure, FailureKind};
                let unplaced = |error: &PlaceError, message: String| {
                    let kind = FailureKind::parse(error.failure_kind()).expect(
                        "a member that places its records names each failure kind of a \
                         placement",
                    );
                    Failure::new(kind, message)
                };
                match refusal {
                    PlacingRefusal::Refused(refusal) => Failure::from(refusal),
                    PlacingRefusal::Unplaced(error) => unplaced(&error, error.to_string()),
                    PlacingRefusal::UnplacedObjects(objects) => unplaced(
                        &objects.error,
                        format!("the robot's tree cannot place {objects}"),
                    ),
                    PlacingRefusal::Vacant(record) => {
                        Failure::new(FailureKind::UnknownFrame, record.vacant_message())
                    }
                }
            }
        }
    )+};
}

placing_failures!(
    plan_joint_path,
    plan_cartesian_path,
    check_joint_path,
    apply_collision_objects,
    apply_attached_collision_object,
    get_planning_scene
);

/// Refuses `map` while a linked camera has given it no frame, naming what it waits on.
fn framed<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    map: &Map,
) -> std::result::Result<(), Refusal> {
    if node.camera_linked && map.stamp.is_none() {
        return Err(Refusal::PreconditionFailed(format!(
            "{NO_DEPTH_FRAME}: {}",
            map.waiting.reason()
        )));
    }
    Ok(())
}

/// The arms a plan or a check moves: one arm, or every arm of the robot, which a state of it
/// holds in the order of the robot's model.
#[derive(Clone, Copy)]
enum Group<const K: usize> {
    One(ArmId),
    Every,
}

impl<const K: usize> Group<K> {
    /// The group of the arms of `moving`, each once: every arm of the robot, in the order of
    /// its model, when more than one moves.
    ///
    /// # Panics
    ///
    /// When `moving` holds no arm.
    fn of(moving: &[ArmId]) -> Self {
        match moving {
            [] => panic!("a plan or a check moves an arm"),
            [arm] => Self::One(*arm),
            _ => Self::Every,
        }
    }

    /// Its arms, in the order a state holds their joints.
    fn arms(self) -> Vec<ArmId> {
        match self {
            Self::One(arm) => vec![arm],
            Self::Every => PerArm::<(), K>::ids().collect(),
        }
    }

    /// The state of its arms, `G` joints in all, each at the joints `at` gives it.
    fn state<const N: usize, const G: usize>(self, at: impl Fn(ArmId) -> [f64; N]) -> [f64; G] {
        let parts: Vec<[f64; N]> = self.arms().into_iter().map(at).collect();
        Arms::<N, G>::join(&parts)
    }
}

/// What a plan or a check runs on, taken at once: the planning scene in the robot frame and
/// the map as they stand, where the robot frame stands in the map's frame, and the stamp of the
/// map's newest frame, the arms' last measured joint positions, each arm's base where the
/// lift's last measured position holds it, and the robot's own body with the grippers at their
/// measured openings and the lift there. The plan holds the lift where it stands, as MoveIt
/// holds every joint a plan does not name at the planning scene's state.
struct Snapshot<const N: usize, const D: usize, const K: usize> {
    scene: PlanningScene,
    voxels: VoxelMap,
    robot_in_map: Isometry3<f64>,
    stamp: Option<SystemTime>,
    measured: ArmJoints<N, K>,
    bases: PerArm<BaseFrame, K>,
    own: OwnBody<N, K>,
}

impl<const N: usize, const D: usize, const K: usize> Snapshot<N, D, K> {
    /// The snapshot of `node`'s planning scene and map now, the world held on the floor placed
    /// in the robot frame at the latest time (`world_in_robot`), with the arms where `latest`
    /// measured them, on their bases where the lift it measured holds them, and `own` at its
    /// openings and that lift; refused while a linked camera has given the map no frame,
    /// before the arms' joint positions are measured, on a robot whose arms ride a lift before
    /// the lift's position is measured, on a robot with a mobile base whose transforms are
    /// vacant (`Floor::Vacant`), and with the placement's failure kind, naming the objects,
    /// when the robot's tree cannot place one or the robot frame.
    fn of(
        node: &Node<N, D, K>,
        latest: std::result::Result<Measured<N, K>, Stream>,
        own: OwnBody<N, K>,
    ) -> std::result::Result<Self, PlacingRefusal> {
        if let Floor::Vacant(reason) = &node.floor {
            return Err(Refusal::PreconditionFailed(reason.clone()).into());
        }
        let world = world_in_robot(node)?;
        let (scene, voxels, stamp) = {
            let (mut held, map) = node.scene_and_map();
            framed(node, &map)?;
            world.objects.move_into(&mut held);
            (
                world.scene_in_robot(&held.scene),
                map.voxels.clone(),
                map.stamp,
            )
        };
        let measured = node.measured(latest)?;
        Ok(Self {
            scene,
            voxels,
            robot_in_map: world.robot.value,
            stamp,
            measured: measured.arms,
            bases: bases_at(&node.arms, measured.lift),
            own,
        })
    }

    /// Runs `run` on the arms of `group`, `G` joints in all, as a plan or a check moves
    /// them: each arm's fingers carried by its hand at the gripper's opening and the objects
    /// attached to its grasp link carried with them, the robot's own body checked by
    /// `self_model`, the scene's other objects where they stand or where an arm the plan
    /// does not move holds them, and the pieces of the robot it does not move, which a
    /// carried object keeps clear of, each arm at its joints of `standing`. A finger that
    /// does not fit its arm, which the robot's model refuses at start, runs nothing.
    fn run<const G: usize, T>(
        &self,
        node: &Node<N, D, K>,
        group: Group<K>,
        standing: &ArmJoints<N, K>,
        self_model: &dyn SelfModel<G>,
        run: impl FnOnce(&Arms<N, G>, &Scene) -> T,
    ) -> std::result::Result<T, FingerFault> {
        let models: Vec<&ArmModel<N>> = group
            .arms()
            .into_iter()
            .map(|arm| &node.arms[arm])
            .collect();
        let field = DistanceField::of(&self.voxels);
        let carried = models
            .iter()
            .map(|model| {
                let fingers = self.own.fingers(model.id, &model.geometry)?;
                Ok(with_held_objects(
                    fingers,
                    model,
                    &self.bases[model.id],
                    &self.scene,
                ))
            })
            .collect::<std::result::Result<Vec<_>, FingerFault>>()?;
        let arms = models
            .iter()
            .zip(&carried)
            .map(|(model, riders)| {
                Arm::new(&model.name, &model.geometry, &self.bases[model.id]).riding(riders)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let arms = Arms::new(arms, Some(self_model));
        let grasp_links: Vec<&str> = models
            .iter()
            .map(|model| model.grasp_link.as_str())
            .collect();
        let objects = self.scene.for_arms(&grasp_links, |link| {
            grasp_pose(&node.arms, &self.bases, standing, link)
        });
        let mut placed = self.own.clone();
        let parts = unmoved_parts(&mut placed, standing, &models);
        let stamp_ns = self
            .stamp
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64);
        let scene = Scene {
            map: &self.voxels,
            field: &field,
            robot_in_map: self.robot_in_map,
            stamp: stamp_ns,
            objects: objects.objects(&parts),
        };
        Ok(run(&arms, &scene))
    }

    /// Where each arm stands for a request whose arms start at `starts`: an arm's start,
    /// or where it was measured.
    fn standing(&self, starts: &ArmStarts<N, K>) -> ArmJoints<N, K> {
        standing_at(&self.measured, starts)
    }
}

/// Where the robot's tree places the objects no link carries of a planning scene in the map's
/// frame at one time (`placements`).
struct Placements {
    /// Each object's place on the floor when the tree was asked, and its place in the map's
    /// frame, by its id.
    by_id: BTreeMap<String, (Stamped<Pose>, Isometry3<f64>)>,
    /// The time of the map frame's place in each answer of the tree, none for a place that
    /// holds at every time.
    times: Vec<Option<Stamp>>,
}

impl Placements {
    /// Moves each object of `held` to its place in the map's frame, but one whose place on
    /// the floor an apply changed since the tree was asked, which keeps the place that apply
    /// gave it.
    fn move_into(&self, held: &mut HeldScene) {
        let HeldScene { scene, on_floor } = held;
        scene.move_objects(|id, pose| match (self.by_id.get(id), on_floor.get(id)) {
            (Some((asked, to)), Some(standing)) if asked == standing => *to,
            _ => *pose,
        });
    }
}

/// The places in the map's frame at `at` of the objects no link carries of `node`'s planning
/// scene, from where each stands on the floor, in a frame that holds still: the objects of one
/// frame by one answer of the robot's tree at `at`, so a message of the tree between two
/// lookups splits no frame's objects; or the failure of a placement, naming the objects of its
/// frame. On a robot with a mobile base every object stands in odom, the map's frame, where
/// the tree places it at every time.
fn placements<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    at: LookupTime,
) -> std::result::Result<Placements, UnplacedObjects> {
    let on_floor = lock(&node.scene).on_floor.clone();
    let by_frame = on_floor.iter().fold(
        BTreeMap::<&FrameName, Vec<(&String, &Stamped<Pose>)>>::new(),
        |mut by_frame, (id, standing)| {
            by_frame
                .entry(standing.frame())
                .or_default()
                .push((id, standing));
            by_frame
        },
    );
    let place = |frame: &FrameName, poses: &Vec<Pose>| {
        let found =
            wait_for(
                node.tree
                    .lookup_within(&node.map_frame(), frame, at, node.lookup_timeout()),
            )?;
        Ok::<_, PlaceError>((poses.placed_by(&found.placement)?, found.time))
    };
    let answers = by_frame
        .into_iter()
        .map(|(frame, held)| {
            let poses: Vec<Pose> = held.iter().map(|(_, standing)| *standing.value()).collect();
            let (in_map, time) = place(frame, &poses).map_err(|error| UnplacedObjects {
                ids: held.iter().map(|(id, _)| id.to_string()).collect(),
                error: Box::new(error),
            })?;
            Ok((held.into_iter().zip(in_map).collect::<Vec<_>>(), time))
        })
        .collect::<std::result::Result<Vec<_>, UnplacedObjects>>()?;
    let times = answers.iter().map(|(_, time)| *time).collect();
    let by_id = (answers.into_iter())
        .flat_map(|(placed, _)| placed)
        .map(|((id, standing), in_map)| (id.clone(), (standing.clone(), Isometry3::from(in_map))))
        .collect();
    Ok(Placements { by_id, times })
}

/// The world a plan, a check and get_planning_scene meet, placed in the robot frame at the
/// latest time: the objects no link carries in the map's frame (`placements`), and where the
/// robot frame stands there (`Node::robot_in_map`), as MoveIt places its planning scene's
/// world, held in its planning frame, against the robot's state at the latest time (moveit2
/// 2.15.2, current_state_monitor.cpp:431-440).
struct WorldInRobot {
    objects: Placements,
    robot: PlacedValue<Isometry3<f64>>,
}

impl WorldInRobot {
    /// A copy of `scene`, which holds its objects no link carries in the map's frame, with
    /// those objects placed in the robot frame.
    fn scene_in_robot(&self, scene: &PlanningScene) -> PlanningScene {
        let map_in_robot = self.robot.value.inverse();
        let mut in_robot = scene.clone();
        in_robot.move_objects(|_, pose| map_in_robot * pose);
        in_robot
    }

    /// The times of the robot frame's place in the answers of the tree that placed the world,
    /// none for a place that holds at every time.
    fn times(&self) -> impl Iterator<Item = Option<Stamp>> + '_ {
        self.objects.times.iter().copied().chain([self.robot.time])
    }
}

/// The world of `node` placed in the robot frame at the latest time (`WorldInRobot`), or the
/// failure of a placement: one of objects, naming them, or of the robot frame in the map's.
fn world_in_robot<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
) -> std::result::Result<WorldInRobot, PlacingRefusal> {
    let objects = placements(node, LookupTime::Latest)?;
    let robot = node.robot_in_map_now().map_err(PlacingRefusal::Unplaced)?;
    Ok(WorldInRobot { objects, robot })
}

/// Where each arm stands for a request: at its start in `starts`, or where `measured` has
/// it.
fn standing_at<const N: usize, const K: usize>(
    measured: &ArmJoints<N, K>,
    starts: &ArmStarts<N, K>,
) -> ArmJoints<N, K> {
    measured.map(|arm, at| starts[arm].unwrap_or(at))
}

/// The pieces of the robot, its own body `own` with the arms at `standing`, that a plan of
/// the arms of `moving` does not move: each other arm's with its fingers, and the body's,
/// each by the name of its link.
fn unmoved_parts<'m, const N: usize, const K: usize>(
    own: &'m mut OwnBody<N, K>,
    standing: &ArmJoints<N, K>,
    moving: &[&ArmModel<N>],
) -> Vec<RobotPart<'m>> {
    own.standing_pieces(standing)
        .into_iter()
        .filter(|(link, _)| {
            !moving
                .iter()
                .any(|arm| arm.link_names.iter().any(|own| own == link))
        })
        .map(|(link, piece)| RobotPart { link, piece })
        .collect()
}

/// A start tolerance for each joint of a state of `G` joints.
fn start_tolerance<const G: usize>(config: &Config) -> [f64; G] {
    [config.start_tolerance.get(); G]
}

/// The check on `snapshot` of the path of the arms of `group`, `G` joints in all, each from
/// its joints of `standing` through its waypoints of `paths`, against `self_model`, ending by
/// `deadline`.
fn check_group<const N: usize, const D: usize, const K: usize, const G: usize>(
    node: &Node<N, D, K>,
    snapshot: &Snapshot<N, D, K>,
    group: Group<K>,
    standing: &ArmJoints<N, K>,
    self_model: &dyn SelfModel<G>,
    paths: &ArmPaths<N, K>,
    deadline: Instant,
) -> std::result::Result<std::result::Result<PathCheck, CheckFailure>, FingerFault> {
    let path_of = |arm: ArmId| {
        paths[arm]
            .as_ref()
            .expect("an arm the check moves is named")
    };
    let start = group.state::<N, G>(|arm| standing[arm]);
    let count = path_of(group.arms()[0]).len();
    let waypoints: Vec<[f64; G]> = (0..count)
        .map(|k| group.state::<N, G>(|arm| path_of(arm)[k]))
        .collect();
    snapshot.run(node, group, standing, self_model, |arms, scene| {
        check_path(
            arms,
            scene,
            &CheckRequest {
                start,
                start_tolerance: start_tolerance(&node.config),
                waypoints: &waypoints,
                min_clearance_m: node.config.min_clearance_m,
                deadline,
            },
        )
    })
}

async fn serve_descriptions<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("describe_arms", token.cancelled(), || {
        describe_arms::handle_requests(&runner, |_request| Ok(description(&node)))
    })
    .await;
}

/// Each arm's joints, limits and links, and the body's links.
fn description<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
) -> describe_arms::Response {
    let arms = node
        .arms
        .iter()
        .map(|arm| {
            let limits = arm.geometry.chain().limits();
            describe_arms::ResponseArmsItem {
                name: arm.name.to_string(),
                gripper_name: arm.gripper_name.to_string(),
                joint_names: arm.joint_names.clone(),
                joint_lower_limits: limits.iter().map(|l| l.lo).collect(),
                joint_upper_limits: limits.iter().map(|l| l.hi).collect(),
                link_names: arm.link_names.clone(),
                grasp_link: arm.grasp_link.to_string(),
                approach_axis: arm.approach_axis.to_string(),
                closing_axis: arm.closing_axis.to_string(),
                gripper_links: arm.gripper_links.clone(),
            }
        })
        .collect();
    describe_arms::Response::new(arms, node.body.link_names().map(str::to_string).collect())
}

/// Serves clear_occupancy_map.
async fn serve_clear<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("clear_occupancy_map", token.cancelled(), || {
        clear_occupancy_map::handle_requests(&runner, |_request| {
            clear(&node);
            info!("occupancy map cleared");
            Ok(())
        })
    })
    .await;
}

/// Empties the map: it waits on its next frame, or on the fault that holds the camera's
/// frames back while it held none, or on a lasting fault, and takes no frame the camera
/// took at or before the newest joint positions measured now.
fn clear<const N: usize, const D: usize, const K: usize>(node: &Node<N, D, K>) {
    let cleared_at = node.history.borrow().latest_at();
    let mut map = lock(&node.map);
    map.empty();
    map.cleared_at = cleared_at;
}

/// Serves apply_collision_objects: a call blocks its handler's thread in place while the
/// robot's tree places its objects and while it waits on the scene and the map, which a
/// frame's intake holds, and clears the map, and the runtime moves its other tasks off that
/// thread.
async fn serve_objects<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("apply_collision_objects", token.cancelled(), || {
        apply_collision_objects::handle_requests(&runner, |request| {
            apply_objects(&node, &request.data).map_err(apply_collision_objects::Failure::from)
        })
    })
    .await;
}

/// Applies apply_collision_objects' `request`: each object placed by the robot's tree on the
/// floor at its timestamp (`Node::place_on_floor`), where the node holds it, as MoveIt holds a
/// collision object in its planning frame, and from there in the map's frame at the latest
/// time; the scene applies the objects in order, all or none, and clears from the map every
/// voxel an object it places intersects. A request whose objects were placed in a start of
/// the odometry other than the one the map holds is refused (`started_over_while_placing`).
fn apply_objects<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &apply_collision_objects::RequestData,
) -> std::result::Result<(), PlacingRefusal> {
    let read = read_objects(request, &node.frame)?;
    let odometry_start = node.odometry_start();
    let entries = place_objects(read, &|stamped| {
        let standing = node.place_on_floor(stamped)?;
        let in_map = node.place_in(&standing, &node.map_frame())?;
        Ok((standing, in_map))
    })
    .map_err(|unplaced| node.refusal_of(Record::Object, unplaced.into()))?;
    let requests: Vec<ObjectRequest> = entries.iter().map(|entry| entry.request.clone()).collect();
    tokio::task::block_in_place(|| {
        let (mut held, mut map) = node.scene_and_map();
        if !map.stands_in(odometry_start) {
            return Err(started_over_while_placing(
                odometry_start,
                "the objects were placed",
                "apply them again",
            ));
        }
        held.scene
            .apply_collision_objects(&requests, &mut map.voxels)
            .map_err(Refusal::from)?;
        for ObjectEntry { request, on_floor } in entries {
            let id = request.id().to_string();
            match on_floor {
                Some(standing) => held.on_floor.insert(id, standing),
                None => held.on_floor.remove(&id),
            };
        }
        Ok::<(), Refusal>(())
    })?;
    Ok(())
}

/// Serves apply_attached_collision_object: a call blocks its handler's thread in place as
/// apply_collision_objects' does.
async fn serve_attachments<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("apply_attached_collision_object", token.cancelled(), || {
        apply_attached_collision_object::handle_requests(&runner, |request| {
            tokio::task::block_in_place(|| apply_attachment(&node, &request.data))
                .map_err(apply_attached_collision_object::Failure::from)
        })
    })
    .await;
}

/// Applies apply_attached_collision_object's `request`: an object attaches to a grasp link,
/// or detaches from it, where the link stands at the arms' last measured joint positions on
/// their bases where the lift's last measured position holds them, placed in the map's frame
/// where the robot frame stands there at the latest time (`Node::robot_in_map`), and an
/// attached object clears from the map every voxel it intersects. An attach takes the object
/// where the robot's tree places it in the map's frame at the latest time (`placements`), and
/// its link holds it from then on; a detach leaves it where its link stands, held from then on
/// on the floor where the map's frame stands at the latest time. A placement the tree cannot
/// make refuses the request with its failure kind, naming the objects it places; an operation
/// the contract does not name is refused with rejected before any placement; a request the
/// scene takes before a measurement places its link is refused as a plan is before that
/// measurement; a detach placed in a start of the odometry other than the one the map holds is
/// refused (`started_over_while_placing`).
fn apply_attachment<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &apply_attached_collision_object::RequestData,
) -> std::result::Result<(), PlacingRefusal> {
    let attachment = attach_request(request)?;
    let odometry_start = node.odometry_start();
    let id = match &attachment {
        AttachRequest::Attach { object_id, .. } | AttachRequest::Detach { object_id } => {
            object_id.clone()
        }
    };
    let naming_the_object = |error: PlaceError| UnplacedObjects {
        ids: vec![id.clone()],
        error: Box::new(error),
    };
    let (map_on_floor, placed) = match &attachment {
        AttachRequest::Attach { .. } => (None, Some(placements(node, LookupTime::Latest)?)),
        AttachRequest::Detach { .. } => {
            let map_on_floor = node
                .place_on_floor(&at_latest(&node.map_frame(), origin()))
                .map_err(naming_the_object)?;
            (Some(map_on_floor), None)
        }
    };
    let robot_in_map = node.robot_in_map_now().map_err(naming_the_object)?.value;
    let measured = node.latest();
    let (mut held, mut map) = node.scene_and_map();
    if matches!(attachment, AttachRequest::Detach { .. }) && !map.stands_in(odometry_start) {
        return Err(started_over_while_placing(
            odometry_start,
            "the object was placed",
            "detach it again",
        )
        .into());
    }
    if let Some(placed) = &placed {
        placed.move_into(&mut held);
    }
    held.scene
        .apply_attached_collision_object(
            &attachment,
            |link| {
                measured.as_ref().ok().map(|measured| {
                    let bases = bases_at(&node.arms, measured.lift);
                    robot_in_map * grasp_pose(&node.arms, &bases, &measured.arms, link)
                })
            },
            &mut map.voxels,
        )
        .map_err(|error| match (error, &measured) {
            (SceneError::Unplaced(_), Err(unmeasured)) => node.unmeasured(*unmeasured),
            (error, _) => Refusal::from(error),
        })?;
    match map_on_floor {
        None => {
            held.on_floor.remove(&id);
        }
        Some(map_frame) => {
            let in_map = held
                .scene
                .standing_pose(&id)
                .expect("a detached object stands in the scene");
            let (position, orientation) =
                pose_arrays(&(Isometry3::from(*map_frame.value()) * in_map));
            let standing = Pose::parse(position, orientation)
                .expect("a placed pose is finite and its orientation unit");
            held.on_floor
                .insert(id, at_latest(map_frame.frame(), standing));
        }
    }
    Ok(())
}

/// The refusal of a request whose objects the planner placed in the odometry `read`, which is
/// not the start the map and the objects no link carries stand in: odom stands elsewhere on
/// the floor in each, or, read before the odometry's first start, nowhere yet. `placed` names
/// what was placed, and `again` says what to send again.
fn started_over_while_placing(read: OdometryStart, placed: &str, again: &str) -> Refusal {
    let odometry = match read {
        OdometryStart::Unstarted => "the odometry had given no start when",
        OdometryStart::Unmoved | OdometryStart::Started(_) => "the odometry started over while",
    };
    Refusal::PreconditionFailed(format!("{odometry} {placed}: {again}"))
}

/// Serves set_allowed_collision: a call blocks its handler's thread in place while it waits
/// on the scene, which a frame's intake holds.
async fn serve_allowed_pairs<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("set_allowed_collision", token.cancelled(), || {
        set_allowed_collision::handle_requests(&runner, |request| {
            tokio::task::block_in_place(|| allow_pairs(&node, &request.data))
                .map_err(set_allowed_collision::Failure::from)
        })
    })
    .await;
}

/// Applies set_allowed_collision's `request`: the scene lets its object touch each of its
/// other names, or stops it.
fn allow_pairs<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &set_allowed_collision::RequestData,
) -> std::result::Result<(), Refusal> {
    lock(&node.scene)
        .scene
        .set_allowed_collision(&request.name, &request.other_names, request.allowed)
        .map_err(Refusal::from)
}

/// Serves get_planning_scene: the scene in the robot frame (`planning_scene`), the clearance
/// each state keeps, and the side of the map's voxels; a placement the tree cannot make
/// refuses the call with its failure kind, naming the objects it places. A call blocks its
/// handler's thread in place while it waits on the scene, which a frame's intake holds.
async fn serve_scene<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("get_planning_scene", token.cancelled(), || {
        get_planning_scene::handle_requests(&runner, |_request| {
            tokio::task::block_in_place(|| planning_scene(&node))
                .map_err(get_planning_scene::Failure::from)
        })
    })
    .await;
}

/// get_planning_scene's answer of `node`'s scene, each object no link carries placed in the
/// robot frame at the latest time (`world_in_robot`), at the time of the robot frame's place in
/// the answers of the tree that placed them (the oldest of the answers, for objects on several
/// floors), or of the robot frame's newest place where the scene holds no such object
/// (`report_time`); or the failure of a placement.
fn planning_scene<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
) -> std::result::Result<get_planning_scene::Response, PlacingRefusal> {
    let world = world_in_robot(node)?;
    let snapshot = {
        let mut held = lock(&node.scene);
        world.objects.move_into(&mut held);
        world
            .scene_in_robot(&held.scene)
            .snapshot(node.config.min_clearance_m, node.config.voxel_size.get())
    };
    let timestamp = match world.objects.times.as_slice() {
        [] => wait_for(node.robot_frame_timestamp()),
        _ => node.report_time(world.times().flatten().min()),
    };
    Ok(scene_response(snapshot, node.frame.to_string(), timestamp))
}

/// The map as occupancy_map publishes it.
#[derive(Debug, PartialEq)]
struct MapSnapshot {
    voxel_size_m: f64,
    /// The center of each occupied voxel in the robot frame, in the order of the map's grid.
    centers: Vec<[f64; 3]>,
    /// Why the map holds no depth frame; empty while it holds one or the planner reads
    /// no camera.
    waiting: String,
}

/// `map` as occupancy_map publishes it, each center placed in the robot frame, which stands
/// at `robot_in_map` in the map's frame, for a planner that reads a camera when
/// `camera_linked`.
fn map_snapshot(map: &Map, robot_in_map: &Isometry3<f64>, camera_linked: bool) -> MapSnapshot {
    let waiting = if camera_linked && map.stamp.is_none() {
        map.waiting.reason().to_string()
    } else {
        String::new()
    };
    MapSnapshot {
        voxel_size_m: map.voxels.voxel_size(),
        centers: map
            .voxels
            .occupied()
            .map(|key| {
                let center = Point3::from(map.voxels.center(key));
                robot_in_map.inverse_transform_point(&center).coords.into()
            })
            .collect(),
        waiting,
    }
}

/// Publishes the map on occupancy_map once every `map_interval` of the config, as it
/// stands, in the robot frame at the time of the robot frame's newest place in the robot's
/// tree, the map placed there from the map's frame, until the node stops; a tick at which the
/// tree does not place the robot frame in the map's frame publishes nothing, and logs it. A
/// read waits on a frame's intake, which holds the map, in place on its thread.
async fn publish_map<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let publisher = match occupancy_map_topic::declare_publisher(&runner).await {
        Ok(publisher) => publisher,
        Err(e) => {
            error!("occupancy_map: no publisher: {e}; the map is not published");
            return;
        }
    };
    let token = runner.cancellation_token().clone();
    let mut ticks = tokio::time::interval(node.config.map_interval);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let failures = LatchedLog::warn("occupancy_map");
    loop {
        tokio::select! {
            biased;
            () = token.cancelled() => return,
            _ = ticks.tick() => {}
        }
        let robot = match node.robot_in_map(LookupTime::Latest, Duration::ZERO).await {
            Ok(robot) => robot,
            Err(e) => {
                failures.failure(format!(
                    "the robot's tree places no robot frame {} in {}: {}: {e}",
                    node.frame,
                    node.map_frame(),
                    e.failure_kind()
                ));
                continue;
            }
        };
        let timestamp = match robot.time {
            Some(time) => time.time(),
            None => node.robot_frame_timestamp().await,
        };
        let snapshot = tokio::task::block_in_place(|| {
            map_snapshot(&lock(&node.map), &robot.value, node.camera_linked)
        });
        match publish_snapshot(&publisher, node.frame.to_string(), timestamp, snapshot).await {
            Ok(()) => failures.success(),
            Err(reason) => failures.failure(reason),
        }
    }
}

/// Publishes `snapshot` on `publisher`, in `frame`, the robot frame, at `timestamp`.
async fn publish_snapshot(
    publisher: &TopicPublisher,
    frame: String,
    timestamp: SystemTime,
    snapshot: MapSnapshot,
) -> std::result::Result<(), String> {
    let message = occupancy_map_topic::build_message(
        frame,
        timestamp,
        snapshot.voxel_size_m,
        snapshot
            .centers
            .into_iter()
            .map(|position| occupancy_map_topic::MessageCentersItem { position })
            .collect(),
        snapshot.waiting,
    )
    .map_err(|e| format!("the message: {e}"))?;
    publisher
        .publish(message)
        .await
        .map_err(|e| format!("publish: {e}"))
}

/// The instant a check asked at `asked_at` ends by.
fn check_deadline(asked_at: Instant) -> Instant {
    asked_at + CHECK_TIME
}

/// Serves check_joint_path: a request is refused when it does not parse and before the
/// planner can check; a check blocks its handler's thread in place, and the runtime
/// moves its other tasks off that thread.
async fn serve_checks<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("check_joint_path", token.cancelled(), || {
        check_joint_path::handle_requests(&runner, |request| {
            tokio::task::block_in_place(|| {
                check(&node, &request.data, check_deadline(Instant::now()))
            })
            .map_err(check_joint_path::Failure::from)
        })
    })
    .await;
}

/// One check of a path on the map as it stands, ending by `deadline`, each object no link
/// carries placed in the robot frame at the latest time (`placements`), the check refused
/// with the failure kind of the placement when the robot's tree cannot place one. An arm of
/// the request whose every waypoint is its start, inside its joint limits, stands still where
/// it starts, as a plan holds an arm it does not move, and the check moves the others; when
/// every arm stands still, it moves them all.
fn check<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &check_joint_path::RequestData,
    deadline: Instant,
) -> std::result::Result<check_joint_path::Response, PlacingRefusal> {
    let CheckQuery { starts, waypoints } =
        parse_check(request, &node.arms).map_err(Refusal::Rejected)?;
    let latest = node.latest();
    let own = node.own_at(latest.as_ref().ok());
    let snapshot = Snapshot::of(node, latest, own)?;
    let standing = snapshot.standing(&starts);
    let paths: ArmPaths<N, K> = PerArm::from_fn(|arm| waypoints.of(arm));
    let still = |arm: ArmId| {
        let limits = node.arms[arm].geometry.chain().limits();
        paths[arm].as_ref().is_some_and(|path| {
            path.iter().all(|q| {
                *q == standing[arm] && (0..N).all(|j| (limits[j].lo..=limits[j].hi).contains(&q[j]))
            })
        })
    };
    let named: Vec<ArmId> = PerArm::<(), K>::ids()
        .filter(|arm| paths[*arm].is_some())
        .collect();
    let moved: Vec<ArmId> = named.iter().copied().filter(|arm| !still(*arm)).collect();
    let group = Group::of(if moved.is_empty() { &named } else { &moved });
    let checked = match group {
        Group::One(arm) => {
            let self_model = snapshot.own.of_one_arm(NonZeroUsize::MIN, arm, &standing);
            check_group::<N, D, K, N>(
                node,
                &snapshot,
                group,
                &standing,
                &self_model,
                &paths,
                deadline,
            )
        }
        Group::Every => {
            let self_model = snapshot.own.of_every_arm(NonZeroUsize::MIN);
            check_group::<N, D, K, D>(
                node,
                &snapshot,
                group,
                &standing,
                &self_model,
                &paths,
                deadline,
            )
        }
    }
    .map_err(|fault| Refusal::AttemptFailed(fault.to_string()))?
    .map_err(|failure| match failure {
        CheckFailure::Request(e) => Refusal::Rejected(e.to_string()),
        CheckFailure::TimeEnded => Refusal::TimedOut(format!(
            "the check of the path ran past {CHECK_TIME:?}: send a path of fewer waypoints"
        )),
    })?;
    Ok(check_joint_path::Response::new(
        checked.fault.is_none(),
        u32::try_from(checked.clear_waypoints).expect("as many waypoints as a request carries"),
        checked
            .fault
            .map_or_else(String::new, |fault| match &fault {
                PathFault::Start(start) => with_way_out(fault.to_string(), Some(start)),
                _ => fault.to_string(),
            }),
        snapshot.stamp,
    ))
}

/// Gives `$serve`, which serves the action `$member`: `$admit` refuses a goal that does
/// not parse and one the planner cannot take yet, and each goal it takes runs by `$run` on
/// its own task, on what its admission took.
macro_rules! serve_action {
    ($serve:ident, $member:ident, $admit:ident, $run:ident) => {
        async fn $serve<const N: usize, const D: usize, const K: usize>(
            runner: Arc<NodeRunner>,
            node: Arc<Node<N, D, K>>,
        ) {
            let token = runner.cancellation_token().clone();
            let mut action = match $member::ActionHandle::expose(&runner).await {
                Ok(action) => action,
                Err(e) => return error!("{} expose: {e}", stringify!($member)),
            };
            loop {
                // What the decider takes of the goal it accepts.
                let admitted = Mutex::new(None);
                let next = tokio::select! {
                    _ = token.cancelled() => return,
                    next = action.handle_goal_next_request(|goal| {
                        Ok(match $admit(&node, &goal.data) {
                            Ok(taken) => {
                                *lock(&admitted) = Some(taken);
                                $member::GoalDecision::accept()
                            }
                            Err(refusal) => {
                                let failure = $member::Failure::from(refusal);
                                $member::GoalDecision::refuse(failure.kind, failure.message)
                            }
                        })
                    }) => next,
                };
                match next {
                    Ok(Some(context)) => {
                        let taken = lock(&admitted)
                            .take()
                            .expect("an accepted goal was admitted");
                        tokio::spawn($run(node.clone(), context, taken));
                    }
                    Ok(None) => return,
                    Err(e) => {
                        error!("{}: {e}", stringify!($member));
                        tokio::time::sleep(RETRY).await;
                    }
                }
            }
        }
    };
}

serve_action!(serve_plans, plan_joint_path, admit, run_plan);
serve_action!(
    serve_cartesian_paths,
    plan_cartesian_path,
    admit_cartesian,
    run_cartesian
);

/// A goal the planner takes: its query, the snapshot it plans on, where each arm stands
/// for it, each arm the goal names at its start moved inside its joint limits, and the
/// instant its plan ends by, its time limit after it is taken.
struct Taken<const N: usize, const D: usize, const K: usize> {
    query: PlanQuery<N, K>,
    snapshot: Snapshot<N, D, K>,
    standing: ArmJoints<N, K>,
    deadline: Instant,
}

/// The goal the planner takes: refused with rejected when it does not parse, with the
/// placement's failure kind when the robot's tree cannot place a constraint, and with
/// precondition_failed before the planner can plan and when the start of an arm it names
/// lies outside a joint limit by more than the start tolerance.
fn admit<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    goal: &GoalRequestData,
) -> std::result::Result<Taken<N, D, K>, PlacingRefusal> {
    let latest = node.latest();
    let own = node.own_at(latest.as_ref().ok());
    let fingers = riders_of_the_arms(&own, &node.arms)
        .map_err(|e| Refusal::AttemptFailed(format!("the robot's fingers: {e}")))?;
    let query = parse_plan(goal, &node.arms, &fingers, &node.frame, &|stamped| {
        node.place_in_robot(stamped)
    })
    .map_err(|error| node.refusal_of(Record::Goal, error.into()))?;
    let snapshot = Snapshot::of(node, latest, own)?;
    let standing = inside_limits(node, snapshot.standing(&query.starts), &query.order)?;
    let deadline = Instant::now() + query.time_limit;
    Ok(Taken {
        query,
        snapshot,
        standing,
        deadline,
    })
}

/// `standing` with each arm of `moving` at its start moved inside its joint limits; refused
/// with precondition_failed when one lies outside a limit by more than the start tolerance.
fn inside_limits<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    standing: ArmJoints<N, K>,
    moving: &[ArmId],
) -> std::result::Result<ArmJoints<N, K>, Refusal> {
    moving.iter().try_fold(standing, |mut standing, arm| {
        standing[*arm] = start_inside_limits(
            node.arms[*arm].geometry.chain(),
            &standing[*arm],
            &start_tolerance(&node.config),
        )
        .map_err(|fault| Refusal::PreconditionFailed(fault.to_string()))?;
        Ok(standing)
    })
}

/// Gives `$run`, which computes one goal the planner took of the action `$member` by `$compute`
/// and answers it, and `$end_cancelled`: a cancel stops the computation, `$what` to a message,
/// at any part of it, and ends the goal cancelled, whatever it answered after, with the reason
/// the cancel gave and `$empty` as its result, its poses' frame `$frame` the robot frame.
/// `$field`s are the result `$compute` gives.
macro_rules! run_action {
    (
        $run:ident, $end_cancelled:ident, $member:ident, $taken:ty, $compute:ident, $what:literal,
        ($($field:ident),+), |$frame:ident| ($($empty:expr),+)
    ) => {
        async fn $run<const N: usize, const D: usize, const K: usize>(
            node: Arc<Node<N, D, K>>,
            context: $member::GoalContext,
            taken: $taken,
        ) {
            let stop = Arc::new(AtomicBool::new(false));
            let computed = {
                let node = node.clone();
                let stop = stop.clone();
                tokio::task::spawn_blocking(move || $compute(&node, &taken, &stop))
            };
            let answer = answer_or_stop(computed, context.cancel_signal(), &stop).await;
            let ended = match answer {
                Err(e) => {
                    context
                        .fail(
                            $member::FailureKind::AttemptFailed,
                            format!("the {} task failed: {e}", $what),
                        )
                        .await
                }
                Ok(Err(PlanEnd::Stopped)) => $end_cancelled(&context, node.frame.to_string()).await,
                Ok(_) if context.is_cancelled() => {
                    $end_cancelled(&context, node.frame.to_string()).await
                }
                Ok(Err(PlanEnd::Failed(kind, message))) => context.fail(kind, message).await,
                Ok(Ok(($($field),+))) => context.complete($($field),+).await,
            };
            if let Err(e) = ended {
                error!("{} answer: {e}", stringify!($member));
            }
        }

        async fn $end_cancelled(context: &$member::GoalContext, $frame: String) -> Result<()> {
            let reason = context.cancel_cause().map_or_else(
                || format!("the {} was stopped", $what),
                |c| c.reason().to_string(),
            );
            context.complete_cancelled(reason, $($empty),+).await
        }
    };
}

run_action!(
    run_plan,
    end_cancelled,
    plan_joint_path,
    Taken<N, D, K>,
    plan,
    "plan",
    (frame, arms, stamp),
    |frame| (frame, Vec::new(), None)
);
run_action!(
    run_cartesian,
    end_cartesian_cancelled,
    plan_cartesian_path,
    TakenCartesian<N, D, K>,
    cartesian,
    "path",
    (frame, start_joint_positions, waypoints, fraction, stamp),
    |frame| (frame, Vec::new(), Vec::new(), 0.0, None)
);

/// The answer of `planned`. A `cancel` that comes first sets `stop`, which ends the plan
/// at any part of it, and the answer is the plan's after it.
async fn answer_or_stop<T>(
    planned: impl Future<Output = T>,
    cancel: impl Future<Output = ()>,
    stop: &AtomicBool,
) -> T {
    tokio::pin!(planned);
    tokio::select! {
        answer = &mut planned => answer,
        () = cancel => {
            stop.store(true, Ordering::SeqCst);
            planned.await
        }
    }
}

/// How a plan or a Cartesian path ends without a path: `Kind` is its member's failure kind.
#[derive(Debug)]
enum PlanEnd<Kind> {
    /// A cancel stopped it.
    Stopped,
    Failed(Kind, String),
}

/// The result of a plan, in the order of plan_joint_path's: the frame of its grasp-point
/// poses, each arm's path, and the stamp of the map's newest frame.
type PlanResult = (String, Vec<PlanJointPathResultArmsItem>, Option<SystemTime>);

/// One plan of a goal the planner took, on its snapshot and by its deadline: each arm the
/// goal names, in its order, with its waypoints from the start, an arm the plan does not
/// move at its start as many times as the others' waypoints, their grasp-point poses in the
/// robot frame, which follow from the joint positions alone; and the stamp of the map's
/// newest frame. The attempts that run at once ask the self model
/// from their threads, each on a copy no other holds.
fn plan<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    taken: &Taken<N, D, K>,
    stop: &AtomicBool,
) -> std::result::Result<PlanResult, PlanEnd<FailureKind>> {
    let Taken {
        query,
        snapshot,
        standing,
        ..
    } = taken;
    let copies = self_model_copies(node.config.planning_attempts);
    let planned = match &query.arm_goals {
        ArmGoals::One { arm, goal } => {
            if let Some(fault) = standing_arms_fault(node, taken, *arm) {
                return Err(PlanEnd::Failed(FailureKind::NoPath, fault));
            }
            let self_model = snapshot.own.of_one_arm(copies, *arm, standing);
            plan_group::<N, D, K, N>(node, taken, Group::One(*arm), &self_model, &|_| goal, stop)
        }
        ArmGoals::Every(goals) => {
            let self_model = snapshot.own.of_every_arm(copies);
            plan_group::<N, D, K, D>(
                node,
                taken,
                Group::Every,
                &self_model,
                &|arm| &goals[arm],
                stop,
            )
        }
    }
    .map_err(|fault| PlanEnd::Failed(FailureKind::AttemptFailed, fault.to_string()))?;
    planned
        .map(|paths| {
            let count = paths
                .iter()
                .flatten()
                .map(Vec::len)
                .next()
                .expect("the plan moves an arm");
            let arms = query
                .order
                .iter()
                .map(|arm| {
                    let waypoints = paths[*arm]
                        .clone()
                        .unwrap_or_else(|| vec![standing[*arm]; count]);
                    result_arm(&node.arms[*arm], &snapshot.bases[*arm], &waypoints)
                })
                .collect();
            (node.frame.to_string(), arms, snapshot.stamp)
        })
        .map_err(|failure| {
            let kind = match &failure {
                PlanFailure::Stopped => return PlanEnd::Stopped,
                PlanFailure::Request(_) => FailureKind::Rejected,
                PlanFailure::Start(StartFault::OutsideLimits { .. }) => {
                    FailureKind::PreconditionFailed
                }
                PlanFailure::Start(
                    StartFault::InCollision(_) | StartFault::InsideClearance { .. },
                ) => FailureKind::StartInCollision,
                PlanFailure::Unreachable(_) => FailureKind::Unreachable,
                PlanFailure::NoPath(_) => FailureKind::NoPath,
                PlanFailure::Planner(_) => FailureKind::AttemptFailed,
            };
            let start = match &failure {
                PlanFailure::Start(fault) => Some(fault),
                _ => None,
            };
            PlanEnd::Failed(kind, with_way_out(failure.to_string(), start))
        })
}

/// `message`, the words of a failure, and after them, for a start refused for its pair
/// `start` names, in contact or inside the clearance, what the caller does to leave it.
fn with_way_out(message: String, start: Option<&StartFault>) -> String {
    let pair = match start {
        Some(StartFault::InCollision(contact)) => contact,
        Some(StartFault::InsideClearance { reading, .. }) => &reading.pair,
        Some(StartFault::OutsideLimits { .. }) | None => return message,
    };
    let way_out = match pair {
        Contact::Own { .. } => OWN_BODY_WAY_OUT,
        Contact::Map { .. } | Contact::Object { .. } => CLEAR_OR_ALLOW_WAY_OUT,
    };
    format!("{message}; {way_out}")
}

/// Why an arm the plan leaves where it starts, every arm but `moving`, breaks a path
/// orientation of its links in the robot frame; none where each such arm's start holds its
/// orientations. An orientation in a frame of `moving` is held at each state of the plan.
fn standing_arms_fault<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    taken: &Taken<N, D, K>,
    moving: ArmId,
) -> Option<String> {
    let paths = &taken.query.path_orientations;
    PerArm::<(), K>::ids()
        .filter(|arm| *arm != moving)
        .find_map(|arm| {
            let model = &node.arms[arm];
            (paths[arm].iter())
                .filter(|held| held.target.reference == Reference::Robot)
                .find_map(|held| {
                    let error = held.target.error_at(
                        model.geometry.chain(),
                        &taken.snapshot.bases[arm],
                        &taken.standing[arm],
                    );
                    let tolerance = held.target.tolerance_rad.get();
                    (error > tolerance).then(|| {
                        format!(
                            "the start holds {} {error:.4} rad from its path orientation, past its \
                     tolerance_rad {tolerance:.4}, and its arm stays where it starts; send a start \
                     within it or a wider tolerance_rad",
                            held.link_name
                        )
                    })
                })
        })
}

/// The plan of the arms of `group`, `G` joints in all, which `taken` takes, each from its
/// joints of where they stand to the goal `goal_of` gives it, against `self_model`: each
/// arm's waypoints from its start, none for an arm the plan does not move. The plan holds the
/// path orientations of its arms, and those of an arm it leaves where it starts in a frame of
/// an arm it moves, that arm's link standing where its start puts it.
fn plan_group<'g, const N: usize, const D: usize, const K: usize, const G: usize>(
    node: &Node<N, D, K>,
    taken: &Taken<N, D, K>,
    group: Group<K>,
    self_model: &dyn SelfModel<G>,
    goal_of: &dyn Fn(ArmId) -> &'g Goal,
    stop: &AtomicBool,
) -> std::result::Result<std::result::Result<ArmPaths<N, K>, PlanFailure>, FingerFault> {
    let moving = group.arms();
    let bases = &taken.snapshot.bases;
    let samplers: Vec<IkGoalSampler<N>> = moving
        .iter()
        .map(|arm| IkGoalSampler::new(node.arms[*arm].geometry.chain().clone(), &bases[*arm]))
        .collect();
    let goals = moving
        .iter()
        .zip(&samplers)
        .map(|(arm, sampler)| ArmGoal {
            goal: goal_of(*arm),
            sampler,
        })
        .collect();
    let of_the_plan = moving.iter().enumerate().flat_map(|(index, arm)| {
        taken.query.path_orientations[*arm]
            .iter()
            .map(move |held| PathOrientation {
                holder: Holder::Arm(index),
                link_name: &held.link_name,
                target: held.target,
            })
    });
    let standing = PerArm::<(), K>::ids()
        .filter(|arm| !moving.contains(arm))
        .flat_map(|arm| {
            let posed = node.arms[arm]
                .geometry
                .chain()
                .at(&bases[arm], &taken.standing[arm]);
            taken.query.path_orientations[arm]
                .iter()
                .filter(|held| held.target.reference != Reference::Robot)
                .map(move |held| PathOrientation {
                    holder: Holder::Standing(
                        ChainFrame::from(held.target.frame).pose_at(&posed).rotation,
                    ),
                    link_name: &held.link_name,
                    target: held.target,
                })
        });
    let path_orientations: Vec<PathOrientation> = of_the_plan.chain(standing).collect();
    let start = group.state::<N, G>(|arm| taken.standing[arm]);
    taken
        .snapshot
        .run(node, group, &taken.standing, self_model, |arms, scene| {
            let request = plan_request(
                &node.config,
                &taken.query,
                start,
                goals,
                &path_orientations,
                taken.deadline,
                stop,
            );
            plan_path(arms, scene, &request).map(|path| split(&path, group))
        })
}

/// The request of a plan by the planner `query` names, its path refined by its refiner, of
/// the arms of `goals` from `start`, holding `path_orientations`, by `deadline`, which `stop`
/// ends.
fn plan_request<'a, const N: usize, const K: usize, const G: usize>(
    config: &Config,
    query: &PlanQuery<N, K>,
    start: [f64; G],
    goals: Vec<ArmGoal<'a, N>>,
    path_orientations: &'a [PathOrientation<'a>],
    deadline: Instant,
    stop: &'a AtomicBool,
) -> PlanRequest<'a, N, G> {
    let planner = query.planner.into();
    PlanRequest {
        start,
        start_tolerance: start_tolerance(config),
        goals,
        path_orientations,
        goal_samples: config.goal_samples,
        planner,
        refiner: query.refiner.into(),
        deadline,
        max_iterations: iteration_bound(planner, config.max_iterations),
        attempts: config.planning_attempts,
        seed: PLAN_SEED,
        min_clearance_m: config.min_clearance_m,
        stop: Some(stop),
    }
}

/// Each arm's waypoints from its start, none for an arm a plan does not move.
type ArmPaths<const N: usize, const K: usize> = PerArm<Option<Vec<[f64; N]>>, K>;

/// Each of `K` arms' waypoints of `path`, a path of the arms of `group`, `G` joints in all;
/// none for an arm it does not move.
fn split<const N: usize, const K: usize, const G: usize>(
    path: &[[f64; G]],
    group: Group<K>,
) -> ArmPaths<N, K> {
    let moving = group.arms();
    PerArm::from_fn(|arm| {
        let k = moving.iter().position(|named| *named == arm)?;
        Some(path.iter().map(|q| Arms::<N, G>::slice(q, k)).collect())
    })
}

/// A Cartesian path the planner takes: its query, where each arm stands for it, the arm it
/// moves at its start moved inside its joint limits, each arm's base where the lift's
/// measured position holds it through the path, and the snapshot its states keep clear of,
/// where it checks collisions.
struct TakenCartesian<const N: usize, const D: usize, const K: usize> {
    query: CartesianQuery<N, K>,
    standing: ArmJoints<N, K>,
    bases: PerArm<BaseFrame, K>,
    /// The poses the path passes through, in the robot frame.
    poses: Vec<Isometry3<f64>>,
    snapshot: Option<Snapshot<N, D, K>>,
}

/// The Cartesian path the planner takes: refused with rejected when it does not parse, with
/// the placement's failure kind when the robot's tree cannot place its waypoints, and with
/// precondition_failed before the arms are measured, on a robot whose arms ride a lift
/// before the lift's position is measured, where it checks collisions before the planner's
/// depth frame, and when its start lies outside a joint limit by more than the start
/// tolerance. Waypoints in a link of its arm are placed where the link stands at the path's
/// start.
fn admit_cartesian<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    goal: &plan_cartesian_path::GoalRequestData,
) -> std::result::Result<TakenCartesian<N, D, K>, PlacingRefusal> {
    let latest = node.latest();
    let own = node.own_at(latest.as_ref().ok());
    let fingers = riders_of_the_arms(&own, &node.arms)
        .map_err(|e| Refusal::AttemptFailed(format!("the robot's fingers: {e}")))?;
    let query = parse_cartesian(goal, &node.arms, &fingers, &node.frame, &|stamped| {
        node.place_in_robot(stamped)
    })
    .map_err(|error| node.refusal_of(Record::Goal, error.into()))?;
    let (standing, bases, snapshot) = if query.avoid_collisions {
        let snapshot = Snapshot::of(node, latest, own)?;
        (
            snapshot.standing(&query.starts),
            snapshot.bases,
            Some(snapshot),
        )
    } else {
        let measured = node.measured(latest)?;
        (
            standing_at(&measured.arms, &query.starts),
            bases_at(&node.arms, measured.lift),
            None,
        )
    };
    let standing = inside_limits(node, standing, &[query.arm])?;
    let poses = query.poses.at_start(
        node.arms[query.arm].geometry.chain(),
        &bases[query.arm],
        &standing[query.arm],
    );
    Ok(TakenCartesian {
        standing,
        bases,
        poses,
        query,
        snapshot,
    })
}

/// The request of the Cartesian path `taken`, its states keeping clear of `collisions`.
fn cartesian_request<'a, const N: usize, const D: usize, const K: usize>(
    config: &Config,
    taken: &'a TakenCartesian<N, D, K>,
    collisions: Collisions<'a>,
    stop: &'a AtomicBool,
) -> CartesianRequest<'a, N> {
    CartesianRequest {
        start: taken.standing[taken.query.arm],
        start_tolerance: start_tolerance(config),
        frame: taken.query.frame,
        waypoints: &taken.poses,
        collisions,
        seed: u64::from(PLAN_SEED),
        stop: Some(stop),
    }
}

/// The result of a Cartesian path, in the order of plan_cartesian_path's: the frame of its
/// grasp-point poses, where it starts, its waypoints, the fraction covered, and the stamp of
/// the map's newest frame it kept clear of.
type CartesianResult = (
    String,
    Vec<f64>,
    Vec<plan_cartesian_path::PlanCartesianPathResultWaypointsItem>,
    f64,
    Option<SystemTime>,
);

/// One Cartesian path of a goal the planner took, keeping clear of its snapshot where it
/// checks collisions: each waypoint with the grasp-point pose there, as limb_state reports
/// it, in the robot frame, and the stamp of the map's newest frame it kept clear of.
fn cartesian<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    taken: &TakenCartesian<N, D, K>,
    stop: &AtomicBool,
) -> std::result::Result<CartesianResult, PlanEnd<plan_cartesian_path::FailureKind>> {
    use plan_cartesian_path::FailureKind as Kind;
    let TakenCartesian {
        query,
        standing,
        bases,
        snapshot,
        ..
    } = taken;
    let id = query.arm;
    let model = &node.arms[id];
    let base = &bases[id];
    let path = match snapshot {
        Some(snapshot) => {
            let self_model = snapshot.own.of_one_arm(NonZeroUsize::MIN, id, standing);
            snapshot
                .run::<N, _>(
                    node,
                    Group::One(id),
                    standing,
                    &self_model,
                    |arms, scene| {
                        let collisions = Collisions::Checked {
                            scene,
                            min_clearance_m: node.config.min_clearance_m,
                        };
                        cartesian_path(
                            arms,
                            &cartesian_request(&node.config, taken, collisions, stop),
                        )
                    },
                )
                .map_err(|fault| PlanEnd::Failed(Kind::AttemptFailed, fault.to_string()))?
        }
        None => {
            let arms = Arms::new(vec![Arm::new(&model.name, &model.geometry, base)], None);
            let unchecked = cartesian_request(&node.config, taken, Collisions::Unchecked, stop);
            cartesian_path(&arms, &unchecked)
        }
    };
    let path = path.map_err(|failure| {
        let kind = match &failure {
            CartesianFailure::Stopped => return PlanEnd::Stopped,
            CartesianFailure::Request(_) => Kind::Rejected,
            CartesianFailure::Start(StartFault::OutsideLimits { .. }) => Kind::PreconditionFailed,
            CartesianFailure::Start(
                StartFault::InCollision(_) | StartFault::InsideClearance { .. },
            ) => Kind::StartInCollision,
        };
        let start = match &failure {
            CartesianFailure::Start(fault) => Some(fault),
            _ => None,
        };
        PlanEnd::Failed(kind, with_way_out(failure.to_string(), start))
    })?;
    let waypoints = path
        .waypoints
        .iter()
        .map(|q| {
            let (position, orientation) =
                pose_arrays(&model.geometry.chain().root_ee_pose(base, q));
            plan_cartesian_path::PlanCartesianPathResultWaypointsItem {
                joint_positions: q.to_vec(),
                position,
                orientation,
            }
        })
        .collect();
    let stamp = snapshot.as_ref().and_then(|snapshot| snapshot.stamp);
    Ok((
        node.frame.to_string(),
        path.start.to_vec(),
        waypoints,
        path.fraction,
        stamp,
    ))
}

/// The copies of the self model a plan of `attempts` attempts keeps: one for each attempt
/// that runs at once, at most `PLANNING_THREADS`.
fn self_model_copies(attempts: NonZeroU32) -> NonZeroUsize {
    NonZeroUsize::try_from(attempts.min(PLANNING_THREADS)).expect("a u32 count fits a usize")
}

/// The answer of `arm`'s planned `waypoints`, its base at `base`: where the path starts,
/// and each waypoint after it with the grasp-point pose there, as limb_state reports it. A
/// path that stays where it starts has the start as its one waypoint.
fn result_arm<const N: usize>(
    arm: &ArmModel<N>,
    base: &BaseFrame,
    waypoints: &[[f64; N]],
) -> PlanJointPathResultArmsItem {
    let (start, after) = waypoints
        .split_first()
        .expect("a planned path has its start");
    let after = if after.is_empty() {
        std::slice::from_ref(start)
    } else {
        after
    };
    PlanJointPathResultArmsItem {
        arm_name: arm.name.to_string(),
        start_joint_positions: start.to_vec(),
        waypoints: after
            .iter()
            .map(|q| {
                let (position, orientation) =
                    pose_arrays(&arm.geometry.chain().root_ee_pose(base, q));
                PlanJointPathResultArmsItemWaypointsItem {
                    joint_positions: q.to_vec(),
                    position,
                    orientation,
                }
            })
            .collect(),
    }
}

/// OpenArm v2 on a mobile base, the same file the harness tests reach as `common::mobile_base`.
#[cfg(test)]
#[path = "../tests/common/mobile_base.rs"]
mod mobile_base;

#[cfg(test)]
mod tests {
    use super::{Node as ANode, *};

    use super::mobile_base::on_a_mobile_base;

    use crate::robot::tests::{
        ARM_DOF, ARMS, BOTH, DUAL_DOF, Described, LEFT, RIGHT, SO101_LIFT, SO101_LIFT_POSITIONS,
        lifted_so101, piece_middle, ready,
    };

    /// The node of OpenArm v2, which these tests run.
    type Node = ANode<ARM_DOF, DUAL_DOF, ARMS>;

    /// The limb name of `arm` of OpenArm v2, its arm group's in the description.
    fn arm_name(arm: ArmId) -> String {
        crate::robot::tests::OPENARM_V2.arms[arm].name.clone()
    }

    use std::num::NonZeroU64;
    use std::task::{Context, Poll, Waker};

    use crate::request::{Named, Planner, Refiner};
    use chain_kinematics::nalgebra::{Point3, Translation3, UnitQuaternion, Vector3};
    use collision_geometry::chain::{Padding, RiderBody};
    use control_core::geometry::Point;
    use frame_tree::LookupError;
    use motion_planning_core::OCCUPANCY_MAP;
    use occupancy_map::Voxel;
    use peppygen::exposed_actions::motion_planning::plan_joint_path::{
        GoalArmsItem, GoalGoalJointConstraintsItem, GoalGoalPositionConstraintsItem,
    };
    use peppygen::exposed_services::motion_planning::apply_collision_objects::{
        ApplyCollisionObjectsObjectsItem, ApplyCollisionObjectsObjectsItemShapesItem,
    };
    use peppygen::exposed_services::motion_planning::check_joint_path::{
        CheckJointPathArmsItem, CheckJointPathArmsItemWaypointsItem,
    };

    use crate::config::tests::parameters;
    use camera_core::pinhole::{DepthModel, Intrinsics, Pinhole};

    /// The node for an OpenArm v2 from `params`, the camera linked or not, on the wall clock.
    fn started(params: &Parameters, camera_linked: bool) -> Node {
        started_on(params, camera_linked, NodeClock::wall())
    }

    /// The node for an OpenArm v2 from `params`, the camera linked or not, on `clock`, with no
    /// publisher of the robot's tree bound, the robot frame the root of its own chain, and
    /// lift_state vacant, as on a robot with no lift.
    fn started_on(params: &Parameters, camera_linked: bool, clock: NodeClock) -> Node {
        let model = Described::bundled("openarm_v2")
            .model()
            .expect("OpenArm v2's model");
        started_for(params, camera_linked, clock, model, false)
    }

    /// The node for the robot of `model` from `params`, the camera linked or not, on `clock`,
    /// with no publisher of the robot's tree bound, and lift_state bound when `lift_bound`.
    fn started_for<const N: usize, const D: usize, const K: usize>(
        params: &Parameters,
        camera_linked: bool,
        clock: NodeClock,
        model: RobotModel<N, D, K>,
        lift_bound: bool,
    ) -> ANode<N, D, K> {
        let config = Config::parse(params).expect("a config");
        let (followed, _) = followed(&config, clock);
        start(
            config,
            followed,
            "the tests' robot",
            model,
            camera_linked,
            false,
            lift_bound,
        )
        .expect("the node starts")
    }

    /// The sender of the starts of the odometry a test's node follows, which the test notes
    /// starts on.
    type OdometryStarts = watch::Sender<Option<SystemTime>>;

    /// An empty robot's tree of `config`'s cache window on `clock`, the starts of the
    /// odometry the node follows, and their sender, which the test notes starts on.
    fn followed(config: &Config, clock: NodeClock) -> (Followed, OdometryStarts) {
        let tree = RobotTree::new(config.cache_window, clock.clone()).expect("a window");
        let (starts, odometry_start) = watch::channel(None);
        let followed = Followed {
            tree: Arc::new(tree),
            clock,
            odometry_start,
        };
        (followed, starts)
    }

    /// Marks occupied the voxels of the map that a cube of side 4 mm touches at
    /// `center`: one voxel of 2 cm, when `center` is a voxel's center.
    fn occupy(node: &Node, center: [f64; 3]) {
        let cube = collision_geometry::shapes::Shape::cuboid([0.004; 3]).unwrap();
        let at = Isometry3::translation(center[0], center[1], center[2]);
        lock(&node.map)
            .voxels
            .occupy_intersecting(&collision_geometry::shapes::PlacedShape::new(&cube, at));
    }

    #[test]
    fn the_snapshot_holds_the_center_of_each_occupied_voxel() {
        let node = started(&parameters(), true);
        // Voxels of 2 cm counted from the robot frame's origin: (0.31, 0.01, 0.51) is the
        // center of the voxel from (0.30, 0.00, 0.50) to (0.32, 0.02, 0.52).
        occupy(&node, [0.31, 0.01, 0.51]);
        let snapshot = map_snapshot(&lock(&node.map), &Isometry3::identity(), node.camera_linked);
        assert_eq!(snapshot.voxel_size_m, 0.02);
        let [[x, y, z]] = snapshot.centers[..] else {
            panic!("one voxel, not {:?}", snapshot.centers)
        };
        for (got, expected) in [x, y, z].into_iter().zip([0.31, 0.01, 0.51]) {
            assert!((got - expected).abs() < 1e-12, "{got} is not {expected}");
        }
        assert_eq!(snapshot.waiting, AWAITING_FRAME);
    }

    #[test]
    fn a_map_with_a_frame_or_without_a_camera_waits_on_nothing() {
        let node = started(&parameters(), true);
        lock(&node.map).stamp = Some(SystemTime::UNIX_EPOCH);
        assert_eq!(
            map_snapshot(&lock(&node.map), &Isometry3::identity(), true).waiting,
            ""
        );
        let without = started(&parameters(), false);
        let snapshot = map_snapshot(
            &lock(&without.map),
            &Isometry3::identity(),
            without.camera_linked,
        );
        assert_eq!(
            snapshot,
            MapSnapshot {
                voxel_size_m: 0.02,
                centers: vec![],
                waiting: String::new(),
            }
        );
    }

    /// Both arms at Ready, both grippers open.
    fn still() -> Measured<ARM_DOF, ARMS> {
        Measured {
            arms: PerArm::new([ready(LEFT), ready(RIGHT)]),
            openings: PerArm::new([1.0, 1.0]),
            lift: None,
        }
    }

    fn snapshot<const N: usize, const D: usize, const K: usize>(
        node: &ANode<N, D, K>,
    ) -> std::result::Result<(), Refusal> {
        let latest = node.latest();
        let own = node.own_at(latest.as_ref().ok());
        on_a_runtime(|| Snapshot::of(node, latest, own))
            .map(|_| ())
            .map_err(refused)
    }

    // A check ends 10 s after it is asked. One whose time has ended fails with timeout,
    // saying what to send; one with an hour left answers.
    #[test]
    fn a_check_ends_by_its_time() {
        let asked_at = Instant::now();
        assert_eq!(check_deadline(asked_at) - asked_at, Duration::from_secs(10));
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let mut turned = ready(LEFT);
        turned[0] += 0.1;
        let request = path_of(LEFT, &[turned]);
        let late = check_joint_path::Failure::from(
            check(&node, &request, Instant::now()).expect_err("a check with no time left"),
        );
        assert_eq!(late.kind, check_joint_path::FailureKind::Timeout);
        assert_eq!(
            late.message,
            "the check of the path ran past 10s: send a path of fewer waypoints"
        );
        assert!(check(&node, &request, an_hour_on()).is_ok());
    }

    /// An instant an hour after now, a deadline no test's check or plan reaches.
    fn an_hour_on() -> Instant {
        Instant::now() + Duration::from_secs(3600)
    }

    /// The check of the path of the arm `arm` from where it stands through
    /// `waypoints`.
    fn path_of(arm: ArmId, waypoints: &[[f64; ARM_DOF]]) -> check_joint_path::RequestData {
        check_joint_path::RequestData {
            arms: vec![CheckJointPathArmsItem {
                arm_name: arm_name(arm),
                start_joint_positions: Vec::new(),
                waypoints: waypoints
                    .iter()
                    .map(|q| CheckJointPathArmsItemWaypointsItem {
                        joint_positions: q.to_vec(),
                    })
                    .collect(),
            }],
        }
    }

    /// A goal for the arm `arm` of `node`, from where it stands to every joint within
    /// 0.01 of `q`, in the longest time a plan may take.
    fn joint_goal<const N: usize, const D: usize, const K: usize>(
        node: &ANode<N, D, K>,
        arm: ArmId,
        q: &[f64; N],
    ) -> GoalRequestData {
        GoalRequestData {
            arms: vec![GoalArmsItem {
                arm_name: node.arms[arm].name.clone(),
                start_joint_positions: Vec::new(),
            }],
            goal_joint_constraints: node.arms[arm]
                .joint_names
                .iter()
                .zip(q)
                .map(|(name, &position)| GoalGoalJointConstraintsItem {
                    joint_name: name.clone(),
                    joint_position: position,
                    tolerance_above: 0.01,
                    tolerance_below: 0.01,
                })
                .collect(),
            goal_position_constraints: Vec::new(),
            path_orientation_constraints: Vec::new(),
            goal_orientation_constraints: Vec::new(),
            planner: Planner::RrtConnect.name().to_string(),
            refiner: Refiner::None.name().to_string(),
            allowed_planning_time_s: crate::request::MAX_PLANNING_TIME_S,
        }
    }

    /// The arm on `arm` at Ready with its elbow at `angle`.
    fn elbow_at(arm: ArmId, angle: f64) -> [f64; ARM_DOF] {
        let mut q = ready(arm);
        q[3] = angle;
        q
    }

    // The right arm is checked and planned at its own joint positions, the left arm held
    // at its own: from both arms at Ready, the right elbow's bend passes its check and
    // plans. The hands touch with each arm at the other arm's Ready joint positions.
    #[test]
    fn the_right_arm_checks_and_plans_at_its_own_joint_positions() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let bent = elbow_at(RIGHT, 1.3);
        let checked = check(&node, &path_of(RIGHT, &[bent]), an_hour_on()).expect("an answer");
        assert!(
            checked.clear && checked.clear_waypoints == 1,
            "the right elbow's bend: {checked:?}"
        );
        let taken = admit(&node, &joint_goal(&node, RIGHT, &bent)).expect("the goal is taken");
        let (_, arms, _) =
            plan(&node, &taken, &AtomicBool::new(false)).expect("a path of the right arm");
        let [right] = arms.as_slice() else {
            panic!("the answer holds the one arm the goal names: {arms:?}");
        };
        assert_eq!(right.arm_name, "right_arm");
        assert_eq!(right.start_joint_positions, ready(RIGHT).to_vec());
        let last = &right.waypoints.last().expect("a waypoint").joint_positions;
        assert!(
            (0..ARM_DOF).all(|j| (last[j] - bent[j]).abs() <= 0.01 + 1e-9),
            "the path ends at {last:?}, not within 0.01 of {bent:?}"
        );
    }

    // The other arm stands where it was measured. The left hand's reach across to the
    // middle passes with the right arm at Ready; with the right shoulder measured swung
    // in, 0.1 rad in place of Ready's 0.4, the right forearm stands in the way, and the
    // path fails on its run from the start, through the robot's own body alone, the
    // map empty.
    #[test]
    fn a_path_keeps_clear_of_the_other_arm_where_it_was_measured() {
        let node = started(&parameters(), false);
        measure_at(&node, after(0), still());
        let across = path_of(LEFT, &[[-0.35, -0.2, 1.38, 1.3, 0.0, 0.0, 0.0]]);
        let passing = check(&node, &across, an_hour_on()).expect("an answer");
        assert!(
            passing.clear && passing.clear_waypoints == 1,
            "the reach across with the right arm at Ready: {passing:?}"
        );
        let mut swung_in = ready(RIGHT);
        swung_in[1] = 0.1;
        let measured = Measured {
            arms: PerArm::new([ready(LEFT), swung_in]),
            ..still()
        };
        measure_at(&node, after(100), measured);
        let blocked = check(&node, &across, an_hour_on()).expect("an answer");
        assert!(
            !blocked.clear
                && blocked.clear_waypoints == 0
                && blocked.reason.starts_with("on the run from the start, ")
                && blocked
                    .reason
                    .contains("the robot's own links and what they carry come"),
            "the reach across with the right shoulder swung in: {blocked:?}"
        );
    }

    /// A check of the arms of `paths`, in their order, each through its waypoints from
    /// where it stands.
    fn paths_of(paths: &[(ArmId, &[[f64; ARM_DOF]])]) -> check_joint_path::RequestData {
        check_joint_path::RequestData {
            arms: paths
                .iter()
                .flat_map(|(arm, waypoints)| path_of(*arm, waypoints).arms)
                .collect(),
        }
    }

    /// A goal of the arms of `goals`, in their order, each to its joints, and of every arm
    /// of `held` with no constraint.
    fn goal_of(node: &Node, goals: &[(ArmId, [f64; ARM_DOF])], held: &[ArmId]) -> GoalRequestData {
        let mut goal = joint_goal(node, goals[0].0, &goals[0].1);
        for (arm, q) in &goals[1..] {
            let other = joint_goal(node, *arm, q);
            goal.arms.extend(other.arms);
            goal.goal_joint_constraints
                .extend(other.goal_joint_constraints);
        }
        goal.arms.extend(held.iter().map(|arm| GoalArmsItem {
            arm_name: arm_name(*arm),
            start_joint_positions: Vec::new(),
        }));
        goal
    }

    /// Whether `arm` of a plan's answer ends within 0.01 of `q` in every joint.
    fn ends_at(arm: &PlanJointPathResultArmsItem, q: &[f64; ARM_DOF]) -> bool {
        let last = &arm.waypoints.last().expect("a waypoint").joint_positions;
        (0..ARM_DOF).all(|j| (last[j] - q[j]).abs() <= 0.01 + 1e-9)
    }

    // A goal of both arms, the right named first, plans both together: the answer holds
    // the right arm and then the left, each from Ready to its goal, with as many
    // waypoints as the other.
    #[test]
    fn a_plan_of_both_arms_answers_them_in_the_goals_order() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let (left, right) = (elbow_at(LEFT, 1.3), elbow_at(RIGHT, 1.3));
        let taken = admit(&node, &goal_of(&node, &[(RIGHT, right), (LEFT, left)], &[]))
            .expect("the goal is taken");
        let (_, arms, _) = plan(&node, &taken, &AtomicBool::new(false)).expect("a path of both");
        let names: Vec<&str> = arms.iter().map(|arm| arm.arm_name.as_str()).collect();
        assert_eq!(names, ["right_arm", "left_arm"]);
        assert_eq!(arms[0].waypoints.len(), arms[1].waypoints.len());
        assert_eq!(arms[0].start_joint_positions, ready(RIGHT).to_vec());
        assert_eq!(arms[1].start_joint_positions, ready(LEFT).to_vec());
        assert!(
            ends_at(&arms[0], &right) && ends_at(&arms[1], &left),
            "{arms:?}"
        );
    }

    // An arm the goal names with no constraint stays where it starts: each of its
    // waypoints is its start, as many as the moving arm's.
    #[test]
    fn an_arm_with_no_constraint_holds_its_start_at_every_waypoint() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let right = elbow_at(RIGHT, 1.3);
        let taken =
            admit(&node, &goal_of(&node, &[(RIGHT, right)], &[LEFT])).expect("the goal is taken");
        let (_, arms, _) = plan(&node, &taken, &AtomicBool::new(false)).expect("a path");
        let [moving, held] = arms.as_slice() else {
            panic!("the answer holds both arms: {arms:?}");
        };
        assert_eq!(held.arm_name, "left_arm");
        assert_eq!(moving.waypoints.len(), held.waypoints.len());
        assert!(
            held.waypoints
                .iter()
                .all(|w| w.joint_positions == ready(LEFT).to_vec()),
            "{held:?}"
        );
        assert!(ends_at(moving, &right), "{moving:?}");
    }

    // A check of both arms moves the arms whose waypoints leave where they stand: the
    // right elbow's bend beside a left arm that stays at Ready passes, and so do both
    // elbows' bends at once; each arm swung to the other's Ready brings the hands together,
    // and the check fails on the run from the start, through the robot's own body.
    #[test]
    fn a_check_of_both_arms_keeps_them_apart() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let (left, right) = (elbow_at(LEFT, 1.3), elbow_at(RIGHT, 1.3));
        let beside = check(
            &node,
            &paths_of(&[(LEFT, &[ready(LEFT)]), (RIGHT, &[right])]),
            an_hour_on(),
        )
        .expect("an answer");
        assert!(beside.clear && beside.clear_waypoints == 1, "{beside:?}");
        let both = check(
            &node,
            &paths_of(&[(RIGHT, &[right]), (LEFT, &[left])]),
            an_hour_on(),
        )
        .expect("an answer");
        assert!(both.clear && both.clear_waypoints == 1, "{both:?}");
        let crossed = check(
            &node,
            &paths_of(&[(LEFT, &[ready(RIGHT)]), (RIGHT, &[ready(LEFT)])]),
            an_hour_on(),
        )
        .expect("an answer");
        assert!(
            !crossed.clear
                && crossed.clear_waypoints == 0
                && crossed
                    .reason
                    .contains("the robot's own links and what they carry come"),
            "{crossed:?}"
        );
    }

    // An arm whose every waypoint is its start stands still beside an arm that moves: its
    // pairs with the torso are not checked. With its third joint turned up from Ready until
    // its gripper stands 2 cm from the torso, half the clearance, the left arm standing
    // there beside the right elbow's bend passes; checked alone, every arm standing still,
    // it moves and falls short of the clearance at its waypoint.
    #[test]
    fn an_arm_that_stays_at_its_start_beside_a_moving_one_is_not_checked() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let mut model = node.own.model.clone();
        let right = ready(RIGHT);
        let raised = |turn: f64| {
            let mut q = ready(LEFT);
            q[2] = turn;
            q
        };
        let mut gripper_to_torso = |turn: f64| -> f64 {
            model
                .min_distance_of_chain(LEFT.place(), &[raised(turn), right])
                .expect("a finite configuration")
                .distance
        };
        let (mut apart, mut near) = (
            ready(LEFT)[2],
            node.arms[LEFT].geometry.chain().limits()[2].hi,
        );
        for _ in 0..60 {
            let middle = (apart + near) / 2.0;
            if gripper_to_torso(middle) > 0.02 {
                apart = middle;
            } else {
                near = middle;
            }
        }
        let left = raised(apart);
        let nearest = model
            .min_distance_of_chain(LEFT.place(), &[left, right])
            .expect("a finite configuration");
        assert_eq!(
            (nearest.link_a, nearest.link_b),
            ("openarm_body_link0", "openarm_left_ee_link1"),
            "the gripper meets the torso"
        );
        let held_by = |arm: ArmId, start: [f64; ARM_DOF], waypoint: [f64; ARM_DOF]| {
            let mut path = path_of(arm, &[waypoint]).arms;
            path[0].start_joint_positions = start.to_vec();
            path
        };
        let beside = check(
            &node,
            &check_joint_path::RequestData {
                arms: [
                    held_by(LEFT, left, left),
                    held_by(RIGHT, right, elbow_at(RIGHT, 1.3)),
                ]
                .concat(),
            },
            an_hour_on(),
        )
        .expect("an answer");
        assert!(beside.clear && beside.clear_waypoints == 1, "{beside:?}");
        let alone = check(
            &node,
            &check_joint_path::RequestData {
                arms: held_by(LEFT, left, left),
            },
            an_hour_on(),
        )
        .expect("an answer");
        assert!(
            !alone.clear && alone.reason.starts_with("at waypoint 1, "),
            "{alone:?}"
        );
    }

    // A plan keeps a copy of the self model for each attempt that runs at once: one for a
    // single attempt, and at most the planning threads, four, for any more.
    #[test]
    fn a_plan_copies_the_self_model_once_for_each_attempt_at_once() {
        let copies = |attempts: u32| {
            self_model_copies(NonZeroU32::new(attempts).expect("an attempt or more")).get()
        };
        assert_eq!(PLANNING_THREADS.get(), 4);
        assert_eq!([1, 3, 4, 5, 9].map(copies), [1, 3, 4, 4, 4]);
    }

    // A stop set before the plan starts ends it stopped, whatever its time: the plan
    // answers no path.
    #[test]
    fn a_set_stop_ends_the_plan_stopped() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let goal = joint_goal(&node, LEFT, &elbow_at(LEFT, 1.3));
        let taken = admit(&node, &goal).expect("the goal is taken");
        assert!(matches!(
            plan(&node, &taken, &AtomicBool::new(true)),
            Err(PlanEnd::Stopped)
        ));
    }

    // A plan takes the planner and the refiner its goal names: rrt_star refined by chomp
    // plans with RRT*, no iteration bound and CHOMP, and rrt_connect with none plans with
    // RRTConnect within the node's iterations and no refiner.
    #[test]
    fn a_plan_takes_the_planner_and_refiner_its_goal_names() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let stop = AtomicBool::new(false);
        let request_of = |planner: Planner, refiner: Refiner| {
            let goal = GoalRequestData {
                planner: planner.name().to_string(),
                refiner: refiner.name().to_string(),
                ..joint_goal(&node, LEFT, &elbow_at(LEFT, 1.3))
            };
            let taken = admit(&node, &goal).expect("the goal is taken");
            let request = plan_request(
                &node.config,
                &taken.query,
                [0.0; ARM_DOF],
                Vec::new(),
                &[],
                an_hour_on(),
                &stop,
            );
            (request.planner, request.refiner, request.max_iterations)
        };
        assert_eq!(
            request_of(Planner::RrtStar, Refiner::Chomp),
            (
                ompl_bridge::Planner::RrtStar,
                Some(motion_planning_core::Refiner::Chomp),
                NonZeroU64::MAX
            )
        );
        assert_eq!(
            request_of(Planner::RrtConnect, Refiner::None),
            (
                ompl_bridge::Planner::RrtConnect,
                None,
                node.config.max_iterations
            )
        );
    }

    // A placement the tree refuses names the kind of its failure: a failed lookup the lookup's,
    // and a value placed past the finite numbers rejected. A refusal of objects names them,
    // then the cause.
    #[test]
    fn a_refused_placement_names_the_kind_of_its_failure() {
        let unknown = PlaceError::Lookup(LookupError::UnknownFrame {
            frame: FrameName::parse("nowhere").expect("a frame name"),
            held: Vec::new(),
        });
        let failure = plan_joint_path::Failure::from(PlacingRefusal::Unplaced(unknown.clone()));
        assert_eq!(
            (failure.kind, failure.message),
            (
                plan_joint_path::FailureKind::UnknownFrame,
                unknown.to_string()
            )
        );
        let two = UnplacedObjects {
            ids: vec!["box".to_string(), "cup".to_string()],
            error: Box::new(unknown.clone()),
        };
        let failure = check_joint_path::Failure::from(PlacingRefusal::from(two));
        assert_eq!(
            (failure.kind, failure.message),
            (
                check_joint_path::FailureKind::UnknownFrame,
                format!("the robot's tree cannot place the objects \"box\" and \"cup\": {unknown}")
            )
        );
        let refused = PlaceError::Value(
            Point::parse([f64::INFINITY, 0.0, 0.0]).expect_err("an infinite coordinate is refused"),
        );
        let failure = apply_collision_objects::Failure::from(PlacingRefusal::Unplaced(refused));
        assert_eq!(failure.kind, apply_collision_objects::FailureKind::Rejected);
    }

    // A stop set before a Cartesian path starts ends it stopped: it answers no path.
    #[test]
    fn a_set_stop_ends_the_cartesian_path_stopped() {
        let node = started(&parameters(), false);
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        let grasp_link = node.arms[LEFT].grasp_link.as_str();
        let left = &node.arms[LEFT];
        let (position, orientation) = pose_arrays(
            &left
                .geometry
                .chain()
                .root_ee_pose(&left.base_at(None), &still().arms[LEFT]),
        );
        let goal = plan_cartesian_path::GoalRequestData {
            arm_name: "left_arm".to_string(),
            start_joint_positions: Vec::new(),
            link_name: grasp_link.to_string(),
            frame: Some(node.frame.to_string()),
            timestamp: None,
            waypoints: vec![plan_cartesian_path::GoalWaypointsItem {
                position: [position[0], position[1], position[2] - 0.05],
                orientation,
            }],
            avoid_collisions: true,
        };
        let taken = on_a_runtime(|| admit_cartesian(&node, &goal)).expect("the goal is taken");
        assert!(matches!(
            cartesian(&node, &taken, &AtomicBool::new(true)),
            Err(PlanEnd::Stopped)
        ));
    }

    // A node with a camera refuses a plan or a check until the map takes in a frame,
    // naming what the map waits on, and after the map is cleared; it refuses one before
    // the arms are measured. A node with no camera needs the arms alone.
    #[test]
    fn a_plan_or_a_check_waits_for_a_frame_and_the_joints() {
        let node = started(&parameters(), true);
        let waiting = |on: &str| {
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: {on}"
            )))
        };
        assert_eq!(snapshot(&node), waiting(AWAITING_FRAME));
        node.wait_on("the depth camera: get_depth_intrinsics: no answer");
        assert_eq!(
            snapshot(&node),
            waiting("the depth camera: get_depth_intrinsics: no answer")
        );
        lock(&node.map).stamp = Some(SystemTime::UNIX_EPOCH);
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(NO_JOINTS.to_string()))
        );
        measure_at(&node, SystemTime::UNIX_EPOCH, still());
        assert_eq!(snapshot(&node), Ok(()));

        let unlinked = started(&parameters(), false);
        measure_at(&unlinked, SystemTime::UNIX_EPOCH, still());
        assert_eq!(snapshot(&unlinked), Ok(()));
    }

    /// The node of SO-101 on a lift, which the lift tests run.
    type Lifted = ANode<5, 5, 1>;

    /// SO-101's one arm.
    const SO101_ARM: ArmId = ArmId::new(0);

    /// SO-101's arm turned to one side of its base, clear of its own links, where the SO-101
    /// harness suite starts its plans.
    const SO101_ASIDE: [f64; 5] = [-0.9, -0.6, 0.9, 0.4, 0.0];

    /// The parameters of the lift tests: the OpenArm launchers' parameters with the
    /// clearance and the padding offset at 0, as SO-101's motion_planner fragment sets them.
    fn so101_parameters() -> Parameters {
        Parameters {
            min_clearance_m: 0.0,
            padding_offset_m: 0.0,
            ..parameters()
        }
    }

    /// The node for SO-101 on a lift, the camera linked or not, on the wall clock, with
    /// lift_state bound when `lift_bound`.
    fn lifted(camera_linked: bool, lift_bound: bool) -> Lifted {
        let model = lifted_so101()
            .model()
            .unwrap_or_else(|error| panic!("SO-101 on a lift: {error}"));
        started_for(
            &so101_parameters(),
            camera_linked,
            NodeClock::wall(),
            model,
            lift_bound,
        )
    }

    /// SO-101's arm at `SO101_ASIDE`, its gripper open, and the lift at `lift`.
    fn aside_on_the_lift(lift: f64) -> Measured<5, 1> {
        Measured {
            arms: PerArm::new([SO101_ASIDE]),
            openings: PerArm::new([1.0]),
            lift: Some(lift),
        }
    }

    /// A lift_states message of the lift at `position`, measured at `at`, at rest.
    fn lift_states_at(at: SystemTime, position: f64) -> lift_states::Message {
        lift_states::Message {
            timestamp: at,
            joint_position: position,
            joint_velocity: 0.0,
        }
    }

    // On a robot whose arms ride a lift, a plan or a check waits for the lift's position as
    // for the arms': refused before limb_states, then, with the arms measured, before
    // lift_states, naming lift_state, and taken once the lift is measured. With lift_state
    // vacant, every plan and check is refused, naming the slot to bind.
    #[test]
    fn a_plan_or_a_check_waits_for_the_lift() {
        let node = lifted(false, true);
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(NO_JOINTS.to_string()))
        );
        let aside = aside_on_the_lift(0.1);
        push_limbs(&node, after(0), &aside.arms, &aside.openings);
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(NO_LIFT.to_string()))
        );
        push_lift(&node, after(0), 0.1);
        assert_eq!(snapshot(&node), Ok(()));

        let vacant = lifted(false, false);
        push_limbs(&vacant, after(0), &aside.arms, &aside.openings);
        assert_eq!(
            snapshot(&vacant),
            Err(Refusal::PreconditionFailed(format!(
                "the arms ride the lift on {SO101_LIFT}, and the launcher leaves the planner's \
                 lift_state vacant; bind lift_state"
            )))
        );
    }

    // On a robot whose arms ride no lift the node reads no lift_states, whether the launcher
    // binds lift_state or not; on one whose arms ride a lift it follows a bound slot, and a
    // vacant one refuses, naming the lift's joint and the slot to bind.
    #[test]
    fn the_lift_slot_follows_the_robots_lift_and_the_binding() {
        assert_eq!(lift_slot(None, false), LiftSlot::Unused);
        assert_eq!(lift_slot(None, true), LiftSlot::Ignored);
        assert_eq!(lift_slot(Some(SO101_LIFT), true), LiftSlot::Followed);
        assert_eq!(
            lift_slot(Some(SO101_LIFT), false),
            LiftSlot::Vacant(format!(
                "the arms ride the lift on {SO101_LIFT}, and the launcher leaves the planner's \
                 lift_state vacant; bind lift_state"
            ))
        );
    }

    // A lift_states message records the lift's position, which plans and checks then hold;
    // one whose position is not finite records nothing.
    #[test]
    fn a_lift_states_message_records_the_lift() {
        let node = lifted(false, true);
        let malformed = LatchedLog::warn("lift_states");
        let aside = aside_on_the_lift(0.2);
        push_limbs(&node, after(1_000), &aside.arms, &aside.openings);
        record_lift(&node, &lift_states_at(after(1_000), 0.2), &malformed);
        assert_eq!(node.latest(), Ok(aside.clone()));
        record_lift(&node, &lift_states_at(after(1_100), f64::NAN), &malformed);
        assert_eq!(node.latest(), Ok(aside));
    }

    // A plan holds the lift where it was last measured when the plan was taken, as MoveIt
    // holds the joints a plan does not name at the planning scene's state: a plan taken
    // after the lift moved from its lowest to its highest starts from the arm's base at the
    // lift's new position, the base risen by the lift's rise, and the grasp-point pose of
    // each of its waypoints follows from its joints on that base; a plan taken before the
    // move keeps the base it was taken on.
    #[test]
    fn a_plan_after_the_lift_moved_starts_from_the_base_where_the_lift_stands() {
        let node = lifted(false, true);
        let [lowest, .., highest] = SO101_LIFT_POSITIONS;
        measure_at(&node, after(0), aside_on_the_lift(lowest));
        let mut turned = SO101_ASIDE;
        turned[0] += 0.2;
        let goal = joint_goal(&node, SO101_ARM, &turned);
        let before = admit(&node, &goal).expect("the goal is taken");
        measure_at(&node, after(100), aside_on_the_lift(highest));
        let after_the_move = admit(&node, &goal).expect("the goal is taken");
        let model = &node.arms[SO101_ARM];
        let risen = after_the_move.snapshot.bases[SO101_ARM]
            .base_in_root()
            .translation
            .vector
            - before.snapshot.bases[SO101_ARM]
                .base_in_root()
                .translation
                .vector;
        assert!(
            (risen - Vector3::z() * (highest - lowest)).norm() < 1e-12,
            "the base rose by {risen}"
        );
        for (taken, lift) in [(&before, lowest), (&after_the_move, highest)] {
            assert_eq!(taken.snapshot.bases[SO101_ARM], model.base_at(Some(lift)));
            let (_, arms, _) = plan(&node, taken, &AtomicBool::new(false)).expect("a path");
            let [planned] = arms.as_slice() else {
                panic!("the answer holds the one arm: {arms:?}");
            };
            assert_eq!(planned.start_joint_positions, SO101_ASIDE.to_vec());
            for waypoint in &planned.waypoints {
                let q: [f64; 5] = waypoint
                    .joint_positions
                    .as_slice()
                    .try_into()
                    .expect("a position for each joint");
                let on_the_lift = model
                    .geometry
                    .chain()
                    .root_ee_pose(&model.base_at(Some(lift)), &q);
                assert_eq!(
                    (waypoint.position, waypoint.orientation),
                    pose_arrays(&on_the_lift),
                    "a waypoint of the plan at lift {lift}"
                );
            }
        }
    }

    // The map cuts the robot out of a frame where the lift stood at its stamp: the middle of
    // a piece of SO-101's base link, which the lift carries, and of its shoulder link, which
    // the arm's base on the lift carries, as the self model places them with the lift at a
    // position, lie inside the robot cut out with the lift there; where they stand with the
    // lift at its lowest lies outside the robot cut out with the lift at its highest.
    #[test]
    fn the_robot_is_cut_out_where_the_lift_stood() {
        let node = lifted(false, true);
        let unpadded = Padding::new(1.0, 0.0).expect("the padding that grows nothing");
        let holds = |lift: f64, point: &Point3<f64>| {
            let fingers = riders_of_the_arms(&node.own, &node.arms).expect("the arm's fingers");
            let held = lock(&node.scene);
            robot_mask(
                &node.arms,
                &node.body,
                &aside_on_the_lift(lift),
                &fingers,
                &held.scene,
                unpadded,
            )
            .placed()
            .iter()
            .any(|part| part.contains(point))
        };
        let [lowest, .., highest] = SO101_LIFT_POSITIONS;
        for link in ["base_link", "shoulder_link"] {
            let middle = |lift: f64| piece_middle(&node.own, &SO101_ASIDE, lift, link);
            for lift in SO101_LIFT_POSITIONS {
                let point = middle(lift);
                assert!(holds(lift, &point), "{link}'s {point} at lift {lift}");
            }
            let low = middle(lowest);
            assert!(
                !holds(highest, &low),
                "{link}'s {low} at lift {lowest}, inside the robot at lift {highest}"
            );
        }
    }

    // On a robot whose arms ride a lift, a frame waits for the lift's position at its stamp as
    // for the arms': with the arms measured past the frame and the lift short of it, the frame
    // waits, a refusal naming how far the newest lift_states message lags it, and it comes once
    // the lift's position reaches it.
    #[test]
    fn a_frame_waits_for_the_lift_at_its_stamp() {
        let node = Arc::new(lifted(true, true));
        let aside = aside_on_the_lift(0.1);
        push_limbs(&node, after(1_000), &aside.arms, &aside.openings);
        push_lift(&node, after(900), 0.1);
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 950);
        assert_eq!(given(&mut waiting), None, "the frame 50 ms past the lift");
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: a depth frame waits for the joint positions at its stamp, 50ms \
                 after the newest lift_states message"
            )))
        );
        push_lift(&node, after(1_000), 0.1);
        assert_eq!(given(&mut waiting), Some(after(950)));
    }

    // A lift_states message stamped before the newest, as after a clock that stepped back,
    // restarts the history and clears the map, as a limb_states message does.
    #[test]
    fn a_lift_that_steps_back_clears_the_map() {
        let node = lifted(false, true);
        for ms in (0..=2_000).step_by(100) {
            measure_at(&node, after(ms), aside_on_the_lift(0.1));
        }
        lock(&node.map).stamp = Some(after(1_000));
        push_lift(&node, after(500), 0.1);
        assert_eq!(lock(&node.map).stamp, None);
        assert_eq!(node.restarts.load(Ordering::SeqCst), 1);
    }

    // An attach and a detach place the grasp link on the arm's base where the lift's newest
    // measured position holds it: an object attached with the lift at its lowest and
    // detached with the lift at its highest, the arm still, stands risen by the lift's rise.
    #[test]
    fn an_object_detached_after_the_lift_rose_stands_risen_with_it() {
        let node = lifted(false, true);
        let [lowest, .., highest] = SO101_LIFT_POSITIONS;
        measure_at(&node, after(0), aside_on_the_lift(lowest));
        let box_in_the_robot_frame = ApplyCollisionObjectsObjectsItem {
            frame: Some(node.frame.to_string()),
            ..cube("add", "box", BESIDE)
        };
        on_a_runtime(|| apply_objects(&node, &objects(vec![box_in_the_robot_frame])))
            .map_err(refused)
            .expect("added");
        let attach = apply_attached_collision_object::RequestData {
            object_id: "box".to_string(),
            link_name: node.arms[SO101_ARM].grasp_link.to_string(),
            touch_links: Vec::new(),
            operation: "attach".to_string(),
        };
        on_a_runtime(|| apply_attachment(&node, &attach))
            .map_err(refused)
            .expect("attached");
        measure_at(&node, after(100), aside_on_the_lift(highest));
        let detach = apply_attached_collision_object::RequestData {
            operation: "detach".to_string(),
            ..attach
        };
        on_a_runtime(|| apply_attachment(&node, &detach))
            .map_err(refused)
            .expect("detached");
        let standing = lock(&node.scene)
            .scene
            .standing_pose("box")
            .expect("the detached box stands in the scene");
        let risen = Vector3::from(BESIDE) + Vector3::z() * (highest - lowest);
        assert!(
            (standing.translation.vector - risen).norm() < 1e-12,
            "the box stands at {}",
            standing.translation.vector
        );
    }

    // A Cartesian path that checks no collisions starts from the arm's base where the lift's
    // newest measured position holds it.
    #[test]
    fn a_cartesian_path_starts_from_the_base_where_the_lift_stands() {
        let node = lifted(false, true);
        let [.., highest] = SO101_LIFT_POSITIONS;
        measure_at(&node, after(0), aside_on_the_lift(highest));
        let arm = &node.arms[SO101_ARM];
        let base = arm.base_at(Some(highest));
        let (position, orientation) =
            pose_arrays(&arm.geometry.chain().root_ee_pose(&base, &SO101_ASIDE));
        let goal = plan_cartesian_path::GoalRequestData {
            arm_name: arm.name.clone(),
            start_joint_positions: Vec::new(),
            link_name: arm.grasp_link.to_string(),
            frame: Some(node.frame.to_string()),
            timestamp: None,
            waypoints: vec![plan_cartesian_path::GoalWaypointsItem {
                position: [position[0], position[1], position[2] - 0.01],
                orientation,
            }],
            avoid_collisions: false,
        };
        let taken = on_a_runtime(|| admit_cartesian(&node, &goal)).expect("the goal is taken");
        assert_eq!(taken.bases[SO101_ARM], base);
    }

    /// The instant `ms` milliseconds after the epoch.
    fn after(ms: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + Duration::from_millis(ms)
    }

    /// A node with a camera, both arms measured every 100 ms from `from_ms` to `to_ms`.
    fn measured_node(from_ms: u64, to_ms: u64) -> Arc<Node> {
        let node = Arc::new(started(&parameters(), true));
        measure(&node, from_ms, to_ms);
        node
    }

    /// Records `measured` in the history of `node` at `at`, as a limb_states message and, on a
    /// robot whose arms ride a lift, a lift_states message of that stamp record it.
    fn measure_at<const N: usize, const D: usize, const K: usize>(
        node: &ANode<N, D, K>,
        at: SystemTime,
        measured: Measured<N, K>,
    ) {
        push_limbs(node, at, &measured.arms, &measured.openings);
        if let Some(lift) = measured.lift {
            push_lift(node, at, lift);
        }
    }

    /// Both arms of `node` measured every 100 ms from `from_ms` to `to_ms`.
    fn measure(node: &Node, from_ms: u64, to_ms: u64) {
        for ms in (from_ms..=to_ms).step_by(100) {
            measure_at(node, after(ms), still());
        }
    }

    /// The frame of the one-pixel camera of `intake`.
    const CAMERA_FRAME: &str = "chest_optical_frame";

    /// The intake of `node` from a camera of one pixel, which sees along its optical axis.
    fn intake(node: Arc<Node>) -> Intake<ARM_DOF, DUAL_DOF, ARMS> {
        let lens = Pinhole::parse(&Intrinsics {
            width: 1,
            height: 1,
            fx: 1.0,
            fy: 1.0,
            cx: 0.0,
            cy: 0.0,
            distortion_model: "none",
            distortion: &[],
        })
        .expect("a pinhole model");
        Intake::new(
            node,
            DepthStream {
                geometry: depth_camera::DepthCamera {
                    lens,
                    depth_model: DepthModel::Z,
                    frame: FrameName::parse(CAMERA_FRAME).expect("a frame name"),
                    depth_in_color: Transform::IDENTITY,
                    align_mode: "depth_to_color".to_string(),
                },
                depth_unit: 0.001,
            },
        )
    }

    /// Takes `frame`, its camera's color optical frame at `camera` in the robot frame, the
    /// map's frame of a fixed robot, into `intake` as take_frames does once the robot's tree
    /// places the camera at the frame's stamp.
    fn take_frame(
        intake: &mut Intake<ARM_DOF, DUAL_DOF, ARMS>,
        frame: &depth_stream::Message,
        camera: &Transform,
    ) {
        let placed = PlacedFrame {
            color_in_map: *camera,
            robot_in_map: Isometry3::identity(),
            stamp: Stamp::from_time(frame.header.timestamp).expect("a frame's stamp"),
            odometry_start: OdometryStart::Unmoved,
        };
        on_a_runtime(|| intake.take(frame, &placed));
    }

    /// The node for an OpenArm v2 from `params`, the camera not linked, on the wall clock, with a
    /// publisher of the robot's tree bound, whose messages the test takes into the tree.
    fn started_with_a_bound_tree(params: &Parameters) -> Node {
        Node {
            tree_bound: true,
            ..started(params, false)
        }
    }

    /// Takes into the tree of `node`, from the publisher `instance`, the robot frame at odom's
    /// origin at 1 s: a second publisher of that place breaks the tree.
    fn robot_in_odom(node: &Node, instance: &str) {
        let robot = node.frame.as_str();
        place_in_tree(
            node,
            instance,
            ("odom", robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
    }

    /// A place on the floor: a position, and a heading about z (rad).
    #[derive(Clone, Copy)]
    struct FloorPose {
        position: [f64; 3],
        heading: f64,
    }

    impl FloorPose {
        const ORIGIN: Self = Self {
            position: [0.0; 3],
            heading: 0.0,
        };

        fn isometry(self) -> Isometry3<f64> {
            let [x, y, z] = self.position;
            Isometry3::from_parts(
                Translation3::new(x, y, z),
                UnitQuaternion::from_axis_angle(&Vector3::z_axis(), self.heading),
            )
        }
    }

    /// Takes into the tree of `node`, from the publisher `instance`, the frame `child` at
    /// `placed` in `parent` at `at`, in the start `start` of the publisher's transforms.
    fn place_in_tree(
        node: &Node,
        instance: &str,
        (parent, child): (&str, &str),
        at: SystemTime,
        placed: FloorPose,
        start: SystemTime,
    ) {
        let publisher = frame_tree::Publisher {
            core_node: "core".into(),
            instance_id: instance.into(),
        };
        let (position, orientation) = pose_arrays(&placed.isometry());
        let message = frame_tree::MovingMessage {
            timestamp: at,
            transforms: vec![frame_tree::TransformRecord::new(
                parent,
                child,
                position,
                orientation,
            )],
            start_timestamp: start,
        };
        node.tree.take_moving(&publisher, &message).expect("taken");
    }

    /// A node with its tree bound, measured at 1 s, whose planning scene holds the box `box` in
    /// odom, where the tree's publisher `base` places the robot frame. A lookup does not wait.
    fn holding_a_box_in_odom() -> Node {
        let no_wait = Parameters {
            lookup_timeout_s: 0.0,
            ..parameters()
        };
        let node = started_with_a_bound_tree(&no_wait);
        measure_at(&node, after(1_000), still());
        robot_in_odom(&node, "base");
        let in_odom = ApplyCollisionObjectsObjectsItem {
            frame: Some("odom".to_string()),
            ..cube("add", "box", BESIDE)
        };
        applied(&node, &objects(vec![in_odom])).expect("added");
        node
    }

    /// `holding_a_box_in_odom`'s node, where its tree places nothing: a second publisher holds
    /// the robot frame's place in odom too.
    fn holding_an_object_the_tree_cannot_place() -> Node {
        let node = holding_a_box_in_odom();
        robot_in_odom(&node, "another_base");
        node
    }

    /// A frame of the one-pixel camera, taken at `at`, that sees nothing.
    fn frame_at(at: SystemTime) -> depth_stream::Message {
        depth_stream::Message {
            header: depth_stream::MessageHeader {
                timestamp: at,
                frame: CAMERA_FRAME.to_string(),
                capture_index: 0,
                align_mode: "depth_to_color".to_string(),
            },
            encoding: "z16".to_string(),
            width: 1,
            height: 1,
            data: vec![0, 0],
        }
    }

    /// A frame of the one-pixel camera, taken at `at`, that sees a point `depth_mm`
    /// millimeters along its optical axis.
    fn frame_seeing(at: SystemTime, depth_mm: u16) -> depth_stream::Message {
        depth_stream::Message {
            data: depth_mm.to_le_bytes().to_vec(),
            ..frame_at(at)
        }
    }

    // A frame whose frame the tree cannot place yet waits for it: a newer frame that
    // arrives meanwhile takes its place, and the camera's transform of the frame's stamp
    // places it. With no wait left, the tree's failure names the frame and the lookup's
    // failure kind: extrapolation past the camera's stamps, and unknown_frame for a frame
    // the tree does not hold.
    #[tokio::test]
    async fn a_frame_waits_for_the_tree_until_a_newer_frame_replaces_it_or_its_frame_is_placed() {
        let waiting_long = Parameters {
            lookup_timeout_s: 60.0,
            ..parameters()
        };
        let node = started(&waiting_long, true);
        let publisher = frame_tree::Publisher {
            core_node: "core".into(),
            instance_id: "init_inst".into(),
        };
        let camera_at = |seconds: u64| frame_tree::MovingMessage {
            timestamp: after(seconds * 1_000),
            transforms: vec![frame_tree::TransformRecord {
                frame: node.frame.to_string(),
                child_frame: CAMERA_FRAME.into(),
                position: [0.5, 0.0, 1.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }],
            start_timestamp: after(1),
        };
        node.tree
            .take_moving(&publisher, &camera_at(1))
            .expect("taken");
        let (newest, mut arrivals) = watch::channel::<Newest>(None);
        let frame = frame_at(after(2_000));

        let replaced = tokio::spawn({
            let newest = newest.clone();
            async move { newest.send_replace(Some(Arc::new(frame_at(after(3_000))))) }
        });
        let placing = place_camera(&node, &frame, &mut arrivals).await;
        replaced.await.expect("the newer frame is sent");
        assert!(matches!(placing, Placing::Replaced));

        let placed = tokio::join!(place_camera(&node, &frame, &mut arrivals), async {
            node.tree
                .take_moving(&publisher, &camera_at(2))
                .expect("taken")
        },)
        .0;
        let Placing::Placed(PlacedFrame {
            color_in_map: pose, ..
        }) = placed
        else {
            panic!("the camera's transform of 2 s places the frame");
        };
        assert_eq!(pose.position(), [0.5, 0.0, 1.0]);
        assert_eq!(pose.orientation(), frame_tree::UnitQuaternion::IDENTITY);

        let at_once = started(
            &Parameters {
                lookup_timeout_s: 0.0,
                ..parameters()
            },
            true,
        );
        at_once
            .tree
            .take_moving(&publisher, &camera_at(1))
            .expect("taken");
        let failed = |frame: depth_stream::Message| {
            let mut arrivals = arrivals.clone();
            let at_once = &at_once;
            async move {
                match place_camera(at_once, &frame, &mut arrivals).await {
                    Placing::Failed(reason) => reason,
                    _ => panic!("the tree holds the camera at 1 s alone"),
                }
            }
        };
        let late = failed(frame_at(after(9_000))).await;
        assert!(
            late.starts_with(&format!(
                "the robot's tree places no frame {CAMERA_FRAME} in {} at its stamp: \
                 extrapolation: ",
                at_once.frame
            )),
            "{late}"
        );
        let unknown = failed(depth_stream::Message {
            header: depth_stream::MessageHeader {
                frame: "head_optical_frame".to_string(),
                ..frame_at(after(1_000)).header
            },
            ..frame_at(after(1_000))
        })
        .await;
        assert!(
            unknown.starts_with(&format!(
                "the robot's tree places no frame head_optical_frame in {} at its stamp: \
                 unknown_frame: no transform of the tree names the frame head_optical_frame",
                at_once.frame
            )),
            "{unknown}"
        );
    }

    // A depth frame of another alignment or another frame than the camera's geometry
    // describes is no frame of the description, the reason naming both.
    #[test]
    fn a_frame_of_another_frame_or_alignment_than_the_geometry_describes_is_named() {
        let camera = intake(Arc::new(started(&parameters(), true))).camera;
        let header = || frame_at(after(0)).header;
        assert_eq!(camera.admits(&header()), Ok(()));
        let elsewhere = depth_stream::MessageHeader {
            frame: "head_optical_frame".to_string(),
            ..header()
        };
        assert_eq!(
            camera.admits(&elsewhere).map_err(|e| e.to_string()),
            Err(
                "the depth frames name the frame \"head_optical_frame\", and the camera's \
                 geometry places the depth stream in \"chest_optical_frame\""
                    .to_string()
            )
        );
        let unaligned = depth_stream::MessageHeader {
            align_mode: "none".to_string(),
            ..header()
        };
        assert_eq!(
            camera.admits(&unaligned).map_err(|e| e.to_string()),
            Err(
                "the depth frames carry align_mode \"none\", and the camera's geometry \
                 describes \"depth_to_color\""
                    .to_string()
            )
        );
    }

    /// The stamp of the newest frame the map of `node` holds.
    fn map_stamp(node: &Node) -> Option<SystemTime> {
        lock(&node.map).stamp
    }

    // Once the map takes in a frame, the frame half a frame interval after it came
    // recently and the one a whole frame interval after it did not; before any frame, none
    // did.
    #[test]
    fn a_frame_within_a_frame_interval_of_the_last_one_taken_came_recently() {
        let node = measured_node(0, 2_000);
        let interval = node.config.frame_interval;
        let first = after(1_000);
        let mut intake = intake(node.clone());
        assert!(!intake.took_recently(first), "no frame taken yet");
        take_frame(&mut intake, &frame_at(first), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(first));
        assert!(intake.took_recently(first + interval / 2));
        assert!(!intake.took_recently(first + interval));
        assert!(
            !intake.took_recently(first - interval / 2),
            "a frame stamped before the last one"
        );
    }

    /// The waiting frames of `node`'s depth frames, which the sender gives, and of its
    /// joint positions.
    fn waiting_frames<const N: usize, const D: usize, const K: usize>(
        node: &Arc<ANode<N, D, K>>,
    ) -> (watch::Sender<Newest>, WaitingFrames<N, D, K>) {
        let (newest, frames) = watch::channel::<Newest>(None);
        (newest, WaitingFrames::new(node.clone(), frames))
    }

    /// Sends the frame of the one-pixel camera taken `ms` milliseconds after the epoch.
    fn send_frame(newest: &watch::Sender<Newest>, ms: u64) {
        newest.send_replace(Some(Arc::new(frame_at(after(ms)))));
    }

    /// The stamp of the frame `waiting` gives now; `None` while every frame waits.
    fn given<const N: usize, const D: usize, const K: usize>(
        waiting: &mut WaitingFrames<N, D, K>,
    ) -> Option<SystemTime> {
        let mut context = Context::from_waker(Waker::noop());
        match std::pin::pin!(waiting.next()).poll(&mut context) {
            Poll::Ready(frame) => Some(frame.expect("the frames' follower runs").header.timestamp),
            Poll::Pending => None,
        }
    }

    // A frame that arrives before the joint positions at its stamp waits for them. Of the
    // frames that wait, the newest whose stamp the joint positions reach comes: the newest
    // frame, the ones before it dropped, or else the oldest, the newest then waiting on its
    // own.
    #[test]
    fn the_newest_frame_whose_joints_are_measured_comes() {
        let node = measured_node(0, 1_000);
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 1_050);
        assert_eq!(given(&mut waiting), None, "the frame 50 ms past the joints");
        send_frame(&newest, 1_150);
        send_frame(&newest, 1_250);
        measure_at(&node, after(1_300), still());
        assert_eq!(given(&mut waiting), Some(after(1_250)));
        assert_eq!(
            given(&mut waiting),
            None,
            "the frames before it are dropped"
        );

        send_frame(&newest, 1_350);
        assert_eq!(given(&mut waiting), None, "the frame 50 ms past the joints");
        send_frame(&newest, 1_450);
        measure_at(&node, after(1_400), still());
        assert_eq!(given(&mut waiting), Some(after(1_350)));
        assert_eq!(
            given(&mut waiting),
            None,
            "the newest frame waits on its own"
        );
        measure_at(&node, after(1_500), still());
        assert_eq!(given(&mut waiting), Some(after(1_450)));
    }

    // While a frame waits for the joint positions at its stamp, a refusal names it and how
    // far the newest limb_states message lags it, or that none has arrived.
    #[test]
    fn a_refusal_names_the_frame_that_waits_for_its_joints() {
        let waiting_on = |on: &str| {
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: a depth frame waits for the joint positions at its stamp, {on}"
            )))
        };
        let node = measured_node(0, 1_000);
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 1_050);
        assert_eq!(given(&mut waiting), None);
        assert_eq!(
            snapshot(&node),
            waiting_on("50ms after the newest limb_states message")
        );

        let unmeasured = Arc::new(started(&parameters(), true));
        let (newest, mut waiting) = waiting_frames(&unmeasured);
        send_frame(&newest, 1_050);
        assert_eq!(given(&mut waiting), None);
        assert_eq!(
            snapshot(&unmeasured),
            waiting_on("and no limb_states message has arrived")
        );
    }

    // The map's waiting reason follows what it waits on: a frame that waits for its joint
    // positions; the next frame once that frame is handed to the intake, which drops it as
    // taken before a clear; and the next frame once a clock that steps back drops the frame
    // that waits.
    #[test]
    fn the_waiting_reason_follows_what_the_map_waits_on() {
        let waiting_on = |on: String| {
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: {on}"
            )))
        };
        let joints_after = |lag: &str| {
            waiting_on(format!(
                "a depth frame waits for the joint positions at its stamp, {lag} after the newest limb_states message"
            ))
        };
        let node = measured_node(0, 1_000);
        let mut intake = intake(node.clone());
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 1_050);
        assert_eq!(given(&mut waiting), None);
        assert_eq!(snapshot(&node), joints_after("50ms"));
        measure_at(&node, after(1_100), still());
        clear(&node);
        assert_eq!(given(&mut waiting), Some(after(1_050)));
        take_frame(&mut intake, &frame_at(after(1_050)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), None, "the frame taken before the clear");
        assert_eq!(snapshot(&node), waiting_on(AWAITING_FRAME.to_string()));

        send_frame(&newest, 1_250);
        assert_eq!(given(&mut waiting), None);
        assert_eq!(snapshot(&node), joints_after("150ms"));
        measure_at(&node, after(500), still());
        assert_eq!(given(&mut waiting), None, "the frame of the clock before");
        assert_eq!(snapshot(&node), waiting_on(AWAITING_FRAME.to_string()));
    }

    // A limb_states message stamped before the newest, as after a clock that stepped back,
    // restarts the history and clears the map at its stamp: the map waits on its next
    // frame, a frame stamped at or before the restart marks nothing, a later one fills the
    // map, and a frame that waited for joint positions on the clock before is dropped.
    #[test]
    fn a_clock_that_steps_back_clears_the_map() {
        let node = measured_node(0, 2_000);
        let mut intake = intake(node.clone());
        take_frame(&mut intake, &frame_at(after(1_000)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(1_000)));
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 2_050);
        assert_eq!(given(&mut waiting), None);

        let malformed = LatchedLog::warn("limb_states");
        record(
            &node,
            &limb_states_at(after(500), ready(LEFT), ready(RIGHT), &[1.0, 1.0]),
            &malformed,
        );
        assert_eq!(map_stamp(&node), None);
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: {AWAITING_FRAME}"
            )))
        );
        measure(&node, 600, 2_100);
        assert_eq!(given(&mut waiting), None, "the frame of the clock before");
        take_frame(&mut intake, &frame_at(after(500)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), None, "the frame at the restart");
        take_frame(&mut intake, &frame_at(after(700)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(700)));
    }

    // A cancel that comes before the plan answers sets the stop: the plan, which answers
    // whether its stop is set once it is asked again, answers true. A plan that answers
    // first is taken with no stop set.
    #[tokio::test]
    async fn a_cancel_sets_the_stop_of_the_plan() {
        let stop = AtomicBool::new(false);
        let mut polled = false;
        let stopped_once_asked = std::future::poll_fn(|context| {
            if !polled {
                polled = true;
                context.waker().wake_by_ref();
                return Poll::Pending;
            }
            Poll::Ready(stop.load(Ordering::SeqCst))
        });
        assert!(answer_or_stop(stopped_once_asked, std::future::ready(()), &stop).await);

        let unstopped = AtomicBool::new(false);
        assert_eq!(
            answer_or_stop(
                std::future::ready("a path"),
                std::future::pending(),
                &unstopped
            )
            .await,
            "a path"
        );
        assert!(!unstopped.load(Ordering::SeqCst));
    }

    // While limb_states lags the camera by more than a frame interval, frames still come:
    // each newer frame arrives before the joint positions at the frame before it, and that
    // frame comes once they arrive.
    #[test]
    fn frames_come_while_the_joints_lag_behind_them() {
        let node = measured_node(0, 1_000);
        let (newest, mut waiting) = waiting_frames(&node);
        send_frame(&newest, 1_100);
        assert_eq!(
            given(&mut waiting),
            None,
            "the frame 100 ms past the joints"
        );
        let taken: Vec<_> = (1..=5)
            .filter_map(|k| {
                send_frame(&newest, 1_100 + 100 * k);
                measure_at(&node, after(1_050 + 100 * k), still());
                given(&mut waiting)
            })
            .collect();
        assert_eq!(taken, [1_100, 1_200, 1_300, 1_400, 1_500].map(after));
    }

    /// Where each finger of `model` hangs in its link's frame, on the arms of `node`.
    fn finger_offsets(node: &Node, own: &OwnBody<ARM_DOF, ARMS>) -> Vec<Isometry3<f64>> {
        riders_of_the_arms(own, &node.arms)
            .expect("the arms' fingers")
            .into_iter()
            .flatten()
            .map(|finger| finger.offset)
            .collect()
    }

    /// A limb_states message of both arms at `left` and `right`, measured at `at`, its
    /// grippers at `openings`.
    fn limb_states_at(
        at: SystemTime,
        left: [f64; ARM_DOF],
        right: [f64; ARM_DOF],
        openings: &[f64],
    ) -> limb_states::Message {
        limb_states::Message {
            timestamp: at,
            arm_names: vec!["left_arm".to_string(), "right_arm".to_string()],
            joints_per_arm: vec![ARM_DOF as u32; ARMS],
            joint_positions: [left, right].concat(),
            frame: crate::robot::tests::OPENARM_V2.frame.to_string(),
            grasp_points: vec![
                limb_states::MessageGraspPointsItem {
                    position: [0.0; 3],
                    orientation: [0.0, 0.0, 0.0, 1.0],
                };
                ARMS
            ],
            gripper_names: ["left_gripper", "right_gripper"][..openings.len()]
                .iter()
                .map(|name| name.to_string())
                .collect(),
            gripper_openings: openings.to_vec(),
        }
    }

    // A limb_states message records both arms' joints and both grippers' openings, which
    // plans and checks then read in the self model; a message that lacks a gripper's
    // opening, or one whose joint position is not finite, records nothing.
    #[test]
    fn a_message_records_the_joints_and_the_openings() {
        let node = started(&parameters(), false);
        let malformed = LatchedLog::warn("limb_states");
        let left = std::array::from_fn(|i| 0.1 * i as f64);
        let right = std::array::from_fn(|i| -0.1 * i as f64);
        record(
            &node,
            &limb_states_at(after(1_000), left, right, &[0.25, 0.75]),
            &malformed,
        );
        let measured = Measured {
            arms: PerArm::new([left, right]),
            openings: PerArm::new([0.25, 0.75]),
            lift: None,
        };
        assert_eq!(node.latest().as_ref(), Ok(&measured));
        let mut opened = node.own.clone();
        opened.set_openings(&PerArm::new([0.25, 0.75]));
        assert_eq!(
            finger_offsets(&node, &node.own_at(node.latest().as_ref().ok())),
            finger_offsets(&node, &opened)
        );
        record(
            &node,
            &limb_states_at(after(1_100), right, left, &[0.5]),
            &malformed,
        );
        assert_eq!(node.latest().as_ref(), Ok(&measured));
        let mut broken = left;
        broken[3] = f64::NAN;
        record(
            &node,
            &limb_states_at(after(1_200), broken, right, &[0.5, 0.5]),
            &malformed,
        );
        assert_eq!(node.latest().as_ref(), Ok(&measured));
    }

    // The intake cuts the fingers out of a frame where the grippers' openings, read at its
    // stamp between two measurements, put them: halfway between closed and open.
    #[test]
    fn a_frame_cuts_the_fingers_out_at_its_openings() {
        let node = Arc::new(started(&parameters(), true));
        let opened = |left: f64| Measured {
            openings: PerArm::new([left, 1.0 - left]),
            ..still()
        };
        measure_at(&node, after(1_000), opened(0.0));
        measure_at(&node, after(1_100), opened(1.0));
        let mut intake = intake(node.clone());
        take_frame(&mut intake, &frame_at(after(1_050)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(1_050)));
        let mut halfway = node.own.clone();
        halfway.set_openings(&PerArm::new([0.5, 0.5]));
        assert_eq!(
            finger_offsets(&node, &intake.own),
            finger_offsets(&node, &halfway)
        );
        assert_ne!(
            finger_offsets(&node, &node.own),
            finger_offsets(&node, &halfway)
        );
    }

    // A frame the camera took before the map was cleared marks nothing, however late it
    // comes to the intake: the map, cleared with the arms last measured at 2 s, takes no
    // frame of 1.5 s, and takes the frame of 2.4 s.
    #[test]
    fn a_frame_taken_before_a_clear_marks_nothing() {
        let node = measured_node(0, 2_000);
        let mut intake = intake(node.clone());
        take_frame(&mut intake, &frame_at(after(1_000)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(1_000)));
        clear(&node);
        assert_eq!(map_stamp(&node), None);
        take_frame(&mut intake, &frame_at(after(1_500)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), None, "the frame of 1.5 s");
        assert_eq!(
            lock(&node.map).waiting,
            Waiting::Passing(AWAITING_FRAME.to_string())
        );
        measure(&node, 2_100, 2_500);
        take_frame(&mut intake, &frame_at(after(2_400)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(2_400)));
    }

    // A clear empties the map, which then waits on its next frame, whatever passing fault
    // it last noted; a lasting fault, which ends the intake, stays what it waits on
    // through a clear and through any passing fault after it.
    #[test]
    fn a_clear_waits_on_the_next_frame_unless_a_fault_lasts() {
        let node = measured_node(0, 2_000);
        let waiting = |on: &str| {
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: {on}"
            )))
        };
        let mut intake = intake(node.clone());
        node.wait_on("a depth frame was skipped: no joint positions were measured at its stamp");
        take_frame(&mut intake, &frame_at(after(1_000)), &Transform::IDENTITY);
        clear(&node);
        assert_eq!(snapshot(&node), waiting(AWAITING_FRAME));

        measure(&node, 2_100, 2_500);
        take_frame(&mut intake, &frame_at(after(2_400)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), Some(after(2_400)));
        let lasting = "the depth camera: get_depth_intrinsics: no answer";
        node.wait_on_lasting(lasting);
        node.wait_on("a depth frame was skipped: it is encoded \"rgb8\"");
        clear(&node);
        assert_eq!(snapshot(&node), waiting(lasting));
    }

    // A frame encoded other than z16 marks nothing, and the map waits on it, naming the
    // encoding.
    #[test]
    fn a_frame_of_another_encoding_is_skipped() {
        let node = measured_node(0, 2_000);
        let mut intake = intake(node.clone());
        take_frame(
            &mut intake,
            &depth_stream::Message {
                encoding: "rgb8".to_string(),
                ..frame_at(after(1_000))
            },
            &Transform::IDENTITY,
        );
        assert_eq!(map_stamp(&node), None);
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: a depth frame was skipped: it is encoded \"rgb8\"; the map \
                 reads \"z16\" depth frames"
            )))
        );
    }

    // A frame whose objects the robot's tree cannot place at its stamp marks nothing, and the
    // map waits on it, naming the placement's failure kind and the objects.
    #[test]
    fn a_frame_whose_objects_the_tree_cannot_place_is_skipped() {
        let node = Arc::new(holding_an_object_the_tree_cannot_place());
        let mut intake = intake(node.clone());
        take_frame(&mut intake, &frame_at(after(1_000)), &Transform::IDENTITY);
        assert_eq!(map_stamp(&node), None);
        let Waiting::Passing(reason) = &lock(&node.map).waiting else {
            panic!("the map waits on the frame");
        };
        let skipped = format!(
            "a depth frame was skipped: the robot's tree places no object of the planning scene \
             in {} at its stamp: broken_tree: the object \"box\": ",
            node.frame
        );
        assert!(reason.starts_with(&skipped), "{reason}");
    }

    // With the grippers measured closed, the map cuts the fingers out where they hang
    // closed: a point at the middle of a piece of a closed finger, a point outside the
    // robot with its fingers open, marks nothing. The robot is grown by nothing, so only
    // the fingers' openings decide.
    #[test]
    fn a_frame_cuts_the_fingers_out_where_the_measured_openings_put_them() {
        let params = Parameters {
            padding_offset_m: 0.0,
            ..parameters()
        };
        let node = Arc::new(started(&params, true));
        let closed = Measured {
            openings: PerArm::new([0.0, 0.0]),
            ..still()
        };
        measure_at(&node, after(1_000), closed.clone());
        measure_at(&node, after(1_100), closed.clone());
        let mut shut = node.own.clone();
        shut.set_openings(&closed.openings);
        let unpadded = Padding::new(1.0, 0.0).expect("the padding that grows nothing");
        let robot_holds = |own: &OwnBody<ARM_DOF, ARMS>, point: &Point3<f64>| {
            let fingers = riders_of_the_arms(own, &node.arms).expect("the arms' fingers");
            let held = lock(&node.scene);
            robot_mask(
                &node.arms,
                &node.body,
                &closed,
                &fingers,
                &held.scene,
                unpadded,
            )
            .placed()
            .iter()
            .any(|part| part.contains(point))
        };
        let shut_fingers = riders_of_the_arms(&shut, &node.arms).expect("the arms' fingers");
        let point = BOTH
            .into_iter()
            .flat_map(|arm| {
                let model = &node.arms[arm];
                let posed = model
                    .geometry
                    .chain()
                    .at(&model.base_at(closed.lift), &closed.arms[arm]);
                shut_fingers[arm]
                    .iter()
                    .flat_map(move |finger| {
                        let placed = posed.link_pose_root(finger.segment) * finger.offset;
                        let RiderBody::Part(part) = finger.body else {
                            panic!("a finger is a part of the robot");
                        };
                        part.pieces()
                            .iter()
                            .map(move |piece| placed * piece.center())
                    })
                    .collect::<Vec<_>>()
            })
            .find(|point| !robot_holds(&node.own, point))
            .expect("a closed finger's piece the open fingers leave outside the robot");
        assert!(robot_holds(&shut, &point), "{point}");

        let eye = point + Vector3::new(0.3, 0.0, 0.0);
        let facing = UnitQuaternion::rotation_between(&Vector3::z(), &-Vector3::x())
            .expect("a turn from +z to -x");
        let camera = Transform::try_from(&Isometry3::from_parts(eye.coords.into(), facing))
            .expect("a finite pose");
        let mut intake = intake(node.clone());
        take_frame(&mut intake, &frame_seeing(after(1_050), 300), &camera);
        assert_eq!(map_stamp(&node), Some(after(1_050)));
        assert_eq!(lock(&node.map).voxels.occupied().count(), 0);
    }

    /// A point to the right of the robot and in front of it, about 0.2 m above the floor,
    /// at the center of a voxel of the launcher's 2 cm map, so the hit of a ray that ends
    /// on it lands in that voxel whatever the rounding.
    const BESIDE: [f64; 3] = [0.51, -0.61, 0.21];

    /// A camera 0.3 m above `point`, looking down at it.
    fn above(point: [f64; 3]) -> Transform {
        let down = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
        Transform::try_from(&Isometry3::from_parts(
            Translation3::new(point[0], point[1], point[2] + 0.3),
            down,
        ))
        .expect("a finite pose")
    }

    /// The entry of apply_collision_objects that applies `operation` to the cube `id`,
    /// 5 cm on a side, about `center`.
    fn cube(operation: &str, id: &str, center: [f64; 3]) -> ApplyCollisionObjectsObjectsItem {
        ApplyCollisionObjectsObjectsItem {
            id: id.to_string(),
            operation: operation.to_string(),
            frame: Some(crate::robot::tests::OPENARM_V2.frame.to_string()),
            timestamp: None,
            position: Some(center),
            orientation: Some([0.0, 0.0, 0.0, 1.0]),
            shapes: Some(vec![ApplyCollisionObjectsObjectsItemShapesItem {
                kind: "box".to_string(),
                dimensions: vec![0.05; 3],
                mesh_vertices: Vec::new(),
                mesh_triangles: Vec::new(),
                position: [0.0; 3],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }]),
        }
    }

    fn objects(
        objects: Vec<ApplyCollisionObjectsObjectsItem>,
    ) -> apply_collision_objects::RequestData {
        apply_collision_objects::RequestData { objects }
    }

    /// `act` run as a server runs it, on a runtime of its own whose worker waits on the
    /// robot's tree in place.
    fn on_a_runtime<T>(act: impl FnOnce() -> T) -> T {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("a runtime")
            .block_on(async { act() })
    }

    /// Applies the attachment `request` on `node` as its server does.
    fn attached(
        node: &Node,
        request: &apply_attached_collision_object::RequestData,
    ) -> std::result::Result<(), Refusal> {
        on_a_runtime(|| apply_attachment(node, request)).map_err(refused)
    }

    /// The refusal of a request of a scene the tree places: the tests' trees place every
    /// object.
    fn refused(refusal: PlacingRefusal) -> Refusal {
        match refusal {
            PlacingRefusal::Refused(refusal) => refusal,
            PlacingRefusal::Unplaced(error) => panic!("the tree places every object: {error}"),
            PlacingRefusal::UnplacedObjects(objects) => {
                panic!("the tree places every object: {objects}")
            }
            PlacingRefusal::Vacant(record) => panic!("the tree is bound: {record:?}"),
        }
    }

    /// Applies `request` on `node` as its server does.
    fn applied(
        node: &Node,
        request: &apply_collision_objects::RequestData,
    ) -> std::result::Result<(), PlacingRefusal> {
        on_a_runtime(|| apply_objects(node, request))
    }

    /// The attach of the object `id` to the left arm's grasp link, touching nothing else.
    fn attach_to_the_left_hand(id: &str) -> apply_attached_collision_object::RequestData {
        apply_attached_collision_object::RequestData {
            object_id: id.to_string(),
            link_name: "openarm_left_tcp".to_string(),
            touch_links: Vec::new(),
            operation: "attach".to_string(),
        }
    }

    /// Marks the voxel of `point` in the map of `node` with three hits from a camera above
    /// it: OctoMap's hit adds 0.85 to a voxel's log-odds, which a cleared voxel holds at
    /// its floor, -2.0, and a voxel at 0 or above is occupied.
    fn mark(node: &Node, point: [f64; 3]) {
        let mut map = lock(&node.map);
        let scan = Scan {
            frame: &node.map_frame(),
            sensor: above(point),
            points: &[[0.0, 0.0, 0.3]],
            max_range_m: node.config.max_range_m,
        };
        for _ in 0..3 {
            map.voxels
                .insert(&scan, &[])
                .expect("the scan stands in the map's frame");
        }
    }

    /// Whether the voxel of `point` in the map of `node` is occupied.
    fn occupied_at(node: &Node, point: [f64; 3]) -> bool {
        let map = lock(&node.map);
        let key = map.voxels.key(point).expect("a point inside the map");
        map.voxels.is_occupied(key)
    }

    // An object clears from the map every voxel it intersects where a call leaves it: an
    // add elsewhere leaves a voxel occupied, a move onto the voxel clears it, and an attach
    // clears it again under the object where it stands. A refused batch clears nothing and
    // places nothing.
    #[test]
    fn objects_clear_the_voxels_they_intersect_where_a_call_leaves_them() {
        let node = started(&parameters(), false);
        measure_at(&node, after(1_000), still());
        let elsewhere = [BESIDE[0], BESIDE[1], BESIDE[2] + 0.4];
        mark(&node, BESIDE);
        assert!(occupied_at(&node, BESIDE), "the voxel the camera marks");
        applied(&node, &objects(vec![cube("add", "box", elsewhere)])).expect("added");
        assert!(occupied_at(&node, BESIDE), "with the box elsewhere");
        let refused = applied(
            &node,
            &objects(vec![
                cube("move", "box", BESIDE),
                cube("remove", "nothing", BESIDE),
            ]),
        );
        assert!(
            matches!(refused, Err(PlacingRefusal::Refused(Refusal::Rejected(_)))),
            "{refused:?}"
        );
        assert!(occupied_at(&node, BESIDE), "after a refused batch");
        applied(&node, &objects(vec![cube("move", "box", BESIDE)])).expect("moved");
        assert!(!occupied_at(&node, BESIDE), "with the box moved onto it");
        mark(&node, BESIDE);
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        assert!(
            !occupied_at(&node, BESIDE),
            "with the box attached where it stands"
        );
    }

    /// Every voxel of the map of `node` a ray has reached, by its center, with what it holds.
    fn known_voxels(node: &Node) -> Vec<([f64; 3], Voxel)> {
        let map = lock(&node.map);
        map.voxels
            .known()
            .map(|key| (map.voxels.center(key), map.voxels.voxel(key)))
            .collect()
    }

    // An apply_collision_objects call of no objects, and a set_allowed_collision call of no
    // other names, allowing or stopping, change nothing: the scene and the map stay as
    // they were.
    #[test]
    fn a_call_of_no_objects_or_no_names_changes_nothing() {
        let node = started(&parameters(), false);
        measure_at(&node, after(1_000), still());
        let elsewhere = [BESIDE[0], BESIDE[1], BESIDE[2] + 0.4];
        mark(&node, BESIDE);
        applied(&node, &objects(vec![cube("add", "box", elsewhere)])).expect("added");
        let pair = |other_names: Vec<String>, allowed: bool| set_allowed_collision::RequestData {
            name: "box".to_string(),
            other_names,
            allowed,
        };
        allow_pairs(&node, &pair(vec![OCCUPANCY_MAP.to_string()], true)).expect("allowed");
        assert_eq!(
            lock(&node.scene).scene.snapshot(0.0, 0.0).allowed_pairs,
            [["box".to_string(), OCCUPANCY_MAP.to_string()]]
        );
        let (scene, voxels) = (lock(&node.scene).scene.clone(), known_voxels(&node));
        applied(&node, &objects(Vec::new())).expect("an empty list applies");
        for allowed in [true, false] {
            allow_pairs(&node, &pair(Vec::new(), allowed)).expect("no other names apply");
        }
        assert_eq!(lock(&node.scene).scene, scene);
        assert_eq!(known_voxels(&node), voxels);
    }

    // A robot frame whose place holds at every time, as on a robot whose root no moving
    // transform places, holds when the node answers too: get_planning_scene, with no object
    // or with one in the robot frame, and the map give the time of the answer on the node's
    // clock, here a simulation clock at 7 s. No tick moves that clock past a lookup's
    // timeout, so the node's lookups do not wait.
    #[test]
    fn a_static_robot_frame_answers_at_the_time_of_the_answer() {
        let (clock, feed) = NodeClock::simulation();
        let no_wait = Parameters {
            lookup_timeout_s: 0.0,
            ..parameters()
        };
        let node = started_on(&no_wait, false, clock);
        let seven = SystemTime::UNIX_EPOCH + Duration::from_secs(7);
        feed.tick(7_000_000_000);
        let timestamp = |node: &Node| {
            on_a_runtime(|| planning_scene(node))
                .expect("the scene")
                .timestamp
        };
        assert_eq!(timestamp(&node), seven, "no object");
        applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        assert_eq!(timestamp(&node), seven, "an object in the robot frame");
        assert_eq!(
            on_a_runtime(|| wait_for(node.robot_frame_timestamp())),
            seven,
            "the map"
        );
    }

    /// The head of the message of a refusal of the box `box`, which the tree cannot place.
    const BOX_UNPLACED: &str = "the robot's tree cannot place the object \"box\": ";

    // A scene whose object the tree cannot place refuses a check, an attach and
    // get_planning_scene with the failure kind of the placement, broken_tree, the message
    // naming the object and then the cause.
    #[test]
    fn an_object_the_tree_cannot_place_refuses_with_the_placements_kind() {
        let node = holding_an_object_the_tree_cannot_place();
        let check_failure = check_joint_path::Failure::from(
            on_a_runtime(|| check(&node, &path_of(LEFT, &[ready(LEFT)]), an_hour_on()))
                .expect_err("the check is refused"),
        );
        assert_eq!(
            check_failure.kind,
            check_joint_path::FailureKind::BrokenTree,
            "{check_failure}"
        );
        assert!(
            check_failure.message.starts_with(BOX_UNPLACED),
            "{check_failure}"
        );
        let attach_failure = apply_attached_collision_object::Failure::from(
            on_a_runtime(|| apply_attachment(&node, &attach_to_the_left_hand("box")))
                .expect_err("the attach is refused"),
        );
        assert_eq!(
            attach_failure.kind,
            apply_attached_collision_object::FailureKind::BrokenTree,
            "{attach_failure}"
        );
        assert!(
            attach_failure.message.starts_with(BOX_UNPLACED),
            "{attach_failure}"
        );
        let scene_failure = get_planning_scene::Failure::from(
            on_a_runtime(|| planning_scene(&node)).expect_err("the scene is refused"),
        );
        assert_eq!(
            scene_failure.kind,
            get_planning_scene::FailureKind::BrokenTree,
            "{scene_failure}"
        );
        assert!(
            scene_failure.message.starts_with(BOX_UNPLACED),
            "{scene_failure}"
        );
    }

    // A detach whose object the tree cannot place back on the floor, in the root of the robot
    // frame's chain, is refused with the failure kind of the placement, broken_tree, the message naming the
    // object and then the cause, and the hand keeps the object.
    #[test]
    fn a_detach_the_tree_cannot_place_names_its_object() {
        let node = holding_a_box_in_odom();
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        robot_in_odom(&node, "another_base");
        let detach = apply_attached_collision_object::RequestData {
            operation: "detach".to_string(),
            ..attach_to_the_left_hand("box")
        };
        let failure = apply_attached_collision_object::Failure::from(
            on_a_runtime(|| apply_attachment(&node, &detach)).expect_err("the detach is refused"),
        );
        assert_eq!(
            failure.kind,
            apply_attached_collision_object::FailureKind::BrokenTree,
            "{failure}"
        );
        assert!(failure.message.starts_with(BOX_UNPLACED), "{failure}");
        let held = lock(&node.scene).scene.snapshot(0.0, 0.0).attached_objects;
        assert_eq!(
            held.iter()
                .map(|attached| attached.object.id.as_str())
                .collect::<Vec<_>>(),
            ["box"]
        );
    }

    // With a publisher of the robot's tree bound, an object in the robot frame waits for the
    // tree to place the robot frame: before the tree holds it, an add is refused with
    // unknown_frame, the message naming the object and then the robot frame, and the scene
    // holds nothing. With no publisher bound, a lookup does not wait whatever the lookup
    // timeout: the robot frame is the root of its own chain, and the add holds the object
    // there, and an object in odom is refused with unknown_frame, saying to give it in the
    // robot frame or bind transforms.
    #[test]
    fn an_object_in_the_robot_frame_waits_for_a_bound_tree() {
        let no_wait = Parameters {
            lookup_timeout_s: 0.0,
            ..parameters()
        };
        let bound = started_with_a_bound_tree(&no_wait);
        let failure = apply_collision_objects::Failure::from(
            applied(&bound, &objects(vec![cube("add", "box", BESIDE)]))
                .expect_err("the add is refused"),
        );
        assert_eq!(
            failure.kind,
            apply_collision_objects::FailureKind::UnknownFrame,
            "{failure}"
        );
        assert!(failure.message.starts_with(BOX_UNPLACED), "{failure}");
        assert!(failure.message.contains(bound.frame.as_str()), "{failure}");
        assert!(lock(&bound.scene).on_floor.is_empty());

        let waiting_long = Parameters {
            lookup_timeout_s: 3600.0,
            ..parameters()
        };
        let unbound = started(&waiting_long, false);
        assert_eq!(unbound.lookup_timeout(), Duration::ZERO);
        applied(&unbound, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        assert_eq!(lock(&unbound.scene).on_floor["box"].frame(), &unbound.frame);
        let in_odom = ApplyCollisionObjectsObjectsItem {
            frame: Some("odom".to_string()),
            ..cube("add", "box", BESIDE)
        };
        let failure = apply_collision_objects::Failure::from(
            applied(&unbound, &objects(vec![in_odom])).expect_err("the add in odom is refused"),
        );
        assert_eq!(
            failure.kind,
            apply_collision_objects::FailureKind::UnknownFrame,
            "{failure}"
        );
        assert_eq!(
            failure.message,
            "transforms is vacant: give the object in the robot frame or leave frame out, or \
             bind transforms"
        );
    }

    // An attach before the arms' joint positions are measured is refused with
    // precondition_failed and the message a plan or a check gives for the same cause.
    #[test]
    fn an_attach_before_the_arms_are_measured_names_what_it_waits_on() {
        let node = started(&parameters(), false);
        applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        let unmeasured = Err(Refusal::PreconditionFailed(NO_JOINTS.to_string()));
        assert_eq!(attached(&node, &attach_to_the_left_hand("box")), unmeasured);
        assert_eq!(snapshot(&node), unmeasured);
    }

    // Three frames that see a point inside an object mark nothing, and nor do three that see
    // it inside an object the left arm holds, where the arm held it at their stamps, though
    // the arm was measured elsewhere since; three frames taken once the arm had moved the
    // object away mark the point's voxel.
    #[test]
    fn a_frame_marks_nothing_inside_an_object_where_it_stood_at_the_stamp() {
        let node = Arc::new(started(&parameters(), true));
        let mut intake = intake(node.clone());
        let three_frames = |intake: &mut Intake<ARM_DOF, DUAL_DOF, ARMS>, from_ms: u64| {
            for ms in [from_ms, from_ms + 200, from_ms + 400] {
                take_frame(intake, &frame_seeing(after(ms), 300), &above(BESIDE));
                assert_eq!(map_stamp(&node), Some(after(ms)));
            }
        };
        measure(&node, 1_000, 2_100);
        applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        three_frames(&mut intake, 1_100);
        assert!(!occupied_at(&node, BESIDE), "a point inside the box");
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        let mut moved = still();
        moved.arms[LEFT][3] += 0.5;
        for ms in (2_300..=2_900).step_by(100) {
            measure_at(&node, after(ms), moved.clone());
        }
        three_frames(&mut intake, 1_700);
        assert!(
            !occupied_at(&node, BESIDE),
            "a point inside the box the hand held at the frames' stamps"
        );
        three_frames(&mut intake, 2_400);
        assert!(
            occupied_at(&node, BESIDE),
            "the point once the hand moved the box away"
        );
    }

    // Of three frames that arrive while the intake is busy, it takes the newest, and then
    // waits: neither the newest nor a frame it replaced comes again. A frame that arrives
    // later is the next it takes. Once the follower ends, no frame comes.
    #[tokio::test]
    async fn the_intake_takes_the_newest_frame_and_never_one_it_replaced() {
        let (newest, mut frames) = watch::channel::<Newest>(None);
        for ms in [0, 100, 200] {
            newest.send_replace(Some(Arc::new(frame_at(after(ms)))));
        }
        let stamp =
            |frame: Option<Arc<depth_stream::Message>>| frame.map(|frame| frame.header.timestamp);
        assert_eq!(stamp(next_frame(&mut frames).await), Some(after(200)));
        assert!(
            tokio::time::timeout(Duration::ZERO, next_frame(&mut frames))
                .await
                .is_err(),
            "the intake waits for a frame it has not taken"
        );
        newest.send_replace(Some(Arc::new(frame_at(after(300)))));
        assert_eq!(stamp(next_frame(&mut frames).await), Some(after(300)));
        drop(newest);
        assert_eq!(stamp(next_frame(&mut frames).await), None);
    }

    /// The node for OpenArm v2 on a mobile base ([`on_a_mobile_base`]) from `params`, the
    /// camera linked or not, on the wall clock, with a publisher of the robot's tree bound,
    /// whose messages the test takes into the tree, and the sender of the odometry's starts,
    /// which the test notes starts on: the node holds the map and the objects in odom.
    fn started_on_a_mobile_base(
        params: &Parameters,
        camera_linked: bool,
    ) -> (Node, OdometryStarts) {
        let model = Described::edited("openarm_v2", on_a_mobile_base, str::to_string)
            .model()
            .expect("OpenArm v2 on a mobile base");
        let config = Config::parse(params).expect("a config");
        let (followed, starts) = followed(&config, NodeClock::wall());
        let node = start(
            config,
            followed,
            "OpenArm v2 on a mobile base",
            model,
            camera_linked,
            true,
            false,
        )
        .expect("the node starts");
        assert_eq!(node.map_frame().as_str(), "odom");
        (node, starts)
    }

    /// The parameters of a node whose lookups do not wait.
    fn no_wait() -> Parameters {
        Parameters {
            lookup_timeout_s: 0.0,
            ..parameters()
        }
    }

    /// The position of each object no link carries that get_planning_scene answers for
    /// `node`, in the robot frame.
    fn standing_in_robot(node: &Node) -> Vec<Point3<f64>> {
        let scene = on_a_runtime(|| planning_scene(node))
            .map_err(refused)
            .expect("the scene");
        scene
            .objects
            .iter()
            .map(|object| Point3::from(object.position))
            .collect()
    }

    /// The rounding of the arithmetic in a comparison of two placements of one point (m).
    const ROUNDING_M: f64 = 1e-9;

    // On a robot with a mobile base the node holds an object in odom, where the robot's tree
    // places it at its timestamp, as MoveIt holds a collision object in its planning frame,
    // odom on a mobile base: an object given in map stands where it stood on the floor, one
    // place in the robot frame, after map to odom starts over at a load_map and again at a
    // start_mapping, each start placing odom elsewhere in map.
    #[test]
    fn an_object_stays_on_the_floor_when_map_to_odom_starts_over() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), false);
        measure_at(&node, after(1_000), still());
        let robot = node.frame.to_string();
        let base = FloorPose {
            position: [1.0, 0.5, 0.0],
            heading: 0.3,
        };
        let odom_at = |ms: u64, odom_in_map: FloorPose, start: SystemTime| {
            place_in_tree(
                &node,
                "room_mapper",
                ("map", "odom"),
                after(ms),
                odom_in_map,
                start,
            );
            place_in_tree(&node, "base", ("odom", &robot), after(ms), base, after(1));
        };
        let first = FloorPose {
            position: [2.0, 0.0, 0.0],
            heading: 0.0,
        };
        odom_at(1_000, first, after(1));
        starts.send_replace(Some(after(1)));
        let in_map = ApplyCollisionObjectsObjectsItem {
            frame: Some("map".to_string()),
            ..cube("add", "box", BESIDE)
        };
        applied(&node, &objects(vec![in_map])).expect("added");
        let expected =
            base.isometry().inverse() * first.isometry().inverse() * Point3::from(BESIDE);
        let [placed] = standing_in_robot(&node)[..] else {
            panic!("one object");
        };
        assert!(
            (placed - expected).norm() < ROUNDING_M,
            "{placed} against {expected}"
        );
        let load_map = FloorPose {
            position: [-3.0, 1.0, 0.0],
            heading: 0.5,
        };
        let start_mapping = FloorPose::ORIGIN;
        for (ms, odom_in_map, start) in [
            (1_100, load_map, after(2)),
            (1_200, start_mapping, after(3)),
        ] {
            odom_at(ms, odom_in_map, start);
            let [standing] = standing_in_robot(&node)[..] else {
                panic!("one object");
            };
            assert!(
                (standing - placed).norm() < ROUNDING_M,
                "{standing} against {placed} once map to odom started over at {ms} ms"
            );
        }
    }

    // On a robot with a mobile base an object detached from the hand stays in odom where it
    // stands, on the floor: once the base drives a meter on, it stands a meter behind where
    // it stood in the robot frame.
    #[test]
    fn a_detached_object_stays_on_the_floor_where_it_stands() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), false);
        measure_at(&node, after(1_000), still());
        let robot = node.frame.to_string();
        let base = FloorPose {
            position: [1.0, 0.5, 0.0],
            heading: 0.3,
        };
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            base,
            after(1),
        );
        starts.send_replace(Some(after(1)));
        let bases = bases_at(&node.arms, None);
        let hand = grasp_pose(&node.arms, &bases, &still().arms, "openarm_left_tcp");
        let in_robot = ApplyCollisionObjectsObjectsItem {
            frame: Some(robot.clone()),
            ..cube("add", "box", hand.translation.vector.into())
        };
        applied(&node, &objects(vec![in_robot])).expect("added");
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        let detach = apply_attached_collision_object::RequestData {
            operation: "detach".to_string(),
            ..attach_to_the_left_hand("box")
        };
        attached(&node, &detach).expect("detached");
        assert_eq!(lock(&node.scene).on_floor["box"].frame().as_str(), "odom");
        let driven = FloorPose {
            position: [1.0 + 0.3_f64.cos(), 0.5 + 0.3_f64.sin(), 0.0],
            heading: 0.3,
        };
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_100),
            driven,
            after(1),
        );
        let [standing] = standing_in_robot(&node)[..] else {
            panic!("one object");
        };
        let behind = Point3::from(hand.translation.vector) - Vector3::x();
        assert!(
            (standing - behind).norm() < ROUNDING_M,
            "{standing} against {behind}"
        );
    }

    // On a robot with a mobile base a depth frame goes into the map in odom where the robot's
    // tree places the camera and the robot frame at the frame's stamp, as MoveIt's point cloud
    // updater places a cloud in its map frame at the cloud's stamp: the base stands at odom's
    // origin at 1 s and half a meter back at 1.2 s, and a frame taken at 1 s marks the voxel
    // where the camera saw its point then, in the map's window about where the robot stood then
    // and past the window about where it stands at the latest time; occupancy_map places it
    // half a meter ahead of where it stood in the robot frame, from where the robot frame stands
    // at the latest time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_depth_frame_goes_into_the_map_where_the_camera_stood_at_its_stamp() {
        let (node, starts) = started_on_a_mobile_base(&parameters(), true);
        for ms in [1_000, 1_100, 1_200] {
            measure_at(&node, after(ms), still());
        }
        let robot = node.frame.to_string();
        // A voxel's center of 2 cm voxels counted from odom's origin, 0.81 m along odom's x:
        // within the window about odom's origin, whose half side reaches past 1 m, and past the
        // one about the robot frame half a meter back.
        let ahead = [0.81, -0.61, 0.21];
        let camera = above(ahead);
        let initializer = frame_tree::Publisher {
            core_node: "core".into(),
            instance_id: "initializer".into(),
        };
        let (position, orientation) = (camera.position(), camera.orientation().to_xyzw());
        node.tree
            .take_static(
                &initializer,
                &frame_tree::StaticMessage {
                    transforms: vec![frame_tree::TransformRecord::new(
                        &robot,
                        CAMERA_FRAME,
                        position,
                        orientation,
                    )],
                },
            )
            .expect("taken");
        let back = FloorPose {
            position: [-0.5, 0.0, 0.0],
            heading: 0.0,
        };
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        starts.send_replace(Some(after(1)));
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_200),
            back,
            after(1),
        );
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let frame = frame_seeing(after(1_000), 300);
        let (_newest, mut arrivals) = watch::channel::<Newest>(None);
        let Placing::Placed(placed) = place_camera(&*node, &frame, &mut arrivals).await else {
            panic!("the tree places the camera at 1 s");
        };
        tokio::task::block_in_place(|| intake.take(&frame, &placed));
        assert!(
            occupied_at(&node, ahead),
            "where the camera saw its point at 1 s"
        );
        let robot_now = node
            .robot_in_map(LookupTime::Latest, Duration::ZERO)
            .await
            .expect("the tree places the robot frame in odom");
        let snapshot = map_snapshot(&lock(&node.map), &robot_now.value, true);
        let voxel = {
            let map = lock(&node.map);
            map.voxels
                .center(map.voxels.key(ahead).expect("inside the map"))
        };
        let [center] = snapshot.centers[..] else {
            panic!("one voxel, not {:?}", snapshot.centers);
        };
        let in_robot = Point3::from(voxel) + Vector3::new(0.5, 0.0, 0.0);
        assert!(
            (Point3::from(center) - in_robot).norm() < ROUNDING_M,
            "{center:?} against {in_robot}"
        );
    }

    // On a robot with a mobile base the map empties when the odometry starts over, its voxels
    // standing in odom as the start before placed them: a plan or a check is refused naming the
    // start-over and the new start until the next frame, and a frame placed in the start before
    // marks nothing, where one placed in the new start marks. The first start, and a start the
    // map holds already, leave it as it stands.
    #[test]
    fn the_map_empties_when_the_odometry_starts_over() {
        let (node, starts) = started_on_a_mobile_base(&parameters(), true);
        measure(&node, 1_000, 1_200);
        let (first, second) = (Some(after(1)), Some(after(2)));
        mark(&node, BESIDE);
        lock(&node.map).stamp = Some(after(1_000));
        starts.send_replace(first);
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        assert!(occupied_at(&node, BESIDE), "the first start");
        empty_on_a_new_start(&node, first);
        assert!(occupied_at(&node, BESIDE), "the start the map holds");
        starts.send_replace(second);
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        assert!(!occupied_at(&node, BESIDE), "a new start empties the map");
        assert_eq!(map_stamp(&node), None);
        assert_eq!(
            framed(&node, &lock(&node.map)),
            Err(Refusal::PreconditionFailed(format!(
                "{NO_DEPTH_FRAME}: the odometry started over at {}, and no depth frame has \
                 reached the map since",
                Stamp::from_time(after(2)).expect("a stamp")
            )))
        );
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let placed_in = |start: Option<SystemTime>, ms: u64| PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: Isometry3::identity(),
            stamp: Stamp::from_time(after(ms)).expect("a stamp"),
            odometry_start: start.map_or(OdometryStart::Unstarted, OdometryStart::Started),
        };
        let seeing = |ms: u64| frame_seeing(after(ms), 300);
        on_a_runtime(|| intake.take(&seeing(1_100), &placed_in(first, 1_100)));
        assert!(
            !occupied_at(&node, BESIDE),
            "a frame placed in the start before"
        );
        for ms in [1_100, 1_150, 1_200] {
            on_a_runtime(|| intake.take(&seeing(ms), &placed_in(second, ms)));
        }
        assert!(occupied_at(&node, BESIDE), "frames placed in the new start");
    }

    // On a robot with a mobile base whose map holds no start of the odometry yet, the map takes
    // the start of the first frame it admits, and an object applied then stands in it: a new
    // start, the first that the follower of the starts reads, empties the map and drops the
    // object.
    #[test]
    fn a_map_holding_no_start_takes_the_start_of_what_it_admits() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), true);
        measure(&node, 1_000, 1_200);
        let robot = node.frame.to_string();
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        starts.send_replace(Some(after(1)));
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let placed = PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: Isometry3::identity(),
            stamp: Stamp::from_time(after(1_100)).expect("a stamp"),
            odometry_start: node.odometry_start(),
        };
        on_a_runtime(|| intake.take(&frame_seeing(after(1_100), 300), &placed));
        assert!(occupied_at(&node, BESIDE), "the first frame");
        let away = [BESIDE[0], -BESIDE[1], BESIDE[2]];
        applied(
            &node,
            &objects(vec![ApplyCollisionObjectsObjectsItem {
                frame: Some(robot),
                ..cube("add", "box", away)
            }]),
        )
        .expect("added");
        starts.send_replace(Some(after(2)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        assert!(!occupied_at(&node, BESIDE), "a new start empties the map");
        let scene = on_a_runtime(|| planning_scene(&node))
            .map_err(refused)
            .expect("the scene");
        assert!(scene.objects.is_empty(), "{:?}", scene.objects);
    }

    // On a robot with a mobile base the map holds a square of odom about the robot frame, which
    // holds the parameters' box at every heading: a turn in place keeps the map's window and
    // its voxels, one beside the robot among them that lies past the box's half sides at
    // either heading and within the box's farthest corner.
    #[test]
    fn a_turn_in_place_keeps_the_map() {
        let (node, _starts) = started_on_a_mobile_base(&parameters(), true);
        measure(&node, 1_000, 1_200);
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let facing = |heading: f64, ms: u64| PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: FloorPose {
                position: [0.0; 3],
                heading,
            }
            .isometry(),
            stamp: Stamp::from_time(after(ms)).expect("a stamp"),
            odometry_start: OdometryStart::Started(after(1)),
        };
        let right = -std::f64::consts::FRAC_PI_2;
        on_a_runtime(|| intake.take(&frame_at(after(1_000)), &facing(right, 1_000)));
        let window = lock(&node.map).bounds;
        // A voxel's center of 2 cm voxels counted from odom's origin, 0.999 m from it: past
        // the box's half sides, 0.66 m and 0.82 m, and within its corner's 1.053 m.
        let beside = [0.95, -0.31, 0.31];
        mark(&node, beside);
        on_a_runtime(|| intake.take(&frame_at(after(1_100)), &facing(0.0, 1_100)));
        assert_eq!(lock(&node.map).bounds, window);
        assert!(occupied_at(&node, beside), "the voxel beside the robot");
    }

    // On a robot with a mobile base a goal is placed on the floor at its timestamp, then in the
    // robot frame at the latest time: a grasp point read in the robot frame at 1 s, before the
    // base backed 20 cm and map to odom started over, stands 20 cm ahead of where it stood in
    // the robot frame, and a plan to it is admitted.
    #[test]
    fn a_goal_stamped_before_map_to_odom_starts_over_stands_where_it_stood_on_the_floor() {
        let (node, _starts) = started_on_a_mobile_base(&no_wait(), false);
        measure_at(&node, after(1_000), still());
        let robot = node.frame.to_string();
        let back = FloorPose {
            position: [-0.2, 0.0, 0.0],
            heading: 0.0,
        };
        let odom_in_map = FloorPose {
            position: [2.0, 0.0, 0.0],
            heading: 0.0,
        };
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        place_in_tree(
            &node,
            "room_mapper",
            ("map", "odom"),
            after(1_000),
            odom_in_map,
            after(1),
        );
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_200),
            back,
            after(1),
        );
        place_in_tree(
            &node,
            "room_mapper",
            ("map", "odom"),
            after(1_200),
            FloorPose::ORIGIN,
            after(2),
        );
        let bases = bases_at(&node.arms, None);
        let hand = grasp_pose(&node.arms, &bases, &still().arms, "openarm_left_tcp");
        let read: [f64; 3] = hand.translation.vector.into();
        let stamped = Stamped::parse(
            &robot,
            Some(after(1_000)),
            Point::parse(read).expect("a point"),
        )
        .expect("a frame name");
        let placed = on_a_runtime(|| node.place_in_robot(&stamped)).expect("placed through odom");
        let ahead = Point3::from(read) + Vector3::new(0.2, 0.0, 0.0);
        assert!(
            (Point3::from(placed.position()) - ahead).norm() < ROUNDING_M,
            "{placed:?} against {ahead}"
        );
        let goal = GoalRequestData {
            goal_joint_constraints: Vec::new(),
            goal_position_constraints: vec![GoalGoalPositionConstraintsItem {
                link_name: "openarm_left_tcp".to_string(),
                frame: Some(robot),
                timestamp: Some(after(1_000)),
                position: read,
                tolerance_m: 0.01,
            }],
            ..goal_of(&node, &[(LEFT, ready(LEFT))], &[])
        };
        let admitted = on_a_runtime(|| admit(&node, &goal).map(|_| ()));
        assert!(admitted.is_ok(), "{:?}", admitted.map_err(refused));
    }

    // On a robot with a mobile base a start of the odometry drops the objects no link carries,
    // which stood in odom as the start before placed them: get_planning_scene then answers
    // none of them, and the object the hand holds stays attached; and so again at the next
    // start, for an object applied after the first.
    #[test]
    fn the_objects_no_link_carries_drop_when_the_odometry_starts_over() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), false);
        measure_at(&node, after(1_000), still());
        let robot = node.frame.to_string();
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        starts.send_replace(Some(after(1)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        let bases = bases_at(&node.arms, None);
        let hand = grasp_pose(&node.arms, &bases, &still().arms, "openarm_left_tcp");
        let in_robot = |id: &str, center: [f64; 3]| ApplyCollisionObjectsObjectsItem {
            frame: Some(robot.clone()),
            ..cube("add", id, center)
        };
        applied(
            &node,
            &objects(vec![
                in_robot("box", BESIDE),
                in_robot("cup", hand.translation.vector.into()),
            ]),
        )
        .expect("added");
        attached(&node, &attach_to_the_left_hand("cup")).expect("attached");
        let attached_alone = |node: &Node| {
            let scene = on_a_runtime(|| planning_scene(node))
                .map_err(refused)
                .expect("the scene");
            assert!(scene.objects.is_empty(), "{:?}", scene.objects);
            let attached: Vec<String> = scene
                .attached_objects
                .into_iter()
                .map(|object| object.id)
                .collect();
            assert_eq!(attached, ["cup"]);
        };
        starts.send_replace(Some(after(2)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        attached_alone(&node);
        applied(&node, &objects(vec![in_robot("plate", BESIDE)])).expect("added again");
        starts.send_replace(Some(after(3)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        attached_alone(&node);
    }

    // On a robot with a mobile base the map rolls with the robot frame by whole voxels: once the
    // base has driven past the square's half side between two frames, a voxel both squares hold
    // stays, and one the new square leaves goes.
    #[test]
    fn the_map_rolls_with_the_base_keeping_what_both_squares_hold() {
        let (node, _starts) = started_on_a_mobile_base(&parameters(), true);
        measure(&node, 1_000, 1_200);
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let standing_at = |x: f64, ms: u64| PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: Isometry3::translation(x, 0.0, 0.0),
            stamp: Stamp::from_time(after(ms)).expect("a stamp"),
            odometry_start: OdometryStart::Started(after(1)),
        };
        on_a_runtime(|| intake.take(&frame_at(after(1_000)), &standing_at(0.0, 1_000)));
        let first = lock(&node.map).bounds;
        // Voxels' centers of 2 cm voxels counted from odom's origin: one ahead of the robot that
        // both squares hold, and one behind it that the first holds alone.
        let (ahead, behind) = ([0.95, 0.01, 0.31], [-0.25, 0.01, 0.31]);
        mark(&node, ahead);
        mark(&node, behind);
        let half_side = (first.max[0] - first.min[0]) / 2.0;
        on_a_runtime(|| {
            intake.take(
                &frame_at(after(1_100)),
                &standing_at(half_side + 0.1, 1_100),
            )
        });
        let rolled = lock(&node.map).bounds;
        assert!(
            behind[0] < rolled.min[0] && rolled.min[0] < ahead[0],
            "{rolled:?}"
        );
        assert!(occupied_at(&node, ahead), "the voxel both squares hold");
        assert_eq!(
            lock(&node.map).voxels.key(behind),
            None,
            "the voxel the new square leaves"
        );
    }

    // On a robot with a mobile base the map's window holds the parameters' box about the robot
    // frame at every heading while its center lags the robot frame by less than a voxel: a
    // robot frame just short of a voxel along odom's x leaves the window where it stands, and
    // the window holds the box's corner turned onto odom's x.
    #[test]
    fn the_window_holds_the_box_while_its_center_lags_the_robot_by_less_than_a_voxel() {
        let config = Config::parse(&parameters()).expect("a config");
        let (around, voxel) = (config.bounds, config.voxel_size);
        let window = window(&Floor::Odometry, &around, voxel);
        let robot_x = 0.99 * voxel.get();
        assert_eq!(window.rolled_toward([robot_x, 0.0], voxel), window);
        let corner_reach = around.max[0].hypot(around.max[1]);
        assert!(
            robot_x + corner_reach <= window.max[0],
            "{window:?} against the corner at {}",
            robot_x + corner_reach
        );
    }

    // On a robot with a mobile base an apply, and a detach, whose objects were placed while the
    // newest start of the odometry was another than the one the map holds, is refused saying
    // to send it again: odom stands elsewhere on the floor in each. Once the map takes the new
    // start, each goes in.
    #[test]
    fn an_apply_or_a_detach_placed_in_another_start_is_refused() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), false);
        measure_at(&node, after(1_000), still());
        let robot = node.frame.to_string();
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        starts.send_replace(Some(after(1)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        let bases = bases_at(&node.arms, None);
        let hand = grasp_pose(&node.arms, &bases, &still().arms, "openarm_left_tcp");
        let in_robot = |id: &str, center: [f64; 3]| {
            objects(vec![ApplyCollisionObjectsObjectsItem {
                frame: Some(robot.clone()),
                ..cube("add", id, center)
            }])
        };
        applied(&node, &in_robot("cup", hand.translation.vector.into())).expect("added");
        attached(&node, &attach_to_the_left_hand("cup")).expect("attached");
        let detach = apply_attached_collision_object::RequestData {
            operation: "detach".to_string(),
            ..attach_to_the_left_hand("cup")
        };
        let refusal = |message: &str| Err(Refusal::PreconditionFailed(message.to_string()));
        starts.send_replace(Some(after(2)));
        assert_eq!(
            applied(&node, &in_robot("box", BESIDE)).map_err(refused),
            refusal("the odometry started over while the objects were placed: apply them again")
        );
        assert_eq!(
            attached(&node, &detach),
            refusal("the odometry started over while the object was placed: detach it again")
        );
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        applied(&node, &in_robot("box", BESIDE)).expect("added in the new start");
        attached(&node, &detach).expect("detached in the new start");
    }

    // On a robot with a mobile base, a frame or an object read before the odometry's first
    // start stands in no start: the intake skips the frame and an apply is refused saying to
    // apply the objects again. Once the odometry starts, the first start empties nothing, and
    // a frame and an apply read in it go in.
    #[test]
    fn what_is_read_before_the_odometrys_first_start_is_not_admitted() {
        let (node, starts) = started_on_a_mobile_base(&no_wait(), true);
        measure(&node, 1_000, 1_200);
        let robot = node.frame.to_string();
        place_in_tree(
            &node,
            "base",
            ("odom", &robot),
            after(1_000),
            FloorPose::ORIGIN,
            after(1),
        );
        assert_eq!(node.odometry_start(), OdometryStart::Unstarted);
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let read_now = |ms: u64| PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: Isometry3::identity(),
            stamp: Stamp::from_time(after(ms)).expect("a stamp"),
            odometry_start: node.odometry_start(),
        };
        let away = [BESIDE[0], -BESIDE[1], BESIDE[2]];
        let a_box = objects(vec![ApplyCollisionObjectsObjectsItem {
            frame: Some(robot),
            ..cube("add", "box", away)
        }]);
        on_a_runtime(|| intake.take(&frame_seeing(after(1_100), 300), &read_now(1_100)));
        assert!(
            !occupied_at(&node, BESIDE),
            "a frame read before the first start"
        );
        assert_eq!(
            applied(&node, &a_box).map_err(refused),
            Err(Refusal::PreconditionFailed(
                "the odometry had given no start when the objects were placed: apply them again"
                    .to_string()
            ))
        );
        starts.send_replace(Some(after(1)));
        empty_on_a_new_start(&node, *node.odometry_start.borrow());
        on_a_runtime(|| intake.take(&frame_seeing(after(1_150), 300), &read_now(1_150)));
        assert!(
            occupied_at(&node, BESIDE),
            "a frame read in the first start"
        );
        applied(&node, &a_box).expect("added in the first start");
    }

    // On a robot with a mobile base whose launcher leaves transforms vacant, every plan and check
    // is refused naming the slot to bind, as a vacant lift_state refuses them: the robot frame,
    // where the node then holds the map and the objects, moves with the base.
    #[test]
    fn a_mobile_base_with_transforms_vacant_refuses_every_plan_and_check() {
        let model = Described::edited("openarm_v2", on_a_mobile_base, str::to_string)
            .model()
            .expect("OpenArm v2 on a mobile base");
        let config = Config::parse(&parameters()).expect("a config");
        let (followed, _starts) = followed(&config, NodeClock::wall());
        let node: Node = start(
            config,
            followed,
            "OpenArm v2 on a mobile base",
            model,
            false,
            false,
            false,
        )
        .expect("the node starts");
        measure_at(&node, after(1_000), still());
        assert_eq!(
            snapshot(&node),
            Err(Refusal::PreconditionFailed(
                "the robot frame is base_footprint, a mobile base's, and the launcher leaves the \
                 planner's transforms vacant; bind transforms"
                    .to_string()
            ))
        );
    }

    // On a robot with a mobile base a frame whose window reaches past the voxel tree, 655.36 m
    // from odom's origin at 2 cm voxels, is skipped naming the robot frame's distance from
    // odom's origin and the voxel size to raise.
    #[test]
    fn a_frame_past_the_voxel_tree_names_the_robots_distance_from_odom() {
        let (node, _starts) = started_on_a_mobile_base(&parameters(), true);
        measure(&node, 1_000, 1_200);
        let node = Arc::new(node);
        let mut intake = intake(node.clone());
        let far = PlacedFrame {
            color_in_map: above(BESIDE),
            robot_in_map: Isometry3::translation(700.0, 0.0, 0.0),
            stamp: Stamp::from_time(after(1_000)).expect("a stamp"),
            odometry_start: OdometryStart::Started(after(1)),
        };
        on_a_runtime(|| intake.take(&frame_at(after(1_000)), &far));
        let waiting = lock(&node.map).waiting.reason().to_string();
        assert!(
            waiting.contains("the robot frame stands 700.00 m from odom's origin"),
            "{waiting}"
        );
        assert!(
            waiting.ends_with("at voxel_size_m 0.02: give a larger voxel_size_m"),
            "{waiting}"
        );
    }
}
