//! The node: its state, the followers of the arms' joint positions and of the depth
//! frames, and the action and the services of motion_planning, the planning scene's
//! among them.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::{ControlFlow, Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use camera_core::depth_camera::{
    self, DepthCameraError, DepthExtrinsics, DepthIntrinsics, read_depth_camera,
};
use camera_core::encoding::DEPTH_ENCODING;
use camera_core::geometry::depth_unit_is_valid;
use camera_core::pinhole::{Pinhole, PixelRays};
use chain_kinematics::ChainFrame;
use chain_kinematics::nalgebra::Isometry3;
use collision_geometry::chain::BodyGeometry;
use control_core::fault::Fault;
use control_core::geometry::{Placed, Pose, Stamped, pose_arrays};
use control_core::latched_log::LatchedLog;
use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use control_core::robot_tree::{PlaceError, RobotTree};
use control_core::sync::wait_for;
use control_core::{asking, receiving, serving};
use frame_tree::{FrameName, LookupTime, Stamp, Transform};
use motion_planning_core::{
    Arm, ArmGoal, Arms, AttachRequest, Body, CartesianFailure, CartesianRequest, CheckFailure,
    CheckRequest, Clearances, Collisions, Contact, DepthCamera, Goal, Holder, IkGoalSampler,
    ObjectRequest, PathCheck, PathFault, PathOrientation, PlanFailure, PlanRequest, PlanningScene,
    Reference, RobotLinks, RobotPart, Scene, SceneError, SelfModel, StartFault, Vacated,
    cartesian_path, check_path, insert_cut_out, iteration_bound, plan_path, start_inside_limits,
};
use occupancy_map::{DistanceField, MeshFilterSettings, Scan, VoxelMap};
use ompl_bridge::PLANNING_THREADS;
use peppygen::consumed_services::camera::depth_stream_info;
use peppygen::consumed_services::geometry::{get_depth_intrinsics, get_depth_to_color_extrinsics};
use peppygen::consumed_services::identity::{get_description, get_identity};
use peppygen::consumed_topics::camera::depth_stream;
use peppygen::consumed_topics::limb_state::limb_states;
use peppygen::consumed_topics::transforms::transforms;
// Named apart from the occupancy_map crate, which holds the map itself.
use peppygen::clock::PeppyClock;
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
use tracing::{error, info};

use crate::config::{Config, MeshFilterParameters, UnseenSpace};
use crate::fingers::{FingerFault, riders_of_the_arms, with_held_objects};
use crate::follow::follow_tree;
use crate::history::{ArmJoints, History, Measured};
use crate::intake::robot_meshes;
use crate::known_free::{
    ArmSweep, Carrying, KnownFree, View, VoxelGrid, VoxelSet, add_joint_path, joint_path_states,
    opening_steps, sweep_step,
};
use crate::own_body::OwnBody;
use crate::request::{
    ArmGoals, ArmStarts, CartesianQuery, CheckQuery, PlanQuery, RequestError, listed,
    moving_clearances, parse_cartesian, parse_check, parse_plan,
};
use crate::robot::{ArmModel, RobotModel, model};
use crate::scene::{
    ObjectEntry, UnplacedObjects, attach_request, origin, place_objects, read_objects,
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
/// How often the sweep of the space the robot shows clear takes its newest measured state.
const SWEEP_INTERVAL: Duration = Duration::from_millis(50);
/// How long a plan refused on space the camera has not seen is tried again on the map as
/// the camera saw it, to tell whether that space is the cause.
const UNSEEN_PROBE_TIME: Duration = Duration::from_secs(1);
/// The seed of every goal search. The map's stamp joins it for OMPL and CHOMP.
/// The same request on the same stamped map repeats when no part ends at its
/// deadline. An `rrt_star` plan plans until its deadline, so its path depends on how far
/// it got by then.
const PLAN_SEED: u32 = 1;

/// Why a plan or a check is refused while the camera has given the map no frame; the
/// refusal names what the map waits on after it.
pub const NO_DEPTH_FRAME: &str =
    "the map has taken in no depth frame since the planner started or the map was cleared";
/// What the map waits on while no fault holds the camera's frames back.
const AWAITING_FRAME: &str = "no depth frame has reached the map yet";
/// Why a plan, a check or an attach is refused before the arms' joint positions are
/// measured.
const NO_JOINTS: &str = "no joint positions of the arms have been measured yet; ask again \
                         once limb_state publishes every arm's joints and every gripper's opening";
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
const CLEAR_OR_ALLOW_WAY_OUT: &str = "move the arms clear first, or if either body is a \
                                      scene object, allow the pair with set_allowed_collision";
/// What a refusal says after its fault when, with unseen_space "occupied", the request
/// passes on the map as the camera saw it.
const UNSEEN_CAUSE: &str = "the cause is space the camera has not seen, which counts as \
                            occupied: let the camera see it first, or move through space it \
                            has seen";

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
    Linked(Box<CameraLinks>),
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
        ([Some(camera), Some(geometry)], true) => CameraSlots::Linked(Box::new(CameraLinks {
            camera: camera.clone(),
            geometry: geometry.clone(),
        })),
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

/// The map, the stamp of the last depth frame it took in, what it waits on while it has
/// none, and the instant of the newest joint positions measured when it was last
/// cleared: a frame stamped at or before that instant marks nothing.
struct Map {
    voxels: Voxels,
    stamp: Option<SystemTime>,
    /// Where the camera stood at the newest depth frame the map took, which a clear keeps;
    /// none before any.
    view: Option<View>,
    waiting: Waiting,
    cleared_at: Option<SystemTime>,
    /// How many times the map has been cleared.
    clears: u64,
}

/// The voxels of the map and how many times they may have changed: any mutable access counts.
struct Voxels {
    map: VoxelMap,
    changes: u64,
}

impl Deref for Voxels {
    type Target = VoxelMap;

    fn deref(&self) -> &VoxelMap {
        &self.map
    }
}

impl DerefMut for Voxels {
    fn deref_mut(&mut self) -> &mut VoxelMap {
        self.changes += 1;
        &mut self.map
    }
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
    fn clear_at(&mut self, at: Option<SystemTime>) {
        self.voxels.clear();
        self.cleared_at = at;
        self.clears += 1;
        if self.stamp.take().is_some() {
            self.wait_on(Waiting::Passing(AWAITING_FRAME.to_string()));
        }
    }

    /// Notes that the map waits on `waiting` while it holds no frame; a lasting fault
    /// stays.
    fn wait_on(&mut self, waiting: Waiting) {
        if !matches!(self.waiting, Waiting::Lasting(_)) {
            self.waiting = waiting;
        }
    }
}

/// What the node holds.
struct Node<const N: usize, const D: usize, const K: usize> {
    config: Config,
    /// The robot frame, the URDF's root link: the frame of the plans, the planning scene and
    /// the map, of each depth frame's sensor and of the robot cut out of it.
    frame: FrameName,
    /// The robot's tree, which places each goal, request and object at its timestamp and
    /// the camera at the stamp of each depth frame.
    tree: Arc<RobotTree>,
    /// Whether the launcher binds a publisher of the robot's tree to the transforms slot: with
    /// none, the tree holds no transform, and the robot frame is the root of its own chain.
    tree_bound: bool,
    /// The clock of the robot's tree, which times an answer whose robot frame holds at every
    /// time (`report_time`).
    clock: PeppyClock,
    arms: PerArm<ArmModel<N>, K>,
    /// The robot's body around its arms, which the map cuts out of each frame.
    body: BodyGeometry,
    /// The robot's own body, its grippers at the openings it was built with.
    own: OwnBody<N, K>,
    /// The collision objects, the objects attached to the arms' grasp links, and the
    /// pairs allowed to touch, with where each object no link carries stands in the root
    /// of its frame's chain.
    scene: Mutex<HeldScene>,
    map: Mutex<Map>,
    /// The measured joint positions and gripper openings, which a depth frame waits on
    /// until they reach its stamp.
    history: watch::Sender<History<N, K>>,
    /// How many times the history has restarted on a clock that stepped back.
    restarts: AtomicU64,
    /// Whether the launcher bound a slot of the depth camera.
    camera_linked: bool,
    /// What plans and checks count free of the space no ray has reached, with unseen_space
    /// "occupied"; none with "free".
    unseen: Option<UnseenOccupied<N, K>>,
    /// The last map and field a plan or a check ran on, one of each `MapOf`.
    counted: [Mutex<Option<Arc<CountedMap>>>; 2],
}

/// What plans and checks count free of the space no ray of the camera has reached, which
/// counts occupied elsewhere: what the robot's fixed body and the known-free joint paths
/// hold, and what the robot's measured bodies swept since the map was last cleared.
struct UnseenOccupied<const N: usize, const K: usize> {
    known: KnownFree,
    sweep: Mutex<Sweep<N, K>>,
}

/// The voxels the robot's measured bodies swept, its fixed body's among them, since the
/// map's `clears`-th clear, and each arm's sweep.
struct Sweep<const N: usize, const K: usize> {
    clears: u64,
    swept: VoxelSet,
    arms: PerArm<ArmSweep<N>, K>,
}

impl<const N: usize, const K: usize> Sweep<N, K> {
    /// The sweep after the map's `clears`-th clear: the robot's fixed body alone.
    fn after(known: &KnownFree, clears: u64) -> Self {
        Self {
            clears,
            swept: known.body.clone(),
            arms: PerArm::from_fn(|_| ArmSweep::default()),
        }
    }
}

impl<const N: usize, const K: usize> UnseenOccupied<N, K> {
    /// The sweep with the robot at `measured`, the newest measurement, taken in, each arm's
    /// links carrying the fingers of `own` and the objects `scene` attaches to its grasp
    /// link. After a clear of the map it starts again from the fixed body while every arm
    /// stands at the start of its known-free joint path, or has none; an arm that stands
    /// elsewhere keeps the sweep, the space it came through among it.
    fn take<const D: usize>(
        &self,
        node: &Node<N, D, K>,
        measured: &Measured<N, K>,
        own: &OwnBody<N, K>,
        scene: &PlanningScene,
    ) -> std::result::Result<MutexGuard<'_, Sweep<N, K>>, FingerFault> {
        let mut sweep = lock(&self.sweep);
        let clears = lock(&node.map).clears;
        if sweep.clears != clears {
            if at_known_free_starts(node, measured) {
                *sweep = Sweep::after(&self.known, clears);
            } else {
                sweep.clears = clears;
            }
        }
        let at = node.history.borrow().latest_at();
        let Sweep { swept, arms, .. } = &mut *sweep;
        for model in node.arms.iter() {
            let riders = with_held_objects(own.fingers(model.id, &model.geometry)?, model, scene);
            let arm = Arm::new(&model.name, &model.geometry).riding(&riders)?;
            let q = &measured.arms[model.id];
            let carrying = Carrying::of(&arm, q, measured.openings[model.id]);
            arms[model.id].take(
                swept,
                &self.known.grid,
                &arm,
                (q, at),
                &carrying,
                self.known.margin,
            );
        }
        Ok(sweep)
    }

    /// Whether the sweep took each arm last where `measured` has it, its gripper at the same
    /// opening; if so, each arm stood there at `at`.
    fn stands_at(&self, measured: &Measured<N, K>, at: Option<SystemTime>) -> bool {
        let mut sweep = lock(&self.sweep);
        let stands = PerArm::<(), K>::ids()
            .all(|arm| sweep.arms[arm].took(&measured.arms[arm], measured.openings[arm]));
        if stands && let Some(at) = at {
            for arm in PerArm::<(), K>::ids() {
                sweep.arms[arm].stood_at(at);
            }
        }
        stands
    }
}

/// Whether each arm of `node` stands where `measured` has it within the start tolerance of
/// the first position of its known-free joint path, or has no such path.
fn at_known_free_starts<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    measured: &Measured<N, K>,
) -> bool {
    let tolerance = node.config.start_tolerance.get();
    node.arms.iter().all(|model| {
        let start = node
            .config
            .known_free
            .joint_paths
            .get(&model.name)
            .and_then(|path| path.first());
        start.is_none_or(|start| {
            start
                .iter()
                .zip(&measured.arms[model.id])
                .all(|(start, q)| (start - q).abs() <= tolerance)
        })
    })
}

/// The planning scene as the node holds it: the scene, and where each object no link carries
/// stands in the root of its frame's chain, the frame that holds still across a move of the
/// robot, by its id. The scene holds each such object in the robot frame where the last
/// `Placements` moved it.
struct HeldScene {
    scene: PlanningScene,
    roots: BTreeMap<String, Stamped<Pose>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `value` in `frame` at the latest time.
fn at_latest<T>(frame: &FrameName, value: T) -> Stamped<T> {
    Stamped::parse(frame.as_str(), None, value).expect("a frame name names a frame")
}

/// The pose in the robot frame of the grasp link `link` with the arms at `arms`.
///
/// # Panics
///
/// When `link` is no arm's grasp link: the scene attaches objects to grasp links alone.
fn grasp_pose<const N: usize, const K: usize>(
    models: &PerArm<ArmModel<N>, K>,
    arms: &ArmJoints<N, K>,
    link: &str,
) -> Isometry3<f64> {
    let arm = models
        .iter()
        .find(|arm| arm.grasp_link == link)
        .expect("the scene attaches objects to grasp links alone");
    arm.geometry.chain().root_ee_pose(&arms[arm.id])
}

impl<const N: usize, const D: usize, const K: usize> Node<N, D, K> {
    /// Only a newer measurement, at least a frame interval later, can update the map.
    /// A clear or a clock restart removes the previous stamp.
    fn too_early(&self, at: SystemTime) -> bool {
        lock(&self.map).stamp.is_some_and(|last| {
            at.duration_since(last).unwrap_or_default() < self.config.frame_interval
        })
    }

    /// A delayed arrival cannot displace a newer frame whose joints are ready.
    /// A frame ahead of the joints leaves room for an earlier usable image.
    fn offer_frame(&self, newest: &watch::Sender<Newest>, frame: depth_stream::Message) {
        let restarts = self.restarts.load(Ordering::SeqCst);
        let at = frame.header.timestamp;
        newest.send_if_modified(|pending| {
            if let Some(previous) = pending
                && previous.restarts == restarts
                && previous.frame.header.timestamp > at
                && (self.too_early(at)
                    || self
                        .history
                        .borrow()
                        .latest_at()
                        .is_some_and(|latest| previous.frame.header.timestamp <= latest))
            {
                return false;
            }
            *pending = Some(Arrival {
                restarts,
                frame: Arc::new(frame),
            });
            true
        });
    }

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

    /// `stamped` in the robot frame, placed by the robot's tree at its timestamp within
    /// `lookup_timeout`, or the failure of the placement.
    fn place<T: Placed>(&self, stamped: &Stamped<T>) -> std::result::Result<T, PlaceError> {
        wait_for(self.tree.place(stamped, &self.frame, self.lookup_timeout()))
            .map(|placed| placed.value)
    }

    /// `stamped` in the root of its frame's chain, placed by the robot's tree at its timestamp
    /// within `lookup_timeout` and stamped there at the latest time, or the failure of the
    /// placement. With no publisher of the tree bound, a value in the robot frame stands in the
    /// robot frame, the root of its own chain, at once, as a lookup of the robot frame in itself
    /// places it; a bound tree that holds no transform of the robot frame refuses it with
    /// unknown_frame.
    fn place_in_root<T: Placed + Clone>(
        &self,
        stamped: &Stamped<T>,
    ) -> std::result::Result<Stamped<T>, PlaceError> {
        if !self.tree_bound && *stamped.frame() == self.frame {
            return Ok(at_latest(&self.frame, stamped.value().clone()));
        }
        wait_for(self.tree.place_in_root(stamped, self.lookup_timeout()))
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
    ///
    /// # Panics
    ///
    /// When the node's clock has no time, as a simulation's before its first tick.
    fn report_time(&self, time: Option<Stamp>) -> SystemTime {
        match time {
            Some(time) => time.time(),
            None => self
                .clock
                .now()
                .expect("a report goes out once the clock has started"),
        }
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

    /// The newest measurement.
    fn latest(&self) -> Option<Measured<N, K>> {
        self.history.borrow().latest()
    }

    /// The robot's own body with the grippers at the openings of `measured`, or at the
    /// openings it was built with when nothing is measured.
    fn own_at(&self, measured: Option<&Measured<N, K>>) -> OwnBody<N, K> {
        let mut own = self.own.clone();
        if let Some(measured) = measured {
            own.set_openings(&measured.openings);
        }
        own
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
    let (tree, clock) = match robot_tree(&runner, &config).await {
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
        tree,
        clock,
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
    tree: Arc<RobotTree>,
    clock: PeppyClock,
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
                (self.tree, self.clock),
                &self.model_id,
                model,
                linked,
                tree_bound(&self.runner),
            )
            .map_err(|e| e.to_string())
        });
        serve_robot(self.runner, self.fault, self.model_id, started, slots);
    }
}

/// Serves the node `started` for the robot of model `model_id`, with its followers and
/// servers, the camera's map as the launcher bound its `slots`. A model that failed to
/// build, or to start, raises `fault`.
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
    if node.unseen.is_some() {
        tokio::spawn(follow_sweep(runner.clone(), node.clone()));
    }
    match slots {
        CameraSlots::Linked(links) => {
            tokio::spawn(follow_depth(runner.clone(), node.clone(), *links));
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

/// The node at start: the model of the robot of model `model_id`, the robot's tree and its
/// clock, filled by a publisher of the tree when `tree_bound`, an empty scene of the robot's
/// links, and an empty map, which reads a camera when `camera_linked`.
fn start<const N: usize, const D: usize, const K: usize>(
    config: Config,
    (tree, clock): (Arc<RobotTree>, PeppyClock),
    model_id: &str,
    model: RobotModel<N, D, K>,
    camera_linked: bool,
    tree_bound: bool,
) -> std::result::Result<Node<N, D, K>, Box<dyn std::error::Error + Send + Sync>> {
    let RobotModel {
        frame,
        arms,
        body,
        own,
    } = model;
    let links = RobotLinks::new(
        arms.iter()
            .flat_map(|arm| arm.link_names.iter().cloned())
            .chain(body.link_names().map(str::to_string)),
        arms.iter().map(|arm| arm.grasp_link.to_string()),
    );
    let voxels = VoxelMap::new(frame.clone(), config.voxel_size, config.bounds)?;
    info!(
        "motion planner: {}, {} m voxels, world clearance {} m, self clearance {} m, {} attempts",
        model_id,
        config.voxel_size.get(),
        config.world_clearance_m,
        config.self_clearance_m,
        config.planning_attempts
    );
    let unseen = match config.known_free.unseen_space {
        UnseenSpace::Free => None,
        UnseenSpace::Occupied => {
            let known = known_free(&config, &voxels, &arms, &own)?;
            Some(UnseenOccupied {
                sweep: Mutex::new(Sweep::after(&known, 0)),
                known,
            })
        }
    };
    let history = History::new(HISTORY_SPAN);
    Ok(Node {
        config,
        frame,
        tree,
        tree_bound,
        clock,
        arms,
        body,
        own,
        scene: Mutex::new(HeldScene {
            scene: PlanningScene::new(links),
            roots: BTreeMap::new(),
        }),
        map: Mutex::new(Map {
            voxels: Voxels {
                map: voxels,
                changes: 0,
            },
            stamp: None,
            view: None,
            waiting: Waiting::Passing(AWAITING_FRAME.to_string()),
            cleared_at: None,
            clears: 0,
        }),
        history: watch::Sender::new(history),
        restarts: AtomicU64::new(0),
        camera_linked,
        unseen,
        counted: [Mutex::new(None), Mutex::new(None)],
    })
}

/// What plans and checks count free of the space no ray has reached before any
/// measurement, on the map `voxels`: the voxels within the margin of the robot's fixed body,
/// of each arm along its known-free joint path as a joint path plays it either way, its
/// fingers at every opening of its gripper, in steps from shut to fully open, and each voxel
/// whose center lies in a known-free box. Refused, naming known_free_joint_paths, for a path
/// of an arm the robot does not have, or a position of another count of joints than its
/// arm's.
fn known_free<const N: usize, const K: usize>(
    config: &Config,
    voxels: &VoxelMap,
    arms: &PerArm<ArmModel<N>, K>,
    own: &OwnBody<N, K>,
) -> std::result::Result<KnownFree, Box<dyn std::error::Error + Send + Sync>> {
    let started = Instant::now();
    let grid = VoxelGrid::of(voxels, &config.bounds);
    let margin = crate::known_free::margin(config.world_clearance_m, voxels.voxel_size());
    let mut body = VoxelSet::empty(&grid);
    for (_, pieces) in own.model.clone().fixed_pieces_in_root() {
        body.add_bodies(&grid, pieces.into_iter().map(Body::Piece), margin);
    }
    let mut assumed = VoxelSet::empty(&grid);
    for (name, positions) in &config.known_free.joint_paths {
        let Some(model) = arms.iter().find(|arm| arm.name == *name) else {
            let names: Vec<&str> = arms.iter().map(|arm| arm.name.as_str()).collect();
            return Err(format!(
                "known_free_joint_paths names {name:?}, no arm of the robot; its arms are {}",
                names.join(", ")
            )
            .into());
        };
        let positions = positions
            .iter()
            .map(|q| <[f64; N]>::try_from(q.as_slice()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| {
                format!(
                    "known_free_joint_paths gives {name} a position of other than its {N} joints"
                )
            })?;
        let Some(first) = positions.first() else {
            continue;
        };
        let fingers_at = |opening: f64| {
            let mut own = own.clone();
            own.set_openings(&PerArm::from_fn(|_| opening));
            own.fingers(model.id, &model.geometry)
        };
        let step = sweep_step(voxels.voxel_size());
        let (shut, open) = (fingers_at(0.0)?, fingers_at(1.0)?);
        let count = opening_steps(
            &Arm::new(&model.name, &model.geometry).riding(&shut)?,
            &Arm::new(&model.name, &model.geometry).riding(&open)?,
            first,
            step,
        );
        let fingers = (0..=count)
            .map(|k| fingers_at(k as f64 / count as f64))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let at_openings = fingers
            .iter()
            .map(|riders| Arm::new(&model.name, &model.geometry).riding(riders))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let states = joint_path_states(&at_openings[0], &positions, step);
        add_joint_path(&mut assumed, &grid, &at_openings, &states, margin);
    }
    for [min, max] in &config.known_free.boxes {
        assumed.add_box(&grid, *min, *max);
    }
    info!(
        "unseen space counts occupied: the fixed body frees {} voxels, and the known-free joint \
         paths within {margin} m and the known-free boxes {}, in {:?}",
        body.count(),
        assumed.count(),
        started.elapsed()
    );
    Ok(KnownFree {
        grid,
        margin,
        body,
        assumed,
        free_above_seen_m: config.known_free.free_above_seen_m,
        top_under_view_m: config.known_free.top_under_view_m,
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

/// Takes the robot's newest measured state into the sweep of the space it shows clear every
/// `SWEEP_INTERVAL`, off the path that records limb_states, while unseen space counts
/// occupied.
async fn follow_sweep<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let Some(unseen) = &node.unseen else {
        return;
    };
    let token = runner.cancellation_token().clone();
    let faults = LatchedLog::warn("the sweep of the robot's measured bodies");
    let mut ticks = tokio::time::interval(SWEEP_INTERVAL);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            _ = token.cancelled() => return,
            _ = ticks.tick() => {}
        }
        match tokio::task::block_in_place(|| sweep_newest(&node, unseen)) {
            Ok(()) => faults.success(),
            Err(fault) => faults.failure(fault),
        }
    }
}

/// Takes the robot's newest measured state into the sweep of `unseen`, unless it took it
/// last.
fn sweep_newest<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    unseen: &UnseenOccupied<N, K>,
) -> std::result::Result<(), FingerFault> {
    let Some(measured) = node.latest() else {
        return Ok(());
    };
    let at = node.history.borrow().latest_at();
    if unseen.stands_at(&measured, at) {
        return Ok(());
    }
    let scene = lock(&node.scene).scene.clone();
    let own = node.own_at(Some(&measured));
    unseen.take(node, &measured, &own, &scene).map(drop)
}

/// Records one limb_states message in the history, at its stamp: each arm's joint
/// positions and each gripper's opening.
fn record<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    message: &limb_states::Message,
    malformed: &LatchedLog,
) {
    let measured = measured_limbs(&node.arms, message);
    match measured {
        Some(measured) => {
            push_measured(node, message.timestamp, &measured);
            malformed.success();
        }
        None => malformed.failure(format!(
            "each limb_states message must give every arm and gripper once, with {N} finite \
             joint positions per arm and one finite opening per gripper"
        )),
    }
}

/// Records `measured` in the history at `at`. A stamp before the newest restarts the
/// history on a clock that stepped back, and clears the map at that stamp; the frames that
/// wait for joint positions on the clock before it are dropped (`WaitingFrames`).
fn push_measured<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    at: SystemTime,
    measured: &Measured<N, K>,
) {
    node.history.send_modify(|history| {
        if history.latest_at().is_some_and(|newest| at < newest) {
            let mut map = lock(&node.map);
            node.restarts.fetch_add(1, Ordering::SeqCst);
            map.clear_at(Some(at));
            info!(
                "limb_states stepped back to {at:?}, restarting the history and clearing the map"
            );
        }
        history.push(at, measured);
    });
}

fn measured_limbs<const N: usize, const K: usize>(
    models: &PerArm<ArmModel<N>, K>,
    message: &limb_states::Message,
) -> Option<Measured<N, K>> {
    if message.arm_names.len() != K
        || message.joints_per_arm.len() != K
        || message.joint_positions.len() != K * N
        || message.gripper_names.len() != K
        || message.gripper_openings.len() != K
        || message
            .joints_per_arm
            .iter()
            .any(|&count| count as usize != N)
        || !message
            .joint_positions
            .iter()
            .chain(&message.gripper_openings)
            .all(|value| value.is_finite())
    {
        return None;
    }
    let arms = PerArm::from_fn(|arm| {
        let index = message
            .arm_names
            .iter()
            .position(|name| *name == models[arm].name)?;
        message.joint_positions[index * N..(index + 1) * N]
            .try_into()
            .ok()
    })
    .transpose()?;
    let openings = PerArm::from_fn(|arm| {
        let index = message
            .gripper_names
            .iter()
            .position(|name| *name == models[arm].gripper_name)?;
        Some(message.gripper_openings[index])
    })
    .transpose()?;
    Some(Measured { arms, openings })
}

/// The depth camera as the map reads it, as its geometry and its stream describe it.
struct DepthStream {
    /// The camera's geometry: its frame, its color optical frame, which each depth frame
    /// names, the depth optical frame in it, the lens, the depth model and the alignment
    /// each depth frame carries.
    geometry: depth_camera::DepthCamera,
    /// The rays of the lens's pixels, made one time.
    rays: PixelRays,
    /// Meters per depth count.
    depth_unit: f32,
    /// The mesh filter of the node's parameters, drawing between the depths the depth
    /// stream reports.
    mesh_filter: MeshFilterSettings,
}

impl DepthStream {
    /// The depth stream of the camera whose color optical frame stands at `color_in_robot`
    /// in the robot frame.
    fn depth_at(&self, color_in_robot: &Transform) -> DepthCamera<'_> {
        DepthCamera::new(
            color_in_robot,
            &self.geometry.depth_in_color,
            &self.rays,
            self.geometry.depth_model,
            self.depth_unit,
        )
    }

    fn admits(&self, frame: &depth_stream::Message) -> std::result::Result<(), String> {
        self.geometry
            .admits_frame(&frame.header.align_mode, &frame.header.frame)
            .map_err(|error| error.to_string())?;
        check_size(&self.geometry, "depth_stream", frame.width, frame.height)
    }
}

fn check_size(
    camera: &depth_camera::DepthCamera,
    source: &str,
    width: u32,
    height: u32,
) -> std::result::Result<(), String> {
    let lens = &camera.lens;
    if (width, height) != (lens.width(), lens.height()) {
        return Err(format!(
            "{source} gives {width}x{height} pixels but get_depth_intrinsics gives {}x{}",
            lens.width(),
            lens.height()
        ));
    }
    Ok(())
}

/// The rays of the outer corners of the image of `lens`, in order around it: (x, y) of the
/// ray through (x, y, 1) in the optical frame, half a pixel past the centers of the corner
/// pixels.
fn image_corners(lens: &Pinhole) -> [[f64; 2]; 4] {
    let (right, bottom) = (
        f64::from(lens.width()) - 0.5,
        f64::from(lens.height()) - 0.5,
    );
    [(-0.5, -0.5), (right, -0.5), (right, bottom), (-0.5, bottom)].map(|(u, v)| {
        let (x, y) = lens.ray(u, v);
        [x, y]
    })
}

/// The stream and geometry must describe the same pixels before the node caches their rays.
fn check_stream(
    camera: &depth_camera::DepthCamera,
    stream: &depth_stream_info::ResponseData,
) -> std::result::Result<(), String> {
    check_size(camera, "depth_stream_info", stream.width, stream.height)?;
    if stream.encoding != DEPTH_ENCODING {
        return Err(format!(
            "depth_stream_info gives {:?}, the map reads {DEPTH_ENCODING:?} depth frames",
            stream.encoding
        ));
    }
    if !depth_unit_is_valid(stream.depth_unit) {
        return Err(format!(
            "depth_stream_info gives depth_unit {}, expected a positive finite number of meters",
            stream.depth_unit
        ));
    }
    Ok(())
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
        match describe_camera(runner, links, &node.config.mesh_filter).await {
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

/// The depth stream of the camera that geometry and camera describe, its mesh filter that
/// of `mesh_filter`.
async fn describe_camera(
    runner: &Arc<NodeRunner>,
    links: &CameraLinks,
    mesh_filter: &MeshFilterParameters,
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
    let mesh_filter = mesh_filter_between_the_depths(
        mesh_filter,
        intrinsics.min_depth_m,
        intrinsics.max_depth_m,
    )?;
    let info = depth_stream_info::poll(runner, &links.camera, SERVICE_TIMEOUT)
        .await
        .map_err(|e| format!("depth_stream_info: {e}"))?
        .data;
    check_stream(&geometry, &info)?;
    info!(
        "depth camera in {}: depth {}x{}, align_mode {:?}",
        geometry.frame,
        geometry.lens.width(),
        geometry.lens.height(),
        geometry.align_mode
    );
    Ok(DepthStream {
        rays: PixelRays::of(&geometry.lens),
        geometry,
        depth_unit: info.depth_unit,
        mesh_filter,
    })
}

/// The mesh filter of `parameters` for a depth stream that reports the depths from
/// `min_depth_m` to `max_depth_m`, its clipping planes drawn from that range by
/// [`MeshFilterSettings::for_depth_range`]: the far plane at `max_depth_m`, the near plane
/// `padding_offset_m` short of `min_depth_m`, 1 cm from the lens at the nearest. Refused,
/// naming the values, for a `min_depth_m` that is not a finite number of 0 or more, a
/// `max_depth_m` that is not a finite number above 0, a `min_depth_m` at or past
/// `max_depth_m`, and a `max_depth_m` at or short of the near plane.
fn mesh_filter_between_the_depths(
    parameters: &MeshFilterParameters,
    min_depth_m: f64,
    max_depth_m: f64,
) -> std::result::Result<MeshFilterSettings, String> {
    let least = NonNegativeFinite::parse(min_depth_m).map_err(|_| {
        format!(
            "get_depth_intrinsics: min_depth_m is {min_depth_m}; it is a finite number of 0 or \
             more"
        )
    })?;
    let most = PositiveFinite::parse(max_depth_m).map_err(|_| {
        format!(
            "get_depth_intrinsics: max_depth_m is {max_depth_m}; it is a finite number more \
             than 0"
        )
    })?;
    MeshFilterSettings::for_depth_range(
        least,
        most,
        parameters.shadow_threshold,
        parameters.padding_offset,
        parameters.padding_scale,
    )
    .map_err(|e| format!("get_depth_intrinsics: {e}"))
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

/// A frame and the joint history it arrived in, even when a restart comes before
/// the intake reads its channel.
#[derive(Clone)]
struct Arrival {
    restarts: u64,
    frame: Arc<depth_stream::Message>,
}

type Newest = Option<Arrival>;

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
    tokio::spawn(take_frames(runner.clone(), node.clone(), links, frames));
    receiving::receive(
        "depth_stream",
        token.cancelled(),
        async move || subscription.next().await,
        async move |(_producer, frame)| {
            node.offer_frame(&newest, frame);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// The robot's tree on the planner's clock, its cache window `config`'s, filled by the
/// followers of the transforms link when the launcher binds a publisher to it, and empty
/// otherwise, with that clock.
async fn robot_tree(
    runner: &Arc<NodeRunner>,
    config: &Config,
) -> Result<(Arc<RobotTree>, PeppyClock)> {
    let clock = peppygen::clock::init(runner).await?;
    let tree = RobotTree::new(
        config.cache_window,
        control_core::node_clock!(runner, clock),
    )
    .map_err(|e| peppygen::Error::Node(e.into()))?;
    let tree = Arc::new(tree);
    if tree_bound(runner) {
        follow_tree(runner, tree.clone()).await?;
    }
    Ok((tree, clock))
}

/// How a depth frame's wait for the robot's tree ends.
enum Placing {
    /// The tree places the camera's color optical frame in the robot frame at the
    /// frame's stamp.
    Placed {
        color_in_robot: Transform,
        stamp: Stamp,
    },
    /// A newer frame arrived while the frame waited, and takes its place.
    Replaced,
    /// The tree cannot place the camera at the frame's stamp once the wait ran out.
    Failed(String),
}

/// Where the robot's tree of `node` places the frame that `frame`'s header names in the
/// robot frame at its stamp, waiting up to the lookup timeout on the planner's clock, as
/// tf2's message filter holds a message until the tree covers its time; a frame newer than
/// those `arrivals` has seen ends the wait. A frame the tree does not place is skipped, the
/// reason naming the lookup's failure kind.
async fn place_camera<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    frame: &depth_stream::Message,
    arrivals: &mut watch::Receiver<Newest>,
    restarts: u64,
) -> Placing {
    let stamp = match Stamp::from_time(frame.header.timestamp) {
        Ok(stamp) => stamp,
        Err(e) => return Placing::Failed(format!("its stamp: {e}")),
    };
    let camera = match FrameName::parse(&frame.header.frame) {
        Ok(camera) => camera,
        Err(e) => return Placing::Failed(format!("its header's frame: {e}")),
    };
    let lookup = node.tree.lookup_within(
        &node.frame,
        &camera,
        LookupTime::At(stamp),
        node.config.lookup_timeout,
    );
    let found = tokio::select! {
        biased;
        found = lookup => found,
        () = newer_frame(arrivals, frame.header.timestamp, restarts) => return Placing::Replaced,
    };
    let placed = found
        .map_err(|e| format!("{}: {e}", e.failure_kind()))
        .and_then(|found| {
            Transform::new(found.placement.position(), found.placement.orientation())
                .map_err(|e| e.to_string())
        });
    match placed {
        Ok(color_in_robot) => Placing::Placed {
            color_in_robot,
            stamp,
        },
        Err(reason) => Placing::Failed(format!(
            "the robot's tree places no frame {camera} in {} at its stamp: {reason}",
            node.frame
        )),
    }
}

/// Only a later capture or a new clock can displace a frame waiting for its transform.
async fn newer_frame(arrivals: &mut watch::Receiver<Newest>, at: SystemTime, restarts: u64) {
    while let Some(arrival) = next_frame(arrivals).await {
        if arrival.restarts != restarts || arrival.frame.header.timestamp > at {
            return;
        }
    }
    std::future::pending::<()>().await;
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
        if let Err(mismatch) = intake.camera.admits(&frame) {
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
        if node.too_early(frame.header.timestamp) {
            continue;
        }
        let mut arrivals = waiting.frames.clone();
        let placing = tokio::select! {
            _ = token.cancelled() => return,
            placing = place_camera(&node, &frame, &mut arrivals, waiting.restarts) => placing,
        };
        match placing {
            Placing::Placed {
                color_in_robot,
                stamp,
            } => tokio::task::block_in_place(|| {
                intake.take(&frame, &color_in_robot, stamp, waiting.restarts)
            }),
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
    /// frame interval. Meanwhile the map waits on the oldest waiting frame. A restart of the
    /// history drops the frames that wait. `None` once the follower of the frames or the
    /// history has ended.
    async fn next(&mut self) -> Option<Arc<depth_stream::Message>> {
        loop {
            self.drop_on_restart();
            self.note_arrived()?;
            let measured_at = self.history.borrow_and_update().latest_at();
            if let Some(frame) = self.take_measured(measured_at) {
                self.note_handed_off(measured_at);
                return Some(frame);
            }
            self.note_waiting(measured_at);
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
        if self.frames.has_changed().ok()? {
            let arrived = self.frames.borrow_and_update().clone();
            if let Some(frame) = arrived {
                self.arrive(frame);
            }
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
    fn note_handed_off(&self, measured_at: Option<SystemTime>) {
        match self.oldest {
            Some(_) => self.note_waiting(measured_at),
            None => self.node.wait_on(AWAITING_FRAME),
        }
    }

    /// Notes on the map that the oldest waiting frame, if one waits, waits for the joint
    /// positions at its stamp, and how far they lag it.
    fn note_waiting(&self, measured_at: Option<SystemTime>) {
        let Some(oldest) = &self.oldest else {
            return;
        };
        let lag = match measured_at {
            Some(newest) => format!(
                "{:?} after the newest limb_states message",
                oldest
                    .header
                    .timestamp
                    .duration_since(newest)
                    .unwrap_or(Duration::ZERO)
            ),
            None => "and no limb_states message has arrived".to_string(),
        };
        self.node.wait_on(format!(
            "a depth frame waits for the joint positions at its stamp, {lag}"
        ));
    }

    /// Notes `frame`'s arrival: the oldest waiting frame when none waits, else the newest.
    fn arrive(&mut self, arrival: Arrival) {
        self.drop_on_restart();
        if arrival.restarts != self.restarts {
            return;
        }
        let frame = arrival.frame;
        if self.oldest.is_none() {
            self.oldest = Some(frame);
        } else {
            self.newest = Some(frame);
        }
    }

    /// Take the latest measured capture and retain a later frame for its joints.
    fn take_measured(
        &mut self,
        measured_at: Option<SystemTime>,
    ) -> Option<Arc<depth_stream::Message>> {
        let measured_at = measured_at?;
        if let (Some(first), Some(last)) = (&self.oldest, &self.newest)
            && last.header.timestamp < first.header.timestamp
        {
            std::mem::swap(&mut self.oldest, &mut self.newest);
        }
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
async fn next_frame(frames: &mut watch::Receiver<Newest>) -> Newest {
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
    /// The frames the map skips.
    skipped: LatchedLog,
    /// Whether the intake has said that nothing can lie under the camera's view.
    told_nothing_under: bool,
}

impl<const N: usize, const D: usize, const K: usize> Intake<N, D, K> {
    fn new(node: Arc<Node<N, D, K>>, camera: DepthStream) -> Self {
        Self {
            own: node.own.clone(),
            node,
            camera,
            skipped: LatchedLog::warn("depth frame intake"),
            told_nothing_under: false,
        }
    }

    /// Takes `frame`, its camera's color optical frame at `color_in_robot` in the robot
    /// frame at `stamp`, the frame's stamp, into the map, with the robot cut out by MoveIt's
    /// mesh filter where it stood then, its grippers at their openings then and the objects
    /// attached to its grasp links held there, and the planning scene's other objects where
    /// the robot's tree places them in the robot frame then (`placements`), unless the camera
    /// took it at or before the newest joint positions measured when the map was last
    /// cleared, whenever it arrives. A frame of another encoding than `DEPTH_ENCODING`, or
    /// whose objects the tree cannot place, is skipped. The caller skips frames
    /// less than one interval past the newest observation.
    fn take(
        &mut self,
        frame: &depth_stream::Message,
        color_in_robot: &Transform,
        stamp: Stamp,
        restarts: u64,
    ) {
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
        let depth = self.camera.depth_at(color_in_robot);
        let points = match depth.points(&frame.data) {
            Ok(points) => points,
            Err(e) => return self.skip(e.to_string()),
        };
        if points.is_empty() {
            return self.skip("the depth frame has no measurements");
        }
        self.own.set_openings(&measured.openings);
        let fingers = match riders_of_the_arms(&self.own, &node.arms) {
            Ok(fingers) => fingers,
            Err(e) => return self.skip(format!("the robot's fingers: {e}")),
        };
        let placed = match placements(node, LookupTime::At(stamp)) {
            Ok(placed) => placed,
            Err(e) => {
                return self.skip(format!(
                    "the robot's tree places no object of the planning scene in {} at its stamp: \
                     {}: {e}",
                    node.frame,
                    e.error.failure_kind()
                ));
            }
        };
        let (mut held, mut map) = node.scene_and_map();
        if node.restarts.load(Ordering::SeqCst) != restarts
            || map.cleared_at.is_some_and(|cleared| at <= cleared)
        {
            return;
        }
        placed.move_into(&mut held);
        let scene = &held.scene;
        let carried =
            fingers.map(|arm, fingers| with_held_objects(fingers, &node.arms[arm], scene));
        let robot = robot_meshes(&node.arms, &node.body, &measured.arms, &carried, scene);
        let observed = insert_cut_out(
            &mut map.voxels,
            &Scan {
                frame: &node.frame,
                sensor: depth.sensor,
                points: &points,
                max_range_m: node.config.max_range_m,
            },
            &self.camera.geometry.lens,
            &robot,
            self.camera.mesh_filter,
        )
        .expect("the map and every scan stand in the robot frame");
        if !observed {
            drop(map);
            drop(held);
            return self.skip("no ray of the depth frame updates the map");
        }
        map.stamp = Some(at);
        let view = View::of(
            &Isometry3::from(&depth.sensor),
            image_corners(&self.camera.geometry.lens),
        );
        if self.node.unseen.is_some()
            && self.node.config.known_free.top_under_view_m > 0.0
            && !view.leaves_out_below()
            && !self.told_nothing_under
        {
            info!(
                "top_under_view_m is set, but nothing can lie under the depth camera's view: \
                 the point straight below the camera lies in its picture, or the camera looks \
                 straight down, so no top face continues back under it"
            );
            self.told_nothing_under = true;
        }
        map.view = Some(view);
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
    /// The scene refuses a request with rejected, but one whose grasp link stands where
    /// no measured joint positions place it yet, which plans and checks refuse with the
    /// same message.
    fn from(error: SceneError) -> Self {
        match error {
            SceneError::Unplaced(_) => Self::PreconditionFailed(NO_JOINTS.to_string()),
            _ => Self::Rejected(error.to_string()),
        }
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

/// What a plan or a check runs on, taken at once: the planning scene and the map as they
/// stand and the stamp of the map's newest frame, the arms' last measured joint
/// positions, and the robot's own body with the grippers at their measured openings.
struct Snapshot<const N: usize, const D: usize, const K: usize> {
    scene: PlanningScene,
    voxels: VoxelMap,
    /// `Voxels::changes` when the voxels were taken.
    changes: u64,
    stamp: Option<SystemTime>,
    /// Where the camera stood at the newest frame the map took.
    view: Option<View>,
    measured: ArmJoints<N, K>,
    own: OwnBody<N, K>,
    /// With unseen space counted occupied, the voxels the robot's measured bodies swept
    /// since the map was last cleared, these arms and openings among them.
    swept: Option<VoxelSet>,
}

/// The map a plan or a check runs on.
#[derive(Clone, Copy, PartialEq)]
enum MapOf {
    /// The map as plans and checks count it: with unseen_space "occupied", the space no ray
    /// has reached counted occupied where the robot does not show it clear.
    Planning,
    /// The map as the camera saw it.
    Seen,
}

/// A map as plans and checks count it, with its distances, and what it was made of.
struct CountedMap {
    changes: u64,
    view: Option<View>,
    /// None where the map counts as the camera saw it.
    swept: Option<VoxelSet>,
    map: VoxelMap,
    field: DistanceField,
}

impl<const N: usize, const D: usize, const K: usize> Snapshot<N, D, K> {
    /// The snapshot of `node`'s planning scene and map now, each object no link carries
    /// placed in the robot frame at the latest time (`placements`), with the arms where
    /// `latest` measured them and `own` at its openings; refused while a linked camera has
    /// given the map no frame, before the arms' joint positions are measured, and with the
    /// placement's failure kind, naming the objects, when the robot's tree cannot place one.
    fn of(
        node: &Node<N, D, K>,
        latest: Option<Measured<N, K>>,
        own: OwnBody<N, K>,
    ) -> std::result::Result<Self, PlacingRefusal> {
        let placed = placements(node, LookupTime::Latest)?;
        let (scene, voxels, changes, stamp, view) = {
            let (mut held, map) = node.scene_and_map();
            framed(node, &map)?;
            placed.move_into(&mut held);
            (
                held.scene.clone(),
                map.voxels.map.clone(),
                map.voxels.changes,
                map.stamp,
                map.view,
            )
        };
        let swept = match (&node.unseen, &latest) {
            (Some(unseen), Some(at)) => Some(
                unseen
                    .take(node, at, &own, &scene)
                    .map_err(|e| Refusal::AttemptFailed(format!("the robot's fingers: {e}")))?
                    .swept
                    .clone(),
            ),
            _ => None,
        };
        let measured = measured_arms(latest)?;
        Ok(Self {
            scene,
            voxels,
            changes,
            stamp,
            view,
            measured,
            own,
            swept,
        })
    }

    /// The map `on` names and its distances: the ones the last plan or check ran on, while
    /// the voxels, the camera's view and the swept space they were made of stand.
    fn counted(&self, node: &Node<N, D, K>, on: MapOf) -> Arc<CountedMap> {
        let counting = match (on, &node.unseen, &self.swept) {
            (MapOf::Planning, Some(unseen), Some(swept)) => Some((unseen, swept)),
            _ => None,
        };
        let swept = counting.map(|(_, swept)| swept);
        let last = &node.counted[usize::from(counting.is_some())];
        let made = lock(last).clone().filter(|made| {
            made.changes == self.changes && made.view == self.view && made.swept.as_ref() == swept
        });
        if let Some(made) = made {
            return made;
        }
        let started = Instant::now();
        let map = match counting {
            Some((unseen, swept)) => {
                let (map, counted) =
                    unseen
                        .known
                        .planning_map(&self.voxels, swept, self.view.as_ref());
                info!(
                    "unseen space: {} voxels counted occupied, {} free, in {:?}",
                    counted.occupied,
                    counted.freed,
                    started.elapsed()
                );
                map
            }
            None => self.voxels.clone(),
        };
        let made = Arc::new(CountedMap {
            changes: self.changes,
            view: self.view,
            swept: swept.cloned(),
            field: DistanceField::of(&map),
            map,
        });
        *lock(last) = Some(made.clone());
        made
    }

    /// Runs `run` on the arms of `group`, `G` joints in all, as a plan or a check moves
    /// them, on the map `on` names: each arm's fingers carried by its hand at the gripper's
    /// opening and the objects attached to its grasp link carried with them, the robot's own
    /// body checked by `self_model`, the scene's other objects where they stand or where an
    /// arm the plan does not move holds them, and the pieces of the robot it does not move,
    /// which a carried object keeps clear of, each arm at its joints of `standing`. A finger
    /// that does not fit its arm, which the robot's model refuses at start, runs nothing.
    fn run<const G: usize, T>(
        &self,
        node: &Node<N, D, K>,
        on: MapOf,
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
        let counted = self.counted(node, on);
        let carried = models
            .iter()
            .map(|model| {
                let fingers = self.own.fingers(model.id, &model.geometry)?;
                Ok(with_held_objects(fingers, model, &self.scene))
            })
            .collect::<std::result::Result<Vec<_>, FingerFault>>()?;
        let arms = models
            .iter()
            .zip(&carried)
            .map(|(model, riders)| Arm::new(&model.name, &model.geometry).riding(riders))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let arms = Arms::new(arms, Some(self_model));
        let grasp_links: Vec<&str> = models
            .iter()
            .map(|model| model.grasp_link.as_str())
            .collect();
        let objects = self
            .scene
            .for_arms(&grasp_links, |link| grasp_pose(&node.arms, standing, link));
        let mut placed = self.own.clone();
        let parts = unmoved_parts(&mut placed, standing, &models);
        let stamp_ns = self
            .stamp
            .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64);
        let objects = if counted.swept.is_some() {
            objects.objects(&parts).seen_as(&self.voxels)
        } else {
            objects.objects(&parts)
        };
        let scene = Scene {
            map: &counted.map,
            field: &counted.field,
            stamp: stamp_ns,
            objects,
        };
        Ok(run(&arms, &scene))
    }

    /// Where each arm stands for a request whose arms start at `starts`: an arm's start,
    /// or where it was measured.
    fn standing(&self, starts: &ArmStarts<N, K>) -> ArmJoints<N, K> {
        standing_at(&self.measured, starts)
    }
}

/// Where the robot's tree places the objects no link carries of a planning scene in the robot
/// frame at one time (`placements`).
struct Placements {
    /// Each object's place in the root of its frame's chain when the tree was asked, and its
    /// place in the robot frame, by its id.
    by_id: BTreeMap<String, (Stamped<Pose>, Isometry3<f64>)>,
    /// The time of the robot frame's place in each answer of the tree, none for a place that
    /// holds at every time.
    times: Vec<Option<Stamp>>,
}

impl Placements {
    /// Moves each object of `held` to its place in the robot frame, but one whose root
    /// placement an apply changed since the tree was asked, which keeps the place that apply
    /// gave it.
    fn move_into(&self, held: &mut HeldScene) {
        let HeldScene { scene, roots } = held;
        scene.move_objects(|id, pose| match (self.by_id.get(id), roots.get(id)) {
            (Some((asked, to)), Some(in_root)) if asked == in_root => *to,
            _ => *pose,
        });
    }
}

/// The places in the robot frame at `at` of the objects no link carries of `node`'s planning
/// scene, from where each stands in the root of its frame's chain, which holds still: the
/// objects of one root by one answer of the robot's tree, so a message of the tree between
/// two lookups splits no root's objects; or the failure of a placement, naming the objects of
/// its root.
fn placements<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    at: LookupTime,
) -> std::result::Result<Placements, UnplacedObjects> {
    let roots = lock(&node.scene).roots.clone();
    let by_root = roots.iter().fold(
        BTreeMap::<&FrameName, Vec<(&String, &Stamped<Pose>)>>::new(),
        |mut by_root, (id, in_root)| {
            by_root
                .entry(in_root.frame())
                .or_default()
                .push((id, in_root));
            by_root
        },
    );
    let place = |root: &FrameName, poses: &Vec<Pose>| {
        let found = wait_for(node.tree.lookup_within_through(
            &node.frame,
            at,
            root,
            LookupTime::Latest,
            node.lookup_timeout(),
        ))?;
        Ok::<_, PlaceError>((poses.placed_by(&found.placement)?, found.time))
    };
    let answers = by_root
        .into_iter()
        .map(|(root, held)| {
            let poses: Vec<Pose> = held.iter().map(|(_, in_root)| *in_root.value()).collect();
            let (in_robot, time) = place(root, &poses).map_err(|error| UnplacedObjects {
                ids: held.iter().map(|(id, _)| id.to_string()).collect(),
                error: Box::new(error),
            })?;
            Ok((held.into_iter().zip(in_robot).collect::<Vec<_>>(), time))
        })
        .collect::<std::result::Result<Vec<_>, UnplacedObjects>>()?;
    let times = answers.iter().map(|(_, time)| *time).collect();
    let by_id = (answers.into_iter())
        .flat_map(|(placed, _)| placed)
        .map(|((id, in_root), in_robot)| (id.clone(), (in_root.clone(), Isometry3::from(in_robot))))
        .collect();
    Ok(Placements { by_id, times })
}

/// The arms' joints `latest` measured; refused before they are measured.
fn measured_arms<const N: usize, const K: usize>(
    latest: Option<Measured<N, K>>,
) -> std::result::Result<ArmJoints<N, K>, Refusal> {
    latest
        .map(|measured| measured.arms)
        .ok_or_else(|| Refusal::PreconditionFailed(NO_JOINTS.to_string()))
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

/// The check on the map `on` names of `snapshot` of the path of the arms of `group`, `G`
/// joints in all, each from its joints of `standing` through its waypoints of `paths`,
/// against `self_model`, ending by `deadline`.
#[allow(clippy::too_many_arguments)]
fn check_group<const N: usize, const D: usize, const K: usize, const G: usize>(
    node: &Node<N, D, K>,
    snapshot: &Snapshot<N, D, K>,
    on: MapOf,
    group: Group<K>,
    standing: &ArmJoints<N, K>,
    self_model: &dyn SelfModel<G>,
    paths: &ArmPaths<N, K>,
    clearances: Clearances<'_>,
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
    snapshot.run(node, on, group, standing, self_model, |arms, scene| {
        check_path(
            arms,
            scene,
            &CheckRequest {
                start,
                start_tolerance: start_tolerance(&node.config),
                waypoints: &waypoints,
                clearances,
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
    let history = node.history.borrow();
    lock(&node.map).clear_at(history.latest_at());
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

/// Applies apply_collision_objects' `request`: each object placed by the robot's tree in the
/// root of its frame's chain at its timestamp, where the node holds it, as MoveIt holds a
/// collision object in its planning frame, and from there in the robot frame at the latest
/// time; the scene applies the objects in order, all or none, and clears from the map every
/// voxel an object it places intersects.
fn apply_objects<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &apply_collision_objects::RequestData,
) -> std::result::Result<(), PlacingRefusal> {
    let read = read_objects(request, &node.frame)?;
    let entries = place_objects(read, &|stamped| {
        let in_root = node.place_in_root(stamped)?;
        let in_robot = node.place(&in_root)?;
        Ok((in_root, in_robot))
    })
    .map_err(|unplaced| node.refusal_of(Record::Object, unplaced.into()))?;
    let requests: Vec<ObjectRequest> = entries.iter().map(|entry| entry.request.clone()).collect();
    tokio::task::block_in_place(|| {
        let (mut held, mut map) = node.scene_and_map();
        let vacated = if node.unseen.is_some() {
            Vacated::Forgotten
        } else {
            Vacated::Cleared
        };
        held.scene
            .apply_collision_objects(&requests, &mut map.voxels, vacated)
            .map_err(Refusal::from)?;
        for ObjectEntry { request, in_root } in entries {
            let id = request.id().to_string();
            match in_root {
                Some(in_root) => held.roots.insert(id, in_root),
                None => held.roots.remove(&id),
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
/// or detaches from it, where the link stands at the arms' last measured joint positions, and
/// an attached object clears from the map every voxel it intersects. An attach takes the
/// object where the robot's tree places it in the robot frame at the latest time
/// (`placements`), and its link holds it from then on; a detach leaves it where its link
/// stands, held from then on in the root of the robot frame's chain where the robot frame
/// stands at the latest time. A placement the tree cannot make refuses the request with its
/// failure kind, naming the objects it places; an operation the contract does not name is
/// refused with rejected before any placement.
fn apply_attachment<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    request: &apply_attached_collision_object::RequestData,
) -> std::result::Result<(), PlacingRefusal> {
    let attachment = attach_request(request)?;
    let id = match &attachment {
        AttachRequest::Attach { object_id, .. } | AttachRequest::Detach { object_id } => {
            object_id.clone()
        }
    };
    let (robot_in_root, placed) = match &attachment {
        AttachRequest::Attach { .. } => (None, Some(placements(node, LookupTime::Latest)?)),
        AttachRequest::Detach { .. } => {
            let robot_in_root =
                node.place_in_root(&node.robot_origin())
                    .map_err(|error| UnplacedObjects {
                        ids: vec![id.clone()],
                        error: Box::new(error),
                    })?;
            (Some(robot_in_root), None)
        }
    };
    let measured = node.latest().map(|measured| measured.arms);
    let (mut held, mut map) = node.scene_and_map();
    if let Some(placed) = &placed {
        placed.move_into(&mut held);
    }
    held.scene
        .apply_attached_collision_object(
            &attachment,
            |link| {
                measured
                    .as_ref()
                    .map(|arms| grasp_pose(&node.arms, arms, link))
            },
            &mut map.voxels,
        )
        .map_err(Refusal::from)?;
    match robot_in_root {
        None => {
            held.roots.remove(&id);
        }
        Some(robot) => {
            let in_robot = held
                .scene
                .standing_pose(&id)
                .expect("a detached object stands in the scene");
            let (position, orientation) =
                pose_arrays(&(Isometry3::from(*robot.value()) * in_robot));
            let in_root = Pose::parse(position, orientation)
                .expect("a placed pose is finite and its orientation unit");
            held.roots.insert(id, at_latest(robot.frame(), in_root));
        }
    }
    Ok(())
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

/// Serves get_planning_scene: the scene in the robot frame (`planning_scene`), the configured
/// clearances and the side of the map's voxels. A placement the tree cannot make
/// refuses the call with its failure kind, naming the objects it places. The service listens
/// from the first time of the node's clock on. A call blocks its handler's thread in place
/// while it waits on the scene, which a frame's intake holds.
async fn serve_scene<const N: usize, const D: usize, const K: usize>(
    runner: Arc<NodeRunner>,
    node: Arc<Node<N, D, K>>,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("get_planning_scene", token.cancelled(), || async {
        node.clock.started().await;
        get_planning_scene::handle_requests(&runner, |_request| {
            tokio::task::block_in_place(|| planning_scene(&node)).map_err(|unplaced| {
                get_planning_scene::Failure::from(PlacingRefusal::from(unplaced))
            })
        })
        .await
    })
    .await;
}

/// get_planning_scene's answer of `node`'s scene, each object no link carries placed in the
/// robot frame at the latest time (`placements`), at the time of the robot frame's place in
/// the answer of the tree that placed them (the oldest of the answers, for objects in several
/// roots), or of the robot frame's newest place where the scene holds no such object
/// (`report_time`); or the failure of a placement.
fn planning_scene<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
) -> std::result::Result<get_planning_scene::Response, UnplacedObjects> {
    let placed = placements(node, LookupTime::Latest)?;
    let snapshot = {
        let mut held = lock(&node.scene);
        placed.move_into(&mut held);
        held.scene.snapshot(
            node.config.world_clearance_m,
            node.config.self_clearance_m,
            node.config.voxel_size.get(),
        )
    };
    let timestamp = match placed.times.as_slice() {
        [] => wait_for(node.robot_frame_timestamp()),
        times => node.report_time(times.iter().flatten().min().copied()),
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

/// `map` as occupancy_map publishes it, for a planner that reads a camera when
/// `camera_linked`.
fn map_snapshot(map: &Map, camera_linked: bool) -> MapSnapshot {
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
            .map(|key| map.voxels.center(key))
            .collect(),
        waiting,
    }
}

/// Publishes the map on occupancy_map at the first time of the node's clock and then at each
/// step of `map_interval` of the config on the machine's clock, as it stands, in the robot
/// frame at the time of the robot frame's newest place in the robot's tree, until the node
/// stops. A read waits on a frame's intake, which holds the map, in place on its thread.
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
    tokio::select! {
        biased;
        () = token.cancelled() => return,
        () = node.clock.started() => {}
    }
    let mut steps = PeppyClock::wall()
        .steps(node.config.map_interval)
        .expect("Config::parse refuses a map interval of 0");
    let failures = LatchedLog::warn("occupancy_map");
    loop {
        let timestamp = node.robot_frame_timestamp().await;
        let snapshot =
            tokio::task::block_in_place(|| map_snapshot(&lock(&node.map), node.camera_linked));
        match publish_snapshot(&publisher, node.frame.to_string(), timestamp, snapshot).await {
            Ok(()) => failures.success(),
            Err(reason) => failures.failure(reason),
        }
        tokio::select! {
            biased;
            () = token.cancelled() => return,
            _ = steps.next_step() => {}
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
    let CheckQuery {
        starts,
        waypoints,
        link_clearances,
    } = parse_check(request, &node.arms).map_err(Refusal::Rejected)?;
    let latest = node.latest();
    let own = node.own_at(latest.as_ref());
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
    let moving = if moved.is_empty() { &named } else { &moved };
    let group = Group::of(moving);
    let link_clearances = moving_clearances(&node.arms, moving, link_clearances);
    let clearances = node.config.clearances(&link_clearances);
    let check_on = |on: MapOf| {
        match group {
            Group::One(arm) => {
                let self_model = snapshot.own.of_one_arm(NonZeroUsize::MIN, arm, &standing);
                check_group::<N, D, K, N>(
                    node,
                    &snapshot,
                    on,
                    group,
                    &standing,
                    &self_model,
                    &paths,
                    clearances,
                    deadline,
                )
            }
            Group::Every => {
                let self_model = snapshot.own.of_every_arm(NonZeroUsize::MIN);
                check_group::<N, D, K, D>(
                    node,
                    &snapshot,
                    on,
                    group,
                    &standing,
                    &self_model,
                    &paths,
                    clearances,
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
        })
    };
    let checked = check_on(MapOf::Planning)?;
    let unseen_caused = checked.fault.is_some()
        && snapshot.swept.is_some()
        && check_on(MapOf::Seen).is_ok_and(|seen| progress(&seen) > progress(&checked));
    Ok(check_joint_path::Response::new(
        checked.fault.is_none(),
        u32::try_from(checked.clear_waypoints).expect("as many waypoints as a request carries"),
        checked
            .fault
            .map_or_else(String::new, |fault| match &fault {
                _ if unseen_caused => format!("{fault}; {UNSEEN_CAUSE}"),
                PathFault::Start(start) => with_way_out(fault.to_string(), Some(start)),
                _ => fault.to_string(),
            }),
        snapshot.stamp,
    ))
}

/// How far along its path a check gets: past its start, then past each waypoint, to the
/// end of a path that passes.
fn progress(checked: &PathCheck) -> usize {
    match &checked.fault {
        None => usize::MAX,
        Some(PathFault::Start(_)) => 0,
        Some(_) => checked.clear_waypoints + 1,
    }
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
    let own = node.own_at(latest.as_ref());
    let fingers = riders_of_the_arms(&own, &node.arms)
        .map_err(|e| Refusal::AttemptFailed(format!("the robot's fingers: {e}")))?;
    let query = parse_plan(goal, &node.arms, &fingers, &node.frame, &|stamped| {
        node.place(stamped)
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
/// from their threads, each on a copy no other holds. With unseen space counted occupied, a
/// plan refused for its start, its goal or its path that the map as the camera saw it
/// passes says that unseen space is the cause.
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
    if let ArmGoals::One { arm, .. } = &query.arm_goals
        && let Some(fault) = standing_arms_fault(node, taken, *arm)
    {
        return Err(PlanEnd::Failed(FailureKind::NoPath, fault));
    }
    let plan_on = |on: MapOf| match &query.arm_goals {
        ArmGoals::One { arm, goal } => {
            let self_model = snapshot.own.of_one_arm(copies, *arm, standing);
            plan_group::<N, D, K, N>(
                node,
                taken,
                on,
                Group::One(*arm),
                &self_model,
                &|_| goal,
                stop,
            )
        }
        ArmGoals::Every(goals) => {
            let self_model = snapshot.own.of_every_arm(copies);
            plan_group::<N, D, K, D>(
                node,
                taken,
                on,
                Group::Every,
                &self_model,
                &|arm| &goals[arm],
                stop,
            )
        }
    };
    let unseen_caused = |failure: &PlanFailure| {
        let seen = || plan_on(MapOf::Seen).ok();
        snapshot.swept.is_some()
            && match failure {
                PlanFailure::Start(
                    StartFault::InCollision(_) | StartFault::InsideClearance { .. },
                ) => seen().is_some_and(|seen| !matches!(seen, Err(PlanFailure::Start(_)))),
                PlanFailure::Unreachable(_) | PlanFailure::NoPath(_) => {
                    seen().is_some_and(|seen| seen.is_ok())
                }
                _ => false,
            }
    };
    let planned = plan_on(MapOf::Planning)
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
                    result_arm(&node.arms[*arm], &waypoints)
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
            if unseen_caused(&failure) {
                return PlanEnd::Failed(kind, format!("{failure}; {UNSEEN_CAUSE}"));
            }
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
        Some(StartFault::InCollision(overlap)) => &overlap.pair,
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
            let chain = node.arms[arm].geometry.chain();
            (paths[arm].iter())
                .filter(|held| held.target.reference == Reference::Robot)
                .find_map(|held| {
                    let error = held.target.error_at(chain, &taken.standing[arm]);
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

/// The plan on the map `on` names of the arms of `group`, `G` joints in all, which `taken`
/// takes, each from its joints of where they stand to the goal `goal_of` gives it, against
/// `self_model`: each arm's waypoints from its start, none for an arm the plan does not move.
/// The plan holds the path orientations of its arms, and those of an arm it leaves where it
/// starts in a frame of an arm it moves, that arm's link standing where its start puts it.
/// On the map as the camera saw it, which tells whether unseen space refused a plan, it
/// ends by `UNSEEN_PROBE_TIME` from now, or by the goal's time limit when that is shorter.
fn plan_group<'g, const N: usize, const D: usize, const K: usize, const G: usize>(
    node: &Node<N, D, K>,
    taken: &Taken<N, D, K>,
    on: MapOf,
    group: Group<K>,
    self_model: &dyn SelfModel<G>,
    goal_of: &dyn Fn(ArmId) -> &'g Goal,
    stop: &AtomicBool,
) -> std::result::Result<std::result::Result<ArmPaths<N, K>, PlanFailure>, FingerFault> {
    let moving = group.arms();
    let samplers: Vec<IkGoalSampler<N>> = moving
        .iter()
        .map(|arm| IkGoalSampler::new(node.arms[*arm].geometry.chain().clone()))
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
            let posed = node.arms[arm].geometry.chain().at(&taken.standing[arm]);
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
    let deadline = match on {
        MapOf::Planning => taken.deadline,
        MapOf::Seen => Instant::now() + UNSEEN_PROBE_TIME.min(taken.query.time_limit),
    };
    taken.snapshot.run(
        node,
        on,
        group,
        &taken.standing,
        self_model,
        |arms, scene| {
            let request = plan_request(
                &node.config,
                &taken.query,
                start,
                goals,
                &path_orientations,
                deadline,
                stop,
            );
            plan_path(arms, scene, &request).map(|path| split(&path, group))
        },
    )
}

/// The request of a plan by the planner `query` names, its path refined by its refiner, of
/// the arms of `goals` from `start`, holding `path_orientations`, by `deadline`, which `stop`
/// ends.
fn plan_request<'a, const N: usize, const K: usize, const G: usize>(
    config: &Config,
    query: &'a PlanQuery<N, K>,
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
        clearances: config.clearances(&query.link_clearances),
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
/// moves at its start moved inside its joint limits, and the snapshot its states keep clear
/// of, where it checks collisions.
struct TakenCartesian<const N: usize, const D: usize, const K: usize> {
    query: CartesianQuery<N, K>,
    standing: ArmJoints<N, K>,
    /// The poses the path passes through, in the robot frame.
    poses: Vec<Isometry3<f64>>,
    snapshot: Option<Snapshot<N, D, K>>,
}

/// The Cartesian path the planner takes: refused with rejected when it does not parse, with
/// the placement's failure kind when the robot's tree cannot place its waypoints, and with
/// precondition_failed before the arms are measured, where it checks collisions before the
/// planner's depth frame, and when its start lies outside a joint limit by more than the
/// start tolerance. Waypoints in a link of its arm are placed where the link stands at the
/// path's start.
fn admit_cartesian<const N: usize, const D: usize, const K: usize>(
    node: &Node<N, D, K>,
    goal: &plan_cartesian_path::GoalRequestData,
) -> std::result::Result<TakenCartesian<N, D, K>, PlacingRefusal> {
    let latest = node.latest();
    let own = node.own_at(latest.as_ref());
    let fingers = riders_of_the_arms(&own, &node.arms)
        .map_err(|e| Refusal::AttemptFailed(format!("the robot's fingers: {e}")))?;
    let query = parse_cartesian(goal, &node.arms, &fingers, &node.frame, &|stamped| {
        node.place(stamped)
    })
    .map_err(|error| node.refusal_of(Record::Goal, error.into()))?;
    let (standing, snapshot) = if query.avoid_collisions {
        let snapshot = Snapshot::of(node, latest, own)?;
        (snapshot.standing(&query.starts), Some(snapshot))
    } else {
        (standing_at(&measured_arms(latest)?, &query.starts), None)
    };
    let standing = inside_limits(node, standing, &[query.arm])?;
    let poses = query
        .poses
        .at_start(node.arms[query.arm].geometry.chain(), &standing[query.arm]);
    Ok(TakenCartesian {
        standing,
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
        snapshot,
        ..
    } = taken;
    let id = query.arm;
    let model = &node.arms[id];
    let checked_on = |snapshot: &Snapshot<N, D, K>, on: MapOf| {
        let self_model = snapshot.own.of_one_arm(NonZeroUsize::MIN, id, standing);
        snapshot.run::<N, _>(
            node,
            on,
            Group::One(id),
            standing,
            &self_model,
            |arms, scene| {
                let collisions = Collisions::Checked {
                    scene,
                    clearances: node.config.clearances(&query.link_clearances),
                };
                cartesian_path(
                    arms,
                    &cartesian_request(&node.config, taken, collisions, stop),
                )
            },
        )
    };
    let seen = || {
        snapshot
            .as_ref()
            .filter(|snapshot| snapshot.swept.is_some())
            .and_then(|snapshot| checked_on(snapshot, MapOf::Seen).ok())
    };
    let path = match snapshot {
        Some(snapshot) => checked_on(snapshot, MapOf::Planning)
            .map_err(|fault| PlanEnd::Failed(Kind::AttemptFailed, fault.to_string()))?,
        None => {
            let arms = Arms::new(vec![Arm::new(&model.name, &model.geometry)], None);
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
        if kind == Kind::StartInCollision
            && seen().is_some_and(|seen| !matches!(seen, Err(CartesianFailure::Start(_))))
        {
            return PlanEnd::Failed(kind, format!("{failure}; {UNSEEN_CAUSE}"));
        }
        PlanEnd::Failed(kind, with_way_out(failure.to_string(), start))
    })?;
    if path.fraction < 1.0
        && let Some(Ok(seen)) = seen()
        && seen.fraction > path.fraction
    {
        info!(
            "a Cartesian path covers {:.3} of its way, stopped by space the camera has not \
             seen, which counts as occupied; on the map as the camera saw it, it covers {:.3}",
            path.fraction, seen.fraction
        );
    }
    let waypoints = path
        .waypoints
        .iter()
        .map(|q| {
            let (position, orientation) = pose_arrays(&model.geometry.chain().root_ee_pose(q));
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

/// The answer of `arm`'s planned `waypoints`: where the path starts, and each waypoint
/// after it with the grasp-point pose there, as limb_state reports it. A path that
/// stays where it starts has the start as its one waypoint.
fn result_arm<const N: usize>(
    arm: &ArmModel<N>,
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
                let (position, orientation) = pose_arrays(&arm.geometry.chain().root_ee_pose(q));
                PlanJointPathResultArmsItemWaypointsItem {
                    joint_positions: q.to_vec(),
                    position,
                    orientation,
                }
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::{Node as ANode, *};

    use crate::robot::tests::{ARM_DOF, ARMS, DUAL_DOF, Described, LEFT, RIGHT, ready};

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
    use collision_geometry::chain::RiderBody;
    use control_core::geometry::Point;
    use control_core::node_clock::NodeClock;
    use frame_tree::LookupError;
    use motion_planning_core::OCCUPANCY_MAP;
    use motion_planning_core::Overlap;
    use occupancy_map::Voxel;
    use peppygen::exposed_actions::motion_planning::plan_joint_path::{
        GoalArmsItem, GoalGoalJointConstraintsItem, GoalGoalOrientationConstraintsItem,
        GoalGoalPositionConstraintsItem, GoalLinkClearancesItem,
    };
    use peppygen::exposed_services::motion_planning::apply_collision_objects::{
        ApplyCollisionObjectsObjectsItem, ApplyCollisionObjectsObjectsItemShapesItem,
    };
    use peppygen::exposed_services::motion_planning::check_joint_path::{
        CheckJointPathArmsItem, CheckJointPathArmsItemWaypointsItem,
    };

    use crate::config::tests::parameters;
    use camera_core::pinhole::{DepthModel, Intrinsics};

    /// The node for an OpenArm v2 from `params`, the camera linked or not, on the wall clock,
    /// with no publisher of the robot's tree bound: the robot frame is the root of its own
    /// chain.
    fn started(params: &Parameters, camera_linked: bool) -> Node {
        let config = Config::parse(params).expect("a config");
        let model = Described::bundled("openarm_v2")
            .model()
            .expect("OpenArm v2's model");
        let tree = RobotTree::new(config.cache_window, NodeClock::wall()).expect("a window");
        start(
            config,
            (Arc::new(tree), PeppyClock::wall()),
            "openarm_v2",
            model,
            camera_linked,
            false,
        )
        .expect("the node starts")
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

    // A start refused in contact with the map names the pair, how deep it overlaps and
    // the way out; one in contact within the robot's own body names its own way out.
    #[test]
    fn a_start_in_contact_names_the_pair_its_depth_and_the_way_out() {
        let refusal = |pair: Contact| {
            let fault = StartFault::InCollision(Overlap {
                pair,
                depth: 0.0123,
            });
            with_way_out(fault.to_string(), Some(&fault))
        };
        let map = Contact::Map {
            body: "openarm_left_link4".to_string(),
        };
        assert_eq!(
            refusal(map),
            format!(
                "the start is in contact: openarm_left_link4 overlaps the occupancy map by \
                 0.0123 m; {CLEAR_OR_ALLOW_WAY_OUT}"
            )
        );
        let own = Contact::Own {
            a: "openarm_left_link3".to_string(),
            b: "openarm_body_link0".to_string(),
        };
        assert_eq!(
            refusal(own),
            format!(
                "the start is in contact: openarm_left_link3 overlaps openarm_body_link0 by \
                 0.0123 m; {OWN_BODY_WAY_OUT}"
            )
        );
    }

    #[test]
    fn the_snapshot_holds_the_center_of_each_occupied_voxel() {
        let node = started(&parameters(), true);
        // Voxels of 2 cm counted from the robot frame's origin: (0.31, 0.01, 0.51) is the
        // center of the voxel from (0.30, 0.00, 0.50) to (0.32, 0.02, 0.52).
        occupy(&node, [0.31, 0.01, 0.51]);
        let snapshot = map_snapshot(&lock(&node.map), node.camera_linked);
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
        assert_eq!(map_snapshot(&lock(&node.map), true).waiting, "");
        let without = started(&parameters(), false);
        let snapshot = map_snapshot(&lock(&without.map), without.camera_linked);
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
        }
    }

    // Plans and checks on one map share its count and its distances, and any change of what
    // they were made of (an object, the space the arms swept) makes them anew.
    #[test]
    fn the_counted_map_is_made_again_once_what_it_was_made_of_changes() {
        let node = started(&unseen_occupied(|_| {}), false);
        measure_at(&node, after(1_000), still());
        let taken = || {
            let latest = node.latest();
            let own = node.own_at(latest.as_ref());
            on_a_runtime(|| Snapshot::of(&node, latest, own))
                .map_err(refused)
                .expect("a snapshot")
        };
        let counted = |on: MapOf| {
            let snapshot = taken();
            let counted = snapshot.counted(&node, on);
            let map = match (&node.unseen, on) {
                (Some(unseen), MapOf::Planning) => {
                    let swept = snapshot.swept.as_ref().expect("the swept space");
                    unseen
                        .known
                        .planning_map(&snapshot.voxels, swept, snapshot.view.as_ref())
                        .0
                }
                _ => snapshot.voxels.clone(),
            };
            let occupied = |map: &VoxelMap| map.occupied().map(|key| map.center(key)).collect();
            let (held, fresh): (Vec<_>, Vec<_>) = (occupied(&counted.map), occupied(&map));
            assert_eq!(held, fresh);
            counted
        };
        let planning = counted(MapOf::Planning);
        let seen = counted(MapOf::Seen);
        assert!(Arc::ptr_eq(&planning, &counted(MapOf::Planning)));
        assert!(Arc::ptr_eq(&seen, &counted(MapOf::Seen)));

        applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        let with_a_box = counted(MapOf::Planning);
        assert!(!Arc::ptr_eq(&planning, &with_a_box));
        assert!(!Arc::ptr_eq(&seen, &counted(MapOf::Seen)));

        let mut moved = still();
        moved.arms = PerArm::new([elbow_at(LEFT, 1.0), ready(RIGHT)]);
        measure_at(&node, after(2_000), moved);
        assert!(!Arc::ptr_eq(&with_a_box, &counted(MapOf::Planning)));
    }

    // The follower of the sweep waits its turn for the sweep with nothing else in hand: the
    // robot's measurements are recorded meanwhile, and whoever holds the sweep can read them.
    #[test]
    fn a_measurement_is_recorded_while_the_follower_waits_for_the_sweep() {
        let node = Arc::new(started(&unseen_occupied(|_| {}), false));
        measure_at(&node, after(1_000), still());
        let unseen = node.unseen.as_ref().expect("unseen space counts occupied");
        let sweep = lock(&unseen.sweep);
        let follower = std::thread::spawn({
            let node = node.clone();
            move || sweep_newest(&node, node.unseen.as_ref().expect("the same"))
        });
        std::thread::sleep(Duration::from_millis(200));
        let (recorded, records) = std::sync::mpsc::channel();
        let recorder = std::thread::spawn({
            let node = node.clone();
            move || {
                measure_at(&node, after(2_000), still());
                recorded.send(()).expect("the test listens");
            }
        });
        let in_time = records.recv_timeout(Duration::from_secs(5));
        drop(sweep);
        recorder.join().expect("the recorder ends");
        follower
            .join()
            .expect("the follower ends")
            .expect("the fingers fit");
        in_time.expect("a measurement is recorded while the sweep is held");
    }

    fn snapshot(node: &Node) -> std::result::Result<(), Refusal> {
        let latest = node.latest();
        let own = node.own_at(latest.as_ref());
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
            link_clearances: None,
            arms: vec![CheckJointPathArmsItem {
                arm_name: arm_name(arm),
                start_joint_positions: None,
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
    fn joint_goal(node: &Node, arm: ArmId, q: &[f64; ARM_DOF]) -> GoalRequestData {
        GoalRequestData {
            arms: vec![GoalArmsItem {
                arm_name: arm_name(arm),
                start_joint_positions: None,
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
            link_clearances: None,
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
    const CLEARANCE_THE_SWUNG_SHOULDER_IS_DRAWN_AT_M: f64 = 0.04;

    #[test]
    fn a_path_keeps_clear_of_the_other_arm_where_it_was_measured() {
        let node = started(
            &Parameters {
                self_clearance_m: CLEARANCE_THE_SWUNG_SHOULDER_IS_DRAWN_AT_M,
                ..parameters()
            },
            false,
        );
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
                && blocked.reason
                    == "on the run from the start, openarm_left_ee_link2 0.0419 m \
                    from openarm_right_ee_link1, nearer than the plan's clearance, 0.0420 m",
            "the reach across with the right shoulder swung in: {blocked:?}"
        );
    }

    /// A check of the arms of `paths`, in their order, each through its waypoints from
    /// where it stands.
    fn paths_of(paths: &[(ArmId, &[[f64; ARM_DOF]])]) -> check_joint_path::RequestData {
        check_joint_path::RequestData {
            link_clearances: None,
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
            start_joint_positions: None,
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
        let goal = GoalRequestData {
            link_clearances: Some(
                [LEFT, RIGHT]
                    .map(|arm| GoalLinkClearancesItem {
                        link_name: node.arms[arm].gripper_links[0].clone(),
                        clearance_m: 0.005,
                    })
                    .into(),
            ),
            ..goal_of(&node, &[(RIGHT, right)], &[LEFT])
        };
        let taken = admit(&node, &goal).expect("the goal is taken");
        let (_, arms, _) = plan(&node, &taken, &AtomicBool::new(false)).expect("a path");
        assert_eq!(taken.query.link_clearances.len(), 1);
        assert_eq!(
            taken.query.link_clearances[0].link_name,
            node.arms[RIGHT].gripper_links[0]
        );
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
        let path = check_joint_path::RequestData {
            link_clearances: Some(vec![check_joint_path::CheckJointPathLinkClearancesItem {
                link_name: node.arms[LEFT].gripper_links[0].clone(),
                clearance_m: 0.005,
            }]),
            ..paths_of(&[(LEFT, &[ready(LEFT)]), (RIGHT, &[right])])
        };
        let beside = check(&node, &path, an_hour_on()).expect("an answer");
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
                && crossed.reason
                    == "on the run from the start, openarm_left_ee_link1 0.0217 m \
                    from openarm_right_ee_link1, nearer than the plan's clearance, 0.0220 m",
            "{crossed:?}"
        );
    }

    // An arm whose every waypoint is its start stands still beside an arm that moves: its
    // pairs with the torso are not checked. With its third joint turned up from Ready until
    // its gripper stands 2 cm from the torso, just inside the plan's clearance, the left arm standing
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
            path[0].start_joint_positions = Some(start.to_vec());
            path
        };
        let beside = check(
            &node,
            &check_joint_path::RequestData {
                link_clearances: None,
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
                link_clearances: None,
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
        let chain = node.arms[LEFT].geometry.chain();
        let (position, orientation) = pose_arrays(&chain.root_ee_pose(&still().arms[LEFT]));
        let goal = plan_cartesian_path::GoalRequestData {
            arm_name: "left_arm".to_string(),
            start_joint_positions: None,
            link_name: grasp_link.to_string(),
            frame: Some(node.frame.to_string()),
            timestamp: None,
            waypoints: vec![plan_cartesian_path::GoalWaypointsItem {
                position: [position[0], position[1], position[2] - 0.05],
                orientation,
            }],
            avoid_collisions: true,
            link_clearances: None,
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

    /// Records `measured` in the history of `node` at `at`.
    fn measure_at(node: &Node, at: SystemTime, measured: Measured<ARM_DOF, ARMS>) {
        push_measured(node, at, &measured);
    }

    /// Both arms of `node` measured every 100 ms from `from_ms` to `to_ms`.
    fn measure(node: &Node, from_ms: u64, to_ms: u64) {
        for ms in (from_ms..=to_ms).step_by(100) {
            measure_at(node, after(ms), still());
        }
    }

    /// The frame of the one-pixel camera of `intake`.
    const CAMERA_FRAME: &str = "chest_optical_frame";

    /// The focal length (px) of the one pixel of `intake`'s lens: its point stands on the
    /// optical axis, and the mesh filter draws the robot along the ray through the pixel's
    /// center, half a pixel, 0.5 mm a meter, off that axis.
    const ONE_PIXEL_FOCAL_PX: f64 = 1000.0;

    /// The least and the most depth (m) the one-pixel camera of `intake` reports.
    const ONE_PIXEL_MIN_DEPTH_M: f64 = 0.3;
    const ONE_PIXEL_MAX_DEPTH_M: f64 = 5.0;

    /// The intake of `node` from a camera of one pixel, which sees along its optical axis.
    fn intake(node: Arc<Node>) -> Intake<ARM_DOF, DUAL_DOF, ARMS> {
        let lens = Pinhole::parse(&Intrinsics {
            width: 1,
            height: 1,
            fx: ONE_PIXEL_FOCAL_PX,
            fy: ONE_PIXEL_FOCAL_PX,
            cx: 0.0,
            cy: 0.0,
            distortion_model: "none",
            distortion: &[],
        })
        .expect("a pinhole model");
        let mesh_filter = mesh_filter_between_the_depths(
            &node.config.mesh_filter,
            ONE_PIXEL_MIN_DEPTH_M,
            ONE_PIXEL_MAX_DEPTH_M,
        )
        .expect("a depth range past 1 cm");
        Intake::new(
            node,
            DepthStream {
                rays: PixelRays::of(&lens),
                geometry: depth_camera::DepthCamera {
                    lens,
                    depth_model: DepthModel::Z,
                    frame: FrameName::parse(CAMERA_FRAME).expect("a frame name"),
                    depth_in_color: Transform::IDENTITY,
                    align_mode: "depth_to_color".to_string(),
                },
                depth_unit: 0.001,
                mesh_filter,
            },
        )
    }

    /// Takes `frame`, its camera's color optical frame at `camera` in the robot frame, into
    /// `intake` as take_frames does once the robot's tree places the camera at the frame's
    /// stamp.
    fn take_frame(
        intake: &mut Intake<ARM_DOF, DUAL_DOF, ARMS>,
        frame: &depth_stream::Message,
        camera: &Transform,
    ) {
        let stamp = Stamp::from_time(frame.header.timestamp).expect("a frame's stamp");
        on_a_runtime(|| {
            intake.take(
                frame,
                camera,
                stamp,
                intake.node.restarts.load(Ordering::SeqCst),
            )
        });
    }

    /// Looks down beside the robot so the clearing ray reaches the map.
    fn take_clearing_frame(intake: &mut Intake<ARM_DOF, DUAL_DOF, ARMS>, at: SystemTime) {
        take_frame(intake, &frame_at(at), &above(BESIDE));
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
        let publisher = frame_tree::Publisher {
            core_node: "core".into(),
            instance_id: instance.into(),
        };
        let message = frame_tree::MovingMessage {
            timestamp: after(1_000),
            transforms: vec![frame_tree::TransformRecord::new(
                "odom",
                node.frame.as_str(),
                [0.0; 3],
                [0.0, 0.0, 0.0, 1.0],
            )],
            start_timestamp: after(1),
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

    /// A one-pixel frame taken at `at` with a measurement past the map's range.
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
            data: 1_500_u16.to_le_bytes().to_vec(),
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
            async move { send_frame(&newest, 3_000) }
        });
        let placing = place_camera(&node, &frame, &mut arrivals, 0).await;
        replaced.await.expect("the newer frame is sent");
        assert!(matches!(placing, Placing::Replaced));

        let placed = tokio::join!(place_camera(&node, &frame, &mut arrivals, 0), async {
            node.tree
                .take_moving(&publisher, &camera_at(2))
                .expect("taken")
        },)
        .0;
        let Placing::Placed {
            color_in_robot: pose,
            ..
        } = placed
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
                match place_camera(at_once, &frame, &mut arrivals, 0).await {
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
        let frame = || frame_at(after(0));
        assert_eq!(camera.admits(&frame()), Ok(()));
        let elsewhere = depth_stream::MessageHeader {
            frame: "head_optical_frame".to_string(),
            ..frame().header
        };
        assert_eq!(
            camera.admits(&depth_stream::Message {
                header: elsewhere,
                ..frame()
            }),
            Err(
                "the depth frames name the frame \"head_optical_frame\", and the camera's \
                 geometry places the depth stream in \"chest_optical_frame\""
                    .to_string()
            )
        );
        let unaligned = depth_stream::MessageHeader {
            align_mode: "none".to_string(),
            ..frame().header
        };
        assert_eq!(
            camera.admits(&depth_stream::Message {
                header: unaligned,
                ..frame()
            }),
            Err(
                "the depth frames carry align_mode \"none\", and the camera's geometry \
                 describes \"depth_to_color\""
                    .to_string()
            )
        );
    }

    #[test]
    fn the_stream_and_the_frame_must_match_the_lens() {
        let mut camera = intake(Arc::new(started(&parameters(), true))).camera;
        camera.geometry.lens = Pinhole::parse(&Intrinsics {
            width: 2,
            height: 1,
            fx: 2.0,
            fy: 2.0,
            cx: 0.0,
            cy: 0.0,
            distortion_model: "none",
            distortion: &[],
        })
        .expect("a two-pixel lens");
        camera.rays = PixelRays::of(&camera.geometry.lens);
        let info = depth_stream_info::ResponseData {
            width: 2,
            height: 1,
            encoding: DEPTH_ENCODING.into(),
            depth_unit: 0.001,
            frames_per_second: 30,
        };
        let check = |stream| check_stream(&camera.geometry, &stream);
        assert_eq!(check(info.clone()), Ok(()));
        let swapped = depth_stream_info::ResponseData {
            width: 1,
            height: 2,
            ..info.clone()
        };
        assert!(check(swapped).unwrap_err().contains("1x2"));
        assert!(
            check(depth_stream_info::ResponseData {
                encoding: "rgb8".into(),
                ..info.clone()
            })
            .unwrap_err()
            .contains("rgb8")
        );
        assert!(
            check(depth_stream_info::ResponseData {
                depth_unit: f32::NAN,
                ..info
            })
            .unwrap_err()
            .contains("depth_unit")
        );
        let frame = depth_stream::Message {
            width: 1,
            height: 2,
            data: vec![0; 4],
            ..frame_at(after(1_000))
        };
        assert!(camera.admits(&frame).unwrap_err().contains("1x2"));
    }

    /// The stamp of the newest frame the map of `node` holds.
    fn map_stamp(node: &Node) -> Option<SystemTime> {
        lock(&node.map).stamp
    }

    // A frame the map takes notes where the camera stood, which a clear keeps: the height
    // of its origin, and its view. Nothing lies under the view of a camera that looks
    // straight down: neither the point it looks at nor one below that.
    #[test]
    fn the_map_notes_where_the_camera_stood_at_its_newest_frame() {
        let node = measured_node(0, 2_000);
        let mut intake = intake(node.clone());
        assert_eq!(lock(&node.map).view, None);
        take_clearing_frame(&mut intake, after(1_000));
        let view = lock(&node.map).view.expect("a view");
        assert!(
            (view.height() - (BESIDE[2] + look_from_m())).abs() < 1e-6,
            "{}",
            view.height()
        );
        let below = [BESIDE[0], BESIDE[1], BESIDE[2] - 0.1];
        assert!(!view.leaves_out_below());
        assert!(!view.under(&Point3::from(BESIDE), 0.0));
        assert!(!view.under(&Point3::from(below), 0.0));
        clear(&node);
        assert_eq!(lock(&node.map).view, Some(view));
    }

    // The map accepts the next frame at one interval or later.
    #[test]
    fn the_map_accepts_a_frame_at_one_interval_but_no_earlier() {
        let node = measured_node(0, 2_000);
        let interval = node.config.frame_interval;
        let first = after(1_000);
        let mut intake = intake(node.clone());
        assert!(!node.too_early(first), "no frame taken yet");
        take_clearing_frame(&mut intake, first);
        assert_eq!(map_stamp(&node), Some(first));
        assert!(node.too_early(first + interval / 2));
        assert!(node.too_early(first));
        assert!(!node.too_early(first + interval));
        assert!(
            node.too_early(first - interval / 2),
            "a frame stamped before the last one"
        );
    }

    #[test]
    fn delayed_depth_cannot_erase_a_newer_obstacle() {
        let node = measured_node(0, 2_000);
        let camera = above(BESIDE);
        let mut intake = intake(node.clone());
        let latest = after(2_000);
        take_frame(&mut intake, &frame_seeing(latest, LOOK_FROM_MM), &camera);
        for at in [1_900, 1_800, 1_700].map(after) {
            if !node.too_early(at) {
                take_frame(&mut intake, &frame_at(at), &camera);
            }
        }
        assert_eq!(map_stamp(&node), Some(latest));
        assert_eq!(lock(&node.map).voxels.occupied().count(), 1);

        measure_at(&node, after(1_950), still());
        assert!(!node.too_early(after(2_050)));
    }

    #[test]
    fn a_clock_restart_drops_an_unread_frame_and_a_frame_awaiting_placement() {
        let node = measured_node(0, 2_000);
        let (newest, mut waiting) = waiting_frames(&node);
        let mut intake = intake(node.clone());
        let old = waiting.restarts;
        let at = after(1_900);
        send_frame(&newest, 1_900);
        measure_at(&node, after(500), still());
        measure(&node, 600, 2_000);
        assert_eq!(given(&mut waiting), None);
        let stamp = Stamp::from_time(at).expect("a frame's stamp");
        on_a_runtime(|| intake.take(&frame_at(at), &above(BESIDE), stamp, old));
        assert_eq!(map_stamp(&node), None);
        newest.send_replace(Some(Arrival {
            restarts: node.restarts.load(Ordering::SeqCst),
            frame: Arc::new(frame_at(at)),
        }));
        assert_eq!(given(&mut waiting), Some(at));
    }

    /// The waiting frames of `node`'s depth frames, which the sender gives, and of its
    /// joint positions.
    fn waiting_frames(
        node: &Arc<Node>,
    ) -> (
        watch::Sender<Newest>,
        WaitingFrames<ARM_DOF, DUAL_DOF, ARMS>,
    ) {
        let (newest, frames) = watch::channel::<Newest>(None);
        (newest, WaitingFrames::new(node.clone(), frames))
    }

    /// Sends the frame of the one-pixel camera taken `ms` milliseconds after the epoch.
    fn send_frame(newest: &watch::Sender<Newest>, ms: u64) {
        newest.send_replace(Some(Arrival {
            restarts: 0,
            frame: Arc::new(frame_at(after(ms))),
        }));
    }

    /// The stamp of the frame `waiting` gives now; `None` while every frame waits.
    fn given(waiting: &mut WaitingFrames<ARM_DOF, DUAL_DOF, ARMS>) -> Option<SystemTime> {
        let mut context = Context::from_waker(Waker::noop());
        match std::pin::pin!(waiting.next()).poll(&mut context) {
            Poll::Ready(frame) => Some(frame.expect("the frames' follower runs").header.timestamp),
            Poll::Pending => None,
        }
    }

    #[test]
    fn delayed_arrivals_preserve_the_newest_usable_capture() {
        let node = measured_node(0, 2_500);
        let (newest, mut waiting) = waiting_frames(&node);
        let mut intake = intake(node.clone());
        take_clearing_frame(&mut intake, after(2_000));
        let offer = |ms| node.offer_frame(&newest, frame_at(after(ms)));
        offer(2_300);
        offer(1_900);
        assert_eq!(given(&mut waiting), Some(after(2_300)));
        offer(2_500);
        offer(2_200);
        assert_eq!(given(&mut waiting), Some(after(2_500)));

        offer(60_000);
        offer(2_400);
        assert_eq!(given(&mut waiting), Some(after(2_400)));

        offer(2_600);
        offer(1_900);
        assert_eq!(given(&mut waiting), None);
        send_frame(&newest, 1_900);
        measure_at(&node, after(2_700), still());
        assert_eq!(given(&mut waiting), Some(after(2_600)));
    }

    #[test]
    fn older_captures_do_not_interrupt_a_transform_lookup() {
        let (newest, mut arrivals) = watch::channel(None);
        let mut context = Context::from_waker(Waker::noop());
        let mut next = std::pin::pin!(newer_frame(&mut arrivals, after(2_300), 0));
        for ms in [1_900, 2_300] {
            send_frame(&newest, ms);
            assert!(next.as_mut().poll(&mut context).is_pending());
        }
        send_frame(&newest, 2_400);
        assert!(next.as_mut().poll(&mut context).is_ready());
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
        take_clearing_frame(&mut intake, after(1_050));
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
        take_clearing_frame(&mut intake, after(1_000));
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
        take_clearing_frame(&mut intake, after(500));
        assert_eq!(map_stamp(&node), None, "the frame at the restart");
        take_clearing_frame(&mut intake, after(700));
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

    #[test]
    fn only_complete_finite_measurements_enter_the_history() {
        let message = limb_states_at(after(100), ready(LEFT), ready(RIGHT), &[0.0, 1.0]);
        let node = started(&parameters(), false);
        let read = |message| measured_limbs(&node.arms, &message);
        let mut duplicate = message.clone();
        duplicate.arm_names.push(arm_name(LEFT));
        duplicate.joints_per_arm.push(ARM_DOF as u32);
        duplicate.joint_positions.extend([0.0; ARM_DOF]);
        assert_eq!(read(duplicate), None);
        let mut repeated = message.clone();
        repeated.gripper_names[1] = repeated.gripper_names[0].clone();
        assert_eq!(read(repeated), None);
        let mut extra = message.clone();
        extra.joint_positions.push(0.0);
        assert_eq!(read(extra), None);
        let mut invalid = message.clone();
        invalid.gripper_openings[0] = f64::NAN;
        assert_eq!(read(invalid), None);
        let mut reordered = message.clone();
        reordered.gripper_names.reverse();
        reordered.gripper_openings.reverse();
        assert_eq!(read(reordered), read(message));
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
        };
        assert_eq!(node.latest().as_ref(), Some(&measured));
        let mut opened = node.own.clone();
        opened.set_openings(&PerArm::new([0.25, 0.75]));
        assert_eq!(
            finger_offsets(&node, &node.own_at(node.latest().as_ref())),
            finger_offsets(&node, &opened)
        );
        record(
            &node,
            &limb_states_at(after(1_100), right, left, &[0.5]),
            &malformed,
        );
        assert_eq!(node.latest().as_ref(), Some(&measured));
        let mut broken = left;
        broken[3] = f64::NAN;
        record(
            &node,
            &limb_states_at(after(1_200), broken, right, &[0.5, 0.5]),
            &malformed,
        );
        assert_eq!(node.latest().as_ref(), Some(&measured));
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
        take_clearing_frame(&mut intake, after(1_050));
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
        take_clearing_frame(&mut intake, after(1_000));
        assert_eq!(map_stamp(&node), Some(after(1_000)));
        clear(&node);
        assert_eq!(map_stamp(&node), None);
        take_clearing_frame(&mut intake, after(1_500));
        assert_eq!(map_stamp(&node), None, "the frame of 1.5 s");
        assert_eq!(
            lock(&node.map).waiting,
            Waiting::Passing(AWAITING_FRAME.to_string())
        );
        measure(&node, 2_100, 2_500);
        take_clearing_frame(&mut intake, after(2_400));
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
        take_clearing_frame(&mut intake, after(1_000));
        clear(&node);
        assert_eq!(snapshot(&node), waiting(AWAITING_FRAME));

        measure(&node, 2_100, 2_500);
        take_clearing_frame(&mut intake, after(2_400));
        assert_eq!(map_stamp(&node), Some(after(2_400)));
        let lasting = "the depth camera: get_depth_intrinsics: no answer";
        node.wait_on_lasting(lasting);
        node.wait_on("a depth frame was skipped: it is encoded \"rgb8\"");
        clear(&node);
        assert_eq!(snapshot(&node), waiting(lasting));
    }

    #[test]
    fn only_a_frame_that_updates_the_map_advances_its_stamp() {
        let node = measured_node(0, 2_000);
        let mut intake = intake(node.clone());
        let camera = above(BESIDE);
        take_frame(&mut intake, &frame_seeing(after(250), 1), &camera);
        assert_eq!(map_stamp(&node), None);
        take_frame(
            &mut intake,
            &frame_seeing(after(500), LOOK_FROM_MM),
            &camera,
        );
        let outside = above([2.0, 2.0, 2.0]);
        for (depth, pose) in [(0, &camera), (1, &camera), (LOOK_FROM_MM, &outside)] {
            take_frame(&mut intake, &frame_seeing(after(1_000), depth), pose);
            assert_eq!(map_stamp(&node), Some(after(500)));
            assert_eq!(lock(&node.map).voxels.occupied().count(), 1);
        }
        take_frame(&mut intake, &frame_at(after(1_500)), &camera);
        assert_eq!(map_stamp(&node), Some(after(1_500)));

        // Joint feedback continues for ten minutes while the camera pauses.
        measure_at(&node, after(601_500), still());
        let path = path_of(LEFT, &[ready(LEFT)]);
        let answer = check(&node, &path, an_hour_on()).expect("the last map remains available");
        assert_eq!(answer.map_stamp, Some(after(1_500)));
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
    // closed: a frame whose one pixel reads the middle of a piece of the left arm's first
    // finger, closed, from 0.5 m out along the robot's x, marks nothing. The same frame
    // with the grippers measured open, the finger moved off the pixel's ray, marks the
    // point's voxel. The robot is padded by nothing, so only the openings decide.
    #[test]
    fn a_frame_cuts_the_fingers_out_where_the_measured_openings_put_them() {
        let params = Parameters {
            padding_offset_m: 0.0,
            ..parameters()
        };
        let measured = |opening: f64| Measured {
            openings: PerArm::new([opening; ARMS]),
            ..still()
        };
        let closed = measured(0.0);
        let point = {
            let node = started(&params, true);
            let mut shut = node.own.clone();
            shut.set_openings(&closed.openings);
            let fingers = riders_of_the_arms(&shut, &node.arms).expect("the arms' fingers");
            let finger = &fingers[LEFT][0];
            let RiderBody::Part(part) = finger.body else {
                panic!("a finger is a part of the robot");
            };
            let posed = node.arms[LEFT].geometry.chain().at(&closed.arms[LEFT]);
            posed.link_pose_root(finger.segment) * finger.offset * part.pieces()[0].center()
        };
        let eye = point + Vector3::new(look_from_m(), 0.0, 0.0);
        let facing = UnitQuaternion::rotation_between(&Vector3::z(), &-Vector3::x())
            .expect("a turn from +z to -x");
        let camera = Transform::try_from(&Isometry3::from_parts(eye.coords.into(), facing))
            .expect("a finite pose");
        let occupied_after_a_frame = |openings: &Measured<ARM_DOF, ARMS>| {
            let node = Arc::new(started(&params, true));
            measure_at(&node, after(1_000), openings.clone());
            measure_at(&node, after(1_100), openings.clone());
            let mut intake = intake(node.clone());
            take_frame(
                &mut intake,
                &frame_seeing(after(1_050), LOOK_FROM_MM),
                &camera,
            );
            assert_eq!(map_stamp(&node), Some(after(1_050)));
            lock(&node.map).voxels.occupied().count()
        };
        assert_eq!(occupied_after_a_frame(&closed), 0, "closed at {point}");
        assert_eq!(occupied_after_a_frame(&measured(1.0)), 1, "open at {point}");
    }

    /// A point to the right of the robot and in front of it, about 0.2 m above the floor,
    /// at the center of a voxel of the launcher's 2 cm map, so the hit of a ray that ends
    /// on it lands in that voxel whatever the rounding.
    const BESIDE: [f64; 3] = [0.51, -0.61, 0.21];

    /// How far (mm) the one-pixel camera of a test stands from the point its frames read:
    /// past its least depth, [`ONE_PIXEL_MIN_DEPTH_M`], and so past the mesh filter's near
    /// plane, before which it draws nothing and a point marks nothing.
    const LOOK_FROM_MM: u16 = 500;

    /// [`LOOK_FROM_MM`] in meters.
    fn look_from_m() -> f64 {
        f64::from(LOOK_FROM_MM) / 1000.0
    }

    /// A camera [`LOOK_FROM_MM`] above `point`, looking down at it.
    fn above(point: [f64; 3]) -> Transform {
        let down = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
        Transform::try_from(&Isometry3::from_parts(
            Translation3::new(point[0], point[1], point[2] + look_from_m()),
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
                dimensions: Some(vec![0.05; 3]),
                mesh_vertices: None,
                mesh_triangles: None,
                position: [0.0; 3],
                orientation: [0.0, 0.0, 0.0, 1.0],
            }]),
        }
    }

    /// The entry that moves the cube `id` to stand about `center`.
    fn cube_moved(id: &str, center: [f64; 3]) -> ApplyCollisionObjectsObjectsItem {
        ApplyCollisionObjectsObjectsItem {
            shapes: None,
            ..cube("move", id, center)
        }
    }

    /// The entry that removes the object `id`.
    fn removed(id: &str) -> ApplyCollisionObjectsObjectsItem {
        ApplyCollisionObjectsObjectsItem {
            id: id.to_string(),
            operation: "remove".to_string(),
            frame: None,
            timestamp: None,
            position: None,
            orientation: None,
            shapes: None,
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
            link_name: Some("openarm_left_tcp".to_string()),
            touch_links: Some(Vec::new()),
            operation: "attach".to_string(),
        }
    }

    /// Marks the voxel of `point` in the map of `node` with three hits from a camera above
    /// it: OctoMap's hit adds 0.85 to a voxel's log-odds, which a cleared voxel holds at
    /// its floor, -2.0, and a voxel at 0 or above is occupied.
    fn mark(node: &Node, point: [f64; 3]) {
        let mut map = lock(&node.map);
        let scan = Scan {
            frame: &node.frame,
            sensor: above(point),
            points: &[[0.0, 0.0, look_from_m() as f32]],
            max_range_m: node.config.max_range_m,
        };
        for _ in 0..3 {
            map.voxels
                .insert(&scan, None)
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
            &objects(vec![cube_moved("box", BESIDE), removed("nothing")]),
        );
        assert!(
            matches!(refused, Err(PlacingRefusal::Refused(Refusal::Rejected(_)))),
            "{refused:?}"
        );
        assert!(occupied_at(&node, BESIDE), "after a refused batch");
        applied(&node, &objects(vec![cube_moved("box", BESIDE)])).expect("moved");
        assert!(!occupied_at(&node, BESIDE), "with the box moved onto it");
        mark(&node, BESIDE);
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        assert!(
            !occupied_at(&node, BESIDE),
            "with the box attached where it stands"
        );
    }

    // With unseen_space "occupied", an object taken away leaves unknown the voxels it cleared,
    // which count occupied again where nothing shows them clear: a box added over voxels no
    // ray has reached, moved, and then removed leaves none of them known. By default they
    // stay cleared.
    #[test]
    fn with_unseen_space_occupied_an_object_taken_away_leaves_its_voxels_unknown() {
        let cleared_where_it_stood = |params: &Parameters| {
            let node = started(params, false);
            measure_at(&node, after(1_000), still());
            let elsewhere = [BESIDE[0], BESIDE[1], BESIDE[2] + 0.4];
            let key = lock(&node.map).voxels.key(BESIDE).expect("inside the map");
            let known = |node: &Node| lock(&node.map).voxels.voxel(key) != Voxel::Unknown;
            assert!(!known(&node));
            applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
            assert!(known(&node), "cleared under the box");
            applied(&node, &objects(vec![cube_moved("box", elsewhere)])).expect("moved");
            let after_the_move = known(&node);
            applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added again");
            applied(&node, &objects(vec![removed("box")])).expect("removed");
            let counted_occupied = node.unseen.as_ref().map(|unseen| {
                let map = lock(&node.map);
                let swept = lock(&unseen.sweep).swept.clone();
                let (planning, _) =
                    unseen
                        .known
                        .planning_map(&map.voxels, &swept, map.view.as_ref());
                planning.is_occupied(key)
            });
            (after_the_move, known(&node), counted_occupied)
        };
        assert_eq!(cleared_where_it_stood(&parameters()), (true, true, None));
        assert_eq!(
            cleared_where_it_stood(&unseen_occupied(|_| {})),
            (false, false, Some(true))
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
            lock(&node.scene)
                .scene
                .snapshot(0.0, 0.0, 0.0)
                .allowed_pairs,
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
    // clock.
    #[test]
    fn a_static_robot_frame_answers_at_the_time_of_the_answer() {
        let node = started(&parameters(), false);
        let assert_now = |answer: &dyn Fn() -> SystemTime, what: &str| {
            let asked_at = SystemTime::now();
            let timestamp = on_a_runtime(answer);
            assert!(
                (asked_at..=SystemTime::now()).contains(&timestamp),
                "{what}: {timestamp:?}"
            );
        };
        let scene_time = || planning_scene(&node).expect("the scene").timestamp;
        assert_now(&scene_time, "no object");
        applied(&node, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        assert_now(&scene_time, "an object in the robot frame");
        assert_now(&|| wait_for(node.robot_frame_timestamp()), "the map");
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
        let scene_failure = get_planning_scene::Failure::from(PlacingRefusal::from(
            on_a_runtime(|| planning_scene(&node)).expect_err("the scene is refused"),
        ));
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

    // A detach whose object the tree cannot place back in the root of the robot frame's chain
    // is refused with the failure kind of the placement, broken_tree, the message naming the
    // object and then the cause, and the hand keeps the object.
    #[test]
    fn a_detach_the_tree_cannot_place_names_its_object() {
        let node = holding_a_box_in_odom();
        attached(&node, &attach_to_the_left_hand("box")).expect("attached");
        robot_in_odom(&node, "another_base");
        let detach = apply_attached_collision_object::RequestData {
            object_id: "box".to_string(),
            link_name: None,
            touch_links: None,
            operation: "detach".to_string(),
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
        let held = lock(&node.scene)
            .scene
            .snapshot(0.0, 0.0, 0.0)
            .attached_objects;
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
        assert!(lock(&bound.scene).roots.is_empty());

        let waiting_long = Parameters {
            lookup_timeout_s: 3600.0,
            ..parameters()
        };
        let unbound = started(&waiting_long, false);
        assert_eq!(unbound.lookup_timeout(), Duration::ZERO);
        applied(&unbound, &objects(vec![cube("add", "box", BESIDE)])).expect("added");
        assert_eq!(lock(&unbound.scene).roots["box"].frame(), &unbound.frame);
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
                take_frame(
                    intake,
                    &frame_seeing(after(ms), LOOK_FROM_MM),
                    &above(BESIDE),
                );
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
            send_frame(&newest, ms);
        }
        let stamp = |arrival: Newest| arrival.map(|arrival| arrival.frame.header.timestamp);
        assert_eq!(stamp(next_frame(&mut frames).await), Some(after(200)));
        assert!(
            tokio::time::timeout(Duration::ZERO, next_frame(&mut frames))
                .await
                .is_err(),
            "the intake waits for a frame it has not taken"
        );
        send_frame(&newest, 300);
        assert_eq!(stamp(next_frame(&mut frames).await), Some(after(300)));
        drop(newest);
        assert_eq!(stamp(next_frame(&mut frames).await), None);
    }

    /// The test parameters with unseen space counted occupied, and `edit`ed.
    fn unseen_occupied(edit: impl FnOnce(&mut Parameters)) -> Parameters {
        let mut params = Parameters {
            unseen_space: "occupied".to_string(),
            ..parameters()
        };
        edit(&mut params);
        params
    }

    /// The right arm at Ready with its elbow `share` of the way from Ready's to 1.3 rad.
    fn bending(share: f64) -> [f64; ARM_DOF] {
        let from = ready(RIGHT)[3];
        elbow_at(RIGHT, from + (1.3 - from) * share)
    }

    /// Measures the right arm through the bend, the left at Ready, each state taken into
    /// the sweep as its task takes the newest one, then both arms back at Ready.
    fn measure_the_bend(node: &Node, from_ms: u64) {
        let unseen = node.unseen.as_ref().expect("unseen space counts occupied");
        for k in 1..=5_u32 {
            let mut measured = still();
            measured.arms[RIGHT] = bending(f64::from(k) / 5.0);
            measure_at(node, after(from_ms + 100 * u64::from(k)), measured);
            sweep_newest(node, unseen).expect("the sweep takes the state");
        }
        measure_at(node, after(from_ms + 600), still());
    }

    // By default, space no ray has reached counts free, and the node keeps no sweep. With
    // unseen_space "occupied", the right elbow's bend from Ready, which passes on the plain
    // map, is refused through space the camera has not seen, saying so; once the arm has
    // been measured through it, it passes; a clear of the map takes the sweep with it.
    #[test]
    fn with_unseen_space_occupied_the_arms_move_where_the_robot_has_been() {
        let plain = started(&parameters(), false);
        assert!(plain.unseen.is_none());
        measure_at(&plain, after(0), still());
        let request = path_of(RIGHT, &[bending(1.0)]);
        assert!(
            check(&plain, &request, an_hour_on())
                .expect("an answer")
                .clear
        );
        let node = started(&unseen_occupied(|_| {}), false);
        measure_at(&node, after(0), still());
        let refused = check(&node, &request, an_hour_on()).expect("an answer");
        assert!(!refused.clear);
        assert!(
            refused.reason.ends_with(UNSEEN_CAUSE),
            "the reason names the unseen space: {}",
            refused.reason
        );
        measure_the_bend(&node, 0);
        let passed = check(&node, &request, an_hour_on()).expect("an answer");
        assert!(passed.clear, "{passed:?}");
        clear(&node);
        assert!(
            !check(&node, &request, an_hour_on())
                .expect("an answer")
                .clear
        );
    }

    // A clear of the map while an arm stands away from the start of its known-free joint
    // path keeps the sweep, so the arm goes back the way it came; a clear with every arm at
    // the start of its path starts the sweep again from the fixed body.
    #[test]
    fn a_clear_while_an_arm_stands_out_keeps_the_sweep() {
        let home = serde_json::json!({ "right_arm": [ready(RIGHT).to_vec()] }).to_string();
        let node = started(
            &unseen_occupied(|params| params.known_free_joint_paths = home),
            false,
        );
        let unseen = node.unseen.as_ref().expect("unseen space counts occupied");
        for k in 0..=5_u32 {
            let mut measured = still();
            measured.arms[RIGHT] = bending(f64::from(k) / 5.0);
            measure_at(&node, after(100 * u64::from(k)), measured);
            sweep_newest(&node, unseen).expect("the sweep takes the state");
        }
        clear(&node);
        let back = check(&node, &path_of(RIGHT, &[ready(RIGHT)]), an_hour_on());
        assert!(back.expect("an answer").clear, "back along the sweep");
        measure_at(&node, after(600), still());
        sweep_newest(&node, unseen).expect("the sweep takes the state");
        let out = path_of(RIGHT, &[bending(1.0)]);
        assert!(check(&node, &out, an_hour_on()).expect("an answer").clear);
        clear(&node);
        let refused = check(&node, &out, an_hour_on()).expect("an answer");
        assert!(!refused.clear);
        assert!(refused.reason.ends_with(UNSEEN_CAUSE), "{}", refused.reason);
    }

    /// A goal for the right arm of `node` from where it stands to every joint within 1 mrad
    /// of `q`, in 2 s: a goal sampled that near `q` moves no point of the arm a quarter of a
    /// voxel from where `q` puts it.
    fn near_goal(node: &Node, q: &[f64; ARM_DOF]) -> GoalRequestData {
        let mut goal = joint_goal(node, RIGHT, q);
        for constraint in &mut goal.goal_joint_constraints {
            constraint.tolerance_above = 0.001;
            constraint.tolerance_below = 0.001;
        }
        GoalRequestData {
            allowed_planning_time_s: 2.0,
            ..goal
        }
    }

    /// Marks seen, as a ray straight down from the top of the map to 5 cm above the floor
    /// would, each column of the map within 10 cm of the right arm's bodies through the
    /// bend.
    fn see_the_bend(node: &Node) {
        let model = &node.arms[RIGHT];
        let fingers = node
            .own
            .fingers(RIGHT, &model.geometry)
            .expect("the fingers");
        let arm = Arm::new(&model.name, &model.geometry)
            .riding(&fingers)
            .expect("the fingers ride the arm");
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for k in 0..=10 {
            for (_, body) in arm.bodies(&bending(f64::from(k) / 10.0)) {
                let (center, radius) = body.bounding_sphere();
                for i in 0..2 {
                    lo[i] = lo[i].min(center[i] - radius - 0.1);
                    hi[i] = hi[i].max(center[i] + radius + 0.1);
                }
            }
        }
        let frame = node.frame.clone();
        let mut map = lock(&node.map);
        let columns = |i: usize| {
            (0..)
                .map(move |k| lo[i] + 0.02 * f64::from(k))
                .take_while(move |c| *c <= hi[i])
        };
        for x in columns(0) {
            for y in columns(1) {
                let sensor = Transform::new([x, y, 1.35], frame_tree::UnitQuaternion::IDENTITY)
                    .expect("a pose");
                map.voxels
                    .insert(
                        &Scan {
                            frame: &frame,
                            sensor,
                            points: &[[0.0, 0.0, -1.3]],
                            max_range_m: PositiveFinite::parse(2.0).expect("positive"),
                        },
                        None,
                    )
                    .expect("the map's frame");
            }
        }
    }

    // With unseen_space "occupied", a plan of the right elbow's bend is refused while the
    // camera has not seen the space it passes, saying that space is the cause, and plans
    // once the camera has seen it.
    #[test]
    fn with_unseen_space_occupied_a_plan_refused_on_unseen_space_says_so() {
        let node = started(&unseen_occupied(|_| {}), false);
        measure_at(&node, after(0), still());
        let bent = bending(1.0);
        let taken = admit(&node, &near_goal(&node, &bent)).expect("the goal is taken");
        let refusal = match plan(&node, &taken, &AtomicBool::new(false)) {
            Err(PlanEnd::Failed(_, message)) => message,
            Err(PlanEnd::Stopped) => panic!("nothing stops the plan"),
            Ok(planned) => panic!("a plan through unseen space: {planned:?}"),
        };
        assert!(refusal.ends_with(UNSEEN_CAUSE), "{refusal}");
        see_the_bend(&node);
        let taken = admit(&node, &near_goal(&node, &bent)).expect("the goal is taken");
        let planned = plan(&node, &taken, &AtomicBool::new(false));
        assert!(
            planned.is_ok(),
            "{:?}",
            planned.err().map(|end| match end {
                PlanEnd::Failed(_, message) => message,
                PlanEnd::Stopped => "stopped".to_string(),
            })
        );
    }

    // A known-free joint path frees the arm's sweep along it before any motion: the bend
    // along it passes. One naming an arm the robot lacks, or a position of other than
    // seven joints, stops the node naming the parameter.
    #[test]
    fn a_known_free_joint_path_lets_the_arm_move_along_it() {
        let path = |positions: &[[f64; ARM_DOF]]| {
            let positions: Vec<Vec<f64>> = positions.iter().map(|q| q.to_vec()).collect();
            serde_json::json!({ "right_arm": positions }).to_string()
        };
        let along = path(&[ready(RIGHT), bending(1.0)]);
        let node = started(
            &unseen_occupied(|params| params.known_free_joint_paths = along),
            false,
        );
        measure_at(&node, after(0), still());
        let checked = check(&node, &path_of(RIGHT, &[bending(1.0)]), an_hour_on());
        assert!(checked.expect("an answer").clear);
        let refusal = |paths: String| {
            let config = Config::parse(&unseen_occupied(|params| {
                params.known_free_joint_paths = paths
            }))
            .expect("a config");
            let model = Described::bundled("openarm_v2")
                .model::<ARM_DOF, DUAL_DOF, ARMS>()
                .expect("OpenArm v2's model");
            let tree = RobotTree::new(config.cache_window, NodeClock::wall()).expect("a window");
            match start(
                config,
                (Arc::new(tree), PeppyClock::wall()),
                "openarm_v2",
                model,
                false,
                false,
            ) {
                Ok(_) => panic!("the node starts"),
                Err(e) => e.to_string(),
            }
        };
        assert_eq!(
            refusal(r#"{"third_arm": []}"#.to_string()),
            "known_free_joint_paths names \"third_arm\", no arm of the robot; its arms are \
             left_arm, right_arm"
        );
        assert_eq!(
            refusal(r#"{"left_arm": [[0, 0, 0]]}"#.to_string()),
            "known_free_joint_paths gives left_arm a position of other than its 7 joints"
        );
    }

    /// A route of the left arm from near its home out to the side and down, with two
    /// corners on its way.
    const ROUTE: [[f64; ARM_DOF]; 4] = [
        [0.0, -0.09, 0.0, 0.05, 0.0, 0.0, 0.0],
        [0.15, -0.148, 0.3, 0.107, 0.4, 0.1, -0.029],
        [0.9, -0.08, 1.03, 1.04, 1.0, 0.1, 0.0],
        [1.29, 0.067, 1.465, 1.71, 1.31, 0.68, 0.0],
    ];

    /// `q` of the left arm mirrored to the right: each joint but the fourth turned the
    /// other way.
    fn mirrored(q: &[f64; ARM_DOF]) -> [f64; ARM_DOF] {
        std::array::from_fn(|i| if i == 3 { q[i] } else { -q[i] })
    }

    /// The test parameters with unseen space counted occupied, 0.4 m free above the highest
    /// seen voxel of a column, and `ROUTE` and its mirror the arms' known-free paths.
    fn on_the_route() -> Parameters {
        let path = |route: Vec<[f64; ARM_DOF]>| -> Vec<Vec<f64>> {
            route.iter().map(|q| q.to_vec()).collect()
        };
        let paths = serde_json::json!({
            "left_arm": path(ROUTE.to_vec()),
            "right_arm": path(ROUTE.iter().map(mirrored).collect()),
        });
        unseen_occupied(|params| {
            params.known_free_joint_paths = paths.to_string();
            params.free_above_seen_m = 0.4;
        })
    }

    /// `node` measured at `at_ms` with the arm `arm` at `q` of its known-free path, its
    /// mirror on the right, the other arm at the start of its path, and both grippers at
    /// `opening`; with unseen space counted occupied, the sweep takes the state.
    fn measured_on_the_route(
        node: &Node,
        at_ms: u64,
        arm: ArmId,
        q: &[f64; ARM_DOF],
        opening: f64,
    ) {
        let (left, right) = if arm == LEFT {
            (*q, mirrored(&ROUTE[0]))
        } else {
            (ROUTE[0], mirrored(q))
        };
        let measured = Measured {
            arms: PerArm::new([left, right]),
            openings: PerArm::new([opening, opening]),
        };
        measure_at(node, after(at_ms), measured);
        if let Some(unseen) = &node.unseen {
            sweep_newest(node, unseen).expect("the sweep takes the state");
        }
    }

    // On a map no ray has reached, each arm runs its known-free path, its legs and the arcs
    // that round its corners, from either end and in part. With the gripper shut every
    // check passes; at other openings each check answers as it does where unseen space
    // counts free, where the arm's own links come nearer each other on some legs.
    #[test]
    fn each_arm_runs_its_known_free_path_however_its_gripper_stands() {
        let reversed: Vec<[f64; ARM_DOF]> = ROUTE.iter().rev().copied().collect();
        let free = started(&parameters(), false);
        for route in [ROUTE.to_vec(), reversed] {
            let node = started(&on_the_route(), false);
            let mut at_ms = 0;
            for arm in [LEFT, RIGHT] {
                let along = |waypoints: &[[f64; ARM_DOF]]| -> Vec<[f64; ARM_DOF]> {
                    if arm == LEFT {
                        waypoints.to_vec()
                    } else {
                        waypoints.iter().map(mirrored).collect()
                    }
                };
                for opening in [0.0, 0.5, 1.0] {
                    at_ms += 1000;
                    for measured in [&node, &free] {
                        measured_on_the_route(measured, at_ms, arm, &route[0], opening);
                    }
                    for waypoints in [&route[1..2], &route[1..3], &route[1..], &route[..]] {
                        let path = path_of(arm, &along(waypoints));
                        let checked = check(&node, &path, an_hour_on()).expect("an answer");
                        let context = format!(
                            "{} from {:?} through {} waypoints, the gripper at {opening}",
                            arm_name(arm),
                            route[0],
                            waypoints.len()
                        );
                        if opening == 0.0 {
                            assert!(checked.clear, "{context}: {}", checked.reason);
                        } else {
                            let plain = check(&free, &path, an_hour_on()).expect("an answer");
                            assert_eq!(
                                checked.clear, plain.clear,
                                "{context}: {} where unseen space counts free: {}",
                                checked.reason, plain.reason
                            );
                        }
                    }
                }
            }
        }
    }

    /// The boxes in which unseen space counts free in front of OpenArm v2's shoulders: the
    /// column beside and behind the robot, and the wedge in front of the shoulders above
    /// the forearms at Ready.
    const BOXES: &str = "[[[-0.30, -0.42, 0.45], [0.06, 0.42, 0.95]], \
                          [[0.06, -0.30, 0.60], [0.30, 0.30, 0.95]]]";

    /// Marks seen, as a ray straight down from the top of the map would, a top at `top_z`
    /// over every column of the map from `from_x` on, with the space above it free.
    fn see_a_top(node: &Node, from_x: f64, top_z: f64) {
        let frame = node.frame.clone();
        let bounds = node.config.bounds;
        let mut map = lock(&node.map);
        let size = map.voxels.voxel_size();
        let steps = |lo: f64, hi: f64| {
            (0..)
                .map(move |k| lo + size / 2.0 + size * f64::from(k))
                .take_while(move |c| *c < hi)
        };
        for x in steps(from_x, bounds.max[0]) {
            for y in steps(bounds.min[1], bounds.max[1]) {
                let from = bounds.max[2] - size;
                let sensor = Transform::new([x, y, from], frame_tree::UnitQuaternion::IDENTITY)
                    .expect("a pose");
                map.voxels
                    .insert(
                        &Scan {
                            frame: &frame,
                            sensor,
                            points: &[[0.0, 0.0, (top_z - from) as f32]],
                            max_range_m: PositiveFinite::parse(2.0).expect("positive"),
                        },
                        None,
                    )
                    .expect("the map's frame");
            }
        }
    }

    // The known-free boxes free at start each voxel whose center lies in one: 5 by 5 by 5
    // voxels of 2 cm in a box 10 cm on a side, its faces on voxel faces.
    #[test]
    fn the_known_free_boxes_free_the_voxels_in_them() {
        let assumed = |boxes: &str| {
            let node = started(
                &unseen_occupied(|params| params.known_free_boxes = boxes.to_string()),
                false,
            );
            let unseen = node.unseen.as_ref().expect("unseen space counts occupied");
            unseen.known.assumed.count()
        };
        assert_eq!(assumed(""), 0);
        assert_eq!(assumed("[[[0.1, 0.1, 0.5], [0.2, 0.2, 0.6]]]"), 125);
    }

    /// The left hand's goal over the top in front: its grasp point at `position`, pointing
    /// down, turned about its approach axis as the plan finds, planned in 3 s.
    fn hand_down_at(node: &Node, position: [f64; 3]) -> GoalRequestData {
        let tcp = node.arms[LEFT].grasp_link.clone();
        GoalRequestData {
            goal_joint_constraints: Vec::new(),
            goal_position_constraints: vec![GoalGoalPositionConstraintsItem {
                link_name: tcp.clone(),
                frame: None,
                timestamp: None,
                position,
                tolerance_m: 0.01,
            }],
            goal_orientation_constraints: vec![GoalGoalOrientationConstraintsItem {
                link_name: tcp,
                frame: None,
                timestamp: None,
                orientation: [1.0, 0.0, 0.0, 0.0],
                tolerance_rad: 0.1,
                free_axis: "z".to_string(),
            }],
            allowed_planning_time_s: 3.0,
            ..joint_goal(node, LEFT, &ROUTE[3])
        }
    }

    /// The left arm's path of the plan of `goal` on `node` from where it stands, its start
    /// first, or the refusal, with the time the plan took.
    fn planned_left(
        node: &Node,
        goal: &GoalRequestData,
    ) -> (std::result::Result<Vec<[f64; ARM_DOF]>, String>, Duration) {
        let started = Instant::now();
        let planned = on_a_runtime(|| {
            let taken = admit(node, goal).expect("the goal is taken");
            plan(node, &taken, &AtomicBool::new(false))
        });
        let path = match planned {
            Ok((_, arms, _)) => {
                let positions = |q: &[f64]| <[f64; ARM_DOF]>::try_from(q).expect("seven joints");
                let arm = &arms[0];
                Ok(std::iter::once(positions(&arm.start_joint_positions))
                    .chain(arm.waypoints.iter().map(|w| positions(&w.joint_positions)))
                    .collect())
            }
            Err(PlanEnd::Failed(_, message)) => Err(message),
            Err(PlanEnd::Stopped) => panic!("nothing stops the plan"),
        };
        (path, started.elapsed())
    }

    /// `path` as a joint path runs it, its corners rounded, at `count` + 1 evenly spaced
    /// states.
    fn run_along(path: &[[f64; ARM_DOF]], count: u32) -> Vec<[f64; ARM_DOF]> {
        let vectors: Vec<Vec<f64>> = path.iter().map(|q| q.to_vec()).collect();
        let rounded = control_core::path_timing::RoundedPath::joint_path(&vectors);
        (0..=count)
            .map(|k| {
                let s = rounded.length() * f64::from(k) / f64::from(count);
                rounded.at(s).try_into().expect("seven joints")
            })
            .collect()
    }

    // A probe, which prints what it finds: from the end of the left arm's known-free route,
    // its gripper shut, with unseen space counted occupied but in the known-free boxes and
    // a top seen in front, whether RRTConnect plans the hand down over the top within 3 s,
    // and back to the route's end once the arm has been measured along the way out. For a
    // plan refused, the links that the plan found where unseen space counts free bring
    // nearer than the clearance to space counted occupied, and where.
    #[test]
    #[ignore = "a probe: run with --ignored --nocapture"]
    fn a_departure_from_the_route_end_probe() {
        let with_unseen = |unseen_space: &str| {
            let node = started(
                &Parameters {
                    known_free_boxes: BOXES.to_string(),
                    unseen_space: unseen_space.to_string(),
                    ..on_the_route()
                },
                false,
            );
            see_a_top(&node, 0.30, 0.49);
            measured_on_the_route(&node, 1_000, LEFT, &ROUTE[3], 0.0);
            node
        };
        let (node, plain) = (with_unseen("occupied"), with_unseen("free"));
        let goal = hand_down_at(&node, [0.40, 0.15, 0.62]);
        let (out, took) = planned_left(&node, &goal);
        eprintln!(
            "out from the route's end in {took:?}: {:?}",
            out.as_ref().map(Vec::len)
        );
        let (seen_out, took) = planned_left(&plain, &goal);
        eprintln!(
            "out where unseen space counts free in {took:?}: {:?}",
            seen_out.as_ref().map(Vec::len)
        );
        if let (Err(_), Ok(path)) = (&out, &seen_out) {
            let unseen = node.unseen.as_ref().expect("unseen space counts occupied");
            let planning = {
                let map = lock(&node.map);
                let swept = lock(&unseen.sweep).swept.clone();
                unseen
                    .known
                    .planning_map(&map.voxels, &swept, map.view.as_ref())
                    .0
            };
            let model = &node.arms[LEFT];
            let fingers = node
                .own_at(node.latest().as_ref())
                .fingers(LEFT, &model.geometry)
                .expect("the fingers");
            let arm = Arm::new(&model.name, &model.geometry)
                .riding(&fingers)
                .expect("the fingers ride the arm");
            let states = run_along(path, 20);
            for (k, q) in states.iter().enumerate() {
                for (link, distance, voxel) in
                    crate::known_free::nearest_occupied(&arm, q, &planning, 0.021)
                {
                    eprintln!(
                        "  {}%: {link} {distance:.3} m from the voxel at {voxel:.2?}",
                        k * 5
                    );
                }
            }
        }
        if let Ok(path) = out.as_ref().or(seen_out.as_ref()) {
            for (k, q) in (1_u64..).zip(run_along(path, 200)) {
                measured_on_the_route(&node, 1_000 + 20 * k, LEFT, &q, 0.0);
            }
            let back = GoalRequestData {
                allowed_planning_time_s: 3.0,
                ..joint_goal(&node, LEFT, &ROUTE[3])
            };
            let (back, took) = planned_left(&node, &back);
            eprintln!(
                "back to the route's end in {took:?}: {:?}",
                back.map(|path| path.len())
            );
        }
    }

    /// The left arm's way on from the end of `ROUTE` to the front: the hand high in front of
    /// the chest, pointing forward and down, every body within the known-free boxes of
    /// `ENVELOPE` or the space `ROUTE` sweeps.
    const FRONT: [[f64; ARM_DOF]; 11] = [
        [1.394, -0.201, 0.211, 1.483, 0.903, 0.179, 0.52],
        [1.316, -0.112, -0.006, 1.597, 0.637, 0.258, 0.761],
        [1.338, -0.039, -0.31, 1.745, 0.556, 0.094, 1.152],
        [1.274, 0.057, -0.397, 1.727, 0.777, 0.037, 1.223],
        [1.339, 0.167, -0.722, 1.828, 0.711, -0.017, 1.272],
        [1.374, 0.012, -0.69, 1.939, 0.686, -0.004, 1.238],
        [1.351, 0.096, -1.079, 2.119, 0.674, -0.078, 1.334],
        [1.275, -0.401, -1.497, 2.348, 0.386, 0.466, 0.647],
        [0.41, -2.301, -0.606, 2.323, -0.03, -0.146, 0.464],
        [-0.191, -1.743, -0.495, 2.327, -0.47, -0.329, 0.162],
        [-0.341, -2.121, -0.556, 2.299, -0.408, 0.115, -1.409],
    ];

    /// The boxes in which unseen space counts free about OpenArm v2: beside and behind the
    /// body from 0.30 m up, and in front from 0.60 m up to 0.30 m ahead.
    const ENVELOPE: &str = "[[[-0.30, -0.47, 0.30], [0.03, 0.47, 0.95]], \
                             [[0.03, -0.47, 0.60], [0.30, 0.47, 0.95]]]";

    /// The test parameters with unseen space counted occupied, 0.4 m free above the highest
    /// seen voxel of a column, the boxes of `ENVELOPE`, and `ROUTE` on to `FRONT` and its
    /// mirror the arms' known-free paths.
    fn on_the_front_route() -> Parameters {
        let route: Vec<[f64; ARM_DOF]> = ROUTE.iter().chain(&FRONT).copied().collect();
        let path = |route: &[[f64; ARM_DOF]]| -> Vec<Vec<f64>> {
            route.iter().map(|q| q.to_vec()).collect()
        };
        let mirror: Vec<[f64; ARM_DOF]> = route.iter().map(mirrored).collect();
        let paths = serde_json::json!({ "left_arm": path(&route), "right_arm": path(&mirror) });
        Parameters {
            known_free_joint_paths: paths.to_string(),
            known_free_boxes: ENVELOPE.to_string(),
            ..on_the_route()
        }
    }

    /// The check of the left arm's `path` from its first state through the others.
    fn checked_left(node: &Node, path: &[[f64; ARM_DOF]]) -> check_joint_path::Response {
        let mut request = path_of(LEFT, &path[1..]);
        request.arms[0].start_joint_positions = Some(path[0].to_vec());
        check(node, &request, an_hour_on()).expect("an answer")
    }

    // With unseen space counted occupied, a plan from the end of the left arm's known-free
    // route over a top seen in front, and the plan back from where the arm settled, 0.01 rad
    // off the first plan's end in each joint as a settle tolerance allows, each pass the
    // check of the path they answer from the start they answer: that start and every
    // waypoint after it. The plan back's path with its first waypoint after the start left
    // out cuts its corner through space counted occupied, and the check refuses it.
    #[test]
    fn a_plan_passes_its_own_check_from_where_it_starts() {
        let node = started(&on_the_front_route(), false);
        see_a_top(&node, 0.30, 0.49);
        let front = FRONT[FRONT.len() - 1];
        measured_on_the_route(&node, 1_000, LEFT, &front, 0.0);
        let mut over = GoalRequestData {
            allowed_planning_time_s: 10.0,
            ..hand_down_at(&node, [0.43, 0.03, 0.64])
        };
        over.goal_position_constraints[0].tolerance_m = 0.03;
        over.goal_orientation_constraints[0].tolerance_rad = 0.6;
        let (out, _) = planned_left(&node, &over);
        let out = out.expect("a plan over the top");
        let checked = checked_left(&node, &out);
        assert!(checked.clear, "out: {}", checked.reason);
        let settled = out[out.len() - 1].map(|q| q + 0.01);
        measured_on_the_route(&node, 2_000, LEFT, &settled, 0.0);
        let back = GoalRequestData {
            allowed_planning_time_s: 10.0,
            ..joint_goal(&node, LEFT, &front)
        };
        let (back, _) = planned_left(&node, &back);
        let back = back.expect("a plan back");
        assert_eq!(back[0], settled);
        let checked = checked_left(&node, &back);
        assert!(checked.clear, "back: {}", checked.reason);
        assert!(back.len() > 2, "a corner on the way back");
        let cut: Vec<[f64; ARM_DOF]> = std::iter::once(back[0])
            .chain(back[2..].iter().copied())
            .collect();
        let checked = checked_left(&node, &cut);
        assert!(!checked.clear);
        assert_eq!(checked.clear_waypoints, 0, "{}", checked.reason);
    }

    // How long a check and a plan of the right elbow's bend take on the plain map and with
    // unseen space counted occupied, the camera having seen the columns about the bend:
    // printed, for the record.
    #[test]
    #[ignore = "a timing: run with --ignored --nocapture"]
    fn the_added_time_of_unseen_space() {
        let bent = bending(1.0);
        for params in [parameters(), unseen_occupied(|_| {})] {
            let node = started(&params, false);
            measure_at(&node, after(0), still());
            see_the_bend(&node);
            let times: Vec<(Duration, Duration)> = (0..5)
                .map(|_| {
                    let asked = Instant::now();
                    let checked = check(&node, &path_of(RIGHT, &[bent]), an_hour_on());
                    assert!(checked.expect("an answer").clear);
                    let checked = asked.elapsed();
                    let asked = Instant::now();
                    let taken = admit(&node, &near_goal(&node, &bent)).expect("taken");
                    assert!(plan(&node, &taken, &AtomicBool::new(false)).is_ok());
                    (checked, asked.elapsed())
                })
                .collect();
            eprintln!(
                "unseen_space {}: check, plan {times:?}",
                params.unseen_space
            );
        }
    }

    /// The pose of a camera on the robot's chest, 0.79 m up, that looks ahead 28 degrees
    /// off straight down.
    fn chest_pose() -> Transform {
        let rotation =
            UnitQuaternion::from_euler_angles(-2.6529002323, 0.0, -std::f64::consts::FRAC_PI_2);
        Transform::try_from(&Isometry3::from_parts(
            Translation3::new(0.0792, 0.0315, 0.7941),
            rotation,
        ))
        .expect("a finite pose")
    }

    /// The lens of the chest camera: 640 by 360 pixels, 52 degrees from the top of its
    /// picture to the bottom.
    fn chest_lens() -> Pinhole {
        let focal = 180.0 / 26.0_f64.to_radians().tan();
        Pinhole::parse(&Intrinsics {
            width: 640,
            height: 360,
            fx: focal,
            fy: focal,
            cx: 319.5,
            cy: 179.5,
            distortion_model: "none",
            distortion: &[],
        })
        .expect("a pinhole model")
    }

    /// The intake of `node` from the chest camera, which leaves out the robot's bodies.
    fn chest_intake(node: Arc<Node>) -> Intake<ARM_DOF, DUAL_DOF, ARMS> {
        let lens = chest_lens();
        let mesh_filter =
            mesh_filter_between_the_depths(&node.config.mesh_filter, 0.1, 15.0).expect("range");
        Intake::new(
            node,
            DepthStream {
                rays: PixelRays::of(&lens),
                geometry: depth_camera::DepthCamera {
                    lens,
                    depth_model: DepthModel::Z,
                    frame: FrameName::parse(CAMERA_FRAME).expect("a frame name"),
                    depth_in_color: Transform::IDENTITY,
                    align_mode: "depth_to_color".to_string(),
                },
                depth_unit: 0.001,
                mesh_filter,
            },
        )
    }

    /// A box in the robot frame, by its lowest and its highest corner.
    type Solid = ([f64; 3], [f64; 3]);

    /// How far along `d` from `origin`, in lengths of `d`, the ray first meets the box
    /// `lo`-`hi`, if it does.
    fn slab(origin: Vector3<f64>, d: Vector3<f64>, lo: [f64; 3], hi: [f64; 3]) -> Option<f64> {
        let (mut near, mut far) = (0.0_f64, f64::INFINITY);
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if origin[i] < lo[i] || origin[i] > hi[i] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((lo[i] - origin[i]) / d[i], (hi[i] - origin[i]) / d[i]);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        (near <= far).then_some(near)
    }

    /// The frame the chest camera takes at `at` of a floor at height 0 and `solids` on it.
    fn chest_frame(at: SystemTime, solids: &[Solid]) -> depth_stream::Message {
        let lens = chest_lens();
        let pose = Isometry3::from(&chest_pose());
        let origin = pose.translation.vector;
        let mut data = Vec::with_capacity(640 * 360 * 2);
        for v in 0..360_u32 {
            for u in 0..640_u32 {
                let (x, y) = lens.ray(f64::from(u), f64::from(v));
                let d = pose.rotation * Vector3::new(x, y, 1.0);
                let mut t = f64::INFINITY;
                if d.z < 0.0 {
                    t = t.min(-origin.z / d.z);
                }
                for (lo, hi) in solids {
                    if let Some(hit) = slab(origin, d, *lo, *hi) {
                        t = t.min(hit);
                    }
                }
                let mm = if t.is_finite() && t * 1000.0 < 65000.0 {
                    (t * 1000.0).round() as u16
                } else {
                    0
                };
                data.extend_from_slice(&mm.to_le_bytes());
            }
        }
        depth_stream::Message {
            header: depth_stream::MessageHeader {
                timestamp: at,
                frame: CAMERA_FRAME.to_string(),
                capture_index: 0,
                align_mode: "depth_to_color".to_string(),
            },
            encoding: "z16".to_string(),
            width: 640,
            height: 360,
            data,
        }
    }

    // A low table flush against the robot: the chest camera sees its top from where the
    // bottom edge of its picture meets it, 0.10 m ahead of the robot's center, on. A
    // top-down grasp of each arm over it, and the left arm's ready posture, reach into the
    // strip in front of the body that the picture leaves out. With top_under_view_m of
    // 0.08 m the strip continues the top: each of them checks clear, and the strip stays
    // occupied below the top and is free above it. A column beside the picture stays
    // occupied. With 0 they are refused, and the strip is occupied above the top too.
    #[test]
    fn a_low_top_seen_ahead_continues_back_to_the_robot() {
        const TOP: f64 = 0.29;
        let solids: [Solid; 1] = [([0.05, -0.6, 0.0], [0.9, 0.6, TOP])];
        let reaching = [
            (LEFT, [-0.975, -0.054, 1.568, 0.927, 0.483, 0.07, -1.193]),
            (RIGHT, [-0.012, 0.014, 0.454, 1.662, 1.571, 0.785, -1.571]),
            (LEFT, ready(LEFT)),
        ];
        for reach in [0.0, 0.08] {
            let params = unseen_occupied(|params| {
                params.known_free_boxes = ENVELOPE.to_string();
                params.free_above_seen_m = 0.4;
                params.top_under_view_m = reach;
            });
            let node = Arc::new(started(&params, false));
            measured_on_the_route(&node, 1_000, LEFT, &ROUTE[0], 0.0);
            let mut intake = chest_intake(node.clone());
            take_frame(
                &mut intake,
                &chest_frame(after(1_000), &solids),
                &chest_pose(),
            );
            for (arm, q) in reaching {
                let mut request = path_of(arm, &[q]);
                request.arms[0].start_joint_positions = Some(q.to_vec());
                let checked = check(&node, &request, an_hour_on()).expect("an answer");
                assert_eq!(
                    checked.clear,
                    reach > 0.0,
                    "{} at {q:?}, top_under_view_m {reach}: {}",
                    arm_name(arm),
                    checked.reason
                );
            }
            let unseen = node.unseen.as_ref().expect("unseen space occupied");
            let map = lock(&node.map);
            let swept = lock(&unseen.sweep).swept.clone();
            let (planning, _) = unseen
                .known
                .planning_map(&map.voxels, &swept, map.view.as_ref());
            let occupied = |p: [f64; 3]| planning.is_occupied(planning.key(p).expect("in the map"));
            assert!(occupied([0.07, 0.29, TOP - 0.03]));
            assert_eq!(occupied([0.07, 0.29, TOP + 0.05]), reach == 0.0);
            assert!(occupied([0.05, 0.45, TOP + 0.05]));
        }
    }
}
