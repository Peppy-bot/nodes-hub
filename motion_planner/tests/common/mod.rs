//! What the node's tests share: the parameters the launchers give the planner, the planning
//! time each plan asks for and what a refused start says to do, OpenArm v2's model, a depth
//! camera and the frames it renders of the robot and of boxes, a table across the left arm's
//! motion and the node with the arm under it once the camera has seen it, the node over the
//! generated harness with that camera linked or vacant, the plans and checks of the left arm,
//! and the entries that change the planning scene's objects.
//!
//! Each integration test is its own crate, so items unused by one suite are expected;
//! the allow keeps clippy's -D warnings gate meaningful for the rest.
#![allow(dead_code)]

mod parameters;

use std::ops::RangeInclusive;
use std::sync::LazyLock;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chain_kinematics::nalgebra::{
    Isometry3, Matrix3, Point3, Rotation3, Translation3, UnitQuaternion, Vector3,
};
use collision_geometry::chain::RiderBody;
use collision_geometry::filter_mesh::FilterMesh;
use control_core::fault::Fault;
use control_core::geometry::pose_arrays;
use motion_planner::history::ArmJoints;
use motion_planner::request::{Named, Planner, Refiner};
use motion_planner::robot::{RobotModel, model};
use peppygen::Parameters;
use peppygen::consumed_services::geometry::get_depth_to_color_extrinsics;
use peppygen::consumed_services::identity::get_description::ResponseDataMeshesItem;
use peppygen::consumed_topics::camera::depth_stream::{Message as DepthFrame, MessageHeader};
use peppygen::exposed_actions::motion_planning::plan_joint_path::{
    GoalArmsItem, GoalGoalJointConstraintsItem,
};
use peppygen::exposed_services::motion_planning::apply_collision_objects::ApplyCollisionObjectsObjectsItem;
use peppygen::fixtures::emitted_topics::motion_planning::occupancy_map::Message;
use peppygen::fixtures::exposed_actions::motion_planning::plan_joint_path::{
    Failure, GoalRequestData, ResultData, ResultOutcome, send_goal,
};
use peppygen::fixtures::exposed_services::motion_planning::check_joint_path;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::identity::get_description;
use peppygen::mock::deps::{camera, geometry, identity, limb_state, transforms};
use robot_description::{ArmId, PerArm};

/// Bounds every wait on the node, past the longest a plan takes. Generous: the
/// assertions are about the answers, never about how fast they come.
pub const TIMEOUT: Duration = Duration::from_secs(60);

/// The rendered image's pixels across and down, and its focal length in pixels. The mesh
/// filter samples its drawing at each pixel's center, half a pixel past the pixel's index
/// along each axis, as MoveIt's renderer does, and this renderer casts each pixel's ray
/// through its index: the two rays lie up to 0.71 px apart, 11.8 mm per meter of depth,
/// 18 mm at 1.53 m, the farthest point of the robot a test's camera sees. The robot drawn
/// at the launcher's padding still covers each pixel that sees it: in the frames the tests
/// render of the robot where it stands, the filter labels none of its points a hit, and
/// labels the ones that lie behind the padded drawing by more than shadow_threshold_m its
/// shadow.
pub const WIDTH: u32 = 96;
pub const HEIGHT: u32 = 72;
pub const FOCAL_PX: f64 = 60.0;
/// Meters per count of a rendered depth frame.
pub const DEPTH_UNIT: f32 = 0.001;
/// The depths a ray is sampled over, and the step between samples (m).
const NEAREST_M: f64 = 0.2;
const FARTHEST_M: f64 = 1.8;
const STEP_M: f64 = 0.004;

pub use parameters::parameters;

/// The planning time a test's plan asks for (s), unless the test names its own.
pub const PLANNING_TIME_S: f64 = 20.0;

/// What a refused start in contact within the robot's own body says to do.
pub const OWN_BODY_WAY_OUT: &str =
    "; move the arms to the home posture with move_to_home and plan from there";
/// What a refused start in contact with, or inside the clearance of, the map or an object
/// says to do.
pub const CLEAR_OR_ALLOW_WAY_OUT: &str = "; move the arms clear first, or if either body is a \
    scene object, allow the pair with set_allowed_collision";
pub const INSIDE_MAP_CLEARANCE: &str =
    " m from the map, nearer than the plan's clearance, 0.0210 m";

/// OpenArm v2's model, its grippers open, as the node fits it.
pub static OPENARM_V2: LazyLock<RobotModel<ARM_DOF, DUAL_DOF, ARMS>> =
    LazyLock::new(|| bundled_model("openarm_v2"));

/// The joints of each arm of OpenArm v2, the robot most suites run, and of both.
pub const ARM_DOF: usize = 7;
pub const ARMS: usize = 2;
pub const DUAL_DOF: usize = ARMS * ARM_DOF;
/// OpenArm v2's arms, in the order of its description: the left, then the right.
pub const LEFT: ArmId = ArmId::new(0);
pub const RIGHT: ArmId = ArmId::new(1);
pub const BOTH: [ArmId; ARMS] = [LEFT, RIGHT];

/// The planner's model of the description robot_description bundles as `id`, its meshes
/// written to a directory for the build.
pub fn bundled_model<const N: usize, const D: usize, const K: usize>(
    id: &str,
) -> RobotModel<N, D, K> {
    let bundled = robot_description::model(id).expect("robot_description bundles it");
    let meshes = tempfile::tempdir().expect("a temporary directory");
    bundled
        .write_meshes_to(meshes.path())
        .expect("the meshes write");
    model(
        &bundled.description(),
        meshes.path().to_str().expect("the directory is UTF-8"),
    )
    .unwrap_or_else(|error| panic!("{id}: {error}"))
}

/// The posture `name` of OpenArm v2's arm `arm`, as its description gives it.
pub fn posture(arm: ArmId, name: &str) -> [f64; ARM_DOF] {
    posture_of("openarm_v2", arm, name)
}

/// The posture `name` of the arm `arm` of the seven-joint model `id`, as its description
/// gives it.
pub fn posture_of(id: &str, arm: ArmId, name: &str) -> [f64; ARM_DOF] {
    let description = robot_description::model(id)
        .expect("robot_description bundles the model")
        .description();
    let group = &description.arms()[arm.place()].name;
    description
        .state(group, name)
        .unwrap_or_else(|e| panic!("{group} has the posture {name}: {e}"))
        .try_into()
        .expect("a posture of a seven-joint arm")
}

/// A camera at `eye` whose optical axis looks at `target`, image right across the
/// optical axis and the robot's +z, so image down points down where it can.
pub fn looking_at(eye: Vector3<f64>, target: Vector3<f64>) -> Isometry3<f64> {
    let forward = (target - eye).normalize();
    let across = if forward.cross(&Vector3::z()).norm() > 1e-6 {
        forward.cross(&Vector3::z()).normalize()
    } else {
        Vector3::y()
    };
    let down = forward.cross(&across);
    let axes = Matrix3::from_columns(&[across, down, forward]);
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(axes));
    Isometry3::from_parts(Translation3::from(eye), rotation)
}

/// A camera 0.8 m in front of the robot at shoulder height, facing it.
pub fn facing_the_robot() -> Isometry3<f64> {
    looking_at(Vector3::new(0.8, 0.0, 0.6), Vector3::new(0.0, 0.0, 0.6))
}

/// A box of the robot frame: its lowest and its highest corner.
pub type Solid = ([f64; 3], [f64; 3]);

/// What the ray of a rendered pixel meets first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// The collision mesh of an arm's link, a finger's among them, by the link's name.
    Link(&'static str),
    /// A collision mesh of the robot's body.
    Body,
    /// One of the render's boxes.
    Box,
}

/// A collision mesh of the robot as the renderer sees it: the part of the robot it is,
/// its vertices placed in the robot frame, its triangles, and the center and the radius
/// of a sphere that holds it.
struct Surface {
    seen: Seen,
    vertices: Vec<Point3<f64>>,
    triangles: &'static [[u32; 3]],
    center: Point3<f64>,
    radius: f64,
}

impl Surface {
    /// `mesh` of the part `seen`, in its own frame, placed at `pose` in the robot frame.
    fn placed(seen: Seen, mesh: &'static FilterMesh, pose: &Isometry3<f64>) -> Self {
        let vertices: Vec<Point3<f64>> = mesh.vertices().iter().map(|v| pose * v).collect();
        let mean = vertices.iter().map(|v| v.coords).sum::<Vector3<f64>>() / vertices.len() as f64;
        let center = Point3::from(mean);
        let radius = vertices
            .iter()
            .map(|v| (v - center).norm())
            .fold(0.0, f64::max);
        Self {
            seen,
            vertices,
            triangles: mesh.triangles(),
            center,
            radius,
        }
    }

    /// How far within `range` along the unit vector `direction` from `origin` the ray first
    /// meets a triangle of the surface; none for a ray that passes the surface's sphere.
    fn first_hit(
        &self,
        origin: &Point3<f64>,
        direction: &Vector3<f64>,
        range: &RangeInclusive<f64>,
    ) -> Option<f64> {
        let to_center = self.center - origin;
        let off_the_ray = to_center - direction * to_center.dot(direction);
        if off_the_ray.norm() > self.radius {
            return None;
        }
        self.triangles
            .iter()
            .filter_map(|triangle| {
                let [a, b, c] = triangle.map(|i| self.vertices[i as usize]);
                ray_meets_triangle(origin, direction, [a, b, c])
            })
            .filter(|t| range.contains(t))
            .min_by(f64::total_cmp)
    }
}

/// How far along `direction` from `origin` the ray meets the triangle `[a, b, c]`, by the
/// Moller-Trumbore test; none for a ray parallel to its plane or one that misses it.
fn ray_meets_triangle(
    origin: &Point3<f64>,
    direction: &Vector3<f64>,
    [a, b, c]: [Point3<f64>; 3],
) -> Option<f64> {
    let (ab, ac) = (b - a, c - a);
    let p = direction.cross(&ac);
    let det = ab.dot(&p);
    if det.abs() < PARALLEL_DET {
        return None;
    }
    let from_a = origin - a;
    let u = from_a.dot(&p) / det;
    let q = from_a.cross(&ab);
    let v = direction.dot(&q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0).then(|| ac.dot(&q) / det)
}

/// The determinant under which a ray runs parallel to a triangle's plane.
const PARALLEL_DET: f64 = 1e-12;

/// The collision meshes of OpenArm v2 as the mesh filter draws them, unpadded, its arms at
/// `arms` with their fingers open, and its body.
fn robot_surfaces(arms: &ArmJoints<ARM_DOF, ARMS>) -> Vec<Surface> {
    let arm_surfaces = BOTH.into_iter().flat_map(|side| {
        let arm = &OPENARM_V2.arms[side].geometry;
        let posed = arm.chain().at(&arms[side]);
        let placed = arm.place_at(&posed);
        let links = placed.links().flat_map(|(link, pose)| {
            link.pieces()
                .iter()
                .map(|piece| Surface::placed(Seen::Link(link.name()), piece.filter_mesh(), pose))
        });
        let fingers = OPENARM_V2
            .own
            .fingers(side, arm)
            .expect("the arm's fingers")
            .into_iter()
            .flat_map(|finger| {
                let pose = posed.link_pose_root(finger.segment) * finger.offset;
                let RiderBody::Part(part) = finger.body else {
                    panic!("a finger is a part of the robot");
                };
                part.filter_meshes()
                    .iter()
                    .map(move |mesh| Surface::placed(Seen::Link(finger.name), mesh, &pose))
            });
        links.chain(fingers).collect::<Vec<_>>()
    });
    let body = OPENARM_V2
        .body
        .filter_meshes()
        .map(|(mesh, frame)| Surface::placed(Seen::Body, mesh, &frame));
    arm_surfaces.chain(body).collect()
}

/// The points of `render_seen`.
pub fn render(
    camera: &Isometry3<f64>,
    arms: Option<&ArmJoints<ARM_DOF, ARMS>>,
    boxes: &[Solid],
) -> Vec<Option<[f64; 3]>> {
    render_seen(camera, arms, boxes)
        .into_iter()
        .map(|pixel| pixel.map(|(point, _)| point))
        .collect()
}

/// What a depth camera at `camera` sees, pixel by pixel in rows: along each pixel's ray,
/// the point in its optical frame where the ray first meets the robot's collision meshes,
/// its arms at `arms` with their fingers open and its body, when given, or the first
/// sample inside one of `boxes`, whichever is nearer, and what it meets there. The
/// renderer places the robot from its meshes itself.
pub fn render_seen(
    camera: &Isometry3<f64>,
    arms: Option<&ArmJoints<ARM_DOF, ARMS>>,
    boxes: &[Solid],
) -> Vec<Option<([f64; 3], Seen)>> {
    let surfaces = arms.map(robot_surfaces).unwrap_or_default();
    let origin = Point3::from(camera.translation.vector);
    let in_a_box = |point: &Point3<f64>| {
        boxes
            .iter()
            .any(|(low, high)| (0..3).all(|i| low[i] <= point[i] && point[i] <= high[i]))
    };
    let samples = ((FARTHEST_M - NEAREST_M) / STEP_M) as usize;
    (0..HEIGHT)
        .flat_map(|v| (0..WIDTH).map(move |u| (u, v)))
        .map(|(u, v)| {
            let x = (f64::from(u) - f64::from(WIDTH) / 2.0) / FOCAL_PX;
            let y = (f64::from(v) - f64::from(HEIGHT) / 2.0) / FOCAL_PX;
            let ray = Vector3::new(x, y, 1.0).normalize();
            let direction = camera.rotation * ray;
            let on_the_robot = surfaces.iter().filter_map(|surface| {
                surface
                    .first_hit(&origin, &direction, &(NEAREST_M..=FARTHEST_M))
                    .map(|along| (along, surface.seen))
            });
            let in_a_box_at = (0..=samples)
                .map(|k| NEAREST_M + STEP_M * k as f64)
                .find(|along| in_a_box(&(camera * Point3::from(ray * *along))))
                .map(|along| (along, Seen::Box));
            on_the_robot
                .chain(in_a_box_at)
                .min_by(|(a, _), (b, _)| a.total_cmp(b))
                .map(|(along, seen)| {
                    let point = ray * along;
                    ([point.x, point.y, point.z], seen)
                })
        })
        .collect()
}

/// The z16 depth frame of a render: each pixel's depth in counts of `DEPTH_UNIT`, 0
/// where it sees nothing.
pub fn depth_frame(render: &[Option<[f64; 3]>]) -> Vec<u8> {
    render
        .iter()
        .map(|p| p.map_or(0, |[_, _, z]| (z / f64::from(DEPTH_UNIT)).round() as u16))
        .flat_map(u16::to_le_bytes)
        .collect()
}

/// A frame of valid returns beyond the map's range, clearing the rays through it.
pub fn beyond_range() -> Vec<Option<[f64; 3]>> {
    assert!(FARTHEST_M > parameters().max_range_m);
    vec![Some([0.0, 0.0, FARTHEST_M]); (WIDTH * HEIGHT) as usize]
}

/// The instant `ms` milliseconds into the tests' time line.
pub fn at_ms(ms: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_000) + Duration::from_millis(ms)
}

/// Both arms where `left` and `right` put them.
pub fn arms(left: [f64; ARM_DOF], right: [f64; ARM_DOF]) -> ArmJoints<ARM_DOF, ARMS> {
    PerArm::new([left, right])
}

/// Each arm's Ready posture: elbows bent, hands forward.
pub fn left_ready() -> [f64; ARM_DOF] {
    posture(LEFT, robot_description::states::READY)
}
pub fn right_ready() -> [f64; ARM_DOF] {
    posture(RIGHT, robot_description::states::READY)
}

/// The left arm at Ready with its elbow at `angle`.
pub fn left_elbow(angle: f64) -> [f64; ARM_DOF] {
    let mut q = left_ready();
    q[3] = angle;
    q
}

/// The left arm with its hand under the table of `table_across`, the elbow open, and
/// over it, the elbow bent.
pub fn under_the_table() -> [f64; ARM_DOF] {
    left_elbow(0.6)
}
pub fn over_the_table() -> [f64; ARM_DOF] {
    left_elbow(2.0)
}

/// The configuration `t` of the way along the straight joint motion from `from` to
/// `to`.
pub fn along(from: &[f64; ARM_DOF], to: &[f64; ARM_DOF], t: f64) -> [f64; ARM_DOF] {
    std::array::from_fn(|i| from[i] + (to[i] - from[i]) * t)
}

/// A table 20 cm square and 5 cm thick across the straight joint motion of the left arm
/// from `under` to `over`, along which the grasp point rises at least 15 cm: its top
/// lies where the grasp point crosses two fifths of the way up, found by bisection. The
/// table, and the share of the motion at which the grasp point crosses its top.
pub fn table_across(under: &[f64; ARM_DOF], over: &[f64; ARM_DOF]) -> (Solid, f64) {
    let left = OPENARM_V2.arms[LEFT].geometry.chain();
    let hand = |q: &[f64; ARM_DOF]| left.root_ee_pose(q).translation.vector;
    let (low, high) = (hand(under).z, hand(over).z);
    assert!(high - low > 0.15, "the hand rises from {low} to {high}");
    let height = low + (high - low) * 0.4;
    let (mut crossing_t, mut past_t) = (0.0, 1.0);
    while past_t - crossing_t > 1e-6 {
        let t = (crossing_t + past_t) / 2.0;
        if hand(&along(under, over, t)).z < height {
            crossing_t = t;
        } else {
            past_t = t;
        }
    }
    let crossing = hand(&along(under, over, crossing_t));
    let table = (
        [crossing.x - 0.1, crossing.y - 0.1, height - 0.05],
        [crossing.x + 0.1, crossing.y + 0.1, height],
    );
    (table, crossing_t)
}

/// The node with the left arm under `table_across`'s table, which the camera has seen, and
/// the share of the motion from under the table to over it where the hand crosses its top.
pub async fn under_a_seen_table() -> peppygen::Result<(Harness, Mocks, f64)> {
    let (table, crossing_t) = table_across(&under_the_table(), &over_the_table());
    let ([x0, y0, _], [x1, y1, top]) = table;
    let (x, y) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let camera = looking_at(Vector3::new(x + 0.5, y, top + 0.7), Vector3::new(x, y, top));
    let (harness, mocks) = start_with_camera(&camera).await?;
    publish_arms(&mocks, at_ms(0), &arms(under_the_table(), right_ready())).await?;
    take_frame(
        &harness,
        &mocks,
        at_ms(0),
        &render(&camera, None, &[table]),
        under_the_table(),
    )
    .await?;
    Ok((harness, mocks, crossing_t))
}

/// The node over the harness with the four camera slots vacant, once the arms' joint
/// positions at `arms` have arrived: a check of the left arm standing still stops being
/// refused, and answers with no map stamp.
pub async fn start_without_camera(
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<(Harness, Mocks)> {
    start_without_camera_with(parameters(), arms).await
}

/// `start_without_camera` with the node's parameters `params`.
pub async fn start_without_camera_with(
    params: Parameters,
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<(Harness, Mocks)> {
    start_vacant(
        Config {
            parameters: Some(params),
            ..vacant_camera_rig()
        },
        arms,
    )
    .await
}

/// `start_without_camera` with only the camera and geometry slots vacant, as on a robot
/// without a camera rig whose initializer publishes the robot's tree.
pub async fn start_without_the_rig(
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<(Harness, Mocks)> {
    start_vacant(vacant_camera(), arms).await
}

/// The harness's configuration with the camera and geometry slots vacant, and transforms
/// bound.
pub fn vacant_camera() -> Config {
    Config {
        camera_vacant: true,
        geometry_vacant: true,
        ..camera_rig(parameters())
    }
}

/// The harness's configuration with the node's parameters `params` and every slot of the
/// depth camera bound, its transforms slot to one publisher of the robot's tree.
pub fn camera_rig(params: Parameters) -> Config {
    Config {
        parameters: Some(params),
        transforms_instances: 1,
        ..Config::default()
    }
}

/// The harness's configuration with every slot of the depth camera vacant: camera,
/// geometry and transforms.
pub fn vacant_camera_rig() -> Config {
    Config {
        transforms_instances: 0,
        ..vacant_camera()
    }
}

/// The node over the harness as `config` binds it, its robot's identity answering that
/// it is an OpenArm v2.
pub async fn start(config: Config) -> peppygen::Result<(Harness, Mocks)> {
    let (harness, mocks, _) = start_identified_as(config, "openarm_v2").await?;
    Ok((harness, mocks))
}

/// The node over the harness as `config` binds it, its robot's identity answering the
/// node's first asks that it is `model`, described as robot_description bundles it, and
/// the fault that ends the node.
pub async fn start_identified_as(
    config: Config,
    model: &str,
) -> peppygen::Result<(Harness, Mocks, Fault)> {
    let bundled = robot_description::model(model).expect("robot_description bundles it");
    start_described(
        config,
        model,
        get_description::ResponseData::new(
            bundled.urdf().to_string(),
            bundled.srdf().to_string(),
            bundled
                .meshes()
                .iter()
                .map(|(name, data)| ResponseDataMeshesItem {
                    name: name.to_string(),
                    data: data.to_vec(),
                })
                .collect(),
            bundled.digest().to_string(),
        ),
    )
    .await
}

/// The node over the harness as `config` binds it, its robot's identity answering the
/// node's first asks that it is `model`, described by `description`, and the fault that
/// ends the node.
pub async fn start_described(
    config: Config,
    model: &str,
    description: get_description::ResponseData,
) -> peppygen::Result<(Harness, Mocks, Fault)> {
    let fault = Fault::default();
    let raised = fault.clone();
    let (harness, mocks) = Harness::start_with(config, move |params, runner| {
        motion_planner::node::setup(params, runner, raised)
    })
    .await?;
    let responder = mocks
        .deps
        .identity
        .get_identity
        .next_request(TIMEOUT)
        .await?;
    responder
        .respond(identity::get_identity::ResponseData::new(
            "alpha".to_string(),
            model.to_string(),
            "harness".to_string(),
        ))
        .await?;
    mocks
        .deps
        .identity
        .get_description
        .next_request(TIMEOUT)
        .await?
        .respond(description)
        .await?;
    Ok((harness, mocks, fault))
}

/// The node over the harness as `config` binds it, with no camera to read, once the arms'
/// joint positions at `arms` have arrived: a check of the left arm standing still stops
/// being refused, and answers with no map stamp.
async fn start_vacant(
    config: Config,
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<(Harness, Mocks)> {
    let (harness, mocks) = start(config).await?;
    publish_arms(&mocks, at_ms(0), arms).await?;
    let answer = wait_for_the_arms(&harness, arms[LEFT]).await;
    assert_eq!(answer.map_stamp, None, "{answer:?}");
    Ok((harness, mocks))
}

/// The answer of a check of the left arm standing still at `left`, once it stops being
/// refused: once the arms' joint positions have arrived, on a node that reads no camera.
pub async fn wait_for_the_arms(
    harness: &Harness,
    left: [f64; ARM_DOF],
) -> check_joint_path::Response {
    let still = left_path(None, &[left]);
    for _ in 0..TIMEOUT.as_secs() {
        match check(harness, &still).await {
            Ok(answer) => return answer,
            Err(failure) => assert_eq!(
                failure.kind,
                check_joint_path::FailureKind::PreconditionFailed,
                "{failure}"
            ),
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    panic!("the arms' joint positions never arrived");
}

/// The next message of occupancy_map that `wanted` holds of. The timeout only bounds a
/// test that fails.
pub async fn next_map_where(harness: &mut Harness, wanted: impl Fn(&Message) -> bool) -> Message {
    let subscription = &mut harness.emitted.motion_planning_occupancy_map;
    tokio::time::timeout(TIMEOUT, async {
        loop {
            let message = subscription
                .next()
                .await
                .expect("a message of occupancy_map")
                .expect("the harness's session is open");
            if wanted(&message) {
                return message;
            }
        }
    })
    .await
    .expect("the message within the timeout")
}

/// The refusal of a check of the left arm standing still, once its message holds `text`.
pub async fn refused_naming(harness: &Harness, text: &str) -> check_joint_path::Failure {
    let still = left_path(None, &[left_ready()]);
    for _ in 0..TIMEOUT.as_secs() {
        match check(harness, &still).await {
            Err(failure) if failure.message.contains(text) => return failure,
            Err(failure) => assert_eq!(
                failure.kind,
                check_joint_path::FailureKind::PreconditionFailed,
                "{failure}"
            ),
            Ok(answer) => panic!("the map takes no frame: {answer:?}"),
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    panic!("no refusal names {text:?}");
}

/// The alignment the camera's frames and geometry carry unless a test names another.
pub const ALIGNED: &str = "depth_to_color";

/// The node over the harness, with the depth camera at `camera` linked: the camera's
/// description, its frames `ALIGNED`, is scripted, the robot's tree holds the camera's
/// frame fixed at `camera` in the robot frame, and the node subscribes to its depth frames.
pub async fn start_with_camera(camera: &Isometry3<f64>) -> peppygen::Result<(Harness, Mocks)> {
    start_with_camera_reporting(camera, RENDERED_DEPTHS_M).await
}

/// `start_with_camera`, its depth stream reporting the depths from the first of `depths` to
/// the second (m).
pub async fn start_with_camera_reporting(
    camera: &Isometry3<f64>,
    depths: [f64; 2],
) -> peppygen::Result<(Harness, Mocks)> {
    let (harness, mocks) = start(camera_rig(parameters())).await?;
    describe_camera_reporting(&mocks, depths)?;
    fix_the_camera(&mocks, camera).await?;
    let stream = mocks
        .deps
        .camera
        .as_ref()
        .expect("the camera slot is linked");
    assert!(
        stream.depth_stream.wait_for_subscriber(TIMEOUT).await?,
        "the node subscribes to the depth frames"
    );
    assert!(
        mocks
            .deps
            .limb_state
            .limb_states
            .wait_for_subscriber(TIMEOUT)
            .await?,
        "the node subscribes to limb_states"
    );
    Ok((harness, mocks))
}

/// The robot frame of OpenArm v2: the root link of its URDF.
pub fn robot_frame() -> String {
    OPENARM_V2.frame.to_string()
}

/// The depth camera's color optical frame in OpenArm v2's tree, which its pictures name.
pub const CAMERA_FRAME: &str = "chest_optical_frame";

/// The depths (m) the rendered frames' depth stream reports, the least and the most: those
/// the renderer samples.
pub const RENDERED_DEPTHS_M: [f64; 2] = [NEAREST_M, FARTHEST_M];

/// The orientation [x, y, z, w] that turns nothing.
const UNTURNED: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Scripts one description of the depth camera, its geometry describing `align_mode`: the
/// answer to each call the node makes once to describe it.
pub fn describe_camera(mocks: &Mocks, align_mode: &str) -> peppygen::Result<()> {
    describe_camera_with_depth_turned(mocks, align_mode, UNTURNED)
}

/// `describe_camera`, its geometry placing the depth optical frame at the color one's origin,
/// turned by `orientation`, [x, y, z, w].
pub fn describe_camera_with_depth_turned(
    mocks: &Mocks,
    align_mode: &str,
    orientation: [f64; 4],
) -> peppygen::Result<()> {
    describe_camera_as(mocks, align_mode, orientation, RENDERED_DEPTHS_M)
}

/// `describe_camera` of `ALIGNED` frames, its depth stream reporting the depths from the
/// first of `depths` to the second (m).
pub fn describe_camera_reporting(mocks: &Mocks, depths: [f64; 2]) -> peppygen::Result<()> {
    describe_camera_as(mocks, ALIGNED, UNTURNED, depths)
}

/// `describe_camera_with_depth_turned`, its depth stream reporting the depths from
/// `min_depth_m` to `max_depth_m`.
fn describe_camera_as(
    mocks: &Mocks,
    align_mode: &str,
    orientation: [f64; 4],
    [min_depth_m, max_depth_m]: [f64; 2],
) -> peppygen::Result<()> {
    let lens = mocks
        .deps
        .geometry
        .as_ref()
        .expect("the geometry slot is linked");
    lens.get_depth_intrinsics
        .enqueue_response(geometry::get_depth_intrinsics::ResponseData {
            width: WIDTH,
            height: HEIGHT,
            fx: FOCAL_PX,
            fy: FOCAL_PX,
            cx: f64::from(WIDTH) / 2.0,
            cy: f64::from(HEIGHT) / 2.0,
            distortion_model: "none".to_string(),
            distortion: Vec::new(),
            depth_model: "z".to_string(),
            min_depth_m,
            max_depth_m,
            align_mode: align_mode.to_string(),
        })?;
    lens.get_depth_to_color_extrinsics.enqueue_response(
        geometry::get_depth_to_color_extrinsics::ResponseData {
            align_mode: align_mode.to_string(),
            depth_to_color: get_depth_to_color_extrinsics::ResponseDataDepthToColor {
                frame: CAMERA_FRAME.to_string(),
                position: [0.0; 3],
                orientation,
            },
        },
    )?;
    mocks
        .deps
        .camera
        .as_ref()
        .expect("the camera slot is linked")
        .depth_stream_info
        .enqueue_response(camera::depth_stream_info::ResponseData {
            width: WIDTH,
            height: HEIGHT,
            frames_per_second: 30,
            encoding: "z16".to_string(),
            depth_unit: DEPTH_UNIT,
        })
}

/// The publisher of the robot's tree that the harness binds first.
pub fn tree_publisher(mocks: &Mocks) -> &transforms::Mock {
    mocks
        .deps
        .transforms
        .first()
        .expect("the transforms slot is bound")
}

/// The rotation of `orientation`, a unit quaternion [x, y, z, w] of an answer, as frame_tree
/// parses and converts it.
pub fn rotation_of(orientation: [f64; 4]) -> UnitQuaternion<f64> {
    frame_tree::UnitQuaternion::parse(orientation)
        .expect("an answer's orientation is a unit quaternion")
        .into()
}

/// Publishes the frame `child` fixed at `pose` in `frame`, on static_transforms.
pub async fn fix_frame(
    mocks: &Mocks,
    frame: &str,
    child: &str,
    pose: &Isometry3<f64>,
) -> peppygen::Result<()> {
    let (position, orientation) = pose_arrays(pose);
    tree_publisher(mocks)
        .static_transforms
        .publish(&transforms::static_transforms::Message {
            transforms: vec![
                peppygen::consumed_topics::transforms::static_transforms::MessageTransformsItem {
                    frame: frame.to_string(),
                    child_frame: child.to_string(),
                    position,
                    orientation,
                },
            ],
        })
        .await
}

/// Publishes the camera's frame fixed at `camera` in the robot frame, on static_transforms.
pub async fn fix_the_camera(mocks: &Mocks, camera: &Isometry3<f64>) -> peppygen::Result<()> {
    fix_frame(mocks, &robot_frame(), CAMERA_FRAME, camera).await
}

/// Publishes the frame `child` at `pose` in `frame` measured at `at`, on transforms, as a
/// publisher of the tree that moves it does.
pub async fn move_frame(
    mocks: &Mocks,
    at: SystemTime,
    frame: &str,
    child: &str,
    pose: &Isometry3<f64>,
) -> peppygen::Result<()> {
    let (position, orientation) = pose_arrays(pose);
    tree_publisher(mocks)
        .transforms
        .publish(&transforms::transforms::Message {
            timestamp: at,
            transforms: vec![
                peppygen::consumed_topics::transforms::transforms::MessageTransformsItem {
                    frame: frame.to_string(),
                    child_frame: child.to_string(),
                    position,
                    orientation,
                },
            ],
            start_timestamp: UNIX_EPOCH + Duration::from_secs(1),
        })
        .await
}

/// Publishes the camera's frame at `camera` in the robot frame measured at `at`, on
/// transforms, as a publisher of the tree that carries the camera on a moving joint does.
pub async fn move_the_camera(
    mocks: &Mocks,
    at: SystemTime,
    camera: &Isometry3<f64>,
) -> peppygen::Result<()> {
    move_frame(mocks, at, &robot_frame(), CAMERA_FRAME, camera).await
}

/// Publishes the arms at `arms` measured at `at`, both grippers open.
pub async fn publish_arms(
    mocks: &Mocks,
    at: SystemTime,
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<()> {
    publish_arms_with_grippers_at(mocks, at, arms, 1.0).await
}

/// Publishes the arms at `arms` measured at `at`, both grippers at `opening`.
pub async fn publish_arms_with_grippers_at(
    mocks: &Mocks,
    at: SystemTime,
    arms: &ArmJoints<ARM_DOF, ARMS>,
    opening: f64,
) -> peppygen::Result<()> {
    let rest = |arm: ArmId| arms[arm].to_vec();
    mocks
        .deps
        .limb_state
        .limb_states
        .publish(&limb_state::limb_states::Message {
            timestamp: at,
            arm_names: BOTH.map(|arm| OPENARM_V2.arms[arm].name.clone()).to_vec(),
            joints_per_arm: vec![ARM_DOF as u32; ARMS],
            joint_positions: [rest(LEFT), rest(RIGHT)].concat(),
            frame: robot_frame(),
            grasp_points: BOTH
                .map(|arm| {
                    let (position, orientation) = pose_arrays(
                        &OPENARM_V2.arms[arm]
                            .geometry
                            .chain()
                            .root_ee_pose(&arms[arm]),
                    );
                    peppygen::consumed_topics::limb_state::limb_states::MessageGraspPointsItem {
                        position,
                        orientation,
                    }
                })
                .to_vec(),
            gripper_names: BOTH
                .map(|arm| OPENARM_V2.arms[arm].gripper_name.clone())
                .to_vec(),
            gripper_openings: vec![opening; ARMS],
        })
        .await
}

/// Publishes the depth frame of `render` taken at `at`, its header carrying
/// `align_mode`.
pub async fn publish_frame(
    mocks: &Mocks,
    at: SystemTime,
    render: &[Option<[f64; 3]>],
    align_mode: &str,
) -> peppygen::Result<()> {
    mocks
        .deps
        .camera
        .as_ref()
        .expect("the camera slot is linked")
        .depth_stream
        .publish(&DepthFrame {
            header: MessageHeader {
                timestamp: at,
                frame: CAMERA_FRAME.to_string(),
                capture_index: 0,
                align_mode: align_mode.to_string(),
            },
            encoding: "z16".to_string(),
            width: WIDTH,
            height: HEIGHT,
            data: depth_frame(render),
        })
        .await
}

/// A plan of the left arm from where it stands to every joint within 0.01 of `q`.
pub fn plan_to(q: &[f64; ARM_DOF]) -> GoalRequestData {
    plan_from(None, q)
}

/// A plan of the left arm from `start`, or from where it stands for none, to every joint
/// within 0.01 of `q`.
pub fn plan_from(start: Option<&[f64]>, q: &[f64; ARM_DOF]) -> GoalRequestData {
    GoalRequestData {
        arms: vec![GoalArmsItem {
            arm_name: "left_arm".to_string(),
            start_joint_positions: start.map(<[f64]>::to_vec),
        }],
        goal_joint_constraints: OPENARM_V2.arms[LEFT]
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
        allowed_planning_time_s: PLANNING_TIME_S,
        link_clearances: None,
    }
}

/// How a plan ends without a path.
#[derive(Debug)]
pub enum Ended {
    /// The node refused the goal: it took nothing.
    Refused(Failure),
    /// The node took the goal and failed it.
    Failed(Failure),
}

/// How a plan ends: its result, or the failure it was refused or failed with.
pub async fn plan(harness: &Harness, goal: &GoalRequestData) -> Result<ResultData, Ended> {
    let handle = send_goal(harness, goal, peppygen::DEFAULT_FEEDBACK_BOUND, TIMEOUT)
        .await
        .expect("the goal is sent");
    if let Some(refusal) = handle.refusal {
        return Err(Ended::Refused(refusal));
    }
    match handle
        .get_result(TIMEOUT)
        .await
        .expect("the result arrives")
        .outcome
    {
        ResultOutcome::Completed(data) => Ok(data),
        ResultOutcome::Failed(failure) => Err(Ended::Failed(failure)),
        other => panic!("the plan ends {other:?}"),
    }
}

/// The waypoints of a plan's arm, as a check takes them.
pub fn planned_waypoints(result: &ResultData) -> Vec<[f64; ARM_DOF]> {
    result.arms[0]
        .waypoints
        .iter()
        .map(|w| {
            w.joint_positions
                .as_slice()
                .try_into()
                .expect("a position for each joint")
        })
        .collect()
}

/// The check of the left arm's path from `start`, or from where it stands for none, through
/// `waypoints`.
pub fn left_path(
    start: Option<&[f64]>,
    waypoints: &[[f64; ARM_DOF]],
) -> check_joint_path::RequestData {
    use peppygen::exposed_services::motion_planning::check_joint_path::{
        CheckJointPathArmsItem, CheckJointPathArmsItemWaypointsItem,
    };
    check_joint_path::RequestData {
        link_clearances: None,
        arms: vec![CheckJointPathArmsItem {
            arm_name: "left_arm".to_string(),
            start_joint_positions: start.map(<[f64]>::to_vec),
            waypoints: waypoints
                .iter()
                .map(|q| CheckJointPathArmsItemWaypointsItem {
                    joint_positions: q.to_vec(),
                })
                .collect(),
        }],
    }
}

/// Checks `request`, refused or answered.
pub async fn check(
    harness: &Harness,
    request: &check_joint_path::RequestData,
) -> Result<check_joint_path::Response, check_joint_path::Failure> {
    check_joint_path::poll(harness, request, TIMEOUT)
        .await
        .map_err(|e| check_joint_path::Failure::of(&e).unwrap_or_else(|| panic!("{e}")))
}

/// Publishes the `ALIGNED` frame of `render` taken at `at` until the map has taken it
/// in: a check of the left arm from where it stands to `left` stops being refused and
/// answers the frame's stamp.
pub async fn take_frame(
    harness: &Harness,
    mocks: &Mocks,
    at: SystemTime,
    render: &[Option<[f64; 3]>],
    left: [f64; ARM_DOF],
) -> peppygen::Result<()> {
    take_frame_aligned(harness, mocks, at, render, left, ALIGNED).await
}

/// `take_frame` of a frame whose header carries `align_mode`.
pub async fn take_frame_aligned(
    harness: &Harness,
    mocks: &Mocks,
    at: SystemTime,
    render: &[Option<[f64; 3]>],
    left: [f64; ARM_DOF],
    align_mode: &str,
) -> peppygen::Result<()> {
    let probe = left_path(None, &[left]);
    for _ in 0..TIMEOUT.as_secs() {
        publish_frame(mocks, at, render, align_mode).await?;
        match check(harness, &probe).await {
            Ok(answer) if answer.map_stamp == Some(at) => return Ok(()),
            Ok(_) => {}
            Err(failure) => assert_eq!(
                failure.kind,
                check_joint_path::FailureKind::PreconditionFailed,
                "{failure}"
            ),
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    panic!("the map never took in the frame of {at:?}");
}

/// An entry of apply_collision_objects: `operation` on the object `id`, every other field
/// left out.
pub fn entry(operation: &str, id: &str) -> ApplyCollisionObjectsObjectsItem {
    ApplyCollisionObjectsObjectsItem {
        id: id.to_string(),
        operation: operation.to_string(),
        frame: None,
        timestamp: None,
        position: None,
        orientation: None,
        shapes: None,
    }
}

/// The removal of the object `id`.
pub fn remove(id: &str) -> ApplyCollisionObjectsObjectsItem {
    entry("remove", id)
}
