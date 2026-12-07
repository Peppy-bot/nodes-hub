//! The OpenArm's part of the workspace contract's answer, from the robot's
//! design alone: whether an arm reaches a point, and where the perception
//! camera stands, in the robot frame. Reach is `workspace_core`'s rule
//! ([`workspace_core::reach::reach`]) over the arms' closed-form inverse
//! kinematics, each arm seeded at its Ready posture; on a surface, an arm
//! reaches a point only in a pose clear of the block under the surface
//! ([`workspace_core::surface_block`]); the view is
//! `workspace_core`'s field-of-view and depth test of the perception camera,
//! placed where the design fixes it and seen through the pinhole model of the
//! colour stream and the depth model its camera gives, each parsed by
//! `camera_core`. The parsing of a request, the reach of the surfaces
//! measured last and the composition of each answer are
//! `workspace_core::design`'s, so this answer reads as every robot's and as a
//! simulation's; the refusals of the perception camera's geometry are this
//! module's own, around `camera_core`'s reasons.

use std::sync::{Mutex, MutexGuard};

use camera_core::geometry::depth_range_is_valid;
use camera_core::pinhole::{DepthModel, Pinhole, UnknownDepthModel};
use robot_description::chain_kinematics::Tree;
use robot_description::{ArmId, PerArm, RobotDescription};
use srs_model::nalgebra::{Isometry3, Matrix3, Rotation3, Translation3, UnitQuaternion, Vector3};
use srs_model::{Arm, ArmAnglePolicy, BaseFrame};
use workspace_core::design::{
    self, Positions, PositionsAnswer, PositionsReach, ReachMemo, SurfaceAnswer, SurfaceHeight,
    SurfaceReach, ViewCheck,
};
use workspace_core::reach::{self as rule, ArmSolver, Attempt, Solves, Unobstructed};
use workspace_core::surface_block::ArmBodies;
use workspace_core::{Camera, CameraFacts, Depth, Limits, REACH_TOLERANCE, Reach};

use arm_control_core::robot::{ARMS, Posture, arm_name};

/// Why the design gives the workspace no one perception camera it can place.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum PerceptionCameraError {
    #[error(transparent)]
    Several(#[from] workspace_core::PerceptionCameraError),

    #[error(
        "the perception camera {camera} moves with a joint of no arm, and the workspace places \
         it where the design fixes it: join its optical frame to the robot frame by fixed \
         joints in the robot's URDF"
    )]
    Moves { camera: &'static str },
}

/// Why the perception camera's view cannot be checked now, from what the
/// camera linked as perception_geometry answered.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum CameraGeometryError {
    #[error(
        "cannot read the colour intrinsics of the {camera} camera, the perception camera: {reason}"
    )]
    Colour {
        camera: &'static str,
        reason: String,
    },

    #[error(
        "cannot read the depth intrinsics of the {camera} camera, the perception camera: {reason}"
    )]
    Depth {
        camera: &'static str,
        reason: String,
    },

    #[error(
        "the camera linked as the {camera} camera, the perception camera, gives no depth: {reason}"
    )]
    NoDepth {
        camera: &'static str,
        reason: String,
    },
}

/// Why a depth stream's answer is not a depth stream camera_geometry:v1
/// describes.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum DepthFromWireError {
    #[error(transparent)]
    Model(#[from] UnknownDepthModel),

    #[error(
        "its depth range is not two finite depths, the nearest at least 0 and under the farthest"
    )]
    Range,
}

/// What a depth stream measures as camera_geometry:v1 gives it, parsed: a
/// depth model the contract names (`depth_model`), and the samples it reads,
/// finite, the nearest at least 0 and under the farthest.
pub fn depth_from_wire(
    depth_model: &str,
    nearest: f64,
    farthest: f64,
) -> Result<Depth, DepthFromWireError> {
    let model = DepthModel::parse(depth_model)?;
    if !depth_range_is_valid(nearest, farthest) {
        return Err(DepthFromWireError::Range);
    }
    Ok(Depth {
        model,
        range: [nearest, farthest],
    })
}

/// The robot's perception camera as its design fixes it: the one camera that
/// gives depth and that no arm carries, and where its optical frame stands in
/// the robot frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerceptionCamera {
    pub name: &'static str,
    position: [f64; 3],
    /// Row-major: the columns are the optical frame's axes.
    rotation: [f64; 9],
}

impl PerceptionCamera {
    /// The perception camera of `description`, if the design has one, where
    /// the fixed joints from the robot frame down to its optical frame place
    /// it. A perception camera that a joint of no arm moves is refused.
    fn of(description: &'static RobotDescription) -> Result<Option<Self>, PerceptionCameraError> {
        let cameras = description.cameras();
        let facts: Vec<CameraFacts<'static>> = cameras
            .iter()
            .map(|camera| CameraFacts {
                name: &camera.name,
                gives_depth: camera.depth_range.is_some(),
                carried_by_arm: description
                    .arm_carrying(&camera.parent_link)
                    .expect("a camera's parent link is a link of the URDF")
                    .is_some(),
            })
            .collect();
        let Some(name) = workspace_core::perception_camera(&facts)? else {
            return Ok(None);
        };
        let camera = cameras
            .iter()
            .find(|camera| camera.name == name)
            .expect("the perception camera is a camera of the design");
        let tree = Tree::from_robot(description.robot())
            .expect("a description holds its URDF to one tree");
        let pose = tree
            .fixed_path_to(tree.root(), &camera.frame())
            .ok_or(PerceptionCameraError::Moves { camera: name })?;
        let translation = pose.translation.vector;
        let rotation = pose.rotation.to_rotation_matrix();
        Ok(Some(Self {
            name,
            position: [translation.x, translation.y, translation.z],
            rotation: std::array::from_fn(|i| rotation[(i / 3, i % 3)]),
        }))
    }

    /// The camera at the design's pose, seen through the `pinhole` model of
    /// its colour stream and measuring `depth`.
    pub fn camera(&self, pinhole: Pinhole, depth: Depth) -> Camera {
        Camera {
            position: self.position,
            rotation: self.rotation,
            pinhole,
            depth: Some(depth),
        }
    }
}

/// The pose the grasp point takes at `target`, turned as `rotation` (row-major),
/// in the robot frame. The tool frame each arm model mounts at its arm's grasp
/// link is the grasp frame of `workspace_core`: +Z the approach out of the
/// gripper, +Y the jaw closing axis.
fn grasp_pose(target: [f64; 3], rotation: [f64; 9]) -> Isometry3<f64> {
    let rotation = Rotation3::from_matrix_unchecked(Matrix3::from_row_slice(&rotation));
    Isometry3::from_parts(
        Translation3::new(target[0], target[1], target[2]),
        UnitQuaternion::from_rotation_matrix(&rotation),
    )
}

/// The robot's workspace from its design: its arms, the Ready posture each
/// solves from, the bodies a surface holds them clear of, its perception camera
/// if it has one, and the reach of the surfaces measured last.
pub struct Workspace {
    arms: PerArm<Arm, ARMS>,
    /// Where each arm's base stands, the frame its root-frame reads take.
    bases: PerArm<BaseFrame, ARMS>,
    ready: Posture,
    bodies: Mutex<ArmBodies>,
    perception_camera: Option<PerceptionCamera>,
    reach_memo: Mutex<ReachMemo>,
}

impl Workspace {
    /// The workspace of the robot whose arms are `arms`, each built from its
    /// arm of `description` with its base at its frame of `bases`, the frame
    /// [`Arm::base_frame_at`] gives at the mount's positions, whose Ready posture
    /// is `ready` and whose arm bodies are `bodies`, with the cameras of
    /// `description`. A design with more than one camera that could be its
    /// perception camera is refused.
    pub fn new(
        arms: PerArm<Arm, ARMS>,
        bases: &PerArm<BaseFrame, ARMS>,
        ready: &Posture,
        bodies: ArmBodies,
        description: &'static RobotDescription,
    ) -> Result<Self, PerceptionCameraError> {
        Ok(Self {
            arms,
            bases: *bases,
            ready: *ready,
            bodies: Mutex::new(bodies),
            perception_camera: PerceptionCamera::of(description)?,
            reach_memo: Mutex::new(ReachMemo::new()),
        })
    }

    pub fn perception_camera(&self) -> Option<&PerceptionCamera> {
        self.perception_camera.as_ref()
    }

    /// How an answer checks the view when no linked camera gives the
    /// perception camera's geometry: not at all. The answer then says why:
    /// the robot has no perception camera, or no camera geometry is linked
    /// for the perception camera it names.
    pub fn unlinked_view_check(&self) -> ViewCheck<'static> {
        match self.perception_camera {
            None => ViewCheck::NoPerceptionCamera,
            Some(perception) => ViewCheck::NoCameraGeometry {
                camera: perception.name,
            },
        }
    }

    /// Whether an arm reaches `target`, in the robot frame, by
    /// `workspace_core`'s rule, with nothing in the way: a point that names no
    /// surface stands in a room the design knows nothing of.
    pub fn reach(&self, target: [f64; 3]) -> Reach {
        rule::reach(
            &mut self.solver(),
            &mut Unobstructed,
            target,
            &Limits::STANDARD,
        )
    }

    /// Where on a flat, level surface at `height` the robot can work, the
    /// view checked as `view_check` says.
    pub fn describe(&self, height: SurfaceHeight, view_check: &ViewCheck<'_>) -> SurfaceAnswer {
        design::describe_surface(&self.surface_reach(height), view_check)
    }

    /// Whether the robot can work each of `positions`, the view checked as
    /// `view_check` says.
    pub fn check(&self, positions: &Positions, view_check: &ViewCheck<'_>) -> PositionsAnswer {
        let reach = PositionsReach::measure(positions, |point| self.reach(point));
        design::check_positions(&reach, view_check)
    }

    /// The reach of the surface at `height`: from the memo when the height
    /// was measured last, else measured now, each grid target by
    /// `workspace_core`'s rule in poses clear of the block under the surface,
    /// and stored.
    fn surface_reach(&self, height: SurfaceHeight) -> SurfaceReach {
        if let Some(stored) = self.reach_memo().get(height) {
            return stored;
        }
        let mut bodies = self
            .bodies
            .lock()
            .expect("no panic while the arm bodies are held");
        let mut block = bodies.over(height);
        let mut solver = self.solver();
        let measured = SurfaceReach::measure(height, |target| {
            rule::reach(&mut solver, &mut block, target, &Limits::STANDARD)
        });
        self.reach_memo().insert(measured)
    }

    fn reach_memo(&self) -> MutexGuard<'_, ReachMemo> {
        self.reach_memo
            .lock()
            .expect("no panic while the reach memo is held")
    }

    fn solver(&self) -> DesignSolver<'_> {
        DesignSolver {
            arms: &self.arms,
            bases: &self.bases,
            ready: &self.ready,
        }
    }
}

/// The arms of a workspace as `workspace_core`'s rule asks them: the
/// closed-form inverse kinematics of each arm, seeded at its Ready posture.
struct DesignSolver<'w> {
    arms: &'w PerArm<Arm, ARMS>,
    bases: &'w PerArm<BaseFrame, ARMS>,
    ready: &'w Posture,
}

impl ArmSolver for DesignSolver<'_> {
    fn solves(&self) -> Solves {
        Solves::FullPoses
    }

    fn arm_names(&self) -> Vec<String> {
        PerArm::<(), ARMS>::ids()
            .map(|arm| arm_name(arm).to_owned())
            .collect()
    }

    fn arm_base(&self, arm: usize) -> [f64; 3] {
        let base = self.bases[ArmId::new(arm)].root_pose(&Isometry3::identity());
        base.translation.vector.into()
    }

    /// How far short of `target` the arm stops its grasp point in any
    /// orientation, its joint limits aside, which only add to it: a bound that
    /// is never more than the true distance.
    fn reach_bound(&mut self, arm: usize, target: [f64; 3]) -> f64 {
        self.position_shortfall(arm, target)
    }

    /// How far short of `target` the arm stops its grasp point in any
    /// orientation, its joint limits aside ([`Arm::position_shortfall`]).
    fn position_shortfall(&mut self, arm: usize, target: [f64; 3]) -> f64 {
        let id = ArmId::new(arm);
        let point = Isometry3::translation(target[0], target[1], target[2]);
        self.arms[id].position_shortfall(&self.bases[id].base_pose(&point).translation.vector)
    }

    /// The exact solver, seeded at the Ready posture, finds an in-limit
    /// solution at some arm angle for the grasp or, when the grasp lies within
    /// the tolerance of an edge of the arm's reach, outside or inside it, for
    /// the grasp moved into that reach by less than the tolerance, in the same
    /// orientation ([`Arm::solve_ik_within`]).
    fn reach_pose(&mut self, arm: usize, target: [f64; 3], rotation: [f64; 9]) -> Option<Attempt> {
        let id = ArmId::new(arm);
        let (model, base, seed) = (&self.arms[id], &self.bases[id], &self.ready[id]);
        let grasp = base.base_pose(&grasp_pose(target, rotation));
        let solution =
            model.solve_ik_within(&grasp, REACH_TOLERANCE, ArmAnglePolicy::FromSeed, seed)?;
        let reached = model.root_ee_pose(base, &solution.q);
        Some(Attempt {
            joints: solution.q.to_vec(),
            grasp_point: reached.translation.vector.into(),
            approach: (reached.rotation * Vector3::z()).into(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use control_core::geometry::Point;
    use srs_model::Solution;
    use workspace_core::design::MAX_COORDINATE;
    use workspace_core::messages::robot_frame_placement;
    use workspace_core::{GraspDirection, GraspOrientation, View};

    use robot_description::states;

    use arm_control_core::robot::postures_of;
    use arm_fixtures::{LEFT, RIGHT, V1, V2, bundled_arm, description, driven};
    use kinematics_properties::fixed_base;

    use crate::test_support::arm_bodies;

    fn arms(model: &str) -> PerArm<Arm, ARMS> {
        PerArm::from_fn(|arm| bundled_arm(model, arm))
    }

    /// Where the base of each of `arms` stands, each fixed on an OpenArm.
    fn bases(arms: &PerArm<Arm, ARMS>) -> PerArm<BaseFrame, ARMS> {
        PerArm::from_fn(|arm| fixed_base(arms[arm].chain()))
    }

    /// The grasps at `target`, in the robot frame, in the 16 grasp orientations.
    fn grasp_poses(target: [f64; 3]) -> impl Iterator<Item = Isometry3<f64>> {
        GraspOrientation::all().map(move |orientation| grasp_pose(target, orientation.rotation()))
    }

    /// Poses at `target`, in the robot frame, in orientations spread over
    /// the whole sphere: 400 approach directions along a Fibonacci spiral,
    /// which never points straight down, each at 4 rolls a quarter turn
    /// apart.
    fn poses_all_around(target: [f64; 3]) -> Vec<Isometry3<f64>> {
        const DIRECTIONS: usize = 400;
        let golden_angle = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..DIRECTIONS)
            .flat_map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / DIRECTIONS as f64;
                let radius = (1.0 - z * z).sqrt();
                let (sin, cos) = (golden_angle * i as f64).sin_cos();
                let approach = Vector3::new(radius * cos, radius * sin, z);
                let pointing = UnitQuaternion::rotation_between(&Vector3::z(), &approach)
                    .expect("the spiral never points straight down");
                (0..4).map(move |roll| {
                    let rolled = UnitQuaternion::from_euler_angles(
                        0.0,
                        0.0,
                        roll as f64 * std::f64::consts::FRAC_PI_2,
                    );
                    Isometry3::from_parts(Translation3::from(target), pointing * rolled)
                })
            })
            .collect()
    }

    /// How far the closest arm stops short of the nearest of `poses`, in the
    /// robot frame, its joint limits aside: the least
    /// [`Arm::reach_shortfall`] over the poses and both arms.
    fn least_shortfall(
        arms: &PerArm<Arm, ARMS>,
        poses: impl IntoIterator<Item = Isometry3<f64>>,
    ) -> f64 {
        poses
            .into_iter()
            .flat_map(|pose| {
                arms.iter()
                    .map(move |arm| arm.reach_shortfall(&fixed_base(arm.chain()).base_pose(&pose)))
            })
            .fold(f64::INFINITY, f64::min)
    }

    /// [`least_shortfall`] of the grasps at `target` in the 16 grasp
    /// orientations.
    fn least_grasp_shortfall(arms: &PerArm<Arm, ARMS>, target: [f64; 3]) -> f64 {
        least_shortfall(arms, grasp_poses(target))
    }

    /// The exact solver's in-limit solution for the arm `arm` at `pose`,
    /// in the robot frame, seeded at the Ready posture as [`DesignSolver`]
    /// seeds it, without the reach tolerance.
    fn solve_from_ready(
        arms: &PerArm<Arm, ARMS>,
        arm: ArmId,
        pose: &Isometry3<f64>,
    ) -> Option<Solution> {
        let model = &arms[arm];
        model.solve_ik(
            &fixed_base(model.chain()).base_pose(pose),
            ArmAnglePolicy::FromSeed,
            &postures_of(driven(V2), states::READY).expect("each arm's posture")[arm],
        )
    }

    /// Whether an arm's exact solver takes one of `poses`, from the Ready
    /// posture ([`solve_from_ready`]).
    fn an_arm_solves_exactly(
        arms: &PerArm<Arm, ARMS>,
        poses: impl IntoIterator<Item = Isometry3<f64>>,
    ) -> bool {
        poses.into_iter().any(|pose| {
            PerArm::<(), ARMS>::ids().any(|arm| solve_from_ready(arms, arm, &pose).is_some())
        })
    }

    fn workspace(model: &str) -> Workspace {
        let arms = arms(model);
        let bases = bases(&arms);
        Workspace::new(
            arms,
            &bases,
            &postures_of(driven(model), states::READY).expect("each arm's posture"),
            arm_bodies(model),
            description(model),
        )
        .expect("one perception camera at most")
    }

    /// The simulated chest camera: 1280 by 720 pixels over a 52° vertical
    /// field of view, measuring optical depths (z) from 0.1 to 10 m.
    fn chest(workspace: &Workspace) -> Camera {
        workspace
            .perception_camera()
            .expect("v2 has a perception camera")
            .camera(
                Pinhole::from_vertical_fov(52f64.to_radians(), 1280, 720).expect("a model"),
                Depth {
                    model: DepthModel::Z,
                    range: [0.1, 10.0],
                },
            )
    }

    /// The view checked through the simulated chest camera ([`chest`]).
    fn chest_view(workspace: &Workspace) -> ViewCheck<'static> {
        let perception = workspace
            .perception_camera()
            .expect("v2 has a perception camera");
        ViewCheck::Checked {
            camera: perception.name,
            geometry: Box::new(chest(workspace)),
        }
    }

    fn height(metres: f64) -> SurfaceHeight {
        SurfaceHeight::from_wire(metres).expect("a finite height")
    }

    fn positions(point: [f64; 3]) -> Positions {
        let point = Point::parse(point).expect("a finite point");
        Positions::parse(vec![point]).expect("a valid point")
    }

    #[test]
    fn a_grasp_orientation_is_the_tool_pose_the_solved_gripper_takes() {
        let target = [0.30, 0.0, 0.45];
        let arms = arms(V2);
        for arm in PerArm::<(), ARMS>::ids() {
            let (model, name) = (&arms[arm], arm_name(arm));
            let mut solved_directions = Vec::new();
            for orientation in GraspOrientation::all() {
                let Some(solution) =
                    solve_from_ready(&arms, arm, &grasp_pose(target, orientation.rotation()))
                else {
                    continue;
                };
                let base = fixed_base(model.chain());
                let reached = base.root_pose(&model.at(&base, &solution.q).ee_pose());
                let position = reached.translation.vector;
                assert!(
                    (position - Vector3::from(target)).norm() < 1e-6,
                    "{name} {orientation:?}: the grasp point stands at {position}"
                );
                let rotation = orientation.rotation();
                let asked = |column: usize| {
                    Vector3::new(rotation[column], rotation[3 + column], rotation[6 + column])
                };
                let approach = reached.rotation * Vector3::z();
                assert!(
                    (approach - Vector3::from(orientation.direction.approach())).norm() < 1e-6,
                    "{name} {orientation:?}: the gripper points along {approach}"
                );
                assert!((approach - asked(2)).norm() < 1e-6);
                let jaws = reached.rotation * Vector3::y();
                assert!(
                    (jaws - asked(1)).norm() < 1e-6,
                    "{name} {orientation:?}: the jaws close along {jaws}"
                );
                solved_directions.push(orientation.direction);
            }
            for direction in GraspDirection::ALL {
                assert!(
                    solved_directions.contains(&direction),
                    "{name} reaches the target pointing {}",
                    direction.name()
                );
            }
        }
    }

    /// Where the link `link` of `model` stands in the robot frame: the
    /// transforms of the fixed joints of its description composed from the
    /// root down to it, as the robot's tree composes them.
    fn fixed_place_of(model: &str, link: &str) -> Isometry3<f64> {
        let fixed = description(model).fixed_transforms();
        let mut place = Isometry3::identity();
        let mut at = link;
        while let Some(transform) = fixed.iter().find(|transform| transform.child == at) {
            place = transform.pose * place;
            at = transform.parent;
        }
        place
    }

    #[test]
    fn the_perception_camera_of_v2_is_its_chest_camera_where_the_tree_places_it_and_v1_has_none() {
        let v2 = workspace(V2);
        let perception = v2.perception_camera().expect("v2 has one");
        assert_eq!(perception.name, "chest");
        let camera = chest(&v2);
        let placed = fixed_place_of(V2, "chest_optical_frame");
        let at = placed.translation.vector;
        let miss = (Vector3::from(camera.position) - at).norm();
        assert!(miss <= 1e-12, "{:?} vs {at:?}", camera.position);
        let rotation = placed.rotation.to_rotation_matrix();
        for (index, value) in camera.rotation.iter().enumerate() {
            let expected = rotation[(index / 3, index % 3)];
            assert!((value - expected).abs() <= 1e-12, "rotation[{index}]");
        }
        // The optical axis, the third column, looks forward and down.
        let (view_x, view_z) = (camera.rotation[2], camera.rotation[8]);
        assert!(view_x > 0.4 && view_z < -0.8, "({view_x}, {view_z})");
        assert_eq!(workspace(V1).perception_camera(), None);
    }

    // A depth camera that a joint of no arm turns, as on a pan head, has no
    // pose the design fixes: the workspace refuses it, naming it.
    #[test]
    fn a_perception_camera_on_a_joint_of_no_arm_is_refused_naming_it() {
        let model = robot_description::model(V2).expect("a bundled model");
        let fixed_chest = "    <parent link=\"openarm_body_link0\"/>\n    \
                           <child link=\"chest_optical_frame\"/>";
        assert!(
            model.urdf().contains(fixed_chest),
            "v2 fixes its chest camera to its body"
        );
        let on_a_pan_joint = "    <parent link=\"pan_link\"/>\n    \
                              <child link=\"chest_optical_frame\"/>\n  </joint>\n  \
                              <link name=\"pan_link\"/>\n  \
                              <joint name=\"pan_joint\" type=\"revolute\">\n    \
                              <parent link=\"openarm_body_link0\"/>\n    \
                              <child link=\"pan_link\"/>\n    <axis xyz=\"0 0 1\"/>\n    \
                              <limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/>";
        let urdf = model.urdf().replace(fixed_chest, on_a_pan_joint);
        let description = RobotDescription::parse(&urdf, model.srdf()).expect("a description");
        let refused = PerceptionCamera::of(Box::leak(Box::new(description)))
            .expect_err("the chest camera is the perception camera and moves");
        assert_eq!(refused, PerceptionCameraError::Moves { camera: "chest" });
        assert!(
            refused
                .to_string()
                .starts_with("the perception camera chest moves with a joint of no arm"),
            "{refused}"
        );
    }

    #[test]
    fn a_point_in_front_at_table_height_is_reached_and_seen() {
        let v2 = workspace(V2);
        let answer = v2.check(&positions([0.30, 0.0, 0.45]), &chest_view(&v2));
        let [point] = answer.points.as_slice() else {
            panic!("one point answered: {answer:?}");
        };
        assert_eq!(point.position, [0.30, 0.0, 0.45]);
        assert!(point.reach.reached(), "{point:?}");
        assert_eq!(point.view, View::Seen);
        assert!(point.workable() && answer.all_workable());
        assert_eq!(
            point.message,
            format!(
                "Workable: {} reaches it and the chest camera sees it.",
                point.reach.arm()
            )
        );
        assert_eq!(answer.message, "The point is workable.");
    }

    #[test]
    fn a_point_a_metre_in_front_is_out_of_reach_by_how_far_the_closest_arm_stops() {
        let v2 = workspace(V2);
        let target = [1.0, 0.0, 0.45];
        let answer = v2.check(&positions(target), &chest_view(&v2));
        let point = &answer.points[0];
        let Reach::Short { by } = point.reach else {
            panic!("a metre ahead is out of reach: {point:?}");
        };
        assert!(by > REACH_TOLERANCE, "{by}");
        // The closest arm stops `by` short in its best orientation, whichever
        // it is: no orientation of the sphere stops it shorter, and the best
        // of them comes within a few millimetres of `by`.
        let arms = arms(V2);
        let least_sampled = least_shortfall(&arms, poses_all_around(target));
        assert!(by <= least_sampled + 1e-9, "{by} > {least_sampled}");
        assert!(least_sampled - by < 0.003, "{by} vs {least_sampled}");
        let least_grasp = least_grasp_shortfall(&arms, target);
        assert!(
            by < least_grasp,
            "the grasp orientations stop {least_grasp} short"
        );
        assert!(!answer.all_workable());
        assert!(
            point
                .message
                .starts_with(&format!("Not workable: it is out of reach by {by:.2} m")),
            "{}",
            point.message
        );
        assert_eq!(answer.message, "The point is not workable.");
    }

    #[test]
    fn a_point_the_grasp_point_gets_to_tilted_falls_short_by_nothing_in_a_grasp_orientation() {
        let v2 = workspace(V2);
        let target = [0.40, 0.0, 0.30];
        let answer = v2.check(&positions(target), &chest_view(&v2));
        let point = &answer.points[0];
        assert_eq!(point.reach, Reach::Short { by: 0.0 });
        assert_eq!(
            point.message,
            "Not workable: no arm reaches it with its gripper pointing down or forward; \
             the chest camera sees it."
        );
        let arms = arms(V2);
        assert!(
            an_arm_solves_exactly(&arms, poses_all_around(target)),
            "an arm gets its grasp point there, tilted"
        );
    }

    #[test]
    fn a_point_beyond_an_arms_reach_by_less_than_the_reach_tolerance_is_reached() {
        let arms = arms(V2);
        // How far the arms' wrist centres stand outside their reach for the
        // best grasp orientation at `x` ahead, 0.2 m to the left and 0.2 m
        // up.
        let beyond = |x: f64| least_grasp_shortfall(&arms, [x, 0.2, 0.2]);
        let half_the_tolerance = REACH_TOLERANCE / 2.0;
        let (mut inside, mut outside) = (0.2, 1.0);
        for _ in 0..60 {
            let middle = (inside + outside) / 2.0;
            if beyond(middle) < half_the_tolerance {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        let target = [outside, 0.2, 0.2];
        assert!((beyond(outside) - half_the_tolerance).abs() < 1e-9);
        assert!(
            !an_arm_solves_exactly(&arms, grasp_poses(target)),
            "no arm takes a grasp exactly"
        );
        let bases = bases(&arms);
        let workspace = Workspace::new(
            arms,
            &bases,
            &postures_of(driven(V2), states::READY).expect("each arm's posture"),
            arm_bodies(V2),
            description(V2),
        )
        .expect("one perception camera at most");
        assert_eq!(
            workspace.reach(target),
            Reach::Reached {
                arm: arm_name(LEFT).to_owned()
            }
        );
    }

    #[test]
    fn the_arm_on_the_side_of_a_point_names_its_reach_and_the_left_one_a_point_between() {
        let v2 = workspace(V2);
        let reaches =
            [[0.30, 0.2, 0.45], [0.30, -0.2, 0.45], [0.30, 0.0, 0.45]].map(|point| v2.reach(point));
        let arms = reaches.each_ref().map(Reach::arm);
        assert_eq!(arms, [arm_name(LEFT), arm_name(RIGHT), arm_name(LEFT)]);
    }

    #[test]
    fn a_surface_at_table_height_is_workable_inside_both_the_reach_and_the_view() {
        let v2 = workspace(V2);
        let answer = v2.describe(height(0.45), &chest_view(&v2));
        assert!(answer.workable, "{}", answer.message);
        let [x_min, x_max, y_min, y_max] = answer.rectangle.expect("a rectangle");
        for bounds in [answer.reach, answer.view] {
            let [bx_min, bx_max, by_min, by_max] = bounds.expect("bounds");
            assert!(bx_min <= x_min && x_max <= bx_max && by_min <= y_min && y_max <= by_max);
        }
        assert!(answer.area >= workspace_core::MIN_WORKABLE_AREA);
        let rectangle = workspace_core::Rectangle {
            x: [x_min, x_max],
            y: [y_min, y_max],
        };
        assert_eq!(
            answer.message,
            format!(
                "Workable: {:.3} m². {}",
                answer.area,
                robot_frame_placement(&rectangle)
            )
        );
    }

    #[test]
    fn a_surface_above_the_chest_camera_is_not_visible_and_says_how_far_above_it_is() {
        let v2 = workspace(V2);
        let answer = v2.describe(height(0.96), &chest_view(&v2));
        assert!(!answer.workable);
        assert!(answer.reach.is_some(), "the arms reach part of it");
        assert_eq!((answer.view, answer.rectangle), (None, None));
        assert_eq!(answer.area, 0.0);
        assert_eq!(
            answer.message,
            "Not visible: the surface is 0.17 m above the chest camera, which cannot see it."
        );
    }

    #[test]
    fn a_surface_just_below_the_chest_camera_says_how_far_ahead_the_arms_reach_it() {
        let v2 = workspace(V2);
        let answer = v2.describe(height(0.75), &chest_view(&v2));
        assert!(!answer.workable);
        assert_eq!((answer.view, answer.rectangle), (None, None));
        let [x_min, x_max, ..] = answer.reach.expect("the arms reach part of it");
        assert_eq!(
            answer.message,
            format!(
                "Not visible: the arms reach it from {x_min:.2} to {x_max:.2} m ahead of the robot, \
                 but the chest camera sees none of it."
            )
        );
    }

    #[test]
    fn a_robot_without_a_perception_camera_is_judged_on_reach_alone_and_says_so() {
        let v1 = workspace(V1);
        let view_check = v1.unlinked_view_check();
        assert_eq!(view_check, ViewCheck::NoPerceptionCamera);
        let unchecked = "The view is not checked: the robot has no perception camera.";
        let checked = v1.check(&positions([0.30, -0.2, 0.45]), &view_check);
        let [point] = checked.points.as_slice() else {
            panic!("one point answered: {checked:?}");
        };
        assert_eq!(
            point.reach,
            Reach::Reached {
                arm: "right_arm".to_owned()
            }
        );
        assert_eq!(point.view, View::NoCamera);
        assert_eq!(
            checked.message,
            format!("The point is workable. {unchecked}")
        );
        let surface = v1.describe(height(0.45), &view_check);
        assert!(surface.workable, "{}", surface.message);
        assert_eq!(surface.view, None);
        assert!(surface.message.ends_with(&unchecked), "{}", surface.message);
    }

    #[test]
    fn a_perception_camera_with_no_linked_geometry_leaves_the_view_unchecked_and_names_it() {
        let v2 = workspace(V2);
        let view_check = v2.unlinked_view_check();
        let camera = v2.perception_camera().expect("v2 has one").name;
        assert_eq!(view_check, ViewCheck::NoCameraGeometry { camera });
        let unchecked = format!(
            "The view is not checked: no camera geometry is linked for the {camera} camera."
        );
        let checked = v2.check(&positions([0.30, 0.0, 0.45]), &view_check);
        let [point] = checked.points.as_slice() else {
            panic!("one point answered: {checked:?}");
        };
        assert!(point.reach.reached(), "{point:?}");
        assert_eq!(point.view, View::NoCamera);
        assert_eq!(
            checked.message,
            format!("The point is workable. {unchecked}")
        );
        let surface = v2.describe(height(0.45), &view_check);
        assert!(surface.workable, "{}", surface.message);
        assert_eq!(surface.view, None);
        assert!(surface.message.ends_with(&unchecked), "{}", surface.message);
    }

    // A surface 0.70 m up stands at the height of the shoulders, so some of
    // the targets over it are reached only with an elbow or a forearm under
    // its top.
    #[test]
    fn an_arm_reaches_a_point_of_a_surface_only_in_a_pose_clear_of_the_block_under_it() {
        let v2 = workspace(V2);
        let high = height(0.70);
        let free = SurfaceReach::measure(high, |target| v2.reach(target));
        let clear = v2.surface_reach(high);
        let pairs = || free.reaches().iter().zip(clear.reaches());
        let sunk: Vec<&Reach> = pairs()
            .filter(|(free, clear)| free.reached() && !clear.reached())
            .map(|(_, clear)| clear)
            .collect();
        assert!(!sunk.is_empty(), "the block rules out no reached target");
        for reach in sunk {
            let by = reach.short_by();
            assert!(by <= REACH_TOLERANCE, "an arm comes within {by} m");
        }
        assert!(
            pairs().all(|(free, clear)| free.reached() || !clear.reached()),
            "a target is reached over the surface alone"
        );
    }

    #[test]
    fn a_measured_surface_is_stored_and_its_height_answers_from_the_stored_reach() {
        let v2 = workspace(V2);
        let view = chest_view(&v2);
        let table = height(0.45);
        assert!(v2.describe(table, &view).workable);
        assert_eq!(v2.reach_memo().len(), 1);
        let table_reach = SurfaceReach::measure(table, |target| v2.reach(target));
        assert_eq!(
            v2.reach_memo().get(table),
            Some(table_reach),
            "the reach measured for the table is stored"
        );
        // The arms reach part of a shelf 0.30 m up, but the reach stored for
        // its height says that no arm reaches any of it: the answer is the
        // stored one.
        let shelf = height(0.30);
        let shelf_reach = SurfaceReach::measure(shelf, |target| v2.reach(target));
        assert!(shelf_reach.reaches().iter().any(Reach::reached));
        v2.reach_memo()
            .insert(SurfaceReach::measure(shelf, |_| Reach::Short { by: 0.5 }));
        let answer = v2.describe(shelf, &view);
        assert!(!answer.workable);
        assert_eq!(answer.reach, None, "{}", answer.message);
        assert_eq!(v2.reach_memo().len(), 2);
    }

    #[test]
    fn a_point_at_the_coordinate_bound_falls_short_by_a_finite_distance() {
        let v2 = workspace(V2);
        let Reach::Short { by } = v2.reach([MAX_COORDINATE, 0.0, 0.0]) else {
            panic!("a kilometre ahead is out of reach");
        };
        assert!(by.is_finite() && by > 990.0, "{by}");
    }

    #[test]
    fn a_depth_stream_is_parsed_with_its_model_and_one_of_an_unknown_model_or_range_is_refused() {
        assert_eq!(
            depth_from_wire("z", 0.1, 10.0),
            Ok(Depth {
                model: DepthModel::Z,
                range: [0.1, 10.0]
            })
        );
        assert_eq!(
            depth_from_wire("range", 0.0, 10.0),
            Ok(Depth {
                model: DepthModel::Range,
                range: [0.0, 10.0]
            })
        );
        for model in ["", "disparity", "Z"] {
            let refused = depth_from_wire(model, 0.1, 10.0);
            assert_eq!(
                refused,
                Err(DepthFromWireError::Model(
                    DepthModel::parse(model).unwrap_err()
                ))
            );
            let reason = refused.unwrap_err().to_string();
            assert!(reason.contains(&format!("'{model}'")), "{reason}");
        }
        for (nearest, farthest) in [(-0.1, 10.0), (2.0, 2.0), (3.0, 1.0), (0.1, f64::INFINITY)] {
            assert_eq!(
                depth_from_wire("z", nearest, farthest),
                Err(DepthFromWireError::Range),
                "{nearest}..{farthest}"
            );
        }
    }

    #[test]
    fn a_range_camera_does_not_see_a_point_whose_distance_passes_its_farthest_depth() {
        let v2 = workspace(V2);
        let perception = v2.perception_camera().expect("v2 has one");
        let pinhole = Pinhole::from_vertical_fov(52f64.to_radians(), 1280, 720).expect("a model");
        let camera = |model: &str| {
            perception.camera(
                pinhole,
                depth_from_wire(model, 0.1, 0.6).expect("a depth stream"),
            )
        };
        // Straight ahead along the optical axis, then 0.25 m to the right of
        // the image: optical z 0.55, inside the range, but 0.60 m away.
        let (position, rotation) = (perception.position, perception.rotation);
        let point: [f64; 3] = std::array::from_fn(|i| {
            position[i] + 0.55 * rotation[3 * i + 2] + 0.25 * rotation[3 * i]
        });
        assert_eq!(camera("z").view_of(point), View::Seen);
        assert_eq!(camera("range").view_of(point), View::OutOfDepth);
    }

    #[test]
    fn a_camera_geometry_refusal_names_the_perception_camera_and_what_the_camera_answered() {
        let reason = || "the camera gives colour alone".to_owned();
        let cases = [
            (
                CameraGeometryError::Colour {
                    camera: "chest",
                    reason: reason(),
                },
                "cannot read the colour intrinsics of the chest camera, the perception camera: the camera gives colour alone",
            ),
            (
                CameraGeometryError::Depth {
                    camera: "chest",
                    reason: reason(),
                },
                "cannot read the depth intrinsics of the chest camera, the perception camera: the camera gives colour alone",
            ),
            (
                CameraGeometryError::NoDepth {
                    camera: "chest",
                    reason: reason(),
                },
                "the camera linked as the chest camera, the perception camera, gives no depth: the camera gives colour alone",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }
}
