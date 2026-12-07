//! The OpenArm models, the launcher's limits and the field-recorded poses the
//! plan regressions run on.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

use control_core::geometry::Pose;
use control_core::path_timing::{JointTrajectory, distinct_joint_waypoints};
use kinematics_properties::fixed_base;
use robot_description::{RobotDescription, states};
use srs_model::chain_kinematics::pose_miss;
use srs_model::nalgebra::Isometry3;
use srs_model::{ARM_DOF, Arm, ArmAnglePolicy, JointVec};

/// How far (m, rad) a line's last solve may land from its goal: a descent's
/// convergence, as KDL's `CartToJnt` judges it.
const LANDING_SLACK: f64 = 1e-5;

/// The joint whose zero is the wrist's singular surface.
pub const WRIST_BEND: usize = 5;

/// The launcher-default per-joint acceleration limits (peppy.json5).
pub const A_MAX: JointVec = [0.5; ARM_DOF];

/// The launcher-default per-joint velocity limits (peppy.json5), j1..j7.
pub const V_MAX_V2: JointVec = [
    16.754666, 16.754666, 5.445426, 5.445426, 20.943946, 20.943946, 20.943946,
];

/// The description of each bundled model, by the model's id, parsed at the
/// first call of [`description`] in the test binary. A fixture reads a
/// description from here and never parses one itself: a parse takes longer
/// than a follower mock's state period, so a mock that parsed one for each
/// state it publishes would hold a thread of the test's runtime, and the
/// node would get the states of the other followers late.
static DESCRIPTIONS: LazyLock<Vec<(&'static str, RobotDescription)>> = LazyLock::new(|| {
    robot_description::models()
        .map(|model| (model.id(), model.description()))
        .collect()
});

/// The description of the bundled model `model`.
pub fn description(model: &str) -> &'static RobotDescription {
    let (_, description) = DESCRIPTIONS
        .iter()
        .find(|(id, _)| *id == model)
        .expect("a bundled model");
    description
}

/// The arm of the description of the model `model` named `arm_name`, as the
/// backbone builds it.
fn arm_of(model: &str, arm_name: &str) -> Arm {
    let description = description(model);
    let arm = description
        .arms()
        .iter()
        .find(|arm| arm.name == arm_name)
        .expect("an arm of the model");
    Arm::from_description(description, arm).expect("the bundled description builds")
}

/// The model the plan regressions run on.
pub const V2: &str = "openarm_v2";

/// The posture `state` of the arm `arm_name` of the model `model`, where the
/// backbone's posture moves put it.
pub fn posture(model: &str, arm_name: &str, state: &str) -> JointVec {
    description(model)
        .state(arm_name, state)
        .expect("each arm's posture")
        .try_into()
        .expect("a posture of each joint")
}

/// The posture of the right arm, as measured in the field, that the field reports
/// start from: the reported pull and the cross-body repro.
pub const REPORTED_START: JointVec = [0.1537, 0.39547, -0.4808, 0.95, -0.0008, 0.0046, -0.0008];

/// The left arm's mirror of [`REPORTED_START`]: the field-recorded grasp posture of
/// the reported lift.
pub const REPORTED_START_LEFT: JointVec =
    [-0.1537, -0.39547, 0.4808, 0.95, 0.0008, -0.0046, 0.0008];

/// The logged orientation of the field repro's poses.
const REPRO_QUAT: [f64; 4] = [
    -0.06651768984258864,
    -0.5085494684876904,
    0.32535618836337443,
    0.7944156253074012,
];

pub fn v2_right_arm() -> Arm {
    arm_of(V2, "right_arm")
}

pub fn v2_left_arm() -> Arm {
    arm_of(V2, "left_arm")
}

pub fn v1_left_arm() -> Arm {
    arm_of("openarm_v1", "left_arm")
}

/// The pose of `position` (m) and `orientation` [x, y, z, w], parsed as the
/// contracts give one.
pub fn contract_pose(position: [f64; 3], orientation: [f64; 4]) -> Isometry3<f64> {
    Pose::parse(position, orientation)
        .expect("a pose the contracts take")
        .into()
}

/// A field-recorded pose, in the chain-tip frame it was captured in, re-expressed
/// at the tool the planner solves for. The recorded numbers stay verbatim and the
/// arm runs the motion that was reported, which is what makes these field cases
/// regressions.
pub fn recorded_tip_pose(model: &Arm, position: [f64; 3], quat_xyzw: [f64; 4]) -> Isometry3<f64> {
    contract_pose(position, quat_xyzw) * model.tool()
}

/// The chain-tip pose at `q` in the robot frame: the frame the field readouts are recorded
/// in.
pub fn tip_in_root(model: &Arm, q: &JointVec) -> Isometry3<f64> {
    let base = fixed_base(model.chain());
    base.root_pose(&model.at(&base, q).tip_pose())
}

/// The trajectory through `walk` at the launcher's v2 limits, resting at no sample
/// before the end, as fast as they allow, starting at `now`.
pub fn played(walk: &[JointVec], now: Instant) -> JointTrajectory<ARM_DOF> {
    JointTrajectory::through(
        &distinct_joint_waypoints(walk),
        &V_MAX_V2,
        &A_MAX,
        Duration::ZERO,
        now,
    )
}

/// The grasp pose of `model`, a right arm of [`V2`], at its Ready posture.
pub fn ready_pose(model: &Arm) -> Isometry3<f64> {
    let base = fixed_base(model.chain());
    base.root_pose(
        &model
            .at(&base, &posture(V2, "right_arm", states::READY))
            .ee_pose(),
    )
}

/// Asserts the hand at `q` lies on `end`, to the solver's rounding, on both axes.
pub fn assert_lands_on(model: &Arm, q: &JointVec, end: &Isometry3<f64>) {
    let miss = pose_miss(&model.root_ee_pose(&fixed_base(model.chain()), q), end);
    assert!(
        miss.position_m <= LANDING_SLACK && miss.orientation_rad <= LANDING_SLACK,
        "landed {miss:?} from the goal"
    );
}

/// The field repro: the right arm pulled straight back across the base
/// (root-frame x +0.07 -> -0.18 at constant orientation), as its start and end
/// poses and the configuration it starts from.
pub fn cross_body_pull(model: &Arm) -> (Isometry3<f64>, Isometry3<f64>, JointVec) {
    let start = recorded_tip_pose(
        model,
        [0.0715597403410507, -0.179708420505458, 0.448631054180598],
        REPRO_QUAT,
    );
    let end = recorded_tip_pose(
        model,
        [-0.178440259658949, -0.179708420505458, 0.448631054180598],
        REPRO_QUAT,
    );
    let seed = model
        .solve_ik(
            &fixed_base(model.chain()).base_pose(&start),
            ArmAnglePolicy::FromSeed,
            &REPORTED_START,
        )
        .expect("start pose reachable from the reported start")
        .q;
    (start, end, seed)
}
