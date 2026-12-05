//! The planner of botshare_openarm_v2, whose two arms stand on its lift's carriage, its mobile
//! base placed in odom on the transforms link: a check
//! waits for the lift's position from lift_states as for the arms' joints from limb_states,
//! a plan holds the lift where it stood when the plan was taken, each arm's base where the
//! lift put it, and with lift_state vacant every check is refused, naming the slot to bind.

mod common;

use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use chain_kinematics::nalgebra::Isometry3;
use control_core::geometry::pose_arrays;
use control_core::robot_tree::{MOBILE_ROBOT_FRAME, ODOMETRY_FRAME};
use motion_planner::history::ArmJoints;
use motion_planner::robot::RobotModel;
use peppygen::fixtures::exposed_actions::motion_planning::plan_joint_path::ResultData;
use peppygen::fixtures::exposed_services::motion_planning::check_joint_path;
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::lift_state;
use robot_description::{ArmId, states};

use common::{
    ARM_DOF, ARMS, BOTH, DUAL_DOF, LEFT, RIGHT, TIMEOUT, arms, at_ms, bundled_model, move_frame,
    next_map_where, plan, plan_of, posture_of, publish_arms_with_grippers_at, refused_naming,
    start_identified_as, vacant_camera, wait_for_the_arms,
};

/// The platform: botshare's base with its lift, and OpenArm's two arms on the lift's
/// carriage, their joints and groups named as OpenArm v2's.
const PLATFORM: &str = "botshare_openarm_v2";

/// The platform's model, as the node fits it.
static PLATFORM_MODEL: LazyLock<RobotModel<ARM_DOF, DUAL_DOF, ARMS>> =
    LazyLock::new(|| bundled_model(PLATFORM));

/// The joint of the platform's lift.
fn lift_joint() -> &'static str {
    PLATFORM_MODEL
        .lift_joint
        .as_deref()
        .expect("the platform's arms ride its lift")
}

/// The lift's lowest and highest positions, its joint's URDF limits (m).
fn lift_limits() -> [f64; 2] {
    robot_description::model(PLATFORM)
        .expect("robot_description bundles the platform")
        .description()
        .position_limits(lift_joint())
        .expect("the lift's joint is a joint of the URDF")
}

/// Each arm of the platform at Ready, as its SRDF gives it.
fn at_ready() -> ArmJoints<ARM_DOF, ARMS> {
    arms(
        posture_of(PLATFORM, LEFT, states::READY),
        posture_of(PLATFORM, RIGHT, states::READY),
    )
}

/// The platform's planner over the harness, its depth camera's slots vacant, transforms bound
/// as its launcher binds them for its mobile base, and lift_state vacant when `lift_vacant`,
/// once its tree holds the base standing at odom's origin since `at_ms(0)`: occupancy_map
/// gives the time of the robot frame's newest place.
async fn start_platform(lift_vacant: bool) -> peppygen::Result<(Harness, Mocks)> {
    let config = Config {
        lift_state_vacant: lift_vacant,
        ..vacant_camera()
    };
    let (mut harness, mocks, _fault) = start_identified_as(config, PLATFORM).await?;
    move_frame(
        &mocks,
        at_ms(0),
        ODOMETRY_FRAME,
        MOBILE_ROBOT_FRAME,
        &Isometry3::identity(),
    )
    .await?;
    next_map_where(&mut harness, |message| message.timestamp == at_ms(0)).await;
    Ok((harness, mocks))
}

/// Publishes each arm at `arms` measured at `at`, both grippers shut.
async fn publish_arms(
    mocks: &Mocks,
    at: SystemTime,
    arms: &ArmJoints<ARM_DOF, ARMS>,
) -> peppygen::Result<()> {
    publish_arms_with_grippers_at(mocks, at, arms, 0.0).await
}

/// Publishes the lift at `position` measured at `at`, at rest.
async fn publish_lift(mocks: &Mocks, at: SystemTime, position: f64) -> peppygen::Result<()> {
    mocks
        .deps
        .lift_state
        .as_ref()
        .expect("the lift_state slot is bound")
        .lift_states
        .publish(&lift_state::lift_states::Message {
            timestamp: at,
            joint_position: position,
            joint_velocity: 0.0,
        })
        .await
}

/// Whether each waypoint of the one arm of `planned`, the plan of the platform's arm `arm`,
/// reports the grasp-point pose its joints give on the arm's base with the lift at `lift`.
fn on_the_lift_at(planned: &ResultData, arm: ArmId, lift: f64) -> bool {
    let model = &PLATFORM_MODEL.arms[arm];
    let base = model.base_at(Some(lift));
    planned.arms[0].waypoints.iter().all(|waypoint| {
        let q: [f64; ARM_DOF] = waypoint
            .joint_positions
            .as_slice()
            .try_into()
            .expect("a position for each joint");
        (waypoint.position, waypoint.orientation)
            == pose_arrays(&model.geometry.chain().root_ee_pose(&base, &q))
    })
}

/// The plan of the platform's arm `arm` from where it stands to `goal`, once its waypoints
/// report their grasp-point poses on the arm's base with the lift at `lift`: once the
/// planner has taken the lift's position there in.
async fn plan_once_the_lift_is_at(
    harness: &Harness,
    arm: ArmId,
    goal: &[f64; ARM_DOF],
    lift: f64,
) -> ResultData {
    for _ in 0..TIMEOUT.as_secs() {
        let planned = plan(harness, &plan_of(arm, &[], goal))
            .await
            .unwrap_or_else(|ended| panic!("a plan of {arm:?}: {ended:?}"));
        if on_the_lift_at(&planned, arm, lift) {
            return planned;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    panic!("no plan of {arm:?} took the lift at {lift} in");
}

// On the platform, a check waits for the lift's position as for the arms': with the arms
// measured and no lift_states, it is refused, naming lift_state, and it answers once the
// lift is measured.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_check_waits_for_the_lift() -> peppygen::Result<()> {
    let (harness, mocks) = start_platform(false).await?;
    let ready = at_ready();
    publish_arms(&mocks, at_ms(0), &ready).await?;
    let refusal = refused_naming(&harness, "once lift_state publishes lift_states").await;
    assert_eq!(
        (refusal.kind, refusal.message),
        (
            check_joint_path::FailureKind::PreconditionFailed,
            "no position of the lift that carries the arms has been measured yet; ask again \
             once lift_state publishes lift_states"
                .to_string()
        )
    );
    let [lowest, _] = lift_limits();
    publish_lift(&mocks, at_ms(0), lowest).await?;
    let answer = wait_for_the_arms(&harness, ready[LEFT]).await;
    assert_eq!(answer.map_stamp, None, "{answer:?}");
    harness.shutdown().await
}

// A plan of each arm made after the lift moved starts from the arm's base at the lift's new
// position: with the lift measured at its lowest, then at its highest, each arm's plan from
// Ready reports the grasp-point pose of each waypoint on the arm's base at the highest, and
// the model stands that base above the lowest's by the lift's travel.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_plan_after_the_lift_moved_starts_from_the_base_where_the_lift_stands()
-> peppygen::Result<()> {
    let (harness, mocks) = start_platform(false).await?;
    let ready = at_ready();
    let [lowest, highest] = lift_limits();
    publish_arms(&mocks, at_ms(0), &ready).await?;
    publish_lift(&mocks, at_ms(0), lowest).await?;
    wait_for_the_arms(&harness, ready[LEFT]).await;
    for arm in BOTH {
        let mut goal = ready[arm];
        goal[3] = 1.3;
        plan_once_the_lift_is_at(&harness, arm, &goal, lowest).await;
    }
    publish_arms(&mocks, at_ms(100), &ready).await?;
    publish_lift(&mocks, at_ms(100), highest).await?;
    for arm in BOTH {
        let mut goal = ready[arm];
        goal[3] = 1.3;
        let planned = plan_once_the_lift_is_at(&harness, arm, &goal, highest).await;
        assert_eq!(planned.arms[0].start_joint_positions, ready[arm].to_vec());
        let model = &PLATFORM_MODEL.arms[arm];
        let risen = model
            .base_at(Some(highest))
            .base_in_root()
            .translation
            .vector
            - model
                .base_at(Some(lowest))
                .base_in_root()
                .translation
                .vector;
        assert!(
            (risen.z - (highest - lowest)).abs() < 1e-12 && risen.xy().norm() < 1e-12,
            "{arm:?}'s base rose by {risen}"
        );
    }
    harness.shutdown().await
}

// With lift_state vacant on the platform, whose arms ride its lift, every check is refused,
// naming the lift's joint and the slot to bind.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_vacant_lift_state_refuses_every_check() -> peppygen::Result<()> {
    let (harness, mocks) = start_platform(true).await?;
    publish_arms(&mocks, at_ms(0), &at_ready()).await?;
    let refusal = refused_naming(&harness, "bind lift_state").await;
    assert_eq!(
        (refusal.kind, refusal.message),
        (
            check_joint_path::FailureKind::PreconditionFailed,
            format!(
                "the arms ride the lift on {}, and the launcher leaves the planner's lift_state \
                 vacant; bind lift_state",
                lift_joint()
            )
        )
    );
    harness.shutdown().await
}
