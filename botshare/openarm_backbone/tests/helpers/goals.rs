//! The goals the tests send the node and the waits for their ends: the send
//! of each action on [`Node`] and its handle as the rig waits on it
//! ([`SentGoal`]), and the steps a move of a limb that a cancel ends replies
//! within; the steps of the base's limiter on the rig's clock, the base's
//! drive_base and move_base goals, the start of a goal of the base and the
//! bound of a stopped drive's end; the arms' postures; a move the node runs
//! and the time it ends by ([`Moving`]); and the left arm's move_arm_joints
//! goals, the time the node plans one over and its start, and its plan
//! check.

use std::time::{Duration, Instant};

use control_core::path_timing::JointTrajectory;
use node_test_support::ANSWER_BUDGET;
use node_test_support::parameters::base::SMOOTHING_FREQUENCY_HZ;
use peppygen::fixtures::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::fixtures::exposed_actions::limb_motion::move_arm_joints;
use peppygen::fixtures::exposed_actions::{base_motion, lift_motion, limb_motion, postures};
use peppygen::fixtures::exposed_services::limb_motion::check_arm_move;
use robot_description::states;

use super::{MODEL, Node, Rig, params, steps_in, steps_ns};

/// The handle of a goal a test sent, as the rig waits for its end.
pub trait SentGoal {
    /// How a goal of the action ends.
    type Outcome;

    /// The goal's result, as a wait that fails names it.
    const RESULT: &'static str;

    /// The goal's outcome, its request open for `open` of real time.
    async fn outcome(&self, open: Duration) -> Self::Outcome;

    /// The reason `outcome` ends a goal of the action cancelled for; another
    /// end fails the test.
    fn cancelled_for(outcome: Self::Outcome) -> String;

    /// Cancel the goal, which runs. The node answers with the clock
    /// standing, once the goal has the cancel's signal, which the goal's
    /// loop reads on its next tick.
    async fn cancel(&self);
}

/// Each action `$action` of the contract `$contract` that the tests send:
/// its send on [`Node`], `$send`, which the node answers with the clock
/// standing, and its handle as a [`SentGoal`]. Written once here because the
/// generated actions carry distinct types with an identical surface.
macro_rules! actions {
    ($($send:ident: $contract:ident::$action:ident),* $(,)?) => {$(
        impl Node {
            pub async fn $send(
                &self,
                goal: &$contract::$action::GoalRequestData,
            ) -> $contract::$action::GoalHandle {
                $contract::$action::send_goal(
                    &self.harness,
                    goal,
                    peppygen::DEFAULT_FEEDBACK_BOUND,
                    ANSWER_BUDGET,
                )
                .await
                .expect(concat!(stringify!($action), " answers"))
            }
        }

        impl SentGoal for $contract::$action::GoalHandle {
            type Outcome = $contract::$action::ResultOutcome;

            const RESULT: &'static str = concat!("the ", stringify!($action), "'s result");

            async fn outcome(&self, open: Duration) -> Self::Outcome {
                self.get_result(open).await.expect("a result").outcome
            }

            fn cancelled_for(outcome: Self::Outcome) -> String {
                match outcome {
                    $contract::$action::ResultOutcome::Cancelled { reason, .. } => reason,
                    other => panic!(concat!("the ", stringify!($action), " ends cancelled: {:?}"), other),
                }
            }

            async fn cancel(&self) {
                let cancelled = self
                    .cancel_goal(ANSWER_BUDGET)
                    .await
                    .expect("the cancel answers");
                assert_eq!(
                    cancelled,
                    $contract::$action::CancelState::Signalled,
                    concat!("the cancel reaches a ", stringify!($action), " that runs")
                );
            }
        }
    )*};
}

actions! {
    send_drive: base_motion::drive_base,
    send_move: base_motion::move_base,
    send_arm: limb_motion::move_arm_joints,
    send_gripper: limb_motion::move_gripper,
    send_lift: lift_motion::move_lift,
    send_to_ready: postures::move_to_ready,
    send_to_home: postures::move_to_home,
}

/// How many steps a move of an arm or a gripper that a cancel ends replies
/// within, from the cancel's answer: the coordination loop reads the cancel
/// on its next tick and ends the move on it.
pub const LIMB_CANCEL_STEPS: u32 = 1;

/// A move the node runs: its goal, the stamp (ns) of its first command off
/// its start, and the time (ns) the node ends it by.
pub struct Moving<G> {
    pub goal: G,
    pub first_ns: i64,
    pub ends_by_ns: i64,
}

impl<G: SentGoal> Moving<G> {
    /// The move of `goal`, whose first command off its start is stamped
    /// `first_ns`, planned over `plan_s` (s) and settled within
    /// `settle_timeout_s` (s) of its planned end: the loop plans it on the
    /// tick before that command, so it ends within the two of that command.
    pub fn new(goal: G, first_ns: i64, plan_s: f64, settle_timeout_s: f64) -> Self {
        Self {
            goal,
            first_ns,
            ends_by_ns: first_ns + steps_ns(steps_in(plan_s + settle_timeout_s)),
        }
    }

    /// The move's outcome, the rig stepping at most to the time the node
    /// ends it by.
    pub async fn outcome(&self, rig: &mut Rig) -> G::Outcome {
        let steps = rig.world.steps_to(self.ends_by_ns);
        rig.outcome_within(steps, &self.goal).await
    }
}

/// The steps of the rig's clock that cover `count` steps of the base's
/// limiter.
pub fn limiter_steps(count: u32) -> u32 {
    count * steps_in(1.0 / SMOOTHING_FREQUENCY_HZ)
}

/// A velocity in the robot frame at the latest time: `linear_x` (m/s) ahead.
fn velocity(linear_x: f64) -> peppygen::exposed_actions::base_motion::drive_base::GoalVelocity {
    peppygen::exposed_actions::base_motion::drive_base::GoalVelocity {
        frame: None,
        timestamp: None,
        linear_velocity: [linear_x, 0.0, 0.0],
        angular_velocity: [0.0; 3],
    }
}

/// How long (s) a drive_base goal of the tests gives the base to rest.
pub const DRIVE_SETTLE_TIMEOUT_S: f64 = 1.0;

/// How long (s) a move_base goal of the tests gives the base to settle past
/// its planned end, and how near (m) its target the base settles.
pub const MOVE_SETTLE_TIMEOUT_S: f64 = 2.0;
pub const MOVE_POSITION_TOLERANCE_M: f64 = 0.02;

/// A drive_base goal at `linear_x` (m/s) ahead, held for `hold_duration_s`,
/// the base given [`DRIVE_SETTLE_TIMEOUT_S`] to rest.
pub fn drive_goal(linear_x: f64, hold_duration_s: f64) -> drive_base::GoalRequestData {
    drive_base::GoalRequestData {
        velocity: velocity(linear_x),
        hold_duration_s,
        settle_timeout_s: DRIVE_SETTLE_TIMEOUT_S,
    }
}

/// A move_base goal to `x` (m) ahead in the robot frame at the latest time,
/// as fast as the limits allow, within [`MOVE_POSITION_TOLERANCE_M`] and
/// 0.03 rad, settled within [`MOVE_SETTLE_TIMEOUT_S`].
pub fn move_ahead_goal(x: f64) -> move_base::GoalRequestData {
    move_base::GoalRequestData {
        target: peppygen::exposed_actions::base_motion::move_base::GoalTarget {
            frame: None,
            timestamp: None,
            position: [x, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
        duration_s: 0.0,
        settle_position_tolerance_m: MOVE_POSITION_TOLERANCE_M,
        settle_orientation_tolerance_rad: 0.03,
        settle_timeout_s: MOVE_SETTLE_TIMEOUT_S,
    }
}

/// How many steps a drive_base that a cancel or a stop ends replies within,
/// from the answer of the cancel or of the stop: the limiter's next step
/// finds the drive ended, and the drive has its settle timeout from that
/// step to rest (contracts-hub robot/base_motion.json5:14).
pub fn drive_stops_within() -> u32 {
    limiter_steps(1) + steps_in(DRIVE_SETTLE_TIMEOUT_S)
}

/// Step at the host's pace until the wheels took a setpoint that turns them:
/// what drives the base, a goal or a setpoint of its leader, reaches the
/// base's loop in real time, and each setpoint of the wheels reaches the rig
/// in real time.
pub async fn turning(rig: &mut Rig) {
    rig.pace_until("the base's loop turns the wheels", |world| {
        world.wheels.stands_off(&[0.0; 2])
    })
    .await;
}

/// The posture `state` of the arm `arm_name` of the platform.
fn posture(arm_name: &str, state: &str) -> Vec<f64> {
    robot_description::model(MODEL)
        .expect("the bundled platform")
        .description()
        .state(arm_name, state)
        .expect("each arm's posture")
        .to_vec()
}

/// The Home posture of the arm `arm_name` of the platform, where the rig
/// seeds its follower.
pub fn home(arm_name: &str) -> Vec<f64> {
    posture(arm_name, states::HOME)
}

/// The joints of the arm `arm_name` at the posture `state`.
pub fn joints_at(arm_name: &str, state: &str) -> [f64; 7] {
    posture(arm_name, state)
        .try_into()
        .expect("seven joints an arm")
}

/// The left arm's joints at Ready.
pub fn left_ready() -> [f64; 7] {
    joints_at("left_arm", states::READY)
}

/// How far (rad) a settled arm joint stands from its target.
pub const ARM_SETTLE_TOLERANCE_RAD: f64 = 0.05;

/// How long (s) an arm move of the tests may take to settle past its planned
/// end, where a test names no other.
pub const ARM_SETTLE_TIMEOUT_S: f64 = 5.0;

/// A move_arm_joints goal of the left arm to `target` over `duration_s`,
/// settled within [`ARM_SETTLE_TOLERANCE_RAD`] by `settle_timeout_s` past
/// its planned end, with no contact check.
pub fn left_arm_goal(
    target: [f64; 7],
    duration_s: f64,
    settle_timeout_s: f64,
) -> move_arm_joints::GoalRequestData {
    move_arm_joints::GoalRequestData {
        arm_name: "left_arm".to_string(),
        joint_positions: target,
        duration_s,
        settle_tolerances_rad: [ARM_SETTLE_TOLERANCE_RAD; 7],
        settle_timeout_s,
        contact_gap_m: 0.0,
    }
}

/// A move_arm_joints goal of the left arm to Ready over `duration_s`.
pub fn left_arm_to_ready(duration_s: f64) -> move_arm_joints::GoalRequestData {
    left_arm_goal(left_ready(), duration_s, ARM_SETTLE_TIMEOUT_S)
}

/// How long (s) the node plans the left arm's move of `goal` over from
/// `from`, the joints its command stands at: the goal's duration, or the
/// time the joints' limits of the rig's parameters take when that is longer,
/// as arm_control_core's planner times a joint move. The trajectory's start
/// is any instant: its duration alone is read.
pub fn left_arm_plan_s(from: &[f64], goal: &move_arm_joints::GoalRequestData) -> f64 {
    let limits = params();
    let from: [f64; 7] = from.try_into().expect("seven joints an arm");
    JointTrajectory::through(
        &[from, goal.joint_positions],
        &[
            limits.max_joint_velocity_rad_s_1,
            limits.max_joint_velocity_rad_s_2,
            limits.max_joint_velocity_rad_s_3,
            limits.max_joint_velocity_rad_s_4,
            limits.max_joint_velocity_rad_s_5,
            limits.max_joint_velocity_rad_s_6,
            limits.max_joint_velocity_rad_s_7,
        ],
        &[
            limits.max_joint_acceleration_rad_s2_1,
            limits.max_joint_acceleration_rad_s2_2,
            limits.max_joint_acceleration_rad_s2_3,
            limits.max_joint_acceleration_rad_s2_4,
            limits.max_joint_acceleration_rad_s2_5,
            limits.max_joint_acceleration_rad_s2_6,
            limits.max_joint_acceleration_rad_s2_7,
        ],
        Duration::from_secs_f64(goal.duration_s),
        Instant::now(),
    )
    .clock()
    .duration()
    .as_secs_f64()
}

/// Send `goal`, a move of the left arm that the node accepts, and step at
/// the host's pace until the arm's first command off its start: the loop
/// plans the move on the tick that takes its goal, a tick the host picks,
/// and sends that command on the next. The move runs over
/// [`left_arm_plan_s`].
pub async fn start_left_arm_move(
    rig: &mut Rig,
    goal: &move_arm_joints::GoalRequestData,
) -> Moving<move_arm_joints::GoalHandle> {
    let from = rig.world.left_arm.stands().to_vec();
    let sent = rig.node.send_arm(goal).await;
    assert!(sent.refusal.is_none(), "{:?}", sent.refusal);
    let first_ns = rig
        .pace_until("the left arm's first command off its start", |world| {
            world.left_arm.stands_off(&from)
        })
        .await;
    Moving::new(
        sent,
        first_ns,
        left_arm_plan_s(&from, goal),
        goal.settle_timeout_s,
    )
}

/// The outcome of a move of the left arm of `goal`, which the node accepts
/// ([`start_left_arm_move`], [`Moving::outcome`]).
pub async fn left_arm_outcome(
    rig: &mut Rig,
    goal: &move_arm_joints::GoalRequestData,
) -> move_arm_joints::ResultOutcome {
    start_left_arm_move(rig, goal).await.outcome(rig).await
}

/// check_arm_move's answer to a plan check of the left arm, a move of its
/// grasp point to (0.5, 0.2, 1.0) m in the robot frame over 1 s: the node
/// refuses it with the clock standing while the arm's readiness refuses a
/// move, as a stale arm's does, and the coordination loop answers it on a
/// tick otherwise, so the rig steps at the host's pace until the node
/// answers.
pub async fn check_the_left_arm(rig: &mut Rig) -> peppygen::Result<check_arm_move::Response> {
    use peppygen::exposed_services::limb_motion::check_arm_move::CheckArmMoveTarget;
    let check = check_arm_move::RequestData {
        arm_name: "left_arm".to_string(),
        target: CheckArmMoveTarget {
            frame: None,
            timestamp: None,
            position: [0.5, 0.2, 1.0],
            orientation: None,
        },
        duration_s: 1.0,
    };
    rig.pace_until_the_node_answers("check_arm_move's answer", async |harness, open| {
        check_arm_move::poll(harness, &check, open).await
    })
    .await
}
