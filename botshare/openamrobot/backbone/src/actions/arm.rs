use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::motion::Motion;
use arm_control_core::actions::{
    Admission,
    arm::{
        CartesianFields, JointFields, PlanFields, TargetFields, admit_cartesian, admit_joints,
        check_plan,
    },
};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::planner::{Goal, PlanCheck};
use arm_control_core::robot::ARMS;
use arm_control_core::streams::Leaders;
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::Placer;
use control_core::serving;
use peppygen::exposed_actions::limb_motion::{move_arm, move_arm_joints};
use peppygen::exposed_services::limb_motion::check_arm_move;
use peppygen::{NodeRunner, Result};
use peppylib::runtime::CancellationToken;
use robot_description::PerArm;
use srs_model::{ARM_DOF, Limit};
use tokio::sync::mpsc;
use tracing::error;

use crate::failure::{refusal, target_failure};

pub async fn run_move_arm_joints(
    runner: Arc<NodeRunner>,
    motion: Motion,
    goal_txs: PerArm<mpsc::Sender<Goal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    fresh: PerArm<Arc<AtomicBool>, ARMS>,
    leaders: Leaders,
    limits: PerArm<[Limit; ARM_DOF], ARMS>,
) -> Result<()> {
    let mut handle = move_arm_joints::ActionHandle::expose(&runner).await?;
    loop {
        let (admitted, ctx) = control_core::next_goal!(handle, move_arm_joints, |d| motion
            .arm_goal(&runner, || admit_joints(
                JointFields {
                    arm_name: &d.arm_name,
                    joint_positions: d.joint_positions,
                    duration_s: d.duration_s,
                    settle_tolerances_rad: d.settle_tolerances_rad,
                    settle_timeout_s: d.settle_timeout_s,
                    contact_gap_m: d.contact_gap_m,
                },
                &limits,
                || motion.fleet.confirm(&runner),
                Admission {
                    fresh: &fresh,
                    leaders: &leaders,
                    move_slots: &move_slots
                }
            )
            .map_err(refusal)));
        let (arm, goal) = admitted.into_goal(crate::goals::Context(ctx));
        if goal_txs[arm].send(goal).await.is_err() {
            error!("move_arm_joints: coordinator channel closed");
            return Ok(());
        }
    }
}

macro_rules! plan_fields {
    ($placer:ident, $d:ident) => {
        PlanFields {
            arm_name: &$d.arm_name,
            target: TargetFields {
                frame: $placer.frame_of($d.target.frame.as_deref()),
                timestamp: $d.target.timestamp,
                position: $d.target.position,
                orientation: $d.target.orientation,
            },
            duration_s: $d.duration_s,
        }
    };
}

pub async fn run_move_arm(
    runner: Arc<NodeRunner>,
    motion: Motion,
    placer: Arc<Placer>,
    goal_txs: PerArm<mpsc::Sender<Goal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    fresh: PerArm<Arc<AtomicBool>, ARMS>,
    leaders: Leaders,
) -> Result<()> {
    let mut handle = move_arm::ActionHandle::expose(&runner).await?;
    loop {
        let (admitted, ctx) =
            control_core::next_goal!(handle, move_arm, |d| motion.arm_goal(&runner, || {
                admit_cartesian(
                    CartesianFields {
                        plan: plan_fields!(placer, d),
                        settle_position_tolerance_m: d.settle_position_tolerance_m,
                        settle_orientation_tolerance_rad: d.settle_orientation_tolerance_rad,
                        settle_timeout_s: d.settle_timeout_s,
                        contact_gap_m: d.contact_gap_m,
                    },
                    runner.cancellation_token().cancelled(),
                    &placer,
                    || motion.fleet.confirm(&runner),
                    Admission {
                        fresh: &fresh,
                        leaders: &leaders,
                        move_slots: &move_slots,
                    },
                )
                .map_err(|f| target_failure(f, move_arm::FailureKind::parse))
            }));
        let (arm, goal) = admitted.into_goal(crate::goals::Context(ctx));
        if goal_txs[arm].send(goal).await.is_err() {
            error!("move_arm: coordinator channel closed");
            return Ok(());
        }
    }
}

pub async fn run_check_arm_move(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    motion: Motion,
    placer: Arc<Placer>,
    requests: mpsc::Sender<CoordinatorRequest>,
    fresh: PerArm<Arc<AtomicBool>, ARMS>,
    leaders: Leaders,
) {
    serving::serve("check_arm_move", token.cancelled(), || {
        check_arm_move::handle_requests(&runner, |req| {
            motion.check_arm(&runner).map_err(|failure| {
                let (kind, message) = refusal(failure);
                check_arm_move::Failure::new(kind, message)
            })?;
            let d = &req.data;
            check_plan(
                plan_fields!(placer, d),
                runner.cancellation_token().cancelled(),
                || motion.fleet.confirm(&runner),
                &placer,
                &requests,
                &fresh,
                &leaders,
            )
            .map(|checked| match checked {
                PlanCheck::Reachable(duration) => {
                    check_arm_move::Response::new(true, String::new(), duration.as_secs_f64())
                }
                PlanCheck::Unreachable(reason) => check_arm_move::Response::new(false, reason, 0.0),
            })
            .map_err(|f| {
                let (kind, message) = target_failure(f, check_arm_move::FailureKind::parse);
                check_arm_move::Failure::new(kind, message)
            })
        })
    })
    .await;
}
