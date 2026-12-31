//! The generated execute_joint_path endpoint.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use arm_control_core::actions::{
    Admission,
    path::{PathArm, PathFields, admit_path},
};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::fleet::FleetHold;
use arm_control_core::robot::ARMS;
use arm_control_core::streams::Leaders;
use control_core::move_slot::MoveSlot;
use peppygen::exposed_actions::limb_motion::execute_joint_path::{
    self, ExecuteJointPathResultArmsItem,
};
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use srs_model::{ARM_DOF, Limit};
use tokio::sync::mpsc;
use tracing::error;

use crate::failure::{Member, refusal};
use crate::fleet::confirmed;

/// One task per accepted path lets the other arm start a separate path.
pub async fn run_execute_joint_path(
    runner: Arc<NodeRunner>,
    fleet: FleetHold,
    move_slots: PerArm<MoveSlot, ARMS>,
    fresh: PerArm<Arc<AtomicBool>, ARMS>,
    leaders: Leaders,
    limits: PerArm<[Limit; ARM_DOF], ARMS>,
    requests: mpsc::Sender<CoordinatorRequest>,
) -> Result<()> {
    let mut handle = execute_joint_path::ActionHandle::expose(&runner).await?;
    loop {
        let (admitted, ctx) = control_core::next_goal!(handle, execute_joint_path, |d| {
            let arms = d
                .arms
                .iter()
                .map(|arm| PathArm {
                    arm_name: &arm.arm_name,
                    waypoints: arm
                        .waypoints
                        .iter()
                        .map(|waypoint| waypoint.joint_positions),
                    expected_start_joint_positions: arm.expected_start_joint_positions.as_deref(),
                    settle_tolerances_rad: arm.settle_tolerances_rad,
                })
                .collect();
            admit_path(
                PathFields {
                    arms,
                    duration_s: d.duration_s,
                    settle_timeout_s: d.settle_timeout_s,
                    contact_gap_m: d.contact_gap_m,
                },
                &limits,
                || confirmed(&fleet, &runner),
                Admission {
                    fresh: &fresh,
                    leaders: &leaders,
                    move_slots: &move_slots,
                },
            )
            .map_err(refusal)
        });
        let ctx = crate::goals::Context(ctx);
        let requests = requests.clone();
        tokio::spawn(async move {
            let ended = match admitted.run(&requests, &ctx).await {
                Err(failure) => {
                    let (Member(kind), message) = failure.for_member();
                    ctx.0.fail(kind, message).await
                }
                Ok(result) => {
                    let arms = result
                        .arms
                        .into_iter()
                        .map(|arm| ExecuteJointPathResultArmsItem {
                            arm_name: arm.arm_name,
                            final_joint_positions: arm.final_joint_positions,
                            ended_on_contact: arm.ended_on_contact,
                        })
                        .collect();
                    crate::goals::complete!(ctx.0, result.cancelled, arms, result.action_time)
                }
            };
            if let Err(e) = ended {
                error!("execute_joint_path: end: {e}");
            }
        });
    }
}
