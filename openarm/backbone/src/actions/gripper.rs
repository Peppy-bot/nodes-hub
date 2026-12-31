//! The generated move_gripper endpoint.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use arm_control_core::actions::gripper::GripperGoal;
use arm_control_core::actions::{
    Admission,
    gripper::{GripperFields, admit_gripper},
};
use arm_control_core::fleet::FleetHold;
use arm_control_core::robot::ARMS;
use arm_control_core::streams::Leaders;
use control_core::move_slot::MoveSlot;
use peppygen::exposed_actions::limb_motion::move_gripper;
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use tokio::sync::mpsc;
use tracing::error;

use crate::failure::refusal;
use crate::fleet::confirmed;

pub async fn run_move_gripper(
    runner: Arc<NodeRunner>,
    fleet: FleetHold,
    goal_txs: PerArm<mpsc::Sender<GripperGoal>, ARMS>,
    move_slots: PerArm<MoveSlot, ARMS>,
    fresh: PerArm<Arc<AtomicBool>, ARMS>,
    leaders: Leaders,
) -> Result<()> {
    let mut handle = move_gripper::ActionHandle::expose(&runner).await?;
    loop {
        let (admitted, ctx) = control_core::next_goal!(handle, move_gripper, |d| admit_gripper(
            GripperFields {
                gripper_name: &d.gripper_name,
                opening: d.opening,
                max_effort: d.max_effort,
                settle_timeout_s: d.settle_timeout_s,
            },
            || confirmed(&fleet, &runner),
            Admission {
                fresh: &fresh,
                leaders: &leaders,
                move_slots: &move_slots
            }
        )
        .map_err(refusal));
        let (arm, goal) = admitted.into_goal(crate::goals::Context(ctx));
        if goal_txs[arm].send(goal).await.is_err() {
            error!("move_gripper: coordinator channel closed");
            return Ok(());
        }
    }
}
