//! The generated move_to_ready and move_to_home endpoints.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use arm_control_core::actions::gripper::GripperGoal;
use arm_control_core::actions::postures::{Limbs, admit_posture};
use arm_control_core::coordinator::CoordinatorRequest;
use arm_control_core::fleet::FleetHold;
use arm_control_core::planner::Goal;
use arm_control_core::robot::ARMS;
use peppygen::exposed_actions::postures::{move_to_home, move_to_ready};
use peppygen::{NodeRunner, Result};
use robot_description::PerArm;
use srs_model::JointVec;
use tokio::sync::mpsc;
use tracing::error;

use crate::failure::{member_kind, refusal};
use crate::fleet::confirmed;

// The two generated action modules give each posture a distinct grasp point type.
macro_rules! posture_runner {
    ($fn_name:ident, $action:ident, $grasp_point:ident) => {
        #[expect(
            clippy::too_many_arguments,
            reason = "one input per producer the action reads, wired once in node.rs"
        )]
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            fleet: FleetHold,
            arms: Limbs<Goal>,
            posture: PerArm<JointVec, ARMS>,
            arms_fresh: PerArm<Arc<AtomicBool>, ARMS>,
            grippers: Option<Limbs<GripperGoal>>,
            requests: mpsc::Sender<CoordinatorRequest>,
            robot_frame: &'static str,
        ) -> Result<()> {
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                let (claims, ctx) = control_core::next_goal!(handle, $action, |d| admit_posture(
                    d.duration_s,
                    || confirmed(&fleet, &runner),
                    &arms,
                    &arms_fresh,
                    grippers.as_ref(),
                    arms.leaders.clock.monotonic(),
                )
                .map_err(refusal));
                let ctx = crate::goals::Context(ctx);
                let ended = match claims
                    .run(stringify!($action), &ctx, &arms, &posture, &requests)
                    .await
                {
                    Err(failure) => ctx.0.fail(member_kind(failure.kind), failure.message).await,
                    Ok((cancelled, poses)) => {
                        let points = poses
                            .grasp_points
                            .into_iter()
                            .map(|(position, orientation)| $action::$grasp_point {
                                position,
                                orientation,
                            })
                            .collect();
                        crate::goals::complete!(
                            ctx.0,
                            cancelled,
                            robot_frame.to_owned(),
                            poses.timestamp,
                            poses.arm_names,
                            points
                        )
                    }
                };
                if let Err(e) = ended {
                    error!("{}: end: {e}", stringify!($action));
                }
            }
        }
    };
}

posture_runner!(
    run_move_to_ready,
    move_to_ready,
    MoveToReadyResultGraspPointsItem
);
posture_runner!(
    run_move_to_home,
    move_to_home,
    MoveToHomeResultGraspPointsItem
);
