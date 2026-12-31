use std::sync::Arc;

use crate::motion::Motion;
use base_control_core::config::BaseConfig;
use base_control_core::control::AcceptedGoal;
use base_control_core::failure::TargetFailure;
use base_control_core::goal::{
    self, DriveGoal, DriveRequest, MoveGoal, MoveRequest, Target, Velocity,
};
use base_control_core::status::Admitted;
use control_core::robot_tree::Placer;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;
use tracing::error;

use super::failure::Member;
use super::port::{Drive, Event, Move};
use crate::clock;

fn drive(
    data: &drive_base::GoalRequestData,
    config: &BaseConfig,
    placer: &Placer,
) -> std::result::Result<DriveRequest, TargetFailure> {
    let velocity = &data.velocity;
    goal::drive(
        &DriveGoal {
            velocity: Velocity {
                frame: velocity.frame.clone(),
                timestamp: velocity.timestamp,
                linear_velocity: velocity.linear_velocity,
                angular_velocity: velocity.angular_velocity,
            },
            hold_duration_s: data.hold_duration_s,
            settle_timeout_s: data.settle_timeout_s,
        },
        config,
        placer,
    )
}

fn movement(
    data: &move_base::GoalRequestData,
    config: &BaseConfig,
    placer: &Placer,
) -> std::result::Result<MoveRequest, TargetFailure> {
    let target = &data.target;
    goal::movement(
        &MoveGoal {
            target: Target {
                frame: target.frame.clone(),
                timestamp: target.timestamp,
                position: target.position,
                orientation: target.orientation,
            },
            duration_s: data.duration_s,
            settle_timeout_s: data.settle_timeout_s,
            settle_position_tolerance_m: data.settle_position_tolerance_m,
            settle_orientation_tolerance_rad: data.settle_orientation_tolerance_rad,
        },
        config,
        placer,
    )
}

fn admit<R>(
    place: impl FnOnce() -> std::result::Result<R, TargetFailure>,
    runner: &NodeRunner,
    motion: &Motion,
) -> std::result::Result<(R, Admitted), TargetFailure> {
    let status = &motion.fleet.base;
    let placed_by = status.odometry_start();
    let request = place()?;
    motion.fleet.confirm(runner);
    motion.refresh_drive();
    let admitted = status.admit(clock::now_ns(), placed_by, &motion.base_slot)?;
    Ok((request, admitted))
}

macro_rules! goal_runner {
    ($fn_name:ident, $action:ident, $parse:expr, $variant:ident) => {
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            config: Arc<BaseConfig>,
            placer: Arc<Placer>,
            motion: Motion,
            events: mpsc::Sender<Event>,
        ) -> Result<()> {
            let parse: fn(
                &$action::GoalRequestData,
                &BaseConfig,
                &Placer,
            ) -> std::result::Result<_, TargetFailure> = $parse;
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                let ((request, claim), ctx) = control_core::next_goal!(handle, $action, |data| {
                    admit(|| parse(data, &config, &placer), &runner, &motion).map_err(|refusal| {
                        let (Member(kind), message) = refusal
                            .for_member(|name| $action::FailureKind::parse(name).map(Member));
                        (kind, message)
                    })
                });
                let goal = AcceptedGoal::$variant {
                    request,
                    ctx: Box::new($variant(ctx)),
                    claim,
                };
                if events.send(Event::Goal(goal)).await.is_err() {
                    error!("{}: the control loop is not running", stringify!($action));
                    return Ok(());
                }
            }
        }
    };
}

goal_runner!(run_drive_base, drive_base, drive, Drive);
goal_runner!(run_move_base, move_base, movement, Move);
