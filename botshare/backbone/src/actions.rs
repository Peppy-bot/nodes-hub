//! The base_motion actions: each goal is parsed off the wire and refused with
//! `rejected` for a value the base does not take, placed by the robot's tree
//! and refused with the lookup's failure kind where the tree cannot place it,
//! held to the floor plane and the base's limits, then admitted against the
//! base's state ([`BaseStatus::admit`]), after a check of the daemon while
//! the halt gate reads the stack halted (`control_core::confirm_fleet_halt!`),
//! and handed with its claim on the base to the control loop, which runs it
//! and ends it.

use std::sync::Arc;

use base_control_core::config::BaseConfig;
use base_control_core::control::AcceptedGoal;
use base_control_core::failure::TargetFailure;
use base_control_core::goal::{
    self, DriveGoal, DriveRequest, MoveGoal, MoveRequest, Target, Velocity,
};
use base_control_core::status::Admitted;
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::Placer;
use control_core::sync::wait_for;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;
use tracing::error;

use crate::clock;
use crate::failure::Member;
use crate::port::{BaseStatus, Drive, Event, Move};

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

/// The goal's request parsed and placed by `place`, then the base's move slot
/// claimed for it, or the refusal. The odometry the robot's tree places by is
/// read before the placement, and the goal is admitted on it: the control
/// loop fails a goal whose odometry started over since
/// ([`BaseStatus::odometry_start`]). While the halt gate reads the stack
/// halted, the daemon is asked on `runner` before the admission reads the
/// gate.
fn admit<R>(
    place: impl FnOnce() -> std::result::Result<R, TargetFailure>,
    runner: &NodeRunner,
    status: &BaseStatus,
    slot: &MoveSlot,
) -> std::result::Result<(R, Admitted), TargetFailure> {
    let placed_by = status.odometry_start();
    let request = place()?;
    if status.remember_hold() {
        let _edge = wait_for(control_core::confirm_fleet_halt!(*runner, status.gate()));
    }
    let admitted = status.admit(clock::now_ns(), placed_by, slot)?;
    Ok((request, admitted))
}

/// Expose the action `$action` as `$fn_name`: parse and place each goal with
/// `$parse`, admit it, and hand it to the control loop as
/// `AcceptedGoal::$variant`.
/// Written once here because the two generated action modules carry
/// distinct types with an identical surface.
macro_rules! goal_runner {
    ($fn_name:ident, $action:ident, $parse:expr, $variant:ident) => {
        pub async fn $fn_name(
            runner: Arc<NodeRunner>,
            config: Arc<BaseConfig>,
            placer: Arc<Placer>,
            status: BaseStatus,
            slot: MoveSlot,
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
                    admit(|| parse(data, &config, &placer), &runner, &status, &slot).map_err(
                        |refusal| {
                            let (Member(kind), message) = refusal
                                .for_member(|name| $action::FailureKind::parse(name).map(Member));
                            (kind, message)
                        },
                    )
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::f64::consts::FRAC_PI_2;
    use std::time::{Duration, SystemTime};

    use base_control_core::transforms::robot_frame;
    use control_core::node_clock::NodeClock;
    use control_core::robot_tree::RobotTree;
    use frame_tree::arithmetic::quaternion_of_yaw;
    use frame_tree::{Publisher, StaticMessage, TransformRecord};

    use crate::parameters::params;

    // A drive_base velocity in a frame turned a quarter turn about +z from the
    // robot frame is placed in the robot frame before the base's limits judge
    // it: 0.1 m/s along that frame's -y is 0.1 m/s ahead, and its turn about z
    // keeps its rate. The placement waits on the runtime as the generated
    // decider's does, on a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drive_in_a_turned_frame_is_placed_in_the_robot_frame() {
        let tree =
            RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
        let initializer = Publisher {
            core_node: "core".to_owned(),
            instance_id: "initializer".to_owned(),
        };
        let turned = StaticMessage {
            transforms: vec![TransformRecord::new(
                "base_footprint",
                "turned",
                [0.2, 0.0, 0.3],
                quaternion_of_yaw(FRAC_PI_2),
            )],
        };
        tree.take_static(&initializer, &turned)
            .expect("the turned frame");
        let placer = Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO);
        let config = crate::config::parse(&params())
            .expect("the rig's parameters")
            .configure("botshare_base", SystemTime::UNIX_EPOCH)
            .expect("the bundled base");
        let data = drive_base::GoalRequestData {
            velocity: drive_base::GoalVelocity {
                frame: Some("turned".to_owned()),
                timestamp: None,
                linear_velocity: [0.0, -0.1, 0.0],
                angular_velocity: [0.0, 0.0, 0.2],
            },
            hold_duration_s: 1.0,
            settle_timeout_s: 1.0,
        };
        let request = drive(&data, &config, &placer).expect("a drive in the turned frame");
        let velocity = request.velocity();
        assert!(
            (velocity.linear_x() - 0.1).abs() < 1e-12
                && velocity.linear_y() == 0.0
                && (velocity.angular_z() - 0.2).abs() < 1e-12,
            "{velocity:?}"
        );
    }
}
