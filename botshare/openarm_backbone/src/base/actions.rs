//! The base_motion actions: each goal's generated request goes to
//! base_control_core's goal, which parses it off the wire, places it by the
//! robot's tree, holds it to the floor plane and the base's limits, and admits
//! it against the base's state ([`goal::admit`]), each refusal in its failure
//! kind; an admitted goal goes with its claim on the base to the control loop,
//! which runs it and ends it.

use std::sync::Arc;

use base_control_core::config::BaseConfig;
use base_control_core::control::{AcceptedGoal, Event};
use base_control_core::failure::TargetFailure;
use base_control_core::goal::{
    self, DriveGoal, DriveRequest, GoalTarget, GoalVelocity, MoveGoal, MoveRequest,
};
use base_control_core::status::BaseStatus;
use control_core::move_slot::MoveSlot;
use control_core::robot_tree::Placer;
use control_core::sync::lock_ignoring_poison;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};
use peppygen::{NodeRunner, Result};
use tokio::sync::mpsc;
use tracing::error;

use crate::base::port::Port;
use crate::clock;
use crate::generated::Generated;

/// A drive_base goal off the wire, its fields as base_control_core parses
/// them, field for field, placed by `placer` and held to the base's limits
/// ([`goal::drive`]).
fn drive(
    data: &drive_base::GoalRequestData,
    config: &BaseConfig,
    placer: &Placer,
) -> std::result::Result<DriveRequest, TargetFailure> {
    let velocity = &data.velocity;
    let request = DriveGoal {
        velocity: GoalVelocity {
            frame: velocity.frame.clone(),
            timestamp: velocity.timestamp,
            linear_velocity: velocity.linear_velocity,
            angular_velocity: velocity.angular_velocity,
        },
        hold_duration_s: data.hold_duration_s,
        settle_timeout_s: data.settle_timeout_s,
    };
    goal::drive(&request, config, placer)
}

/// A move_base goal off the wire, its fields as base_control_core parses
/// them, field for field, placed by `placer`, held to the floor plane and
/// planned ([`goal::movement`]).
fn movement(
    data: &move_base::GoalRequestData,
    config: &BaseConfig,
    placer: &Placer,
) -> std::result::Result<MoveRequest, TargetFailure> {
    let target = &data.target;
    let request = MoveGoal {
        target: GoalTarget {
            frame: target.frame.clone(),
            timestamp: target.timestamp,
            position: target.position,
            orientation: target.orientation,
        },
        duration_s: data.duration_s,
        settle_position_tolerance_m: data.settle_position_tolerance_m,
        settle_orientation_tolerance_rad: data.settle_orientation_tolerance_rad,
        settle_timeout_s: data.settle_timeout_s,
    };
    goal::movement(&request, config, placer)
}

/// Expose the action `$action` as `$fn_name`: parse and place each goal with
/// `$parse`, admit it, and hand it to the control loop as
/// `AcceptedGoal::$variant`, its generated context behind base_control_core's
/// context traits ([`Generated`]).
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
            events: mpsc::Sender<Event<Port>>,
        ) -> Result<()> {
            let parse: fn(
                &$action::GoalRequestData,
                &BaseConfig,
                &Placer,
            ) -> std::result::Result<_, TargetFailure> = $parse;
            let mut handle = $action::ActionHandle::expose(&runner).await?;
            loop {
                // The admitted request and claim pass out of the decider,
                // which the generated handle calls once per goal.
                let admitted = std::sync::Mutex::new(None);
                let accepted = handle
                    .handle_goal_next_request(|request| {
                        Ok(
                            match goal::admit(
                                || parse(&request.data, &config, &placer),
                                &status,
                                &slot,
                                clock::now_ns,
                            ) {
                                Ok(goal) => {
                                    *lock_ignoring_poison(&admitted) = Some(goal);
                                    $action::GoalDecision::accept()
                                }
                                Err(refusal) => {
                                    let (kind, message) =
                                        refusal.for_member($action::FailureKind::parse);
                                    $action::GoalDecision::refuse(kind, message)
                                }
                            },
                        )
                    })
                    .await?;
                let Some(ctx) = accepted else { return Ok(()) };
                let (request, claim) = lock_ignoring_poison(&admitted)
                    .take()
                    .expect("the decider keeps the goal it accepts");
                let goal = AcceptedGoal::$variant {
                    request,
                    ctx: Box::new(Generated(ctx)),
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

    use base_control_core::config::BaseParameters;
    use base_control_core::transforms::robot_frame;
    use control_core::node_clock::NodeClock;
    use control_core::robot_tree::RobotTree;
    use frame_tree::arithmetic::quaternion_of_yaw;
    use frame_tree::{Publisher, StaticMessage, TransformRecord};

    use crate::config::base_params;
    use crate::test_rig::{MODEL, params};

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
        let config = BaseParameters::parse(&base_params(&params()))
            .expect("the rig's parameters")
            .configure(MODEL, SystemTime::UNIX_EPOCH)
            .expect("the platform's base");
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
        let velocity = request.velocity;
        assert!(
            (velocity.linear_x() - 0.1).abs() < 1e-12
                && velocity.linear_y() == 0.0
                && (velocity.angular_z() - 0.2).abs() < 1e-12,
            "{velocity:?}"
        );
    }
}
