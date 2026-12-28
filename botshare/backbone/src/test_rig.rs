//! The base the unit tests run on: the parameters of the harness rig's base
//! (tests/helpers/parameters.rs), and its axes; botshare_sim's axes; the halt
//! gate of a stack that is not halted; and the turn of a writer.

#[path = "../tests/helpers/parameters.rs"]
mod parameters;
pub use parameters::*;

use std::sync::Arc;
use std::time::Duration;

use control_core::halt::{FeedEvent, HaltGate, HaltReading};
use control_core::node_clock::NodeClock;
use control_core::robot_tree::{Placer, RobotTree};
use peppygen::Turn;
use peppylib::testing::MockTurns;

use crate::config::{AxisSpec, BaseAxes, SlowestSpeeds};
use crate::move_control::MoveAxes;
use crate::transforms::robot_frame;

/// A halt gate that read a listing of the fleet at revision 1, the stack
/// not halted: the base moves.
pub fn clear_gate() -> HaltGate {
    let gate = HaltGate::default();
    let _ = gate.follow(FeedEvent::Listing(HaltReading {
        revision: 1,
        halted_by: None,
    }));
    gate
}

/// The turn of a writer of drive_link, which goes on for as long as the test.
pub fn active_turn() -> Turn {
    tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime")
        .block_on(MockTurns::default().start("writer"))
}

/// A placer in the robot frame on an empty robot's tree on the wall clock,
/// which places a value in the robot frame as it is given.
pub fn placer() -> Placer {
    let tree =
        RobotTree::new(Duration::from_secs(10), NodeClock::wall()).expect("a window above 0");
    Placer::new(Arc::new(tree), robot_frame(), Duration::ZERO)
}

pub const AXES: BaseAxes = BaseAxes {
    linear: AxisSpec {
        min_velocity: -MAX_LINEAR_SPEED_M_S,
        max_velocity: MAX_LINEAR_SPEED_M_S,
        max_acceleration: LINEAR_ACCELERATION_M_S2,
        max_deceleration: LINEAR_DECELERATION_M_S2,
        deadband: LINEAR_DEADBAND_M_S,
    },
    angular: AxisSpec {
        min_velocity: -MAX_ANGULAR_SPEED_RAD_S,
        max_velocity: MAX_ANGULAR_SPEED_RAD_S,
        max_acceleration: ANGULAR_ACCELERATION_RAD_S2,
        max_deceleration: ANGULAR_DECELERATION_RAD_S2,
        deadband: ANGULAR_DEADBAND_RAD_S,
    },
};

/// `axes` as move_base plans and steers along them, floored at the rig's
/// slowest turn rate and drive speeds, under the rig's limiter.
pub fn move_axes(axes: &BaseAxes) -> MoveAxes {
    let slowest = SlowestSpeeds {
        turn_rate: MIN_TURN_RATE_RAD_S,
        forward: MIN_FORWARD_SPEED_M_S,
        backward: MIN_BACKWARD_SPEED_M_S,
    };
    axes.move_axes(slowest, 1.0 / SMOOTHING_FREQUENCY_HZ)
}

/// botshare_sim's limits (launchers-hub botshare/fragments/botshare_sim.json5),
/// whose floors lie above one step of the deceleration.
pub const BOTSHARE_SIM_AXES: BaseAxes = BaseAxes {
    linear: AxisSpec {
        min_velocity: -0.2,
        max_velocity: 0.2,
        max_acceleration: 1.0,
        max_deceleration: 2.5,
        deadband: 0.0,
    },
    angular: AxisSpec {
        min_velocity: -0.5,
        max_velocity: 0.5,
        max_acceleration: 3.0,
        max_deceleration: 3.0,
        deadband: 0.0,
    },
};

/// botshare_sim's floors: Spin's min_rotational_vel and DriveOnHeading's
/// minimum_speed each way.
pub const BOTSHARE_SIM_SLOWEST: SlowestSpeeds = SlowestSpeeds {
    turn_rate: 0.4,
    forward: 0.1,
    backward: 0.1,
};

/// [`BOTSHARE_SIM_AXES`] as move_base plans and steers along them, floored as
/// botshare_sim floors them, under its limiter's rate, which is the rig's.
pub fn botshare_sim_move_axes() -> MoveAxes {
    BOTSHARE_SIM_AXES.move_axes(BOTSHARE_SIM_SLOWEST, 1.0 / SMOOTHING_FREQUENCY_HZ)
}

/// The rig's parameters with the limits of `axes` and the floors `slowest`.
pub fn params_with(axes: &BaseAxes, slowest: SlowestSpeeds) -> peppygen::Parameters {
    use peppygen::parameters::{angular_limits::AngularLimits, linear_limits::LinearLimits};
    let rig = params();
    let BaseAxes { linear, angular } = *axes;
    peppygen::Parameters {
        linear_limits: LinearLimits {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
            ..rig.linear_limits
        },
        angular_limits: AngularLimits {
            min_rate: angular.min_velocity,
            max_rate: angular.max_velocity,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
        },
        min_turn_rate_rad_s: slowest.turn_rate,
        min_forward_speed_m_s: slowest.forward,
        min_backward_speed_m_s: slowest.backward,
        ..rig
    }
}
