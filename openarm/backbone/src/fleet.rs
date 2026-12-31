//! Connect the fleet listing and move checks to the arm coordinator.

use std::sync::Arc;

use arm_control_core::fleet::FleetHold;
use control_core::halt::HaltState;
use control_core::sync::wait_for;
use peppygen::NodeRunner;

pub fn confirmed(hold: &FleetHold, runner: &NodeRunner) -> HaltState {
    let gate = hold.gate();
    hold.send(wait_for(control_core::confirm_fleet_halt!(runner, gate)));
    gate.state()
}

/// The follow of the fleet into `hold`'s gate until the node stops
/// (`control_core::follow_fleet_changes!`), which sends each start and end
/// of the hold to the loop, or the refusal of a second follow of the gate.
pub fn follow(
    runner: Arc<NodeRunner>,
    hold: FleetHold,
) -> peppygen::Result<impl Future<Output = ()> + Send + use<>> {
    let gate = hold.gate().clone();
    control_core::follow_fleet_changes!(runner, gate, move |edge| {
        hold.send(edge);
        std::future::ready(())
    })
}
