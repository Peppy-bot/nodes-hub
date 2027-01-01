use std::sync::Arc;

use arm_control_core::fleet::FleetHold;
use control_core::{
    halt::{HaltState, HoldEdge},
    sync::wait_for,
};
use peppygen::NodeRunner;
use tokio::sync::watch;

use crate::base::port::BaseStatus;

#[derive(Clone)]
pub struct Fleet {
    pub arms: FleetHold,
    pub base: BaseStatus,
    pub interruptions: watch::Sender<String>,
}

impl Fleet {
    fn send(&self, edge: Option<HoldEdge>) {
        if let Some(HoldEdge::Entered(state)) = &edge {
            self.base.remember_hold();
            self.interruptions
                .send_replace(state.hold_reason().expect("a fleet hold"));
        }
        self.arms.send(edge);
    }

    pub fn confirm(&self, runner: &NodeRunner) -> HaltState {
        let gate = self.arms.gate();
        if gate.holds() {
            self.base.remember_hold();
            self.send(wait_for(control_core::confirm_fleet_halt!(runner, gate)));
        }
        gate.state()
    }

    pub fn follow(
        self,
        runner: Arc<NodeRunner>,
    ) -> peppygen::Result<impl Future<Output = ()> + Send + use<>> {
        let gate = self.arms.gate().clone();
        control_core::follow_fleet_changes!(runner, gate, move |edge| {
            self.send(edge);
            std::future::ready(())
        })
    }
}
