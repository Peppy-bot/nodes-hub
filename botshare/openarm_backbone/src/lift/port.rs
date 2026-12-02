//! The node's port of the lift's sends ([`LiftOutputs`]): the generated
//! publishers of the `lift` pair's joint_setpoints and of lift_state's
//! lift_states, each message built under the timestamp the coordination loop
//! gives it and published, or the reason it did not go out.

use std::time::SystemTime;

use arm_control_core::lift::LiftOutputs;
use control_core::port::{Messaging, PortError};
use peppygen::NodeRunner;
use peppygen::emitted_topics::lift_state::lift_states;
use peppygen::paired_topics::lift::joint_setpoints;
use peppylib::TopicPublisher;

use crate::port::Peppy;

/// The publishers of the lift's command and of its state.
pub struct Port {
    setpoints: TopicPublisher,
    states: TopicPublisher,
}

impl Port {
    /// The lift's publishers, declared on `runner`.
    pub async fn declare(runner: &NodeRunner) -> peppygen::Result<Self> {
        Ok(Self {
            setpoints: joint_setpoints::declare_publisher(runner).await?,
            states: lift_states::declare_publisher(runner).await?,
        })
    }
}

impl LiftOutputs for Port {
    async fn send_lift_setpoint(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> Result<(), PortError> {
        let message = joint_setpoints::build_message(timestamp, [position], [velocity], Vec::new());
        Peppy::send(&self.setpoints, message).await
    }

    async fn send_lift_states(
        &self,
        timestamp: SystemTime,
        position: f64,
        velocity: f64,
    ) -> Result<(), PortError> {
        let message = lift_states::build_message(timestamp, position, velocity);
        Peppy::send(&self.states, message).await
    }
}
