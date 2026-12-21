//! Physical capabilities of this robot, computed once from its bundled
//! [`robot_description::Model`] on startup and served for as long as the node
//! runs, ready or not.

use std::sync::Arc;

use control_core::serving;
use peppygen::NodeRunner;
use peppygen::exposed_services::robot_capabilities::get_capabilities;
use peppylib::runtime::CancellationToken;
use robot_description::RobotCapabilities;

/// The `robot_capabilities:v1` wire response for `capabilities`.
pub fn response(capabilities: &RobotCapabilities) -> get_capabilities::Response {
    let locomotion = get_capabilities::ResponseLocomotion {
        kind: capabilities.locomotion.kind.as_str().to_owned(),
        mount: capabilities
            .locomotion
            .mount
            .map(|mount| mount.as_str().to_owned()),
        max_linear_speed_m_s: capabilities.locomotion.max_linear_speed_m_s,
        terrain: capabilities
            .locomotion
            .terrain
            .map(|terrain| terrain.as_str().to_owned()),
        climbs_stairs: capabilities.locomotion.climbs_stairs,
        carrying_payload_kg: capabilities.locomotion.carrying_payload_kg,
    };
    let arms = capabilities
        .arms
        .iter()
        .map(|arm| get_capabilities::ResponseArmsItem {
            name: arm.name.clone(),
            dof: arm.dof,
            has_gripper: arm.has_gripper,
            gripper_kind: arm.gripper_kind.map(|kind| kind.as_str().to_owned()),
            rated_payload_kg: arm.rated_payload_kg,
            approx_reach_m: arm.approx_reach_m,
        })
        .collect();
    let sensors = capabilities
        .sensors
        .iter()
        .map(|sensor| get_capabilities::ResponseSensorsItem {
            name: sensor.name.clone(),
            kind: sensor.kind.as_str().to_owned(),
            mounted_on: sensor.mounted_on.clone(),
        })
        .collect();
    get_capabilities::Response::new(locomotion, arms, sensors)
}

/// Starts serving `get_capabilities`, for as long as the node runs.
pub fn serve(capabilities: RobotCapabilities, runner: Arc<NodeRunner>) {
    let token = runner.cancellation_token().clone();
    tokio::spawn(run(capabilities, runner, token));
}

async fn run(capabilities: RobotCapabilities, runner: Arc<NodeRunner>, token: CancellationToken) {
    tracing::info!(
        "get_capabilities service started: locomotion={}, {} arms, {} sensors",
        capabilities.locomotion.kind.as_str(),
        capabilities.arms.len(),
        capabilities.sensors.len(),
    );
    let answer = response(&capabilities);
    serving::serve("get_capabilities", token.cancelled(), || {
        get_capabilities::handle_requests(&runner, |_req| Ok(answer.clone()))
    })
    .await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_bundled_model_maps_cleanly_to_wire_response() {
        for model in robot_description::models() {
            let caps = model.capabilities();
            let answer = response(&caps);
            assert_eq!(answer.locomotion.kind, caps.locomotion.kind.as_str());
            assert_eq!(answer.arms.len(), caps.arms.len());
            assert_eq!(answer.sensors.len(), caps.sensors.len());
        }
    }
}
