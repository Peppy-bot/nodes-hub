//! Bringup gate: before it exposes actions or streams, the backbone waits for
//! the launcher-bound robot_initializer, so it never commands an arm whose
//! driver has not finished coming up, and for its first fleet listing, so it
//! moves no limb before it reads whether the stack is halted.

use std::sync::Arc;
use std::time::Duration;

use control_core::asking::ask_until_ready;
use peppygen::NodeRunner;
use peppygen::consumed_services::robot_init::is_ready as robot_init_is_ready;
use tracing::info;

use crate::fleet::FleetHold;

const SERVICE_TIMEOUT: Duration = Duration::from_secs(5);

/// Wait until the launcher-bound robot_initializer reports ready
/// ([`ask_until_ready`]), so the backbone can expose its own actions; false
/// once the node is cancelled first. Left/right arm and gripper identity is
/// launcher-pinned via link_ids, so no runtime discovery is needed.
pub async fn wait_until_ready(runner: &Arc<NodeRunner>) -> bool {
    let asker = runner.clone();
    let ready = ask_until_ready(
        "robot_init is_ready",
        runner.cancellation_token().cancelled(),
        async move || {
            robot_init_is_ready::poll(
                &asker,
                robot_init_is_ready::bound_producer(&asker),
                SERVICE_TIMEOUT,
            )
            .await
            .map(|response| response.data.ready)
        },
    )
    .await;
    if ready {
        info!("robot_initializer reported ready");
    }
    ready
}

/// Wait until the fleet that `fleet_hold` follows gives its first listing, so
/// the backbone serves nothing before it; false once the node is cancelled
/// first.
pub async fn wait_for_the_fleet(runner: &Arc<NodeRunner>, fleet_hold: &FleetHold) -> bool {
    tokio::select! {
        () = runner.cancellation_token().cancelled() => false,
        () = fleet_hold.first_listing() => {
            info!("the fleet listed");
            true
        }
    }
}
