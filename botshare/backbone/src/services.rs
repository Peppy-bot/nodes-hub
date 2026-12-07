//! The services the base answers: what the base is (describe_base), from the
//! parameters and the robot's model, by base_control_core's handler
//! ([`describe_base_handler!`](base_control_core::describe_base_handler)),
//! and the robot stop of robot_stop, which the control loop carries out.

use std::sync::Arc;
use std::time::Duration;

use base_control_core::control::{Event, EventSender};
use control_core::asking::ask_loop;
use control_core::serving;
use control_core::sync::wait_for;
use peppygen::NodeRunner;
use peppygen::exposed_services::base_state::describe_base;
use peppygen::exposed_services::robot_stop::stop;
use peppygen::paired_topics::base::joint_setpoints;
use peppylib::runtime::CancellationToken;
use tokio::sync::oneshot;
use tracing::error;

use crate::port::Port;

/// The base's part name: the link id of its wheels' pairing slot, the name
/// describe_base answers and the name a robot stop answers when it stopped
/// the base.
const BASE_NAME: &str = joint_setpoints::LINK_ID;

base_control_core::describe_base_handler! {
    describe_base: describe_base,
    name: BASE_NAME,
}

/// The parts a robot stop answers it stopped: the base, when it did.
fn parts_stopped(stopped_base: bool) -> Vec<String> {
    match stopped_base {
        true => vec![BASE_NAME.to_string()],
        false => Vec::new(),
    }
}

/// Hand the robot stop to the control loop and return the parts it stopped,
/// or why it could not, the loop taken and answered within `timeout`
/// ([`ask_loop`]): the stop waits within `timeout` for its place in the loop's
/// one queue, which the wheels' measurements and the leader's setpoints share.
fn stop_moves(
    events: &EventSender<Port>,
    reason: String,
    timeout: Duration,
) -> Result<Vec<String>, String> {
    let (reply, answer) = oneshot::channel();
    wait_for(ask_loop(
        "control loop",
        events,
        Event::Stop { reason, reply },
        answer,
        timeout,
    ))
    .map(parts_stopped)
    .inspect_err(|reason| error!("stop: {reason}"))
}

/// Serve robot_stop's `stop` until `token` cancels: [`stop_moves`] within
/// `answer_timeout`, answered with the parts it stopped, or an error reply
/// with `attempt_failed`.
pub async fn run_robot_stop(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    events: EventSender<Port>,
    answer_timeout: Duration,
) {
    serving::serve("robot_stop", token.cancelled(), || {
        stop::handle_requests(&runner, |request| {
            stop_moves(&events, request.data.reason, answer_timeout)
                .map(stop::Response::new)
                .map_err(|reason| stop::Failure::new(stop::FailureKind::AttemptFailed, reason))
        })
    })
    .await;
}
