//! The services the base answers: what the base is (describe_base), from the
//! parameters and the robot's model, and the robot stop of robot_stop, which
//! the node announces on robot_stop's `stops` and the control loop carries
//! out.

use std::sync::Arc;
use std::time::Duration;

use base_control_core::config::{BaseConfig, MotionLimits};
use base_control_core::control::BASE_NAME;
use base_control_core::transforms::ROBOT_FRAME;
use control_core::asking::ask_loop;
use control_core::footprint::Footprint;
use control_core::serving;
use control_core::sync::wait_for;
use peppygen::NodeRunner;
use peppygen::emitted_topics::robot_stop::stops;
use peppygen::exposed_services::base_state::describe_base;
use peppygen::exposed_services::robot_stop::stop;
use peppylib::TopicPublisher;
use peppylib::runtime::CancellationToken;
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::port::Event;

/// What describe_base answers: the base's name, its measured odometry, its
/// limits ([`BaseConfig::motion_limits`]), and its outline in the robot
/// frame, which holds at every time.
fn base_description(config: &BaseConfig, footprint: &Footprint) -> describe_base::Response {
    let MotionLimits { linear, angular } = config.motion_limits();
    describe_base::Response::new(
        BASE_NAME.to_string(),
        "measured".to_string(),
        describe_base::ResponseLinearLimits {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
            rest_velocity: linear.rest_velocity,
        },
        describe_base::ResponseAngularLimits {
            min_rate: angular.min_rate,
            max_rate: angular.max_rate,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
            rest_rate: angular.rest_rate,
        },
        describe_base::ResponseFootprint {
            frame: ROBOT_FRAME.to_owned(),
            timestamp: None,
            points: footprint
                .points()
                .iter()
                .map(|&[x, y]| describe_base::ResponseFootprintPointsItem {
                    position: [x, y, 0.0],
                })
                .collect(),
        },
    )
}

/// Serve describe_base until the node cancels.
pub async fn serve_describe_base(
    runner: Arc<NodeRunner>,
    config: Arc<BaseConfig>,
    footprint: Footprint,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("describe_base", token.cancelled(), || {
        describe_base::handle_requests(&runner, |_request| {
            Ok(base_description(&config, &footprint))
        })
    })
    .await;
}

/// Hand the robot stop to the control loop and return the parts it stopped,
/// or why it could not, the loop taken and answered within `timeout`
/// ([`ask_loop`]): the stop waits within `timeout` for its place in the loop's
/// one queue, which the wheels' measurements and the writer's setpoints share.
fn stop_moves(
    events: &mpsc::Sender<Event>,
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
    .inspect_err(|reason| error!("stop: {reason}"))
}

/// Announce the stop that `request` asks for on robot_stop's `stops`, with
/// `reason` and the instance that sent it, before the control loop carries it
/// out: a node that runs a sequence of moves for a goal of its own sees a stop
/// that comes while none of its moves is in flight. An announcement that fails
/// is logged, and the stop runs all the same.
fn announce_stop(announcements: &TopicPublisher, request: &stop::Request, reason: &str) {
    let announcement = stops::build_message(
        reason.to_owned(),
        request.core_node.clone(),
        request.instance_id.clone(),
    )
    .and_then(|message| wait_for(announcements.publish(message)));
    if let Err(e) = announcement {
        error!(
            "stops: the stop of {} goes unannounced: {e}",
            request.instance_id
        );
    }
}

/// Serve robot_stop's `stop` until `token` cancels: [`announce_stop`], then
/// [`stop_moves`] within `answer_timeout`, answered with the parts it
/// stopped, or an error reply with `attempt_failed`. A request that gives no
/// reason is announced and carried out with the empty reason, which
/// [`stop_reason`](control_core::stop_reason::stop_reason) names `stopped`.
/// A publisher of `stops` that cannot be declared ends the task with its
/// error.
pub async fn run_robot_stop(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    events: mpsc::Sender<Event>,
    answer_timeout: Duration,
) -> peppygen::Result<()> {
    let announcements = stops::declare_publisher(&runner).await?;
    serving::serve("robot_stop", token.cancelled(), || {
        stop::handle_requests(&runner, |request| {
            let reason = request.data.reason.clone().unwrap_or_default();
            announce_stop(&announcements, &request, &reason);
            stop_moves(&events, reason, answer_timeout)
                .map(stop::Response::new)
                .map_err(|reason| stop::Failure::new(stop::FailureKind::AttemptFailed, reason))
        })
    })
    .await;
    Ok(())
}
