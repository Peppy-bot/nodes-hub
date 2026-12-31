use std::sync::Arc;
use std::time::Duration;

use arm_control_core::actions::COORDINATOR;
use arm_control_core::coordinator::CoordinatorRequest;
use control_core::asking::ask_loop;
use control_core::serving;
use control_core::sync::wait_for;
use peppygen::NodeRunner;
use peppygen::emitted_topics::robot_stop::stops;
use peppygen::exposed_services::robot_stop::stop;
use peppylib::TopicPublisher;
use peppylib::runtime::CancellationToken;
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::{base::port::Event, lift::Request, motion::Motion};

struct Stop {
    arms: mpsc::Sender<CoordinatorRequest>,
    base: mpsc::Sender<Event>,
    lift: mpsc::Sender<Request>,
    motion: Motion,
    timeout: Duration,
}

impl Stop {
    async fn all(&self, reason: String) -> Result<Vec<String>, String> {
        self.motion.flush();
        let (a, arms) = oneshot::channel();
        let (b, base) = oneshot::channel();
        let (l, lift) = oneshot::channel();
        let (arms, base, lift) = tokio::join!(
            ask_loop(
                COORDINATOR,
                &self.arms,
                CoordinatorRequest::Stop {
                    reason: reason.clone(),
                    reply: a
                },
                arms,
                self.timeout
            ),
            ask_loop(
                "base",
                &self.base,
                Event::Stop {
                    reason: reason.clone(),
                    reply: b
                },
                base,
                self.timeout
            ),
            ask_loop(
                "lift",
                &self.lift,
                Request::Stop { reason, reply: l },
                lift,
                self.timeout
            )
        );
        let mut stopped = arms?;
        stopped.extend(base?);
        stopped.extend(lift?);
        stopped.sort();
        stopped.dedup();
        Ok(stopped)
    }
}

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

pub async fn run_robot_stop(
    runner: Arc<NodeRunner>,
    token: CancellationToken,
    requests: mpsc::Sender<CoordinatorRequest>,
    answer_timeout: Duration,
    base: mpsc::Sender<Event>,
    lift: mpsc::Sender<Request>,
    motion: Motion,
) -> peppygen::Result<()> {
    let stop = Stop {
        arms: requests,
        base,
        lift,
        motion,
        timeout: answer_timeout,
    };
    let announcements = stops::declare_publisher(&runner).await?;
    serving::serve("robot_stop", token.cancelled(), || {
        stop::handle_requests(&runner, |request| {
            let reason = request.data.reason.clone().unwrap_or_default();
            announce_stop(&announcements, &request, &reason);
            wait_for(stop.all(reason))
                .map(stop::Response::new)
                .map_err(|reason| stop::Failure::new(stop::FailureKind::AttemptFailed, reason))
        })
    })
    .await;
    Ok(())
}
