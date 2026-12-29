//! The leases of the director: one `fleet.lease` goal for the life of the
//! node, the services of a lease holder, the move check before each call of
//! a member with the mark moves_robot, and the events of the lease goal for
//! the runs that hold leases.

use std::sync::Arc;

use control_core::robot_leases::{LeaseEventKind, MoveRefusalKind};
use peppygen::NodeRunner;
use peppygen::consumed_actions::fleet::lease;
use peppygen::consumed_services::fleet::{check_move, close, open, release, take};
use peppylib::messaging::ProducerRef;
use tokio::sync::broadcast;

use crate::Fault;
use crate::engine::failure::RESOURCE_UNAVAILABLE;
use crate::fleet::DAEMON_TIMEOUT;

/// An event of the lease goal, of `robot`, with its cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeaseEvent {
    pub kind: LeaseEventKind,
    pub robot: String,
    pub cause: String,
}

/// Why the daemon refused a take or a move: its kind, whether that kind is
/// the halt of the stack, and its message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub kind: String,
    pub halted: bool,
    pub message: String,
}

/// The lease holder of the director.
pub struct Leases {
    runner: Arc<NodeRunner>,
    events: broadcast::Sender<LeaseEvent>,
}

impl Leases {
    /// Starts the lease goal and follows its feedback for the life of the
    /// node. The end of the goal raises `fault`.
    pub async fn start(runner: Arc<NodeRunner>, fault: Fault) -> peppygen::Result<Arc<Leases>> {
        let daemon = lease::bound_producer(&runner);
        let mut goal = lease::ActionHandle::fire_goal(
            &runner,
            daemon,
            DAEMON_TIMEOUT,
            peppygen::DEFAULT_FEEDBACK_BOUND,
        )
        .await?;
        if !goal.accepted {
            return Err(crate::refused(format!(
                "the daemon refused the lease goal of the director: {:?}",
                goal.refusal
            )));
        }
        let (events, _) = broadcast::channel(1024);
        let leases = Arc::new(Leases {
            runner: Arc::clone(&runner),
            events: events.clone(),
        });
        tokio::spawn(async move {
            while let Ok(feedback) = goal.on_next_feedback_message().await {
                let kind = match LeaseEventKind::parse(&feedback.event) {
                    Ok(kind) => kind,
                    Err(unknown) => {
                        tracing::warn!("the lease goal of the director: {unknown}");
                        continue;
                    }
                };
                let _ = events.send(LeaseEvent {
                    kind,
                    robot: feedback.robot,
                    cause: feedback.cause,
                });
            }
            fault.raise(
                runner.cancellation_token(),
                "the lease goal of the director ended, and its leases with it; the node exits for its restart policy to start it with a new lease goal",
            );
        });
        Ok(leases)
    }

    pub fn events(&self) -> broadcast::Receiver<LeaseEvent> {
        self.events.subscribe()
    }

    /// Takes the lease of `robot` under `name`.
    pub async fn take(&self, robot: &str, name: &str) -> Result<(), Refused> {
        let daemon = take::bound_producer(&self.runner);
        let request = take::Request::new(robot.to_owned(), name.to_owned());
        take::poll(&self.runner, daemon, DAEMON_TIMEOUT, request)
            .await
            .map_err(|error| match take::Failure::of(&error) {
                Some(failure) => Refused {
                    kind: failure.kind.to_string(),
                    halted: failure.kind == take::FailureKind::Halted,
                    message: failure.message,
                },
                None => Refused {
                    kind: RESOURCE_UNAVAILABLE.to_owned(),
                    halted: false,
                    message: error.to_string(),
                },
            })
    }

    /// Releases the lease of `robot`; a lease that ended already is no error.
    pub async fn release(&self, robot: &str) {
        let daemon = release::bound_producer(&self.runner);
        let request = release::Request::new(robot.to_owned());
        let Err(error) = release::poll(&self.runner, daemon, DAEMON_TIMEOUT, request).await else {
            return;
        };
        match release::Failure::of(&error) {
            Some(failure) if failure.kind == release::FailureKind::NotLeased => {}
            _ => tracing::warn!("the lease of {robot} was not released: {error}"),
        }
    }

    /// Opens or closes the lease of `robot` for a take-over, or gives why
    /// the daemon did not.
    pub async fn set_open(&self, robot: &str, is_open: bool) -> Result<(), String> {
        let result = match is_open {
            true => {
                let daemon = open::bound_producer(&self.runner);
                open::poll(
                    &self.runner,
                    daemon,
                    DAEMON_TIMEOUT,
                    open::Request::new(robot.to_owned()),
                )
                .await
            }
            false => {
                let daemon = close::bound_producer(&self.runner);
                close::poll(
                    &self.runner,
                    daemon,
                    DAEMON_TIMEOUT,
                    close::Request::new(robot.to_owned()),
                )
                .await
            }
        };
        result.map(drop).map_err(|error| error.to_string())
    }

    /// Asks the daemon whether the director may call a member with the mark
    /// moves_robot at `producer`: `Ok(None)` when it may, else the kind and
    /// the message of the refusal; an error when the daemon does not answer
    /// or names a refusal kind robot_leases does not declare.
    pub async fn check_move(&self, producer: &ProducerRef) -> Result<Option<Refused>, String> {
        let daemon = check_move::bound_producer(&self.runner);
        let request = check_move::Request::new(Some(producer.link_target()), None);
        let response = check_move::poll(&self.runner, daemon, DAEMON_TIMEOUT, request)
            .await
            .map_err(|error| error.to_string())?;
        response.data.refusal.map(move_refused).transpose()
    }
}

/// The refusal a `check_move` answer gives, its kind parsed: the halt when
/// that kind is halted; an error names a kind robot_leases does not declare.
fn move_refused(refusal: check_move::ResponseDataRefusal) -> Result<Refused, String> {
    let kind =
        MoveRefusalKind::parse(&refusal.failure_kind).map_err(|unknown| unknown.to_string())?;
    Ok(Refused {
        kind: kind.as_str().to_owned(),
        halted: kind == MoveRefusalKind::Halted,
        message: refusal.message,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refusal(kind: &str) -> check_move::ResponseDataRefusal {
        check_move::ResponseDataRefusal {
            failure_kind: kind.to_owned(),
            message: "the daemon's reason".to_owned(),
        }
    }

    // A check_move refusal is the halt by its kind alone, and a kind
    // robot_leases does not declare is an answer that does not read.
    #[test]
    fn a_move_refusal_is_the_halt_when_its_kind_is_halted() {
        assert_eq!(
            move_refused(refusal("halted")),
            Ok(Refused {
                kind: "halted".to_owned(),
                halted: true,
                message: "the daemon's reason".to_owned(),
            })
        );
        for kind in ["leased", "not_leased"] {
            let refused = move_refused(refusal(kind)).expect("a declared kind");
            assert_eq!((refused.kind.as_str(), refused.halted), (kind, false));
        }
        assert_eq!(
            move_refused(refusal("rejected")),
            Err(
                "check_move refusal kind 'rejected' is none of robot_leases': halted, leased, \
                 not_leased"
                    .to_owned()
            )
        );
    }
}
