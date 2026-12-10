//! The node's side of the fleet, for the hands and the stick: the two long
//! goals of the daemon target `fleet` that keep the fleet listing and hold
//! the leases, and the calls the leases ask for, each handed back to the
//! drain as an event of [`leases`](crate::leases).
//!
//! From its start the node keeps `changes`, whose feedback is the fleet
//! listing and then the listing after each change, and `lease`, during which
//! the hands and the stick hold leases and whose feedback gives the end of
//! each of them. When either goal ends, the hands and the stick let go of
//! every robot at once, the node cancels both goals, and both start again as
//! soon as the daemon answers, as xr_commander's goals do
//! (fleet.py:341-350). While the daemon still ends the last lease goal of
//! the node, it refuses a new one, and the node asks again after a second.
//! Any other refusal of a start leaves the hands and the stick unable to
//! drive until the next launch.

use std::sync::Arc;
use std::time::Duration;

use control_core::latched_log::LatchedLog;
use control_core::robot_leases::LeaseEventKind;
use peppygen::consumed_actions::fleet::{changes, lease};
use peppygen::consumed_services::fleet::{check_move, release, take};
use peppygen::consumed_services::robot_stop::stop;
use peppygen::{DEFAULT_FEEDBACK_BOUND, NodeRunner, ProducerRef};
use peppylib::runtime::CancellationToken;
use tokio::sync::mpsc;

use crate::leases::{
    Checked, DAEMON_SILENT, Down, Event, Holder, Id, Lease, Listing, Outcome, Request,
};
use crate::node::NODE;
use crate::robots::robot_of_producer;

/// The name of the leases of the hands and the stick, which every refusal
/// of another client gives, and the reason of each stop a take asks.
const LEASE_NAME: &str = "driven by an operator";

/// How long a call of the lease handshake may take, to the daemon or to the
/// stop of a backbone: the 2 s that each caller of a backbone's stop waits,
/// 0.5 s above the backbones' stop_answer_timeout_s, as xr_commander's
/// call_timeout_s.
const CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// How long the node waits before it asks the daemon again: to start the
/// goals, or to release a lease whose release got no answer.
const RETRY: Duration = Duration::from_secs(1);

/// The node as the fleet listing names a lease holder.
pub fn holder(runner: &NodeRunner) -> Holder {
    Holder {
        instance: runner.processor().bound_instance_id().to_owned(),
        core_node: runner.processor().bound_core_node().to_owned(),
    }
}

/// The clause of the message of a refusal or a failure that names the
/// cause, ahead of the remedy a backbone appends after a semicolon.
fn cause(message: &str) -> String {
    match message.split(';').next() {
        Some(clause) if !message.is_empty() => clause.to_owned(),
        _ => "no reason given".to_owned(),
    }
}

/// Why a call got no yes.
enum NoAnswer {
    /// The callee refused, for the cause given.
    Refused(String),
    /// No answer came, for the cause given: the call may have reached the
    /// callee.
    Unanswered(String),
}

impl From<NoAnswer> for Outcome {
    fn from(no: NoAnswer) -> Outcome {
        match no {
            NoAnswer::Refused(why) => Outcome::Refused(why),
            NoAnswer::Unanswered(why) => Outcome::Unanswered(why),
        }
    }
}

impl From<NoAnswer> for Checked {
    fn from(no: NoAnswer) -> Checked {
        match no {
            NoAnswer::Refused(why) => Checked::Refused(why),
            NoAnswer::Unanswered(why) => Checked::Unanswered(why),
        }
    }
}

/// The answer of a call that gave `result`, or why it got none: a refusal
/// of the callee with the cause its `failure` gives, no answer in its time
/// as `silent`, and any other error by its text, as a call that may have
/// reached the callee.
fn answer_of<T>(
    result: peppygen::Result<T>,
    failure: impl Fn(&peppygen::Error) -> Option<String>,
    silent: &str,
) -> Result<T, NoAnswer> {
    result.map_err(|error| match (failure(&error), &error) {
        (Some(message), _) => NoAnswer::Refused(cause(&message)),
        (None, peppygen::Error::ServiceTimeout { .. }) => NoAnswer::Unanswered(silent.to_owned()),
        (None, _) => NoAnswer::Unanswered(error.to_string()),
    })
}

/// The outcome of a take, a stop or a release.
fn outcome(done: Result<(), NoAnswer>) -> Outcome {
    done.map_or_else(Outcome::from, |()| Outcome::Answered)
}

/// The calls the leases ask for, each run as its own task whose outcome
/// comes back to the drain on `events`.
pub struct Calls {
    runner: Arc<NodeRunner>,
    events: mpsc::UnboundedSender<Event>,
}

impl Calls {
    pub fn new(runner: Arc<NodeRunner>, events: mpsc::UnboundedSender<Event>) -> Calls {
        Calls { runner, events }
    }

    /// Runs call `call` of `robot`.
    pub fn run(&self, robot: String, call: Id, request: Request) {
        let (runner, events) = (Arc::clone(&self.runner), self.events.clone());
        tokio::spawn(async move {
            let event = match request {
                Request::CheckMove => Event::Checked {
                    checked: check(&runner, &robot).await,
                    robot,
                    call,
                },
                Request::Take => Event::Called {
                    outcome: outcome(take_lease(&runner, &robot).await),
                    robot,
                    call,
                },
                Request::Stop => Event::Called {
                    outcome: outcome(stop_robot(&runner, &robot).await),
                    robot,
                    call,
                },
                Request::Release => Event::Called {
                    outcome: outcome(release_lease(&runner, &robot).await),
                    robot,
                    call,
                },
            };
            let _ = events.send(event);
        });
    }

    /// Steps the retry `timer` of `robot` once `RETRY` passed.
    pub fn retry(&self, robot: String, timer: Id) {
        let events = self.events.clone();
        tokio::spawn(async move {
            tokio::time::sleep(RETRY).await;
            let _ = events.send(Event::RetryDue { robot, timer });
        });
    }
}

/// Takes the lease of `robot` under [`LEASE_NAME`].
async fn take_lease(runner: &NodeRunner, robot: &str) -> Result<(), NoAnswer> {
    let daemon = take::bound_producer(runner);
    let asked = take::Request::new(robot.to_owned(), LEASE_NAME.to_owned());
    answer_of(
        take::poll(runner, daemon, CALL_TIMEOUT, asked).await,
        |e| take::Failure::of(e).map(|failure| failure.message),
        DAEMON_SILENT,
    )
}

/// Releases the lease of `robot`; a refusal is logged.
async fn release_lease(runner: &NodeRunner, robot: &str) -> Result<(), NoAnswer> {
    let daemon = release::bound_producer(runner);
    let asked = release::Request::new(robot.to_owned());
    let released = answer_of(
        release::poll(runner, daemon, CALL_TIMEOUT, asked).await,
        |e| release::Failure::of(e).map(|failure| failure.message),
        DAEMON_SILENT,
    );
    if let Err(NoAnswer::Refused(why)) = &released {
        tracing::warn!("{NODE}: the release of {robot} was refused: {why}");
    }
    released
}

/// Stops the planned moves in flight on every backbone of `robot` at once,
/// as robot_stop asks of a caller, with the lease's name as its reason. The
/// failure of the first backbone that fails is the outcome.
async fn stop_robot(runner: &Arc<NodeRunner>, robot: &str) -> Result<(), NoAnswer> {
    let backbones: Vec<ProducerRef> = stop::bound_members(runner)
        .into_iter()
        .filter(|member| robot_of_producer(member) == robot)
        .map(|member| member.producer)
        .collect();
    if backbones.is_empty() {
        return Err(NoAnswer::Refused(format!(
            "{robot} has no robot_stop: the launcher links none to {NODE}"
        )));
    }
    let stops: Vec<_> = backbones
        .into_iter()
        .map(|backbone| {
            let (runner, silent) = (Arc::clone(runner), format!("{robot} did not answer"));
            tokio::spawn(async move {
                let asked = stop::Request::new(LEASE_NAME.to_owned());
                answer_of(
                    stop::poll(&runner, &backbone, CALL_TIMEOUT, asked).await,
                    |e| stop::Failure::of(e).map(|failure| failure.message),
                    &silent,
                )
            })
        })
        .collect();
    let mut first_failure = None;
    for stopping in stops {
        let stopped = stopping
            .await
            .unwrap_or_else(|e| Err(NoAnswer::Unanswered(e.to_string())));
        if let Err(no) = stopped {
            first_failure.get_or_insert(no);
        }
    }
    first_failure.map_or(Ok(()), Err)
}

/// Asks the daemon whether the hands and the stick may move `robot`.
async fn check(runner: &NodeRunner, robot: &str) -> Checked {
    let daemon = check_move::bound_producer(runner);
    let asked = check_move::Request::new(None, Some(robot.to_owned()));
    checked_of(answer_of(
        check_move::poll(runner, daemon, CALL_TIMEOUT, asked)
            .await
            .map(|answer| answer.data),
        |e| check_move::Failure::of(e).map(|failure| failure.message),
        DAEMON_SILENT,
    ))
}

/// How a move check ended, by its `answered` data: a refusal by its cause,
/// else a yes at the revision the daemon read.
fn checked_of(answered: Result<check_move::ResponseData, NoAnswer>) -> Checked {
    match answered {
        Ok(data) => match data.refusal {
            Some(refusal) => Checked::Refused(cause(&refusal.message)),
            None => Checked::MayMove {
                revision: data.revision,
            },
        },
        Err(no) => no.into(),
    }
}

/// The listing of a `changes` feedback.
fn listing_of(feedback: changes::FeedbackMessage) -> Listing {
    let listing = feedback.listing;
    Listing {
        revision: feedback.revision,
        robots: listing.robots.into_iter().map(|robot| robot.name).collect(),
        leases: listing
            .leases
            .into_iter()
            .map(|lease| {
                let holder = Holder {
                    instance: lease.holder,
                    core_node: lease.holder_core_node,
                };
                let kept = Lease {
                    holder,
                    name: lease.name,
                    open: lease.open,
                };
                (lease.robot, kept)
            })
            .collect(),
        halted_by: listing.halted.then_some(listing.halted_by),
    }
}

/// A goal of the fleet that may still run.
enum Goal {
    Changes(changes::ActionHandle),
    Lease(lease::ActionHandle),
}

impl Goal {
    async fn cancel(&self) -> peppygen::Result<()> {
        match self {
            Goal::Changes(goal) => goal.cancel_goal(CALL_TIMEOUT).await.map(drop),
            Goal::Lease(goal) => goal.cancel_goal(CALL_TIMEOUT).await.map(drop),
        }
    }
}

/// Ends goals that may still run, a goal already ended answering that it has
/// nothing to cancel: the goals whose cancel got no answer.
async fn cancel_quietly(goals: Vec<Goal>) -> Vec<Goal> {
    let mut unanswered = Vec::new();
    for goal in goals {
        if let Err(e) = goal.cancel().await {
            tracing::warn!("{NODE}: a goal of the fleet could not be cancelled: {e}");
            unanswered.push(goal);
        }
    }
    unanswered
}

/// How a start of both goals ended.
enum Start {
    Both(Box<(changes::ActionHandle, lease::ActionHandle)>),
    /// The daemon refused the lease goal while it still ends the last lease
    /// goal of this process.
    NotYet(String),
    /// The daemon refused a goal for the cause given.
    Refused(String),
    /// The daemon did not answer.
    Unanswered(String),
}

async fn start_goals(runner: &NodeRunner, daemon: &ProducerRef) -> Start {
    let changes_goal = match changes::ActionHandle::fire_goal(
        runner,
        daemon,
        CALL_TIMEOUT,
        DEFAULT_FEEDBACK_BOUND,
    )
    .await
    {
        Err(e) => return Start::Unanswered(format!("the changes goal of the fleet: {e}")),
        Ok(goal) => goal,
    };
    if let Some(refusal) = &changes_goal.refusal {
        return Start::Refused(cause(&refusal.message));
    }
    let lease_goal =
        match lease::ActionHandle::fire_goal(runner, daemon, CALL_TIMEOUT, DEFAULT_FEEDBACK_BOUND)
            .await
        {
            Err(e) => {
                cancel_quietly(vec![Goal::Changes(changes_goal)]).await;
                return Start::Unanswered(format!("the lease goal of the fleet: {e}"));
            }
            Ok(goal) => goal,
        };
    let Some(refusal) = lease_goal.refusal.clone() else {
        return Start::Both(Box::new((changes_goal, lease_goal)));
    };
    cancel_quietly(vec![Goal::Changes(changes_goal)]).await;
    lease_goal_refused(refusal)
}

/// How a start ends whose lease goal the daemon refused with `refusal`: not
/// yet while the daemon still ends the last lease goal of this process,
/// which it says by `precondition_failed`, else refused.
fn lease_goal_refused(refusal: lease::Failure) -> Start {
    match refusal.kind {
        lease::FailureKind::PreconditionFailed => Start::NotYet(refusal.message),
        _ => Start::Refused(cause(&refusal.message)),
    }
}

/// Hands each feedback of the two goals on until one of them ends: the name
/// of that goal and the error its read gave.
async fn read_until_an_end(
    changes_goal: &mut changes::ActionHandle,
    lease_goal: &mut lease::ActionHandle,
    events: &mpsc::UnboundedSender<Event>,
) -> (&'static str, peppygen::Error) {
    loop {
        tokio::select! {
            feedback = changes_goal.on_next_feedback_message() => match feedback {
                Ok(feedback) => {
                    let _ = events.send(Event::Listing(listing_of(feedback)));
                }
                Err(e) => return ("changes", e),
            },
            feedback = lease_goal.on_next_feedback_message() => match feedback {
                Ok(feedback) => match LeaseEventKind::parse(&feedback.event) {
                    Ok(LeaseEventKind::LeaseEnd) => {
                        let _ = events.send(Event::LeaseEnded {
                            robot: feedback.robot,
                            why: feedback.cause,
                        });
                    }
                    Ok(_) => {}
                    Err(unknown) => tracing::warn!("{NODE}: {unknown}"),
                },
                Err(e) => return ("lease", e),
            },
        }
    }
}

/// `work`'s output, or `None` once the node stops first.
async fn until_stopped<T>(
    stopping: &CancellationToken,
    work: impl Future<Output = T>,
) -> Option<T> {
    tokio::select! {
        () = stopping.cancelled() => None,
        done = work => Some(done),
    }
}

/// How the goals go down once the goal `ended` ended with `error`: the
/// daemon is lost when the goal's producer is gone, else the goals start
/// again.
fn goals_down(ended: &str, error: &peppygen::Error) -> Event {
    let (down, why) = match error {
        peppygen::Error::ActionFeedbackProducerGone { .. } => {
            (Down::DaemonLost, Down::DaemonLost.text())
        }
        _ => (
            Down::Starting,
            format!("the {ended} goal of the fleet ended"),
        ),
    };
    Event::GoalsDown { down, why }
}

/// The end of the goals of a start, whose goal `ended` ended with `error`:
/// the goals go down on `events` at once, so the hands and the stick let go
/// of every robot, and then `cancelling` ends them: the goals whose cancel got no
/// answer, or `None` once the node stops first.
async fn goals_ended<T>(
    ended: &str,
    error: peppygen::Error,
    events: &mpsc::UnboundedSender<Event>,
    stopping: &CancellationToken,
    cancelling: impl Future<Output = T>,
) -> Option<T> {
    tracing::warn!("{NODE}: the {ended} goal of the fleet ended: {error}");
    let _ = events.send(goals_down(ended, &error));
    until_stopped(stopping, cancelling).await
}

/// Keeps the two goals running until the node stops, or until the daemon
/// refuses one, each start, listing, lease end and end of the goals stepped
/// on `events`: an end of a goal starts both again at once, and a start the
/// daemon did not answer, or refused while the last lease goal ends, is
/// asked again after `RETRY`.
pub async fn follow(runner: Arc<NodeRunner>, events: mpsc::UnboundedSender<Event>) {
    let stopping = runner.cancellation_token().clone();
    let daemon = changes::bound_producer(&runner).clone();
    let unanswered = LatchedLog::warn(format!("{NODE}: starting the goals of the fleet"));
    let not_yet = LatchedLog::warn(format!("{NODE}: the fleet goals start again later"));
    let mut lingering = Vec::new();
    let mut generation = 0;
    loop {
        let Some(unanswered_cancels) = until_stopped(&stopping, cancel_quietly(lingering)).await
        else {
            return;
        };
        let Some(started) = until_stopped(&stopping, start_goals(&runner, &daemon)).await else {
            return;
        };
        let (down, why) = match started {
            Start::Both(goals) => {
                let (mut changes_goal, mut lease_goal) = *goals;
                unanswered.success();
                not_yet.success();
                generation += 1;
                let _ = events.send(Event::GoalsStarted { generation });
                let reading = read_until_an_end(&mut changes_goal, &mut lease_goal, &events);
                let Some((ended, error)) = until_stopped(&stopping, reading).await else {
                    return;
                };
                let cancelling =
                    cancel_quietly(vec![Goal::Changes(changes_goal), Goal::Lease(lease_goal)]);
                let Some(unanswered_cancels) =
                    goals_ended(ended, error, &events, &stopping, cancelling).await
                else {
                    return;
                };
                lingering = unanswered_cancels;
                continue;
            }
            Start::NotYet(message) => {
                not_yet.failure(message);
                (Down::Starting, Down::Starting.text())
            }
            Start::Unanswered(message) => {
                unanswered.failure(message);
                (Down::DaemonLost, Down::DaemonLost.text())
            }
            Start::Refused(refusal) => {
                let refused = Down::Refused(refusal);
                tracing::error!("{NODE}: {}", refused.text());
                let why = refused.text();
                let _ = events.send(Event::GoalsDown { down: refused, why });
                return;
            }
        };
        let _ = events.send(Event::GoalsDown { down, why });
        lingering = unanswered_cancels;
        if until_stopped(&stopping, tokio::time::sleep(RETRY))
            .await
            .is_none()
        {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use peppylib::messaging::{Failure, FailureKindName};

    use super::*;

    /// The answer `take` reads from `error`.
    fn take_answer(error: peppygen::Error) -> Result<(), NoAnswer> {
        answer_of(
            Err(error),
            |e| take::Failure::of(e).map(|failure| failure.message),
            DAEMON_SILENT,
        )
    }

    fn refused_take(kind: &str, message: &str) -> peppygen::Error {
        peppygen::Error::ServiceFailed {
            instance_id: None,
            service_name: "take".to_owned(),
            failure: Failure::new(FailureKindName::parse(kind).expect("a kind"), message),
        }
    }

    /// An error reply of a kind that take declares is a refusal whatever
    /// its message says; the message gives only the cause the panel shows.
    #[test]
    fn a_take_is_refused_by_its_kind_whatever_its_message_says() {
        for (kind, message) in [
            ("leased", "`alpha` is leased by director_inst under `run 7`"),
            (
                "leased",
                "the director drives alpha; ask it to open its lease",
            ),
            ("halted", ""),
        ] {
            let Err(NoAnswer::Refused(why)) = take_answer(refused_take(kind, message)) else {
                panic!("a {kind} reply is a refusal");
            };
            assert_eq!(why, cause(message));
        }
        let silent = peppygen::Error::ServiceTimeout {
            instance_id: None,
            service_name: "take".to_owned(),
        };
        assert!(matches!(
            take_answer(silent),
            Err(NoAnswer::Unanswered(why)) if why == DAEMON_SILENT
        ));
    }

    #[test]
    fn the_cause_is_the_clause_ahead_of_the_remedy() {
        assert_eq!(cause("alpha is busy; retry later"), "alpha is busy");
        assert_eq!(cause(""), "no reason given");
    }

    #[test]
    fn a_move_check_is_a_yes_at_its_revision_or_a_refusal_by_its_cause() {
        let yes = check_move::ResponseData::new(None, 7);
        assert!(matches!(
            checked_of(Ok(yes)),
            Checked::MayMove { revision: 7 }
        ));
        let refusal = check_move::ResponseDataRefusal {
            failure_kind: "not_leased".to_owned(),
            message: "the hands hold no lease of alpha; take it first".to_owned(),
        };
        let no = check_move::ResponseData::new(Some(refusal), 8);
        assert!(matches!(
            checked_of(Ok(no)),
            Checked::Refused(why) if why == "the hands hold no lease of alpha"
        ));
        let silent = NoAnswer::Unanswered(DAEMON_SILENT.to_owned());
        assert!(matches!(
            checked_of(Err(silent)),
            Checked::Unanswered(why) if why == DAEMON_SILENT
        ));
    }

    #[test]
    fn a_lease_goal_refused_while_the_last_one_ends_starts_again_later_and_any_other_refusal_holds()
    {
        let ending = lease::Failure::new(
            lease::FailureKind::PreconditionFailed,
            "the last lease goal of this process ends",
        );
        assert!(matches!(lease_goal_refused(ending), Start::NotYet(_)));
        let refused = lease::Failure::new(lease::FailureKind::Rejected, "no lease scope; ask");
        assert!(matches!(
            lease_goal_refused(refused),
            Start::Refused(why) if why == "no lease scope"
        ));
    }

    #[test]
    fn a_goal_whose_producer_is_gone_loses_the_daemon_and_any_other_end_starts_again() {
        let gone = peppygen::Error::ActionFeedbackProducerGone {
            instance_id: None,
            action_name: "lease".to_owned(),
        };
        assert!(matches!(
            goals_down("lease", &gone),
            Event::GoalsDown { down: Down::DaemonLost, why } if why == Down::DaemonLost.text()
        ));
        let ended = peppygen::Error::Node("the goal ended".into());
        assert!(matches!(
            goals_down("changes", &ended),
            Event::GoalsDown { down: Down::Starting, why } if why == "the changes goal of the fleet ended"
        ));
    }

    /// The goals go down before their cancels end, however long those take,
    /// and the node's stop ends the wait for them. The clock is paused, so
    /// the bound on the wait passes only once nothing else can run.
    #[tokio::test(start_paused = true)]
    async fn the_goals_go_down_before_their_cancels_answer_and_a_stop_ends_the_wait() {
        let (events, mut heard) = mpsc::unbounded_channel();
        let stopping = CancellationToken::new();
        let ending = tokio::spawn({
            let stopping = stopping.clone();
            async move {
                let error = peppygen::Error::Node("the goal ended".into());
                let cancels_unanswered = std::future::pending::<()>();
                goals_ended("lease", error, &events, &stopping, cancels_unanswered).await
            }
        });
        let bound = Duration::from_secs(60);
        let down = tokio::time::timeout(bound, heard.recv()).await;
        assert!(
            matches!(down, Ok(Some(Event::GoalsDown { .. }))),
            "the goals go down while their cancels run: {down:?}"
        );
        stopping.cancel();
        let ended = tokio::time::timeout(bound, ending).await;
        assert!(matches!(ended, Ok(Ok(None))), "{ended:?}");
    }
}
