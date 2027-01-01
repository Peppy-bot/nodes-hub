use std::collections::HashMap;
use std::future::Future;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::{
    latched_log::LatchedLog, node_clock::wire_from_ns, robot_tree::RobotTree, serving,
    stop_reason::stop_reason,
};
use frame_tree::Publisher;
use lift_control_core::{End, FailureKind, LiftGoalFields, LiftModel, LiftState, Signal};
use peppygen::consumed_topics::lift::joint_states;
use peppygen::emitted_topics::{
    lift::joint_setpoints, lift_state::lift_states, transforms::transforms,
};
use peppygen::exposed_actions::lift_motion::move_lift;
use peppygen::exposed_services::lift_state::describe_lift;
use peppygen::{NodeRunner, Result, write_access};
use robot_description::RobotDescription;
use tokio::sync::{mpsc, oneshot};
use tokio::time::{self, sleep_until};
use tracing::error;

use crate::{
    clock,
    motion::{LiftStep, Motion},
    publish::Slot,
};

pub const SLOT: &str = "lift";

control_core::member_failure_kinds!(
    FailureKind {Rejected,PreconditionFailed,ResourceUnavailable,AttemptFailed,Timeout,Halted,LeaderStreaming}
    => Member { move_lift::FailureKind }
);

pub async fn describe(runner: Arc<NodeRunner>, model: LiftModel) {
    let lift = model.lift();
    let response = describe_lift::Response::new(
        lift.name.clone(),
        lift.joint.clone(),
        lift.lower,
        lift.upper,
        lift.max_velocity,
        lift.max_effort,
        lift.named_states
            .as_slice()
            .iter()
            .map(|s| describe_lift::ResponseNamedStatesItem {
                name: s.name.clone(),
                joint_position: s.joint_position,
            })
            .collect(),
        model.step_length(),
    );
    serving::serve(
        "describe_lift",
        runner.cancellation_token().cancelled(),
        || describe_lift::handle_requests(&runner, |_| Ok(response.clone())),
    )
    .await;
}

pub enum Request {
    Stop {
        reason: String,
        reply: oneshot::Sender<Vec<String>>,
    },
    Cancel {
        id: u64,
        reason: String,
    },
}

pub async fn goals(
    runner: Arc<NodeRunner>,
    motion: Motion,
    sender: mpsc::Sender<Request>,
) -> Result<()> {
    let mut handle = move_lift::ActionHandle::expose(&runner).await?;
    let mut id = 0u64;
    let mut replies = tokio::task::JoinSet::new();
    loop {
        let (mut outcome, ctx) = control_core::next_goal!(handle, move_lift, |data| {
            let state = motion.fleet.confirm(&runner);
            if let Some(f) = state.refusal() {
                Err((member_kind(FailureKind::from(f.kind)), f.message))
            } else {
                motion
                    .start_lift(
                        id,
                        LiftGoalFields {
                            joint_position: data.joint_position,
                            duration_s: data.duration_s,
                            settle_tolerance_m: data.settle_tolerance_m,
                            settle_timeout_s: data.settle_timeout_s,
                        },
                    )
                    .map_err(|f| (member_kind(f.kind), f.message))
            }
        });
        let started = Instant::now();
        let requests = sender.clone();
        while let Some(done) = replies.try_join_next() {
            if let Err(error) = done {
                error!("move_lift result: {error}");
            }
        }
        replies.spawn(async move {
            let end = tokio::select! {
                biased;
                end = &mut outcome => end,
                () = ctx.cancel_signal() => {
                    let reason = ctx.cancel_cause().map(|c| c.reason().to_string()).unwrap_or_default();
                    let _ = requests.send(Request::Cancel { id, reason }).await;
                    outcome.await
                }
            };
            let elapsed = started.elapsed().as_secs_f64();
            let result = match end {
                Ok(End::Completed(position)) => ctx.complete(position, elapsed).await,
                Ok(End::Cancelled { position, reason }) => {
                    ctx.complete_cancelled(reason, position, elapsed).await
                }
                Ok(End::Failed(f)) => ctx.fail(member_kind(f.kind), f.message).await,
                Err(_) => ctx.fail(move_lift::FailureKind::AttemptFailed, "lift loop exited").await,
            };
            if let Err(error) = result {
                error!("move_lift result: {error}");
            }
        });
        id = id.wrapping_add(1);
    }
}

pub struct Transforms {
    pub description: &'static RobotDescription,
    pub started: SystemTime,
    pub tree: Arc<RobotTree>,
}

// Only the subscription waits after a decode error. Control ticks and stops
// can interrupt the wait without resetting its deadline.
struct LiftReports {
    retry_at: Option<time::Instant>,
    errors: LatchedLog,
}

impl LiftReports {
    fn new() -> Self {
        Self {
            retry_at: None,
            errors: LatchedLog::error("lift joint_states receive"),
        }
    }

    async fn next<M>(
        &mut self,
        read: impl Future<Output = Result<Option<M>>>,
    ) -> ControlFlow<(), Option<M>> {
        const RECEIVE_ERROR_BACKOFF: Duration = Duration::from_millis(100);
        if let Some(at) = self.retry_at {
            sleep_until(at).await;
        }
        match read.await {
            Ok(Some(message)) => {
                self.retry_at = None;
                self.errors.success();
                ControlFlow::Continue(Some(message))
            }
            Ok(None) => ControlFlow::Break(()),
            Err(error) => {
                self.errors.failure(error);
                self.retry_at = Some(time::Instant::now() + RECEIVE_ERROR_BACKOFF);
                ControlFlow::Continue(None)
            }
        }
    }
}

async fn command_slot(runner: &NodeRunner) -> Result<Slot> {
    Ok(Slot::follower(
        "lift joint_setpoints",
        Some(write_access::lift::bound_producer(runner)),
        joint_setpoints::declare_publisher(runner).await?,
    ))
}

pub async fn run(
    runner: Arc<NodeRunner>,
    motion: Motion,
    mut requests: mpsc::Receiver<Request>,
    frames: Transforms,
    period: Duration,
) -> Result<()> {
    let device = write_access::lift::bound_producer(&runner);
    let link = runner.endpoint_writer(SLOT, device).await?;
    let mut turn = link.linked_turn();
    let mut states = joint_states::subscribe(&runner).await?;
    let mut feedback = LiftReports::new();
    let commands = command_slot(&runner).await?;
    let reports = Slot::readers(
        "lift_states",
        lift_states::declare_publisher(&runner).await?,
    );
    let transforms = Slot::readers(
        "lift transforms",
        transforms::declare_publisher(&runner).await?,
    );
    let publisher = Publisher {
        core_node: runner.processor().bound_core_node().to_owned(),
        instance_id: runner.processor().bound_instance_id().to_owned(),
    };
    let lift = frames
        .description
        .lift()
        .expect("validated lift")
        .expect("mobile arms have a lift");
    let publish = async |state: LiftState| {
        let positions = HashMap::from([(lift.joint.as_str(), state.position)]);
        let message =
            frames
                .description
                .moving_message_at(&positions, state.timestamp, frames.started);
        transforms
            .publish_transforms(&frames.tree, &publisher, message)
            .await;
        reports
            .publish(lift_states::build_message(
                state.timestamp,
                state.position,
                state.velocity,
            ))
            .await;
    };
    let mut stops = motion.fleet.interruptions.subscribe();
    let mut ticks = motion.clock.clone();
    let mut steps = motion
        .clock
        .steps(period)
        .expect("valid coordination period");
    loop {
        let current = link.linked_turn();
        if turn != current {
            if turn.is_some() {
                motion.lost_lift();
            }
            turn = current;
        }
        let mut stop = None;
        let mut fleet_hold = None;
        let signal = tokio::select! {
            biased;
            () = runner.cancellation_token().cancelled() => return Ok(()),
            true = link.wait_unlinked(), if turn.is_some() => continue,
            true = link.wait_linked(), if turn.is_none() => continue,
            Ok(()) = stops.changed() => {
                motion.flush();
                fleet_hold = Some(stops.borrow_and_update().clone());
                Signal::Run
            }
            request = requests.recv() => match request {
                Some(Request::Stop { reason, reply }) => {
                    stop = Some(reply);
                    Signal::Cancel(stop_reason(&reason))
                }
                Some(Request::Cancel { id, reason }) if motion.owns_lift(id) => Signal::Cancel(reason),
                Some(Request::Cancel { .. }) => continue,
                None => return Ok(()),
            },
            () = motion.wait_for_reset(&mut ticks) => Signal::Run,
            _ = steps.next_step() => Signal::Run,
            next = feedback.next(states.next()) => {
                let report = match next {
                    ControlFlow::Break(()) => return Ok(()),
                    ControlFlow::Continue(None) => continue,
                    ControlFlow::Continue(Some((_, report))) => report,
                };
                let Some(ns) = clock::now_ns() else { continue };
                let state = LiftState {
                    position: report.positions[0],
                    velocity: report.velocities[0],
                    timestamp: report.timestamp,
                };
                if turn.is_none() || link.linked_turn() != turn || !motion.observe(state, ns) { continue }
                publish(state).await;
                continue;
            }
        };
        let Some(LiftStep {
            ns,
            step,
            reply,
            report,
        }) = motion.step(signal, fleet_hold)
        else {
            if let Some(reply) = stop {
                let _ = reply.send(vec![]);
            }
            continue;
        };
        if let Some(report) = report {
            publish(report).await;
        }
        if let Some(command) = step.command
            && turn.is_some()
            && link.linked_turn() == turn
        {
            commands
                .publish(joint_setpoints::build_message(
                    wire_from_ns(ns),
                    [command.position],
                    [command.velocity],
                    Vec::new(),
                ))
                .await;
        }
        let stopped = step.end.is_some();
        if let (Some(reply), Some(end)) = (reply, step.end) {
            let _ = reply.send(end);
        }
        if let Some(reply) = stop {
            let _ = reply.send(if stopped {
                vec![SLOT.to_owned()]
            } else {
                vec![]
            });
        }
    }
}

#[cfg(test)]
#[path = "../tests/helpers/parameters.rs"]
mod parameters;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_bad_lift_report_leaves_the_subscription_open_until_it_closes() {
        use std::future::ready;
        let mut feedback = LiftReports::new();
        let error = peppygen::Error::Io(std::io::ErrorKind::InvalidData.into());
        assert_eq!(
            feedback.next::<u8>(ready(Err(error))).await,
            ControlFlow::Continue(None)
        );
        assert!(feedback.retry_at.is_some());
        assert_eq!(
            feedback.next(ready(Ok(Some(1)))).await,
            ControlFlow::Continue(Some(1))
        );
        assert!(feedback.retry_at.is_none());
        assert_eq!(
            feedback.next::<u8>(ready(Ok(None))).await,
            ControlFlow::Break(())
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_command_refused_between_turns_leaves_the_next_turn_usable() -> Result<()> {
        use peppygen::WriteAccess;
        use peppygen::fixtures::harness::{Config, Harness};

        let config = Config {
            parameters: Some(parameters::simulation()),
            ..Config::default()
        };
        let (harness, mocks) = Harness::start_with(config, |_, _| async { Ok(()) }).await?;
        let runner = harness.node_runner();
        let device = write_access::lift::bound_producer(runner);
        let commands = command_slot(runner).await?;
        let command =
            || joint_setpoints::build_message(SystemTime::UNIX_EPOCH, [0.1], [0.0], vec![]);
        assert_eq!(
            commands.publish(Err(peppygen::Error::ClockNotReady)).await,
            None
        );
        let lift = mocks.deps.lift;
        assert!(write_access::lift::wait_linked(runner, device).await?);
        lift.device.free().await;
        assert!(write_access::lift::wait_unlinked(runner, device).await?);
        assert_eq!(commands.publish(command()).await, Some(false));
        lift.device
            .link(&harness.node_producer_ref(), SLOT, WriteAccess::WhileLinked)
            .await?;
        assert!(write_access::lift::wait_linked(runner, device).await?);
        assert_eq!(commands.publish(command()).await, Some(true));
        harness.shutdown().await
    }
}
