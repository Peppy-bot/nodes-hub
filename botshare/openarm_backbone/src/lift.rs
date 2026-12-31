use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use control_core::{
    node_clock::wire_from_ns, robot_tree::RobotTree, serving, stop_reason::stop_reason,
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
use tracing::error;

use crate::{
    base::port::payload,
    clock,
    motion::{LiftStep, Motion},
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
    let commands = joint_setpoints::declare_publisher(&runner).await?;
    let reports = lift_states::declare_publisher(&runner).await?;
    let transforms = transforms::declare_publisher(&runner).await?;
    let publisher = Publisher {
        core_node: runner.processor().bound_core_node().to_owned(),
        instance_id: runner.processor().bound_instance_id().to_owned(),
    };
    let lift = frames
        .description
        .lift()
        .expect("validated lift")
        .expect("mobile arms have a lift");
    let publish = async |state: LiftState| -> Result<()> {
        let positions = HashMap::from([(lift.joint.as_str(), state.position)]);
        let msg = frames
            .description
            .moving_message_at(&positions, state.timestamp, frames.started)
            .map_err(|e| peppygen::Error::Node(Box::new(e)))?;
        if let Err(e) = frames.tree.take_moving(&publisher, &msg) {
            error!("lift transform: {e}");
        }
        transforms.publish(payload(msg)?).await?;
        reports
            .publish(lift_states::build_message(
                state.timestamp,
                state.position,
                state.velocity,
            )?)
            .await?;
        Ok(())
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
            next = states.next() => {
                let Some((_, report)) = next? else { return Ok(()) };
                let Some(ns) = clock::now_ns() else { continue };
                let state = LiftState {
                    position: report.positions[0],
                    velocity: report.velocities[0],
                    timestamp: report.timestamp,
                };
                if turn.is_none() || link.linked_turn() != turn || !motion.observe(state, ns) { continue }
                publish(state).await?;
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
            publish(report).await?;
        }
        if let Some(command) = step.command
            && turn.is_some()
            && link.linked_turn() == turn
        {
            commands
                .publish(
                    device,
                    joint_setpoints::build_message(
                        wire_from_ns(ns),
                        [command.position],
                        [command.velocity],
                        Vec::new(),
                    )?,
                )
                .await?;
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
