//! The drive controls' task: it follows the `base` slot's pair, reads the base's
//! drive_states, takes the page's controls and the lift's measured positions from the
//! owner, asks the lift's describe_lift, and sends the stream's setpoints and the lift's
//! goals, all on the node's clock, and tells the owner what the panel shows whenever it
//! changes. It is the one sender on the slot and the one caller of the lift's node. A
//! failed declaration of the slot's publisher or subscription cancels the node, as the
//! command stream's does.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;

use control_core::drive_controls::{
    LiftDescription, LiftLimits, LiftOrder, StepEnd, StepGoal, Timeline, UnreadableDescription,
    VelocityRanges,
};
use control_core::latched_log::LatchedLog;
use control_core::receiving;
use control_core::twist::PlanarTwist;
use peppygen::consumed_actions::lift_motion::move_lift;
use peppygen::consumed_services::lift_state::describe_lift;
use peppygen::paired_topics::base::drive_setpoints;
use peppygen::paired_topics::base::drive_states::{
    self, MessageAngularLimits, MessageLinearLimits,
};
use peppygen::{DEFAULT_FEEDBACK_BOUND, NodeRunner};
use peppylib::TopicPublisher;
use peppylib::messaging::ProducerRef;
use peppylib::runtime::CancellationToken;
use tokio::sync::mpsc;
use tokio::time::MissedTickBehavior;
use tracing::{error, warn};

use crate::drive::{DriveStatus, Driver, PageEvent};
use crate::owner::Feedback;

/// How often the task reads the node's clock, in wall time: a fifth of a stream step, so a
/// setpoint leaves within 0.01 s of its step on a clock that runs at the wall's rate or
/// slower.
const CLOCK_POLL: Duration = Duration::from_millis(10);
/// How long the lift's node may take to answer a goal, a cancel or a describe_lift (wall
/// time): a round trip on the mesh, as xr_commander bounds its goal sends and cancels.
const LIFT_ANSWER: Duration = Duration::from_secs(2);
/// How long the task waits for the result of a goal of a step (wall time): a move_lift
/// runs its plan in at most 60 s and settles within at most 60 s after, as lift_motion
/// bounds duration_s and settle_timeout_s.
const STEP_RESULT: Duration = Duration::from_secs(120);

/// What the owner hands the drive controls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DriveEvent {
    /// What the page told.
    Page(PageEvent),
    /// The lift's measured position (m), as lift_states gives it.
    LiftMeasured(f64),
}

/// The producers of the lift the drive controls step: of lift_state, which answers its
/// describe_lift, and of lift_motion, which takes its move_lift.
pub struct LiftNodes {
    pub state: ProducerRef,
    pub motion: ProducerRef,
}

impl LiftNodes {
    /// The producers the node's lift_state and lift_motion slots bind, while both are
    /// bound.
    pub fn bound(runner: &NodeRunner) -> Option<Self> {
        Some(Self {
            state: describe_lift::bound_producer(runner)?.clone(),
            motion: move_lift::bound_producer(runner)?.clone(),
        })
    }
}

/// What the tasks that call the lift's node tell the drive controls' task.
enum LiftEvent {
    /// The lift's describe_lift answered.
    DescriptionRead(Result<LiftDescription, String>),
    /// The lift's node accepted the goal of a step: its handle.
    Accepted(Arc<move_lift::ActionHandle>),
    /// The goal of a step was refused, or could not be sent: why.
    Refused(String),
    /// The accepted goal ended.
    Ended(StepEnd),
}

/// The node's clock now (ns since the Unix epoch), `None` while it has given no time.
fn node_clock_ns() -> Option<i64> {
    peppygen::clock::now_ns()
        .ok()
        .and_then(|ns| i64::try_from(ns).ok())
}

/// The velocity ranges of the limits a drive_states gives, `linear` and `angular`.
fn velocity_ranges(linear: &MessageLinearLimits, angular: &MessageAngularLimits) -> VelocityRanges {
    VelocityRanges {
        min_velocity: linear.min_velocity,
        max_velocity: linear.max_velocity,
        min_rate: angular.min_rate,
        max_rate: angular.max_rate,
    }
}

/// Runs the drive controls until `token` cancels, stepping the lift of `lift`'s producers
/// while it has them: the owner's events arrive on `events`, and each change of what the
/// panel shows goes to the owner on `feedback`.
pub async fn run(
    runner: Arc<NodeRunner>,
    mut events: mpsc::UnboundedReceiver<DriveEvent>,
    feedback: mpsc::Sender<Feedback>,
    token: CancellationToken,
    lift: Option<LiftNodes>,
) {
    let (publisher, mut states) = match tokio::try_join!(
        drive_setpoints::declare_publisher(&runner),
        drive_states::subscribe(&runner),
    ) {
        Ok(declared) => declared,
        Err(e) => {
            error!("declare the base slot's drive_setpoints and drive_states: {e}");
            return token.cancel();
        }
    };
    // Each drive_states, with the pair it came on, as it arrives.
    let (arrivals, mut arrived) = mpsc::unbounded_channel();
    let receiving_token = token.clone();
    tokio::spawn(async move {
        receiving::receive(
            "drive_states",
            receiving_token.cancelled(),
            async move || states.next().await,
            async move |received| match arrivals.send(received) {
                Ok(()) => ControlFlow::Continue(()),
                Err(_) => ControlFlow::Break(()),
            },
        )
        .await;
    });
    // What the calls of the lift's node give back.
    let (lift_told, mut lift_events) = mpsc::unbounded_channel();
    // The handle of the goal of a step that the lift's node accepted, until it ends.
    let mut running: Option<Arc<move_lift::ActionHandle>> = None;
    let mut timeline = Timeline::default();
    let mut driver = if lift.is_some() {
        Driver::stepping_a_lift()
    } else {
        Driver::default()
    };
    let mut told: Option<DriveStatus> = None;
    let unreadable_states = LatchedLog::warn("reading the base's drive_states");
    let unreadable_lift = LatchedLog::warn("reading the lift's lift_states");
    let pair_reads = LatchedLog::warn("reading the base slot's pair");
    let sends = LatchedLog::warn("sending drive_setpoints");
    let mut tick = tokio::time::interval(CLOCK_POLL);
    tick.set_missed_tick_behavior(MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = token.cancelled() => return,
            event = events.recv() => {
                let Some(event) = event else {
                    return;
                };
                let now_ns = timeline.at(node_clock_ns());
                match event {
                    DriveEvent::Page(event) => driver.page(event, now_ns),
                    DriveEvent::LiftMeasured(position) => {
                        let Some(now_ns) = now_ns else {
                            continue;
                        };
                        match driver.lift_states(position, now_ns) {
                            Ok(()) => unreadable_lift.success(),
                            Err(e) => unreadable_lift.failure(e),
                        }
                    }
                }
            }
            received = arrived.recv() => {
                let Some((pair, message)) = received else {
                    return;
                };
                let Some(now_ns) = timeline.at(node_clock_ns()) else {
                    continue;
                };
                let ranges = velocity_ranges(&message.linear_limits, &message.angular_limits);
                match driver.report(&pair, &message.follow_state, &ranges, &message.mode, now_ns) {
                    Ok(()) => unreadable_states.success(),
                    Err(e) => unreadable_states.failure(e),
                }
            }
            event = lift_events.recv() => {
                let Some(event) = event else {
                    return;
                };
                let order = match event {
                    LiftEvent::DescriptionRead(read) => {
                        driver.description_read(read);
                        None
                    }
                    LiftEvent::Accepted(goal) => {
                        running = Some(goal);
                        driver.lift_answered(Ok(()))
                    }
                    LiftEvent::Refused(why) => driver.lift_answered(Err(why)),
                    LiftEvent::Ended(end) => {
                        running = None;
                        driver.lift_ended(end);
                        None
                    }
                };
                if let (Some(order), Some(lift)) = (order, &lift) {
                    order_lift(&runner, lift, order, running.as_ref(), &lift_told);
                }
            }
            _ = tick.tick() => {
                let Some(now_ns) = timeline.at(node_clock_ns()) else {
                    continue;
                };
                match drive_setpoints::paired(&runner) {
                    Ok(paired) => {
                        pair_reads.success();
                        driver.follow_pair(paired);
                    }
                    Err(e) => {
                        pair_reads.failure(e);
                        continue;
                    }
                }
                if let Some(lift) = &lift
                    && driver.description_to_ask()
                {
                    tokio::spawn(read_description(runner.clone(), lift.state.clone(), lift_told.clone()));
                }
                let orders = driver.step(now_ns);
                for setpoint in orders.setpoints {
                    match send(&publisher, setpoint).await {
                        Ok(()) => sends.success(),
                        Err(e) => sends.failure(e),
                    }
                }
                if let (Some(order), Some(lift)) = (orders.lift, &lift) {
                    order_lift(&runner, lift, order, running.as_ref(), &lift_told);
                }
                let status = driver.status(now_ns);
                if told.as_ref() == Some(&status) {
                    continue;
                }
                if feedback.send(Feedback::Drive(status.clone())).await.is_err() {
                    return;
                }
                told = Some(status);
            }
        }
    }
}

/// Sends `setpoint` to the slot's pair as drive_link's leader: in the robot frame at the
/// latest time, a setpoint with no frame and no timestamp, its linear velocity [x, y, 0]
/// and its angular velocity [0, 0, turn].
async fn send(publisher: &TopicPublisher, setpoint: PlanarTwist) -> Result<(), String> {
    let [x, y, turn] = setpoint.axes();
    let payload = drive_setpoints::build_message(None, None, [x, y, 0.0], [0.0, 0.0, turn])
        .map_err(|e| e.to_string())?;
    publisher.publish(payload).await.map_err(|e| e.to_string())
}

/// Runs `order` for the lift's node: a goal is sent from a task of its own, which tells
/// the drive controls' task its answer and then its end; a cancel goes to the goal that
/// `running` holds.
fn order_lift(
    runner: &Arc<NodeRunner>,
    lift: &LiftNodes,
    order: LiftOrder,
    running: Option<&Arc<move_lift::ActionHandle>>,
    told: &mpsc::UnboundedSender<LiftEvent>,
) {
    match order {
        LiftOrder::Send(goal) => {
            tokio::spawn(run_step(
                runner.clone(),
                lift.motion.clone(),
                goal,
                told.clone(),
            ));
        }
        LiftOrder::Cancel => match running {
            Some(goal) => {
                tokio::spawn(cancel_step(goal.clone()));
            }
            None => warn!("a cancel of a lift step came with no goal accepted"),
        },
    }
}

/// Sends `goal` to `motion`, and tells the drive controls' task its answer and, once
/// accepted, its end.
async fn run_step(
    runner: Arc<NodeRunner>,
    motion: ProducerRef,
    goal: StepGoal,
    told: mpsc::UnboundedSender<LiftEvent>,
) {
    let request = move_lift::GoalRequest {
        joint_position: goal.joint_position,
        duration_s: goal.duration_s,
        settle_tolerance_m: goal.settle_tolerance_m,
        settle_timeout_s: goal.settle_timeout_s,
    };
    let fired = move_lift::ActionHandle::fire_goal(
        &runner,
        &motion,
        LIFT_ANSWER,
        request,
        DEFAULT_FEEDBACK_BOUND,
    )
    .await;
    let handle = match fired {
        Ok(handle) => handle,
        Err(e) => {
            // The task is gone only once the node stops.
            let _ = told.send(LiftEvent::Refused(format!(
                "the goal could not be sent: {e}"
            )));
            return;
        }
    };
    if let Some(refusal) = &handle.refusal {
        let _ = told.send(LiftEvent::Refused(refusal.to_string()));
        return;
    }
    let handle = Arc::new(handle);
    if told.send(LiftEvent::Accepted(handle.clone())).is_err() {
        return;
    }
    let end = step_end(handle.get_result(STEP_RESULT).await);
    let _ = told.send(LiftEvent::Ended(end));
}

/// How a goal of a step ended, from its result.
fn step_end(result: peppygen::Result<move_lift::ResultResponse>) -> StepEnd {
    let response = match result {
        Ok(response) => response,
        Err(e) => {
            return StepEnd::Failed {
                why: format!("the goal's result did not come: {e}"),
            };
        }
    };
    match response.outcome {
        move_lift::ResultOutcome::Completed(_) => StepEnd::Completed,
        move_lift::ResultOutcome::Cancelled { reason, .. } => StepEnd::Cancelled { reason },
        move_lift::ResultOutcome::Failed(failure) => StepEnd::Failed {
            why: failure.to_string(),
        },
        move_lift::ResultOutcome::Abandoned | move_lift::ResultOutcome::Expired => {
            StepEnd::Failed {
                why: "the lift's node ended the goal with no result".to_owned(),
            }
        }
    }
}

/// Cancels `goal`; a cancel that fails is logged, and the goal's end still reaches the
/// drive controls' task from its own task.
async fn cancel_step(goal: Arc<move_lift::ActionHandle>) {
    if let Err(e) = goal.cancel_goal(LIFT_ANSWER).await {
        warn!("the cancel of a lift step failed: {e}");
    }
}

/// Asks the describe_lift of `state`, and tells the drive controls' task what it gives,
/// or why it cannot be read.
async fn read_description(
    runner: Arc<NodeRunner>,
    state: ProducerRef,
    told: mpsc::UnboundedSender<LiftEvent>,
) {
    let read = match describe_lift::poll(&runner, &state, LIFT_ANSWER).await {
        Ok(response) => description_of(&response.data).map_err(|e| e.to_string()),
        Err(e) => Err(e.to_string()),
    };
    let _ = told.send(LiftEvent::DescriptionRead(read));
}

/// What a describe_lift answer gives the steps: the lift's limits, the positions of its
/// named states and its step length.
fn description_of(
    data: &describe_lift::ResponseData,
) -> Result<LiftDescription, UnreadableDescription> {
    let limits = LiftLimits::parse(data.lower_limit, data.upper_limit, data.max_velocity)?;
    let named_states = data
        .named_states
        .iter()
        .map(|state| state.joint_position)
        .collect();
    LiftDescription::parse(limits, named_states, data.step_length)
}
