//! The reset of the bound robots of a run before the stage that the run
//! starts at or jumps to, in three steps, each through the host as every
//! call of a run: get_state of each instance of item_manipulation:v1, and a
//! refusal that names each robot and gripper that holds an item, before any
//! other call; move_to_ready of each instance of postures:v1 with
//! `duration_s` 0, after the move check, so that the arms clear the cameras
//! before the first perception of the stage; and forget of each instance of
//! brain_model:v1, so that the stage perceives the scene again. An alert of
//! severity 2 or 3 that stands on a bound robot refuses each move and each
//! forget. A fault of a bound robot that comes during the reset (an alert of
//! severity 2 or 3, or a stop of the simulation clock) refuses the reset, as
//! it fails a step of a lane, and a stop of the run ends it: each cancels the
//! call it meets, which settles before the reset ends. A call that its robot
//! refuses with `halted`, and a goal that another client cancelled while the
//! stack is halted, stop the run halted.

use serde_json::{Value as Json, json};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use workflow_documents::{Located, Name};

use super::RunCtx;
use super::failure::{DirectorKind, Failure, HALTED_KIND, RESOURCE_UNAVAILABLE, TIMEOUT};
use super::host::{CallEnd, Host};
use super::lane::Stop;
use super::plan::{MemberKind, Target};

/// The bound of get_state and of forget, on the run clock: that of a
/// service of a node.
const SERVICE_BOUND_NS: u64 = 10_000_000_000;
/// The bound of move_to_ready, on the run clock: the longest duration and
/// settle timeout that a robot admits.
const MOVE_BOUND_NS: u64 = 125_000_000_000;

/// Why a reset did not complete.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum ResetEnd {
    /// A gripper holds an item, an alert stands, a fault came, a call of the
    /// reset failed, or a call has no target: the message names the robot
    /// and the cause.
    Refused(Located),
    /// A stop of the run ended the reset.
    Stopped(Stop),
}

/// Resets the bound robots of the run, as the module says, with the faults
/// that came since `faults` started. The refusal of an alert or a fault
/// tells the person to do `again` once it clears.
pub(crate) async fn reset<H: Host>(
    ctx: &RunCtx<'_, H>,
    mut faults: Faults,
    again: &str,
) -> Result<(), ResetEnd> {
    let calls = &ctx.plan.reset;
    if let Some(unresolved) = calls.unresolved.first() {
        return Err(ResetEnd::Refused(unresolved.clone()));
    }
    let mut held = Vec::new();
    for target in &calls.get_state {
        let state =
            reset_call(ctx, target, json!({}), SERVICE_BOUND_NS, &mut faults, again).await?;
        if let Some(holds) = holds_an_item(ctx, target, &state) {
            held.push(holds);
        }
    }
    if let Some(first) = held.first() {
        let message: Vec<String> = held.iter().map(|holds| holds.message.clone()).collect();
        return Err(ResetEnd::Refused(Located {
            at: first.at.clone(),
            message: format!(
                "{}; the director calls no move and no forget while a gripper holds an item: take the item out of the gripper, then try again",
                message.join("; ")
            ),
        }));
    }
    for target in &calls.move_to_ready {
        no_standing_alert(ctx, again)?;
        let request = json!({ "duration_s": 0.0 });
        reset_call(ctx, target, request, MOVE_BOUND_NS, &mut faults, again).await?;
    }
    for target in &calls.forget {
        no_standing_alert(ctx, again)?;
        reset_call(ctx, target, json!({}), SERVICE_BOUND_NS, &mut faults, again).await?;
    }
    Ok(())
}

/// The refusal of the next call of the reset while an alert of severity 2
/// or 3 stands on a bound robot: one that came since the run or the jump
/// read the alerts, or during a call of the reset.
fn no_standing_alert<H: Host>(ctx: &RunCtx<'_, H>, again: &str) -> Result<(), ResetEnd> {
    match super::alert_refusal(ctx, ctx.plan.roles.keys(), again) {
        Some(refusal) => Err(ResetEnd::Refused(refusal)),
        None => Ok(()),
    }
}

/// The faults of the bound robots that come once the run runs for a reset:
/// an alert of severity 2 or 3, or a stop of the simulation clock. The
/// caller starts them before the run runs, so that the reset reads each
/// fault that came since. The reset reads them and leaves them to the
/// lanes of their roles, as it found them.
pub(crate) struct Faults(Vec<(Name, watch::Receiver<Option<Failure>>)>);

impl Faults {
    /// The faults that come from now on.
    pub(crate) fn from_now<H: Host>(ctx: &RunCtx<'_, H>) -> Faults {
        Faults(
            ctx.faults
                .iter()
                .map(|(role, fault)| (role.clone(), fault.subscribe()))
                .collect(),
        )
    }

    /// The first fault, with its role, that came since the last read.
    fn came(&mut self) -> Option<(Name, Failure)> {
        self.0.iter_mut().find_map(|(role, fault)| {
            if !fault.has_changed().unwrap_or(false) {
                return None;
            }
            let failure = fault.borrow_and_update().clone()?;
            Some((role.clone(), failure))
        })
    }

    /// The next fault that comes, with its role.
    async fn next(&mut self) -> (Name, Failure) {
        loop {
            if let Some(fault) = self.came() {
                return fault;
            }
            if self.0.is_empty() {
                return std::future::pending().await;
            }
            let changes = self
                .0
                .iter_mut()
                .map(|(_, fault)| Box::pin(fault.changed()));
            let (changed, index, others) = futures::future::select_all(changes).await;
            drop(others);
            // The faults of a run close with the run alone.
            if changed.is_err() {
                return std::future::pending().await;
            }
            let (role, fault) = &self.0[index];
            if let Some(failure) = fault.borrow().clone() {
                return (role.clone(), failure);
            }
        }
    }
}

/// The refusal of a reset that a fault of `role` ended.
fn fault_refusal<H: Host>(
    ctx: &RunCtx<'_, H>,
    role: &Name,
    failure: &Failure,
    again: &str,
) -> ResetEnd {
    let robot = &ctx.plan.roles[role].robot;
    ResetEnd::Refused(Located {
        at: role.to_string(),
        message: format!(
            "a fault of `{robot}` stops the reset of the robots, {}: {}; {again} once it clears",
            failure.kind, failure.message
        ),
    })
}

/// What ended a call of the reset before its answer.
enum Interruption {
    /// Its bound on the run clock.
    Bound,
    /// A stop of the run.
    Stop(Stop),
    /// A fault of a bound robot, with its role.
    Fault(Name, Failure),
}

/// The refusal of the robot of `target` whose get_state `state` says that a
/// gripper holds an item, naming each such gripper; none when no gripper
/// holds one.
fn holds_an_item<H: Host>(ctx: &RunCtx<'_, H>, target: &Target, state: &Json) -> Option<Located> {
    let names = state["gripper_names"].as_array();
    let holding = state["holding"].as_array()?;
    let grippers: Vec<String> = holding
        .iter()
        .enumerate()
        .filter(|(_, held)| held.as_bool() == Some(true))
        .map(|(index, _)| {
            let name = names
                .and_then(|names| names.get(index))
                .and_then(Json::as_str)
                .map_or_else(|| format!("#{index}"), str::to_owned);
            format!("`{name}`")
        })
        .collect();
    if grippers.is_empty() {
        return None;
    }
    let robot = &ctx.plan.roles[&target.role].robot;
    let (noun, grippers) = match grippers.as_slice() {
        [one] => ("gripper", one.clone()),
        [first @ .., last] => ("grippers", format!("{} and {last}", first.join(", "))),
        [] => unreachable!("one gripper at least holds an item"),
    };
    Some(Located {
        at: target.role.to_string(),
        message: format!(
            "`{robot}` holds an item in its {noun} {grippers}, as get_state of `{}` says",
            target.producer.instance_id
        ),
    })
}

/// One call of the reset, within `bound_ns` on the run clock: its answer,
/// or the end of the reset that the call gives. A goal that its bound, a
/// stop of the run or a fault of `faults` ends is cancelled, and settles
/// first; a call of a service is dropped. A fault that came before the call
/// refuses it.
async fn reset_call<H: Host>(
    ctx: &RunCtx<'_, H>,
    target: &Target,
    request: Json,
    bound_ns: u64,
    faults: &mut Faults,
    again: &str,
) -> Result<Json, ResetEnd> {
    if let Some(stop) = *ctx.stop.borrow() {
        return Err(ResetEnd::Stopped(stop));
    }
    if let Some((role, failure)) = faults.came() {
        return Err(fault_refusal(ctx, &role, &failure, again));
    }
    let cancel = CancellationToken::new();
    let deadline = ctx.host.now() + bound_ns;
    let call = ctx.host.call(target, request, cancel.clone(), None);
    tokio::pin!(call);
    let interrupted = tokio::select! {
        biased;
        end = &mut call => return answer_of(ctx, target, end).await,
        () = ctx.host.until("", deadline) => Interruption::Bound,
        stop = ctx.until_stopped() => Interruption::Stop(stop),
        (role, failure) = faults.next() => Interruption::Fault(role, failure),
    };
    cancel.cancel();
    let settled = match target.kind {
        MemberKind::Action => Some((&mut call).await),
        MemberKind::Service => None,
    };
    match interrupted {
        Interruption::Stop(stop) => return Err(ResetEnd::Stopped(stop)),
        Interruption::Fault(role, failure) => {
            return Err(fault_refusal(ctx, &role, &failure, again));
        }
        Interruption::Bound => {}
    }
    match settled {
        Some(CallEnd::Unknown) => answer_of(ctx, target, CallEnd::Unknown).await,
        _ => Err(refused(
            ctx,
            target,
            &Failure::new(
                TIMEOUT,
                format!(
                    "it gave no answer within its bound of {} s",
                    bound_ns / 1_000_000_000
                ),
            ),
        )),
    }
}

/// The answer of a call of the reset that ended `end`.
async fn answer_of<H: Host>(
    ctx: &RunCtx<'_, H>,
    target: &Target,
    end: CallEnd,
) -> Result<Json, ResetEnd> {
    let failure = match end {
        CallEnd::Completed(answer) => return Ok(answer),
        CallEnd::Refused(failure) | CallEnd::Failed(failure) if failure.kind == HALTED_KIND => {
            return Err(ResetEnd::Stopped(ctx.stop_for_the_halt()));
        }
        CallEnd::Refused(failure) | CallEnd::Failed(failure) => failure,
        CallEnd::Cancelled { asked, reason } => {
            if !asked && let Some(stop) = ctx.halt_of_a_cancel(target).await {
                return Err(ResetEnd::Stopped(stop));
            }
            Failure::of(
                DirectorKind::Stopped,
                format!("another client stopped the goal: {reason}"),
            )
        }
        CallEnd::Unknown => Failure::new(
            RESOURCE_UNAVAILABLE,
            "the goal did not end within the cancel timeout; the robot is in an unknown state",
        ),
        CallEnd::MoveRefused { halted, message } => {
            let stop = Stop::of_halt(halted);
            ctx.stop_run(stop, &message);
            return Err(ResetEnd::Stopped(stop));
        }
    };
    Err(refused(ctx, target, &failure))
}

/// The refusal of a reset whose call on `target` failed with `failure`.
fn refused<H: Host>(ctx: &RunCtx<'_, H>, target: &Target, failure: &Failure) -> ResetEnd {
    let robot = &ctx.plan.roles[&target.role].robot;
    ResetEnd::Refused(Located {
        at: target.role.to_string(),
        message: format!(
            "the reset call `{}.{}` on `{}` of `{robot}` failed with {}: {}",
            target.contract,
            target.member,
            target.producer.instance_id,
            failure.kind,
            failure.message
        ),
    })
}
