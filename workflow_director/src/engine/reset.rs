//! The reset of the bound robots of a run before the stage that the run
//! starts at or jumps to, in three steps, each through the host as every
//! call of a run: get_state of each instance of item_manipulation:v1, and a
//! refusal that names each robot and gripper that holds an item, before any
//! other call; a refusal while an alert of severity 2 or 3 stands on a bound
//! robot, before any move; move_to_ready of each instance of postures:v1 with
//! `duration_s` 0, after the move check, so that the arms clear the cameras
//! before the first perception of the stage; and forget of each instance of
//! brain_model:v1, so that the stage perceives the scene again. A stop of the
//! run cancels the call it meets, which settles before the reset ends.

use serde_json::{Value as Json, json};
use tokio_util::sync::CancellationToken;
use workflow_documents::Located;

use super::RunCtx;
use super::failure::{DirectorKind, Failure, RESOURCE_UNAVAILABLE, TIMEOUT};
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
    /// A gripper holds an item, a call of the reset failed, or a call has
    /// no target: the message names the robot and the cause.
    Refused(Located),
    /// A stop of the run ended the reset.
    Stopped(Stop),
}

/// Resets the bound robots of the run, as the module says. The refusal of
/// an alert tells the person to do `again` once it clears.
pub(crate) async fn reset<H: Host>(ctx: &RunCtx<'_, H>, again: &str) -> Result<(), ResetEnd> {
    let calls = &ctx.plan.reset;
    if let Some(unresolved) = calls.unresolved.first() {
        return Err(ResetEnd::Refused(unresolved.clone()));
    }
    let mut held = Vec::new();
    for target in &calls.get_state {
        let state = reset_call(ctx, target, json!({}), SERVICE_BOUND_NS).await?;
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
    // An alert that came since the run or the jump read the alerts refuses
    // the moves, as it refuses a jump.
    if let Some(refusal) = super::alert_refusal(ctx, ctx.plan.roles.keys(), again) {
        return Err(ResetEnd::Refused(refusal));
    }
    for target in &calls.move_to_ready {
        reset_call(ctx, target, json!({ "duration_s": 0.0 }), MOVE_BOUND_NS).await?;
    }
    for target in &calls.forget {
        reset_call(ctx, target, json!({}), SERVICE_BOUND_NS).await?;
    }
    Ok(())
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
            target.producer.instance
        ),
    })
}

/// One call of the reset, within `bound_ns` on the run clock: its answer,
/// or the end of the reset that the call gives. A goal that its bound or a
/// stop of the run ends is cancelled, and settles first; a call of a
/// service is dropped.
async fn reset_call<H: Host>(
    ctx: &RunCtx<'_, H>,
    target: &Target,
    request: Json,
    bound_ns: u64,
) -> Result<Json, ResetEnd> {
    if let Some(stop) = *ctx.stop.borrow() {
        return Err(ResetEnd::Stopped(stop));
    }
    let cancel = CancellationToken::new();
    let deadline = ctx.host.now() + bound_ns;
    let call = ctx.host.call(target, request, cancel.clone(), None);
    tokio::pin!(call);
    let interrupted = tokio::select! {
        end = &mut call => return answer_of(ctx, target, end),
        () = ctx.host.until(deadline) => None,
        stop = ctx.until_stopped() => Some(stop),
    };
    cancel.cancel();
    let settled = match target.kind {
        MemberKind::Action => Some((&mut call).await),
        MemberKind::Service => None,
    };
    if let Some(stop) = interrupted {
        return Err(ResetEnd::Stopped(stop));
    }
    match settled {
        Some(CallEnd::Unknown) => answer_of(ctx, target, CallEnd::Unknown),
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
fn answer_of<H: Host>(
    ctx: &RunCtx<'_, H>,
    target: &Target,
    end: CallEnd,
) -> Result<Json, ResetEnd> {
    let failure = match end {
        CallEnd::Completed(answer) => return Ok(answer),
        CallEnd::Refused(failure) | CallEnd::Failed(failure) => failure,
        CallEnd::Cancelled { reason, .. } => Failure::of(
            DirectorKind::Stopped,
            format!("another client stopped the goal: {reason}"),
        ),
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
            target.contract, target.member, target.producer.instance, failure.kind, failure.message
        ),
    })
}
