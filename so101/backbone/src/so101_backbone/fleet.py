"""The backbone's side of the fleet of the stack, read through the daemon
target `fleet` (robot_leases): the follow of `changes` that feeds the halt
gate, the ask of `check_move` that confirms a halt before a goal is refused
for it, and the start of the servers that move or stop the robot at the
first fleet listing.

The follow keeps one `changes` goal running from setup on. Each feedback
gives the gate the halt as the listing after its change reads it; a feedback
whose change robot_leases does not name is logged and changes nothing. An end
or a failure of the goal gives the gate a loss of the feed, and the follow
starts again _RETRY_S later, at the listing of its new goal."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine

from control_core_py.halt import FeedEvent, HaltGate, Lost, MoveCheck, parse_feed_event
from control_core_py.robot_leases import UnknownChangeKind, UnknownMoveRefusalKind
from control_core_py.runtime import CancellationToken, Latch, log
from peppygen import NodeRunner
from peppygen.consumed_actions.fleet import changes
from peppygen.consumed_services.fleet import check_move

# How long the backbone waits for the daemon to answer the start of a
# `changes` goal or a `check_move`, as the headset waits for its calls of the
# fleet (xr_commander's fleet.Timing).
_DAEMON_ANSWER_WAIT_S = 2.0

# How long the backbone waits after a follow of `changes` ends before it
# follows again.
_RETRY_S = 1.0


async def _until_stopped(token: CancellationToken, work: Awaitable[None]) -> None:
    """Await `work` until it ends or the node stops: a stop cancels it, and
    an error of `work` propagates."""
    working = asyncio.ensure_future(work)
    stopped = asyncio.ensure_future(token.cancelled())
    try:
        await asyncio.wait([working, stopped], return_when=asyncio.FIRST_COMPLETED)
        if working.done():
            working.result()
    finally:
        working.cancel()
        stopped.cancel()
        await asyncio.gather(working, stopped, return_exceptions=True)


async def follow_fleet(node_runner: NodeRunner, follow: Callable[[FeedEvent], None]) -> None:
    """Follow robot_leases' `changes` until the node stops, handing `follow`
    the event of the halt that each feedback gives, and `Lost` at each end of
    a follow."""
    await _until_stopped(node_runner.cancellation_token(), _refollow(node_runner, follow))


async def _refollow(node_runner: NodeRunner, follow: Callable[[FeedEvent], None]) -> None:
    daemon = changes.bound_producer(node_runner)
    ended = Latch()
    while True:
        why = await _follow_once(node_runner, daemon, follow, ended)
        follow(Lost())
        ended.trip(f"the follow of the fleet ended: {why}; it follows again every {_RETRY_S:g} s")
        await asyncio.sleep(_RETRY_S)


async def _follow_once(node_runner, daemon, follow, ended: Latch) -> str:
    """Start a `changes` goal and hand `follow` the event of each of its
    feedbacks until the goal ends: why it ended, or why it did not start. A
    feedback clears `ended`."""
    try:
        goal = await changes.ActionHandle.fire_goal(node_runner, daemon, _DAEMON_ANSWER_WAIT_S)
    except Exception as e:
        return f"the daemon did not answer the changes goal: {e!r}"
    if not goal.accepted:
        return f"the daemon refused the changes goal: {goal.refusal}"
    try:
        while True:
            hand_on(await goal.on_next_feedback_message(), follow)
            ended.clear()
    except Exception as e:
        await _cancel_quietly(goal)
        return f"the changes goal ended: {e!r}"


def hand_on(feedback: changes.FeedbackMessage, follow: Callable[[FeedEvent], None]) -> None:
    """Hand `follow` the event of the halt that `feedback` gives. A feedback
    whose change robot_leases does not name is logged and changes nothing."""
    listing = feedback.listing
    try:
        event = parse_feed_event(
            feedback.change, feedback.revision, listing.halted, listing.halted_by
        )
    except UnknownChangeKind as unknown:
        log(f"the follow of the fleet: {unknown}")
        return
    follow(event)


async def _cancel_quietly(goal) -> None:
    """Cancel `goal` once its follow ended on an error: a goal runs on after
    an error of `follow`, and a goal that ended has nothing to cancel."""
    try:
        await goal.cancel_goal(_DAEMON_ANSWER_WAIT_S)
    except Exception as e:
        log(f"the changes goal could not be cancelled: {e!r}")


async def ask_move(node_runner: NodeRunner) -> MoveCheck | None:
    """The daemon's answer to robot_leases' `check_move` on the robot of this
    instance; None when it gives none within _DAEMON_ANSWER_WAIT_S, or gives a
    refusal kind that robot_leases does not name."""
    request = check_move.Request(instance=node_runner.bound_instance_id(), robot=None)
    try:
        answer = await check_move.poll(
            node_runner, check_move.bound_producer(node_runner), request, _DAEMON_ANSWER_WAIT_S
        )
    except Exception as e:
        log(f"check_move unanswered: {e!r}")
        return None
    refusal = answer.data.refusal
    try:
        return MoveCheck.parse(
            answer.data.revision, None if refusal is None else refusal.failure_kind
        )
    except UnknownMoveRefusalKind as e:
        log(f"check_move answered what the backbone cannot read: {e}")
        return None


async def serve_once_listed(
    token: CancellationToken,
    gate: HaltGate,
    servers: Callable[[], list[Coroutine[None, None, None]]],
) -> None:
    """Run the servers that `servers()` gives once `gate` has its first fleet
    listing, until the node stops: a backbone serves the goals and the calls
    that move or stop its robot once it knows whether the stack is halted."""

    async def serve() -> None:
        await gate.first_listing()
        log("the first fleet listing came: the moves, the robot stop and the plan check serve")
        async with asyncio.TaskGroup() as group:
            for server in servers():
                group.create_task(server)

    await _until_stopped(token, serve())
