"""The node's side of the fleet: the `lease` goal during which it holds
leases, and the calls of a lease holder, over the generated clients of the
daemon target `fleet`.

From its start the node keeps one `lease` goal of `robot_leases:v1` running.
Its feedback gives the end of each lease of the node, which the keeper
records unless the fleet listing still gives the lease (the late end of a
lease that the node released before a new hold). When the goal ends, the daemon has ended every lease of the node:
the keeper records that too, and the node starts a new goal as soon as the
daemon answers. While the daemon still ends the last goal of this process, it
refuses a new one with `precondition_failed`, and the node asks again after
`retry_s`. A refusal of another kind (a launcher that gives the node no
`lease` scope) is kept in the status, and the node asks again after `retry_s`
too, so that the status always says why the node holds nothing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import ModuleType

from brain_lease.keeper import (
    GOAL_DAEMON_LOST,
    GOAL_REFUSED,
    GOAL_STARTING,
    LeaseKeeper,
    Refused,
    Unanswered,
)


def log(message: str) -> None:
    print(f"[brain_lease] {message}", flush=True)


@dataclass(frozen=True)
class Timing:
    call_timeout_s: float = 5.0
    retry_s: float = 1.0


class PeppyFleetPort:
    """`FleetPort` over the generated clients of the daemon target `fleet`."""

    def __init__(
        self,
        node_runner,
        *,
        take_module: ModuleType,
        open_module: ModuleType,
        release_module: ModuleType,
        list_module: ModuleType,
        timing: Timing,
    ) -> None:
        self._node_runner = node_runner
        self._daemon = take_module.bound_producer(node_runner)
        self._take = take_module
        self._open = open_module
        self._release = release_module
        self._list = list_module
        self._timeout_s = timing.call_timeout_s

    async def _poll(self, module: ModuleType, *request) -> object:
        try:
            return await module.poll(self._node_runner, self._daemon, *request, self._timeout_s)
        except module.Failure as failure:
            raise Refused(failure.kind.value, failure.message) from None
        except Exception as error:  # a timeout or a producer that is gone
            raise Unanswered(repr(error)) from None

    async def take(self, robot: str, name: str) -> None:
        await self._poll(self._take, self._take.Request(robot=robot, name=name))

    async def open(self, robot: str) -> None:
        await self._poll(self._open, self._open.Request(robot=robot))

    async def release(self, robot: str) -> None:
        await self._poll(self._release, self._release.Request(robot=robot))

    async def listing(self) -> dict:
        response = await self._poll(self._list)
        data = response.data
        return {
            "launcher": data.launcher,
            "halted": data.halted,
            "halted_by": data.halted_by,
            "robots": [robot.name for robot in data.robots],
            "leases": [
                {
                    "robot": lease.robot,
                    "holder": lease.holder,
                    "holder_core_node": lease.holder_core_node,
                    "name": lease.name,
                    "open": lease.open,
                }
                for lease in data.leases
            ],
        }


async def hold_lease_goal(
    node_runner,
    keeper: LeaseKeeper,
    *,
    lease_module: ModuleType,
    timing: Timing,
    token,
) -> None:
    """Keep the `lease` goal of the node running until shutdown."""
    daemon = lease_module.bound_producer(node_runner)
    last_logged = ""
    while not token.is_cancelled():
        try:
            handle = await lease_module.ActionHandle.fire_goal(node_runner, daemon, timing.call_timeout_s)
        except Exception as error:
            last_logged = _log_once(last_logged, f"the lease goal got no answer: {error!r}")
            keeper.goal_not_started(GOAL_DAEMON_LOST, repr(error))
            await asyncio.sleep(timing.retry_s)
            continue
        if not handle.accepted:
            refusal = handle.refusal
            state = GOAL_STARTING if refusal.kind == lease_module.FailureKind.PRECONDITION_FAILED else GOAL_REFUSED
            last_logged = _log_once(last_logged, f"the lease goal is refused ({refusal.kind.value}): {refusal.message}")
            keeper.goal_not_started(state, refusal.message)
            await asyncio.sleep(timing.retry_s)
            continue
        last_logged = ""
        keeper.goal_started()
        log("the lease goal runs: the node takes leases on request")
        cause = await _read_until_end(handle, keeper)
        log(f"the lease goal ended: {cause}")
        keeper.goal_ended(cause)
        try:
            await handle.cancel_goal(timing.call_timeout_s)
        except Exception as error:
            log(f"the ended lease goal could not be cancelled: {error!r}")


async def _read_until_end(handle, keeper: LeaseKeeper) -> str:
    """Hand each `lease_end` of the goal to the keeper until the goal ends:
    the cause of its end."""
    while True:
        try:
            event = await handle.on_next_feedback_message()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            return repr(error)
        if event.event == "lease_end":
            log(f"the lease of robot `{event.robot}` ended: {event.cause}")
            await keeper.lease_ended(event.robot, event.cause)


def _log_once(last: str, message: str) -> str:
    if message != last:
        log(message)
    return message
