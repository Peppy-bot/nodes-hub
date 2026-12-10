"""The start of the servers that move or stop the robot at the first fleet
listing: the backbone follows the daemon target `fleet` (robot_leases) into
the halt gate with control_core_py's follow_fleet_changes, and serves its
goals and calls once the gate has its first listing."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine

from control_core_py.halt import HaltGate
from control_core_py.runtime import CancellationToken, log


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
