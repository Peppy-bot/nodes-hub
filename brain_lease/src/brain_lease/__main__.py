"""Wiring: the parameters, the lease keeper, the `lease` goal and the HTTP
API on loopback."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from aiohttp import web
from peppygen import NodeBuilder, NodeRunner
from peppygen.consumed_actions.fleet import lease as fleet_lease
from peppygen.consumed_services.fleet import list as fleet_list
from peppygen.consumed_services.fleet import open as fleet_open
from peppygen.consumed_services.fleet import release as fleet_release
from peppygen.consumed_services.fleet import take as fleet_take
from peppygen.parameters import Parameters

from brain_lease.api import build_app, is_loopback
from brain_lease.fleet import PeppyFleetPort, Timing, hold_lease_goal, log
from brain_lease.keeper import LeaseKeeper

TOKEN_ENV = "BRAIN_LEASE_TOKEN"
# How often the node looks for a lease whose time to live passed (s).
EXPIRY_PERIOD_S = 0.5


def read_token(token_file: str) -> str | None:
    """The bearer token of the API: the first line of `token_file`, else
    BRAIN_LEASE_TOKEN, else none."""
    if token_file:
        token = Path(token_file).expanduser().read_text().strip().splitlines()
        if not token or not token[0].strip():
            raise ValueError(f"the token file {token_file} is empty")
        return token[0].strip()
    return os.environ.get(TOKEN_ENV) or None


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    if not is_loopback(params.http_host):
        raise ValueError(f"http_host must be a loopback address, not {params.http_host!r}")
    token = read_token(params.token_file)
    timing = Timing(call_timeout_s=params.call_timeout_s, retry_s=params.retry_s)
    port = PeppyFleetPort(
        node_runner,
        take_module=fleet_take,
        open_module=fleet_open,
        release_module=fleet_release,
        list_module=fleet_list,
        timing=timing,
    )
    keeper = LeaseKeeper(port, instance=node_runner.bound_instance_id(), core_node=node_runner.bound_core_node())

    runner = web.AppRunner(build_app(keeper, token), access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, params.http_host, params.http_port)
    await site.start()
    log(
        f"the lease API listens on http://{params.http_host}:{params.http_port} "
        f"({'bearer token required' if token else 'no token'}); holder `{keeper.instance}` on `{keeper.core_node}`"
    )

    async def stop_at_shutdown() -> None:
        log("shutdown: releasing every lease of the node")
        await keeper.release_all()
        await runner.cleanup()

    node_runner.on_shutdown(stop_at_shutdown)
    token_cancel = node_runner.cancellation_token()
    return [
        asyncio.create_task(
            hold_lease_goal(node_runner, keeper, lease_module=fleet_lease, timing=timing, token=token_cancel)
        ),
        asyncio.create_task(expire_leases(keeper, token_cancel)),
    ]


async def expire_leases(keeper: LeaseKeeper, token) -> None:
    """Release each lease whose client stopped renewing it, until shutdown."""
    while not token.is_cancelled():
        for robot in await keeper.expire_due():
            log(f"the lease of robot `{robot}` expired: {keeper.endings[robot].cause}")
        await asyncio.sleep(EXPIRY_PERIOD_S)


def main() -> None:
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
