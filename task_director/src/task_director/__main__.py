"""Start of the node: the model provider, the robot's slots, the members of
task_director:v1."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import sys
from pathlib import Path

from peppygen import NodeBuilder, NodeRunner
from peppygen.parameters import Parameters

from .gateway import GatewayLimits, RobotGateway
from .model import NO_PROVIDER, resolve_provider
from .robot import RobotPort, Slots
from .runner import NO_LANDLOCK, TaskRun
from .sandbox import confine
from .serve import TaskService

log = logging.getLogger("task_director")

PR_SET_DUMPABLE = 4
# Time the shutdown keeps for the end of the goals after the tasks stopped.
SHUTDOWN_MARGIN_S = 1.0


def make_non_dumpable() -> None:
    """Make the process non-dumpable, so that a process of the same user
    (such as the worker) cannot read its environment or its memory through
    /proc. Linux only; raises OSError when the kernel refuses."""
    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"prctl(PR_SET_DUMPABLE, 0) failed: {os.strerror(error)}")


def robot_name(node_runner: NodeRunner) -> str:
    """The name of the node's robot: the copy the node runs in, as
    robot_identity names a robot, else the node's own instance id."""
    copy = node_runner.copy()
    return getattr(copy, "name", None) or node_runner.bound_instance_id()


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    make_non_dumpable()
    # A ModelError (one OpenAI-compatible variable alone, a bad base) stops the node here.
    provider = resolve_provider(os.environ)
    if provider is None:
        log.warning("%s: the node refuses each task", NO_PROVIDER)
    else:
        log.info("model provider: %s", provider.name)
    runs_root = Path(params.runs_root)
    if not runs_root.is_absolute():
        raise ValueError(f"runs_root must be an absolute directory, not {params.runs_root!r}")
    runs_root.mkdir(parents=True, exist_ok=True)
    if params.require_landlock and confine.landlock_abi() is None:
        log.warning("%s: the node refuses each task", NO_LANDLOCK)

    robot = robot_name(node_runner)
    slots = Slots(node_runner)

    async def open_gateway(run: TaskRun) -> RobotGateway:
        return RobotGateway(RobotPort(slots, robot), run.events, GatewayLimits(max_robot_actions=run.options.max_robot_actions))

    service = TaskService(
        runs_root=runs_root,
        robot=robot,
        provider=provider,
        open_gateway=open_gateway,
        defaults={"model": params.model, "vlm_model": params.vlm_model},
        require_landlock=params.require_landlock,
    )

    async def stop_at_shutdown() -> None:
        # The grace is the daemon's `lifecycle.shutdown_grace_secs` (its
        # peppy_config.json5, 5 s by default), the same for every node: a
        # node's manifest and a launcher cannot set it. A whole stop can take
        # longer (a cancelled goal gets 15 s to end), so each stop sends
        # robot.stop before it waits on the worker or the arms.
        await service.shutdown(max(0.0, node_runner.shutdown_grace_secs() - SHUTDOWN_MARGIN_S))

    node_runner.on_shutdown(stop_at_shutdown)
    log.info("the director serves task_director:v1 on robot %s; records in %s", robot, runs_root)
    return [asyncio.create_task(service.serve_run(node_runner), name="run"), *service.serve_services(node_runner)]


def main() -> None:
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
