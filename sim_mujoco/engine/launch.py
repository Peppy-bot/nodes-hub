#!/usr/bin/env python3
"""MuJoCo launch script for the simulation node."""

from __future__ import annotations

import asyncio
import logging
import threading

from peppylib.runtime import NodeBuilder

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True
)
logger = logging.getLogger(__name__)

from _launcher import SimLauncher
from edits import Edits
from mujoco_models import MujocoModels
from robots_io import RobotsIO
from sim_robot_core.registry import Registry
from sim_topics import SimTopicIO
from viewer_server import ViewerServer
from world import World

_stop = threading.Event()


async def _run_sim(params, node_runner) -> list:
    # Every model's entry and the release the image bakes are read here, so a
    # bad one fails node setup, before a robot attaches as it; a robot's
    # description is held to its model's entry when it attaches.
    models = MujocoModels.read()
    # The viewer is bound here, before a robot attaches, and serves every
    # scene the engine composes from then on. The thread that steps the scene
    # stops it once it ends, so a setup that fails before that thread starts
    # stops it here.
    viewer_server = ViewerServer.serve(params.viewer_host, params.viewer_port)
    try:
        return await _start_sim(params, node_runner, models, viewer_server)
    except BaseException:
        viewer_server.stop()
        raise


async def _start_sim(params, node_runner, models: MujocoModels, viewer_server: ViewerServer) -> list:
    """Announces the viewer, exposes the engine's contract and starts the
    thread that steps the scene, which draws every scene on `viewer_server`."""
    # The daemon renders the URLs an operator opens from this announcement,
    # one per address of the machine.
    node_runner.announce_endpoint("viewer", "http", viewer_server.host, viewer_server.port)
    # Typed peppygen pub/sub lives on this loop; declare publishers and start the
    # command-consume tasks before the sim thread starts reading from them.
    loop = asyncio.get_running_loop()
    robots = Registry()
    edits = Edits()
    world = World(renders=params.cameras_enabled)
    io = SimTopicIO(node_runner, loop, robots, renders=params.cameras_enabled)
    await io.start()
    robots_io = RobotsIO(
        node_runner,
        loop,
        models,
        robots,
        world,
        edits,
        io,
        params.robot_pair_grace_ms / 1000.0,
    )
    await robots_io.start()
    launcher = SimLauncher(world, edits, _stop, io, params.state_rate_hz, viewer_server)
    # Standing a robot and taking one out both compose the scene again, on
    # the thread that steps it.
    robots_io.binds_with(launcher.rebind, launcher.unbind)

    async def _run_sim_task() -> None:
        try:
            await loop.run_in_executor(None, launcher.run)
        finally:
            # Belt-and-braces against asyncio cancellation paths that race the
            # on_shutdown hook below; idempotent.
            _stop.set()

    async def _shutdown_hook() -> None:
        # Drive the sim executor to exit inside the runtime grace window so
        # the standing scene is shut down, then end the robot's stay and
        # cancel the consume tasks.
        _stop.set()
        await robots_io.stop()
        await io.stop()

    node_runner.on_shutdown(_shutdown_hook)

    return [asyncio.create_task(_run_sim_task())]


def main() -> None:
    NodeBuilder().run(_run_sim)


if __name__ == "__main__":
    main()
