"""Wiring: bring up the reader thread and run one publish task per pairing
slot. Silence is the deadman: a failed read publishes nothing and every
downstream consumer's hold behavior takes over."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable

import peppygen.clock
from control_core_py import runtime
from peppygen import NodeBuilder, NodeRunner
from peppygen.paired_topics.arm import joint_setpoints
from peppygen.paired_topics.gripper import gripper_setpoints
from peppygen.parameters import Parameters
from so101 import units
from so101.device import PositionSample

from so101_leader import params as params_mod
from so101_leader.device import DeviceLoop, LerobotLeader

runtime.configure("so101_leader")


def _captured_timestamp_s(captured_monotonic: float) -> float:
    """The wire stamp naming when the bus read happened, not when this tick
    published it."""
    return runtime.wire_timestamp_s(peppygen.clock.now_ns(), captured_monotonic)


def _captures_into(
    loop: asyncio.AbstractEventLoop, queues: tuple[asyncio.Queue, ...]
) -> Callable[[PositionSample], None]:
    """The reader thread's hand-over of each capture to every queue, on
    `loop`."""

    def hand_over(sample: PositionSample) -> None:
        # The loop is closed once a reader thread outlives the shutdown.
        with contextlib.suppress(RuntimeError):
            for queue in queues:
                loop.call_soon_threadsafe(queue.put_nowait, sample)

    return hand_over


async def _stream_setpoints(node_runner, topic_module, captures, token, build):
    """Publish build(sample) once for every sample the reader thread
    captures, in order. Each publish is guarded: a raising build (e.g. a sim
    clock before its first tick) logs and goes on, never kills the stream
    task."""
    publisher = await topic_module.declare_publisher(node_runner)
    failing = runtime.Latch()
    while True:
        captured, sample = await runtime.unless_cancelled(captures.get, token)
        if not captured:
            return
        try:
            await publisher.publish(build(sample))
            failing.clear()
        except Exception as e:
            failing.trip(f"{topic_module.TOPIC_NAME} publish failing: {e!r}")


def _lerobot_hardware(config: params_mod.Config) -> LerobotLeader:
    return LerobotLeader(
        device_path=config.device_path,
        calibration_dir=config.calibration_dir,
        teleop_id=config.teleop_id,
    )


def make_setup(hardware_factory=_lerobot_hardware):
    """The node's setup, with the hardware seam injectable for harness tests."""

    async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
        config = params_mod.parse(params)
        await peppygen.clock.init(node_runner)

        hardware = hardware_factory(config)
        arm_captures: asyncio.Queue[PositionSample] = asyncio.Queue()
        gripper_captures: asyncio.Queue[PositionSample] = asyncio.Queue()
        device = DeviceLoop(
            hardware,
            read_rate_hz=config.command_rate_hz,
            on_capture=_captures_into(
                asyncio.get_running_loop(), (arm_captures, gripper_captures)
            ),
        )
        # Raises on connect or calibration failure, failing the launch loudly.
        device.start()
        runtime.log(f"connected and calibrated ({config.teleop_id} on {config.device_path})")

        async def release_device():
            # Off the event loop: joining the reader thread must not stall
            # the rest of shutdown inside the daemon's grace window.
            await asyncio.to_thread(device.stop)

        node_runner.on_shutdown(release_device)

        def build_arm(sample: PositionSample):
            positions = list(units.joints_rad_from_deg(sample.positions_deg))
            # Positions only: the backbone shapes its own pacing, and no
            # consumer of this stream takes velocity or effort feedforward.
            stamp = _captured_timestamp_s(sample.captured_monotonic)
            return joint_setpoints.build_message(stamp, positions, [], [])

        def build_gripper(sample: PositionSample):
            opening = units.gripper_fraction_from_percent(sample.gripper_percent)
            # A leader arm carries no effort intent; 0 leaves the follower's ceiling.
            stamp = _captured_timestamp_s(sample.captured_monotonic)
            return gripper_setpoints.build_message(stamp, opening, 0.0)

        token = node_runner.cancellation_token()
        return [
            asyncio.create_task(
                _stream_setpoints(node_runner, joint_setpoints, arm_captures, token, build_arm)
            ),
            asyncio.create_task(
                _stream_setpoints(
                    node_runner, gripper_setpoints, gripper_captures, token, build_gripper
                )
            ),
        ]

    return setup


setup = make_setup()


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
