"""Wiring: bring up the reader thread and run one publish task per limb this
node writes to. Silence is the deadman: a failed read publishes nothing and
the backbone's hold behavior takes over."""

from __future__ import annotations

import asyncio

import peppygen.clock
from control_core_py import runtime
from peppygen import NodeBuilder, NodeRunner
from peppygen.emitted_topics.arm import joint_setpoints
from peppygen.emitted_topics.gripper import gripper_setpoints
from peppygen.parameters import Parameters
from peppygen.write_access import arm as arm_access
from peppygen.write_access import gripper as gripper_access
from so101 import units
from so101.device import PositionSample, captures_into

from so101_leader import params as params_mod
from so101_leader.device import DeviceLoop, LerobotLeader

runtime.configure("so101_leader")


async def _stream_setpoints(node_runner, topic_module, access, captures, token, build):
    """Publish build(stamp, sample) of each sample the reader thread captures
    to the device of the slot, if the launch linked one, while this node has
    its write access. After a wait for the write access, and after a publish
    that took longer than a read, the newest sample goes out. Each publish is
    guarded: one that raises logs and goes on, never kills the stream task."""
    device = access.bound_producer(node_runner)
    if device is None:
        return
    publisher = await topic_module.declare_publisher(node_runner)
    failing = runtime.Latch()
    while await access.wait_linked(node_runner, device):
        captured, capture = await runtime.unless_cancelled(captures.get, token)
        if not captured:
            return
        try:
            await publisher.publish(device, build(*capture))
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
        arm_captures: asyncio.Queue[tuple[float, PositionSample]] = asyncio.Queue(maxsize=1)
        gripper_captures: asyncio.Queue[tuple[float, PositionSample]] = asyncio.Queue(maxsize=1)
        device = DeviceLoop(
            hardware,
            read_rate_hz=config.command_rate_hz,
            on_capture=captures_into(
                asyncio.get_running_loop(),
                (arm_captures, gripper_captures),
                peppygen.clock.now,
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

        def build_arm(stamp: float, sample: PositionSample):
            positions = list(units.joints_rad_from_deg(sample.positions_deg))
            # Positions only: the backbone shapes its own pacing, and no
            # consumer of this stream takes velocity or effort feedforward.
            return joint_setpoints.build_message(stamp, positions, [], [])

        def build_gripper(stamp: float, sample: PositionSample):
            opening = units.gripper_fraction_from_percent(sample.gripper_percent)
            # A leader arm carries no effort intent; 0 leaves the follower's ceiling.
            return gripper_setpoints.build_message(stamp, opening, 0.0)

        token = node_runner.cancellation_token()
        return [
            asyncio.create_task(
                _stream_setpoints(
                    node_runner, joint_setpoints, arm_access, arm_captures, token, build_arm
                )
            ),
            asyncio.create_task(
                _stream_setpoints(
                    node_runner, gripper_setpoints, gripper_access, gripper_captures, token,
                    build_gripper,
                )
            ),
        ]

    return setup


setup = make_setup()


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
