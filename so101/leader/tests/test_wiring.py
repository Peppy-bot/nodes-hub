"""In-process harness tests: the leader booted against a mocked backbone and a
fake serial bus, streaming positions-only setpoints in wire units."""

import asyncio
import math
import threading

import pytest
from conftest import FakeHardware
from peppygen.emitted_topics.arm import joint_setpoints as arm_setpoints_topic
from peppygen.fixtures import harness
from peppygen.mock.deps import arm as arm_mock
from peppygen.parameters import Parameters
from so101.units import GRIPPER_NAME, JOINT_NAMES

from so101_leader.__main__ import make_setup

TIMEOUT_S = 10.0

PARAMETERS = Parameters(
    device_path="/dev/so101_leader_test",
    calibration_dir="/tmp/so101_calibration",
    teleop_id="wiring_test",
    command_rate_hz=100,
)

# The positions a scripted bus reads, one per capture, before it goes silent.
CAPTURES = 5


class ScriptedReads(FakeHardware):
    """A bus whose position reads give `readings` in order, then fail. Each
    read after the first waits for a `read_on`."""

    def __init__(self, readings):
        super().__init__()
        self._readings = iter(readings)
        self._reads = threading.Semaphore(1)

    def read_on(self):
        self._reads.release()

    def read_positions(self):
        reading = next(self._readings, None)
        if reading is None or not self._reads.acquire(timeout=TIMEOUT_S):
            raise OSError("scripted silence")
        return reading


async def test_streams_positions_only_in_radians():
    fake = FakeHardware()
    fake.positions = dict.fromkeys(JOINT_NAMES, 45.0) | {GRIPPER_NAME: 25.0}
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        _turn, setpoints = await asyncio.wait_for(
            h.mocks.deps.arm.joint_setpoints.next(), TIMEOUT_S
        )
        assert setpoints.positions == pytest.approx([math.radians(45.0)] * 5)
        assert setpoints.velocities == []
        assert setpoints.efforts == []

        _turn, gripper = await asyncio.wait_for(
            h.mocks.deps.gripper.gripper_setpoints.next(), TIMEOUT_S
        )
        assert gripper.opening == pytest.approx(0.25)
        assert gripper.max_effort == 0.0


async def test_every_capture_of_the_device_is_published_once_in_order():
    readings = [
        dict.fromkeys(JOINT_NAMES, float(degrees)) | {GRIPPER_NAME: float(degrees)}
        for degrees in range(1, CAPTURES + 1)
    ]
    fake = ScriptedReads(readings)
    arms, grippers = [], []
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        for _ in range(CAPTURES):
            for published, stream in (
                (arms, h.mocks.deps.arm.joint_setpoints),
                (grippers, h.mocks.deps.gripper.gripper_setpoints),
            ):
                _turn, setpoint = await asyncio.wait_for(stream.next(), TIMEOUT_S)
                published.append(setpoint)
            fake.read_on()
    assert [setpoints.positions[0] for setpoints in arms] == pytest.approx(
        [math.radians(degrees) for degrees in range(1, CAPTURES + 1)]
    )
    assert [setpoints.opening for setpoints in grippers] == pytest.approx(
        [degrees / 100 for degrees in range(1, CAPTURES + 1)]
    )
    stamps = [setpoints.timestamp for setpoints in arms]
    assert stamps == sorted(set(stamps))


async def test_a_capture_is_stamped_with_the_instances_time():
    async with harness.start(
        make_setup(lambda config: FakeHardware()), parameters=PARAMETERS, clock="consumer"
    ) as h:
        # The bus is read from bring-up on, and the simulation's clock stands
        # at its first tick from here on.
        await h.clock.tick(1_000_000_000_000)
        for captures in (
            h.mocks.deps.arm.joint_setpoints,
            h.mocks.deps.gripper.gripper_setpoints,
        ):
            _turn, capture = await asyncio.wait_for(captures.next(), TIMEOUT_S)
            assert capture.timestamp == 1_000.0


async def has_no_writer(device) -> None:
    """Waits until no writer has the turn of `device`."""
    writers = device.watch_writer()
    writer = writers.writer()
    while writer is not None:
        writer = await writers.changed()


async def test_the_leader_starts_before_the_arm_it_drives(monkeypatch):
    start = arm_mock.Mock.start
    routers = []

    async def started_down(router, target=None):
        mock = await start(router, target)
        mock.device.stop()
        routers.append(router)
        return mock

    monkeypatch.setattr(arm_mock.Mock, "start", started_down)
    async with harness.start(
        make_setup(lambda config: FakeHardware()), parameters=PARAMETERS
    ) as h:
        # The gripper gets its setpoints while the arm's node does not run.
        await asyncio.wait_for(h.mocks.deps.gripper.gripper_setpoints.next(), TIMEOUT_S)
        await asyncio.wait_for(has_no_writer(h.mocks.deps.arm.device), TIMEOUT_S)
        assert h.setup_finished()

        arm = await start(routers[0])
        try:
            turn, _setpoint = await asyncio.wait_for(arm.joint_setpoints.next(), TIMEOUT_S)
            assert turn == arm.device.turn()
            assert arm.device.writer().instance.instance_id == h.instance_id
        finally:
            await arm.stop()


def test_the_wire_refuses_a_joint_vector_of_the_wrong_width():
    """The manifest pins joint_link positions to five. Asserted here because
    a refine block is easy to drop from a manifest by accident, and its loss
    would be invisible: this node would go back to putting whatever width it
    was handed onto the wire."""
    with pytest.raises(ValueError, match="expected 5"):
        arm_setpoints_topic.build_message(
            timestamp=0.0, positions=[0.0] * 4, velocities=[], efforts=[]
        )
