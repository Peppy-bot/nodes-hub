"""In-process harness tests: the node booted against mocked pairing peers and
a fake serial bus, covering both wire directions, health, alerts, readiness."""

import asyncio
import math
import threading
import time

import pytest
from conftest import FakeHardware, wait_for_async
from peppygen.paired_topics.arm import joint_states as arm_states_topic
from peppygen.fixtures import harness
from peppygen.fixtures.exposed_services.ready import is_ready as is_ready_fx
from peppygen.fixtures.exposed_services.ready import set_model as set_model_fx
from peppygen.exposed_services.ready.set_model import RequestData as ModelRequest
from peppygen.paired_topics.arm import joint_setpoints as arm_setpoints_topic
from peppygen.paired_topics.gripper import gripper_setpoints as gripper_setpoints_topic
from peppygen.parameters import Parameters
from so101.units import GRIPPER_NAME, JOINT_NAMES

from so101_follower.__main__ import MODEL, end_on_refusal, make_setup

TIMEOUT_S = 10.0

# The robot's initializer tells the follower it is a part of an SO-101.
SO101 = ModelRequest(model=MODEL)

PARAMETERS = Parameters(
    device_path="/dev/so101_follower_test",
    calibration_dir="/tmp/so101_calibration",
    robot_id="wiring_test",
    control_rate_hz=200,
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


async def test_measured_state_flows_out_in_wire_units():
    fake = FakeHardware()
    fake.positions = dict.fromkeys(JOINT_NAMES, 30.0) | {GRIPPER_NAME: 40.0}
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        state = await asyncio.wait_for(h.mocks.pairings.arm.joint_states.next(), TIMEOUT_S)
        assert state.positions == pytest.approx([math.radians(30.0)] * 5)
        assert state.velocities == []
        assert state.efforts == []

        gripper = await asyncio.wait_for(
            h.mocks.pairings.gripper.gripper_states.next(), TIMEOUT_S
        )
        assert gripper.opening == pytest.approx(0.4)

        health = await asyncio.wait_for(
            h.emitted.motor_health_motor_health.next(), TIMEOUT_S
        )
        assert len(health.level) == 6
        assert list(health.winding_temp_c) == pytest.approx([30.0] * 6)

        response = await is_ready_fx.poll(h, TIMEOUT_S)
        assert response.ready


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
                (arms, h.mocks.pairings.arm.joint_states),
                (grippers, h.mocks.pairings.gripper.gripper_states),
            ):
                published.append(await asyncio.wait_for(stream.next(), TIMEOUT_S))
            fake.read_on()
    assert [state.positions[0] for state in arms] == pytest.approx(
        [math.radians(degrees) for degrees in range(1, CAPTURES + 1)]
    )
    assert [state.opening for state in grippers] == pytest.approx(
        [degrees / 100 for degrees in range(1, CAPTURES + 1)]
    )
    stamps = [state.timestamp for state in arms]
    assert stamps == sorted(set(stamps))


async def test_a_capture_is_stamped_with_the_instances_time():
    async with harness.start(
        make_setup(lambda config: FakeHardware()), parameters=PARAMETERS, clock="consumer"
    ) as h:
        # The bus is read from bring-up on, and the simulation's clock stands
        # at its first tick from here on.
        await h.clock.tick(1_000_000_000_000)
        for captures in (
            h.mocks.pairings.arm.joint_states,
            h.mocks.pairings.gripper.gripper_states,
        ):
            capture = await asyncio.wait_for(captures.next(), TIMEOUT_S)
            assert capture.timestamp == 1_000.0


async def test_held_health_readings_keep_the_stamp_of_the_read_that_produced_them():
    # Republishing held readings under a fresh stamp would hide a stalling
    # bus from anyone judging reading age off the wire.
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        await asyncio.wait_for(h.emitted.motor_health_motor_health.next(), TIMEOUT_S)
        fake.fail_health_reads = 10_000
        # Drain the samples still carrying live reads from before the tap.
        for _ in range(3):
            held = await asyncio.wait_for(
                h.emitted.motor_health_motor_health.next(), TIMEOUT_S
            )
        again = await asyncio.wait_for(h.emitted.motor_health_motor_health.next(), TIMEOUT_S)
        # The stamp is reconstructed from the capture instant each publish, so
        # it jitters by well under a microsecond; a publish-time stamp would
        # instead advance by the full health period.
        assert again.timestamp == pytest.approx(held.timestamp, abs=1e-3), (
            "held readings were restamped as if freshly read"
        )


async def test_a_latched_servo_fault_reaches_the_alert_stream():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        await asyncio.wait_for(h.emitted.motor_health_motor_health.next(), TIMEOUT_S)
        # The opening set goes out while every motor is quiet, so a consumer
        # that subscribes later can tell a healthy follower from one that
        # has not started.
        opening = await asyncio.wait_for(h.emitted.alerts_alerts.next(), TIMEOUT_S)
        assert opening.active == [], "a quiet follower opens with an empty set"

        fake.faults = (0, 32, 0, 0, 0, 0)  # overload latched on shoulder_lift
        # The set is published on the change and again on the cadence floor,
        # so the fault arrives in one of the next messages.
        deadline = asyncio.get_event_loop().time() + TIMEOUT_S
        faulted = None
        while faulted is None and asyncio.get_event_loop().time() < deadline:
            message = await asyncio.wait_for(h.emitted.alerts_alerts.next(), TIMEOUT_S)
            faulted = next(
                (entry for entry in message.active if "shoulder_lift" in entry.source),
                None,
            )
        assert faulted is not None, "the latched fault never reached the alert set"
        assert faulted.severity == 3, "a latched fault is the fault severity"
        assert faulted.kind == "motor_condition"
        assert "overload" in faulted.message

        # Clearing the fault clears the entry by omitting it, with no
        # severity-0 message.
        fake.faults = (0, 0, 0, 0, 0, 0)
        deadline = asyncio.get_event_loop().time() + TIMEOUT_S
        while asyncio.get_event_loop().time() < deadline:
            message = await asyncio.wait_for(h.emitted.alerts_alerts.next(), TIMEOUT_S)
            if all("shoulder_lift" not in entry.source for entry in message.active):
                break
        assert all("shoulder_lift" not in entry.source for entry in message.active), (
            "a recovered motor is cleared by being left out of the set"
        )


async def test_setpoints_reach_the_bus_in_device_units():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        await h.mocks.pairings.arm.joint_setpoints.publish(
            arm_setpoints_topic.Message(
                timestamp=time.time(),
                positions=[math.radians(15.0)] * 5,
                velocities=[],
                efforts=[],
            )
        )
        await h.mocks.pairings.gripper.gripper_setpoints.publish(
            gripper_setpoints_topic.Message(timestamp=time.time(), opening=0.5, max_effort=0.0)
        )
        await wait_for_async(
            lambda: any(GRIPPER_NAME in goals for goals in fake.written_goals)
        )
        merged = fake.written_goals[-1]
        assert merged[JOINT_NAMES[0]] == pytest.approx(15.0)
        assert merged[GRIPPER_NAME] == pytest.approx(50.0)


async def test_effort_carrying_setpoints_are_dropped_and_never_move():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        await h.mocks.pairings.arm.joint_setpoints.publish(
            arm_setpoints_topic.Message(
                timestamp=time.time(),
                positions=[0.0] * 5,
                velocities=[],
                efforts=[1.0] * 5,
            )
        )
        # Rejection is a logged refusal, not an alert (openarm's policy);
        # the proof is that nothing ever reaches the bus ...
        await asyncio.sleep(0.3)
        assert fake.written_goals == []
        await h.mocks.pairings.arm.joint_setpoints.publish(
            arm_setpoints_topic.Message(
                timestamp=time.time(), positions=[0.2] * 5, velocities=[], efforts=[]
            )
        )
        # ... while a conforming follow-up still does.
        await wait_for_async(lambda: len(fake.written_goals) > 0)


async def test_stale_timestamped_setpoints_never_reach_the_bus():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        # Stamped far in the past: legal shape, but the age gate must drop it.
        await h.mocks.pairings.arm.joint_setpoints.publish(
            arm_setpoints_topic.Message(
                timestamp=time.time() - 60.0, positions=[0.1] * 5, velocities=[], efforts=[]
            )
        )
        await asyncio.sleep(0.3)
        assert fake.written_goals == []


async def test_dead_bus_revokes_readiness():
    fake = FakeHardware()
    async with harness.start(
        make_setup(lambda _config: fake), parameters=PARAMETERS
    ) as h:
        response = await is_ready_fx.poll(h, TIMEOUT_S)
        assert response.ready
        # The bus dies mid-session: state reads stop landing. Readiness is
        # live evidence, not a bringup latch, so it must flip false.
        fake.fail_position_reads = 10_000_000
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            response = await is_ready_fx.poll(h, TIMEOUT_S)
            if not response.ready:
                break
            await asyncio.sleep(0.2)
        assert not response.ready


def test_the_wire_refuses_a_joint_vector_of_the_wrong_width():
    """The manifest pins joint_link positions to five. Asserted here because
    a refine block is easy to drop from a manifest by accident, and its loss
    would be invisible: this node would go back to putting whatever width it
    was handed onto the wire."""
    with pytest.raises(ValueError, match="expected 5"):
        arm_states_topic.build_message(
            timestamp=0.0, positions=[0.0] * 4, velocities=[], efforts=[]
        )


async def test_the_follower_takes_the_so101_and_refuses_another_model_naming_it():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda _config: fake), parameters=PARAMETERS) as h:
        await set_model_fx.poll(h, SO101, TIMEOUT_S)
        with pytest.raises(set_model_fx.Failure) as refused:
            await set_model_fx.poll(h, ModelRequest(model="openarm_v2"), TIMEOUT_S)
        assert refused.value.kind == set_model_fx.FailureKind.REJECTED
        assert refused.value.message == (
            'model openarm_v2 is no model this node drives; it drives "so101"'
        )


async def test_a_refusal_ends_the_node_with_it():
    refused = asyncio.get_running_loop().create_future()
    ending = asyncio.ensure_future(end_on_refusal(refused))
    await asyncio.sleep(0)
    assert not ending.done()
    refused.set_result(ValueError('model openarm_v2 is no model this node drives; it drives "so101"'))
    with pytest.raises(ValueError, match="model openarm_v2 is no model this node drives"):
        await asyncio.wait_for(ending, TIMEOUT_S)
