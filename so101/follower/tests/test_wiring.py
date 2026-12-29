"""In-process harness tests: the node booted against mocked writers and a fake
serial bus, covering both wire directions, the turns of the writers, health,
alerts, readiness."""

import asyncio
import contextlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import pytest
from conftest import FakeHardware, wait_for_async
from peppygen.consumed_topics.arm import joint_setpoints
from peppygen.consumed_topics.gripper import gripper_setpoints
from peppygen.emitted_topics.arm import joint_states as arm_states_topic
from peppygen.fixtures import harness
from peppygen.fixtures.consumed_topics.arm import joint_setpoints as joint_setpoints_fx
from peppygen.fixtures.consumed_topics.gripper import gripper_setpoints as gripper_setpoints_fx
from peppygen.fixtures.exposed_services.ready import is_ready as is_ready_fx
from peppygen.fixtures.exposed_services.ready import set_model as set_model_fx
from peppygen.exposed_services.ready.set_model import RequestData as ModelRequest
from peppygen.parameters import Parameters
from peppylib import WriteAccess, WriteAccessHeld
from so101.units import GRIPPER_NAME, JOINT_NAMES

from so101_follower import device as device_mod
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


async def backbone_of(device, fixture: ModuleType):
    """The publisher of the backbone, the writer of `device` for as long as it
    is linked."""
    return await fixture.Publisher.declare(
        await device.writer_as("backbone", WriteAccess.WhileLinked)
    )


async def test_measured_state_flows_out_in_wire_units_with_no_writer():
    fake = FakeHardware()
    fake.positions = dict.fromkeys(JOINT_NAMES, 30.0) | {GRIPPER_NAME: 40.0}
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        state = await asyncio.wait_for(h.emitted.arm_joint_states.next(), TIMEOUT_S)
        assert state.positions == pytest.approx([math.radians(30.0)] * 5)
        assert state.velocities == []
        assert state.efforts == []

        gripper = await asyncio.wait_for(
            h.emitted.gripper_gripper_states.next(), TIMEOUT_S
        )
        assert gripper.opening == pytest.approx(0.4)

        health = await asyncio.wait_for(
            h.emitted.motor_health_motor_health.next(), TIMEOUT_S
        )
        assert len(health.level) == 6
        assert list(health.winding_temp_c) == pytest.approx([30.0] * 6)

        response = await is_ready_fx.poll(h, TIMEOUT_S)
        assert response.ready
        assert h.devices.arm.writer() is None
        assert h.devices.gripper.writer() is None
        assert fake.written_goals == []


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
                (arms, h.emitted.arm_joint_states),
                (grippers, h.emitted.gripper_gripper_states),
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
        for captures in (h.emitted.arm_joint_states, h.emitted.gripper_gripper_states):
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
        arm = await backbone_of(h.devices.arm, joint_setpoints_fx)
        gripper = await backbone_of(h.devices.gripper, gripper_setpoints_fx)
        await arm.publish(
            joint_setpoints.Message(
                timestamp=time.time(),
                positions=[math.radians(15.0)] * 5,
                velocities=[],
                efforts=[],
            )
        )
        await gripper.publish(
            gripper_setpoints.Message(timestamp=time.time(), opening=0.5, max_effort=0.0)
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
        arm = await backbone_of(h.devices.arm, joint_setpoints_fx)
        await arm.publish(
            joint_setpoints.Message(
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
        await arm.publish(
            joint_setpoints.Message(
                timestamp=time.time(), positions=[0.2] * 5, velocities=[], efforts=[]
            )
        )
        # ... while a conforming follow-up still does.
        await wait_for_async(lambda: len(fake.written_goals) > 0)


async def test_stale_timestamped_setpoints_never_reach_the_bus():
    fake = FakeHardware()
    async with harness.start(make_setup(lambda config: fake), parameters=PARAMETERS) as h:
        # Stamped far in the past: legal shape, but the age gate must drop it.
        arm = await backbone_of(h.devices.arm, joint_setpoints_fx)
        await arm.publish(
            joint_setpoints.Message(
                timestamp=time.time() - 60.0, positions=[0.1] * 5, velocities=[], efforts=[]
            )
        )
        await asyncio.sleep(0.3)
        assert fake.written_goals == []


# The instance's time in the tests of the turns, which stands still.
NOW_S = 1_000.0


@dataclass(frozen=True)
class Limb:
    """A limb that a writer drives: its slot, its setpoint topic on the
    node's side and on the writer's, the setpoint of a position in device
    units and the goals that it puts on the bus."""

    slot: str
    topic: ModuleType
    fixture: ModuleType
    setpoint: Callable[[float], object]
    motors: tuple[str, ...]

    def goals(self, position: float) -> dict[str, float]:
        return pytest.approx(dict.fromkeys(self.motors, position))


ARM = Limb(
    "arm",
    joint_setpoints,
    joint_setpoints_fx,
    lambda degrees: joint_setpoints.Message(
        timestamp=NOW_S, positions=[math.radians(degrees)] * 5, velocities=[], efforts=[]
    ),
    JOINT_NAMES,
)
GRIPPER = Limb(
    "gripper",
    gripper_setpoints,
    gripper_setpoints_fx,
    lambda percent: gripper_setpoints.Message(
        timestamp=NOW_S, opening=percent / 100, max_effort=0.0
    ),
    (GRIPPER_NAME,),
)


@contextlib.asynccontextmanager
async def on_a_clock_that_stands(fake, monkeypatch):
    """The follower on `fake`, on a clock that stands at NOW_S. No setpoint
    and no target gets old, however slow the host is."""
    monkeypatch.setattr(device_mod, "COMMAND_SILENCE_LIMIT_S", math.inf)
    async with harness.start(
        make_setup(lambda config: fake), parameters=PARAMETERS, clock="consumer"
    ) as h:
        await h.clock.tick(int(NOW_S * 1e9))
        yield h


each_limb = pytest.mark.parametrize("limb", [ARM, GRIPPER], ids=lambda limb: limb.slot)


class Controller:
    """A writer that takes a limb for one turn at a time."""

    def __init__(self, limb: Limb, writer, commands):
        self._limb = limb
        self._writer = writer
        self._commands = commands
        self._grant = None

    @classmethod
    async def of(cls, h, limb: Limb, instance_id: str) -> "Controller":
        device = getattr(h.devices, limb.slot)
        writer = await device.writer_as(instance_id, WriteAccess.OnDemand)
        return cls(limb, writer, await limb.fixture.Publisher.declare(writer))

    async def acquire(self) -> None:
        self._grant = await self._writer.acquire()

    async def release(self) -> None:
        await self._grant.release()

    async def command(self, position: float) -> None:
        await self._commands.publish_in_turn(self._grant.turn, self._limb.setpoint(position))


def pausing(topic: ModuleType, monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Pauses the node between the arrival of a command on `topic` and its
    use. The first event is set once a command arrived, and the node goes on
    once the test sets the second."""
    arrived, go_on = asyncio.Event(), asyncio.Event()
    subscribe = topic.subscribe

    class Paused:
        def __init__(self, subscription):
            self._subscription = subscription

        async def next(self):
            command = await self._subscription.next()
            arrived.set()
            await go_on.wait()
            return command

    async def paused(node_runner):
        return Paused(await subscribe(node_runner))

    monkeypatch.setattr(topic, "subscribe", paused)
    return arrived, go_on


@each_limb
async def test_a_command_paused_past_the_end_of_its_turn_changes_nothing(limb, monkeypatch):
    fake = FakeHardware()
    arrived, go_on = pausing(limb.topic, monkeypatch)
    async with on_a_clock_that_stands(fake, monkeypatch) as h:
        first = await Controller.of(h, limb, "first")
        second = await Controller.of(h, limb, "second")
        await first.acquire()
        await first.command(10.0)
        await asyncio.wait_for(arrived.wait(), TIMEOUT_S)
        with pytest.raises(WriteAccessHeld, match="first"):
            await second.acquire()

        await first.release()
        await second.acquire()
        go_on.set()
        # The limb takes the commands in order, so the paused one is behind it
        # once the second one is on the bus.
        await second.command(20.0)
        await wait_for_async(lambda: fake.written_goals)
        assert fake.written_goals[0] == limb.goals(20.0)


@each_limb
async def test_the_servos_hold_the_last_target_until_the_next_writers_first_command(
    limb, monkeypatch
):
    fake = FakeHardware()
    async with on_a_clock_that_stands(fake, monkeypatch) as h:
        first = await Controller.of(h, limb, "first")
        second = await Controller.of(h, limb, "second")
        await first.acquire()
        await first.command(10.0)
        await wait_for_async(lambda: fake.written_goals)

        for change in (first.release, second.acquire):
            await change()
            reads = fake.position_reads
            await wait_for_async(lambda reads=reads: fake.position_reads > reads + 10)
        assert all(goals == limb.goals(10.0) for goals in fake.written_goals)
        assert not fake.disconnected

        await second.command(20.0)
        await wait_for_async(lambda: fake.written_goals[-1] == limb.goals(20.0))


async def test_the_arm_and_the_gripper_have_a_writer_each(monkeypatch):
    fake = FakeHardware()
    async with on_a_clock_that_stands(fake, monkeypatch) as h:
        arm = await Controller.of(h, ARM, "arm_controller")
        gripper = await Controller.of(h, GRIPPER, "gripper_controller")
        await arm.acquire()
        await gripper.acquire()
        await gripper.command(40.0)
        await gripper.release()
        await arm.command(10.0)
        await wait_for_async(lambda: any(JOINT_NAMES[0] in goals for goals in fake.written_goals))
        assert h.devices.gripper.writer() is None
        assert h.devices.arm.writer().instance.instance_id == "arm_controller"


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
