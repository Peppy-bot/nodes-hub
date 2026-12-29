"""The command streams of the hands, one task for the arm and one for the
gripper of each hand, and what every stream of a grip shares, the base's
included (`base`): the loop that publishes a stream, the release burst
(`ReleaseHold`) and the pins each grip stream sends to (`GripStream`), and
the drain that keeps the newest report of each linked device.

Each slot holds the device of each robot; a stream commands the pins of its
grip's phase, each under its write access, and is silent toward every other
device. Silence is the deadman. A squeeze engages a hand only once the
headset holds the robot (`grip_world`): its lease taken, or its open lease
found to allow the headset, the write access of the hand's arm and gripper
acquired, and the moves in flight on the robot stopped. The hand then starts
from the measured pose of the arm, and streams nothing while it has no fresh
one. When a stream stops driving it streams a release burst of the measured
pose to the arm it last drove, so the arm stops where it is, and the hand
holds the robot and its write accesses until that burst ends. Each tick reads
its inputs once and steps the world before it streams; no tick awaits a call.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Generic, TypeVar

import peppygen.clock
from control_core_py import runtime
from control_core_py.geometry import Pose, Stamped
from peppygen.clock import PeppyClock

from xr_commander.bus import (
    MACHINE_CLOCK,
    CancellationToken,
    Latch,
    log,
    messages,
    subscribe_or_log,
)
from xr_commander.clutch import HandClutch, Setpoint
from xr_commander.config import Settings
from xr_commander.devices import (
    FrameSource,
    Hand,
    HandSample,
    fresh_sample,
    gripper_opening,
)
from xr_commander.drive import Driver
from xr_commander.grip_world import (
    Engaged,
    NotReady,
    Phase,
    Pins,
    Ready,
    Readiness,
    Slot,
    Streamed,
    Tick,
    TickInputs,
    Write,
    driven_pins,
    pin_on,
    reading_of,
    slot_pins,
)
from xr_commander.robots import LinkedRobots, SlotDevices

# What a release burst holds: an arm's pose, or a base's velocity.
Held = TypeVar("Held")


class MeasuredPoses:
    """Each linked arm's most recent measured pose, by the arm that reported
    it, aged by its arrival on `clock`, the instance's: simulated time in a
    simulation. One writer, one reader, both on the loop."""

    def __init__(self, clock: PeppyClock) -> None:
        self._clock = clock
        # Each pose with its arrival: the reading, and how many times the
        # clock had gone back.
        self._latest: dict[object, tuple[Stamped[Pose], float, int]] = {}

    def steps_back(self) -> int:
        """How many times the clock that the poses age on had gone back."""
        return self._clock.steps_back()

    def set(self, arm, pose: Stamped[Pose]) -> None:
        self._latest[arm] = (pose, self._clock.monotonic(), self._clock.steps_back())

    def fresh(self, arm, stale_timeout_s: float) -> Stamped[Pose] | None:
        """`arm`'s measured pose, or None when it has reported none recently,
        or none since the clock last went back: a dead follower's last report
        is not a pose the arm is still at, and no arm has no pose."""
        if arm is None or arm not in self._latest:
            return None
        pose, received_monotonic_s, steps_back = self._latest[arm]
        if steps_back != self._clock.steps_back():
            return None
        if self._clock.monotonic() - received_monotonic_s > stale_timeout_s:
            return None
        return pose


# Why a hand's squeeze requests nothing.
NO_DEVICE = "no arm or gripper linked for this hand"
NO_MEASURED_POSE = "no measured pose"


def arm_ready(pins: Pins, poses: Mapping[Hashable, Stamped[Pose] | None]) -> Readiness:
    """A hand's readiness: a linked arm or gripper, and a fresh measured pose
    of the arm when it has one."""
    arm = pin_on(pins, Slot.ARM)
    if arm is None and pin_on(pins, Slot.GRIPPER) is None:
        return NotReady(NO_DEVICE)
    if arm is not None and poses.get(arm) is None:
        return NotReady(NO_MEASURED_POSE)
    return Ready()


# How long the release burst streams after a stream stops driving. An arm's
# follower may keep converging to the last command it heard (openarm's
# backbone documents that choice), so an arm's release commands "stay where
# the robot is"; a base's commands zero velocity, which drive_link says
# brings the base to rest sooner.
RELEASE_HOLD_S = 0.25
# The burst's floor in messages: it ends once it sent this many and
# RELEASE_HOLD_S passed, so one dropped sample cannot lose the stop at any
# command rate.
RELEASE_HOLD_MESSAGES = 3


@dataclass(frozen=True)
class _Burst(Generic[Held]):
    value: Held
    started_s: float
    sent: int = 0


class ReleaseHold(Generic[Held]):
    """The release burst: when a stream stops driving, the value it holds at
    that tick becomes the streamed value. Each tick of the burst sends it;
    after the send the burst ends once it has sent `RELEASE_HOLD_MESSAGES`
    values and `RELEASE_HOLD_S` passed since its start. It also ends at a
    tick that may not send to its device any more. With nothing to hold, no
    burst starts."""

    def __init__(self) -> None:
        self._driving = False
        self._burst: _Burst[Held] | None = None

    @property
    def running(self) -> bool:
        return self._burst is not None

    def step(
        self,
        *,
        target: Held | None,
        held: Held | None,
        now_s: float,
        writable: bool,
    ) -> Held | None:
        """This tick's value, None for silence: `target` while driving, then
        `held`, latched at the tick the driving stopped, for the burst."""
        if target is not None:
            self._driving = True
            self._burst = None
            return target
        if self._driving:
            self._driving = False
            if held is not None:
                self._burst = _Burst(held, now_s)
        if self._burst is None:
            return None
        if not writable:
            self._burst = None
            return None
        burst = replace(self._burst, sent=self._burst.sent + 1)
        ended = (
            burst.sent >= RELEASE_HOLD_MESSAGES
            and now_s - burst.started_s >= RELEASE_HOLD_S
        )
        self._burst = None if ended else burst
        return burst.value


def _held_pose(measured_ee: Stamped[Pose] | None) -> Setpoint | None:
    """What an arm's release burst holds: the measured pose in its frame,
    None without a fresh one."""
    if measured_ee is None:
        return None
    return Setpoint(measured_ee.frame, measured_ee.value)


@dataclass(frozen=True)
class StreamStep(Generic[Held]):
    """One tick of a grip stream: the device and value it sends, None for
    silence, and whether the burst runs, after this tick or in this tick's
    send."""

    send: tuple[Hashable, Held] | None
    burst_running: bool


def writable(slot: SlotDevices, write: Write | None) -> frozenset[Hashable]:
    """The devices of `slot` that a stream may send to: the linked ones, while
    `write` stands, the write access that its grip holds there."""
    return slot.devices if write is not None else frozenset()


class GripStream(Generic[Held]):
    """A grip's stream on one slot: every value goes to the phase's pin on
    the slot, the burst to the pin the stream last drove."""

    def __init__(self, slot: Slot) -> None:
        self._slot = slot
        self._burst: ReleaseHold[Held] = ReleaseHold()
        self._driven: Hashable | None = None

    def step(
        self,
        phase: Phase,
        *,
        target: Held | None,
        held: Held | None,
        writable: frozenset[Hashable],
        now_s: float,
    ) -> StreamStep[Held]:
        """This tick's send from the phase after its `Tick` step: `target`
        to an `Engaged` phase's pin, else the burst's `held` value while its
        pin is among `writable`."""
        assert target is None or isinstance(phase, Engaged), (
            "a target drives an engaged grip"
        )
        pin = pin_on(driven_pins(phase), self._slot)
        if self._burst.running:
            assert pin == self._driven, "the burst goes to the pin last driven"
        if target is not None:
            assert pin in writable, "a target goes out under a write access"
            self._driven = pin
        value = self._burst.step(
            target=target, held=held, now_s=now_s, writable=pin in writable
        )
        send = None if value is None else (pin, value)
        in_burst = target is None and value is not None
        return StreamStep(send, self._burst.running or in_burst)


async def drain(
    node_runner,
    topic_module,
    label: str,
    keep: Callable[[object, object], None],
    token: CancellationToken,
) -> None:
    """Hand each (device, message) of `topic_module` to `keep` until the token
    cancels. A message that `keep` refuses by raising is logged once until
    one is kept: a malformed message repeats at its stream's rate. With no
    subscription, which is logged, nothing is kept, and the stream that
    reads it never engages."""
    subscription = await subscribe_or_log(node_runner, topic_module, label)
    if subscription is None:
        return
    unusable = Latch()
    async for device, message in messages(subscription, token, label):
        try:
            keep(device, message)
            unusable.clear()
        except Exception as e:
            unusable.trip(f"{label} unusable: {e!r}")


async def drain_pose_states(
    node_runner,
    topic_module,
    holder: MeasuredPoses,
    label: str,
    token: CancellationToken,
) -> None:
    """Keep `holder` at every linked arm's newest measured pose."""

    def keep(arm, message) -> None:
        pose = Pose.parse(message.position, message.orientation)
        holder.set(arm, Stamped.parse(message.frame, message.timestamp, pose))

    await drain(node_runner, topic_module, f"{label} pose_states", keep, token)


async def run_stream(
    node_runner,
    topic_module,
    period: float,
    label: str,
    token: CancellationToken,
    build: Callable[[], tuple[object, bytes] | None],
    clock: PeppyClock,
) -> None:
    """Every `period` seconds send the payload of the `(grant, payload)` that
    `build()` returns to the device of the grant, skipping ticks that return
    None. A grant that ended between the build and the send is a logged
    refusal."""
    try:
        publisher = await topic_module.declare_publisher(node_runner)
    except Exception as e:
        log(f"failed to declare the {label} publisher: {e!r}")
        return

    building = Latch()
    publishing = Latch()

    async for _ in runtime.steps(clock.steps(period), token):
        try:
            built = build()
            building.clear()
        except Exception as e:
            building.trip(f"{label} could not build a message: {e!r}")
            continue
        if built is None:
            continue

        grant, payload = built
        try:
            await publisher.publish(grant, payload)
            publishing.clear()
        except Exception as e:
            publishing.trip(f"{label} publish failing: {e!r}")


async def stream_pose(
    node_runner,
    *,
    topic_module,
    handedness: Hand,
    driver: Driver,
    clutch: HandClutch,
    session: FrameSource,
    measured: MeasuredPoses,
    robots: LinkedRobots,
    settings: Settings,
    token: CancellationToken,
    clock: PeppyClock = MACHINE_CLOCK,
) -> None:
    """Drive the chosen robot's arm on one hand's pose_link slot from the
    clutch, and decide for both streams of the hand when it engages.

    A squeeze engages once the hand has a linked arm or gripper of the chosen
    robot, a fresh measured pose of the arm, and the headset holds the robot
    and the write access of both. Releasing the clutch streams a short freeze
    burst of the measured pose, so the follower stops where the robot is, and
    the hand keeps the robot until the burst ends. A change of robot is a
    release: the robot last driven gets the burst at its own measured pose,
    and the new robot engages on the next squeeze. Each setpoint gives the
    time of its tick on this instance's clock, the clock of transforms, so the
    follower drops by its age a setpoint that a stall held back."""
    await run_stream(
        node_runner,
        topic_module,
        settings.tick_period_s,
        f"{handedness} arm",
        token,
        pose_tick(
            topic_module=topic_module,
            handedness=handedness,
            driver=driver,
            clutch=clutch,
            session=session,
            measured=measured,
            robots=robots,
            settings=settings,
            clock=clock,
        ),
        clock,
    )


def pose_tick(
    *,
    topic_module,
    handedness: Hand,
    driver: Driver,
    clutch: HandClutch,
    session: FrameSource,
    measured: MeasuredPoses,
    robots: LinkedRobots,
    settings: Settings,
    clock: PeppyClock,
    timestamp_s: Callable[[], float] = peppygen.clock.now,
) -> Callable[[], tuple[object, bytes] | None]:
    """One tick of a hand's pose stream: its grip's `Tick`, the clutch, the
    burst, its `Streamed`, then the grant and the setpoint to send under it.
    `timestamp_s` stamps each setpoint: this instance's bound clock. A
    simulation that goes back ends the hand's engagement and its burst, whose
    poses are of before."""
    stream = GripStream[Setpoint](Slot.ARM)
    steps_back = measured.steps_back()

    def tick() -> tuple[object, bytes] | None:
        nonlocal stream, steps_back
        # Stamped first: a clock that cannot stamp fails the tick before any
        # step.
        timestamp = timestamp_s()
        sample = fresh_sample(session, handedness, settings.stale_timeout_s, clock)
        if measured.steps_back() != steps_back:
            steps_back = measured.steps_back()
            clutch.release()
            stream = GripStream[Setpoint](Slot.ARM)
        _names, chosen = robots.standing()
        arms = robots.arms(handedness)
        linked, pins = slot_pins(
            {Slot.ARM: arms, Slot.GRIPPER: robots.grippers(handedness)}, chosen
        )
        now_s = clock.monotonic()
        poses = {
            arm: measured.fresh(arm, settings.stale_timeout_s) for arm in arms.devices
        }
        squeezing = None if sample is None else sample.squeezing
        readings = {handedness: reading_of(squeezing)}
        before = driver.world.grips.of(handedness).phase
        inputs = TickInputs(
            readings,
            chosen,
            linked,
            pins,
            arm_ready(pins, poses),
            arm_ready(driven_pins(before), poses),
        )
        world = driver.step(Tick(handedness, inputs))
        phase = world.grips.of(handedness).phase
        write = world.write_of(handedness, Slot.ARM)
        measured_ee = poses.get(pin_on(driven_pins(phase), Slot.ARM))
        target = clutch.step(
            squeezing=isinstance(phase, Engaged),
            hand=sample.pose if sample is not None else None,
            measured_ee=measured_ee,
        )
        streamed = stream.step(
            phase,
            target=target,
            held=_held_pose(measured_ee),
            writable=writable(arms, write),
            now_s=now_s,
        )
        driver.step(Streamed(handedness, streamed.burst_running))
        if streamed.send is None:
            return None
        _arm, commanded = streamed.send
        pose = commanded.pose
        return write.grant, topic_module.build_message(
            commanded.frame,
            timestamp,
            list(pose.position.position),
            list(pose.orientation.xyzw),
        )

    return tick


def gripper_opening_now(
    sample: HandSample | None,
    chosen: str | None,
    must_release: bool,
    phase: Phase,
    arm_follows: bool,
    open_fraction: float,
) -> float | None:
    """The opening that the gripper stream sends at one tick: the trigger's,
    while the phase is engaged with a gripper on the chosen robot, the hand's
    own fresh sample squeezes, the hand has no `must_release`, and the hand's
    arm, when the phase has one, follows it (`arm_follows`); None
    otherwise."""
    if sample is None or not sample.squeezing or must_release:
        return None
    if not isinstance(phase, Engaged) or phase.robot != chosen:
        return None
    if pin_on(phase.pins, Slot.GRIPPER) is None:
        return None
    if pin_on(phase.pins, Slot.ARM) is not None and not arm_follows:
        return None
    return gripper_opening(sample.trigger, open_fraction)


async def stream_gripper(
    node_runner,
    *,
    topic_module,
    handedness: Hand,
    driver: Driver,
    clutch: HandClutch,
    session: FrameSource,
    robots: LinkedRobots,
    settings: Settings,
    token: CancellationToken,
    clock: PeppyClock = MACHINE_CLOCK,
    timestamp_s: Callable[[], float] = peppygen.clock.now,
) -> None:
    """Drive the gripper pin of the hand's engaged phase from its trigger, at
    each tick whose own fresh sample squeezes with no release owed, while the
    phase is on the chosen robot and the hand's arm follows its `clutch`.
    `timestamp_s` stamps each setpoint, as it stamps the pose stream's: this
    instance's bound clock.

    A robot left behind keeps its last opening: silence holds the grasp. The
    new robot's gripper follows from the next squeeze.
    """

    def build() -> tuple[object, bytes] | None:
        sample = fresh_sample(session, handedness, settings.stale_timeout_s, clock)
        _names, chosen = robots.standing()
        world = driver.world
        opening = gripper_opening_now(
            sample,
            chosen,
            world.hands.of(handedness).must_release,
            world.grips.of(handedness).phase,
            clutch.engaged,
            settings.gripper_open_fraction,
        )
        if opening is None:
            return None
        grant = world.write_of(handedness, Slot.GRIPPER).grant
        # A trigger carries no effort intent, so max_effort rides 0 and the
        # follower's ceiling applies.
        return grant, topic_module.build_message(timestamp_s(), opening, 0.0)

    await run_stream(
        node_runner,
        topic_module,
        settings.tick_period_s,
        f"{handedness} gripper",
        token,
        build,
        clock,
    )
