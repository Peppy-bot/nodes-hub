"""The base stream: the thumbsticks drive the chosen robot's base over
drive_link while a grip of either hand is held.

A squeeze takes the robot as it does for an arm (`grip_world`): the lease,
the write access of its base, then robot_stop's stop. The left thumbstick gives the velocity forward and
back along x and, on a base that drives sideways, along y; the right
thumbstick's left and right give the turn. A full deflection gives the limit
in its direction that the newest drive_states gives, as base_state's
describe_base gives it, and a partial one that fraction, so every setpoint
lies within the base's limits. Each setpoint is in the robot frame.
Movement carries the timestamp and motion epoch of the report that gives
its limits. Release zeros carry only the epoch.

The stream streams the commanded twist while the base grip is engaged, the
base follows now and the twist is not zero. The base follows now while its
newest drive_states, recorded within 0.5 s, reports following with a
nonzero motion epoch, no stop of its robot is in flight, and that report
arrived more than 0.5 s after the
newest stop of the robot that was answered or refused. When the stream stops
driving it streams zero velocity for the release burst, then nothing, and
the grip holds the robot through that burst; a hold the base reports does
not end the burst. The write access then goes back, and the lease after it.
A change of robot sends the burst to the base left
behind; the new base engages on the next squeeze.

The headset measures report age from arrival on the monotonic reading
of the instance's clock. A step back of that clock passes no time on that
reading.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import ModuleType

from peppygen.clock import PeppyClock
from peppylib import WriteAccessHeld, WriteAccessRefused

from xr_commander.bus import (
    MACHINE_CLOCK,
    Answered,
    CancellationToken,
    Failed,
    Outcome,
    Unanswered,
    log,
)
from xr_commander.config import Settings
from xr_commander.devices import (
    RESTING,
    FrameSource,
    Hand,
    Thumbstick,
    XrFrame,
    fresh_frame,
    hand_squeezing,
)
from xr_commander.drive import Driver, Stops
from xr_commander.fleet import Timing
from xr_commander.grip_world import (
    BASE,
    Engaged,
    NotReady,
    Phase,
    Ready,
    Readiness,
    Slot,
    Streamed,
    Tick,
    TickInputs,
    driven_pins,
    pin_on,
    reading_of,
    slot_pins,
)
from xr_commander.publish import GripStream, run_stream
from xr_commander.robots import PairedRobots

# The thumbstick that gives the velocity along x and y, and the one whose
# left and right give the turn.
LINEAR_HAND = Hand.LEFT
TURN_HAND = Hand.RIGHT

# A base that has sent no drive_states for longer than this (s) on the
# instance's clock does not report: base_state's bound of silence, 0.5 s.
REPORT_SILENCE_S = 0.5
_NS_PER_S = 1_000_000_000
# How long after a stop's answer or refusal a following starts the stream
# (s): a robot stop holds the base until more than 0.5 s pass, from the stop
# on, with no setpoint, as drive_link states.
STOP_HOLD_S = 0.5


class FollowState(StrEnum):
    """Whether the base follows the headset, as drive_states gives it."""

    FOLLOWING = "following"
    FLEET_HOLD = "fleet_hold"
    BASE_MODE = "base_mode"
    BASE_SILENCE = "base_silence"
    ROBOT_STOP = "robot_stop"
    FOLLOWER_GOAL = "follower_goal"


def _follow_state(value: str) -> FollowState:
    """ValueError naming a follow_state that drive_link does not give."""
    try:
        return FollowState(value)
    except ValueError:
        raise ValueError(f"follow_state {value!r} is none of drive_link's") from None


def _lowest(name: str, value: float) -> float:
    """A most negative velocity or turn rate; ValueError naming one that
    base_state does not allow."""
    if not (math.isfinite(value) and value <= 0.0):
        raise ValueError(f"{name} {value!r} is not 0 or below")
    return value


def _highest(name: str, value: float) -> float:
    """A most positive velocity or turn rate; ValueError naming one that
    base_state does not allow."""
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} {value!r} is not 0 or above")
    return value


@dataclass(frozen=True)
class AxisLimits:
    """The most negative and the most positive velocity of one axis of the
    base: `lowest` is 0 or below, `highest` 0 or above."""

    lowest: float
    highest: float

    def scaled(self, deflection: float) -> float:
        """The velocity a deflection in [-1, 1] commands: that fraction of
        the limit in its direction."""
        if deflection >= 0.0:
            return deflection * self.highest
        return -deflection * self.lowest


@dataclass(frozen=True)
class BaseLimits:
    """The base's limits, as the sticks scale them: along x, along y and of
    the turn. A base whose y range is 0 to 0 takes 0 along y."""

    x: AxisLimits
    y: AxisLimits
    turn: AxisLimits

    @classmethod
    def parse(cls, states) -> BaseLimits:
        """The limits that a drive_states gives, each axis's most negative
        and most positive velocity alone: finite, with the lowest at most 0
        and the highest at least 0, as base_state allows. ValueError names a
        limit outside that; the other limits are the follower's."""
        linear = states.linear_limits
        angular = states.angular_limits
        return cls(
            x=AxisLimits(
                _lowest("min_velocity along x", linear.min_velocity[0]),
                _highest("max_velocity along x", linear.max_velocity[0]),
            ),
            y=AxisLimits(
                _lowest("min_velocity along y", linear.min_velocity[1]),
                _highest("max_velocity along y", linear.max_velocity[1]),
            ),
            turn=AxisLimits(
                _lowest("min_rate", angular.min_rate),
                _highest("max_rate", angular.max_rate),
            ),
        )


@dataclass(frozen=True)
class BaseReport:
    """The newest drive_states of a base, as the headset reads it."""

    follow_state: FollowState
    # The base's mode, which the panel names while the mode holds the base.
    mode: str
    limits: BaseLimits
    # When it arrived, on the monotonic reading of `BaseReports` (s).
    arrived_s: float
    motion_epoch: int
    timestamp_s: float

    def follows_after(self, answered_s: float) -> bool:
        """Whether the base follows after a stop answered or refused at
        `answered_s`: this report gives following and arrived more than
        `STOP_HOLD_S` after it."""
        return (
            self.follow_state is FollowState.FOLLOWING
            and self.motion_epoch != 0
            and self.arrived_s - answered_s > STOP_HOLD_S
        )


class BaseReports:
    """Each linked base's newest drive_states, by the producer it is,
    timed on `monotonic`, the instance's monotonic reading. Every call runs
    on the loop: the drain records, the stream and the panel read."""

    def __init__(self, monotonic: Callable[[], float]) -> None:
        self._monotonic = monotonic
        self._newest: dict[object, BaseReport] = {}
        # Why the newest drive_states of each base was dropped, until one is
        # kept.
        self._dropped: dict[object, str] = {}

    def record(self, base, message) -> None:
        """`message`, a drive_states of `base`, as it arrives now. One whose
        follow_state drive_link does not give, or whose limits base_state
        does not allow, is dropped: ValueError naming the value, which
        `dropped` gives until a later one is kept."""
        try:
            follow_state = _follow_state(message.follow_state)
            limits = BaseLimits.parse(message)
        except ValueError as e:
            self._dropped[base] = str(e)
            raise
        self._newest[base] = BaseReport(
            follow_state=follow_state,
            mode=message.mode,
            limits=limits,
            arrived_s=self._monotonic(),
            motion_epoch=message.motion_epoch,
            timestamp_s=message.timestamp,
        )
        self._dropped.pop(base, None)

    def mark(self) -> float:
        """Now on the monotonic reading the reports arrive on (s)."""
        return self._monotonic()

    def newest(self, base) -> BaseReport | None:
        """`base`'s newest report while it reports: None before its first,
        for no base, and once more than `REPORT_SILENCE_S` passed since it
        arrived."""
        report = self._newest.get(base) if base is not None else None
        if report is None:
            return None
        if self._monotonic() - report.arrived_s > REPORT_SILENCE_S:
            return None
        return report

    def dropped(self, base) -> str | None:
        """Why `base`'s newest drive_states was dropped, None while it was
        kept."""
        return self._dropped.get(base) if base is not None else None


class BaseAccess:
    """The write access of the bases of the slot `access` is the generated
    module of. One node at a time has the access of a base."""

    def __init__(self, node_runner, access: ModuleType, timing: Timing) -> None:
        self._node_runner = node_runner
        self._access = access
        self._timeout_s = timing.call_timeout_s

    async def acquire(self, base) -> Outcome:
        """The grant of `base`, or why it is refused: at once while another
        node has it."""
        try:
            async with asyncio.timeout(self._timeout_s):
                return Answered(await self._access.acquire(self._node_runner, base))
        except WriteAccessHeld as held:
            return Failed(f"{held.holder.instance.instance_id} drives the base")
        except WriteAccessRefused as refused:
            return Failed(str(refused))
        except Exception as e:
            log(f"the write access of {base} unanswered: {e!r}")
            return Unanswered()

    async def give_back(self, grant) -> Outcome:
        """The access of `grant` goes back: answered once the base takes no
        setpoint of it any more. With no answer in time the return goes on."""
        try:
            async with asyncio.timeout(self._timeout_s):
                await grant.release()
        except TimeoutError:
            log(f"the return of the write access of {grant.device} unanswered")
            return Unanswered()
        return Answered(None)

    async def ended(self, grant) -> None:
        """Wait until the access of `grant` ended."""
        await grant.ended()


class NotedStops:
    """The robot stops of the headset, each noted on the monotonic reading of
    `BaseReports`: how many stops of a robot are in flight, and when the
    newest that was answered or refused ended. A refused stop counts: a
    backbone runs a stop it took, whatever its answer (robot_stop)."""

    def __init__(self, stops: Stops, reports: BaseReports) -> None:
        self._stops = stops
        self._reports = reports
        self._in_flight: Counter[str] = Counter()
        self._ended: dict[str, float] = {}

    async def stop(self, robot: str) -> str | None:
        self._in_flight[robot] += 1
        try:
            return await self._stops.stop(robot)
        finally:
            self._in_flight[robot] -= 1
            self._ended[robot] = self._reports.mark()

    def in_flight(self, robot: str) -> int:
        """How many stops of `robot` were sent and have neither an answer
        nor a refusal yet."""
        return self._in_flight[robot]

    def ended_at(self, robot: str) -> float | None:
        """When the newest stop of `robot` that was answered or refused
        ended (s), None before its first."""
        return self._ended.get(robot)


@dataclass(frozen=True)
class Twist:
    """A velocity of the robot frame: x forward and y leftward (m/s), and the
    turn about +z, counterclockwise seen from above (rad/s)."""

    x: float = 0.0
    y: float = 0.0
    turn: float = 0.0

    @property
    def is_zero(self) -> bool:
        return self == STILL


STILL = Twist()


def twist_of(left: Thumbstick, right: Thumbstick, limits: BaseLimits) -> Twist:
    """The velocity the sticks command: the left stick's forward and leftward
    deflection along x and y, and the right stick's leftward deflection as
    the turn, each a fraction of the limit in its direction."""
    return Twist(
        x=limits.x.scaled(left.forward),
        y=limits.y.scaled(left.left),
        turn=limits.turn.scaled(right.left),
    )


def _stick(frame: XrFrame | None, hand: Hand) -> Thumbstick:
    """`hand`'s thumbstick in `frame`, at rest while it is not tracked."""
    sample = frame.hand(hand) if frame is not None else None
    return sample.thumbstick if sample is not None else RESTING


def _motion_timestamp(timestamp_s: float) -> float:
    """Echo the base's time. Where a float spans multiple nanoseconds,
    decoding can round into the future, so use the preceding float."""
    earlier = math.nextafter(timestamp_s, -math.inf)
    return earlier if timestamp_s - earlier > 1 / _NS_PER_S else timestamp_s


# Why the base grip's squeeze requests nothing.
NO_BASE = "no base linked"
NOT_REPORTING = "the base does not report"


def base_ready(pin: Hashable | None, report: BaseReport | None) -> Readiness:
    """The base grip's readiness: a linked base with a report recorded within
    0.5 s."""
    if pin is None:
        return NotReady(NO_BASE)
    if report is None:
        return NotReady(NOT_REPORTING)
    return Ready()


def follows_now(
    report: BaseReport | None, *, stops_in_flight: int, stop_ended_s: float | None
) -> bool:
    """Whether the base of `report` follows now: `report` is its newest
    report within `REPORT_SILENCE_S` and gives following, no stop of its
    robot is in flight, and the report arrived more than `STOP_HOLD_S`
    after the newest stop of the robot that was answered or refused."""
    if report is None or stops_in_flight:
        return False
    assert stop_ended_s is not None, "an engaged base was taken with a stop"
    return report.follows_after(stop_ended_s)


async def _send_under_grant(publisher, grant, payload: bytes) -> None:
    """Send `payload` to the base of `grant`."""
    await publisher.publish(grant, payload)


async def stream_base(
    node_runner,
    *,
    topic_module,
    driver: Driver,
    stops: NotedStops,
    reports: BaseReports,
    session: FrameSource,
    robots: PairedRobots,
    settings: Settings,
    token: CancellationToken,
    clock: PeppyClock = MACHINE_CLOCK,
) -> None:
    """Drive the chosen robot's base from the thumbsticks while a grip of
    either hand is held, as the module states."""
    await run_stream(
        node_runner,
        topic_module,
        settings.tick_period_s,
        "base",
        token,
        base_tick(
            topic_module=topic_module,
            driver=driver,
            stops=stops,
            reports=reports,
            session=session,
            robots=robots,
            settings=settings,
            clock=clock,
        ),
        clock,
        send=_send_under_grant,
    )


@dataclass
class _DriveEpochs:
    """A late report can change the epoch just before or after the last
    drive. The burst covers both recent commands and the newest report."""

    base: Hashable
    last: tuple[int, int] | None = None
    prior: tuple[int, int] | None = None
    index: int = 0

    def setpoint(
        self, twist: Twist, report: BaseReport | None, now_s: float
    ) -> tuple[int, float | None]:
        """The epoch and optional base timestamp for this setpoint."""
        # Keep the 0.5 s deadline inclusive on the instance's nanosecond clock.
        now_ns = round(now_s * _NS_PER_S)
        if not twist.is_zero:
            assert report is not None and report.motion_epoch
            if self.last is not None and self.last[0] != report.motion_epoch:
                self.prior = self.last
            self.last = report.motion_epoch, now_ns
            self.index = 0
            return report.motion_epoch, _motion_timestamp(report.timestamp_s)

        assert self.last is not None, "only a drive starts a release burst"
        last = self.last[0]
        prior = last
        if self.prior is not None:
            epoch, at_ns = self.prior
            if now_ns - at_ns <= REPORT_SILENCE_S * _NS_PER_S:
                prior = epoch
        newest = report.motion_epoch if report is not None else 0
        epochs = (last, prior, newest or last)
        epoch = epochs[self.index]
        self.index = (self.index + 1) % len(epochs)
        return epoch, None


def base_tick(
    *,
    topic_module,
    driver: Driver,
    stops: NotedStops,
    reports: BaseReports,
    session: FrameSource,
    robots: PairedRobots,
    settings: Settings,
    clock: PeppyClock,
) -> Callable[[], tuple[object, bytes] | None]:
    """One tick of the base stream: the base grip's `Tick`, the target, the
    burst, its `Streamed`, then the grant and the setpoint to send under it.
    The burst ends once the headset lost the write access of its base."""
    stream = GripStream[Twist](Slot.BASE)
    epochs: _DriveEpochs | None = None

    def tick() -> tuple[object, bytes] | None:
        nonlocal epochs
        frame = fresh_frame(session, settings.stale_timeout_s, clock)
        _names, chosen = robots.standing()
        bases = robots.bases()
        reported = {base: reports.newest(base) for base in bases.peers}
        stops_in_flight = stops.in_flight(chosen) if chosen is not None else 0
        stop_ended_s = stops.ended_at(chosen) if chosen is not None else None
        now_s = clock.monotonic()
        peers, pins = slot_pins({Slot.BASE: bases}, chosen)
        pin = pin_on(pins, Slot.BASE)
        readings = {hand: reading_of(hand_squeezing(frame, hand)) for hand in Hand}
        phase_pin = pin_on(driven_pins(driver.world.grips.base.phase), Slot.BASE)
        inputs = TickInputs(
            readings,
            chosen,
            peers,
            pins,
            base_ready(pin, reported.get(pin)),
            base_ready(phase_pin, reported.get(phase_pin)),
        )
        world = driver.step(Tick(BASE, inputs))
        phase, write = world.grips.base.phase, world.base_write()
        target = _target(phase, frame, reported, stops_in_flight, stop_ended_s)
        writable = bases.peers if write is not None else frozenset()
        streamed = stream.step(
            phase, target=target, held=STILL, peers=writable, now_s=now_s
        )
        driver.step(Streamed(BASE, streamed.burst_running))
        if streamed.send is None:
            epochs = None
            return None
        base, twist = streamed.send
        assert write is not None, "a setpoint goes out under a write access"
        if epochs is None or epochs.base != base:
            epochs = _DriveEpochs(base)
        epoch, timestamp = epochs.setpoint(twist, reported.get(base), reports.mark())
        return write.grant, topic_module.build_message(
            None, timestamp, [twist.x, twist.y, 0.0], [0.0, 0.0, twist.turn], epoch
        )

    return tick


def _target(
    phase: Phase,
    frame: XrFrame | None,
    reported: Mapping[Hashable, BaseReport | None],
    stops_in_flight: int,
    stop_ended_s: float | None,
) -> Twist | None:
    """The twist the engaged base streams this tick, None for none."""
    if not isinstance(phase, Engaged):
        return None
    report = reported.get(pin_on(phase.pins, Slot.BASE))
    if not follows_now(
        report, stops_in_flight=stops_in_flight, stop_ended_s=stop_ended_s
    ):
        return None
    left, right = _stick(frame, LINEAR_HAND), _stick(frame, TURN_HAND)
    twist = twist_of(left, right, report.limits)
    return None if twist.is_zero else twist
