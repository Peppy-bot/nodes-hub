"""The lift steps: while the base grip holds the chosen robot (a grip of
either hand, the deadman) and the right thumbstick's up or down holds that
stick (`drive_controls_py.OneAxisStick`), the headset steps the robot's lift
with lift_motion's move_lift goals, by control_core's steps of a lift
(`drive_controls_py.LiftSteps`), as the web commander steps it.

The goals go to the robot's producer of lift_motion, one at a time, as its
producer of lift_state's describe_lift gives the lift: on a lift with named
states, each to the next of them above or below the lift's measured position,
the newest lift_states of that producer; on a lift with none, each to the
measured position plus the lift's step_length for a step up or minus it for a
step down, within its limits. On release the headset cancels the running
goal, and sends the next goal once that one ended. When a goal completes and
the step is still held, the next goes from the new measured position. A goal
that the lift's backbone refuses, one that fails, one that another caller
ends, one that reaches the last step in its direction, and a press with no
step left that way stop the held step: nothing more goes until it is
released, and the base row of the panel says why until the next press.

The lift's backbone refuses a move_lift while a leader streams to the base,
through drive_link's window after the leader's last setpoint arrives. So a
step held while the headset's own base stream is within that window, its
release burst included, waits one tick more (`base.OwnStreamWindow`): the
base row says it waits, and its goal goes once that passes while the step is
still held.

The headset holds the robot for the steps through the base grip: its squeeze
took the lease and stopped the moves in flight, and its release, the loss of
the lease and a change of robot release the step. The times of lift_states
and of the base stream's setpoints count on one elapsed instance clock
(`base.InstanceTimeline`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import drive_controls_py
from drive_controls_py import (
    DescriptionRead,
    LiftDescription,
    LiftLimits,
    LiftOrder,
    LiftReport,
    LiftStep,
    LiftSteps,
    LiftView,
    StepEnd,
    StepGoal,
)

from xr_commander.base import InstanceTimeline, OwnStreamWindow
from xr_commander.bus import (
    GOAL_CANCEL_TIMEOUT_S,
    GOAL_SEND_TIMEOUT_S,
    REAL_CLOCK,
    Answered,
    CancellationToken,
    Clock,
    cause,
    fire_goal,
    log,
    outcome_of,
    producer_key,
    refusal_of,
    spawn,
    ticks,
)
from xr_commander.config import Settings
from xr_commander.devices import TURN_HAND, FrameSource, fresh_frame
from xr_commander.drive import Driver
from xr_commander.grip_world import Engaged
from xr_commander.robots import PairedRobots

# How long the headset waits for the result of a step (s): a move_lift runs
# its plan in at most 60 s and settles within at most 60 s after, as
# lift_motion bounds duration_s and settle_timeout_s.
STEP_RESULT_TIMEOUT_S = 120.0


def description_of(data) -> LiftDescription:
    """What describe_lift's answer `data` gives: its limits, the positions of
    its named states and its step_length; ValueError naming the values that
    give no lift the headset steps."""
    limits = LiftLimits.parse(data.lower_limit, data.upper_limit, data.max_velocity)
    named_states = [state.joint_position for state in data.named_states]
    return LiftDescription.parse(limits, named_states, data.step_length)


class LiftLineKind(StrEnum):
    """What the headset tells of its steps of the lift, by the name of
    control_core's line."""

    RAISING = "raising"
    LOWERING = "lowering"
    STOPPING = "stopping"
    AT_TOP = "at_top"
    AT_BOTTOM = "at_bottom"
    REFUSED = "refused"
    FAILED = "failed"
    ENDED = "ended"
    NO_LIFT = "no_lift"
    READING_DESCRIPTION = "reading_description"
    DESCRIPTION_UNREADABLE = "description_unreadable"
    NOT_REPORTING = "not_reporting"
    WAITING = "waiting"


@dataclass(frozen=True)
class LiftLine:
    """The line of the steps: its kind, the target of the goal in flight (m)
    for `RAISING` and `LOWERING`, and why for `REFUSED`, `FAILED`, `ENDED`
    and `DESCRIPTION_UNREADABLE`. `AT_TOP` and `AT_BOTTOM`: no step is left
    that way, at the highest or the lowest named state, or on a lift with
    none, at the limit. `WAITING`: a step held within drive_link's window of
    the headset's own base stream."""

    kind: LiftLineKind
    target: float | None = None
    why: str | None = None

    @classmethod
    def of(cls, line: drive_controls_py.LiftLine) -> LiftLine:
        """The line control_core's steps give; ValueError for a name with no
        kind."""
        return cls(LiftLineKind(line.name), line.target, line.why)

    @property
    def moving(self) -> bool:
        """Whether a goal of a step is in flight toward its target."""
        return self.kind in (LiftLineKind.RAISING, LiftLineKind.LOWERING)

    @property
    def text(self) -> str:
        """The line as the status panel says it."""
        match self.kind:
            case LiftLineKind.RAISING:
                return f"lift up to {self.target:.3f} m"
            case LiftLineKind.LOWERING:
                return f"lift down to {self.target:.3f} m"
            case LiftLineKind.STOPPING:
                return "stopping the lift"
            case LiftLineKind.AT_TOP:
                return "the lift stands at its highest step"
            case LiftLineKind.AT_BOTTOM:
                return "the lift stands at its lowest step"
            case LiftLineKind.REFUSED:
                return f"lift step refused: {self.why}"
            case LiftLineKind.FAILED:
                return f"lift step failed: {self.why}"
            case LiftLineKind.ENDED:
                return f"lift step ended: {self.why}"
            case LiftLineKind.NO_LIFT:
                return "this robot has no lift"
            case LiftLineKind.READING_DESCRIPTION:
                return "reading the lift's description"
            case LiftLineKind.DESCRIPTION_UNREADABLE:
                return f"the lift's description is unreadable: {self.why}"
            case LiftLineKind.NOT_REPORTING:
                return "the lift does not report: check its backbone"
            case LiftLineKind.WAITING:
                return "the lift step goes once 0.5 s pass after the base drive"


class LiftReports:
    """Each lift's newest lift_states, by the (core node, instance id) of the
    producer that sent it, as it arrived on `timeline`, and the answers of
    each producer's describe_lift. Every call runs on the loop."""

    def __init__(self, timeline: InstanceTimeline) -> None:
        self._timeline = timeline
        self._newest: dict[tuple[str, str], LiftReport] = {}
        # Each producer's describe_lift: what it gives, or why it cannot be
        # read; a producer asked and not answered is absent.
        self._descriptions: dict[tuple[str, str], LiftDescription | str] = {}

    def record(self, producer, message) -> None:
        """`message`, a lift_states of `producer`, as it arrives now. One whose
        joint_position is not finite is dropped: ValueError naming it."""
        arrived_ns = self._timeline.elapsed_ns()
        report = LiftReport.parse(message.joint_position, arrived_ns)
        self._newest[producer_key(producer)] = report

    def description_read(self, producer, read: LiftDescription | str) -> None:
        """The answer of `producer`'s describe_lift: what it gives, or why it
        cannot be read."""
        self._descriptions[producer_key(producer)] = read

    def ask_again(self, producer) -> None:
        """Forgets an answer of `producer`'s describe_lift that gave no
        description, so that it is asked again."""
        key = producer_key(producer)
        if isinstance(self._descriptions.get(key), str):
            del self._descriptions[key]

    def answered(self, producer) -> bool:
        """Whether `producer`'s describe_lift answered."""
        return producer_key(producer) in self._descriptions

    def view(self, state, motion, stream_ends_ns: int | None) -> LiftView:
        """The lift now of the robot whose producer of lift_state is `state`
        and whose producer of lift_motion is `motion`, None where it has none,
        while drive_link's window of the headset's own base stream ends at
        `stream_ends_ns` (`OwnStreamWindow.ends_ns`)."""
        if state is None or motion is None:
            return LiftView.no_lift()
        key = producer_key(state)
        return LiftView.of(
            self._read(key),
            self._newest.get(key),
            stream_ends_ns,
            self._timeline.mark(),
        )

    def _read(self, key: tuple[str, str]) -> DescriptionRead:
        """How far the describe_lift of the producer `key` is read."""
        read = self._descriptions.get(key)
        if read is None:
            return DescriptionRead.unread()
        if isinstance(read, str):
            return DescriptionRead.unreadable(read)
        return DescriptionRead.read(read)


@dataclass(frozen=True)
class LiftModules:
    """The generated modules of the lift's slots: lift_state's lift_states and
    describe_lift, lift_motion's move_lift."""

    lift_states: object
    describe_lift: object
    move_lift: object


class LiftDriver:
    """The headset's steps of the lift and the shell that runs them. Every
    method runs on the node's loop; each order runs as a task whose outcome
    is the next event. The steps log each warning they give."""

    def __init__(
        self,
        node_runner,
        *,
        robots: PairedRobots,
        reports: LiftReports,
        window: OwnStreamWindow,
        modules: LiftModules,
    ) -> None:
        self._node_runner = node_runner
        self._robots = robots
        self._reports = reports
        self._window = window
        self._modules = modules
        self._steps = LiftSteps(log)
        # The goal the lift's backbone accepted, until it ends.
        self._handle = None
        # The robot whose lift the steps are of: the one the base grip holds,
        # else the chosen one; None before the first.
        self._robot: str | None = None
        # The step held at the last reading.
        self._held: LiftStep | None = None
        # The producers of lift_state whose describe_lift is asked now.
        self._asking: set[tuple[str, str]] = set()

    def tick(self, robot: str | None, held: LiftStep | None) -> None:
        """One reading: `held` on `robot`, the robot the base grip holds, None
        while it holds none. The steps are of that robot's lift, else of the
        chosen robot's, so the panel's base row tells of the robot it shows.
        A change of that robot reaches the steps as a release first."""
        stepped = robot if robot is not None else self._robots.chosen()
        if stepped is not None and stepped != self._robot:
            self._robot = stepped
            self._step(None)
        self._step(held)

    def line(self) -> LiftLine | None:
        """What the panel's base row says of the steps now."""
        line = self._steps.line(self._view())
        return None if line is None else LiftLine.of(line)

    def _step(self, held: LiftStep | None) -> None:
        """One step of the steps while the controls hold `held`: a press asks
        again for a describe_lift that could not be read."""
        state, _motion = self._producers()
        pressed = held is not None and held != self._held
        self._held = held
        if pressed and state is not None:
            self._reports.ask_again(state)
        self._ask_description(state)
        self._run(self._steps.step(held, self._view()))

    def _view(self) -> LiftView:
        """The lift of the robot the steps are of, now."""
        state, motion = self._producers()
        return self._reports.view(state, motion, self._window.ends_ns())

    def _producers(self):
        """The producers of lift_state and of lift_motion of the robot the
        steps are of, None where it has none."""
        return (
            self._robots.producer_of(self._modules.lift_states, self._robot),
            self._robots.producer_of(self._modules.move_lift, self._robot),
        )

    def _ask_description(self, state) -> None:
        """Asks `state`'s describe_lift while it has not answered and is not
        asked."""
        if state is None or self._reports.answered(state):
            return
        key = producer_key(state)
        if key in self._asking:
            return
        self._asking.add(key)
        spawn(self._read_description(state, key))

    async def _read_description(self, state, key: tuple[str, str]) -> None:
        describe = self._modules.describe_lift
        call = describe.poll(self._node_runner, state, GOAL_SEND_TIMEOUT_S)
        outcome = await outcome_of(call, describe.Failure, "describe_lift")
        self._asking.discard(key)
        refused = refusal_of(outcome, "describe_lift did not answer")
        if refused is not None:
            self._reports.description_read(state, refused)
            return
        assert isinstance(outcome, Answered)
        try:
            description = description_of(outcome.response.data)
        except ValueError as e:
            self._reports.description_read(state, str(e))
            return
        self._reports.description_read(state, description)

    def _run(self, order: LiftOrder | None) -> None:
        """Runs `order`: a goal to the lift's backbone of the robot the steps
        are of, or a cancel of the goal it accepted."""
        if order is None:
            return
        goal = order.goal
        if goal is None:
            assert self._handle is not None, "a cancel goes to an accepted goal"
            spawn(_cancel(self._handle))
            return
        _state, motion = self._producers()
        assert motion is not None, "a goal goes to a lift that reports"
        spawn(self._send(motion, goal))

    async def _send(self, motion, goal: StepGoal) -> None:
        """Sends `goal` to `motion`, and steps its answer and, once accepted,
        its end."""
        module = self._modules.move_lift
        fired = await fire_goal(
            self._node_runner,
            module,
            motion,
            module.TARGET_ACTION_NAME,
            joint_position=goal.joint_position,
            duration_s=goal.duration_s,
            settle_tolerance_m=goal.settle_tolerance_m,
            settle_timeout_s=goal.settle_timeout_s,
        )
        if fired is None:
            self._answered("the goal could not be sent (see log)")
            return
        if not fired.accepted:
            self._answered(cause(fired.refusal.message))
            return
        self._handle = fired
        self._answered(None)
        end = await _end_of(fired)
        self._handle = None
        self._steps.ended(end)

    def _answered(self, refusal: str | None) -> None:
        self._run(self._steps.answered(refusal))


async def _end_of(handle) -> StepEnd:
    """How the accepted goal `handle` ended."""
    try:
        result = await handle.get_result(STEP_RESULT_TIMEOUT_S)
    except Exception as e:
        return StepEnd.failed(f"the goal's result did not come: {e!r}")
    match result.status.name:
        case "COMPLETED":
            return StepEnd.completed()
        case "CANCELLED":
            return StepEnd.cancelled(result.cancel_reason or "cancelled")
        case "FAILED":
            return StepEnd.failed(cause(result.failure.message))
        case _:
            return StepEnd.failed("the lift's backbone ended the goal with no result")


async def _cancel(handle) -> None:
    """Cancels the goal `handle`; a cancel that fails is logged, and the goal's
    end still comes from its own task."""
    try:
        outcome = await handle.cancel_goal(GOAL_CANCEL_TIMEOUT_S)
    except Exception as e:
        log(f"lift step: cancel failed: {e!r}")
        return
    log(f"lift step: cancel {outcome.state.name.lower()}")


def held_step(driver: Driver, session: FrameSource, settings: Settings, clock: Clock):
    """The robot the base grip holds and the step its frame holds: (robot,
    step), (None, None) while the base grip holds no robot."""
    phase = driver.world.grips.base.phase
    if not isinstance(phase, Engaged):
        return None, None
    frame = fresh_frame(session, settings.stale_timeout_s, clock)
    sample = frame.hand(TURN_HAND) if frame is not None else None
    forward = sample.thumbstick.forward if sample is not None else 0.0
    return phase.robot, LiftStep.of(forward)


async def run_lift_steps(
    lift: LiftDriver,
    *,
    driver: Driver,
    session: FrameSource,
    settings: Settings,
    token: CancellationToken,
    clock: Clock = REAL_CLOCK,
    reading: Callable[..., tuple[str | None, LiftStep | None]] = held_step,
) -> None:
    """Step the lift at each tick of the command rate, as the module
    states."""
    async for _ in ticks(settings.tick_period_s, token, clock):
        robot, held = reading(driver, session, settings, clock)
        lift.tick(robot, held)
