"""The lift steps: while the base grip holds the chosen robot (a grip of
either hand, the deadman) and the right thumbstick's up or down holds that
stick (`devices.OneAxisStick`), the headset steps the robot's lift with
lift_motion's move_lift goals.

The goals go to the robot's producer of lift_motion, one at a time, as its
producer of lift_state's describe_lift gives the lift: on a lift with named
states, each to the next of them above or below the lift's measured position,
the newest lift_states of that producer, settling within `AT_NAMED_STATE_M`
of it; on a lift with none, each to the measured position plus the lift's
step_length for a step up or minus it for a step down, within its limits,
settling within half its travel, and none of less than `LEAST_TRAVEL_M`. On
release the headset cancels the running goal, and sends the next goal once
that one ended. When a goal completes and the step is still held, the next
goes from the new measured position. A goal that the lift's backbone refuses,
one that fails, one that another caller ends, one that reaches the last step
in its direction, and a press with no step left that way stop the held step:
nothing more goes until it is released, and the base row of the panel says
why until the next press. Each goal asks for the fastest move the lift's
limits allow, and settles within the time its travel takes at the lift's
max_velocity after its planned end, at most lift_motion's 60 s.

The headset holds the robot for the steps through the base grip: its squeeze
took the lease and stopped the moves in flight, and its release, the loss of
the lease and a change of robot release the step. The times of lift_states
count by their arrival on the instance's clock (`base.InstanceTimeline`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum, StrEnum

from xr_commander.base import InstanceTimeline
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

# How long a lift may send no lift_states the headset reads before its
# position sensing is silent (ns): lift_state's bound of silence, 0.5 s.
LIFT_SILENCE_NS = 500_000_000
# The duration a step asks for (s): lift_motion's 0, the fastest that
# describe_lift's max_velocity allows, as a full deflection of a thumbstick
# asks for the base's limit.
FASTEST_S = 0.0
# The longest settle_timeout_s that lift_motion's move_lift takes (s).
SETTLE_TIMEOUT_MAX_S = 60.0
# How near a named state a lift stands at it (m), control_core's
# drive_controls value: a step goes to a named state farther than this from
# the measured position, and settles within it. It is the ramp lag of the
# platform's simulated lift servo, 1 mm, plus the lift's travel at its
# 0.018 m/s in one 0.05 s period of lift_states, 0.9 mm, rounded up to the
# millimeter.
AT_NAMED_STATE_M = 0.002
# The least travel a step by the step length aims at (m): lift_motion's margin
# of 0.001 m, within which a measured position counts as at a limit. A shorter
# step sends no goal.
LEAST_TRAVEL_M = 0.001
# How long the headset waits for the result of a step (s): a move_lift runs
# its plan in at most 60 s and settles within at most 60 s after, as
# lift_motion bounds duration_s and settle_timeout_s.
STEP_RESULT_TIMEOUT_S = 120.0


class LiftStep(Enum):
    """A step of the lift, by the sign of its direction."""

    UP = 1
    DOWN = -1


def lift_step_of(forward: float) -> LiftStep | None:
    """The step the thumbstick's up and down asks for, past the rest band:
    up above 0, down below, none at rest."""
    if forward > 0.0:
        return LiftStep.UP
    if forward < 0.0:
        return LiftStep.DOWN
    return None


@dataclass(frozen=True)
class LiftLimits:
    """The limits of a lift's motion that its steps keep within, as
    describe_lift gives them: the lowest and the highest position of its
    joint (m) and its fastest velocity (m/s)."""

    lower: float
    upper: float
    max_velocity: float

    @classmethod
    def parse(cls, data) -> LiftLimits:
        """The limits of describe_lift's answer `data`; ValueError naming the
        values that are not a lift's."""
        lower, upper = data.lower_limit, data.upper_limit
        if not (math.isfinite(lower) and math.isfinite(upper) and upper > lower):
            raise ValueError(
                f"describe_lift gives a lower_limit of {lower!r} and an upper_limit "
                f"of {upper!r}: both are finite, the upper limit above the lower"
            )
        velocity = data.max_velocity
        if not (math.isfinite(velocity) and velocity > 0.0):
            raise ValueError(
                f"describe_lift gives a max_velocity of {velocity!r}: a finite "
                "velocity above 0"
            )
        return cls(lower, upper, velocity)


@dataclass(frozen=True)
class NamedStates:
    """A lift's steps go to its named states: their positions (m), from lowest
    to highest, each within the limits and at a position of its own."""

    positions: tuple[float, ...]


@dataclass(frozen=True)
class StepLength:
    """A lift of no named state steps by the length of its step (m), above 0."""

    length: float


StepTargets = NamedStates | StepLength


@dataclass(frozen=True)
class LiftDescription:
    """What the headset reads of a lift's describe_lift: the limits of its
    motion and where its steps go."""

    limits: LiftLimits
    targets: StepTargets

    @classmethod
    def parse(cls, data) -> LiftDescription:
        """The description of describe_lift's answer `data`: its limits
        (`LiftLimits.parse`), the positions of its named_states and its
        step_length, above 0 on every lift; ValueError naming the values that
        give no lift the headset steps."""
        limits = LiftLimits.parse(data)
        length = data.step_length
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError(
                f"describe_lift gives a step_length of {length!r}: a finite length "
                "above 0 (m)"
            )
        positions = tuple(state.joint_position for state in data.named_states)
        within = all(limits.lower <= position <= limits.upper for position in positions)
        ascending = all(low < high for low, high in zip(positions, positions[1:]))
        if not (within and ascending):
            raise ValueError(
                f"describe_lift gives the named states at {list(positions)!r}: each a "
                "finite position within lower_limit and upper_limit, from lowest to "
                "highest, at a position of its own"
            )
        targets = NamedStates(positions) if positions else StepLength(length)
        return cls(limits, targets)


# What the headset knows of the lift of the robot it steps.
@dataclass(frozen=True)
class NoLift:
    """The robot has no producer of lift_state or of lift_motion bound to the
    headset."""


@dataclass(frozen=True)
class ReadingDescription:
    """The headset has no answer of describe_lift yet."""


@dataclass(frozen=True)
class DescriptionUnreadable:
    """describe_lift failed, or gave no lift the headset steps: `why`."""

    why: str


@dataclass(frozen=True)
class NotReporting:
    """No lift_states that the headset reads has arrived for more than 0.5 s,
    or none has yet."""


@dataclass(frozen=True)
class Reporting:
    """What describe_lift gives of the lift and its measured position (m)."""

    description: LiftDescription
    measured: float


LiftView = (
    NoLift | ReadingDescription | DescriptionUnreadable | NotReporting | Reporting
)


@dataclass(frozen=True)
class StepGoal:
    """A move_lift goal of a step, by the fields of its request."""

    joint_position: float
    duration_s: float
    settle_tolerance_m: float
    settle_timeout_s: float


@dataclass(frozen=True)
class Send:
    """Send `goal` to the lift's backbone of the robot the headset steps."""

    goal: StepGoal


@dataclass(frozen=True)
class Cancel:
    """Cancel the goal that the lift's backbone accepted."""


LiftOrder = Send | Cancel


@dataclass(frozen=True)
class Completed:
    """The goal completed."""


@dataclass(frozen=True)
class EndedBy:
    """Another caller than the headset ended the goal, such as robot_stop's
    stop, for `reason`."""

    reason: str


@dataclass(frozen=True)
class StepFailed:
    """The goal failed, or ended with no result: `why`."""

    why: str


StepEnd = Completed | EndedBy | StepFailed


class LiftLineKind(StrEnum):
    """What the headset tells of its steps of the lift."""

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


@dataclass(frozen=True)
class LiftLine:
    """The line of the steps: its kind, the target of the goal in flight (m)
    for `RAISING` and `LOWERING`, and why for `REFUSED`, `FAILED`, `ENDED`
    and `DESCRIPTION_UNREADABLE`. `AT_TOP` and `AT_BOTTOM`: no step is left
    that way, at the highest or the lowest named state, or on a lift with
    none, at the limit."""

    kind: LiftLineKind
    target: float | None = None
    why: str | None = None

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


@dataclass(frozen=True)
class Aim:
    """What a goal of the headset aims for: the step it is for, its target
    (m), how near the target it settles (m), and whether that target is the
    last step in the step's direction."""

    step: LiftStep
    target: float
    tolerance: float
    at_limit: bool

    @property
    def line(self) -> LiftLine:
        up = self.step is LiftStep.UP
        kind = LiftLineKind.RAISING if up else LiftLineKind.LOWERING
        return LiftLine(kind, target=self.target)


# The headset's goal on the lift's backbone, one at a time.
@dataclass(frozen=True)
class NoGoal:
    """No goal of the headset is sent or runs."""


@dataclass(frozen=True)
class Sent:
    """Sent for `aim`, its answer not come."""

    aim: Aim


@dataclass(frozen=True)
class Running:
    """Accepted: it runs."""

    aim: Aim


@dataclass(frozen=True)
class Withdrawn:
    """Sent for a step that the controls released: once accepted, the headset
    cancels it."""

    aim: Aim


@dataclass(frozen=True)
class Ending:
    """Cancelled by the headset, its end not come."""


Goal = NoGoal | Sent | Running | Withdrawn | Ending


@dataclass(frozen=True)
class Stopped:
    """The last step that stopped: the step, its line, and whether it is
    still held since it stopped, which holds back the next goal."""

    step: LiftStep
    line: LiftLine
    held: bool


@dataclass(frozen=True)
class LiftSteps:
    """The headset's steps of the lift, as the module states, as a value each
    event replaces."""

    goal: Goal = NoGoal()
    # The step held at the last reading.
    held: LiftStep | None = None
    stopped: Stopped | None = None

    def step(
        self, held: LiftStep | None, view: LiftView
    ) -> tuple[LiftSteps, LiftOrder | None]:
        """A reading of the controls that hold the step `held`, none while the
        thumbstick's up and down rest or the base grip does not hold the
        robot, with the robot's lift as `view` gives it: the steps after it
        and the order for the lift's backbone, if any. A goal sent for a step
        the reading does not hold is withdrawn, and a running one is cancelled.
        With no goal of the headset in flight and a step held that has not
        stopped since its press, a goal goes to the next named state in the
        step's direction, or the measured position plus or minus the step
        length within the lift's limits, while the lift reports; with no step
        left that way, the step stops."""
        pressed = held is not None and held != self.held
        stopped = self.stopped
        if stopped is not None:
            still = replace(stopped, held=stopped.held and held is stopped.step)
            stopped = None if pressed else still
        steps = replace(self, held=held, stopped=stopped)
        match steps.goal:
            case Sent(aim=aim) if held is not aim.step:
                return replace(steps, goal=Withdrawn(aim)), None
            case Running(aim=aim) if held is not aim.step:
                return replace(steps, goal=Ending()), Cancel()
            case NoGoal():
                return steps._send(view)
            case _:
                return steps, None

    def answered(self, refusal: str | None) -> tuple[LiftSteps, LiftOrder | None]:
        """The answer of the lift's backbone to the goal the headset sent:
        accepted with `refusal` None, else refused for `refusal`. A refusal
        stops the step; a withdrawn goal that was accepted is cancelled."""
        match self.goal, refusal:
            case Sent(aim=aim), None:
                return replace(self, goal=Running(aim)), None
            case Withdrawn(), None:
                return replace(self, goal=Ending()), Cancel()
            case Sent(aim=aim) | Withdrawn(aim=aim), str(why):
                line = LiftLine(LiftLineKind.REFUSED, why=why)
                return replace(self, goal=NoGoal())._stop(aim.step, line), None
            case goal, _:
                log(f"an answer of a lift step came to no sent goal ({goal})")
                return self, None

    def ended(self, end: StepEnd) -> LiftSteps:
        """The end of the goal that the lift's backbone accepted. A goal that
        reached the last step in its direction, one that another caller ended
        and one that failed stop the step; once the headset's cancel ended its
        goal, the next goal may go."""
        match self.goal, end:
            case Running(aim=aim), Completed() if aim.at_limit:
                return replace(self, goal=NoGoal())._stop(aim.step, _at_end(aim.step))
            case Running(), Completed():
                return replace(self, goal=NoGoal())
            case Running(aim=aim), EndedBy(reason=reason):
                line = LiftLine(LiftLineKind.ENDED, why=reason)
                return replace(self, goal=NoGoal())._stop(aim.step, line)
            case Running(aim=aim), StepFailed(why=why):
                line = LiftLine(LiftLineKind.FAILED, why=why)
                return replace(self, goal=NoGoal())._stop(aim.step, line)
            case Ending(), _:
                return replace(self, goal=NoGoal())
            case goal, _:
                log(f"the end of a lift step came to no accepted goal ({goal})")
                return self

    def another_robot(self) -> LiftSteps:
        """The headset steps another robot from now on: the line of the last
        step that stopped goes with the robot it was of."""
        return replace(self, stopped=None)

    def line(self, view: LiftView) -> LiftLine | None:
        """What the headset tells of its steps, with the lift as `view` gives
        it: the goal in flight; else the last step that stopped, until the
        next press; else, while a step is held, why no goal goes; None
        otherwise."""
        match self.goal:
            case Sent(aim=aim) | Running(aim=aim):
                return aim.line
            case Withdrawn() | Ending():
                return LiftLine(LiftLineKind.STOPPING)
        if self.stopped is not None:
            return self.stopped.line
        if self.held is None:
            return None
        match view:
            case NoLift():
                return LiftLine(LiftLineKind.NO_LIFT)
            case ReadingDescription():
                return LiftLine(LiftLineKind.READING_DESCRIPTION)
            case DescriptionUnreadable(why=why):
                return LiftLine(LiftLineKind.DESCRIPTION_UNREADABLE, why=why)
            case NotReporting():
                return LiftLine(LiftLineKind.NOT_REPORTING)
            case Reporting():
                return None

    def _send(self, view: LiftView) -> tuple[LiftSteps, LiftOrder | None]:
        """A goal for the step held, while one may go and the lift reports; a
        stop where no step is left in its direction."""
        step = self.held
        if step is None or (self.stopped is not None and self.stopped.held):
            return self, None
        if not isinstance(view, Reporting):
            return self, None
        aim = _aim(step, view.description, view.measured)
        if aim is None:
            return self._stop(step, _at_end(step)), None
        travel = abs(aim.target - view.measured)
        max_velocity = view.description.limits.max_velocity
        goal = StepGoal(
            joint_position=aim.target,
            duration_s=FASTEST_S,
            settle_tolerance_m=aim.tolerance,
            settle_timeout_s=min(travel / max_velocity, SETTLE_TIMEOUT_MAX_S),
        )
        return replace(self, goal=Sent(aim)), Send(goal)

    def _stop(self, step: LiftStep, line: LiftLine) -> LiftSteps:
        return replace(self, stopped=Stopped(step, line, held=self.held is step))


def _at_end(step: LiftStep) -> LiftLine:
    """The line of a step with no step left in its direction."""
    return LiftLine(
        LiftLineKind.AT_TOP if step is LiftStep.UP else LiftLineKind.AT_BOTTOM
    )


def _aim(step: LiftStep, description: LiftDescription, measured: float) -> Aim | None:
    """The aim of a step from `measured` on the lift `description` gives: the
    nearest named state farther than `AT_NAMED_STATE_M` in the step's
    direction, or the step length on within the lift's limits, at least
    `LEAST_TRAVEL_M` away; None where no step is left that way."""
    match description.targets:
        case NamedStates(positions=positions):
            up = step is LiftStep.UP
            ahead = [
                position
                for position in (positions if up else reversed(positions))
                if (position - measured if up else measured - position)
                > AT_NAMED_STATE_M
            ]
            if not ahead:
                return None
            last = positions[-1] if up else positions[0]
            return Aim(step, ahead[0], AT_NAMED_STATE_M, at_limit=ahead[0] == last)
        case StepLength(length=length):
            limits = description.limits
            wanted = measured + step.value * length
            target = min(max(wanted, limits.lower), limits.upper)
            travel = abs(target - measured)
            if travel < LEAST_TRAVEL_M:
                return None
            limit = limits.upper if step is LiftStep.UP else limits.lower
            return Aim(step, target, travel / 2.0, at_limit=target == limit)


@dataclass(frozen=True)
class LiftReport:
    """A lift's newest lift_states as the headset keeps it: the measured
    position of its joint (m) and when it arrived on the elapsed instance
    clock (ns)."""

    position: float
    arrived_ns: int


class LiftReports:
    """Each lift's newest lift_states, by the (core node, instance id) of the
    producer that sent it, and the answers of each producer's describe_lift.
    Every call runs on the loop."""

    def __init__(self, timeline: InstanceTimeline | None = None) -> None:
        self._timeline = timeline if timeline is not None else InstanceTimeline()
        self._newest: dict[tuple[str, str], LiftReport] = {}
        # Each producer's describe_lift: what it gives, or why it cannot be
        # read; a producer asked and not answered is absent.
        self._descriptions: dict[tuple[str, str], LiftDescription | str] = {}

    def record(self, producer, message) -> None:
        """`message`, a lift_states of `producer`, as it arrives now. One whose
        joint_position is not finite is dropped: ValueError naming it."""
        position = message.joint_position
        if not math.isfinite(position):
            raise ValueError(
                f"a lift_states gives a joint_position of {position!r}: a finite "
                "position (m)"
            )
        self._newest[producer_key(producer)] = LiftReport(
            position, self._timeline.elapsed_ns()
        )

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

    def view(self, state, motion) -> LiftView:
        """The lift of the robot whose producer of lift_state is `state` and
        whose producer of lift_motion is `motion`, None where it has none."""
        if state is None or motion is None:
            return NoLift()
        key = producer_key(state)
        description = self._descriptions.get(key)
        if description is None:
            return ReadingDescription()
        if isinstance(description, str):
            return DescriptionUnreadable(description)
        report = self._newest.get(key)
        if report is None:
            return NotReporting()
        if self._timeline.elapsed_ns() - report.arrived_ns > LIFT_SILENCE_NS:
            return NotReporting()
        return Reporting(description, report.position)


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
    is the next event."""

    def __init__(
        self,
        node_runner,
        *,
        robots: PairedRobots,
        reports: LiftReports,
        modules: LiftModules,
    ) -> None:
        self._node_runner = node_runner
        self._robots = robots
        self._reports = reports
        self._modules = modules
        self._steps = LiftSteps()
        # The goal the lift's backbone accepted, until it ends.
        self._handle = None
        # The robot whose lift the steps are of: the one the base grip holds,
        # else the chosen one; None before the first.
        self._robot: str | None = None
        # The producers of lift_state whose describe_lift is asked now.
        self._asking: set[tuple[str, str]] = set()

    def tick(self, robot: str | None, held: LiftStep | None) -> None:
        """One reading: `held` on `robot`, the robot the base grip holds, None
        while it holds none. The steps are of that robot's lift, else of the
        chosen robot's, so the panel's base row tells of the robot it shows."""
        stepped = robot if robot is not None else self._robots.chosen()
        if stepped is not None and stepped != self._robot:
            self._robot = stepped
            self._steps = self._steps.another_robot()
        state, motion = self._producers(self._robot)
        pressed = held is not None and held != self._steps.held
        if pressed and state is not None:
            self._reports.ask_again(state)
        self._ask_description(state)
        self._steps, order = self._steps.step(held, self._reports.view(state, motion))
        self._run(order, motion)

    def line(self) -> LiftLine | None:
        """What the panel's base row says of the steps now."""
        state, motion = self._producers(self._robot)
        return self._steps.line(self._reports.view(state, motion))

    def _producers(self, robot: str | None):
        """`robot`'s producers of lift_state and of lift_motion, None where it
        has none."""
        return (
            self._robots.producer_of(self._modules.lift_states, robot),
            self._robots.producer_of(self._modules.move_lift, robot),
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
            description = LiftDescription.parse(outcome.response.data)
        except ValueError as e:
            self._reports.description_read(state, str(e))
            return
        self._reports.description_read(state, description)

    def _run(self, order: LiftOrder | None, motion) -> None:
        match order:
            case Send(goal=goal):
                assert motion is not None, "a goal goes to a lift that reports"
                spawn(self._send(motion, goal))
            case Cancel():
                assert self._handle is not None, "a cancel goes to an accepted goal"
                spawn(_cancel(self._handle))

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
        self._steps = self._steps.ended(end)

    def _answered(self, refusal: str | None) -> None:
        self._steps, order = self._steps.answered(refusal)
        self._run(order, None)


async def _end_of(handle) -> StepEnd:
    """How the accepted goal `handle` ended."""
    try:
        result = await handle.get_result(STEP_RESULT_TIMEOUT_S)
    except Exception as e:
        return StepFailed(f"the goal's result did not come: {e!r}")
    match result.status.name:
        case "COMPLETED":
            return Completed()
        case "CANCELLED":
            return EndedBy(result.cancel_reason or "cancelled")
        case "FAILED":
            return StepFailed(cause(result.failure.message))
        case _:
            return StepFailed("the lift's backbone ended the goal with no result")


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
    return phase.robot, lift_step_of(forward)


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
