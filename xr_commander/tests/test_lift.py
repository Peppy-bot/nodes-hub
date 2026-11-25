"""The lift steps: the goals a held step sends, to named states or by a step
length, its release, its refusals and its ends, the lift's reports and
describe_lift as the headset reads them, and the
shell that runs the goals on the lift's backbone, on fakes and on the
generated mocks of a backbone. Every time is the test's: the instance's clock
is a value the test sets, and each task the shell spawns runs to its next
wait before the test reads."""

import asyncio
import math
from types import SimpleNamespace

import pytest
from peppygen.consumed_actions.lift_motion import move_lift
from peppygen.consumed_services.lift_state import describe_lift
from peppygen.consumed_topics.lift_state import lift_states

from tests.helpers import CALL_S, boot, eventually, robots_of
from xr_commander.base import InstanceTimeline
from xr_commander.lift import (
    Cancel,
    Completed,
    EndedBy,
    DescriptionUnreadable,
    LiftDescription,
    LiftDriver,
    LiftLimits,
    LiftLine,
    LiftLineKind,
    LiftModules,
    LiftReports,
    LiftStep,
    LiftSteps,
    NamedStates,
    NoLift,
    NotReporting,
    ReadingDescription,
    Reporting,
    Send,
    StepFailed,
    StepGoal,
    StepLength,
    lift_step_of,
)

# A lift of 0.375 m stroke at 0.0625 m/s, of no named state, stepped 0.125 m
# at a time: each a sum of powers of 2, so every target below is exact.
STEP_M = 0.125
LIMITS = LiftLimits(lower=0.0, upper=0.375, max_velocity=0.0625)
BY_LENGTH = LiftDescription(LIMITS, StepLength(STEP_M))
# The named states of the same lift: its two limits and a state between them.
NAMED = (0.0, 0.1875, 0.375)
BY_STATES = LiftDescription(LIMITS, NamedStates(NAMED))
MS = 1_000_000


def at(measured: float) -> Reporting:
    """The lift of no named state, measured at `measured`."""
    return Reporting(BY_LENGTH, measured)


def named_at(measured: float) -> Reporting:
    """The lift of `NAMED`, measured at `measured`."""
    return Reporting(BY_STATES, measured)


def sent_to(order) -> float:
    """The target of the goal `order` sends."""
    assert isinstance(order, Send), order
    return order.goal.joint_position


def test_a_held_step_sends_a_goal_a_step_on_and_the_next_once_it_completes():
    steps, order = LiftSteps().step(None, at(0.125))
    assert order is None, "nothing while nothing is held"
    steps, order = steps.step(LiftStep.UP, at(0.125))
    assert order == Send(
        StepGoal(
            joint_position=0.25,
            duration_s=0.0,
            settle_tolerance_m=0.0625,
            settle_timeout_s=2.0,
        )
    )
    steps, order = steps.step(LiftStep.UP, at(0.15))
    assert order is None, "one goal at a time"
    steps, order = steps.answered(None)
    assert order is None
    assert steps.line(at(0.2)) == LiftLine(LiftLineKind.RAISING, target=0.25)
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.UP, at(0.1875))
    assert sent_to(order) == 0.3125, "the next from the new measured position"


def test_releasing_a_step_cancels_its_running_goal_and_the_next_waits_for_its_end():
    steps, order = LiftSteps().step(LiftStep.DOWN, at(0.375))
    assert sent_to(order) == 0.25
    steps, _ = steps.answered(None)
    assert steps.line(at(0.3)) == LiftLine(LiftLineKind.LOWERING, target=0.25)
    steps, order = steps.step(None, at(0.3125))
    assert order == Cancel()
    assert steps.line(at(0.3125)) == LiftLine(LiftLineKind.STOPPING)
    steps, order = steps.step(LiftStep.DOWN, at(0.3125))
    assert order is None, "no goal until the cancelled one ends"
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.DOWN, at(0.3125))
    assert sent_to(order) == 0.1875


def test_a_goal_released_before_its_answer_is_cancelled_once_accepted():
    steps, _ = LiftSteps().step(LiftStep.UP, at(0.0))
    steps, order = steps.step(None, at(0.0))
    assert order is None
    steps, order = steps.answered(None)
    assert order == Cancel()
    steps = steps.ended(EndedBy("cancelled by its caller"))
    assert steps.line(at(0.0)) is None, "the headset's own cancel says nothing"


def test_a_refused_step_says_why_and_sends_nothing_more_until_released():
    why = "a leader of drive_link drives the base"
    steps, _ = LiftSteps().step(LiftStep.UP, at(0.125))
    steps, order = steps.answered(why)
    assert order is None
    refused = LiftLine(LiftLineKind.REFUSED, why=why)
    assert steps.line(at(0.125)) == refused
    assert refused.text == f"lift step refused: {why}"
    steps, order = steps.step(LiftStep.UP, at(0.125))
    assert order is None
    steps, order = steps.step(None, at(0.125))
    assert order is None
    assert steps.line(at(0.125)) == refused, "the line stands until the next press"
    steps, order = steps.step(LiftStep.UP, at(0.125))
    assert sent_to(order) == 0.25


def test_a_refusal_after_the_release_still_says_why():
    steps, _ = LiftSteps().step(LiftStep.DOWN, at(0.25))
    steps, _ = steps.step(None, at(0.25))
    steps, order = steps.answered("the base moves")
    assert order is None
    assert steps.line(at(0.25)).kind is LiftLineKind.REFUSED
    steps, order = steps.step(LiftStep.DOWN, at(0.25))
    assert sent_to(order) == 0.125, "a released step goes again at its next press"


def test_a_failed_goal_and_one_another_caller_ends_stop_the_held_step():
    steps, _ = LiftSteps().step(LiftStep.UP, at(0.125))
    steps, _ = steps.answered(None)
    steps = steps.ended(StepFailed("still 0.08 m from the target"))
    steps, order = steps.step(LiftStep.UP, at(0.15))
    assert order is None
    assert steps.line(at(0.15)).text == "lift step failed: still 0.08 m from the target"
    steps, _ = steps.step(None, at(0.15))
    steps, order = steps.step(LiftStep.UP, at(0.15))
    assert isinstance(order, Send)
    steps, _ = steps.answered(None)
    steps = steps.ended(EndedBy("stopped by the headset"))
    steps, order = steps.step(LiftStep.UP, at(0.2))
    assert order is None
    assert steps.line(at(0.2)) == LiftLine(
        LiftLineKind.ENDED, why="stopped by the headset"
    )


def test_a_step_is_clamped_at_the_limits_and_one_that_reaches_a_limit_stops_there():
    steps, order = LiftSteps().step(LiftStep.UP, at(0.3125))
    assert sent_to(order) == 0.375
    steps, _ = steps.answered(None)
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.UP, at(0.374))
    assert order is None
    assert steps.line(at(0.374)) == LiftLine(LiftLineKind.AT_TOP)
    steps, _ = steps.step(None, at(0.374))
    steps, order = steps.step(LiftStep.DOWN, at(0.0625))
    assert sent_to(order) == 0.0
    steps, _ = steps.answered(None)
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.DOWN, at(0.001))
    assert order is None
    assert steps.line(at(0.001)) == LiftLine(LiftLineKind.AT_BOTTOM)
    steps, _ = steps.step(None, at(0.001))
    steps, order = steps.step(LiftStep.UP, at(-0.25))
    assert sent_to(order) == 0.0, "a position below the limits steps to the lower"


@pytest.mark.parametrize(
    "view, line",
    [
        (NoLift(), LiftLine(LiftLineKind.NO_LIFT)),
        (ReadingDescription(), LiftLine(LiftLineKind.READING_DESCRIPTION)),
        (
            DescriptionUnreadable("no answer"),
            LiftLine(LiftLineKind.DESCRIPTION_UNREADABLE, why="no answer"),
        ),
        (NotReporting(), LiftLine(LiftLineKind.NOT_REPORTING)),
    ],
)
def test_a_held_step_says_why_no_goal_goes_while_the_lift_is_not_ready(view, line):
    steps = LiftSteps()
    assert steps.line(view) is None, "nothing held"
    steps, order = steps.step(LiftStep.UP, view)
    assert order is None
    assert steps.line(view) == line
    steps, order = steps.step(LiftStep.UP, at(0.0))
    assert sent_to(order) == 0.125, "a step held until the lift reports goes then"


def test_another_robot_drops_the_line_of_the_last_stop():
    steps, _ = LiftSteps().step(LiftStep.UP, at(0.125))
    steps, _ = steps.answered("out of range")
    steps, _ = steps.step(None, at(0.125))
    assert steps.another_robot().line(at(0.125)) is None


def test_the_settle_timeout_is_the_travel_at_the_fastest_and_at_most_a_minute():
    slow = LiftDescription(LiftLimits(0.0, 0.375, 0.001), StepLength(STEP_M))
    _, order = LiftSteps().step(LiftStep.UP, Reporting(slow, 0.0))
    assert order.goal.settle_timeout_s == 60.0


def test_a_held_step_goes_from_named_state_to_named_state_and_stops_at_the_last():
    steps, order = LiftSteps().step(LiftStep.UP, named_at(0.0))
    assert order == Send(
        StepGoal(
            joint_position=0.1875,
            duration_s=0.0,
            settle_tolerance_m=0.002,
            settle_timeout_s=3.0,
        )
    )
    steps, _ = steps.answered(None)
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.UP, named_at(0.1865))
    assert sent_to(order) == 0.375, "within 2 mm of a state, the next state"
    steps, _ = steps.answered(None)
    steps = steps.ended(Completed())
    steps, order = steps.step(LiftStep.UP, named_at(0.375))
    assert order is None
    assert steps.line(named_at(0.375)) == LiftLine(LiftLineKind.AT_TOP)
    assert steps.line(named_at(0.375)).text == "the lift stands at its highest step"
    steps, _ = steps.step(None, named_at(0.375))
    steps, order = steps.step(LiftStep.DOWN, named_at(0.30))
    assert sent_to(order) == 0.1875


def test_a_press_with_no_named_state_left_in_its_direction_stops_at_once():
    steps, order = LiftSteps().step(LiftStep.UP, named_at(0.374))
    assert order is None
    assert steps.line(named_at(0.374)) == LiftLine(LiftLineKind.AT_TOP)
    steps, order = steps.step(LiftStep.UP, named_at(0.374))
    assert order is None
    steps, _ = steps.step(None, named_at(0.374))
    assert steps.line(named_at(0.374)) == LiftLine(LiftLineKind.AT_TOP)
    steps, order = steps.step(LiftStep.DOWN, named_at(0.0015))
    assert order is None
    assert steps.line(named_at(0.0015)) == LiftLine(LiftLineKind.AT_BOTTOM)
    steps, _ = steps.step(None, named_at(0.0015))
    steps, order = steps.step(LiftStep.DOWN, named_at(0.1890))
    assert sent_to(order) == 0.0, "1.5 mm above a state, past it"


def test_a_step_by_the_length_settles_within_half_its_travel_and_none_goes_under_1_mm():
    steps, order = LiftSteps().step(LiftStep.UP, at(0.3125))
    goal = order.goal
    assert (goal.joint_position, goal.settle_tolerance_m, goal.settle_timeout_s) == (
        0.375,
        0.03125,
        1.0,
    )
    steps, _ = steps.answered(None)
    steps = steps.ended(Completed())
    steps, _ = steps.step(None, at(0.375))
    for measured in (0.375, 0.3745):
        steps, order = steps.step(LiftStep.UP, at(measured))
        assert order is None, measured
        assert steps.line(at(measured)) == LiftLine(LiftLineKind.AT_TOP), measured
        steps, _ = steps.step(None, at(measured))


def test_the_thumbsticks_up_and_down_ask_for_a_step_by_its_sign():
    assert lift_step_of(0.3) is LiftStep.UP
    assert lift_step_of(-1.0) is LiftStep.DOWN
    assert lift_step_of(0.0) is None
    assert lift_step_of(-0.0) is None


def describe(lower=0.0, upper=0.375, velocity=0.0625, named=(), step_length=STEP_M):
    """An answer of describe_lift with the limits, named states and step
    length given."""
    return SimpleNamespace(
        lower_limit=lower,
        upper_limit=upper,
        max_velocity=velocity,
        named_states=[
            SimpleNamespace(name=f"S{index}", joint_position=position)
            for index, position in enumerate(named)
        ],
        step_length=step_length,
    )


def test_limits_that_are_not_a_lifts_are_refused():
    def data(lower, upper, velocity):
        return describe(lower, upper, velocity)

    assert LiftLimits.parse(data(0.0, 0.375, 0.0625)) == LIMITS
    with pytest.raises(ValueError, match="upper limit above the lower"):
        LiftLimits.parse(data(0.375, 0.0, 0.0625))
    with pytest.raises(ValueError, match="upper limit above the lower"):
        LiftLimits.parse(data(math.nan, 0.375, 0.0625))
    with pytest.raises(ValueError, match="max_velocity of 0.0"):
        LiftLimits.parse(data(0.0, 0.375, 0.0))


def test_a_description_of_no_step_or_of_named_states_out_of_order_is_refused():
    assert LiftDescription.parse(describe()) == BY_LENGTH
    assert LiftDescription.parse(describe(named=NAMED)) == BY_STATES
    for length in (0.0, -0.1, math.nan):
        with pytest.raises(ValueError, match="step_length of"):
            LiftDescription.parse(describe(step_length=length))
    for named in ((0.0, 0.4), (-0.1, 0.2), (0.2, 0.1), (0.1, 0.1), (math.nan,)):
        with pytest.raises(ValueError, match="named states at"):
            LiftDescription.parse(describe(named=named))


STATE = SimpleNamespace(core_node="cn-a", instance_id="backbone_inst")
MOTION = SimpleNamespace(core_node="cn-a", instance_id="backbone_inst")


def reports_at(clock: dict) -> LiftReports:
    return LiftReports(InstanceTimeline(lambda: clock["now_ns"]))


def test_the_newest_lift_states_gives_the_measured_position_for_half_a_second():
    clock = {"now_ns": 10 * MS}
    reports = reports_at(clock)
    assert reports.view(None, MOTION) == NoLift()
    assert reports.view(STATE, None) == NoLift()
    assert reports.view(STATE, MOTION) == ReadingDescription()
    reports.description_read(STATE, BY_LENGTH)
    assert reports.view(STATE, MOTION) == NotReporting()
    reports.record(STATE, SimpleNamespace(joint_position=0.25))
    clock["now_ns"] += 500 * MS
    assert reports.view(STATE, MOTION) == at(0.25)
    clock["now_ns"] += 1
    assert reports.view(STATE, MOTION) == NotReporting()
    with pytest.raises(ValueError, match="joint_position of nan"):
        reports.record(STATE, SimpleNamespace(joint_position=math.nan))


def test_a_description_that_cannot_be_read_is_asked_again_and_one_read_is_kept():
    reports = reports_at({"now_ns": 0})
    assert not reports.answered(STATE)
    reports.description_read(STATE, "no answer")
    assert reports.answered(STATE)
    assert reports.view(STATE, MOTION) == DescriptionUnreadable("no answer")
    reports.ask_again(STATE)
    assert not reports.answered(STATE)
    reports.description_read(STATE, BY_LENGTH)
    reports.ask_again(STATE)
    assert reports.answered(STATE)


class FakeRobots:
    """The one robot `alpha`, whose lift is `STATE` and `MOTION`, and no
    robot chosen."""

    def __init__(self, modules: LiftModules) -> None:
        self._modules = modules

    def chosen(self):
        return None

    def producer_of(self, module, robot):
        if robot != "alpha":
            return None
        return STATE if module is self._modules.lift_states else MOTION


class FakeGoal:
    """A goal the lift's backbone accepted: its result is the test's to give,
    and each cancel is counted."""

    def __init__(self) -> None:
        self.accepted = True
        self.refusal = None
        self.result = asyncio.get_running_loop().create_future()
        self.cancels = 0

    async def get_result(self, _timeout_s):
        return await self.result

    async def cancel_goal(self, _timeout_s):
        self.cancels += 1
        return SimpleNamespace(state=SimpleNamespace(name="SIGNALLED"))


class FakeLift:
    """The generated modules of the lift's slots: describe_lift answers with
    `limits`, of no named state and stepped STEP_M, and each goal is the
    test's to accept or refuse."""

    TARGET_ACTION_NAME = "move_lift"

    class Failure(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.message = message

    def __init__(self, limits=LIMITS) -> None:
        self.limits = limits
        self.requests = []
        self.answers: asyncio.Queue = asyncio.Queue()

    async def poll(self, _runner, _target, _timeout_s):
        if isinstance(self.limits, str):
            raise FakeLift.Failure(self.limits)
        return SimpleNamespace(
            data=describe(
                self.limits.lower, self.limits.upper, self.limits.max_velocity
            )
        )

    @staticmethod
    def GoalRequest(**fields):
        return SimpleNamespace(**fields)

    @property
    def ActionHandle(self):
        lift = self

        class Handle:
            @staticmethod
            async def fire_goal(_runner, _target, request, _timeout_s):
                lift.requests.append(request)
                return await lift.answers.get()

        return Handle


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def lift_driver(lift: FakeLift, clock: dict) -> tuple[LiftDriver, LiftReports]:
    reports = reports_at(clock)
    modules = LiftModules(lift_states=object(), describe_lift=lift, move_lift=lift)
    driver = LiftDriver(
        None,
        robots=FakeRobots(modules),
        reports=reports,
        modules=modules,
    )
    return driver, reports


async def test_the_shell_sends_a_step_cancels_it_at_release_and_then_the_next():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports = lift_driver(lift, clock)
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.NOT_REPORTING)
    reports.record(STATE, SimpleNamespace(joint_position=0.125))
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert [request.joint_position for request in lift.requests] == [0.25]
    goal = FakeGoal()
    await lift.answers.put(goal)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.RAISING, target=0.25)
    driver.tick(None, None)
    await settle()
    assert goal.cancels == 1
    assert driver.line() == LiftLine(LiftLineKind.STOPPING)
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert len(lift.requests) == 1, "no goal until the cancelled one ends"
    goal.result.set_result(
        SimpleNamespace(
            status=SimpleNamespace(name="CANCELLED"), cancel_reason="by caller"
        )
    )
    await settle()
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert [request.joint_position for request in lift.requests] == [0.25, 0.25]


async def test_the_shell_shows_a_refusal_and_why_the_description_cannot_be_read():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports = lift_driver(lift, clock)
    reports.record(STATE, SimpleNamespace(joint_position=0.125))
    driver.tick("alpha", LiftStep.DOWN)
    await settle()
    driver.tick("alpha", LiftStep.DOWN)
    await settle()
    refused = SimpleNamespace(
        accepted=False,
        refusal=SimpleNamespace(message="the base moves; let it rest, then step again"),
    )
    await lift.answers.put(refused)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.REFUSED, why="the base moves")

    unread = FakeLift(limits="describe_lift is not served")
    driver, _ = lift_driver(unread, clock)
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(
        LiftLineKind.DESCRIPTION_UNREADABLE, why="describe_lift is not served"
    )


async def test_a_robot_with_no_lift_says_so_while_a_step_is_held():
    driver, _ = lift_driver(FakeLift(), {"now_ns": 0})
    driver.tick("bravo", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.NO_LIFT)
    assert driver.line().text == "this robot has no lift"


# The robot of a wire rig, outside any copy: its backbone's instance id.
ROBOT = "backbone_inst"


def boot_lift():
    """A stack whose one robot, outside any copy, pairs a base and gives its
    lift: the same instance id names the pair and the producers."""
    return boot(
        base_members={ROBOT: None},
        lift_state_instance_ids=[ROBOT],
        lift_motion_instance_ids=[ROBOT],
    )


def wire_driver(h, clock: dict) -> tuple[LiftDriver, LiftReports]:
    """The lift steps over the harness's runner, robots and generated
    modules, on an instance clock at `clock`."""
    reports = reports_at(clock)
    driver = LiftDriver(
        h.node_runner,
        robots=robots_of(h),
        reports=reports,
        modules=LiftModules(
            lift_states=lift_states, describe_lift=describe_lift, move_lift=move_lift
        ),
    )
    return driver, reports


async def backbone_describes_its_lift(h) -> None:
    """The mock backbone's answer to the next describe_lift: the test's lift."""
    mock = h.mocks.deps.lift_state[0].describe_lift
    responder = await mock.next_request(CALL_S)
    await responder.respond(
        describe_lift.ResponseData(
            lift_name="lift",
            joint_name="lift_joint",
            lower_limit=LIMITS.lower,
            upper_limit=LIMITS.upper,
            max_velocity=LIMITS.max_velocity,
            max_effort=1000.0,
            named_states=[],
            step_length=STEP_M,
        )
    )


async def stepping(h, clock: dict) -> tuple[LiftDriver, object]:
    """The steps of the rig's lift, measured at 0.125 m, its describe_lift
    read, and the first goal of a step up held: the steps and the pending
    goal."""
    driver, reports = wire_driver(h, clock)
    state = robots_of(h).producer_of(lift_states, ROBOT)
    reports.record(state, SimpleNamespace(joint_position=0.125))
    driver.tick(ROBOT, LiftStep.UP)
    await backbone_describes_its_lift(h)
    await eventually(lambda: reports.answered(state), "describe_lift is read")
    driver.tick(ROBOT, LiftStep.UP)
    pending = await h.mocks.deps.lift_motion[0].move_lift.next_goal(CALL_S)
    return driver, pending


async def test_a_step_reaches_the_backbone_a_step_on_and_its_release_cancels_it():
    async with boot_lift() as h:
        driver, pending = await stepping(h, {"now_ns": 0})
        assert pending.request.joint_position == 0.25
        assert pending.request.duration_s == 0.0
        assert pending.request.settle_tolerance_m == 0.0625
        assert pending.request.settle_timeout_s == 2.0
        active = await pending.accept()
        await eventually(
            lambda: driver.line() == LiftLine(LiftLineKind.RAISING, target=0.25)
        )
        driver.tick(None, None)
        await asyncio.wait_for(active.cancel_signal(), CALL_S)
        assert driver.line() == LiftLine(LiftLineKind.STOPPING)
        await active.complete_cancelled(
            "cancelled by its caller",
            move_lift.ResultResponseData(final_joint_position=0.2, action_time=0.5),
        )
        await eventually(lambda: driver.line() is None, "the steps end at rest")


async def test_a_step_the_backbone_refuses_says_why_on_the_base_row():
    async with boot_lift() as h:
        driver, pending = await stepping(h, {"now_ns": 0})
        await pending.refuse(
            move_lift.FailureKind.LEADER_STREAMING,
            "a leader of drive_link streams to the base; let the base rest, then step "
            "again",
        )
        refused = LiftLine(
            LiftLineKind.REFUSED, why="a leader of drive_link streams to the base"
        )
        await eventually(lambda: driver.line() == refused)
