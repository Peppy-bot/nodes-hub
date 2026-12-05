"""The lift steps as the headset runs control_core's (`drive_controls_py`):
the line of each of its lines on the panel, the lift's reports and
describe_lift as the headset reads them, the wait out of drive_link's window
of the headset's own base stream, a change of robot, the warnings of the
steps, and the shell that runs the goals on the lift's backbone, on fakes and
on the generated mocks of a backbone. The rule of the steps is control_core's,
and its tests are there. Every time is the test's: the instance's clock is a
value the test sets, and each task the shell spawns runs to its next wait
before the test reads."""

import asyncio
import math
from types import SimpleNamespace

import pytest
from drive_controls_py import (
    DescriptionRead,
    LiftDescription,
    LiftLimits,
    LiftReport,
    LiftStep,
    LiftSteps,
    LiftView,
    StepEnd,
)
from peppygen.consumed_actions.lift_motion import move_lift
from peppygen.consumed_services.lift_state import describe_lift
from peppygen.consumed_topics.lift_state import lift_states

from tests.helpers import CALL_S, SETTINGS, boot, eventually, robots_of
from xr_commander.base import InstanceTimeline, OwnStreamWindow
from xr_commander.lift import (
    LiftDriver,
    LiftLine,
    LiftLineKind,
    LiftModules,
    LiftReports,
    description_of,
)

MS = 1_000_000
# A lift of 0.375 m stroke at 0.0625 m/s, of no named state, stepped 0.125 m
# at a time: each a sum of powers of 2, so every target below is exact.
LOWER, UPPER, MAX_VELOCITY, STEP_M = 0.0, 0.375, 0.0625, 0.125
LIMITS = LiftLimits.parse(LOWER, UPPER, MAX_VELOCITY)
BY_LENGTH = LiftDescription.parse(LIMITS, [], STEP_M)
# The named states of the same lift: its two limits and a state between them.
NAMED = (0.0, 0.1875, 0.375)
BY_STATES = LiftDescription.parse(LIMITS, NAMED, NAMED[1])
# One tick of SETTINGS' 100 Hz (ns).
TICK_NS = 10 * MS


def reporting(measured: float, description=BY_LENGTH) -> LiftView:
    """The view of the lift of `description`, measured at `measured` now."""
    return LiftView.of(
        DescriptionRead.read(description), LiftReport.parse(measured, 0), None, 0
    )


def no_warning(message: str) -> None:
    raise AssertionError(f"the steps warned: {message}")


def lines_of_every_name() -> list:
    """control_core's steps brought to each of their lines, at least once
    each."""
    unread = DescriptionRead.unread()
    report = LiftReport.parse(0.125, 0)
    lines = []

    def held(view, step=LiftStep.UP):
        steps = LiftSteps(no_warning)
        steps.step(step, view)
        lines.append(steps.line(view))
        return steps

    held(reporting(0.125))
    held(reporting(0.125), LiftStep.DOWN)
    stopping = held(reporting(0.125))
    stopping.answered(None)
    stopping.step(None, reporting(0.125))
    lines.append(stopping.line(reporting(0.125)))
    held(reporting(UPPER))
    held(reporting(LOWER), LiftStep.DOWN)
    refused = held(reporting(0.125))
    refused.answered("the base moves")
    lines.append(refused.line(reporting(0.125)))
    for end in (StepEnd.failed("timeout"), StepEnd.cancelled("robot_stop")):
        ended = held(reporting(0.125))
        ended.answered(None)
        ended.ended(end)
        lines.append(ended.line(reporting(0.125)))
    held(LiftView.no_lift())
    held(LiftView.of(unread, report, None, 0))
    held(LiftView.of(DescriptionRead.unreadable("no answer"), report, None, 0))
    held(LiftView.of(DescriptionRead.read(BY_LENGTH), None, None, 0))
    held(LiftView.of(DescriptionRead.read(BY_LENGTH), report, 0, 0))
    return lines


def test_every_line_of_the_steps_has_its_kind_and_its_text_on_the_panel():
    lines = lines_of_every_name()
    kinds = [LiftLine.of(line).kind for line in lines]
    assert set(kinds) == set(LiftLineKind)
    assert LiftLine.of(lines[0]) == LiftLine(LiftLineKind.RAISING, target=0.25)
    for line in lines:
        assert LiftLine.of(line).text
    assert LiftLine(LiftLineKind.WAITING).text == (
        "the lift step goes once 0.5 s pass after the base drive"
    )
    assert LiftLine(LiftLineKind.REFUSED, why="the base moves").text == (
        "lift step refused: the base moves"
    )


def describe(
    lower=LOWER, upper=UPPER, velocity=MAX_VELOCITY, named=(), step_length=STEP_M
):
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


def test_an_answer_of_describe_lift_gives_its_limits_named_states_and_step_length():
    assert description_of(describe()) == BY_LENGTH
    assert description_of(describe(named=NAMED, step_length=NAMED[1])) == BY_STATES
    with pytest.raises(ValueError, match="upper limit above the lower"):
        description_of(describe(lower=0.375, upper=0.0))
    with pytest.raises(ValueError, match="step_length of 0"):
        description_of(describe(step_length=0.0))
    with pytest.raises(ValueError, match=r"named states at \[0.2, 0.1\]"):
        description_of(describe(named=(0.2, 0.1)))


STATE = SimpleNamespace(core_node="cn-a", instance_id="backbone_inst")
MOTION = SimpleNamespace(core_node="cn-a", instance_id="backbone_inst")


def reports_at(clock: dict) -> LiftReports:
    return LiftReports(InstanceTimeline(lambda: clock["now_ns"]))


def test_the_newest_lift_states_gives_the_measured_position_for_half_a_second():
    clock = {"now_ns": 10 * MS}
    reports = reports_at(clock)
    read = DescriptionRead.read(BY_LENGTH)
    assert reports.view(None, MOTION, None) == LiftView.no_lift()
    assert reports.view(STATE, None, None) == LiftView.no_lift()
    reading = LiftView.of(DescriptionRead.unread(), None, None, 0)
    assert reports.view(STATE, MOTION, None) == reading
    reports.description_read(STATE, BY_LENGTH)
    not_reporting = LiftView.of(read, None, None, 0)
    assert reports.view(STATE, MOTION, None) == not_reporting
    reports.record(STATE, SimpleNamespace(joint_position=0.25))
    clock["now_ns"] += 500 * MS
    assert reports.view(STATE, MOTION, None) == reporting(0.25)
    clock["now_ns"] += 1
    assert reports.view(STATE, MOTION, None) == not_reporting
    with pytest.raises(ValueError, match="joint_position of NaN"):
        reports.record(STATE, SimpleNamespace(joint_position=math.nan))


def test_a_lift_that_reports_waits_through_the_window_of_the_headsets_own_stream():
    clock = {"now_ns": 0}
    reports = reports_at(clock)
    reports.description_read(STATE, BY_LENGTH)
    reports.record(STATE, SimpleNamespace(joint_position=0.25))
    streaming = LiftView.of(
        DescriptionRead.read(BY_LENGTH), LiftReport.parse(0.25, 0), 0, 0
    )
    assert reports.view(STATE, MOTION, 0) == streaming
    clock["now_ns"] += 1
    assert reports.view(STATE, MOTION, 0) == reporting(0.25)


def test_a_description_that_cannot_be_read_is_asked_again_and_one_read_is_kept():
    reports = reports_at({"now_ns": 0})
    assert not reports.answered(STATE)
    reports.description_read(STATE, "no answer")
    assert reports.answered(STATE)
    unreadable = LiftView.of(DescriptionRead.unreadable("no answer"), None, None, 0)
    assert reports.view(STATE, MOTION, None) == unreadable
    reports.ask_again(STATE)
    assert not reports.answered(STATE)
    reports.description_read(STATE, BY_LENGTH)
    reports.ask_again(STATE)
    assert reports.answered(STATE)


class FakeRobots:
    """The robot `alpha`, whose lift is `STATE` and `MOTION`, the robot
    `bravo`, with no lift, and no robot chosen."""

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


def cancelled_by_its_caller() -> SimpleNamespace:
    """The result of a goal its caller cancelled."""
    return SimpleNamespace(
        status=SimpleNamespace(name="CANCELLED"), cancel_reason="by caller"
    )


class FakeLift:
    """The generated modules of the lift's slots: describe_lift answers with
    the test's lift of no named state, or fails with `fails`, and each goal is
    the test's to accept or refuse."""

    TARGET_ACTION_NAME = "move_lift"

    class Failure(Exception):
        def __init__(self, message: str) -> None:
            super().__init__(message)
            self.message = message

    def __init__(self, fails: str | None = None) -> None:
        self.fails = fails
        self.requests = []
        self.answers: asyncio.Queue = asyncio.Queue()

    async def poll(self, _runner, _target, _timeout_s):
        if self.fails is not None:
            raise FakeLift.Failure(self.fails)
        return SimpleNamespace(data=describe())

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


def lift_driver(
    lift: FakeLift, clock: dict
) -> tuple[LiftDriver, LiftReports, OwnStreamWindow]:
    """The steps on the fakes, with the lift's reports and the window of the
    headset's own base stream on one elapsed instance clock at `clock`."""
    timeline = InstanceTimeline(lambda: clock["now_ns"])
    reports = LiftReports(timeline)
    window = OwnStreamWindow(timeline, SETTINGS.tick_period_ns)
    modules = LiftModules(lift_states=object(), describe_lift=lift, move_lift=lift)
    driver = LiftDriver(
        None,
        robots=FakeRobots(modules),
        reports=reports,
        window=window,
        modules=modules,
    )
    return driver, reports, window


async def test_the_shell_sends_a_step_cancels_it_at_release_and_then_the_next():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports, _ = lift_driver(lift, clock)
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.NOT_REPORTING)
    reports.record(STATE, SimpleNamespace(joint_position=0.125))
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert [request.joint_position for request in lift.requests] == [0.25]
    assert lift.requests[0].settle_timeout_s == 2.0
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
    goal.result.set_result(cancelled_by_its_caller())
    await settle()
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert [request.joint_position for request in lift.requests] == [0.25, 0.25]


async def test_the_shell_shows_a_refusal_and_why_the_description_cannot_be_read():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports, _ = lift_driver(lift, clock)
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

    unread = FakeLift(fails="describe_lift is not served")
    driver, _, _ = lift_driver(unread, clock)
    driver.tick("alpha", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(
        LiftLineKind.DESCRIPTION_UNREADABLE, why="describe_lift is not served"
    )


async def test_a_robot_with_no_lift_says_so_while_a_step_is_held():
    driver, _, _ = lift_driver(FakeLift(), {"now_ns": 0})
    driver.tick("bravo", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.NO_LIFT)
    assert driver.line().text == "this robot has no lift"


# The base stream sent its last setpoint at 0 ms: drive_link's bare window
# ends at 500 ms, and the window of the headset's own stream a tick later, at
# 510 ms. The held step waits through 510 ms and goes at 520 ms, the next tick.
async def test_a_step_held_within_the_headsets_own_window_waits_then_goes():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports, window = lift_driver(lift, clock)
    window.sent()
    sent_at_ms = []
    for tick in range(1, 54):
        clock["now_ns"] = tick * TICK_NS
        reports.record(STATE, SimpleNamespace(joint_position=0.125))
        driver.tick("alpha", LiftStep.UP)
        await settle()
        if lift.requests and not sent_at_ms:
            sent_at_ms.append(clock["now_ns"] // MS)
        if tick == 51:
            assert driver.line() == LiftLine(LiftLineKind.WAITING)
    assert sent_at_ms == [520]
    assert [request.joint_position for request in lift.requests] == [0.25]


async def test_a_change_of_robot_releases_the_held_step():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports, _ = lift_driver(lift, clock)
    reports.record(STATE, SimpleNamespace(joint_position=0.125))
    driver.tick("alpha", LiftStep.UP)
    await settle()
    driver.tick("alpha", LiftStep.UP)
    await settle()
    goal = FakeGoal()
    await lift.answers.put(goal)
    await settle()
    driver.tick("bravo", LiftStep.UP)
    await settle()
    assert goal.cancels == 1, "the goal on alpha's lift is cancelled"
    assert driver.line() == LiftLine(LiftLineKind.STOPPING)
    goal.result.set_result(cancelled_by_its_caller())
    await settle()
    driver.tick("bravo", LiftStep.UP)
    await settle()
    assert driver.line() == LiftLine(LiftLineKind.NO_LIFT), "held on bravo"


async def test_a_stops_line_stands_across_a_change_of_robot_until_the_next_press():
    clock = {"now_ns": 0}
    lift = FakeLift()
    driver, reports, _ = lift_driver(lift, clock)
    reports.record(STATE, SimpleNamespace(joint_position=0.125))
    driver.tick("alpha", LiftStep.UP)
    await settle()
    driver.tick("alpha", LiftStep.UP)
    await settle()
    await lift.answers.put(
        SimpleNamespace(accepted=False, refusal=SimpleNamespace(message="out of range"))
    )
    await settle()
    driver.tick(None, None)
    driver.tick("bravo", None)
    refused = LiftLine(LiftLineKind.REFUSED, why="out of range")
    assert driver.line() == refused
    driver.tick("bravo", LiftStep.UP)
    assert driver.line() == LiftLine(LiftLineKind.NO_LIFT)


async def test_a_warning_of_the_steps_reaches_the_nodes_log(capsys):
    driver, _, _ = lift_driver(FakeLift(), {"now_ns": 0})
    # An answer that came to no goal sent: the shell's own answer path, with
    # no goal of the headset in flight.
    driver._answered(None)
    assert capsys.readouterr().out == (
        "[xr_commander] an answer of a lift step came to no sent goal (None)\n"
    )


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
    timeline = InstanceTimeline(lambda: clock["now_ns"])
    reports = LiftReports(timeline)
    driver = LiftDriver(
        h.node_runner,
        robots=robots_of(h),
        reports=reports,
        window=OwnStreamWindow(timeline, SETTINGS.tick_period_ns),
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
            lower_limit=LOWER,
            upper_limit=UPPER,
            max_velocity=MAX_VELOCITY,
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
