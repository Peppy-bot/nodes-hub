"""A move plays on the instance's clock: it takes one step of the clock that
peppygen.clock.init gives the node per feedback, and booted on a simulated
clock the test ticks, it reaches its target once the clock passes the move's
duration."""

import asyncio

import peppygen.clock
from peppygen.exposed_actions.move_arm import GoalRequestData
from peppygen.fixtures import harness
from peppygen.fixtures.exposed_actions.move_arm import ResultStatus, send_goal

from my_python_robot_arm.__main__ import setup

# Bounds every wait for an answer. Generous: the tests are about what
# arrives, never about how fast.
TIMEOUT_S = 20.0

# The first tick of the instance's clock.
FIRST_TICK_NS = 1_000_000_000_000

# A tick every 10 ms of simulated time.
TICK_NS = 10_000_000

# The ticks that pass the longest move _choose_action_duration gives, 3 s.
LONGEST_MOVE_TICKS = 300

TARGET = [10, 20, 30]


class HeldSteps:
    """The steps of one loop, each released by the test. `waits` counts the
    loop's waits for a step."""

    def __init__(self):
        self.waits = 0
        self._released = asyncio.Semaphore(0)

    async def next_step(self):
        self.waits += 1
        await self._released.acquire()

    def release(self, steps):
        for _ in range(steps):
            self._released.release()


class HeldInstanceClock:
    """The instance's clock as peppygen.clock.init gives it to the node:
    `loops` holds the steps of each loop by its period."""

    def __init__(self):
        self.loops: dict[float, HeldSteps] = {}

    async def init(self, _node_runner):
        return self

    async def started(self):
        return None

    def now(self):
        return FIRST_TICK_NS / 1e9

    def steps(self, period_s):
        self.loops[period_s] = HeldSteps()
        return self.loops[period_s]


async def until(holds) -> None:
    """Returns once `holds()` is true."""
    while not holds():
        await asyncio.sleep(0.01)


async def accepted_move(h):
    goal = await send_goal(h, GoalRequestData(desired_position=TARGET), TIMEOUT_S)
    assert goal.accepted, goal.refusal
    return goal


def test_a_move_gives_one_feedback_per_step_of_the_instances_clock(monkeypatch):
    clock = HeldInstanceClock()
    monkeypatch.setattr(peppygen.clock, "init", clock.init)

    async def scenario():
        h = await harness.start(setup)
        try:
            goal = await accepted_move(h)
            await asyncio.wait_for(until(lambda: clock.loops), TIMEOUT_S)
            (move,) = clock.loops.values()
            await asyncio.wait_for(until(lambda: move.waits == 1), TIMEOUT_S)
            move.release(2)
            first = await asyncio.wait_for(goal.on_next_feedback(), TIMEOUT_S)
            second = await asyncio.wait_for(goal.on_next_feedback(), TIMEOUT_S)
            assert first.current_position != second.current_position
            await asyncio.wait_for(until(lambda: move.waits == 3), TIMEOUT_S)
        finally:
            await h.shutdown()

    asyncio.run(scenario())


def test_a_move_reaches_its_target_as_the_instances_clock_passes_its_duration():
    async def scenario():
        h = await harness.start(setup, clock="consumer")
        try:
            await h.clock.tick(FIRST_TICK_NS)
            goal = await accepted_move(h)
            for tick in range(1, LONGEST_MOVE_TICKS + 1):
                await h.clock.tick(FIRST_TICK_NS + tick * TICK_NS)
            result = await goal.get_result(TIMEOUT_S)
            assert result.status is ResultStatus.COMPLETED
            assert result.data.final_position == TARGET
        finally:
            await h.shutdown()

    asyncio.run(scenario())


def test_joint_states_keep_coming_on_the_machines_clock_at_the_instances_time():
    async def scenario():
        h = await harness.start(setup, clock="consumer")
        try:
            # The instance's clock stands still at its first tick.
            await h.clock.tick(FIRST_TICK_NS)
            for _ in range(2):
                state = await asyncio.wait_for(h.emitted.joint_states.next(), TIMEOUT_S)
                assert state.positions == [0.0, 0.0, 0.0]
                assert state.timestamp == FIRST_TICK_NS / 1e9
        finally:
            await h.shutdown()

    asyncio.run(scenario())
