"""The planning cycle steps on the instance's clock: one cycle per step of
the clock that peppygen.clock.init gives the node, at the plan rate."""

import asyncio

import peppygen.clock
from peppygen.fixtures import harness

from deliberative_planner.__main__ import setup

# Bounds every wait for the node. Generous: the test is about what the node
# does, never about how fast.
TIMEOUT_S = 20.0

# The plan rate the schema defaults to (peppy.json5 plan_rate_hz).
PLAN_PERIOD_S = 1.0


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

    def steps(self, period_s):
        self.loops[period_s] = HeldSteps()
        return self.loops[period_s]


async def until(holds) -> None:
    """Returns once `holds()` is true."""
    while not holds():
        await asyncio.sleep(0.01)


def test_the_planning_cycle_takes_one_step_of_the_instances_clock_per_cycle(
    monkeypatch,
):
    clock = HeldInstanceClock()
    monkeypatch.setattr(peppygen.clock, "init", clock.init)

    async def scenario():
        h = await harness.start(setup)
        try:
            await asyncio.wait_for(until(lambda: clock.loops), TIMEOUT_S)
            assert list(clock.loops) == [PLAN_PERIOD_S]
            plan = clock.loops[PLAN_PERIOD_S]
            await asyncio.wait_for(until(lambda: plan.waits == 1), TIMEOUT_S)
            plan.release(3)
            await asyncio.wait_for(until(lambda: plan.waits == 4), TIMEOUT_S)
        finally:
            await h.shutdown()

    asyncio.run(scenario())
