"""The servo loop and the situation reports step on the instance's clock,
the one that peppygen.clock.init gives the node, each at its own rate."""

import asyncio

import peppygen.clock
from peppygen.fixtures import harness

from reactive_policy.__main__ import SITUATION_RATE_HZ, setup

# Bounds every wait for the node. Generous: the test is about what the node
# does, never about how fast.
TIMEOUT_S = 20.0

# The servo rate the schema defaults to (peppy.json5 control_rate_hz).
CONTROL_PERIOD_S = 1.0 / 200

SITUATION_PERIOD_S = 1.0 / SITUATION_RATE_HZ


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


def test_both_loops_step_on_the_instances_clock_and_each_step_gives_one_situation(
    monkeypatch,
):
    clock = HeldInstanceClock()
    monkeypatch.setattr(peppygen.clock, "init", clock.init)

    async def scenario():
        h = await harness.start(setup)
        try:
            await asyncio.wait_for(until(lambda: len(clock.loops) == 2), TIMEOUT_S)
            assert set(clock.loops) == {CONTROL_PERIOD_S, SITUATION_PERIOD_S}
            for steps in clock.loops.values():
                await asyncio.wait_for(until(lambda: steps.waits == 1), TIMEOUT_S)
                steps.release(3)
                await asyncio.wait_for(until(lambda: steps.waits == 4), TIMEOUT_S)
            # One situation at the start, then one per step.
            situations = h.mocks.pairings.deliberation.situation
            for _ in range(4):
                await asyncio.wait_for(situations.next(), TIMEOUT_S)
        finally:
            await h.shutdown()

    asyncio.run(scenario())
