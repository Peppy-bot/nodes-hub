"""The servo loop and the situation reports step on the instance's clock,
the one that peppygen.clock.init gives the node, each at its own rate. A
situation is stamped with that clock's time, and a subgoal's lifetime counts
on it."""

import asyncio

import peppygen.clock
from peppygen.fixtures import harness
from peppygen.paired_topics.deliberation import subgoal

from reactive_policy.__main__ import NO_SUBGOAL, SITUATION_RATE_HZ, setup

# Bounds every wait for the node. Generous: the test is about what the node
# does, never about how fast.
TIMEOUT_S = 20.0

# The servo rate the schema defaults to (peppy.json5 control_rate_hz).
CONTROL_PERIOD_S = 1.0 / 200

SITUATION_PERIOD_S = 1.0 / SITUATION_RATE_HZ

# The lifetime of a subgoal the schema defaults to (peppy.json5
# subgoal_ttl_ms).
SUBGOAL_TTL_NS = 2_000_000_000

# The first tick of a simulated clock, and a tick per situation report.
FIRST_TICK_NS = 1_000_000_000_000
TICK_NS = 1_000_000_000 // SITUATION_RATE_HZ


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

    def now(self):
        return FIRST_TICK_NS / 1e9

    def monotonic(self):
        return 0.0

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
            situations = h.mocks.pairings.deliberation.situation
            for _ in range(3):
                await asyncio.wait_for(situations.next(), TIMEOUT_S)
        finally:
            await h.shutdown()

    asyncio.run(scenario())


def test_a_subgoal_is_in_force_for_its_lifetime_on_the_instances_clock():
    async def scenario():
        async with harness.start(setup, clock="consumer") as h:
            deliberation = h.mocks.pairings.deliberation

            async def subgoal_in_force_at(time_ns):
                """The subgoal the policy reports at `time_ns`."""
                await h.clock.tick(time_ns)
                while True:
                    report = await asyncio.wait_for(
                        deliberation.situation.next(), TIMEOUT_S
                    )
                    if report.timestamp == time_ns / 1e9:
                        return report.active_subgoal_id

            await h.clock.tick(FIRST_TICK_NS)
            target = subgoal.MessageTarget(
                frame=None, timestamp=None, position=[0.0, 0.0, 0.5]
            )
            await deliberation.subgoal.publish(
                subgoal.Message(
                    timestamp=0.0, subgoal_id=1, target=target, horizon_s=1.0
                )
            )
            time_ns = FIRST_TICK_NS + TICK_NS
            while await subgoal_in_force_at(time_ns) == NO_SUBGOAL:
                time_ns += TICK_NS
            # Adopted during the tick before this one, or during this one.
            adopted_ns = time_ns - TICK_NS
            assert await subgoal_in_force_at(adopted_ns + SUBGOAL_TTL_NS) == 1
            lapsed_ns = time_ns + SUBGOAL_TTL_NS + TICK_NS
            assert await subgoal_in_force_at(lapsed_ns) == NO_SUBGOAL

    asyncio.run(scenario())
