"""The planning cycle steps on the instance's clock: one subgoal per step of
the clock that peppygen.clock.init gives the node, at the plan rate, stamped
with its time."""

import asyncio

import peppygen.clock
from peppygen.consumed_topics.scene.video_stream import MessageHeader
from peppygen.fixtures import harness

from deliberative_planner import __main__ as planner

# Bounds every wait for the node. Generous: the test is about what the node
# does, never about how fast.
TIMEOUT_S = 20.0

# The plan rate the schema defaults to (peppy.json5 plan_rate_hz).
PLAN_PERIOD_S = 1.0

# The time the instance's clock stands at.
NOW_S = 1_000.0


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
        return NOW_S

    def steps(self, period_s):
        self.loops[period_s] = HeldSteps()
        return self.loops[period_s]


class SceneWithAPicture(planner.Scene):
    """A scene whose first picture has arrived, so each cycle has one to plan
    from."""

    def __init__(self):
        super().__init__()
        self.latest_picture = MessageHeader(
            frame="camera_color_optical_frame", timestamp=1.0, capture_index=0
        )


async def until(holds) -> None:
    """Returns once `holds()` is true."""
    while not holds():
        await asyncio.sleep(0.01)


def test_each_step_of_the_instances_clock_gives_one_subgoal(monkeypatch):
    clock = HeldInstanceClock()
    monkeypatch.setattr(peppygen.clock, "init", clock.init)
    monkeypatch.setattr(planner, "Scene", SceneWithAPicture)

    async def scenario():
        h = await harness.start(planner.setup)
        try:
            await asyncio.wait_for(until(lambda: clock.loops), TIMEOUT_S)
            assert list(clock.loops) == [PLAN_PERIOD_S]
            plan = clock.loops[PLAN_PERIOD_S]
            await asyncio.wait_for(until(lambda: plan.waits == 1), TIMEOUT_S)
            plan.release(3)
            executor = h.mocks.deps.deliberation
            received = []
            for _ in range(3):
                turn, subgoal = await asyncio.wait_for(
                    executor.subgoal.next(), TIMEOUT_S
                )
                assert turn == executor.device.turn()
                received.append(subgoal)
            assert [subgoal.subgoal_id for subgoal in received] == [1, 2, 3]
            assert [subgoal.timestamp for subgoal in received] == [NOW_S] * 3
            await asyncio.wait_for(until(lambda: plan.waits == 4), TIMEOUT_S)
        finally:
            await h.shutdown()

    asyncio.run(scenario())
