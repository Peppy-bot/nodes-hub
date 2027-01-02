import asyncio
import contextlib
from types import SimpleNamespace

import pytest
from control_core_py_testing.clock import ManualClock
from peppygen.emitted_topics.headset import state as state_topic

from tests.helpers import FakeToken, ScriptedHeadset, boot
from xr_commander.headset_state import (
    STATE_PERIOD_S,
    HeadsetState,
    headset_state,
    publish_state,
)

STALE_S = 0.25


class ScriptedSession(ScriptedHeadset):
    """A headset whose page the test opens and closes, and whose session
    sends frames once the test starts it."""

    def __init__(self, clock) -> None:
        super().__init__(clock)
        self.open = False
        self.in_session = False

    def page_open(self) -> bool:
        return self.open

    def latest(self):
        return super().latest() if self.in_session else None


class RecordingTopic:
    """The state topic with its publisher recorded: the values that went out,
    each publish failing while `down`."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.attempts = 0
        self.down = False

    async def declare_publisher(self, _node_runner):
        return SimpleNamespace(publish=self._publish)

    def build_message(self, state: str) -> str:
        return state

    async def _publish(self, message: str) -> None:
        self.attempts += 1
        if self.down:
            raise RuntimeError("wire down")
        self.sent.append(message)


@contextlib.asynccontextmanager
async def publishing(clock, topic, read):
    """`publish_state` of `read` on `clock`, ended by its token."""
    token = FakeToken()
    task = asyncio.create_task(publish_state(None, topic, read, token, clock))

    async def steps(count: int = 1) -> None:
        for _ in range(count):
            await clock.advance(STATE_PERIOD_S, parked=(task,))

    try:
        yield steps
    finally:
        token.cancel()
        await asyncio.wait_for(task, 10.0)


@pytest.mark.parametrize(
    "page_open, in_session, age_s, state",
    [
        (False, False, 0.0, HeadsetState.WAITING),
        (True, False, 0.0, HeadsetState.PAGE_OPEN),
        (True, True, 0.0, HeadsetState.DRIVING),
        # The last frame counts up to the timeout, as it does for the hands.
        (True, True, STALE_S, HeadsetState.DRIVING),
        (True, True, 2 * STALE_S, HeadsetState.PAGE_OPEN),
        # The page closed right after a frame.
        (False, True, 0.0, HeadsetState.WAITING),
    ],
)
def test_the_state_is_read_from_the_page_and_its_newest_frame(
    page_open, in_session, age_s, state
):
    clock = ManualClock()
    session = ScriptedSession(clock)
    session.open, session.in_session, session.age_s = page_open, in_session, age_s
    assert headset_state(session, STALE_S, clock) is state


async def test_each_change_goes_out_once_from_the_start():
    clock = ManualClock()
    session = ScriptedSession(clock)
    topic = RecordingTopic()

    def read():
        return headset_state(session, STALE_S, clock)

    async with publishing(clock, topic, read) as steps:
        await steps(3)
        assert topic.sent == ["waiting"]

        session.open = True
        await steps(3)
        assert topic.sent == ["waiting", "page_open"]

        session.in_session = True
        await steps(3)
        assert topic.sent == ["waiting", "page_open", "driving"]

        # The session ends and the page stays open.
        session.in_session = False
        await steps(3)
        assert topic.sent[3:] == ["page_open"]

        session.open = False
        await steps(3)
        assert topic.sent[4:] == ["waiting"]


async def test_a_headset_that_freezes_stops_driving_once_its_last_frame_is_stale():
    clock = ManualClock()
    session = ScriptedSession(clock)
    session.open = True
    frozen_at_s = clock.monotonic()
    topic = RecordingTopic()

    def read():
        # The connection stays open and no frame follows the first.
        session.in_session = True
        session.age_s = clock.monotonic() - frozen_at_s
        return headset_state(session, STALE_S, clock)

    async with publishing(clock, topic, read) as steps:
        await steps(2)
        assert clock.monotonic() < STALE_S
        assert topic.sent == ["driving"]
        await steps(1)
        assert clock.monotonic() > STALE_S
        assert topic.sent == ["driving", "page_open"]


async def test_a_state_that_fails_to_go_out_is_sent_again_and_logged_once(capsys):
    clock = ManualClock()
    topic = RecordingTopic()
    topic.down = True
    async with publishing(clock, topic, lambda: HeadsetState.DRIVING) as steps:
        await steps(3)
        assert topic.attempts == 3 and topic.sent == []
        topic.down = False
        await steps(3)
        assert topic.sent == ["driving"]
    logged = capsys.readouterr().out
    assert logged.count("failed to publish the headset's state") == 1
    assert "RuntimeError('wire down')" in logged


async def test_a_publisher_that_cannot_be_declared_is_logged(capsys):
    async def declare_publisher(_node_runner):
        raise RuntimeError("wire down")

    await publish_state(
        None,
        SimpleNamespace(declare_publisher=declare_publisher),
        lambda: HeadsetState.WAITING,
        FakeToken(),
        ManualClock(),
    )
    assert "failed to declare the headset state publisher" in capsys.readouterr().out


async def test_every_state_goes_out_on_the_wire():
    clock = ManualClock()
    shown = HeadsetState.WAITING
    token = FakeToken()
    async with boot() as h:
        task = asyncio.create_task(
            publish_state(h.node_runner, state_topic, lambda: shown, token, clock)
        )
        try:
            for shown in HeadsetState:
                await clock.advance(STATE_PERIOD_S, parked=(task,))
                published = await asyncio.wait_for(h.emitted.headset_state.next(), 10.0)
                assert published.state == shown.value
        finally:
            token.cancel()
            await asyncio.wait_for(task, 10.0)
