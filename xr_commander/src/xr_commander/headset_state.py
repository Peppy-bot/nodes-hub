"""How far the headset is, and its `state` topic of the headset contract.

`headset_state` is the one reading of it: nobody has the page open, a browser
has it open, or a headset session sends its frames. Someone who is not wearing
the headset reads it on the wire: the simulation's panel shows it beside the
page's link.

A browser with the page open can be that of a headset or of a laptop: no
header of a request tells them apart for every headset, so the state says that
the page is open and no more.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from types import ModuleType
from typing import Protocol

from control_core_py import runtime
from peppygen import NodeRunner
from peppygen.clock import PeppyClock

from xr_commander.bus import MACHINE_CLOCK, CancellationToken, Latch, log
from xr_commander.devices import FrameSource, fresh_frame

# How often the node reads the state for a change to publish.
STATE_PERIOD_S = 0.1


class HeadsetState(StrEnum):
    """The values of the contract's `state`."""

    WAITING = "waiting"
    PAGE_OPEN = "page_open"
    DRIVING = "driving"


class PageSession(FrameSource, Protocol):
    """The page's server: whether a browser has the page open, and the newest
    frame of a headset session on it."""

    def page_open(self) -> bool: ...


def headset_state(
    session: PageSession, stale_timeout_s: float, clock: PeppyClock = MACHINE_CLOCK
) -> HeadsetState:
    """The headset's state now. A session drives while its newest frame is at
    most `stale_timeout_s` old, as it does for the hands."""
    if not session.page_open():
        return HeadsetState.WAITING
    if fresh_frame(session, stale_timeout_s, clock) is None:
        return HeadsetState.PAGE_OPEN
    return HeadsetState.DRIVING


async def publish_state(
    node_runner: NodeRunner,
    topic_module: ModuleType,
    read: Callable[[], HeadsetState],
    token: CancellationToken,
    clock: PeppyClock = MACHINE_CLOCK,
) -> None:
    """Publish what `read` gives at the start and at each change, until the
    token cancels; the topic retains it for every consumer that reads it
    later. A state that fails to go out is logged and sent again at the next
    reading."""
    try:
        publisher = await topic_module.declare_publisher(node_runner)
    except Exception as e:
        log(f"failed to declare the headset state publisher: {e!r}")
        return
    published: HeadsetState | None = None
    failing = Latch()
    async for _ in runtime.steps(clock.steps(STATE_PERIOD_S), token):
        state = read()
        if state == published:
            continue
        try:
            await publisher.publish(topic_module.build_message(state.value))
        except Exception as e:
            failing.trip(f"failed to publish the headset's state: {e!r}")
            continue
        failing.clear()
        published = state
