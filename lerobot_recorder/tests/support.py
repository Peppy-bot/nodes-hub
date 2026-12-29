"""Builders the suites share: source keys and entries on one core node, a
recording plan over them, the node's launch parameters, and the instance's
clock for the suites that run without a node: the machine's clock with
stamps the test gives, or a simulated clock the test ticks."""

import asyncio
from collections.abc import Callable

from peppygen.clock import PeppyClock
from peppylib import ProducerRef

from lerobot_recorder.plan import (
    CameraEntry,
    LinkKind,
    PairingEnd,
    RecordingPlan,
    SourceEntry,
    SourceKey,
)
from lerobot_recorder.recording import Cache

NOW_NS = 1_000_000_000_000
STALENESS_S = 0.25


CORE = "cn"


def key(instance_id: str, link_id: str = "link", peer: PairingEnd | None = None) -> SourceKey:
    """A source on `CORE`, named directly unless a peer names its pair."""
    return SourceKey(source=PairingEnd(CORE, instance_id, link_id), peer=peer)


def joint_entry(i=0) -> SourceEntry:
    return SourceEntry(key=key(f"arm{i}"), kind=LinkKind.JOINT, feature_key=f"arm{i}")


def gripper_entry(i=0) -> SourceEntry:
    return SourceEntry(key=key(f"grip{i}"), kind=LinkKind.GRIPPER, feature_key=f"grip{i}")


# The commanded source of a limb sits on its own instance but records under
# the limb's name, exactly as discovery pairs them.
def action_entry(i=0) -> SourceEntry:
    return SourceEntry(key=key(f"commanded_arm{i}"), kind=LinkKind.JOINT, feature_key=f"arm{i}")


ARM0 = joint_entry().key


def make_plan(state=None, action=(), color=0, rgbd=0) -> RecordingPlan:
    state = (joint_entry(),) if state is None else state
    color_entries = tuple(
        CameraEntry(producer=ProducerRef("core", f"cam{i}"), name=f"cam{i}") for i in range(color)
    )
    rgbd_entries = tuple(
        CameraEntry(producer=ProducerRef("core", f"rgbd{i}"), name=f"rgbd{i}") for i in range(rgbd)
    )
    # Discovery pairs a commanded source with the measured source of its own
    # limb; here the shared feature key stands in for that binding order.
    measured = {(s.feature_key, s.kind): s.key for s in state}
    return RecordingPlan(
        state=tuple(state),
        action=tuple(action),
        color_cameras=color_entries,
        rgbd_cameras=rgbd_entries,
        color_index={e.producer: i for i, e in enumerate(color_entries)},
        rgbd_index={e.producer: i for i, e in enumerate(rgbd_entries)},
        action_fallback={
            a.key: measured[(a.feature_key, a.kind)]
            for a in action
            if (a.feature_key, a.kind) in measured
        },
    )


def empty_cache(plan: RecordingPlan) -> Cache:
    """The empty cache of `plan` on the machine's clock, which never steps
    back."""
    return Cache.for_plan(plan, PeppyClock.wall().steps_back)


def make_params(**overrides):
    """The generated Parameters dataclass carries no field defaults, so the
    schema's defaulted fields are spelled out once here (same values the
    manifest defaults to, except the test-sized disk floor). Suites with
    different pacing override the fields they care about."""
    from peppygen.parameters import Parameters

    values = dict(
        robot_type="bot",
        fps=30,
        storage_root="/tmp/unused",
        s3_uri="",
        image_writer_threads=1,
        streaming_encoding=True,
        max_staleness_s=0.5,
        min_remaining_disk_bytes=1,
    )
    values.update(overrides)
    return Parameters(**values)


def wall_clock_stamped_by(now_ns: Callable[[], int]) -> PeppyClock:
    """The machine's clock, `PeppyClock.wall()`, whose stamps `now_ns`
    gives."""
    clock = PeppyClock.wall()
    clock.now_ns = now_ns
    return clock


# A deadline within this of a simulated clock's reading counts as reached,
# as on a domain's clock (s).
REACHED_WITHIN_S = 1e-6


class TickedClock:
    """The instance's clock in a simulated domain that the test ticks: it
    stamps at `now_ns`, its monotonic reading moves only at a tick, and a
    wait ends at the tick that reaches its deadline."""

    def __init__(self, now_ns: int) -> None:
        self._now_ns = now_ns
        self._monotonic_s = 0.0
        self._waiting = asyncio.Event()
        self._tick: asyncio.Future[None] | None = None

    def now_ns(self) -> int:
        return self._now_ns

    def monotonic(self) -> float:
        return self._monotonic_s

    async def sleep_until(self, deadline_s: float) -> None:
        while deadline_s > self._monotonic_s + REACHED_WITHIN_S:
            self._tick = asyncio.get_running_loop().create_future()
            self._waiting.set()
            await self._tick

    async def waiting(self) -> None:
        """Wait until a wait on the clock waits for a tick."""
        await self._waiting.wait()

    def pass_time(self, span_s: float) -> None:
        """Move the reading on by `span_s` while no wait waits for a tick."""
        self._monotonic_s += span_s

    async def tick(self, span_s: float) -> None:
        """Once a wait waits for a tick, move the reading on by `span_s`."""
        await self.waiting()
        self._waiting.clear()
        self.pass_time(span_s)
        self._tick.set_result(None)
