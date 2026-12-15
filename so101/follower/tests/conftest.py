"""Shared fakes and waits: a scripted FollowerHardware with injectable
failures, the machine's monotonic clock on the test's time, and a blocking
and an async wait on a condition."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import threading
import time

import pytest
from so101.units import MOTOR_NAMES


class FakeHardware:
    """FollowerHardware that records writes and serves scripted reads."""

    def __init__(self):
        self.connected = False
        self.disconnected = False
        self.written_goals: list[dict[str, float]] = []
        self.positions = dict.fromkeys(MOTOR_NAMES, 0.0)
        self.temps = tuple(30.0 for _ in MOTOR_NAMES)
        self.loads = tuple(0.1 for _ in MOTOR_NAMES)
        self.torque = tuple(True for _ in MOTOR_NAMES)
        self.faults = tuple(0 for _ in MOTOR_NAMES)
        self.fail_connect: Exception | None = None
        # Independent failure taps: state and health reads fail separately,
        # exactly as a single bad register would on hardware.
        self.fail_position_reads = 0
        self.fail_health_reads = 0
        self.position_reads = 0

    def connect(self):
        if self.fail_connect is not None:
            raise self.fail_connect
        self.connected = True

    def read_positions(self):
        self.position_reads += 1
        if self.fail_position_reads > 0:
            self.fail_position_reads -= 1
            raise OSError("scripted read failure")
        return dict(self.positions)

    def write_goals(self, goals_by_motor):
        self.written_goals.append(dict(goals_by_motor))

    def read_health(self):
        if self.fail_health_reads > 0:
            self.fail_health_reads -= 1
            raise OSError("scripted read failure")
        return self.temps, self.loads, self.torque, self.faults

    def disconnect(self):
        self.disconnected = True


@pytest.fixture
def fake_hardware():
    return FakeHardware()


class VirtualTime:
    """The machine's monotonic clock on the test's time, which passes while
    the device loop waits and while its hardware works. What the test
    schedules runs as its time comes, on the device thread."""

    def __init__(self):
        self.now_s = 1000.0
        self._scheduled = []
        self._order = itertools.count()

    def at(self, time_s, action):
        heapq.heappush(self._scheduled, (time_s, next(self._order), action))

    def pass_until(self, time_s, woken=lambda: False):
        while not woken() and self._scheduled and self._scheduled[0][0] <= time_s:
            self.now_s, _, action = heapq.heappop(self._scheduled)
            action()
        if not woken():
            self.now_s = time_s

    def run(self, loop, until_s):
        """Run the loop from its bringup until it stops at `until_s`."""
        loop._target_arrived = _VirtualEvent(self)
        self.at(until_s, loop._stop.set)
        loop.start()
        loop._thread.join(timeout=10.0)
        assert not loop.ready(), "the loop stops at the end of the test's time"


class _VirtualEvent(threading.Event):
    def __init__(self, virtual_time):
        super().__init__()
        self._time = virtual_time

    def wait(self, timeout=None):
        self._time.pass_until(self._time.now_s + timeout, woken=self.is_set)
        return self.is_set()


@pytest.fixture
def virtual_time(monkeypatch):
    virtual = VirtualTime()
    monkeypatch.setattr(time, "monotonic", lambda: virtual.now_s)
    return virtual


def wait_for(predicate, timeout_s=2.0):
    """Block until the predicate holds, or fail the test."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError(f"condition never held within {timeout_s}s")


async def wait_for_async(predicate, timeout_s=10.0):
    """Wait on the event loop until the predicate holds, or fail the test."""
    deadline = asyncio.get_event_loop().time() + timeout_s
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"condition never held within {timeout_s}s")
