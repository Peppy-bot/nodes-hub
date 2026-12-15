"""Shared fakes and waits: a scripted FollowerHardware with injectable
failures, the machine's clock with steps the test releases, and a blocking
and an async wait on a condition."""

from __future__ import annotations

import asyncio
import threading
import time

import peppygen.clock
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


class HeldWallClock:
    """The machine's clock as PeppyClock.wall() gives it to the device loop:
    its loop's steps come as the test releases them. `period_s` is the
    period the loop steps on, and `waits` counts the loop's waits for a
    step."""

    def __init__(self):
        self.period_s: float | None = None
        self.waits = 0
        self._held = True
        self._released = threading.Semaphore(0)

    def origin(self):
        return None

    def steps(self, period_s):
        self.period_s = period_s
        return self

    def next_step_blocking(self):
        self.waits += 1
        if self._held:
            self._released.acquire()

    def release(self, steps):
        self._released.release(steps)

    def let_go(self):
        """Every step from now on comes at once, so the loop sees a stop at
        its next step."""
        self._held = False
        self._released.release()


@pytest.fixture
def held_wall_clock(monkeypatch):
    clock = HeldWallClock()
    monkeypatch.setattr(peppygen.clock.PeppyClock, "wall", staticmethod(lambda: clock))
    return clock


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
