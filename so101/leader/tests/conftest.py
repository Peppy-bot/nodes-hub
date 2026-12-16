"""Shared fakes and a wait: a scripted LeaderHardware with injectable
failures, the machine's clock with steps the test releases, and a blocking
wait on a condition."""

from __future__ import annotations

import threading
import time

import peppygen.clock
import pytest
from so101.units import MOTOR_NAMES


class FakeHardware:
    def __init__(self):
        self.connected = False
        self.disconnected = False
        self.connect_count = 0
        self.positions = dict.fromkeys(MOTOR_NAMES, 0.0)
        self.fail_connect: Exception | None = None
        self.fail_reads = 0
        # Reads fail until a fresh connect, the unplug/replug shape.
        self.dead_until_reconnect = False
        self.position_reads = 0

    def connect(self):
        if self.fail_connect is not None:
            raise self.fail_connect
        if self.connected and not self.disconnected:
            # lerobot's guard: connecting an already-open port raises.
            raise RuntimeError("already connected")
        self.connected = True
        self.disconnected = False
        self.connect_count += 1
        self.dead_until_reconnect = False

    def read_positions(self):
        self.position_reads += 1
        if self.dead_until_reconnect:
            raise OSError("dead until reconnect")
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise OSError("scripted read failure")
        return dict(self.positions)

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
