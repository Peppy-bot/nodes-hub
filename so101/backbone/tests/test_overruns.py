"""The tally of the control loop's late steps: a loop that overruns logs one
line a second of the machine's clock, with the count of its late steps and
the worst lateness among them since the last line, and a loop on time logs
nothing."""

import pytest
from control_core_py_testing.clock import ManualClock

from so101_backbone import overruns

PERIOD_S = 0.01


@pytest.fixture
def machine_time(monkeypatch) -> ManualClock:
    """The machine's clock the tally reads, standing at 0 until a test moves
    it."""
    clock = ManualClock()
    monkeypatch.setattr(overruns, "time", clock)
    return clock


async def test_a_loop_that_overruns_logs_its_late_steps_once_a_second_of_the_machines_clock(
    machine_time,
):
    lines = []
    tally = overruns.Overruns(PERIOD_S, lines.append)
    # Three late steps in the first second: tallied, and nothing logged.
    for late_s in (0.002, 0.004, 0.003):
        tally.record(late_s)
        await machine_time.advance(0.25)
    assert lines == []

    # The step a second after the tally started logs the three of them.
    await machine_time.advance(0.25)
    tally.record(0.0)
    assert lines == ["3 control-loop overrun(s) since last report (period 10ms, worst 4ms late)"]

    # The tally starts over: its next late step logs a second after the line.
    tally.record(0.001)
    await machine_time.advance(0.5)
    tally.record(0.0)
    assert len(lines) == 1
    await machine_time.advance(0.5)
    tally.record(0.0)
    assert lines[1] == "1 control-loop overrun(s) since last report (period 10ms, worst 1ms late)"


async def test_a_loop_on_time_logs_nothing(machine_time):
    lines = []
    tally = overruns.Overruns(PERIOD_S, lines.append)
    for _ in range(4):
        await machine_time.advance(0.5)
        tally.record(0.0)
    assert lines == []
