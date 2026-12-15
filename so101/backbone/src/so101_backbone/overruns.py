"""The tally of the control loop's late steps and its report, as
control_core's Overruns reports the Rust arm backbone's: how many steps came
past their time since the last report and the worst lateness among them,
logged in one line at most once a second of the machine's clock."""

from __future__ import annotations

import time
from collections.abc import Callable

from control_core_py import runtime

# How often (s of the machine's clock) the tally is reported, so a loop that
# overruns at the control rate logs one line a second.
OVERRUN_REPORT_PERIOD_S = 1.0


class Overruns:
    """The overruns of a loop that steps every `period_s`: how many of its
    steps came past their time since the last report and the worst lateness
    among them, logged through `log_line` at most once every
    OVERRUN_REPORT_PERIOD_S of the machine's clock, the first report due one
    report period after the tally starts."""

    def __init__(self, period_s: float, log_line: Callable[[str], None] = runtime.log) -> None:
        self._period_s = period_s
        self._log_line = log_line
        self._count = 0
        self._worst_late_s = 0.0
        self._reported_at = time.monotonic()

    def record(self, late_s: float) -> None:
        """Tally a step `late_s` past its time, nothing for a step on time (a
        `late_s` of zero), then log the tally when a report is due."""
        if late_s > 0.0:
            self._count += 1
            self._worst_late_s = max(self._worst_late_s, late_s)
        if self._count == 0:
            return
        now = time.monotonic()
        if now - self._reported_at < OVERRUN_REPORT_PERIOD_S:
            return
        self._reported_at = now
        self._log_line(
            f"{self._count} control-loop overrun(s) since last report "
            f"(period {self._period_s * 1e3:g}ms, worst {self._worst_late_s * 1e3:g}ms late)"
        )
        self._count = 0
        self._worst_late_s = 0.0
