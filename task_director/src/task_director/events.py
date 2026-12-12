"""The append-only JSONL run record of one task.

Each event is one line: `ts` (wall clock, ISO 8601 UTC), `t_rel_s` (seconds
since the log was opened), `task_id`, `step`, `kind`, then the event's own
fields. Values are made JSON-safe on the way in: numpy arrays and bytes are
summarised by shape and size (images live in artifact files that events name,
never in the record), non-finite floats become strings. Subscribers receive
each event as it is written, so a service can stream them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

Subscriber = Callable[[dict], None]

# Longest string kept whole in an event; longer ones are cut with a marker.
MAX_STRING_CHARS = 20000
MAX_LIST_ITEMS = 200
MAX_DEPTH = 8


def summarize(value: Any, depth: int = 0) -> Any:
    """`value` as JSON-safe data with every image or array replaced by a summary."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value if len(value) <= MAX_STRING_CHARS else value[:MAX_STRING_CHARS] + f"...[{len(value)} chars]"
    if isinstance(value, np.generic):
        return summarize(value.item(), depth)
    if isinstance(value, np.ndarray):
        if value.size <= 16 and value.dtype.kind in "biuf":
            return summarize(value.tolist(), depth)
        return {"ndarray": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": len(value)}
    if isinstance(value, Path):
        return str(value)
    if depth >= MAX_DEPTH:
        return f"<{type(value).__name__}>"
    if hasattr(value, "to_wire") and callable(value.to_wire):
        try:
            return summarize(value.to_wire(), depth + 1)
        except Exception:
            return f"<{type(value).__name__}>"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return summarize(dataclasses.asdict(value), depth + 1)
    if isinstance(value, dict):
        return {str(key): summarize(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        summarized = [summarize(item, depth + 1) for item in items[:MAX_LIST_ITEMS]]
        if len(items) > MAX_LIST_ITEMS:
            summarized.append(f"...[{len(items)} items]")
        return summarized
    return repr(value)[:500]


class EventLog:
    """One task's run record: a JSONL file (or memory only when `path` is None)
    and the subscribers that see each event."""

    def __init__(self, path: str | Path | None = None, *, task_id: str = "", keep_in_memory: int = 2000):
        self.path = None if path is None else Path(path)
        self.task_id = task_id
        self.step: int | str | None = None
        self._started = time.monotonic()
        self._lock = threading.Lock()
        self._subscribers: list[Subscriber] = []
        self._recent: list[dict] = []
        self._keep = keep_in_memory
        self._file = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "a", encoding="utf-8")

    def set_step(self, step: int | str | None) -> None:
        with self._lock:
            self.step = step

    def subscribe(self, callback: Subscriber) -> Callable[[], None]:
        """Call `callback(event)` for every event from now on; returns the
        function that ends the subscription."""
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def emit(self, kind: str, **fields: Any) -> dict:
        """Write one event and hand it to the subscribers; returns the event."""
        with self._lock:
            event = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "t_rel_s": round(time.monotonic() - self._started, 4),
                "task_id": self.task_id,
                "step": fields.pop("step", self.step),
                "kind": kind,
            }
            for key, value in fields.items():
                event[key] = summarize(value)
            line = json.dumps(event, ensure_ascii=False, allow_nan=False)
            if self._file is not None:
                try:
                    self._file.write(line + "\n")
                    self._file.flush()
                except OSError as error:
                    # The record never holds up the task, its stop above all:
                    # the events go on to the subscribers without the file.
                    log.error("the run record %s ends here: %r", self.path, error)
                    file, self._file = self._file, None
                    with contextlib.suppress(OSError):
                        file.close()
            self._recent.append(event)
            if len(self._recent) > self._keep:
                del self._recent[: len(self._recent) - self._keep]
            subscribers = list(self._subscribers)
        for callback in subscribers:
            try:
                callback(event)
            except Exception:
                log.exception("event subscriber failed")
        return event

    def recent(self, kind: str | None = None) -> list[dict]:
        """The events kept in memory, oldest first, of one kind or all."""
        with self._lock:
            return [event for event in self._recent if kind is None or event["kind"] == kind]

    def close(self) -> None:
        """Close the file; the events kept in memory are dropped too (the
        file keeps them)."""
        with self._lock:
            self._recent = []
            if self._file is not None:
                self._file.close()
                self._file = None

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
