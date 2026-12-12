"""One task from a user sentence to a reported outcome.

`TaskRun` owns the parts of one task: the robot gateway (the only path to the
robot), the isolated code worker, the Director and the run record. The order:

1. check that the task can run (a model provider, and Landlock unless the
   node's `require_landlock` is false: else the task ends refused, before
   any motion), open the robot's gateway, read the robot's description and
   start the worker;
2. a first observation cell (arms out of the view, chest RGB-D, the table-top
   scene) whose picture and table open the Director's conversation; after a
   stopped task, or when the planner's scene shows a hand that an earlier
   task left at an object, the arms stay where they are and the Director is
   told, since a hand may hold an object that a move to ready would carry;
3. the Director's loop of cells until it finishes, a budget is spent, or a
   stop arrives;
4. a last chest capture kept as evidence in the record (not a judgement);
5. `result.json` next to `events.jsonl` in the run directory.

The task takes no lease: its caller holds the robot's lease and checked the
move before it sent the task (`run` has the mark moves_robot), and a halt or
an abort reaches the task as a stop.

A stop (`TaskRun.stop`) blocks new robot operations, cancels the ones in
flight, sends `robot.stop`, ends the cell by killing the worker and waits
until the arms hold still; `robot.stop` and the wait go to the robot only
once the gateway is open. An internal error, or motion still locked at the
end of the task, stops the robot the same way. A stop that comes once the
task is ending (closing) only waits for its end.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

import numpy as np
from PIL import Image

from brainlib.errors import BLOCKED, CANCELLED, REFUSED, RobotError

from . import direct_tools, prompts
from .director import CellView, Director, DirectorConfig, DirectorResult, image_block
from .events import EventLog
from .gateway import OPERATIONS
from .model import NO_PROVIDER, ModelClient, ModelTurn, Provider, Usage
from .sandbox import confine
from .sandbox.host import CellResult, WorkerHost

log = logging.getLogger(__name__)

BRAIN_BACKEND_SETTINGS = ("on", "off")
DEFAULT_BRAIN_BACKEND_REASON = "the task's options turned it off (brain_backend off)"
# The watchdog ends a task this long after its wall time (a cell or model call
# that runs past it); a final report leaves room for the final record capture.
WATCHDOG_GRACE_S = 60.0
FINAL_CAPTURE_RESERVE_S = 30.0
NO_LANDLOCK = (
    "Landlock is not available in this kernel and the node parameter require_landlock is true: "
    "the task director runs no code of a task without it"
)

# A hand may hold an object when the previous task on the robot was stopped,
# or ran before the node started (`_after_stop`, set before the cell),
# whatever grasped it, or when the
# planner's scene still holds the object of a pick, allowed to touch the
# hand or attached to it (a pick keeps it there until it fails or the object
# is set down), or the item that the robot's brain holds (a grab of a cell
# or of a workflow step keeps it attached until a place). Then the first observation does not move the arms to ready,
# which would carry the object, and tells the Director.
FIRST_OBSERVATION_CELL = """\
from brainlib import policies
_left_at = []
try:
    _scene = robot.planner.get_planning_scene()
    _links = [(entry.get("frame"), entry.get("id")) for entry in _scene.get("attached_objects") or []]
    # A pair comes in sort order: the object is either name.
    _links += [link for pair in _scene.get("allowed_pairs") or [] for link in ((pair.get("name_b"), pair.get("name_a")), (pair.get("name_a"), pair.get("name_b")))]
    for _arm in skills.arm_names():
        _hand = {_arm["grasp_link"], *_arm["gripper_links"]} - {""}
        # The skills' objects, and the item the robot's brain holds (`brain/<item_id>`).
        if any(link in _hand and str(name).startswith((skills.SCENE_PREFIX, "brain/")) for link, name in _links):
            _left_at.append(_arm["name"])
    _stale = skills.clear_planning_scene()
    if _stale:
        print(f"removed {len(_stale)} object(s) an earlier task left in the planner's scene")
except Exception as error:
    print(f"could not clear the planner's scene: {type(error).__name__}: {error}")
_keep_still = bool(_left_at) or _after_stop
if _keep_still:
    print(
        (f"An earlier task left the hand of {' and '.join(_left_at)} at an object, grasping or holding it" if _left_at
         else "The previous task on this robot was stopped before it ended, or ran before the director started: a hand may hold an object or stand at one")
        + ". The arms were not moved to the ready pose: any motion of an arm carries what its hand holds. Check the hands (a wrist "
        "picture) before you move an arm. If a hand holds an object, set it down (where the task wants it, else on the table where "
        "it is) and say so in your report; if the task allows no motion, move nothing and report what the hand holds."
    )
try:
    obs = skills.observe(clear_view=not _keep_still, caption="chest camera at the start of the task")
except Exception as error:
    print(f"table-top perception failed: {type(error).__name__}: {error}")
    frame = robot.capture("chest")
    show(frame, "chest camera at the start of the task (no perception)")
"""

FINAL_CAPTURE_CELL = """\
_final = robot.capture("chest", after=robot.state().get("timestamp"))
show(_final, "chest camera after the task (record only)")
"""


@dataclass
class TaskOptions:
    """The model and the budgets of one task."""

    # "cap": the model writes Python cells (code as policy); "direct_tools":
    # the ablation, a fixed tool per skill and no code of the model's own.
    mode: str = "cap"
    model: str = "claude-opus-5-5"
    effort: str = "high"
    vlm_model: str = "claude-sonnet-5-5"
    vlm_effort: str = "low"
    max_wall_s: float = 900.0
    max_robot_actions: int = 150
    max_model_calls: int = 70
    max_rounds: int = 60
    cell_timeout_s: float = 240.0
    memory_limit_mb: int = 4096
    final_capture: bool = True
    # "on" offers the robot's existing Peppy brain backend (`brain.*` and the
    # `peppy_brain.pick_place` policy); "off" withholds it: the Director's
    # manual leaves it out and the gateway refuses it.
    brain_backend: str = "on"
    brain_backend_reason: str = ""

    def brain_backend_withheld(self) -> str | None:
        """Why the options withhold the brain backend, or None."""
        if self.brain_backend == "on":
            return None
        return self.brain_backend_reason.strip() or DEFAULT_BRAIN_BACKEND_REASON

    @classmethod
    def from_dict(cls, data: dict | None, defaults: dict | None = None) -> "TaskOptions":
        """The options `data` sets over `defaults` (the node's own, such as
        its models) and the built-in values. Raises ValueError for an unknown
        option or a value of the wrong kind: a boolean option takes only a
        boolean, a numeric one only a finite number above 0 (a whole one for
        a count), a text one only text."""
        options = cls()
        for key, value in {**(defaults or {}), **(data or {})}.items():
            setattr(options, key, _option_value(options, key, value))
        if options.mode not in ("cap", "direct_tools"):
            raise ValueError(f"mode must be cap or direct_tools, not {options.mode!r}")
        options.brain_backend = options.brain_backend.strip().lower()
        if options.brain_backend not in BRAIN_BACKEND_SETTINGS:
            raise ValueError(f"brain_backend must be on or off, not {options.brain_backend!r}")
        return options


# The range of each numeric option. The worker cannot start its Python and
# libraries under about 1 GiB of address space.
OPTION_RANGES = {
    "max_wall_s": (0, 3600),
    "max_robot_actions": (1, 1000),
    "max_model_calls": (1, 500),
    "max_rounds": (1, 300),
    "cell_timeout_s": (0, 900),
    "memory_limit_mb": (1024, 16384),
}


def _option_value(options: TaskOptions, key: str, value: Any) -> Any:
    if key not in {item.name for item in fields(TaskOptions)}:
        raise ValueError(f"unknown task option {key!r}")
    current = getattr(options, key)
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ValueError(f"task option {key} must be true or false, not {value!r}")
        return value
    if isinstance(current, str):
        if not isinstance(value, str):
            raise ValueError(f"task option {key} must be text, not {value!r}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"task option {key} must be a number, not {value!r}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"task option {key} is too large") from None
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"task option {key} must be a finite number above 0, not {value!r}")
    low, high = OPTION_RANGES[key]
    if not low <= number <= high:
        raise ValueError(f"task option {key} must be from {low} to {high}, not {value!r}")
    if isinstance(current, int):
        if number != int(number):
            raise ValueError(f"task option {key} must be a whole number, not {value!r}")
        return int(number)
    return number


@dataclass
class TaskSpec:
    task: str
    # The name of the node's robot (the copy it runs in).
    robot: str
    # Earlier turns of the same conversation, oldest first: short texts such
    # as "user: put the apple on the plate / director: success, the apple is on the plate".
    context: list[str] = field(default_factory=list)
    options: TaskOptions = field(default_factory=TaskOptions)
    # Who asked: "studio-chat", "evaluation", ...
    started_by: str = ""


class CountingModel:
    """A model client that counts every call into one Usage."""

    def __init__(self, inner: ModelClient, usage: Usage, on_call: Callable[[], None]):
        self.inner = inner
        self.model = inner.model
        self.usage = usage
        self.on_call = on_call

    async def complete(self, **kwargs) -> ModelTurn:
        self.on_call()
        turn = await self.inner.complete(**kwargs)
        self.usage.add(turn.usage)
        return turn

    async def aclose(self) -> None:
        await self.inner.aclose()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_task_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]


class TaskRefused(Exception):
    """The task cannot start (no model provider, no Landlock where the node
    requires it, a task of the director running): it ends refused, before
    any motion."""


def is_motion(op: str) -> bool:
    spec = OPERATIONS.get(op)
    return spec is not None and spec.motion


class TaskRun:
    """One task on one robot. Create it, then `await run()`; `stop()` from anywhere."""

    def __init__(
        self,
        spec: TaskSpec,
        *,
        runs_root: str | Path,
        provider: Provider | None,
        open_gateway: Callable[["TaskRun"], Awaitable[Any]],
        task_id: str | None = None,
        require_landlock: bool = True,
        after_stop: bool = False,
    ):
        """`open_gateway(run)` opens the robot gateway of the task (a
        `RobotGateway` on the robot's port; tests pass a fake). `provider`
        makes the model clients; None refuses the task. `require_landlock`
        refuses the task where Landlock is not available. `after_stop` says
        that the previous task on the robot was stopped: the first
        observation then leaves the arms where they are."""
        self.spec = spec
        self.options = spec.options
        self.task_id = task_id or new_task_id()
        self.run_dir = Path(runs_root) / self.task_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "images").mkdir(exist_ok=True)
        self.events = EventLog(self.run_dir / "events.jsonl", task_id=self.task_id)
        self.provider = provider
        self.open_gateway = open_gateway
        self.require_landlock = require_landlock
        self.after_stop = after_stop
        self.result: dict | None = None
        self.started_at = now_iso()
        self.started_monotonic: float | None = None
        self.first_motion_s: float | None = None
        self.cancel_event = asyncio.Event()
        self.stop_reason: str | None = None
        # Whether the caller of the task stopped it (a cancel of its goal),
        # rather than an abort, its wall time or the end of the director.
        self.stopped_by_caller = False
        # Why a stop did not bring the robot to rest (the arms not seen
        # still), or None.
        self.rest_failure: str | None = None
        self.brain_backend_withheld = spec.options.brain_backend_withheld()
        self.director_usage = Usage()
        self.vlm_usage = Usage()
        self.model_calls = 0
        self.cells: list[dict] = []
        self.progress_messages: list[str] = []
        self._cell_images: list[tuple[np.ndarray, str]] = []
        self._image_count = 0
        self._gateway: Any = None
        self._worker: WorkerHost | None = None
        self._model: ModelClient | None = None
        self._vlm: ModelClient | None = None
        self._stopped = asyncio.Event()
        self._done = asyncio.Event()
        self._stop_task: asyncio.Task | None = None
        # Set when run() starts its end: a stop then only waits for `_done`.
        self._ending = False
        # The task session: what the task is, what was last observed, what
        # the grippers hold, the last cell and the budgets (session.json).
        self.session: dict[str, Any] = {
            "task_id": self.task_id,
            "instruction": spec.task,
            "robot": spec.robot,
            "context": list(spec.context),
            "status": "pending",
            "latest_observation": None,
            "grippers": None,
            "last_cell": None,
            "budgets": {},
            "sandbox": None,
            "outcome": None,
        }

    # --- control ---------------------------------------------------------

    async def stop(self, reason: str = "stopped by the user", *, by_caller: bool = True) -> None:
        """End the task now: no new robot operation, cancel those in flight,
        stop the robot, kill the running cell, wait for still arms.
        `by_caller` says whether the caller of the task stops it. An
        unexpected exception on the way is recorded as a `stop_error` event;
        the stop counts as done either way, so the task can end."""
        if self.stop_reason is not None:
            await self._stopped.wait()
            return
        if self._ending:
            # The task is ending: it closes on its own, and its verdict stays.
            await self._done.wait()
            return
        self.stop_reason = reason
        self.stopped_by_caller = by_caller
        try:
            self.events.emit("stop_requested", reason=reason, by_caller=by_caller)
            await self._bring_to_rest(reason)
        finally:
            self._stopped.set()

    def stop_later(self, reason: str) -> None:
        """Start a stop that the caller did not ask for (the watchdog, the
        shutdown), as its own asyncio task, so that the end of what started
        it cannot cut it short."""
        if self.stop_reason is None and not self._ending and not self._done.is_set() and self._stop_task is None:
            self._stop_task = asyncio.get_running_loop().create_task(self.stop(reason, by_caller=False))

    async def _bring_to_rest(self, reason: str) -> None:
        """Cancel every robot operation, send `robot.stop`, end the worker and
        wait until the arms hold still. `robot.stop` goes out before the
        worker's end, which can take seconds (a shutdown has only its
        grace); the cancel already blocks every new operation but a stop.
        Before the gateway opened nothing goes to the robot: the task has not
        moved it. Unless the arms are seen still at the end, `rest_failure`
        says what failed."""
        problems: list[str] = []
        try:
            self.cancel_event.set()
            gateway = self._gateway
            held = gateway is not None
            if gateway is not None:
                gateway.cancel(reason)
            if held:
                try:
                    await gateway.stop_robot(reason)
                except RobotError as error:
                    self.events.emit("stop_robot_failed", outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
                    problems.append(f"robot.stop was not answered ({error.message})")
            if self._worker is not None:
                await self._worker.interrupt(reason)
            if held:
                try:
                    state = await gateway.reconcile()
                    self.events.emit("stopped", arms_still=True, state_timestamp=state.get("timestamp"))
                    problems = []
                except RobotError as error:
                    self.events.emit("stopped", arms_still=False, message=error.message)
                    problems.append(f"the arms were not seen still ({error.message})")
                    self.rest_failure = "; ".join(problems)
        except Exception as error:
            self.events.emit("stop_error", message=f"{type(error).__name__}: {error}")
            problems.append(f"the stop failed ({type(error).__name__}: {error})")
            self.rest_failure = "; ".join(problems)

    async def wait(self) -> dict:
        await self._done.wait()
        assert self.result is not None
        return self.result

    # --- budgets ---------------------------------------------------------

    def _count_call(self) -> None:
        self.model_calls += 1

    def budget_left(self) -> str | None:
        if self.started_monotonic is not None and time.monotonic() - self.started_monotonic > self.options.max_wall_s:
            return "wall time"
        if self.model_calls >= self.options.max_model_calls:
            return "model calls"
        if self._gateway is not None:
            left = self._gateway.metrics().get("robot_actions_left")
            if left is not None and left <= 0:
                return "robot actions"
        return None

    def report_time_left(self) -> float:
        """Seconds a final report may take after a round limit or a spent
        budget: none once the model-call budget is spent; else what is left
        before the wall-time watchdog (`max_wall_s` + 60 s), less 30 s for
        the final record capture."""
        if self.model_calls >= self.options.max_model_calls:
            return 0.0
        if self.started_monotonic is None:
            return float("inf")
        return self.options.max_wall_s + WATCHDOG_GRACE_S - FINAL_CAPTURE_RESERVE_S - (time.monotonic() - self.started_monotonic)

    # --- the worker's requests ---------------------------------------------

    async def _handle(self, op: str, args: dict) -> Any:
        if op == "session.show":
            return self._on_show(args)
        if op == "session.progress":
            message = str(args.get("message", ""))[:300]
            self.progress_messages.append(message)
            self.events.emit("progress", message=message)
            return None
        if op == "session.observed":
            observation = {key: args.get(key) for key in ("camera", "capture_index", "timestamp", "plane_z", "objects")}
            observation["received_s"] = round(time.monotonic() - (self.started_monotonic or time.monotonic()), 3)
            self.session["latest_observation"] = observation
            self.events.emit("observation", capture_index=observation["capture_index"], objects=len(observation.get("objects") or []))
            return None
        if op == "vlm.ask":
            return await self._on_vlm(args)
        if op == "session.capabilities":
            withheld = self.brain_backend_withheld
            return {"brain_backend": "off" if withheld else "on", "brain_backend_reason": withheld or ""}
        if self._gateway is None:
            raise RobotError(op, BLOCKED, "not_ready", "the robot gateway is not ready")
        if is_motion(op) and self.first_motion_s is None and self.started_monotonic is not None:
            self.first_motion_s = time.monotonic() - self.started_monotonic
        try:
            return await self._gateway.execute(op, args)
        except RobotError as error:
            # A stop that this task did not send (robot.stop of another
            # client, a headset or Waldo take-over) cancelled a move of it:
            # the task ends, as a brain sequence does. The task's own stop
            # sets cancel_event first, and a cell sends one call at a time.
            if is_motion(op) and error.outcome == CANCELLED and not self.cancel_event.is_set():
                self.stop_later(f"a stop that the task did not send cancelled {op}: {error.message}")
            raise

    def _on_show(self, args: dict) -> None:
        image = np.asarray(args.get("image"))
        caption = str(args.get("caption", ""))[:300]
        if image.ndim != 3 or image.dtype != np.uint8:
            raise RobotError("session.show", REFUSED, "rejected", "show needs an H x W x 3 uint8 picture")
        self._image_count += 1
        name = f"images/{self._image_count:04d}.jpg"
        Image.fromarray(image[:, :, :3]).save(self.run_dir / name, quality=88)
        self._cell_images.append((image, caption))
        self.events.emit("image", file=name, caption=caption, shape=list(image.shape))
        return None

    async def _on_vlm(self, args: dict) -> str:
        if self.model_calls >= self.options.max_model_calls:
            raise RobotError("vlm.ask", BLOCKED, "budget", "the task's model-call budget is spent")
        if self._vlm is None:
            assert self.provider is not None
            self._vlm = CountingModel(self.provider.make(self.options.vlm_model, self.options.vlm_effort), self.vlm_usage, self._count_call)
        question = str(args.get("question", ""))[:4000]
        images = [np.asarray(image) for image in args.get("images", [])][:6]
        content: list[dict] = [image_block(image, 1024) for image in images]
        content.append({"type": "text", "text": question})
        turn = await self._vlm.complete(
            system="You look at robot camera pictures and answer the question briefly and concretely. Say when the pictures do not show enough to answer.",
            messages=[{"role": "user", "content": content}],
            tools=[],
            max_tokens=2000,
        )
        self.events.emit("vlm", question=question[:500], answer=turn.text[:2000], usage=turn.usage.to_dict())
        return turn.text

    # --- cells -------------------------------------------------------------

    async def run_cell(self, code: str, *, label: str = "director") -> CellView:
        assert self._worker is not None
        self._cell_images = []
        self.events.emit("cell_start", label=label, code=code)
        result = await self._worker.run_cell(code)
        await self._settle_after_cell(result)
        await self._refresh_grippers()
        view = self._view(result)
        record = {
            "cell_id": result.cell_id,
            "label": label,
            "code": code,
            "ok": result.ok,
            "duration_s": round(result.duration_s, 3),
            "error": result.error,
            "operations": [{"op": r.op, "outcome": r.outcome, "failure_kind": r.failure_kind, "elapsed_s": round(r.elapsed_s, 3)} for r in result.requests],
            "moved_robot": view.moved_robot,
            "observed_after_motion": view.observed_after_motion,
            "worker_restarted": result.worker_restarted,
            "variables_lost": result.variables_lost,
        }
        self.cells.append(record)
        self.events.emit("cell_end", **{key: value for key, value in record.items() if key != "code"}, stdout=result.stdout[-4000:], value=result.value)
        self.session["last_cell"] = {key: record[key] for key in ("cell_id", "label", "ok", "duration_s", "error")}
        self.session["budgets"] = self._budget_text()
        self._write_session()
        return view

    async def _settle_after_cell(self, result: CellResult) -> None:
        """A cell that ended while a motion of it ran (its deadline, its end
        with a call in flight) leaves the gateway's motion locked: the
        abandoned goal got its cancel, but the robot may still move.
        Outside a stop (which does this itself), send `robot.stop` and
        reconcile, so the task's later motions run once the arms hold still.
        The cell's notes say what happened."""
        gateway = self._gateway
        if gateway is None or not getattr(gateway, "motion_locked", False):
            return
        if self.cancel_event.is_set() or getattr(gateway, "stopping", False):
            return
        lock_reason = getattr(gateway, "motion_lock_reason", "")
        self.events.emit("cell_left_motion_locked", cell_id=result.cell_id, reason=lock_reason)
        try:
            await gateway.stop_robot(f"cell {result.cell_id} ended with motion locked")
        except RobotError as error:
            self.events.emit("stop_robot_failed", outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
        try:
            await gateway.reconcile()
        except RobotError as error:
            result.notes.append(f"motion is locked ({lock_reason}); the robot was sent robot.stop but the arms did not settle: {error.message}")
            return
        result.notes.append(f"a motion of this cell was abandoned ({lock_reason}); the robot was stopped and its arms hold still, so motion is unlocked")

    async def _refresh_grippers(self) -> None:
        """The measured gripper openings after a cell, for the session."""
        gateway = self._gateway
        if gateway is None or self.cancel_event.is_set() or getattr(gateway, "stopping", False):
            return
        try:
            state = await gateway.execute("robot.state", {})
        except Exception:
            return
        grippers = state.get("grippers") if isinstance(state, dict) else None
        if isinstance(grippers, dict):
            self.session["grippers"] = {name: round(float(value), 3) for name, value in grippers.items() if isinstance(value, (int, float))}

    def _write_session(self) -> None:
        (self.run_dir / "session.json").write_text(json.dumps(self.session, indent=1, default=str))

    def _session_line(self) -> str:
        parts = []
        grippers = self.session.get("grippers")
        if grippers:
            parts.append("gripper openings now " + ", ".join(f"{name} {value:.2f}" for name, value in grippers.items()) + " (1 open, 0 closed; a closed gripper above about 0.05 holds something)")
        observation = self.session.get("latest_observation")
        if observation:
            age = (time.monotonic() - (self.started_monotonic or time.monotonic())) - float(observation.get("received_s") or 0.0)
            parts.append(f"latest observation: capture {observation.get('capture_index')}, {len(observation.get('objects') or [])} objects, {age:.0f} s ago")
        return "session: " + "; ".join(parts) if parts else ""

    def _view(self, result: CellResult) -> CellView:
        moved = False
        observed = False
        for request in result.requests:
            if is_motion(request.op) and request.outcome not in (REFUSED, BLOCKED):
                moved = True
                observed = False
            elif request.op == "robot.capture" and request.ok:
                observed = True
        lines: list[str] = []
        if result.worker_restarted or result.variables_lost:
            lines.append("NOTE: the code worker restarted before this cell; variables from earlier cells are gone (re-observe).")
        if result.stdout.strip():
            stdout = result.stdout
            if len(stdout) > 8000:
                stdout = stdout[:3000] + f"\n...[{len(stdout) - 6000} chars cut]...\n" + stdout[-3000:]
            lines.append("stdout:\n" + stdout.rstrip())
        if result.value is not None:
            lines.append(f"value: {result.value[:3000]}")
        if result.error:
            error = result.error
            traceback = str(error.get("traceback", ""))
            lines.append(f"error: {error.get('type')}: {error.get('message')}")
            if traceback:
                lines.append("traceback (last lines):\n" + traceback[-2500:])
        if result.requests:
            ops = []
            for request in result.requests[-40:]:
                if request.op in ("session.show", "session.progress"):
                    continue
                status = "ok" if request.ok else f"{request.outcome} {request.failure_kind}: {request.message[:200]}"
                ops.append(f"  {request.op} -> {status} ({request.elapsed_s:.1f} s)")
            if ops:
                lines.append(f"robot operations ({len(result.requests)}):\n" + "\n".join(ops))
        if result.stderr.strip():
            lines.append("stderr (last lines):\n" + result.stderr[-1000:])
        if result.notes:
            lines.append("notes: " + "; ".join(result.notes))
        session_line = self._session_line()
        if session_line:
            lines.append(session_line)
        lines.append(f"cell time {result.duration_s:.1f} s; budgets used: {self._budget_text()}")
        return CellView("\n".join(lines), images=list(self._cell_images), moved_robot=moved, observed_after_motion=observed, ok=result.ok)

    def _budget_text(self) -> str:
        elapsed = 0.0 if self.started_monotonic is None else time.monotonic() - self.started_monotonic
        actions = self._gateway.metrics().get("robot_actions", 0) if self._gateway else 0
        return (
            f"wall {elapsed:.0f}/{self.options.max_wall_s:.0f} s, robot actions {actions}/{self.options.max_robot_actions}, "
            f"model calls {self.model_calls}/{self.options.max_model_calls}"
        )

    # --- the task ----------------------------------------------------------

    async def run(self) -> dict:
        self.session["status"] = "running"
        self.started_monotonic = time.monotonic()
        director_result: DirectorResult | None = None
        failure: str | None = None
        refusal: str | None = None
        watchdog = asyncio.create_task(self._watch_wall_time())
        self.events.emit("task_start", task=self.spec.task, robot=self.spec.robot, started_by=self.spec.started_by, options=asdict(self.options), context=self.spec.context)
        try:
            if self.provider is None:
                raise TaskRefused(NO_PROVIDER)
            if self.require_landlock and confine.landlock_abi() is None:
                raise TaskRefused(NO_LANDLOCK)
            self._gateway = await self.open_gateway(self)
            info = await self._gateway.execute("robot.info", {})
            self.brain_backend_withheld = self.brain_backend_withheld or self._gateway.brain_backend_absent()
            if self.brain_backend_withheld is not None:
                self._gateway.brain_backend_withheld = self.brain_backend_withheld
                self.events.emit("brain_backend_withheld", reason=self.brain_backend_withheld)
            if self.cancel_event.is_set():
                raise asyncio.CancelledError
            self._worker = WorkerHost(
                self._handle,
                run_dir=self.run_dir,
                cell_timeout_s=self.options.cell_timeout_s,
                memory_limit_mb=self.options.memory_limit_mb,
                require_landlock=self.require_landlock,
            )
            await self._worker.start()
            self.session["sandbox"] = self._worker.sandbox
            self.events.emit("sandbox", **(self._worker.sandbox or {}))
            self.events.set_step("observe")
            first = await self.run_cell(f"_after_stop = {self.after_stop!r}\n" + FIRST_OBSERVATION_CELL, label="first observation")
            if self.cancel_event.is_set():
                raise asyncio.CancelledError
            model = self._model = CountingModel(self.provider.make(self.options.model, self.options.effort), self.director_usage, self._count_call)
            if self.options.mode == "direct_tools":
                director = Director(model, DirectorConfig(max_rounds=self.options.max_rounds), on_event=self._director_event, tools=direct_tools.TOOLS, translate=direct_tools.translate)
                system = direct_tools.SYSTEM
            else:
                director = Director(model, DirectorConfig(max_rounds=self.options.max_rounds), on_event=self._director_event)
                system = prompts.system_text(brain_backend_withheld=self.brain_backend_withheld)
            budgets = f"at most {self.options.max_rounds} rounds, {self.options.max_robot_actions} robot actions, {self.options.max_wall_s:.0f} s wall time"
            text = prompts.first_message(self.spec.task, info, budgets, self._context_text() + "Observation at the start (already done for you):\n" + first.text)
            first_message = [{"type": "text", "text": text}] + [block for block in self._image_blocks(first)]
            self.events.set_step("director")
            director_result = await director.run(
                system=system,
                first_message=first_message,
                run_cell=lambda code: self.run_cell(code),
                cancel=self.cancel_event,
                budget_left=self.budget_left,
                report_time_left=self.report_time_left,
            )
            # The Director gave its verdict: a stop from here on only waits for
            # the end, as the record capture moves nothing.
            self._ending = True
            if self.options.final_capture and not self.cancel_event.is_set() and director_result.outcome != "cancelled":
                self.events.set_step("record")
                try:
                    await self.run_cell(FINAL_CAPTURE_CELL, label="final record capture")
                except Exception as error:  # a record capture never changes the outcome
                    self.events.emit("final_capture_failed", message=str(error))
        except asyncio.CancelledError:
            failure = "cancelled"
        except TaskRefused as error:
            refusal = str(error)
        except RobotError as error:
            failure = f"{error.operation}: {error.outcome} {error.failure_kind}: {error.message}"
        except Exception as error:  # the record must close with the reason
            failure = f"{type(error).__name__}: {error}"
            self.events.emit("internal_error", message=failure)
        finally:
            self._ending = True
            watchdog.cancel()
            # A stop that the watchdog or the shutdown started runs to its end
            # before the task ends.
            if self._stop_task is not None:
                await asyncio.gather(self._stop_task, return_exceptions=True)
            if self.stop_reason is not None:
                await self._stopped.wait()
            elif self._gateway is not None and (failure is not None or getattr(self._gateway, "motion_locked", False)):
                # An error ended the task, or a motion may still run (a cell
                # abandoned it and the arms did not settle): the robot stops
                # before the task ends.
                why = f"the task ended with an error: {failure}" if failure is not None else "the task ended with motion locked"
                await self._bring_to_rest(why)
            await self._close()
        return self._finish(director_result, failure, refusal)

    async def refuse(self, reason: str) -> dict:
        """End the task refused before it runs (a task of the director runs
        on its robot already): nothing moved."""
        self.started_monotonic = time.monotonic()
        self.events.emit("task_start", task=self.spec.task, robot=self.spec.robot, started_by=self.spec.started_by, options=asdict(self.options), context=self.spec.context)
        return self._finish(None, None, reason)

    def _finish(self, director_result: DirectorResult | None, failure: str | None, refusal: str | None) -> dict:
        """Set the result and write the record. A record that cannot be
        written (a full disk) keeps the verdict: the result names the
        problem in `record_error`. `_done` is set in any case, so that no
        waiter hangs. An ended task keeps its spec, result, session and
        times and drops the rest: the robot gateway and its port, the
        worker, the model clients, the pictures, the cells and the events in
        memory (the run directory keeps the record)."""
        try:
            self.result = self._result(director_result, failure, refusal)
            try:
                self._write_record()
            except Exception as error:
                problem = f"{type(error).__name__}: {error}"
                log.error("task %s: the record was not written: %s", self.task_id, problem)
                self.result["record_error"] = problem
                with contextlib.suppress(Exception):
                    self.events.emit("record_failed", message=problem)
            try:
                self.events.emit("task_end", **{key: self.result[key] for key in ("outcome", "reason", "summary", "wall_s")})
                self.events.close()
            except Exception as error:
                log.error("task %s: the events were not closed: %r", self.task_id, error)
        finally:
            self._gateway = None
            self._worker = None
            self._model = None
            self._vlm = None
            self._cell_images = []
            self.cells = []
            self._done.set()
        return self.result

    def _write_record(self) -> None:
        assert self.result is not None
        (self.run_dir / "result.json").write_text(json.dumps(self.result, indent=2, default=str))
        self.session["status"] = "finished"
        self.session["outcome"] = {key: self.result[key] for key in ("outcome", "reason", "summary", "evidence")}
        self._write_session()
        self._save_candidate_policy()

    def _save_candidate_policy(self) -> None:
        """Keep the cells of a task that ended in success as a candidate
        policy: a file apart from the skills, marked unvalidated, and a line in
        `candidates/index.jsonl` of the runs directory. A candidate is never
        loaded on its own; one rollout does not validate it."""
        if self.result is None or self.result["outcome"] != "success":
            return
        cells = [cell for cell in self.cells if cell["label"] == "director" and cell["ok"]]
        if not cells:
            return
        header = [
            "# Candidate policy (unvalidated): the cells of one successful task.",
            f"# task_id: {self.task_id}",
            f"# instruction: {self.spec.task}",
            f"# robot: {self.spec.robot}; mode: {self.options.mode}; model: {self.options.model}",
            f"# Task director verdict: {self.result['outcome']} ({self.result['reason']}); no independent judgement recorded here.",
            "",
        ]
        body = []
        for cell in cells:
            body.append(f"# --- cell {cell['cell_id']} ({cell['duration_s']} s)")
            body.append(cell["code"].rstrip())
            body.append("")
        path = self.run_dir / "candidate_policy.py"
        path.write_text("\n".join(header + body))
        index = self.run_dir.parent / "candidates" / "index.jsonl"
        index.parent.mkdir(parents=True, exist_ok=True)
        with open(index, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"task_id": self.task_id, "instruction": self.spec.task, "outcome": self.result["outcome"], "file": str(path), "cells": len(cells), "status": "candidate"}) + "\n")

    def _context_text(self) -> str:
        if not self.spec.context:
            return ""
        turns = "\n".join(f"- {line}" for line in self.spec.context[-12:])
        return f"Earlier in this conversation (the world may have changed since; trust only fresh observations):\n{turns}\n\n"

    def _image_blocks(self, view: CellView) -> list[dict]:
        blocks: list[dict] = []
        for image, caption in view.images[-2:]:
            blocks.append({"type": "text", "text": f"Image: {caption}"})
            blocks.append(image_block(image, 1024))
        return blocks

    def _director_event(self, kind: str, fields: dict) -> None:
        self.events.emit(kind, **fields)

    async def _watch_wall_time(self) -> None:
        # The Director checks the budget between rounds; this ends a task whose
        # cell or model call runs past the wall time, with a grace period.
        await asyncio.sleep(self.options.max_wall_s + WATCHDOG_GRACE_S)
        self.stop_later("the task's wall time ran out")

    async def _close(self) -> None:
        if self._worker is not None:
            try:
                await self._worker.stop()
            except Exception as error:
                self.events.emit("worker_stop_failed", message=str(error))
        if self._gateway is not None:
            try:
                await self._gateway.close()
            except Exception as error:
                self.events.emit("gateway_close_failed", message=str(error))
        for client in (self._model, self._vlm):
            if client is not None:
                try:
                    await client.aclose()
                except Exception as error:
                    self.events.emit("model_close_failed", message=str(error))

    def _result(self, director: DirectorResult | None, failure: str | None, refusal: str | None = None) -> dict:
        wall_s = time.monotonic() - (self.started_monotonic or time.monotonic())
        if refusal is not None:
            outcome, reason = "refused", refusal
            summary = "The director did not move the robot: " + refusal
        elif self.stop_reason is not None:
            outcome, reason = "cancelled", f"stopped: {self.stop_reason}"
            summary = director.summary if director and director.outcome != "cancelled" else "The task was stopped before it finished."
        elif director is not None:
            outcome, reason, summary = director.outcome, director.reason, director.summary
        else:
            outcome, reason, summary = "error", failure or "unknown", "The director could not run the task: " + (failure or "unknown error")
        usage = Usage()
        usage.add(self.director_usage)
        usage.add(self.vlm_usage)
        director_cost = self.director_usage.cost_usd(self.options.model)
        vlm_cost = self.vlm_usage.cost_usd(self.options.vlm_model)
        metrics = self._gateway.metrics() if self._gateway else {}
        return {
            "task_id": self.task_id,
            "task": self.spec.task,
            "robot": self.spec.robot,
            "started_by": self.spec.started_by,
            "outcome": outcome,
            "reason": reason,
            "summary": summary,
            "evidence": director.evidence if director else "",
            "stopped_by_caller": self.stopped_by_caller if self.stop_reason is not None else None,
            "rest_failure": self.rest_failure,
            # Whether the task got the after-stop warning at its first look.
            "after_stop": self.after_stop,
            "started_at": self.started_at,
            "ended_at": now_iso(),
            "wall_s": round(wall_s, 3),
            "time_to_first_motion_s": None if self.first_motion_s is None else round(self.first_motion_s, 3),
            "rounds": director.rounds if director else 0,
            "round_seconds": [round(value, 3) for value in director.round_seconds] if director else [],
            "cells": len(self.cells),
            "cell_failures": sum(1 for cell in self.cells if not cell["ok"]),
            "model": {
                "provider": self.provider.name if self.provider else None,
                "director_model": self.options.model,
                "director_effort": self.options.effort,
                "served_model": director.model if director else None,
                "vlm_model": self.options.vlm_model,
                "calls": self.model_calls,
                "director_usage": self.director_usage.to_dict(),
                "vlm_usage": self.vlm_usage.to_dict(),
                "cost_usd": None if director_cost is None else round(director_cost + (vlm_cost or 0.0), 4),
            },
            "gateway": metrics,
            "sandbox": self._worker.sandbox if self._worker else None,
            "worker_restarts": self._worker.restarts if self._worker else 0,
            "progress": self.progress_messages,
            "options": asdict(self.options),
            "brain_backend": {"setting": self.options.brain_backend, "withheld_reason": self.brain_backend_withheld},
            "context": self.spec.context,
            "run_dir": str(self.run_dir),
        }
