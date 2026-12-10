"""One task from a user sentence to a reported outcome.

`TaskRun` owns the parts of one task: the robot gateway (the only path to the
robot), the isolated code worker, the Director and the run record. The order:

1. read the robot's description, take the robot's lease through the stack's
   `brain_lease` node when the service has its URL (a lease held by another
   client ends the task refused, before any motion), and start the worker;
2. a first observation cell (arms out of the view, chest RGB-D, the table-top
   scene) whose picture and table open the Director's conversation;
3. the Director's loop of cells until it finishes, a budget is spent, or a
   stop arrives;
4. a last chest capture kept as evidence in the record (not a judgement);
5. `result.json` next to `events.jsonl` in the run directory.

A stop (`TaskRun.stop`) blocks new robot operations, cancels the ones in
flight, ends the cell by killing the worker, sends `robot.stop` and waits
until the arms hold still. A lease that ends under the task (a halt, a lost
lease node) stops the task. The lease is released on every terminal path,
after the robot stopped. The product service and the evaluator both run
tasks through this class.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from PIL import Image

from brainlib.errors import BLOCKED, FAILED, REFUSED, RobotError

from . import direct_tools, prompts
from .director import CellView, Director, DirectorConfig, DirectorResult, image_block
from .events import EventLog
from .gateway import OPERATIONS, GatewayLimits, RobotGateway
from .lease import DEFAULT_RENEW_PERIOD_S, DEFAULT_TTL_S, LeaseClient, LeaseError, TaskLease
from .mcp import McpClient
from .model import ModelClient, ModelTurn, Usage, make_model
from .sandbox.host import CellResult, WorkerHost

DEFAULT_ROBOT_ENDPOINT = "http://127.0.0.1:8900/robot_control/v1/mcp"
# The deployment setting of the robot's existing Peppy brain backend.
BRAIN_BACKEND_ENV = "INTELLIGENCE_BRAIN_BACKEND"
BRAIN_BACKEND_REASON_ENV = "INTELLIGENCE_BRAIN_BACKEND_REASON"
BRAIN_BACKEND_SETTINGS = ("on", "off")
DEFAULT_BRAIN_BACKEND_REASON = f"the deployment turned it off ({BRAIN_BACKEND_ENV}=off)"
# The watchdog ends a task this long after its wall time (a cell or model call
# that runs past it); a final report leaves room for the final record capture.
WATCHDOG_GRACE_S = 60.0
FINAL_CAPTURE_RESERVE_S = 30.0

FIRST_OBSERVATION_CELL = """\
from brainlib import policies
try:
    _stale = skills.clear_planning_scene()
    if _stale:
        print(f"removed {len(_stale)} object(s) an earlier task left in the planner's scene")
except Exception as error:
    print(f"could not clear the planner's scene: {type(error).__name__}: {error}")
try:
    obs = skills.observe(caption="chest camera at the start of the task")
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
    provider: str = "anthropic"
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
    # manual leaves it out and the gateway refuses it. The service and the
    # CLI take the default from INTELLIGENCE_BRAIN_BACKEND and the reason
    # from INTELLIGENCE_BRAIN_BACKEND_REASON.
    brain_backend: str = "on"
    brain_backend_reason: str = ""

    def brain_backend_withheld(self) -> str | None:
        """Why the brain backend is withheld, or None when it is offered."""
        if self.brain_backend == "on":
            return None
        return self.brain_backend_reason.strip() or DEFAULT_BRAIN_BACKEND_REASON

    @classmethod
    def from_dict(cls, data: dict | None) -> "TaskOptions":
        options = cls()
        for key, value in (data or {}).items():
            if not hasattr(options, key):
                raise ValueError(f"unknown task option {key!r}")
            setattr(options, key, type(getattr(options, key))(value))
        if options.mode not in ("cap", "direct_tools"):
            raise ValueError(f"mode must be cap or direct_tools, not {options.mode!r}")
        options.brain_backend = options.brain_backend.strip().lower()
        if options.brain_backend not in BRAIN_BACKEND_SETTINGS:
            raise ValueError(f"brain_backend must be on or off, not {options.brain_backend!r}")
        return options


def options_from_env(environ: Mapping[str, str] | None = None) -> dict:
    """The task options a deployment sets through the environment of the
    service or the CLI: INTELLIGENCE_BRAIN_BACKEND ("on" or "off") and
    INTELLIGENCE_BRAIN_BACKEND_REASON. Unset variables set nothing."""
    environ = os.environ if environ is None else environ
    options: dict = {}
    if environ.get(BRAIN_BACKEND_ENV, "").strip():
        options["brain_backend"] = environ[BRAIN_BACKEND_ENV].strip().lower()
    if environ.get(BRAIN_BACKEND_REASON_ENV, "").strip():
        options["brain_backend_reason"] = environ[BRAIN_BACKEND_REASON_ENV].strip()
    return options


@dataclass
class TaskSpec:
    task: str
    robot: str = "alpha"
    # Earlier turns of the same conversation, oldest first: short texts such
    # as "user: put the apple on the plate / brain: success, the apple is on the plate".
    context: list[str] = field(default_factory=list)
    options: TaskOptions = field(default_factory=TaskOptions)
    # Who asked: "studio-chat", "cli", "evaluation".
    origin: str = "cli"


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


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class TaskRefused(Exception):
    """The task cannot start on the robot (its lease is held by another
    client, or the lease node does not answer): it ends refused, before any
    motion."""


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
        robot_endpoint: str = DEFAULT_ROBOT_ENDPOINT,
        task_id: str | None = None,
        model_factory: Callable[[str, str, str], ModelClient] = make_model,
        sif: str | Path | None = None,
        gateway_factory: Callable[["TaskRun"], Any] | None = None,
        lease_url: str | None = None,
        lease_token: str | None = None,
        lease_ttl_s: float = DEFAULT_TTL_S,
        lease_renew_period_s: float = DEFAULT_RENEW_PERIOD_S,
    ):
        """`gateway_factory(run)` builds the robot gateway (tests pass a fake);
        by default a `RobotGateway` over the robot's MCP endpoint. With
        `lease_url`, the URL of the stack's `brain_lease` node, the task holds
        the robot's lease from before its first motion to its end."""
        self.spec = spec
        self.options = spec.options
        self.task_id = task_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        self.run_dir = Path(runs_root) / self.task_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "images").mkdir(exist_ok=True)
        self.events = EventLog(self.run_dir / "events.jsonl", task_id=self.task_id)
        self.robot_endpoint = robot_endpoint
        self.model_factory = model_factory
        self.sif = sif
        self.gateway_factory = gateway_factory
        self.lease_url = lease_url or None
        self.lease_token = lease_token or None
        self.lease_ttl_s = lease_ttl_s
        self.lease_renew_period_s = lease_renew_period_s
        self._lease: TaskLease | None = None
        self.lease_record: dict[str, Any] = {"url": self.lease_url, "name": None, "acquired": False, "released": None, "lost": None, "refusal": None}
        self.status = "pending"
        self.result: dict | None = None
        self.started_monotonic: float | None = None
        self.first_motion_s: float | None = None
        self.cancel_event = asyncio.Event()
        self.stop_reason: str | None = None
        self.director_usage = Usage()
        self.vlm_usage = Usage()
        self.model_calls = 0
        self.cells: list[dict] = []
        self.progress_messages: list[str] = []
        self._cell_images: list[tuple[np.ndarray, str]] = []
        self._image_count = 0
        self._mcp: McpClient | None = None
        self._gateway: RobotGateway | None = None
        self._worker: WorkerHost | None = None
        self._vlm: ModelClient | None = None
        self._stopped = asyncio.Event()
        self._done = asyncio.Event()
        self._stop_task: asyncio.Task | None = None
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
            "outcome": None,
        }

    # --- control ---------------------------------------------------------

    async def stop(self, reason: str = "stopped by the user") -> None:
        """End the task now: no new robot operation, cancel those in flight,
        kill the running cell, stop the robot, wait for still arms. An
        unexpected exception on the way is recorded as a `stop_error` event;
        the stop counts as done either way, so the task can end."""
        if self.stop_reason is not None:
            await self._stopped.wait()
            return
        self.stop_reason = reason
        self.status = "stopping"
        try:
            self.events.emit("stop_requested", reason=reason)
            self.cancel_event.set()
            gateway = self._gateway
            if gateway is not None:
                gateway.cancel(reason)
            if self._worker is not None:
                await self._worker.interrupt(reason)
            if gateway is not None:
                try:
                    await gateway.stop_robot(reason)
                except RobotError as error:
                    self.events.emit("stop_robot_failed", outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
                try:
                    state = await gateway.reconcile()
                    self.events.emit("stopped", arms_still=True, state_timestamp=state.get("timestamp"))
                except RobotError as error:
                    self.events.emit("stopped", arms_still=False, message=error.message)
        except Exception as error:
            self.events.emit("stop_error", message=f"{type(error).__name__}: {error}")
        finally:
            self._stopped.set()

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
            withheld = self.options.brain_backend_withheld()
            return {"brain_backend": "off" if withheld else "on", "brain_backend_reason": withheld or ""}
        if self._gateway is None:
            raise RobotError(op, BLOCKED, "not_ready", "the robot gateway is not ready")
        if is_motion(op) and self.first_motion_s is None and self.started_monotonic is not None:
            self.first_motion_s = time.monotonic() - self.started_monotonic
        return await self._gateway.execute(op, args)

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
            self._vlm = CountingModel(self.model_factory(self.options.provider, self.options.vlm_model, self.options.vlm_effort), self.vlm_usage, self._count_call)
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
        abandoned MCP task got `tasks/cancel`, but the robot may still move.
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
        self.status = "running"
        self.session["status"] = "running"
        self.started_monotonic = time.monotonic()
        started_at = now_iso()
        director_result: DirectorResult | None = None
        failure: str | None = None
        refusal: str | None = None
        watchdog = asyncio.create_task(self._watch_wall_time())
        self.events.emit("task_start", task=self.spec.task, robot=self.spec.robot, origin=self.spec.origin, options=asdict(self.options), context=self.spec.context)
        try:
            withheld = self.options.brain_backend_withheld()
            if withheld is not None:
                self.events.emit("brain_backend_withheld", reason=withheld)
            if self.gateway_factory is not None:
                self._gateway = self.gateway_factory(self)
                if withheld is not None and hasattr(self._gateway, "brain_backend_withheld"):
                    self._gateway.brain_backend_withheld = withheld
            else:
                self._mcp = McpClient(self.robot_endpoint)
                limits = GatewayLimits(max_robot_actions=self.options.max_robot_actions)
                self._gateway = RobotGateway(self._mcp, self.spec.robot, self.events, limits, brain_backend_withheld=withheld)
            info = await self._gateway.execute("robot.info", {})
            await self._acquire_lease()
            self._worker = WorkerHost(
                self._handle,
                run_dir=self.run_dir,
                cell_timeout_s=self.options.cell_timeout_s,
                memory_limit_mb=self.options.memory_limit_mb,
                sif=self.sif,
            )
            await self._worker.start()
            self.events.set_step("observe")
            first = await self.run_cell(FIRST_OBSERVATION_CELL, label="first observation")
            if self.cancel_event.is_set():
                raise asyncio.CancelledError
            model = CountingModel(self.model_factory(self.options.provider, self.options.model, self.options.effort), self.director_usage, self._count_call)
            if self.options.mode == "direct_tools":
                director = Director(model, DirectorConfig(max_rounds=self.options.max_rounds), on_event=self._director_event, tools=direct_tools.TOOLS, translate=direct_tools.translate)
                system = direct_tools.SYSTEM
            else:
                director = Director(model, DirectorConfig(max_rounds=self.options.max_rounds), on_event=self._director_event)
                system = prompts.system_text(brain_backend_withheld=withheld)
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
            watchdog.cancel()
            # A stop that the lease watch or the watchdog started runs to its
            # end before the lease is released.
            if self._stop_task is not None:
                await asyncio.gather(self._stop_task, return_exceptions=True)
            if self.stop_reason is not None:
                await self._stopped.wait()
            await self._release_lease()
            await self._close()
        self.result = self._result(director_result, failure, started_at, refusal)
        (self.run_dir / "result.json").write_text(json.dumps(self.result, indent=2, default=str))
        self.session["status"] = "finished"
        self.session["outcome"] = {key: self.result[key] for key in ("outcome", "reason", "summary", "evidence")}
        self._write_session()
        self._save_candidate_policy()
        self.events.emit("task_end", **{key: self.result[key] for key in ("outcome", "reason", "summary", "wall_s")})
        self.events.close()
        self.status = "finished"
        self._done.set()
        return self.result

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
            f"# Brain verdict: {self.result['outcome']} ({self.result['reason']}); no independent judgement recorded here.",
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
        if not self._done.is_set():
            # Its own task: cancelling the watchdog must not cut a stop short.
            self._stop_task = asyncio.create_task(self.stop("the task's wall time ran out"))

    # --- the robot's lease ----------------------------------------------------

    async def _acquire_lease(self) -> None:
        """Take the robot's lease for the task through the `brain_lease` node,
        before any motion; a refusal ends the task refused."""
        if self.lease_url is None:
            return
        client = LeaseClient(self.lease_url, token=self.lease_token)
        self._lease = TaskLease.for_task(client, self.spec.robot, self.task_id, ttl_s=self.lease_ttl_s, renew_period_s=self.lease_renew_period_s)
        self.lease_record["name"] = self._lease.name
        try:
            lease = await self._lease.acquire()
        except LeaseError as error:
            self.lease_record["refusal"] = {"code": error.code, "kind": error.kind, "message": error.message}
            self.events.emit("lease_refused", robot=self.spec.robot, name=self._lease.name, code=error.code, failure_kind=error.kind, message=error.message)
            raise TaskRefused(f"lease: {error.message}") from None
        self.lease_record["acquired"] = True
        self.events.emit(
            "lease_acquired",
            robot=self.spec.robot,
            name=self._lease.name,
            holder=lease.get("holder"),
            open=lease.get("open"),
            ttl_s=lease.get("ttl_s"),
            url=self.lease_url,
        )
        self._lease.watch(self._on_lease_lost)

    async def _on_lease_lost(self, reason: str) -> None:
        """The lease ended under the running task: stop the task (its own
        asyncio task, so that the end of the lease watch cannot cut it short)."""
        self.lease_record["lost"] = reason
        self.events.emit("lease_lost", robot=self.spec.robot, name=self._lease.name if self._lease else None, reason=reason)
        if self.stop_reason is None and not self._done.is_set():
            self._stop_task = asyncio.create_task(self.stop(f"the robot lease was lost: {reason}"))

    async def _release_lease(self) -> None:
        lease, self._lease = self._lease, None
        if lease is None:
            return
        try:
            released = await lease.release()
            self.lease_record["released"] = bool(released.get("released"))
            self.events.emit("lease_released", robot=self.spec.robot, name=lease.name, released=bool(released.get("released")), reason=released.get("reason"))
        except LeaseError as error:
            self.lease_record["released"] = False
            self.events.emit("lease_released", robot=self.spec.robot, name=lease.name, released=False, reason=error.message)
        except Exception as error:  # the record must say why; the node's time to live ends the lease
            self.lease_record["released"] = False
            self.events.emit("lease_released", robot=self.spec.robot, name=lease.name, released=False, reason=f"{type(error).__name__}: {error}")
        finally:
            await lease.client.aclose()

    async def _close(self) -> None:
        if self._worker is not None:
            try:
                await self._worker.stop()
            except Exception as error:
                self.events.emit("worker_stop_failed", message=str(error))
        if self._mcp is not None:
            await self._mcp.aclose()

    def _result(self, director: DirectorResult | None, failure: str | None, started_at: str, refusal: str | None = None) -> dict:
        wall_s = time.monotonic() - (self.started_monotonic or time.monotonic())
        if refusal is not None:
            outcome, reason = "refused", refusal
            summary = "The Brain did not move the robot: it could not hold the robot's lease. " + refusal
        elif self.stop_reason is not None:
            outcome, reason = "cancelled", f"stopped: {self.stop_reason}"
            summary = director.summary if director and director.outcome != "cancelled" else "The task was stopped before it finished."
        elif director is not None:
            outcome, reason, summary = director.outcome, director.reason, director.summary
        else:
            outcome, reason, summary = "error", failure or "unknown", "The Brain could not run the task: " + (failure or "unknown error")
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
            "origin": self.spec.origin,
            "outcome": outcome,
            "reason": reason,
            "summary": summary,
            "evidence": director.evidence if director else "",
            "started_at": started_at,
            "ended_at": now_iso(),
            "wall_s": round(wall_s, 3),
            "time_to_first_motion_s": None if self.first_motion_s is None else round(self.first_motion_s, 3),
            "rounds": director.rounds if director else 0,
            "round_seconds": [round(value, 3) for value in director.round_seconds] if director else [],
            "cells": len(self.cells),
            "cell_failures": sum(1 for cell in self.cells if not cell["ok"]),
            "model": {
                "provider": self.options.provider,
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
            "lease": dict(self.lease_record),
            "worker_restarts": self._worker.restarts if self._worker else 0,
            "progress": self.progress_messages,
            "options": asdict(self.options),
            "brain_backend": {"setting": self.options.brain_backend, "withheld_reason": self.options.brain_backend_withheld()},
            "context": self.spec.context,
            "run_dir": str(self.run_dir),
        }
