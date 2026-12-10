"""The trusted gateway between a task's cells and one robot.

`RobotGateway` exposes the allowlisted operations of the README's table for
the one robot it was made for. Every operation validates its arguments, is
admitted against the task's control state (stopping, motion lock, action
budget), runs through the native port of the robot (`robot.RobotPort`), which
calls the members of the robot's contracts, is recorded in the task's event
log and counted in its metrics, and either returns plain values or raises a
`RobotError` that keeps the robot's own outcome.

Control:
- `cancel()` (callable from any thread) puts the gateway in the stopping
  state: every goal in flight gets its cancel, new operations are blocked
  `stopping`, and motion stays locked until `reconcile()`.
- A motion whose end cannot be established (its goal was lost) locks motion:
  motions fail blocked `motion_locked` until `reconcile()` sees the arms hold
  still.
- The robot's existing Peppy brain backend (`brain.*`) is withheld when the
  task's options withhold it, and each `brain.*` operation is refused when
  the robot implements no contract that serves it.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import numpy as np

from brainlib.errors import BLOCKED, CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError, brain_backend_withheld
from brainlib.frame import Frame, Intrinsics

from .events import EventLog
from .robot import GoalLost, RobotPort, capture_index, decode_color, decode_depth

log = logging.getLogger(__name__)

# The settle values the robots' endpoint names as usual for every arm move.
SETTLE_POSITION_TOLERANCE_M = 0.02
SETTLE_ORIENTATION_TOLERANCE_RAD = 0.15
SETTLE_TIMEOUT_S = 2.0
SETTLE_JOINT_TOLERANCE_RAD = 0.05
# The planned move's goal tolerances, planner and planning time.
PLAN_POSITION_TOLERANCE_M = 0.005
PLAN_ORIENTATION_TOLERANCE_RAD = 0.05
PLANNER = "rrt_connect"
REFINER = "none"
PLANNING_TIME_S = 1.0
# The planned joint move's goal tolerance per joint and planning time.
PLAN_JOINT_TOLERANCE_RAD = 0.01
PLAN_JOINTS_TIME_S = 3.0
PLANNERS = ("rrt_connect", "rrt_star")
# A line check passes when its lines are covered to this share.
LINE_REACHED_FRACTION = 0.999
REFINERS = ("none", "chomp")
FREE_AXES = ("none", "x", "y", "z")
# The endpoint takes move durations up to 60 s.
MAX_DURATION_S = 60.0
# A coordinate farther than this from the robot frame's origin is a mistake.
MAX_COORDINATE_M = 5.0
# How far past a joint limit a joint target may lie (the endpoint's own rule).
JOINT_LIMIT_SLACK_RAD = 0.001
# The lookup wait of a capture's transform at its capture time.
CAPTURE_TRANSFORM_TIMEOUT_S = 0.5


@dataclass
class GatewayLimits:
    """The budgets and deadlines one task's gateway enforces."""

    # Robot actions: every move, gripper move and brain manipulation sent.
    max_robot_actions: int | None = 200
    # The longest any one operation may take, a planned move's plan and run
    # together; an action task still running then is cancelled.
    operation_deadline_s: float = 120.0
    # Re-reads of the lower-index stream before a colour and depth pair with
    # one capture index is given up.
    capture_sync_attempts: int = 4
    # Reads before a capture newer than `after` is given up.
    capture_after_attempts: int = 8
    # Reconciliation: two limb_state reads at least this far apart whose arm
    # joints differ by less than the tolerance; at most `reconcile_attempts`.
    reconcile_interval_s: float = 0.5
    reconcile_tolerance_rad: float = 1e-3
    reconcile_attempts: int = 12


@dataclass(frozen=True)
class OpSpec:
    # "read", "motion" (a counted robot action that moves), "write" (changes
    # the robot's state without motion), "control" (allowed while stopping).
    kind: str
    method: str
    # True when the operation needs `robot.info` loaded to validate names.
    needs_info: bool = True

    @property
    def motion(self) -> bool:
        return self.kind == "motion"


OPERATIONS: dict[str, OpSpec] = {
    "robot.info": OpSpec("read", "info", needs_info=False),
    "robot.state": OpSpec("read", "state"),
    "robot.capture": OpSpec("read", "capture"),
    "robot.lookup_transform": OpSpec("read", "lookup_transform"),
    "robot.describe_workspace": OpSpec("read", "describe_workspace"),
    "robot.check_positions": OpSpec("read", "check_positions"),
    "robot.check_arm_move": OpSpec("read", "check_arm_move"),
    "robot.plan_arm_move": OpSpec("read", "plan_arm_move"),
    "robot.check_line": OpSpec("read", "check_line"),
    "robot.check_joint_path": OpSpec("read", "check_joint_path"),
    "robot.move_arm": OpSpec("motion", "move_arm"),
    "robot.move_arm_planned": OpSpec("motion", "move_arm_planned"),
    "robot.move_arm_planned_joints": OpSpec("motion", "move_arm_planned_joints"),
    "robot.move_arm_joints": OpSpec("motion", "move_arm_joints"),
    "robot.move_gripper": OpSpec("motion", "move_gripper"),
    "robot.move_to_ready": OpSpec("motion", "move_to_ready"),
    "robot.move_to_home": OpSpec("motion", "move_to_home"),
    "robot.stop": OpSpec("control", "stop_robot", needs_info=False),
    "planner.get_planning_scene": OpSpec("read", "_passthrough"),
    "planner.apply_collision_objects": OpSpec("write", "_passthrough"),
    "planner.apply_attached_collision_object": OpSpec("write", "_passthrough"),
    "planner.set_allowed_collision": OpSpec("write", "_passthrough"),
    "planner.clear_occupancy_map": OpSpec("write", "_passthrough"),
    "brain.scan_items": OpSpec("read", "_passthrough"),
    "brain.identify_item": OpSpec("read", "_passthrough"),
    "brain.grab_item": OpSpec("motion", "_passthrough"),
    "brain.place_item": OpSpec("motion", "_passthrough"),
    "brain.drop_item": OpSpec("motion", "_passthrough"),
    "brain.get_state": OpSpec("read", "_passthrough"),
    "brain.forget": OpSpec("write", "_passthrough"),
    "brain.abort": OpSpec("control", "_passthrough", needs_info=False),
}

# Defaults the gateway fills into a passthrough call's arguments.
PASSTHROUGH_DEFAULTS: dict[str, dict[str, Any]] = {
    "brain.scan_items": {"timeout_s": 0.0},
    "brain.identify_item": {"description": "", "timeout_s": 0.0},
    "brain.grab_item": {"gripper_name": "", "item_id": "", "max_effort": 0.0},
    "brain.place_item": {"gripper_name": ""},
    "brain.drop_item": {"gripper_name": ""},
    "brain.abort": {"reason": ""},
}
# Brain operations whose result reports `success`.
BRAIN_SUCCESS_OPS = frozenset({"brain.grab_item", "brain.place_item", "brain.drop_item", "brain.abort"})
# The contract member each passthrough operation calls.
PASSTHROUGH_MEMBERS: dict[str, tuple[str, str]] = {
    "planner.get_planning_scene": ("motion_planning", "get_planning_scene"),
    "planner.apply_collision_objects": ("motion_planning", "apply_collision_objects"),
    "planner.apply_attached_collision_object": ("motion_planning", "apply_attached_collision_object"),
    "planner.set_allowed_collision": ("motion_planning", "set_allowed_collision"),
    "planner.clear_occupancy_map": ("motion_planning", "clear_occupancy_map"),
    "brain.scan_items": ("item_perception", "scan_items"),
    "brain.identify_item": ("item_perception", "identify_item"),
    "brain.grab_item": ("item_manipulation", "grab_item"),
    "brain.place_item": ("item_manipulation", "place_item"),
    "brain.drop_item": ("item_manipulation", "drop_item"),
    "brain.get_state": ("item_manipulation", "get_state"),
    "brain.forget": ("brain_model", "forget"),
    "brain.abort": ("item_manipulation", "abort"),
}
# The contracts of the robot's existing Peppy brain backend.
BRAIN_CONTRACTS = ("item_perception", "item_manipulation")


# --- Value checks ------------------------------------------------------------


class _Invalid(Exception):
    """An argument the gateway does not send."""


def _number(name: str, value: Any, *, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise _Invalid(f"`{name}` must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise _Invalid(f"`{name}` must be finite, not {number}")
    if low is not None and number < low:
        raise _Invalid(f"`{name}` must be at least {low}, not {number}")
    if high is not None and number > high:
        raise _Invalid(f"`{name}` must be at most {high}, not {number}")
    return number


def _vector(name: str, value: Any, length: int) -> list[float]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise _Invalid(f"`{name}` must be a list of {length} numbers")
    return [_number(f"{name}[{index}]", item) for index, item in enumerate(value)]


def _position(name: str, value: Any) -> list[float]:
    position = _vector(name, value, 3)
    if any(abs(coordinate) > MAX_COORDINATE_M for coordinate in position):
        raise _Invalid(f"`{name}` {position} lies more than {MAX_COORDINATE_M} m from the robot frame's origin")
    return position


def _quaternion(name: str, value: Any) -> list[float]:
    quaternion = _vector(name, value, 4)
    norm = math.sqrt(sum(item * item for item in quaternion))
    if norm < 1e-6:
        raise _Invalid(f"`{name}` must be a unit quaternion [x, y, z, w], not a zero vector")
    return [item / norm for item in quaternion]


def _string(name: str, value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise _Invalid(f"`{name}` must be a {'string' if allow_empty else 'non-empty string'}")
    return value


def _boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise _Invalid(f"`{name}` must be true or false")
    return value


def _choice(name: str, value: Any, choices: tuple[str, ...] | list[str]) -> str:
    if value not in choices:
        raise _Invalid(f"`{name}` must be one of {', '.join(map(str, choices))}, not {value!r}")
    return value


_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2})[Tt ](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|z|[+-]\d{2}:\d{2})$")


def time_ns(value: str) -> int:
    """An RFC 3339 time as integer nanoseconds since the epoch, keeping every
    fractional digit up to nanoseconds."""
    match = _TIME.match(value.strip()) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"not an RFC 3339 time: {value!r}")
    date, clock, fraction, offset = match.groups()
    offset = "+00:00" if offset in ("Z", "z") else offset
    whole = datetime.fromisoformat(f"{date}T{clock}{offset}").astimezone(timezone.utc)
    nanos = int((fraction or "0")[:9].ljust(9, "0"))
    return int(whole.timestamp()) * 1_000_000_000 + nanos


def transform_matrix(position: list[float], orientation: list[float]) -> np.ndarray:
    """4 x 4 transform with p_target = R p_source + t, from a position and a
    unit quaternion [x, y, z, w]."""
    x, y, z, w = np.asarray(orientation, dtype=np.float64) / np.linalg.norm(orientation)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


# The JSON schema of each scalar type of a contract's message format.
_SCALAR_SCHEMAS: dict[str, dict] = {
    "bool": {"type": "boolean"},
    "string": {"type": "string"},
    "time": {"type": "string"},
    "bytes": {"type": "string"},
    "f32": {"type": "number"},
    "f64": {"type": "number"},
    # 64-bit integers travel as decimal strings.
    "u64": {"type": "string"},
    "i64": {"type": "string"},
    **{f"u{bits}": {"type": "integer", "minimum": 0, "maximum": 2**bits - 1} for bits in (8, 16, 32)},
    **{f"i{bits}": {"type": "integer", "minimum": -(2 ** (bits - 1)), "maximum": 2 ** (bits - 1) - 1} for bits in (8, 16, 32)},
}


def contract_schema(format: Any) -> dict:
    """The JSON schema that `validate_schema` reads of a contract's message
    format: an object of its fields, each required unless `$optional`, and no
    other field."""
    if isinstance(format, str):
        return dict(_SCALAR_SCHEMAS.get(format, {}))
    if not isinstance(format, dict):
        return {}
    kind = format.get("$type", "object")
    if kind == "array":
        schema: dict = {"type": "array", "items": contract_schema(format.get("$items"))}
        if "$length" in format:
            schema["minItems"] = schema["maxItems"] = format["$length"]
        return schema
    if kind != "object":
        schema = contract_schema(kind)
        if "$enum" in format:
            schema["enum"] = list(format["$enum"])
        return schema
    fields = {key: value for key, value in format.items() if not key.startswith("$")}
    return {
        "type": "object",
        "properties": {key: contract_schema(value) for key, value in fields.items()},
        "required": [key for key, value in fields.items() if not (isinstance(value, dict) and value.get("$optional"))],
        "additionalProperties": False,
    }


def validate_schema(value: Any, schema: dict, path: str) -> Any:
    """`value` checked against a JSON schema (the subset `contract_schema`
    gives: types, properties, required, additionalProperties, items, bounds,
    enums), numbers finite and orientations normalised. Returns the checked
    value."""
    kinds = schema.get("type")
    kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
    if "orientation" in path.rsplit(".", 1)[-1] and isinstance(value, (list, tuple)) and len(value) == 4:
        return _quaternion(path, value)
    if not kinds:
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if "object" in kinds and isinstance(value, dict):
        properties = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                raise _Invalid(f"`{path}.{key}` is required" if path else f"`{key}` is required")
        checked = {}
        for key, item in value.items():
            name = f"{path}.{key}" if path else key
            if key not in properties:
                if schema.get("additionalProperties") is False:
                    raise _Invalid(f"`{name}` is not an argument of this operation; it takes {', '.join(properties) or 'none'}")
                checked[key] = item
                continue
            checked[key] = validate_schema(item, properties[key], name)
        return checked
    if "array" in kinds and isinstance(value, (list, tuple)):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise _Invalid(f"`{path}` needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise _Invalid(f"`{path}` takes at most {schema['maxItems']} items")
        items = schema.get("items") or {}
        return [validate_schema(item, items, f"{path}[{index}]") for index, item in enumerate(value)]
    if ("number" in kinds or "integer" in kinds) and not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating)):
        number = _number(path, value, low=schema.get("minimum"), high=schema.get("maximum"))
        if "integer" in kinds and "number" not in kinds:
            if number != int(number):
                raise _Invalid(f"`{path}` must be an integer")
            return int(number)
        return number
    if "string" in kinds and isinstance(value, str):
        if "enum" in schema and value not in schema["enum"]:
            raise _Invalid(f"`{path}` must be one of {', '.join(schema['enum'])}, not {value!r}")
        return value
    if "boolean" in kinds and isinstance(value, bool):
        return value
    if "null" in kinds and value is None:
        return None
    raise _Invalid(f"`{path}` must be {' or '.join(kinds)}, not {type(value).__name__}")


# --- The gateway ---------------------------------------------------------------


@dataclass
class _Metrics:
    operations: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    robot_actions: int = 0
    robot_time_s: float = 0.0
    operation_time_s: float = 0.0


class RobotGateway:
    """The allowlisted robot operations of one robot, governed."""

    def __init__(self, port: RobotPort, events: EventLog, limits: GatewayLimits | None = None, *, brain_backend_withheld: str | None = None):
        """`brain_backend_withheld`: the reason the task withholds the robot's
        existing Peppy brain backend; every `brain.*` operation is then
        refused `unavailable` before anything is sent. None offers it."""
        self.port = port
        self.brain_backend_withheld = brain_backend_withheld
        self.robot = port.robot
        self.events = events
        self.limits = limits or GatewayLimits()
        self._info: dict | None = None
        self._internal: dict | None = None
        self._info_lock = asyncio.Lock()
        self._cancel = threading.Event()
        self._state_lock = threading.Lock()
        self._stopping = False
        self._motion_locked = False
        self._motion_lock_reason = ""
        self._metrics = _Metrics()
        self._inflight: set[str] = set()

    # --- Control state -------------------------------------------------

    @property
    def stopping(self) -> bool:
        return self._stopping

    @property
    def motion_locked(self) -> bool:
        return self._motion_locked

    @property
    def motion_lock_reason(self) -> str:
        return self._motion_lock_reason

    def cancel(self, reason: str = "stop") -> None:
        """Stop issuing commands: cancel every goal in flight, block new
        operations, and lock motion until `reconcile()`. Safe from any thread."""
        with self._state_lock:
            already = self._stopping
            self._stopping = True
            self._cancel.set()
            self._lock_motion_unlocked(f"stopped: {reason}")
        if not already:
            self.events.emit("gateway_cancel", reason=reason, inflight_tasks=sorted(self._inflight))

    def resume(self) -> None:
        """Leave the stopping state. Motion stays locked until `reconcile()`."""
        with self._state_lock:
            self._stopping = False
            self._cancel.clear()
        self.events.emit("gateway_resume")

    def _lock_motion_unlocked(self, reason: str) -> None:
        if not self._motion_locked:
            self._motion_locked = True
            self._motion_lock_reason = reason

    def _lock_motion(self, reason: str) -> None:
        with self._state_lock:
            was = self._motion_locked
            self._lock_motion_unlocked(reason)
        if not was:
            self.events.emit("motion_locked", reason=reason)

    def metrics(self) -> dict:
        """Counts per operation, failures per outcome and kind, robot actions
        and the time the robot spent on them."""
        metrics = self._metrics
        return {
            "operations": dict(metrics.operations),
            "failures": dict(metrics.failures),
            "robot_actions": metrics.robot_actions,
            "robot_actions_left": None
            if self.limits.max_robot_actions is None
            else max(0, self.limits.max_robot_actions - metrics.robot_actions),
            "robot_time_s": round(metrics.robot_time_s, 3),
            "operation_time_s": round(metrics.operation_time_s, 3),
            "motion_locked": self._motion_locked,
            "stopping": self._stopping,
        }

    # --- Dispatch ------------------------------------------------------

    async def execute(self, op: str, args: dict | None = None) -> Any:
        """Run one allowlisted operation named by a cell; returns plain values
        (a capture as `Frame.to_wire()`, with numpy arrays)."""
        spec = OPERATIONS.get(op)
        if spec is None:
            error = RobotError(op, BLOCKED, "not_allowed", f"`{op}` is not an operation of the gateway")
            self._record(op, args or {}, error, 0.0)
            raise error
        if args is None:
            args = {}
        if not isinstance(args, dict):
            error = RobotError(op, REFUSED, "rejected", "arguments must be an object")
            self._record(op, {}, error, 0.0)
            raise error
        if op.startswith("brain."):
            reason = self.brain_backend_withheld
            contract = PASSTHROUGH_MEMBERS[op][0]
            if reason is None and not self.port.offers(contract):
                reason = f"robot {self.robot} implements no {contract}"
            if reason is not None:
                error = brain_backend_withheld(op, reason)
                self._record(op, args, error, 0.0)
                raise error
        if spec.method == "_passthrough":
            return await self._passthrough(op, args)
        method = getattr(self, spec.method)
        try:
            bound = inspect.signature(method).bind(**args)
        except TypeError as problem:
            error = RobotError(op, REFUSED, "rejected", f"arguments do not fit `{op}`: {problem}")
            self._record(op, args, error, 0.0)
            raise error from None
        value = await method(*bound.args, **bound.kwargs)
        if isinstance(value, Frame):
            return value.to_wire()
        return value

    async def _governed(
        self,
        op: str,
        args: dict,
        check: Callable[[], Any] | None,
        run: Callable[[Any], Awaitable[Any]],
    ) -> Any:
        """Validate, admit, count, run and record one operation."""
        spec = OPERATIONS[op]
        started = time.monotonic()
        try:
            if spec.needs_info:
                await self._load_info()
            params = None
            if check is not None:
                try:
                    params = check()
                except _Invalid as problem:
                    raise RobotError(op, REFUSED, "rejected", str(problem)) from None
            self._admit(op, spec)
        except RobotError as error:
            self._record(op, args, error, time.monotonic() - started)
            raise
        start_stamp = None
        if spec.motion:
            self._metrics.robot_actions += 1
            start_stamp = await self._limb_stamp()
            self.events.emit("op_start", op=op, args=args, limb_state_ts=start_stamp)
        error: RobotError | None = None
        value: Any = None
        try:
            value = await run(params)
        except GoalLost as lost:
            if spec.motion:
                self._lock_motion(f"{op}: {lost.message}")
                error = RobotError(op, UNAVAILABLE, "goal_lost", lost.message)
            else:
                error = RobotError(op, UNAVAILABLE, "no_answer", lost.message)
        except RobotError as failure:
            error = failure if failure.operation == op else RobotError(op, failure.outcome, failure.failure_kind, failure.message)
        except asyncio.CancelledError:
            if spec.motion:
                self._lock_motion(f"{op} was abandoned while it ran")
            self._record(op, args, RobotError(op, CANCELLED, "abandoned", "the caller abandoned the operation"), time.monotonic() - started)
            raise
        except Exception as problem:
            log.exception("%s failed inside the gateway", op)
            error = RobotError(op, FAILED, "internal", f"{type(problem).__name__}: {problem}")
        elapsed = time.monotonic() - started
        end_stamp = await self._limb_stamp() if spec.motion else None
        if spec.motion:
            self._metrics.robot_time_s += elapsed
        self._record(op, args, error, elapsed, value=value, limb_start=start_stamp, limb_end=end_stamp)
        if error is not None:
            raise error
        return value

    def _admit(self, op: str, spec: OpSpec) -> None:
        if spec.kind == "control":
            return
        if self._stopping:
            raise RobotError(op, BLOCKED, "stopping", "the task is stopping; no new robot operation is sent")
        if spec.motion:
            if self._motion_locked:
                raise RobotError(
                    op, BLOCKED, "motion_locked", f"motion is locked until the robot's state is reconciled ({self._motion_lock_reason})"
                )
            limit = self.limits.max_robot_actions
            if limit is not None and self._metrics.robot_actions >= limit:
                raise RobotError(op, BLOCKED, "budget", f"the task's {limit} robot actions are spent")

    def _record(
        self,
        op: str,
        args: dict,
        error: RobotError | None,
        elapsed: float,
        *,
        value: Any = None,
        limb_start: str | None = None,
        limb_end: str | None = None,
    ) -> None:
        metrics = self._metrics
        metrics.operations[op] = metrics.operations.get(op, 0) + 1
        metrics.operation_time_s += elapsed
        fields: dict[str, Any] = {"op": op, "args": args, "elapsed_s": round(elapsed, 4)}
        if error is None:
            fields["outcome"] = "ok"
            fields["result"] = _result_summary(value)
        else:
            key = f"{error.outcome}/{error.failure_kind}"
            metrics.failures[key] = metrics.failures.get(key, 0) + 1
            fields.update(outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
        if limb_start is not None or limb_end is not None:
            fields["limb_state_start_ts"] = limb_start
            fields["limb_state_end_ts"] = limb_end
        self.events.emit("op", **fields)

    async def _limb_stamp(self) -> str | None:
        try:
            return (await self._limb_state()).get("timestamp")
        except Exception:
            return None

    async def _tool(self, contract: str, member: str, args: dict, *, deadline_s: float | None = None) -> dict:
        """A member of the robot, followed to its end, cancellable."""
        if deadline_s is None:
            deadline_s = self.limits.operation_deadline_s
        goal_ids: list[str] = []

        def on_goal(goal_id: str) -> None:
            goal_ids.append(goal_id)
            self._inflight.add(goal_id)

        try:
            return await self.port.call(contract, member, args, cancel=self._cancel, deadline_s=deadline_s, on_goal=on_goal)
        finally:
            for goal_id in goal_ids:
                self._inflight.discard(goal_id)

    async def _read(self, contract: str, member: str, args: dict, *, instance: str | None = None) -> dict:
        """A member of the robot that reads, with the deadline of its member."""
        return await self.port.call(contract, member, args, instance=instance)

    async def close(self) -> None:
        await self.port.close()

    def brain_backend_absent(self) -> str | None:
        """Why the robot offers no Peppy brain backend (it implements none of
        its contracts), or None when it offers one."""
        if any(self.port.offers(contract) for contract in BRAIN_CONTRACTS):
            return None
        return f"robot {self.robot} implements neither {' nor '.join(BRAIN_CONTRACTS)}"

    # --- robot.info ----------------------------------------------------

    async def _load_info(self) -> dict:
        if self._info is not None:
            return self._info
        async with self._info_lock:
            if self._info is None:
                try:
                    self._info, self._internal = await self._read_info()
                except RobotError as error:
                    raise RobotError("robot.info", error.outcome, error.failure_kind, error.message) from None
        return self._info

    async def _read_info(self) -> tuple[dict, dict]:
        identity = await self._read("robot_identity", "get_identity", {}) if self.port.offers("robot_identity") else {}
        limbs, sensors, arms_answer, guide = await asyncio.gather(
            self._read("limb_state", "get_limb_names", {}),
            self._read("sensor_mounts", "describe_sensors", {}),
            self._read("motion_planning", "describe_arms", {}),
            self._read("robot_guide", "get_guide", {}),
        )
        color_cameras = set(self.port.implementers("rgb_camera"))
        depth_cameras = set(self.port.implementers("rgbd_camera"))
        robot_frame = sensors.get("robot_frame", "")
        arm_names = list(limbs.get("arm_names") or [])
        joints_per_arm = list(limbs.get("joints_per_arm") or [])
        described = {arm.get("name"): arm for arm in arms_answer.get("arms") or []}
        arms = []
        for index, name in enumerate(arm_names):
            arm = described.get(name, {})
            arms.append(
                {
                    "name": name,
                    "gripper": arm.get("gripper_name", ""),
                    "joints": joints_per_arm[index] if index < len(joints_per_arm) else len(arm.get("joint_names") or []),
                    "joint_names": list(arm.get("joint_names") or []),
                    "joint_lower_limits": list(arm.get("joint_lower_limits") or []),
                    "joint_upper_limits": list(arm.get("joint_upper_limits") or []),
                    "grasp_link": arm.get("grasp_link", ""),
                    "approach_axis": arm.get("approach_axis", ""),
                    "closing_axis": arm.get("closing_axis", ""),
                    "link_names": list(arm.get("link_names") or []),
                    "gripper_links": list(arm.get("gripper_links") or []),
                }
            )
        cameras = []
        camera_internal = {}
        names = sensors.get("sensor_names") or []
        kinds = sensors.get("sensor_kinds") or []
        frames = sensors.get("sensor_frames") or []
        carriers = sensors.get("carried_by") or []
        for index, name in enumerate(names):
            kind = kinds[index] if index < len(kinds) else ""
            # A camera's colour stream is that of the contract it streams on:
            # rgbd_camera for a depth camera, rgb_camera for any other.
            if name in depth_cameras:
                color_stream, depth_stream = ("rgbd_camera", "video_stream"), ("rgbd_camera", "depth_stream")
            elif name in color_cameras and kind != "rgbd_camera":
                color_stream, depth_stream = ("rgb_camera", "video_stream"), None
            else:
                continue
            color = await self._read("camera_geometry", "get_color_intrinsics", {}, instance=name)
            depth_intrinsics = None
            depth_unit = None
            if depth_stream is not None:
                depth_intrinsics, depth_info = await asyncio.gather(
                    self._read("camera_geometry", "get_depth_intrinsics", {}, instance=name),
                    self._read("rgbd_camera", "depth_stream_info", {}, instance=name),
                )
                depth_unit = float(depth_info.get("depth_unit") or 0.001)
            camera = {
                "name": name,
                "kind": "rgbd" if depth_stream is not None else "rgb",
                "frame": frames[index] if index < len(frames) else "",
                "carried_by": carriers[index] if index < len(carriers) else "",
                "color_intrinsics": Intrinsics.from_wire(color).to_wire(),
                "depth_intrinsics": None if depth_intrinsics is None else Intrinsics.from_wire(depth_intrinsics).to_wire(),
                "depth_unit": depth_unit,
            }
            cameras.append(camera)
            camera_internal[name] = {"color": color_stream, "depth": depth_stream}
        park = {}
        offset = 0
        park_joints = guide.get("park_joint_positions") or []
        for name, count in zip(guide.get("park_arm_names") or [], guide.get("park_joints_per_arm") or []):
            park[name] = list(park_joints[offset : offset + count])
            offset += count
        frames_known = {robot_frame, *(camera["frame"] for camera in cameras)}
        for arm in arms:
            frames_known.update(arm["link_names"])
        frames_known.update(arms_answer.get("body_link_names") or [])
        info = {
            "robot": self.robot,
            "model": identity.get("model", ""),
            "robot_frame": robot_frame,
            "arms": arms,
            "grippers": list(limbs.get("gripper_names") or []),
            "cameras": cameras,
            "park_pose": park,
            "body_links": list(arms_answer.get("body_link_names") or []),
        }
        internal = {"cameras": camera_internal, "frames": frames_known}
        return info, internal

    async def info(self) -> dict:
        """The robot's capabilities: arms, grippers, cameras, frames, park pose."""

        async def run(_: Any) -> dict:
            return _copy(await self._load_info())

        return await self._governed("robot.info", {}, None, run)

    def _arm(self, name: Any) -> dict:
        arms = {arm["name"]: arm for arm in self._info["arms"]}
        if name not in arms:
            raise _Invalid(f"`arm` must be one of {', '.join(arms)}, not {name!r}")
        return arms[name]

    def _gripper(self, name: Any, *, allow_empty: bool = False) -> str:
        grippers = self._info["grippers"]
        if allow_empty and name == "":
            return name
        if name not in grippers:
            raise _Invalid(f"`gripper` must be one of {', '.join(grippers)}, not {name!r}")
        return name

    def _camera(self, name: Any) -> dict:
        cameras = {camera["name"]: camera for camera in self._info["cameras"]}
        if name not in cameras:
            raise _Invalid(f"`camera` must be one of {', '.join(cameras)}, not {name!r}")
        return cameras[name]

    def _frame(self, name: Any) -> str | None:
        if name is None:
            return None
        if not isinstance(name, str) or name not in self._internal["frames"]:
            raise _Invalid(f"`frame` {name!r} is not a frame of the robot (the robot frame is {self._info['robot_frame']})")
        return name

    # --- Reads ---------------------------------------------------------

    async def _limb_state(self) -> dict:
        return await self.port.read("limb_state", "limb_states")

    async def _collision(self) -> dict:
        """The collision readout; {} for a robot whose governor gives none."""
        if not self.port.offers("collision_status"):
            return {}
        return await self.port.read("collision_status", "collision_status")

    async def state(self) -> dict:
        """Timestamp, per arm joints and grasp-point pose, per gripper opening,
        and the collision readout."""

        async def run(_: Any) -> dict:
            limb, collision = await asyncio.gather(self._limb_state(), self._collision())
            return _state_of(limb, collision)

        return await self._governed("robot.state", {}, None, run)

    async def capture(self, camera: str, after: str | None = None) -> Frame:
        """One synchronized capture of `camera`, newer than `after` when given."""
        args = {"camera": camera, "after": after}

        def check() -> tuple[dict, int | None]:
            described = self._camera(camera)
            if after is None:
                return described, None
            try:
                return described, time_ns(_string("after", after))
            except ValueError as problem:
                raise _Invalid(f"`after`: {problem}") from None

        async def run(params: tuple[dict, int | None]) -> Frame:
            described, after_ns = params
            return await self._capture(described, after_ns)

        return await self._governed("robot.capture", args, check, run)

    async def _capture(self, camera: dict, after_ns: int | None) -> Frame:
        op = "robot.capture"
        name = camera["name"]
        streams = self._internal["cameras"][name]
        color_stream, depth_stream = streams["color"], streams["depth"]

        async def read(stream: tuple[str, str], min_capture_index: int | None = None) -> dict:
            return await self.port.read(*stream, instance=name, min_capture_index=min_capture_index)

        notes: list[str] = []
        attempts_after = max(1, self.limits.capture_after_attempts)
        for _ in range(attempts_after):
            if depth_stream is None:
                color_meta = await read(color_stream)
                depth_meta = None
            else:
                color_meta, depth_meta = await asyncio.gather(read(color_stream), read(depth_stream))
                for _attempt in range(self.limits.capture_sync_attempts):
                    color_index = capture_index(color_meta)
                    depth_index = capture_index(depth_meta)
                    if color_index == depth_index:
                        break
                    if color_index < depth_index:
                        color_meta = await read(color_stream, depth_index)
                    else:
                        depth_meta = await read(depth_stream, color_index)
                if capture_index(color_meta) != capture_index(depth_meta):
                    raise RobotError(
                        op,
                        FAILED,
                        "unsynchronized",
                        f"colour capture {capture_index(color_meta)} and depth capture {capture_index(depth_meta)} "
                        f"did not meet in {self.limits.capture_sync_attempts} re-reads",
                    )
            header = color_meta.get("header") or {}
            timestamp = header.get("timestamp", "")
            if after_ns is None:
                break
            try:
                if time_ns(timestamp) > after_ns:
                    break
            except ValueError:
                raise RobotError(op, FAILED, "bad_header", f"capture timestamp {timestamp!r} is not an RFC 3339 time") from None
        else:
            raise RobotError(op, FAILED, "stale", f"no capture of {name} newer than `after` in {attempts_after} reads")
        try:
            rgb = decode_color(color_meta)
            depth = None if depth_meta is None else decode_depth(depth_meta, camera["depth_unit"] or 0.001)
        except ValueError as problem:
            raise RobotError(op, FAILED, "decode", str(problem)) from None
        color_intrinsics = Intrinsics.from_wire(camera["color_intrinsics"])
        if (color_intrinsics.width, color_intrinsics.height) != (rgb.shape[1], rgb.shape[0]):
            color_intrinsics = color_intrinsics.scaled_to(rgb.shape[1], rgb.shape[0])
            notes.append("colour intrinsics scaled to the picture's size")
        depth_intrinsics = None
        if depth is not None and camera["depth_intrinsics"] is not None:
            depth_intrinsics = Intrinsics.from_wire(camera["depth_intrinsics"])
            if (depth_intrinsics.width, depth_intrinsics.height) != (depth.shape[1], depth.shape[0]):
                depth_intrinsics = depth_intrinsics.scaled_to(depth.shape[1], depth.shape[0])
                notes.append("depth intrinsics scaled to the depth picture's size")
        frame_id = header.get("frame") or camera["frame"]
        robot_frame = self._info["robot_frame"]
        try:
            pose = await self._read(
                "transform_lookup",
                "lookup_transform",
                {
                    "target_frame": robot_frame,
                    "source_frame": frame_id,
                    "source_timestamp": timestamp,
                    "timeout_s": CAPTURE_TRANSFORM_TIMEOUT_S,
                },
            )
        except RobotError as problem:
            if camera["carried_by"]:
                raise RobotError(
                    op, problem.outcome, problem.failure_kind, f"no transform of {frame_id} at the capture time: {problem.message}"
                ) from None
            pose = await self._read("transform_lookup", "lookup_transform", {"target_frame": robot_frame, "source_frame": frame_id, "timeout_s": 0.0})
            notes.append(f"T_base_camera at the latest time; the lookup at the capture time failed: {problem.message}")
        return Frame(
            camera=camera["name"],
            frame_id=frame_id,
            robot_frame=robot_frame,
            timestamp=timestamp,
            capture_index=capture_index(color_meta),
            rgb=rgb,
            color_intrinsics=color_intrinsics,
            T_base_camera=transform_matrix(pose["position"], pose["orientation"]),
            depth=depth,
            depth_intrinsics=depth_intrinsics,
            carried_by=camera["carried_by"],
            notes=tuple(notes),
        )

    async def lookup_transform(self, target_frame: str, source_frame: str, timestamp: str | None = None) -> list[list[float]]:
        """Where `source_frame` stood in `target_frame` at `timestamp` (latest
        when left out), as a 4 x 4 transform p_target = T p_source."""
        args = {"target_frame": target_frame, "source_frame": source_frame, "timestamp": timestamp}

        def check() -> dict:
            request = {
                "target_frame": _string("target_frame", target_frame),
                "source_frame": _string("source_frame", source_frame),
                "timeout_s": CAPTURE_TRANSFORM_TIMEOUT_S,
            }
            if timestamp is not None:
                try:
                    time_ns(_string("timestamp", timestamp))
                except ValueError as problem:
                    raise _Invalid(f"`timestamp`: {problem}") from None
                request["source_timestamp"] = timestamp
            return request

        async def run(request: dict) -> list[list[float]]:
            pose = await self._read("transform_lookup", "lookup_transform", request)
            return transform_matrix(pose["position"], pose["orientation"]).tolist()

        return await self._governed("robot.lookup_transform", args, check, run)

    async def describe_workspace(self, surface_height: float) -> dict:
        def check() -> dict:
            return {"surface_height": _number("surface_height", surface_height, low=-MAX_COORDINATE_M, high=MAX_COORDINATE_M)}

        async def run(request: dict) -> dict:
            return await self._read("workspace", "describe_workspace", request)

        return await self._governed("robot.describe_workspace", {"surface_height": surface_height}, check, run)

    async def check_positions(self, points: list, frame: str | None = None, timestamp: str | None = None) -> dict:
        args = {"points": points, "frame": frame, "timestamp": timestamp}

        def check() -> dict:
            if isinstance(points, np.ndarray):
                listed = points.tolist()
            else:
                listed = points
            if not isinstance(listed, (list, tuple)) or not listed:
                raise _Invalid("`points` must be a non-empty list of [x, y, z]")
            checked = []
            for index, point in enumerate(listed):
                position = point.get("position") if isinstance(point, dict) else point
                checked.append({"position": _position(f"points[{index}]", position)})
            request: dict = {"points": checked}
            if frame is not None:
                request["frame"] = self._frame(frame)
            if timestamp is not None:
                try:
                    time_ns(_string("timestamp", timestamp))
                except ValueError as problem:
                    raise _Invalid(f"`timestamp`: {problem}") from None
                request["timestamp"] = timestamp
            return request

        async def run(request: dict) -> dict:
            return await self._read("workspace", "check_positions", request)

        return await self._governed("robot.check_positions", args, check, run)

    def _target(self, position: Any, orientation: Any, frame: Any) -> dict:
        target: dict = {"position": _position("position", position)}
        if orientation is not None:
            target["orientation"] = _quaternion("orientation", orientation)
        named = self._frame(frame)
        if named is not None:
            target["frame"] = named
        return target

    async def check_arm_move(
        self, arm: str, position: list, orientation: list | None = None, duration_s: float = 0.0, frame: str | None = None
    ) -> dict:
        """Whether a straight-line `move_arm` to the pose has a plan now."""
        args = {"arm": arm, "position": position, "orientation": orientation, "duration_s": duration_s, "frame": frame}

        def check() -> dict:
            return {
                "arm_name": self._arm(arm)["name"],
                "target": self._target(position, orientation, frame),
                "duration_s": _number("duration_s", duration_s, low=0.0, high=MAX_DURATION_S),
            }

        async def run(request: dict) -> dict:
            answer = await self._read("limb_motion", "check_arm_move", request)
            return {
                "reachable": bool(answer.get("reachable")),
                "reason": answer.get("reason", ""),
                "duration_s": answer.get("duration_s", 0.0),
            }

        return await self._governed("robot.check_arm_move", args, check, run)

    def _plan_request(
        self,
        arm: Any,
        position: Any,
        orientation: Any,
        position_tolerance_m: Any,
        orientation_tolerance_rad: Any,
        free_axis: Any,
        planning_time_s: Any,
        planner: Any,
        refiner: Any,
    ) -> tuple[dict, dict]:
        """The arm's description and the `planner.plan_joint_path` request that
        brings its grasp link to the pose."""
        described = self._arm(arm)
        link = described["grasp_link"]
        if not link:
            raise _Invalid(f"arm {arm} has no grasp link to plan for")
        goal_orientation = []
        if orientation is not None:
            goal_orientation.append(
                {
                    "link_name": link,
                    "orientation": _quaternion("orientation", orientation),
                    "tolerance_rad": _number("orientation_tolerance_rad", orientation_tolerance_rad, low=1e-4, high=math.pi),
                    "free_axis": _choice("free_axis", free_axis, FREE_AXES),
                }
            )
        plan = {
            "arms": [{"arm_name": described["name"], "start_joint_positions": []}],
            "goal_joint_constraints": [],
            "goal_position_constraints": [
                {
                    "link_name": link,
                    "position": _position("position", position),
                    "tolerance_m": _number("position_tolerance_m", position_tolerance_m, low=1e-4, high=0.2),
                }
            ],
            "goal_orientation_constraints": goal_orientation,
            "path_orientation_constraints": [],
            "planner": _choice("planner", planner, PLANNERS),
            "refiner": _choice("refiner", refiner, REFINERS),
            "allowed_planning_time_s": _number("planning_time_s", planning_time_s, low=0.01, high=MAX_DURATION_S),
        }
        return described, plan

    async def plan_arm_move(
        self,
        arm: str,
        position: list,
        orientation: list | None = None,
        position_tolerance_m: float = PLAN_POSITION_TOLERANCE_M,
        orientation_tolerance_rad: float = PLAN_ORIENTATION_TOLERANCE_RAD,
        free_axis: str = "none",
        planning_time_s: float = PLANNING_TIME_S,
    ) -> dict:
        """Dry run of `move_arm_planned`: plan the collision-aware path to the
        pose with `planner.plan_joint_path` and never execute it.

        A plan the planner could not make is an answer, not an error:
        `reachable` false with the planner's `failure_kind` and `message`.
        Refusals (a rejected value, no depth frame yet), a cancel and an
        endpoint that does not answer raise `RobotError`."""
        args = {
            "arm": arm,
            "position": position,
            "orientation": orientation,
            "position_tolerance_m": position_tolerance_m,
            "orientation_tolerance_rad": orientation_tolerance_rad,
            "free_axis": free_axis,
            "planning_time_s": planning_time_s,
        }

        def check() -> tuple[dict, dict]:
            return self._plan_request(
                arm, position, orientation, position_tolerance_m, orientation_tolerance_rad, free_axis, planning_time_s, PLANNER, REFINER
            )

        async def run(params: tuple[dict, dict]) -> dict:
            described, plan = params
            started = time.monotonic()
            try:
                planned = await self._tool("motion_planning", "plan_joint_path", plan)
            except GoalLost as error:
                raise RobotError("robot.plan_arm_move", UNAVAILABLE, "no_answer", error.message) from None
            except RobotError as error:
                if error.outcome != FAILED:
                    raise
                return {
                    "reachable": False,
                    "failure_kind": error.failure_kind,
                    "message": error.message,
                    "waypoints": 0,
                    "planning_s": round(time.monotonic() - started, 3),
                    "final_pose": None,
                    "start_in_collision": error.failure_kind == "start_in_collision",
                }
            path = next((item for item in planned.get("arms") or [] if item.get("arm_name") == described["name"]), None)
            waypoints = (path or {}).get("waypoints") or []
            if not waypoints:
                return {
                    "reachable": False,
                    "failure_kind": "no_path",
                    "message": "the planner answered no waypoints",
                    "waypoints": 0,
                    "planning_s": round(time.monotonic() - started, 3),
                    "final_pose": None,
                    "start_in_collision": False,
                }
            last = waypoints[-1]
            return {
                "reachable": True,
                "failure_kind": "",
                "message": "",
                "waypoints": len(waypoints),
                "planning_s": round(time.monotonic() - started, 3),
                "final_pose": {"frame": planned.get("frame"), "position": last.get("position"), "orientation": last.get("orientation")},
                "final_joint_positions": last.get("joint_positions"),
                "start_in_collision": False,
            }

        return await self._governed("robot.plan_arm_move", args, check, run)

    async def check_line(
        self, arm: str, waypoints: list, avoid_collisions: bool = True, start_joint_positions: list | None = None
    ) -> dict:
        """Whether the arm's grasp point can follow straight lines through
        `waypoints` (each `{position, orientation}` or a bare position; a
        missing orientation keeps the grasp point's orientation now), checked
        by `planner.plan_cartesian_path` without moving. The lines start where
        the arm stands, or at `start_joint_positions` (rad, the arm's joint
        order), where every waypoint must name its orientation.

        Returns `fraction` (0 to 1, the share of the lines covered),
        `reachable` (fraction >= 0.999), `failure_kind` and `message` (empty
        when reachable), `waypoints` (path points) and `final_pose` (where the
        valid part of the path ends)."""
        args = {"arm": arm, "waypoints": waypoints, "avoid_collisions": avoid_collisions, "start_joint_positions": start_joint_positions}

        def check() -> tuple[dict, list[dict], bool, list[float]]:
            described = self._arm(arm)
            if not described["grasp_link"]:
                raise _Invalid(f"arm {arm} has no grasp link to check a line for")
            listed = waypoints.tolist() if isinstance(waypoints, np.ndarray) else waypoints
            if not isinstance(listed, (list, tuple)) or not listed:
                raise _Invalid("`waypoints` must be a non-empty list of {position, orientation}")
            poses = []
            for index, point in enumerate(listed):
                if isinstance(point, dict):
                    pose = {"position": _position(f"waypoints[{index}].position", point.get("position"))}
                    if point.get("orientation") is not None:
                        pose["orientation"] = _quaternion(f"waypoints[{index}].orientation", point["orientation"])
                else:
                    pose = {"position": _position(f"waypoints[{index}]", point)}
                poses.append(pose)
            start = [] if start_joint_positions is None else _vector("start_joint_positions", start_joint_positions, described["joints"])
            if start and any("orientation" not in pose for pose in poses):
                # The orientation now belongs to where the arm stands, not to the start.
                raise _Invalid("with `start_joint_positions` every waypoint must name its orientation")
            return described, poses, _boolean("avoid_collisions", avoid_collisions), start

        async def run(params: tuple[dict, list[dict], bool, list[float]]) -> dict:
            described, poses, avoid, start = params
            if any("orientation" not in pose for pose in poses):
                now = _state_of(await self._limb_state(), {})["arms"][described["name"]]["orientation"]
                poses = [{**pose, "orientation": pose.get("orientation", now)} for pose in poses]
            request = {
                "arm_name": described["name"],
                "start_joint_positions": start,
                "link_name": described["grasp_link"],
                "waypoints": poses,
                "avoid_collisions": avoid,
            }
            try:
                answer = await self._tool("motion_planning", "plan_cartesian_path", request)
            except GoalLost as error:
                raise RobotError("robot.check_line", UNAVAILABLE, "no_answer", error.message) from None
            except RobotError as error:
                if error.outcome != FAILED:
                    raise
                return {"fraction": 0.0, "reachable": False, "failure_kind": error.failure_kind, "message": error.message, "waypoints": 0, "final_pose": None}
            fraction = float(answer.get("fraction") or 0.0)
            path = answer.get("waypoints") or []
            last = path[-1] if path else None
            reachable = fraction >= LINE_REACHED_FRACTION
            return {
                "fraction": fraction,
                "reachable": reachable,
                "failure_kind": "" if reachable else "partial",
                "message": "" if reachable else f"the lines are covered to {fraction:.3f}: a pose is out of reach, collides, or its precision cannot be kept",
                "waypoints": len(path),
                "final_pose": None if last is None else {"frame": answer.get("frame"), "position": last.get("position"), "orientation": last.get("orientation")},
            }

        return await self._governed("robot.check_line", args, check, run)

    async def check_joint_path(self, arm: str, waypoints: list, start_joint_positions: list | None = None) -> dict:
        """Whether the joint path `robot.execute_joint_path` would run for the
        arm (each waypoint a list of joint positions, rad, in the arm's joint
        order) passes the planning scene, the depth map, the robot's own body
        and the joint limits, checked by `planner.check_joint_path` without
        moving. Starts where the arm stands, or at `start_joint_positions`.

        Returns `clear` (bool), `clear_waypoints` (how many waypoints from the
        first pass) and `reason` (what fails, empty when clear)."""
        args = {"arm": arm, "waypoints": waypoints, "start_joint_positions": start_joint_positions}

        def check() -> dict:
            described = self._arm(arm)
            listed = waypoints.tolist() if isinstance(waypoints, np.ndarray) else waypoints
            if not isinstance(listed, (list, tuple)) or not listed:
                raise _Invalid("`waypoints` must be a non-empty list of joint position lists")
            points = []
            for index, point in enumerate(listed):
                joints = point.get("joint_positions") if isinstance(point, dict) else point
                points.append({"joint_positions": _vector(f"waypoints[{index}]", joints, described["joints"])})
            start = [] if start_joint_positions is None else _vector("start_joint_positions", start_joint_positions, described["joints"])
            return {"arms": [{"arm_name": described["name"], "start_joint_positions": start, "waypoints": points}]}

        async def run(request: dict) -> dict:
            answer = await self._tool("motion_planning", "check_joint_path", request)
            return {"clear": bool(answer.get("clear")), "clear_waypoints": int(answer.get("clear_waypoints") or 0), "reason": answer.get("reason", "")}

        return await self._governed("robot.check_joint_path", args, check, run)

    # --- Motions -------------------------------------------------------

    async def move_arm(
        self,
        arm: str,
        position: list,
        orientation: list | None = None,
        duration_s: float = 0.0,
        contact_gap_m: float = 0.0,
        settle_position_tolerance_m: float = SETTLE_POSITION_TOLERANCE_M,
        settle_orientation_tolerance_rad: float = SETTLE_ORIENTATION_TOLERANCE_RAD,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
        frame: str | None = None,
    ) -> dict:
        """Move the arm's grasp point on a straight line to a pose."""
        args = {
            "arm": arm,
            "position": position,
            "orientation": orientation,
            "duration_s": duration_s,
            "contact_gap_m": contact_gap_m,
            "settle_position_tolerance_m": settle_position_tolerance_m,
            "settle_orientation_tolerance_rad": settle_orientation_tolerance_rad,
            "settle_timeout_s": settle_timeout_s,
            "frame": frame,
        }

        def check() -> dict:
            return {
                "arm_name": self._arm(arm)["name"],
                "target": self._target(position, orientation, frame),
                "duration_s": _number("duration_s", duration_s, low=0.0, high=MAX_DURATION_S),
                "contact_gap_m": _number("contact_gap_m", contact_gap_m, low=0.0, high=1.0),
                "settle_position_tolerance_m": _number("settle_position_tolerance_m", settle_position_tolerance_m, low=1e-4, high=0.5),
                "settle_orientation_tolerance_rad": _number(
                    "settle_orientation_tolerance_rad", settle_orientation_tolerance_rad, low=1e-4, high=math.pi
                ),
                "settle_timeout_s": _number("settle_timeout_s", settle_timeout_s, low=0.0, high=MAX_DURATION_S),
            }

        async def run(request: dict) -> dict:
            answer = await self._tool("limb_motion", "move_arm", request)
            return {"final_pose": answer.get("final_pose"), "ended_on_contact": bool(answer.get("ended_on_contact"))}

        return await self._governed("robot.move_arm", args, check, run)

    async def move_arm_planned(
        self,
        arm: str,
        position: list,
        orientation: list | None = None,
        position_tolerance_m: float = PLAN_POSITION_TOLERANCE_M,
        orientation_tolerance_rad: float = PLAN_ORIENTATION_TOLERANCE_RAD,
        free_axis: str = "none",
        planning_time_s: float = PLANNING_TIME_S,
        planner: str = PLANNER,
        refiner: str = REFINER,
        duration_s: float = 0.0,
        settle_tolerance_rad: float = SETTLE_JOINT_TOLERANCE_RAD,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
        contact_gap_m: float = 0.0,
    ) -> dict:
        """Move the arm's grasp point to a pose on a collision-aware path:
        `planner.plan_joint_path`, then `robot.execute_joint_path`."""
        args = {
            "arm": arm,
            "position": position,
            "orientation": orientation,
            "position_tolerance_m": position_tolerance_m,
            "orientation_tolerance_rad": orientation_tolerance_rad,
            "free_axis": free_axis,
            "planning_time_s": planning_time_s,
            "planner": planner,
            "refiner": refiner,
            "duration_s": duration_s,
            "settle_tolerance_rad": settle_tolerance_rad,
            "settle_timeout_s": settle_timeout_s,
            "contact_gap_m": contact_gap_m,
        }

        def check() -> tuple:
            described, plan = self._plan_request(
                arm, position, orientation, position_tolerance_m, orientation_tolerance_rad, free_axis, planning_time_s, planner, refiner
            )
            return described, plan, *self._execute_args(duration_s, settle_timeout_s, contact_gap_m, settle_tolerance_rad)

        async def run(params: tuple) -> dict:
            return await self._plan_and_execute("robot.move_arm_planned", *params)

        return await self._governed("robot.move_arm_planned", args, check, run)

    async def move_arm_planned_joints(
        self,
        arm: str,
        joint_positions: list,
        tolerance_rad: float = PLAN_JOINT_TOLERANCE_RAD,
        planning_time_s: float = PLAN_JOINTS_TIME_S,
        duration_s: float = 0.0,
        planner: str = PLANNER,
        refiner: str = REFINER,
        settle_tolerance_rad: float = SETTLE_JOINT_TOLERANCE_RAD,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
        contact_gap_m: float = 0.0,
    ) -> dict:
        """Move one arm to a joint configuration (rad, the arm's joint order)
        on a collision-aware path: `planner.plan_joint_path` with a goal
        constraint on every joint of the arm (within `tolerance_rad` either
        side), then `robot.execute_joint_path`."""
        args = {
            "arm": arm,
            "joint_positions": joint_positions,
            "tolerance_rad": tolerance_rad,
            "planning_time_s": planning_time_s,
            "duration_s": duration_s,
            "planner": planner,
            "refiner": refiner,
            "settle_tolerance_rad": settle_tolerance_rad,
            "settle_timeout_s": settle_timeout_s,
            "contact_gap_m": contact_gap_m,
        }

        def check() -> tuple:
            described = self._arm(arm)
            joints = self._joint_target(described, joint_positions)
            names = described["joint_names"]
            if len(names) != len(joints):
                raise _Invalid(f"arm {arm} names {len(names)} joints for its {len(joints)} joint positions")
            goal_tolerance = _number("tolerance_rad", tolerance_rad, low=1e-4, high=0.5)
            plan = {
                "arms": [{"arm_name": described["name"], "start_joint_positions": []}],
                "goal_joint_constraints": [
                    {"joint_name": name, "joint_position": value, "tolerance_above": goal_tolerance, "tolerance_below": goal_tolerance}
                    for name, value in zip(names, joints)
                ],
                "goal_position_constraints": [],
                "goal_orientation_constraints": [],
                "path_orientation_constraints": [],
                "planner": _choice("planner", planner, PLANNERS),
                "refiner": _choice("refiner", refiner, REFINERS),
                "allowed_planning_time_s": _number("planning_time_s", planning_time_s, low=0.01, high=MAX_DURATION_S),
            }
            return described, plan, *self._execute_args(duration_s, settle_timeout_s, contact_gap_m, settle_tolerance_rad)

        async def run(params: tuple) -> dict:
            return await self._plan_and_execute("robot.move_arm_planned_joints", *params)

        return await self._governed("robot.move_arm_planned_joints", args, check, run)

    @staticmethod
    def _execute_args(duration_s: Any, settle_timeout_s: Any, contact_gap_m: Any, settle_tolerance_rad: Any) -> tuple[dict, float]:
        """The `robot.execute_joint_path` timing arguments and the settle
        tolerance per joint of a planned move."""
        run_args = {
            "duration_s": _number("duration_s", duration_s, low=0.0, high=MAX_DURATION_S),
            "settle_timeout_s": _number("settle_timeout_s", settle_timeout_s, low=0.0, high=MAX_DURATION_S),
            "contact_gap_m": _number("contact_gap_m", contact_gap_m, low=0.0, high=1.0),
        }
        return run_args, _number("settle_tolerance_rad", settle_tolerance_rad, low=1e-4, high=1.0)

    async def _plan_and_execute(self, op: str, described: dict, plan: dict, run_args: dict, tolerance: float) -> dict:
        """Plan with `planner.plan_joint_path`, run the path with
        `robot.execute_joint_path` and read where the arm ended."""
        started = time.monotonic()
        try:
            planned = await self._tool("motion_planning", "plan_joint_path", plan)
        except RobotError as error:
            if isinstance(error, GoalLost):
                # A plan moves nothing; its lost end leaves the robot where it was.
                raise RobotError(op, UNAVAILABLE, "no_answer", f"planning: {error.message}") from None
            raise RobotError(op, error.outcome, error.failure_kind, f"planning: {error.message}") from None
        planning_s = time.monotonic() - started
        path = next((item for item in planned.get("arms") or [] if item.get("arm_name") == described["name"]), None)
        if path is None or not path.get("waypoints"):
            raise RobotError(op, FAILED, "no_path", "the planner answered no waypoints")
        joints = len(path.get("start_joint_positions") or path["waypoints"][0]["joint_positions"])
        remaining = self.limits.operation_deadline_s - (time.monotonic() - started)
        ran = await self._tool(
            "limb_motion",
            "execute_joint_path",
            {
                "arms": [
                    {
                        "arm_name": described["name"],
                        "waypoints": [{"joint_positions": list(point["joint_positions"])} for point in path["waypoints"]],
                        "expected_start_joint_positions": list(path.get("start_joint_positions") or []),
                        "settle_tolerances_rad": [tolerance] * joints,
                    }
                ],
                **run_args,
            },
            deadline_s=max(1.0, remaining),
        )
        moved = next((item for item in ran.get("arms") or [] if item.get("arm_name") == described["name"]), {})
        last = path["waypoints"][-1]
        final_pose = None
        try:
            limb = await self._limb_state()
            pose = _state_of(limb, {})["arms"].get(described["name"])
            if pose is not None:
                final_pose = {"frame": limb.get("frame"), "timestamp": limb.get("timestamp"), "position": pose["position"], "orientation": pose["orientation"]}
        except RobotError:
            pass
        return {
            "final_pose": final_pose,
            "final_joint_positions": moved.get("final_joint_positions"),
            "ended_on_contact": bool(moved.get("ended_on_contact")),
            "planned_pose": {"frame": planned.get("frame"), "position": last.get("position"), "orientation": last.get("orientation")},
            "planned_joint_positions": list(last.get("joint_positions") or []),
            "waypoints": len(path["waypoints"]),
            "planning_s": round(planning_s, 3),
        }

    def _joint_target(self, described: dict, joint_positions: Any) -> list[float]:
        """A joint configuration of the arm, each joint at most
        `JOINT_LIMIT_SLACK_RAD` outside its limits."""
        joints = _vector("joint_positions", joint_positions, described["joints"])
        lower, upper = described["joint_lower_limits"], described["joint_upper_limits"]
        for index, value in enumerate(joints):
            if index < len(lower) and value < lower[index] - JOINT_LIMIT_SLACK_RAD:
                raise _Invalid(f"`joint_positions[{index}]` {value:.4f} is below the joint's lower limit {lower[index]}")
            if index < len(upper) and value > upper[index] + JOINT_LIMIT_SLACK_RAD:
                raise _Invalid(f"`joint_positions[{index}]` {value:.4f} is above the joint's upper limit {upper[index]}")
        return joints

    async def move_arm_joints(
        self,
        arm: str,
        joint_positions: list,
        duration_s: float = 0.0,
        settle_tolerance_rad: float = SETTLE_JOINT_TOLERANCE_RAD,
        settle_timeout_s: float = SETTLE_TIMEOUT_S,
        contact_gap_m: float = 0.0,
    ) -> dict:
        """Move one arm to a joint configuration (rad, the arm's joint order)."""
        args = {
            "arm": arm,
            "joint_positions": joint_positions,
            "duration_s": duration_s,
            "settle_tolerance_rad": settle_tolerance_rad,
            "settle_timeout_s": settle_timeout_s,
            "contact_gap_m": contact_gap_m,
        }

        def check() -> dict:
            described = self._arm(arm)
            joints = self._joint_target(described, joint_positions)
            tolerance = _number("settle_tolerance_rad", settle_tolerance_rad, low=1e-4, high=1.0)
            return {
                "arm_name": described["name"],
                "joint_positions": joints,
                "duration_s": _number("duration_s", duration_s, low=0.0, high=MAX_DURATION_S),
                "settle_tolerances_rad": [tolerance] * len(joints),
                "settle_timeout_s": _number("settle_timeout_s", settle_timeout_s, low=0.0, high=MAX_DURATION_S),
                "contact_gap_m": _number("contact_gap_m", contact_gap_m, low=0.0, high=1.0),
            }

        async def run(request: dict) -> dict:
            answer = await self._tool("limb_motion", "move_arm_joints", request)
            return {"final_joint_positions": answer.get("final_joint_positions"), "ended_on_contact": bool(answer.get("ended_on_contact"))}

        return await self._governed("robot.move_arm_joints", args, check, run)

    async def move_gripper(self, gripper: str, opening: float, max_effort: float = 0.0, settle_timeout_s: float = SETTLE_TIMEOUT_S) -> dict:
        """Drive one gripper to an opening (0 closed, 1 fully open)."""
        args = {"gripper": gripper, "opening": opening, "max_effort": max_effort, "settle_timeout_s": settle_timeout_s}

        def check() -> dict:
            return {
                "gripper_name": self._gripper(gripper),
                "opening": _number("opening", opening, low=0.0, high=1.0),
                "max_effort": _number("max_effort", max_effort, low=0.0),
                "settle_timeout_s": _number("settle_timeout_s", settle_timeout_s, low=0.0, high=MAX_DURATION_S),
            }

        async def run(request: dict) -> dict:
            answer = await self._tool("limb_motion", "move_gripper", request)
            return {"final_opening": answer.get("final_opening"), "settled": bool(answer.get("settled"))}

        return await self._governed("robot.move_gripper", args, check, run)

    async def _posture(self, op: str, member: str, duration_s: float) -> dict:
        def check() -> dict:
            return {"duration_s": _number("duration_s", duration_s, low=0.0, high=MAX_DURATION_S)}

        async def run(request: dict) -> dict:
            answer = await self._tool("postures", member, request)
            return {"frame": answer.get("frame"), "timestamp": answer.get("timestamp"), "arm_names": answer.get("arm_names"), "grasp_points": answer.get("grasp_points")}

        return await self._governed(op, {"duration_s": duration_s}, check, run)

    async def move_to_ready(self, duration_s: float = 0.0) -> dict:
        """Every arm to its working posture."""
        return await self._posture("robot.move_to_ready", "move_to_ready", duration_s)

    async def move_to_home(self, duration_s: float = 0.0) -> dict:
        """Every arm to its rest posture (closes the grippers first)."""
        return await self._posture("robot.move_to_home", "move_to_home", duration_s)

    async def stop_robot(self, reason: str = "") -> dict:
        """`robot.stop`: end every move in flight on the robot, on each
        instance that implements robot_stop. Each instance gets the stop
        even when an earlier one fails; the failures raise after the last."""

        def check() -> dict:
            return {"reason": _string("reason", reason, allow_empty=True)}

        async def run(request: dict) -> dict:
            instances = self.port.implementers("robot_stop")
            if not instances:
                raise RobotError("robot.stop", UNAVAILABLE, "not_offered", f"robot {self.robot} implements no robot_stop")
            stopped: list[str] = []
            failures: list[tuple[str, RobotError]] = []
            for instance in instances:
                try:
                    answer = await self._read("robot_stop", "stop", request, instance=instance)
                except RobotError as error:
                    failures.append((instance, error))
                    continue
                except Exception as error:
                    failures.append((instance, RobotError("robot.stop", FAILED, "internal", f"{type(error).__name__}: {error}")))
                    continue
                stopped.extend(answer.get("stopped") or [])
            if len(failures) == 1:
                raise failures[0][1]
            if failures:
                first = failures[0][1]
                raise RobotError("robot.stop", first.outcome, first.failure_kind, "; ".join(f"{instance}: {error.message}" for instance, error in failures))
            return {"stopped": stopped}

        return await self._governed("robot.stop", {"reason": reason}, check, run)

    # --- planner.* and brain.* -------------------------------------------

    async def _passthrough(self, op: str, args: dict) -> dict:
        """A planner or brain member of the robot with its arguments checked
        against the member's message format in the robot's pinned contract;
        a brain result with `success: false` fails."""
        contract, member = PASSTHROUGH_MEMBERS[op]
        try:
            schema = contract_schema(await self.port.request_format(contract, member))
        except RobotError as problem:
            error = RobotError(op, problem.outcome, problem.failure_kind, problem.message)
            self._record(op, args, error, 0.0)
            raise error from None

        def check() -> dict:
            filled = {**PASSTHROUGH_DEFAULTS.get(op, {}), **args}
            if op in ("brain.grab_item", "brain.place_item") and "target" not in filled:
                filled["target"] = {"position": [0.0, 0.0, 0.0]}
            checked = validate_schema(filled, schema, "")
            for key in ("gripper_name",):
                if key in checked:
                    self._gripper(checked[key], allow_empty=True)
            return checked

        async def run(request: dict) -> dict:
            if OPERATIONS[op].kind == "control":
                # A control operation runs while the task stops: no cancel signal.
                answer = await self._read(contract, member, request)
            else:
                answer = await self._tool(contract, member, request)
            if op in BRAIN_SUCCESS_OPS and answer.get("success") is False:
                message = str(answer.get("message") or "the brain reported success false")
                raise RobotError(op, *_brain_failure(message), message)
            return answer

        return await self._governed(op, args, check, run)

    async def get_planning_scene(self) -> dict:
        return await self._passthrough("planner.get_planning_scene", {})

    async def apply_collision_objects(self, objects: list) -> dict:
        return await self._passthrough("planner.apply_collision_objects", {"objects": objects})

    async def apply_attached_collision_object(self, **args: Any) -> dict:
        return await self._passthrough("planner.apply_attached_collision_object", args)

    async def set_allowed_collision(self, name: str, other_names: list, allowed: bool) -> dict:
        return await self._passthrough("planner.set_allowed_collision", {"name": name, "other_names": other_names, "allowed": allowed})

    async def clear_occupancy_map(self) -> dict:
        return await self._passthrough("planner.clear_occupancy_map", {})

    async def brain(self, action: str, **args: Any) -> dict:
        """`brain.<action>` of the robot's brain backend."""
        return await self.execute(f"brain.{action}", args)

    # --- Reconciliation --------------------------------------------------

    async def reconcile(self) -> dict:
        """Read the measured limb state until the arms hold still (two reads at
        least `reconcile_interval_s` apart whose joints differ by less than
        `reconcile_tolerance_rad`); then unlock motion. Returns the state."""
        started = time.monotonic()
        limits = self.limits
        last_change = None
        try:
            previous = await self._limb_state()
            for _ in range(max(1, limits.reconcile_attempts)):
                await asyncio.sleep(limits.reconcile_interval_s)
                current = await self._limb_state()
                before = np.asarray(previous.get("joint_positions") or [], dtype=np.float64)
                after = np.asarray(current.get("joint_positions") or [], dtype=np.float64)
                if before.shape == after.shape and before.size:
                    last_change = float(np.max(np.abs(after - before)))
                    if last_change < limits.reconcile_tolerance_rad and current.get("timestamp") != previous.get("timestamp"):
                        collision = await self._collision()
                        state = _state_of(current, collision)
                        with self._state_lock:
                            self._motion_locked = False
                            self._motion_lock_reason = ""
                        self.events.emit(
                            "reconciled", elapsed_s=round(time.monotonic() - started, 3), max_joint_change_rad=last_change, limb_state_ts=current.get("timestamp")
                        )
                        return state
                previous = current
        except RobotError as problem:
            error = RobotError("reconcile", UNAVAILABLE, problem.failure_kind, f"cannot read the limb state: {problem.message}")
            self.events.emit("reconcile_failed", outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
            raise error from None
        error = RobotError(
            "reconcile",
            FAILED,
            "not_still",
            f"the arms did not hold still within {limits.reconcile_attempts} reads (last change {last_change} rad)",
        )
        self.events.emit("reconcile_failed", outcome=error.outcome, failure_kind=error.failure_kind, message=error.message)
        raise error


# --- Helpers ---------------------------------------------------------------------


def _state_of(limb: dict, collision: dict) -> dict:
    """robot.state's answer from a limb_state and a collision_status record."""
    arms = {}
    positions = list(limb.get("joint_positions") or [])
    grasp_points = list(limb.get("grasp_points") or [])
    offset = 0
    for index, (name, count) in enumerate(zip(limb.get("arm_names") or [], limb.get("joints_per_arm") or [])):
        point = grasp_points[index] if index < len(grasp_points) else {}
        arms[name] = {
            "joints": positions[offset : offset + count],
            "position": point.get("position"),
            "orientation": point.get("orientation"),
        }
        offset += count
    grippers = dict(zip(limb.get("gripper_names") or [], limb.get("gripper_openings") or []))
    return {"timestamp": limb.get("timestamp"), "frame": limb.get("frame"), "arms": arms, "grippers": grippers, "collision": dict(collision or {})}


def _brain_failure(message: str) -> tuple[str, str]:
    """The outcome and failure kind of a brain result with success false,
    from the first words of its message, which say whether it was refused,
    cancelled or aborted, or failed."""
    words = message.lower()
    if words.startswith("refused") or " refused" in words[:60]:
        return REFUSED, "brain_refused"
    if words.startswith(("cancel", "abort")) or "was cancelled" in words or "was aborted" in words:
        return CANCELLED, "brain_cancelled"
    return FAILED, "brain_failed"


def _copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def _result_summary(value: Any) -> Any:
    """What an event keeps of an operation's value: frames by their header and
    depth validity, everything else as the event log summarises it."""
    if isinstance(value, Frame):
        summary = {
            "camera": value.camera,
            "timestamp": value.timestamp,
            "capture_index": value.capture_index,
            "rgb": list(value.rgb.shape),
        }
        if value.depth is not None:
            summary["depth"] = list(value.depth.shape)
            summary["depth_valid_fraction"] = round(float(np.mean(np.isfinite(value.depth))), 4)
        if value.notes:
            summary["notes"] = list(value.notes)
        return summary
    return value
