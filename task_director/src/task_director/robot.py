"""The port of one task to the robot of the node.

`RobotPort` calls the members of the robot's contracts through the node's
slots, which the launcher binds to the robot's instances (`Slots`), with the
modules that peppygen generates from the manifest:

- a service with the deadline of its member;
- an action with `fire_goal`, then follows the goal to its end. A cancel (the
  gateway's stop) or the deadline sends the goal its cancel, and the port
  waits up to `CANCEL_GRACE_S` more for the goal to end; a goal whose end the
  port cannot establish raises `GoalLost`. A caller that abandons the call
  (an asyncio cancellation) sends the cancel too;
- a topic through `TopicCache`: the latest messages of one stream of each
  instance, read as the first message that arrives after the read, waiting
  at most `FRESHNESS_S`.

The gateway speaks plain values, as the canonical mapping of peppy writes
them: a request is a dict, a time an RFC 3339 UTC text and bytes base64
text. The port turns them into the generated messages and back
(`to_message`, `to_plain`); a topic message keeps its bytes.

Every failure is a `RobotError` with the outcome convention of
`brainlib.errors`: refused (the robot would not take the call), failed (the
call ran and did not succeed), cancelled, and unavailable (nothing answered,
or a slot the launcher left unbound: `not_offered`, naming the contract and
the slot). Its operation is `<contract>.<member>`; the gateway names it by
its own operation.

An instance is named by the id it runs under in the robot's copy (chest,
wrist_left, ...), as sensor_mounts names the cameras; `decode_color` and
`decode_depth` turn the raw frames of a camera into arrays.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import contextlib
import dataclasses
import importlib
import logging
import re
import time
import types
import typing
from collections import deque
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

import capnp
import cv2
import numpy as np

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError

log = logging.getLogger(__name__)

# Every contract the gateway calls, at this tag.
TAG = "v1"

# The slot of each contract the gateway calls, where its link_id is not the
# name of the contract (peppy.json5).
SLOTS = {
    "limb_motion": "limb_motion",
    "limb_state": "limb_state",
    "postures": "postures",
    "robot_stop": "robot_stop",
    "sensor_mounts": "sensor_mounts",
    "transform_lookup": "transform_lookup",
    "robot_identity": "robot_identity",
    "robot_guide": "robot_guide",
    "workspace": "workspace",
    "collision_status": "collision_status",
    "motion_planning": "motion_planning",
    "rgb_camera": "color_cameras",
    "rgbd_camera": "rgbd_cameras",
    "camera_geometry": "camera_geometry",
    "item_perception": "item_perception",
    "item_manipulation": "item_manipulation",
    "brain_model": "brain_model",
}

# The members with the mark moves_robot in their contracts: they run until
# the caller's own deadline.
MOVES_ROBOT = frozenset(
    {
        ("limb_motion", "move_arm"),
        ("limb_motion", "move_arm_joints"),
        ("limb_motion", "move_gripper"),
        ("limb_motion", "execute_joint_path"),
        ("postures", "move_to_ready"),
        ("postures", "move_to_home"),
        ("item_manipulation", "grab_item"),
        ("item_manipulation", "place_item"),
        ("item_manipulation", "drop_item"),
    }
)

# The fields of type time in the messages of those contracts. A generated
# message holds a time as float seconds since the epoch, as it holds an f64,
# so the port tells them apart by name (tests/test_robot.py checks the
# generated schemas against this set).
TIME_FIELDS = frozenset({"timestamp", "source_timestamp", "target_timestamp", "map_stamp"})

# The deadline of each member (s), as the robots' MCP exposure gives them. A
# member with the mark moves_robot runs until the caller's own deadline.
DEADLINES_S: dict[tuple[str, str], float] = {
    ("robot_identity", "get_identity"): 2.0,
    ("limb_state", "get_limb_names"): 2.0,
    ("sensor_mounts", "describe_sensors"): 2.0,
    ("robot_guide", "get_guide"): 2.0,
    ("camera_geometry", "get_color_intrinsics"): 2.0,
    ("camera_geometry", "get_depth_intrinsics"): 2.0,
    ("rgbd_camera", "depth_stream_info"): 2.0,
    ("transform_lookup", "lookup_transform"): 3.0,
    ("workspace", "describe_workspace"): 15.0,
    ("workspace", "check_positions"): 15.0,
    ("limb_motion", "check_arm_move"): 5.0,
    ("motion_planning", "describe_arms"): 2.0,
    ("motion_planning", "plan_joint_path"): 65.0,
    ("motion_planning", "plan_cartesian_path"): 15.0,
    ("motion_planning", "check_joint_path"): 15.0,
    ("motion_planning", "get_planning_scene"): 2.0,
    ("motion_planning", "apply_collision_objects"): 2.0,
    ("motion_planning", "apply_attached_collision_object"): 2.0,
    ("motion_planning", "set_allowed_collision"): 2.0,
    ("motion_planning", "clear_occupancy_map"): 2.0,
    ("robot_stop", "stop"): 2.0,
    ("item_perception", "scan_items"): 30.0,
    ("item_perception", "identify_item"): 30.0,
    ("item_manipulation", "abort"): 5.0,
    ("item_manipulation", "get_state"): 2.0,
    ("brain_model", "forget"): 2.0,
}
# The deadline of a member the table does not name (s).
DEFAULT_DEADLINE_S = 30.0
# How long a producer may take to admit a goal (s).
ADMISSION_S = 10.0
# How long a goal may take to end after its cancel (s); then its end is unknown.
CANCEL_GRACE_S = 15.0
# How long the cancel of an abandoned goal may take to reach its producer (s).
ABANDON_CANCEL_S = 5.0
# How long the port waits for how a goal ended, cancel and deadline aside (s).
RESULT_WAIT_S = 86400.0
# How often the follower of a goal looks at the cancel signal (s).
POLL_S = 0.02
# A read of a stream waits this long for a message newer than the read (s).
FRESHNESS_S = 2.0
# The latest messages a stream keeps per instance.
KEEP_MESSAGES = 8

# The text of the ValueError of a generated module for a failure kind that its
# member does not declare.
UNDECLARED_KIND = re.compile(r"^(?P<kind>'[^']*'|\"[^\"]*\") is not a failure kind of \S+ \(message: (?P<message>.*)\)$", re.S)

# The raw encodings of the frames the port decodes.
COLOR_ENCODINGS = ("rgb8", "bgr8", "jpeg", "mjpeg")
DEPTH_ENCODINGS = ("z16", "16uc1", "mono16")


class CancelSignal(Protocol):
    def is_set(self) -> bool: ...


class GoalLost(RobotError):
    """A goal whose end the port could not establish: the robot may still be
    moving, or may have ended the move in any way."""

    def __init__(self, operation: str, message: str):
        super().__init__(operation, UNAVAILABLE, "goal_lost", message)


# --- The slots ---------------------------------------------------------------------


def instance_name(member: Any) -> str:
    """The name of a bound member: the id it runs under in its copy
    (`chest` for `alpha_chest` of copy `alpha`), else its instance id."""
    producer = member.producer
    copy = getattr(member, "copy", None)
    within = getattr(copy, "instance_id", None) if copy is not None else None
    return within or producer.instance_id


class Slots:
    """The robot's contracts as the launcher bound them to the node's slots:
    the bound instances of each, and the generated module of each member."""

    def __init__(self, node_runner: Any, package: str = "peppygen"):
        self.node_runner = node_runner
        self.package = package
        self._modules: dict[tuple[str, str], tuple[Any, str] | None] = {}

    def members(self, contract: str) -> list[tuple[str, Any]]:
        """(name, producer) of each instance bound to the slot of `contract`,
        in plan order; none for a vacant slot."""
        link = SLOTS.get(contract)
        if link is None:
            return []
        return [(instance_name(member), member.producer) for member in self.node_runner.bound_members(link)]

    def module(self, contract: str, member: str) -> tuple[Any, str] | None:
        """The generated module of a member, with its kind (action, service
        or topic); None for a member the manifest does not consume."""
        key = (contract, member)
        if key not in self._modules:
            self._modules[key] = self._find(SLOTS.get(contract), member)
        return self._modules[key]

    def _find(self, link: str | None, member: str) -> tuple[Any, str] | None:
        if link is None:
            return None
        for package, kind in (("consumed_actions", "action"), ("consumed_services", "service"), ("consumed_topics", "topic")):
            name = f"{self.package}.{package}.{link}.{member}"
            try:
                return importlib.import_module(name), kind
            except ModuleNotFoundError as error:
                if not name.startswith(error.name or "\0"):
                    raise
        return None


# --- Messages ------------------------------------------------------------------------


def time_text(seconds: float) -> str:
    """Seconds since the epoch as RFC 3339 UTC with nanoseconds, as the
    canonical mapping writes a time."""
    whole = int(seconds // 1)
    nanos = round((seconds - whole) * 1_000_000_000)
    if nanos >= 1_000_000_000:
        whole, nanos = whole + 1, nanos - 1_000_000_000
    return datetime.fromtimestamp(whole, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanos:09d}Z"


def time_seconds(text: str) -> float:
    """An RFC 3339 time as float seconds since the epoch."""
    from .gateway import time_ns

    return time_ns(text) / 1_000_000_000


def to_plain(value: Any, name: str = "", *, keep_bytes: bool = False) -> Any:
    """A generated message as plain values: dicts, lists, numbers, text, a
    time as RFC 3339 text, bytes as base64 text (kept as bytes with
    `keep_bytes`). An absent optional field is left out."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        plain = {}
        for item in dataclasses.fields(value):
            field_value = getattr(value, item.name)
            if field_value is not None:
                plain[item.name] = to_plain(field_value, item.name, keep_bytes=keep_bytes)
        return plain
    if isinstance(value, (list, tuple)):
        return [to_plain(item, name, keep_bytes=keep_bytes) for item in value]
    if isinstance(value, (bytes, bytearray)):
        return bytes(value) if keep_bytes else base64.b64encode(value).decode()
    if isinstance(value, float) and name in TIME_FIELDS:
        return time_text(value)
    return value


def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def _optional(hint: Any) -> tuple[Any, bool]:
    """The type under `Optional[...]`, and whether it was optional."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        options = [item for item in typing.get_args(hint) if item is not type(None)]
        if len(options) == 1 and len(options) < len(typing.get_args(hint)):
            return options[0], True
    return hint, False


def to_message(hint: Any, value: Any, path: str = "", name: str = "") -> Any:
    """The generated message of type `hint` for the plain `value`; raises
    ValueError naming the field for a value that does not fit."""
    where = path or "the request"
    if dataclasses.is_dataclass(hint):
        if not isinstance(value, dict):
            raise ValueError(f"`{where}` must be an object")
        hints = _hints(hint)
        known = {item.name for item in dataclasses.fields(hint)}
        unknown = sorted(set(value) - known)
        if unknown:
            raise ValueError(f"`{path + '.' if path else ''}{unknown[0]}` is not a field; the fields are {', '.join(sorted(known)) or 'none'}")
        kwargs = {}
        for item in dataclasses.fields(hint):
            inner, optional = _optional(hints[item.name])
            field_path = f"{path}.{item.name}" if path else item.name
            if value.get(item.name) is None:
                if not optional:
                    raise ValueError(f"`{field_path}` is required")
                kwargs[item.name] = None
                continue
            kwargs[item.name] = to_message(inner, value[item.name], field_path, item.name)
        return hint(**kwargs)
    if typing.get_origin(hint) is list:
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"`{where}` must be a list")
        (items,) = typing.get_args(hint) or (Any,)
        return [to_message(items, item, f"{path}[{index}]", name) for index, item in enumerate(value)]
    if hint is bool:
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"`{where}` must be true or false")
        return bool(value)
    if hint is float:
        if name in TIME_FIELDS and isinstance(value, str):
            try:
                return time_seconds(value)
            except ValueError as problem:
                raise ValueError(f"`{where}`: {problem}") from None
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"`{where}` must be a number")
        return float(value)
    if hint is int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or float(value) != int(value):
            raise ValueError(f"`{where}` must be a whole number")
        return int(value)
    if hint is str:
        if not isinstance(value, str):
            raise ValueError(f"`{where}` must be text")
        return value
    if hint is bytes:
        if isinstance(value, (bytes, bytearray)):
            return bytes(value)
        try:
            return base64.b64decode(value, validate=True)
        except Exception:
            raise ValueError(f"`{where}` must be base64 text") from None
    return value


def message_format(hint: Any, name: str = "") -> Any:
    """The message format, as a contract writes it, of a generated type: the
    gateway checks a passthrough call's arguments against it."""
    if dataclasses.is_dataclass(hint):
        hints = _hints(hint)
        fields = {}
        for item in dataclasses.fields(hint):
            inner, optional = _optional(hints[item.name])
            described = message_format(inner, item.name)
            if optional:
                described = {**described, "$optional": True} if isinstance(described, dict) else {"$type": described, "$optional": True}
            fields[item.name] = described
        return fields
    if typing.get_origin(hint) is list:
        (items,) = typing.get_args(hint) or (Any,)
        return {"$type": "array", "$items": message_format(items, name)}
    if hint is float:
        return "time" if name in TIME_FIELDS else "f64"
    return {bool: "bool", int: "i32", str: "string", bytes: "bytes"}.get(hint, {})


# --- Streams -----------------------------------------------------------------------


class TopicCache:
    """The latest messages of one topic of the instances of one slot, read
    from one subscription by a task of its own."""

    def __init__(self, subscription: Any, label: str, name_of: Callable[[Any], str], *, keep: int = KEEP_MESSAGES):
        self.label = label
        self._name_of = name_of
        self._keep = keep
        self._messages: dict[str, deque[tuple[int, dict]]] = {}
        self._counts: dict[str, int] = {}
        self._closed: str | None = None
        self._changed = asyncio.Condition()
        self._task = asyncio.create_task(self._pump(subscription), name=f"stream {label}")

    async def _pump(self, subscription: Any) -> None:
        why = "the subscription ended"
        try:
            while True:
                try:
                    item = await subscription.next()
                except (ValueError, TypeError, capnp.KjException) as error:  # a message that does not decode
                    log.warning("%s: a message does not decode: %s", self.label, error)
                    continue
                if item is None:
                    break
                producer, message = item
                name = self._name_of(producer)
                plain = to_plain(message, keep_bytes=True)
                async with self._changed:
                    count = self._counts.get(name, 0) + 1
                    self._counts[name] = count
                    self._messages.setdefault(name, deque(maxlen=self._keep)).append((count, plain))
                    self._changed.notify_all()
        except asyncio.CancelledError:
            why = "the stream was closed"
            raise
        except Exception as error:
            why = f"the subscription failed: {error!r}"
        finally:
            self._closed = why
            async with self._changed:
                self._changed.notify_all()

    async def read(self, name: str, *, wait_s: float = FRESHNESS_S, min_capture_index: int | None = None) -> dict:
        """The first message of instance `name` that arrives after the read.
        With `min_capture_index`, the oldest kept message whose header's
        capture index is at least that, or else the first such message that
        arrives."""
        label = f"{name}/{self.label}"
        async with self._changed:
            kept = self._messages.get(name, ())
            if min_capture_index is not None:
                old = [message for _, message in kept if capture_index(message) >= min_capture_index]
                if old:
                    return min(old, key=capture_index)
            start = self._counts.get(name, 0)

            def fits(count: int, message: dict) -> bool:
                return count > start and (min_capture_index is None or capture_index(message) >= min_capture_index)

            def arrived() -> bool:
                return self._closed is not None or any(fits(count, message) for count, message in self._messages.get(name, ()))

            try:
                await asyncio.wait_for(self._changed.wait_for(arrived), wait_s)
            except TimeoutError:
                if self._counts.get(name, 0) == 0:
                    raise RobotError(label, UNAVAILABLE, "no_message", f"{label} gave no message in {wait_s:.1f} s") from None
                raise RobotError(label, UNAVAILABLE, "stale", f"{label} gave no new message in {wait_s:.1f} s") from None
            for count, message in self._messages.get(name, ()):
                if fits(count, message):
                    return message
            raise RobotError(label, UNAVAILABLE, "no_stream", f"{label}: {self._closed}")

    async def close(self) -> None:
        """End the reader and let the subscription go at once. The cancelled
        reader's task keeps its CancelledError, whose traceback holds this
        cache and the subscription: while the cache holds the task, only the
        cyclic collector frees them, and until then the subscription's
        queue fills on the wire. A full queue (peppylib's Backpressure
        buffer) holds up every message of the node's session, its health
        checks included, and the daemon kills the node."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def capture_index(message: dict | None) -> int:
    header = (message or {}).get("header") or {}
    try:
        return int(header.get("capture_index"))
    except (TypeError, ValueError):
        return -1


def _samples(message: dict) -> tuple[bytes, int, int]:
    data = message.get("data")
    if isinstance(data, str):
        data = base64.b64decode(data)
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("the frame carries no data")
    width, height = int(message.get("width") or 0), int(message.get("height") or 0)
    return bytes(data), width, height


def decode_color(message: dict) -> np.ndarray:
    """A colour frame (rgb8, bgr8, jpeg or mjpeg) as H x W x 3 uint8 RGB."""
    blob, width, height = _samples(message)
    encoding = str(message.get("encoding", "")).lower()
    if encoding in ("rgb8", "bgr8"):
        if len(blob) != width * height * 3:
            raise ValueError(f"a {width} x {height} {encoding} frame needs {width * height * 3} bytes, not {len(blob)}")
        picture = np.frombuffer(blob, dtype=np.uint8).reshape(height, width, 3)
        return np.ascontiguousarray(picture[:, :, ::-1]) if encoding == "bgr8" else picture.copy()
    if encoding in ("jpeg", "mjpeg"):
        picture = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            raise ValueError("the colour picture does not decode")
        return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    raise ValueError(f"colour encoding {encoding!r} is not one of {', '.join(COLOR_ENCODINGS)}")


def decode_depth(message: dict, depth_unit: float) -> np.ndarray:
    """A depth frame of u16 little-endian samples (z16, 16UC1 or mono16) as
    h x w float32 meters, NaN where the camera measured nothing (sample 0)."""
    blob, width, height = _samples(message)
    encoding = str(message.get("encoding", "")).lower()
    if encoding not in DEPTH_ENCODINGS:
        raise ValueError(f"depth encoding {encoding!r} is not one of z16, 16UC1, mono16")
    if len(blob) != width * height * 2:
        raise ValueError(f"a {width} x {height} {encoding} frame needs {width * height * 2} bytes, not {len(blob)}")
    samples = np.frombuffer(blob, dtype="<u2").reshape(height, width)
    depth = samples.astype(np.float32) * np.float32(depth_unit)
    depth[samples == 0] = np.nan
    return depth


# --- The port --------------------------------------------------------------------------


class RobotPort:
    """The contracts of the node's robot, called through its slots."""

    def __init__(self, slots: Slots, robot: str, *, cancel_grace_s: float = CANCEL_GRACE_S):
        self.slots = slots
        self.robot = robot
        self.cancel_grace_s = cancel_grace_s
        self._streams: dict[tuple[str, str], TopicCache] = {}
        self._opening: dict[tuple[str, str], asyncio.Lock] = {}

    # --- what the robot offers ------------------------------------------

    def implementers(self, contract: str) -> list[str]:
        """The names of the instances bound to the slot of `contract`."""
        return [name for name, _ in self.slots.members(contract)]

    def offers(self, contract: str) -> bool:
        return bool(self.slots.members(contract))

    def _unbound(self, contract: str, operation: str, where: str = "") -> RobotError:
        slot = SLOTS.get(contract)
        why = f"its slot {slot} is not bound" if slot else "the task director does not consume it"
        return RobotError(operation, UNAVAILABLE, "not_offered", f"robot {self.robot} offers the task director no {contract}:{TAG}{where} ({why})")

    def _target(self, contract: str, instance: str | None, operation: str) -> tuple[str, Any]:
        found = self.slots.members(contract)
        if instance is not None:
            found = [item for item in found if item[0] == instance]
        if not found:
            raise self._unbound(contract, operation, f" on instance {instance}" if instance is not None else "")
        if len(found) > 1:
            names = ", ".join(name for name, _ in found)
            raise RobotError(operation, UNAVAILABLE, "ambiguous", f"robot {self.robot} offers {contract}:{TAG} on several instances ({names}); name one")
        return found[0]

    def _module(self, contract: str, member: str, operation: str) -> tuple[Any, str]:
        found = self.slots.module(contract, member)
        if found is None:
            raise RobotError(operation, UNAVAILABLE, "not_offered", f"the task director does not consume {contract}:{TAG} {member}")
        return found

    async def request_format(self, contract: str, member: str, *, instance: str | None = None) -> dict:
        """The message format of the request of a service, or of the goal of
        an action, as its contract writes it ({} for none)."""
        operation = f"{contract}.{member}"
        self._target(contract, instance, operation)
        module, kind = self._module(contract, member, operation)
        message = getattr(module, "GoalRequest" if kind == "action" else "Request", None)
        return {} if message is None or kind == "topic" else message_format(message)

    # --- calls ------------------------------------------------------------

    async def call(
        self,
        contract: str,
        member: str,
        request: dict,
        *,
        instance: str | None = None,
        cancel: CancelSignal | None = None,
        deadline_s: float | None = None,
        on_goal: Callable[[str], Any] | None = None,
    ) -> dict:
        """Call a service or an action of the robot and return its response
        or result. `cancel` and `deadline_s` end an action early; `on_goal`
        receives the id of an action's goal once it runs."""
        operation = f"{contract}.{member}"
        _, target = self._target(contract, instance, operation)
        module, kind = self._module(contract, member, operation)
        if kind == "topic":
            raise RobotError(operation, REFUSED, "rejected", f"{member} is a topic of {contract}; read it")
        member_deadline = DEADLINES_S.get((contract, member), DEFAULT_DEADLINE_S)
        if deadline_s is None:
            deadline_s = member_deadline
        elif (contract, member) not in MOVES_ROBOT:
            deadline_s = min(deadline_s, member_deadline)
        message_type = getattr(module, "GoalRequest" if kind == "action" else "Request", None)
        try:
            message = () if message_type is None else (to_message(message_type, request),)
        except ValueError as problem:
            raise RobotError(operation, REFUSED, "rejected", str(problem)) from None
        if cancel is not None and cancel.is_set():
            raise RobotError(operation, CANCELLED, "cancelled", "cancelled before it was sent")
        if kind == "service":
            return await self._service(module, target, message, deadline_s, operation)
        return await self._action(module, target, message, cancel, deadline_s, on_goal, operation)

    async def _service(self, module: Any, target: Any, message: tuple, deadline_s: float, operation: str) -> dict:
        try:
            response = await module.poll(self.slots.node_runner, target, *message, deadline_s)
        except TimeoutError:
            raise RobotError(operation, FAILED, "timeout", f"no answer within {deadline_s:g} s") from None
        except ConnectionError as error:
            raise RobotError(operation, UNAVAILABLE, "unreachable", f"the instance does not answer: {error}") from None
        except (ValueError, TypeError) as error:
            if UNDECLARED_KIND.match(str(error)):
                raise _failure(operation, error) from None
            raise _unsent(operation, error) from None
        except Exception as error:
            raise _failure(operation, error) from None
        return {} if response is None else to_plain(response.data)

    async def _action(
        self,
        module: Any,
        target: Any,
        message: tuple,
        cancel: CancelSignal | None,
        deadline_s: float,
        on_goal: Callable[[str], Any] | None,
        operation: str,
    ) -> dict:
        runner = self.slots.node_runner
        started = time.monotonic()
        try:
            handle = await module.ActionHandle.fire_goal(runner, target, *message, ADMISSION_S)
        except TimeoutError:
            # peppylib cancels a goal whose admission timed out; it may have run.
            raise GoalLost(operation, f"the goal got no admission within {ADMISSION_S:g} s and was cancelled") from None
        except ConnectionError as error:
            raise RobotError(operation, UNAVAILABLE, "unreachable", f"the instance does not answer: {error}") from None
        except (ValueError, TypeError) as error:
            raise _refused(operation, error) from None
        except Exception as error:
            raise _failure(operation, error) from None
        if not handle.accepted:
            refusal = handle.refusal
            raise RobotError(operation, REFUSED, _kind_of(refusal), getattr(refusal, "message", str(refusal)))
        if on_goal is not None:
            on_goal(str(getattr(getattr(handle, "_inner", None), "goal_id", "") or id(handle)))
        ending = asyncio.ensure_future(handle.get_result(RESULT_WAIT_S))
        why: str | None = None
        try:
            while not ending.done():
                if cancel is not None and cancel.is_set():
                    why = "cancel"
                elif time.monotonic() - started >= deadline_s:
                    why = "deadline"
                if why is not None:
                    break
                await asyncio.wait({ending}, timeout=POLL_S)
            if why is not None:
                with contextlib.suppress(Exception):
                    await handle.cancel_goal(ABANDON_CANCEL_S)
                done, _ = await asyncio.wait({ending}, timeout=self.cancel_grace_s)
                if not done:
                    raise GoalLost(operation, f"the goal did not end within {self.cancel_grace_s:g} s of its cancel")
            outcome = ending.result()
        except asyncio.CancelledError:
            if why is None:
                await _cancel_abandoned(handle)
            raise
        except (TimeoutError, ConnectionError) as error:
            raise GoalLost(operation, f"how the goal ended is unknown: {error!r}") from None
        except RobotError:
            raise
        except Exception as error:
            raise _failure(operation, error) from None
        finally:
            if not ending.done():
                ending.cancel()
        return _outcome_of(operation, outcome, why, deadline_s)

    # --- streams ----------------------------------------------------------

    async def read(self, contract: str, topic: str, *, instance: str | None = None, min_capture_index: int | None = None) -> dict:
        """The first message of a topic of the robot that arrives after the
        read (see TopicCache.read)."""
        operation = f"{contract}.{topic}"
        name, _ = self._target(contract, instance, operation)
        stream = await self._stream(contract, topic, operation)
        return await stream.read(name, min_capture_index=min_capture_index)

    async def _stream(self, contract: str, topic: str, operation: str) -> TopicCache:
        key = (contract, topic)
        lock = self._opening.setdefault(key, asyncio.Lock())
        async with lock:
            stream = self._streams.get(key)
            if stream is not None:
                return stream
            module, kind = self._module(contract, topic, operation)
            if kind != "topic":
                raise RobotError(operation, REFUSED, "rejected", f"{topic} is no topic of {contract}")
            try:
                subscription = await module.subscribe(self.slots.node_runner)
            except Exception as error:
                raise RobotError(operation, UNAVAILABLE, "no_stream", f"cannot subscribe to {topic} of {contract}: {error}") from None
            stream = TopicCache(subscription, topic, self._name_of(contract))
            self._streams[key] = stream
            return stream

    def _name_of(self, contract: str) -> Callable[[Any], str]:
        def name_of(producer: Any) -> str:
            for name, bound in self.slots.members(contract):
                if (bound.core_node, bound.instance_id) == (producer.core_node, producer.instance_id):
                    return name
            return producer.instance_id

        return name_of

    async def close(self) -> None:
        """End every subscription of the port."""
        streams, self._streams = list(self._streams.values()), {}
        for stream in streams:
            await stream.close()


def _kind_of(failure: Any) -> str:
    kind = getattr(failure, "kind", None)
    if kind is not None:
        return str(getattr(kind, "value", kind))
    args = list(getattr(failure, "args", ())) + [""]
    return str(args[0]) or "rejected"


def _unsent(operation: str, error: Exception) -> RobotError:
    """The RobotError of a request that the generated module refused while
    it built it, before anything was sent: refused `rejected`."""
    return RobotError(operation, REFUSED, "rejected", f"the request does not fit {operation}: {error}")


def _refused(operation: str, error: Exception) -> RobotError:
    """The RobotError of a ValueError or TypeError of `fire_goal`: the
    producer refused the goal with a kind that its member does not declare
    (refused with that kind), or the request was refused before it was sent
    (`rejected`). The robot ran nothing either way."""
    match = UNDECLARED_KIND.match(str(error))
    if match is None:
        return _unsent(operation, error)
    kind, message = ast.literal_eval(match["kind"]), match["message"]
    with contextlib.suppress(ValueError, SyntaxError):
        message = ast.literal_eval(message)
    return RobotError(operation, REFUSED, str(kind) or "rejected", str(message))


def _failure(operation: str, error: Exception) -> RobotError:
    """The RobotError of an error reply or of an undeclared failure kind."""
    from peppylib import FailureError

    if isinstance(error, FailureError):
        message = getattr(error, "message", None)
        if message is None:
            message = (list(error.args) + ["", ""])[1]
        return RobotError(operation, FAILED, _kind_of(error), str(message))
    if isinstance(error, ValueError) and "is not a failure kind" in str(error):
        return RobotError(operation, FAILED, "undeclared_failure", str(error))
    return RobotError(operation, FAILED, "call_error", f"{type(error).__name__}: {error}")


def _outcome_of(operation: str, outcome: Any, why: str | None, deadline_s: float) -> dict:
    """The result of an ended goal, or its failure. A goal the port cancelled
    for its deadline fails `deadline`; one cancelled for a stop ends
    cancelled; unless the producer completed or failed it first."""
    status = getattr(outcome.status, "name", str(outcome.status)).lower()
    if status == "completed":
        return {} if outcome.data is None else to_plain(outcome.data)
    if status == "cancelled":
        reason = outcome.cancel_reason or "cancelled"
        if why == "deadline":
            raise RobotError(operation, FAILED, "deadline", f"the operation's deadline of {deadline_s:g} s passed; {reason}")
        raise RobotError(operation, CANCELLED, "cancelled", reason)
    if status == "failed":
        failure = outcome.failure
        kind = "" if failure is None else _kind_of(failure)
        message = getattr(failure, "message", "") or "the goal failed"
        if why is not None and kind in ("", "cancelled", "canceled", "aborted"):
            if why == "deadline":
                raise RobotError(operation, FAILED, "deadline", f"the operation's deadline of {deadline_s:g} s passed; {message}")
            raise RobotError(operation, CANCELLED, "cancelled", message)
        raise RobotError(operation, FAILED, kind or "goal_failed", message)
    # abandoned (its producer went away) or expired: how it ended is unknown.
    raise GoalLost(operation, f"the goal ended {status}: how the robot ended it is unknown")


async def _cancel_abandoned(handle: Any) -> None:
    """Send the cancel of a goal whose caller abandoned it, in a task of its
    own, so a further cancellation of the caller does not cut it short."""
    sending = asyncio.ensure_future(handle.cancel_goal(ABANDON_CANCEL_S))
    sending.add_done_callback(lambda done: done.cancelled() or done.exception())
    with contextlib.suppress(Exception):
        await asyncio.shield(sending)
