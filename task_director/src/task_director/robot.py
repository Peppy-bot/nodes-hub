"""The native port of one task to one robot.

`RobotPort` calls the members of the contracts of one robot through the codec
API of peppy, as the node itself: it finds the robot, its instances and the
pins of their contracts in the fleet listing, reads the pinned documents, and
calls

- a service with the deadline of its member;
- an action with `send_goal`, then follows the goal to its end. A cancel (the
  gateway's stop) or the deadline sends the goal its cancel, and the port
  waits up to `CANCEL_GRACE_S` more for the goal to end; a goal whose end the
  port cannot establish raises `GoalLost`. A caller that abandons the call
  (an asyncio cancellation) sends the cancel too. Before each member with the
  mark `moves_robot`, the port asks the daemon (`robot_leases.check_move`)
  and does not send a member the daemon refuses;
- a topic through `TopicCache`: the latest messages of one stream, read as
  the first message that arrives after the read, waiting at most
  `FRESHNESS_S`.

Every failure is a `RobotError` with the outcome convention of
`brainlib.errors`: refused (the robot, the stack or the codec would not take
the call), failed (the call ran and did not succeed), cancelled, and
unavailable (nothing answered). Its operation is `<contract>.<member>`; the
gateway names it by its own operation.

A camera is an instance of the robot named by its name in the copy (chest,
wrist_left, ...); `decode_color` and `decode_depth` turn its raw frames into
arrays.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import cv2
import numpy as np

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError

from .fleet import Fleet, Instance, Robot, Unanswered

log = logging.getLogger(__name__)

# Every contract the gateway calls, at this tag.
TAG = "v1"
MOVES_ROBOT = "moves_robot"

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
# The latest messages a stream keeps.
KEEP_MESSAGES = 8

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


@dataclass(frozen=True)
class NodeIdentity:
    """Who the node is on the messaging: what every codec call sends as."""

    messenger: Any
    core_node: str
    instance_id: str

    @classmethod
    def of(cls, node_runner: Any) -> "NodeIdentity":
        return cls(node_runner.messenger(), node_runner.bound_core_node(), node_runner.bound_instance_id())


class Contracts:
    """The parsed contract documents and the codec clients of their members,
    by the sha256 of the document, for the node's life."""

    def __init__(self, fleet: Fleet):
        self._fleet = fleet
        self._parsed: dict[str, Any] = {}
        self._clients: dict[tuple[str, str], Any] = {}

    async def contract(self, name: str, sha256: str) -> Any:
        parsed = self._parsed.get(sha256)
        if parsed is None:
            from peppylib import codec

            parsed = codec.Contract.parse(await self._fleet.document(name, TAG, sha256))
            self._parsed[sha256] = parsed
        return parsed

    def client(self, contract: Any, sha256: str, kind: str, member: str) -> Any:
        """The codec client of a service or an action (`kind`) of the contract."""
        key = (sha256, member)
        client = self._clients.get(key)
        if client is None:
            from peppylib import codec

            client = (codec.ServiceClient if kind == "service" else codec.ActionClient)(contract, member)
            self._clients[key] = client
        return client

    async def subscribe(self, identity: NodeIdentity, contract: Any, topic: str, producer: Any) -> Any:
        from peppylib import codec

        return await codec.TopicConsumer.subscribe(identity.messenger, identity.core_node, identity.instance_id, contract, topic, producer)


def producer_of(instance: Instance) -> Any:
    from peppylib import ProducerRef

    return ProducerRef(instance.core_node, instance.instance)


# --- Streams -----------------------------------------------------------------------


class TopicCache:
    """The latest messages of one topic of one instance, read from a
    subscription by a task of its own."""

    def __init__(self, consumer: Any, label: str, *, keep: int = KEEP_MESSAGES):
        self.label = label
        self._messages: deque[tuple[int, dict]] = deque(maxlen=keep)
        self._count = 0
        self._closed: str | None = None
        self._changed = asyncio.Condition()
        self._task = asyncio.create_task(self._pump(consumer), name=f"stream {label}")

    async def _pump(self, consumer: Any) -> None:
        why = "the subscription ended"
        try:
            while True:
                try:
                    item = await consumer.next_message()
                except ValueError as error:  # a message that does not decode
                    log.warning("%s: a message does not decode: %s", self.label, error)
                    continue
                if item is None:
                    break
                _, message = item
                async with self._changed:
                    self._count += 1
                    self._messages.append((self._count, message))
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

    async def read(self, *, wait_s: float = FRESHNESS_S, min_capture_index: int | None = None) -> dict:
        """The first message that arrives after the read. With
        `min_capture_index`, the oldest kept message whose header's capture
        index is at least that, or else the first such message that arrives."""
        operation = self.label
        async with self._changed:
            if min_capture_index is not None:
                kept = [message for _, message in self._messages if capture_index(message) >= min_capture_index]
                if kept:
                    return min(kept, key=capture_index)
            start = self._count

            def arrived() -> bool:
                if self._closed is not None:
                    return True
                return any(count > start and (min_capture_index is None or capture_index(message) >= min_capture_index) for count, message in self._messages)

            try:
                await asyncio.wait_for(self._changed.wait_for(arrived), wait_s)
            except TimeoutError:
                if self._count == 0:
                    raise RobotError(operation, UNAVAILABLE, "no_message", f"{self.label} gave no message in {wait_s:.1f} s") from None
                raise RobotError(operation, UNAVAILABLE, "stale", f"{self.label} gave no new message in {wait_s:.1f} s") from None
            for count, message in self._messages:
                if count > start and (min_capture_index is None or capture_index(message) >= min_capture_index):
                    return message
            raise RobotError(operation, UNAVAILABLE, "no_stream", f"{self.label}: {self._closed}")

    async def close(self) -> None:
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)


def capture_index(message: dict | None) -> int:
    header = (message or {}).get("header") or {}
    try:
        return int(header.get("capture_index"))
    except (TypeError, ValueError):
        return -1


def _samples(message: dict) -> tuple[bytes, int, int]:
    data = message.get("data")
    if not isinstance(data, str):
        raise ValueError("the frame carries no data")
    width, height = int(message.get("width") or 0), int(message.get("height") or 0)
    return base64.b64decode(data), width, height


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


@dataclass(frozen=True)
class _Member:
    """A contract of the robot on one of its instances."""

    contract: Any
    sha256: str
    instance: Instance


class RobotPort:
    """The contracts of one robot, called natively."""

    def __init__(self, identity: NodeIdentity, fleet: Fleet, contracts: Contracts, robot: Robot, *, cancel_grace_s: float = CANCEL_GRACE_S):
        self.identity = identity
        self.fleet = fleet
        self.contracts = contracts
        self.robot = robot.name
        self._robot = robot
        self.cancel_grace_s = cancel_grace_s
        self._streams: dict[tuple[str, str, str], TopicCache] = {}
        self._opening: dict[tuple[str, str, str], asyncio.Lock] = {}

    @classmethod
    async def open(cls, identity: NodeIdentity, fleet: Fleet, contracts: Contracts, robot: str) -> "RobotPort":
        """The port of `robot` in a fresh listing; raises RobotError
        `unknown_robot` when the fleet lists no such robot."""
        try:
            listing = await fleet.refresh()
        except Exception as error:
            raise RobotError("robot.info", UNAVAILABLE, "no_listing", f"the daemon gave no fleet listing: {error}") from None
        found = listing.robot(robot)
        if found is None:
            names = ", ".join(item.name for item in listing.robots) or "none"
            raise RobotError("robot.info", UNAVAILABLE, "unknown_robot", f"the fleet lists no robot `{robot}` (it lists {names})")
        return cls(identity, fleet, contracts, found)

    # --- what the robot offers ------------------------------------------

    def implementers(self, contract: str) -> list[str]:
        """The names in the copy of the instances that implement `contract`."""
        return [instance.name for instance, _ in self._robot.implementers(contract, TAG)]

    def offers(self, contract: str) -> bool:
        return bool(self._robot.implementers(contract, TAG))

    async def _member(self, contract: str, instance: str | None, operation: str) -> _Member:
        found = self._robot.implementers(contract, TAG)
        if instance is not None:
            found = [item for item in found if item[0].name == instance]
        if not found:
            where = f" on instance {instance}" if instance is not None else ""
            raise RobotError(operation, UNAVAILABLE, "not_offered", f"robot {self.robot} implements no {contract}:{TAG}{where}")
        if len(found) > 1:
            names = ", ".join(item[0].name for item in found)
            raise RobotError(operation, UNAVAILABLE, "ambiguous", f"robot {self.robot} implements {contract}:{TAG} on several instances ({names}); name one")
        (chosen, sha256), = found
        try:
            parsed = await self.contracts.contract(contract, sha256)
        except Exception as error:
            raise RobotError(operation, UNAVAILABLE, "no_contract", f"the pinned document of {contract}:{TAG} ({sha256[:12]}) is not readable: {error}") from None
        return _Member(parsed, sha256, chosen)

    async def request_format(self, contract: str, member: str, *, instance: str | None = None) -> dict:
        """The message format of the request of a service, or of the goal of
        an action, as the pinned contract writes it ({} for none)."""
        found = await self._member(contract, instance, f"{contract}.{member}")
        kind = _kind_of(found.contract, member)
        if kind is None:
            raise RobotError(f"{contract}.{member}", UNAVAILABLE, "not_offered", f"{contract}:{TAG} has no member {member}")
        side = "request" if kind == "service" else "goal"
        return found.contract.message_format(kind, member, side) or {}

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
        found = await self._member(contract, instance, operation)
        kind = _kind_of(found.contract, member)
        if kind is None:
            raise RobotError(operation, UNAVAILABLE, "not_offered", f"{contract}:{TAG} has no member {member}")
        moves = MOVES_ROBOT in (found.contract.member_marks(kind, member) or [])
        member_deadline = DEADLINES_S.get((contract, member), DEFAULT_DEADLINE_S)
        if deadline_s is None:
            deadline_s = member_deadline
        elif not moves:
            deadline_s = min(deadline_s, member_deadline)
        if cancel is not None and cancel.is_set():
            raise RobotError(operation, CANCELLED, "cancelled", "cancelled before it was sent")
        if moves:
            await self._check_move(found.instance, operation)
            if cancel is not None and cancel.is_set():
                raise RobotError(operation, CANCELLED, "cancelled", "cancelled before it was sent")
        client = self.contracts.client(found.contract, found.sha256, kind, member)
        producer = producer_of(found.instance)
        if kind == "service":
            return await self._service(client, producer, request, deadline_s, operation)
        return await self._action(client, producer, request, cancel, deadline_s, on_goal, operation)

    async def _check_move(self, instance: Instance, operation: str) -> None:
        try:
            refusal = await self.fleet.check_move(instance.instance)
        except Unanswered as error:
            raise RobotError(operation, REFUSED, "unanswered", f"the daemon did not answer the move check: {error}") from None
        if refusal is not None:
            kind, message = refusal
            raise RobotError(operation, REFUSED, kind, f"the stack refused the move: {kind}: {message}")

    async def _service(self, client: Any, producer: Any, request: dict, deadline_s: float, operation: str) -> dict:
        identity = self.identity
        try:
            return await client.call(identity.messenger, identity.core_node, identity.instance_id, producer, request, deadline_s)
        except TimeoutError:
            raise RobotError(operation, FAILED, "timeout", f"no answer within {deadline_s:g} s") from None
        except ConnectionError as error:
            raise RobotError(operation, UNAVAILABLE, "unreachable", f"the instance does not answer: {error}") from None
        except Exception as error:
            raise _failure(operation, error) from None

    async def _action(
        self,
        client: Any,
        producer: Any,
        goal: dict,
        cancel: CancelSignal | None,
        deadline_s: float,
        on_goal: Callable[[str], Any] | None,
        operation: str,
    ) -> dict:
        identity = self.identity
        started = time.monotonic()
        try:
            handle = await client.send_goal(identity.messenger, identity.core_node, identity.instance_id, producer, goal, goal_timeout_secs=ADMISSION_S)
        except TimeoutError:
            # peppylib cancels a goal whose admission timed out; it may have run.
            raise GoalLost(operation, f"the goal got no admission within {ADMISSION_S:g} s and was cancelled") from None
        except ConnectionError as error:
            raise RobotError(operation, UNAVAILABLE, "unreachable", f"the instance does not answer: {error}") from None
        except Exception as error:
            raise _failure(operation, error) from None
        if not handle.accepted:
            kind, message = handle.refusal
            raise RobotError(operation, REFUSED, kind, message)
        if on_goal is not None:
            on_goal(handle.goal_id)
        ending = asyncio.ensure_future(handle.result(identity.messenger, RESULT_WAIT_S))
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
                    await handle.cancel(identity.messenger, ABANDON_CANCEL_S)
                done, _ = await asyncio.wait({ending}, timeout=self.cancel_grace_s)
                if not done:
                    raise GoalLost(operation, f"the goal did not end within {self.cancel_grace_s:g} s of its cancel")
            outcome = ending.result()
        except asyncio.CancelledError:
            if why is None:
                await _cancel_abandoned(handle, identity)
            raise
        except (TimeoutError, ConnectionError) as error:
            raise GoalLost(operation, f"how the goal ended is unknown: {error!r}") from None
        finally:
            if not ending.done():
                ending.cancel()
        return _outcome_of(operation, outcome, why, deadline_s)

    # --- streams ----------------------------------------------------------

    async def read(self, contract: str, topic: str, *, instance: str | None = None, min_capture_index: int | None = None) -> dict:
        """The first message of a topic of the robot that arrives after the
        read (see TopicCache.read)."""
        stream = await self._stream(contract, topic, instance)
        return await stream.read(min_capture_index=min_capture_index)

    async def _stream(self, contract: str, topic: str, instance: str | None) -> TopicCache:
        key = (contract, topic, instance or "")
        lock = self._opening.setdefault(key, asyncio.Lock())
        async with lock:
            stream = self._streams.get(key)
            if stream is not None:
                return stream
            operation = f"{contract}.{topic}"
            found = await self._member(contract, instance, operation)
            try:
                consumer = await self.contracts.subscribe(self.identity, found.contract, topic, producer_of(found.instance))
            except Exception as error:
                raise RobotError(operation, UNAVAILABLE, "no_stream", f"cannot subscribe to {topic} of {found.instance.name}: {error}") from None
            stream = TopicCache(consumer, f"{found.instance.name}/{topic}")
            self._streams[key] = stream
            return stream

    async def close(self) -> None:
        """End every subscription of the port."""
        streams, self._streams = list(self._streams.values()), {}
        for stream in streams:
            await stream.close()


def _kind_of(contract: Any, member: str) -> str | None:
    if member in contract.services:
        return "service"
    if member in contract.actions:
        return "action"
    return None


def _failure(operation: str, error: Exception) -> RobotError:
    """The RobotError of an error reply, a refused value or an undeclared kind."""
    from peppylib import FailureError, codec

    if isinstance(error, codec.ConversionError):
        return RobotError(operation, REFUSED, "rejected", str(error))
    if isinstance(error, FailureError):
        kind, message = (list(error.args) + ["", ""])[:2]
        return RobotError(operation, FAILED, str(kind), str(message))
    if isinstance(error, codec.UndeclaredFailureKindError):
        return RobotError(operation, FAILED, "undeclared_failure", str(error))
    return RobotError(operation, FAILED, "call_error", f"{type(error).__name__}: {error}")


def _outcome_of(operation: str, outcome: Any, why: str | None, deadline_s: float) -> dict:
    """The result of an ended goal, or its failure. A goal the port cancelled
    for its deadline fails `deadline`; one cancelled for a stop ends
    cancelled; unless the producer completed or failed it first."""
    status = outcome.status
    if status == "completed":
        return dict(outcome.result or {})
    if status == "cancelled":
        if why == "deadline":
            raise RobotError(operation, FAILED, "deadline", f"the operation's deadline of {deadline_s:g} s passed; {outcome.reason or 'cancelled'}")
        raise RobotError(operation, CANCELLED, "cancelled", outcome.reason or "cancelled")
    if status == "failed":
        kind = outcome.failure_kind or ""
        message = outcome.failure_message or "the goal failed"
        if why is not None and kind in ("", "cancelled", "canceled", "aborted"):
            if why == "deadline":
                raise RobotError(operation, FAILED, "deadline", f"the operation's deadline of {deadline_s:g} s passed; {message}")
            raise RobotError(operation, CANCELLED, "cancelled", message)
        raise RobotError(operation, FAILED, kind or "goal_failed", message)
    # abandoned (its producer went away) or expired: how it ended is unknown.
    raise GoalLost(operation, f"the goal ended {status}: how the robot ended it is unknown")


async def _cancel_abandoned(handle: Any, identity: NodeIdentity) -> None:
    """Send the cancel of a goal whose caller abandoned it, in a task of its
    own, so a further cancellation of the caller does not cut it short."""
    sending = asyncio.ensure_future(handle.cancel(identity.messenger, ABANDON_CANCEL_S))
    sending.add_done_callback(lambda done: done.cancelled() or done.exception())
    with contextlib.suppress(Exception):
        await asyncio.shield(sending)
