"""The node's runtime, faked for the suites that import the engine's transport.

peppylib and the peppygen modules generated from peppy.json5 exist only inside
the node's image, so importing this module installs the smallest module tree
the engine imports, once, ahead of the engine's own imports. Every suite that
needs the runtime imports it, so they all meet the same modules whichever of
them a session collects first.

The pairing modules follow the node's seven slots, from `arms` to `lifts`
(SLOT_TOPICS). A slot's pairs are the slot's, so every topic module of a slot
reads the same members, exactly as the generated `peers()` does. A setpoint module hands the engine the arrivals a
test queued and then ends its subscription, saying so, and every publisher records the
peer each payload was addressed to, so nothing here waits on a clock.
"""

from __future__ import annotations

import asyncio
import enum
import math
import sys
import types
from dataclasses import dataclass
from typing import Optional

SLOT_TOPICS = {
    "arms": ("joint_setpoints", "joint_states"),
    "grippers": ("gripper_setpoints", "gripper_states"),
    "bases": ("joint_setpoints", "joint_states"),
    "rgb_cameras": ("video_stream", "stream_info", "geometry"),
    "rgbd_cameras": ("video_stream", "depth_stream", "stream_info", "geometry"),
    "lidars": ("scan_stream",),
    "lifts": ("joint_setpoints", "joint_states"),
}

# The core node every fake instance runs on.
CORE_NODE = "sim16"


# peppylib's encoding of the timestamp of every message the engine builds.
NANOS_PER_SEC = 1_000_000_000


@dataclass(frozen=True)
class WireTime:
    """A timestamp as the wire carries it: whole seconds and nanoseconds."""

    sec: int
    nsec: int


def convert_time(timestamp: float) -> WireTime:
    """The whole seconds of `timestamp`, and the rest to the nearest
    nanosecond, as peppylib encodes a message's timestamp."""
    sec = math.floor(timestamp)
    nsec = round((timestamp - sec) * NANOS_PER_SEC)
    if nsec == NANOS_PER_SEC:
        return WireTime(sec + 1, 0)
    return WireTime(sec, nsec)


@dataclass(frozen=True)
class Producer:
    core_node: str
    instance_id: str


@dataclass(frozen=True)
class Peer:
    """A peer as peppylib reports it: the instance at the other end of a pair,
    and the link the pair comes from on its side."""

    producer: Producer
    peer_link_id: str


@dataclass(frozen=True)
class Member:
    """One pair of a slot: the peer it reaches and the copy that peer runs
    as."""

    info: Peer
    copy: Optional[str]


def member(instance: str, link: str, copy: Optional[str], core_node: str = CORE_NODE) -> Member:
    return Member(info=Peer(producer=Producer(core_node, instance), peer_link_id=link), copy=copy)


class Publisher:
    """A publisher: records the peer each payload was addressed to, None for
    a topic the node emits to whoever consumes it."""

    def __init__(self) -> None:
        self.sent: list[tuple[Optional[Peer], object]] = []

    async def publish_to(self, peer: Peer, payload) -> None:
        self.sent.append((peer, payload))

    async def publish(self, payload) -> None:
        self.sent.append((None, payload))


class ServiceFailure(Exception):
    """A service's error reply, as a generated service module raises it: a
    failure kind and a message."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


class Subscription:
    """A slot's setpoint subscription: hands over what the test queued, in
    order, then ends, setting `ended` once its consumer took every
    arrival."""

    def __init__(self, arrivals: list, ended: asyncio.Event) -> None:
        self._arrivals = arrivals
        self._ended = ended

    async def next(self):
        if self._arrivals:
            return self._arrivals.pop(0)
        self._ended.set()
        return None


class _Token:
    """The node's cancellation token, which no test cancels."""

    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


class NodeRunner:
    """The node runner the engine's transport holds: what it reads of it is
    the node's cancellation token."""

    def cancellation_token(self) -> _Token:
        return _Token()


class FailureKind(str, enum.Enum):
    """The failure kinds of attach: the kinds of peppy, then the kinds of
    simulation_robot that attach lists, as the generated module names them."""

    ATTEMPT_FAILED = "attempt_failed"
    TIMEOUT = "timeout"
    PRECONDITION_FAILED = "precondition_failed"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    REJECTED = "rejected"
    BUSY = "busy"
    UNKNOWN_FRAME = "unknown_frame"


@dataclass(frozen=True)
class Failure:
    """Why a goal was refused: a kind of attach and a message."""

    kind: FailureKind
    message: str


# The reason the generated goal context gives for each cause of a cancel
# signal, in peppy's words.
CANCEL_REASONS = {"caller": "cancelled by its caller", "sender_gone": "its sender is gone"}


class _GoalDecision:
    """What admitting a goal answers, as the generated GoalDecision holds it:
    nothing for an accepted goal, the failure of a refused one."""

    def __init__(self, refusal: Optional[Failure]) -> None:
        self.refusal = refusal

    @staticmethod
    def accept() -> "_GoalDecision":
        return _GoalDecision(None)

    @staticmethod
    def refuse(kind, message: str) -> "_GoalDecision":
        return _GoalDecision(Failure(FailureKind(kind), message))


# Every attach action an engine exposed, in the order it exposed them.
ATTACH_HANDLES: list = []


class _AttachHandle:
    """The attach action an engine exposes. It records the sender grace it
    is given, and the sender grace it had when the engine first asked it for
    a goal. Its goal stream is closed, as it is when the node shuts down."""

    def __init__(self) -> None:
        self.sender_grace_s: Optional[float] = None
        self.sender_grace_s_when_served: Optional[float] = None

    @classmethod
    async def expose(cls, _node_runner) -> "_AttachHandle":
        handle = cls()
        ATTACH_HANDLES.append(handle)
        return handle

    async def set_sender_grace(self, seconds: float) -> None:
        self.sender_grace_s = seconds

    async def handle_goal_next_request(self, _admit) -> None:
        self.sender_grace_s_when_served = self.sender_grace_s
        return None


async def _no_request(_runner, _handler) -> None:
    """A service of an engine nobody asks: it waits for a request that never
    comes."""
    await asyncio.Event().wait()


@dataclass(frozen=True)
class _ReadyResponse:
    ready: bool


@dataclass
class MessageDepthToColor:
    """depth_to_color of an rgbd camera's geometry, with the fields the
    generated record holds: the pose of the depth optical frame in `frame`,
    which holds at every time."""

    frame: str
    position: list[float]
    orientation: list[float]


def _payload(*fields, **named):
    """A payload is the fields it was built from, so a test reads them back:
    the tuple of the fields given in order, or the namespace of the fields
    given by name."""
    assert not (fields and named), "a message is built from its fields in order or by name"
    return types.SimpleNamespace(**named) if named else fields


class _ClockPublisher:
    """No deployment names a test's engine the publisher of a clock domain."""

    @staticmethod
    async def for_node(_node_runner) -> None:
        return None


def _topic_module(slot_module: types.ModuleType, slot: str, topic: str) -> types.ModuleType:
    module = types.ModuleType(f"peppygen.paired_topics.{slot}.{topic}")
    module.LINK_ID = slot
    module.arrivals = []
    module.ended = asyncio.Event()
    module.publisher = Publisher()
    module.peers = lambda _runner: list(slot_module.members)
    module.build_message = _payload
    module.MessageHeader = lambda **fields: types.SimpleNamespace(**fields)

    async def subscribe(_runner) -> Subscription:
        return Subscription(module.arrivals, module.ended)

    async def declare_publisher(_runner) -> Publisher:
        return module.publisher

    module.subscribe = subscribe
    module.declare_publisher = declare_publisher
    return module


def _install() -> None:
    peppylib = types.ModuleType("peppylib")
    peppylib.NodeRunner = object
    peppylib.PeerPublisher = object
    peppylib.TopicPublisher = object
    peppylib_clock = types.ModuleType("peppylib.clock")
    peppylib_clock.ClockPublisher = _ClockPublisher
    peppylib.clock = peppylib_clock
    peppylib_encoding = types.ModuleType("peppylib.encoding")
    peppylib_encoding.NANOS_PER_SEC = NANOS_PER_SEC
    peppylib_encoding.convert_time = convert_time
    peppylib.encoding = peppylib_encoding
    peppylib_runtime = types.ModuleType("peppylib.runtime")
    peppylib_runtime.NodeBuilder = object
    peppylib.runtime = peppylib_runtime

    peppygen = types.ModuleType("peppygen")
    peppygen.__path__ = []
    peppygen_clock = types.ModuleType("peppygen.clock")
    peppygen_clock.now_ns = lambda: 0

    async def init(_runner) -> None:
        return None

    peppygen_clock.init = init
    peppygen.clock = peppygen_clock

    attach = types.ModuleType("peppygen.exposed_actions.robots.attach")
    attach.ActionHandle = _AttachHandle
    attach.FailureKind = FailureKind
    attach.GoalDecision = _GoalDecision
    is_ready = types.ModuleType("peppygen.exposed_services.robots.is_ready")
    is_ready.Response = _ReadyResponse
    is_ready.handle_requests = _no_request
    actions_robots = types.ModuleType("peppygen.exposed_actions.robots")
    actions_robots.attach = attach
    services_robots = types.ModuleType("peppygen.exposed_services.robots")
    services_robots.is_ready = is_ready

    object_states = types.ModuleType("peppygen.emitted_topics.objects.object_states")
    object_states.TOPIC_NAME = "object_states"
    object_states.publisher = Publisher()
    object_states.build_message = _payload
    object_states.MessageRobotsItem = lambda **fields: fields

    async def declare_object_states_publisher(_runner) -> Publisher:
        return object_states.publisher

    object_states.declare_publisher = declare_object_states_publisher
    emitted_objects = types.ModuleType("peppygen.emitted_topics.objects")
    emitted_objects.object_states = object_states
    get_object_states = types.ModuleType("peppygen.exposed_services.objects.get_object_states")
    get_object_states.Response = lambda **fields: types.SimpleNamespace(**fields)
    get_object_states.ResponseRobotsItem = lambda **fields: fields
    get_object_states.Failure = ServiceFailure
    get_object_states.handle_requests = _no_request
    services_objects = types.ModuleType("peppygen.exposed_services.objects")
    services_objects.get_object_states = get_object_states

    paired = types.ModuleType("peppygen.paired_topics")
    modules = {
        "peppylib": peppylib,
        "peppylib.clock": peppylib_clock,
        "peppylib.encoding": peppylib_encoding,
        "peppylib.runtime": peppylib_runtime,
        "peppygen": peppygen,
        "peppygen.clock": peppygen_clock,
        "peppygen.exposed_actions": types.ModuleType("peppygen.exposed_actions"),
        "peppygen.exposed_actions.robots": actions_robots,
        "peppygen.exposed_services": types.ModuleType("peppygen.exposed_services"),
        "peppygen.exposed_services.robots": services_robots,
        "peppygen.exposed_services.objects": services_objects,
        "peppygen.exposed_services.objects.get_object_states": get_object_states,
        "peppygen.emitted_topics": types.ModuleType("peppygen.emitted_topics"),
        "peppygen.emitted_topics.objects": emitted_objects,
        "peppygen.emitted_topics.objects.object_states": object_states,
        "peppygen.paired_topics": paired,
    }
    for slot, topics in SLOT_TOPICS.items():
        slot_module = types.ModuleType(f"peppygen.paired_topics.{slot}")
        slot_module.members = []
        for topic in topics:
            setattr(slot_module, topic, _topic_module(slot_module, slot, topic))
        setattr(paired, slot, slot_module)
        modules[f"peppygen.paired_topics.{slot}"] = slot_module
    paired.rgbd_cameras.geometry.MessageDepthToColor = MessageDepthToColor
    sys.modules.update(modules)


_install()


def _slot(slot: str) -> types.ModuleType:
    return sys.modules[f"peppygen.paired_topics.{slot}"]


def topic(slot: str, name: str) -> types.ModuleType:
    """The generated module of one topic of a slot."""
    return getattr(_slot(slot), name)


def pair(slot: str, *members: Member) -> None:
    """Gives one slot the pairs it holds."""
    _slot(slot).members = list(members)


def queue(slot: str, name: str, arrivals) -> asyncio.Event:
    """Queues `arrivals` on the setpoint topic `name` of `slot`, and gives
    the event its next subscription sets once it handed them all over."""
    module = topic(slot, name)
    module.arrivals = list(arrivals)
    module.ended = asyncio.Event()
    return module.ended


def reset() -> None:
    """Empties every slot, its queued arrivals and what it published."""
    for slot, topics in SLOT_TOPICS.items():
        pair(slot)
        for name in topics:
            module = topic(slot, name)
            module.arrivals = []
            module.publisher = Publisher()
    sys.modules["peppygen.emitted_topics.objects.object_states"].publisher = Publisher()
