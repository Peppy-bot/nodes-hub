"""The node's runtime, faked for the suites that import the engine's transport.

peppylib and the peppygen modules generated from peppy.json5 exist only inside
the node's image, so importing this module installs the smallest module tree
the engine imports, once, ahead of the engine's own imports. Every suite that
needs the runtime imports it, so they all meet the same modules whichever of
them a session collects first.

The pairing modules follow the node's three pairing slots (PAIRED_TOPICS). A
slot's pairs are the slot's, so every topic module of a slot reads the same
members, exactly as the generated `peers()` does. The modules of the three
slots of named endpoints (SENSOR_TOPICS) declare a publisher at an endpoint,
and record the endpoint's name beside each payload. A setpoint module hands
the engine the arrivals a test queued and then ends its subscription, and
every publisher records the peer each payload was addressed to, so nothing
here waits on a clock.
"""

from __future__ import annotations

import asyncio
import enum
import math
import sys
import types
from dataclasses import dataclass
from typing import Optional
from unittest.mock import AsyncMock, Mock

PAIRED_TOPICS = {
    "arms": ("joint_setpoints", "joint_states"),
    "grippers": ("gripper_setpoints", "gripper_states"),
    "bases": ("joint_setpoints", "joint_states"),
}
SENSOR_TOPICS = {
    "rgb_cameras": ("video_stream", "stream_info", "geometry"),
    "rgbd_cameras": ("video_stream", "depth_stream", "stream_info", "geometry"),
    "lidars": ("scan_stream",),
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


def member(instance: str, link: str, copy: Optional[str]) -> Member:
    return Member(info=Peer(producer=Producer(CORE_NODE, instance), peer_link_id=link), copy=copy)


class Publisher:
    """A publisher: records each payload, with the peer a pairing publish was
    addressed to."""

    def __init__(self) -> None:
        self.sent: list[tuple[Peer, object]] = []
        self.published: list = []

    async def publish_to(self, peer: Peer, payload) -> None:
        self.sent.append((peer, payload))

    async def publish(self, payload) -> None:
        self.published.append(payload)


class Subscription:
    """A slot's setpoint subscription: hands over what the test queued, in
    order, then ends."""

    def __init__(self, arrivals: list) -> None:
        self._arrivals = arrivals

    async def next(self):
        return self._arrivals.pop(0) if self._arrivals else None


class EndpointWithdrawn(Exception):
    """What a publish at an endpoint that was withdrawn raises, as
    peppylib's."""


@dataclass(frozen=True)
class EndpointName:
    """The name of an endpoint: its slot, the robot copy it is a part of and
    the part, as peppylib's EndpointRef gives them."""

    slot: str
    copy: Optional[str]
    part: str


class Endpoint:
    """One named endpoint the engine opened, which a test links and
    unlinks."""

    def __init__(self, name: EndpointName) -> None:
        self.name = name
        self.linked = False
        self.withdrawn = False

    def is_linked(self) -> bool:
        return self.linked and not self.withdrawn


class EndpointGroup:
    """The endpoints of one robot copy, offered and withdrawn together."""

    def __init__(self, runner: "NodeRunner", copy: Optional[str], endpoints: list) -> None:
        self._runner = runner
        self._copy = copy
        self._endpoints = endpoints
        self.offered = False

    def endpoints(self) -> list[Endpoint]:
        return list(self._endpoints)

    async def offer(self) -> None:
        self.offered = True

    async def withdraw(self) -> None:
        for endpoint in self._endpoints:
            endpoint.withdrawn = True
        del self._runner.groups[self._copy]


class SensorPublisher:
    """A publisher at one endpoint: records the endpoint's name beside each
    payload with the topic's publisher, and fails once it is withdrawn."""

    def __init__(self, module: types.ModuleType, endpoint: Endpoint) -> None:
        self._module = module
        self._endpoint = endpoint

    async def publish(self, payload) -> None:
        if self._endpoint.withdrawn:
            raise EndpointWithdrawn(self._endpoint.name)
        self._module.publisher.sent.append((self._endpoint.name, payload))


def robot_topics(**answers) -> Mock:
    """What a robot's stay touches of the engine's topics: the setpoints it
    leaves behind and the cameras and lidars it offers. `answers` are what
    else a test reads."""
    topics = Mock(spec=["setpoints", "offer_sensors", "withdraw_sensors", *answers])
    topics.offer_sensors = AsyncMock()
    topics.configure_mock(**answers)
    return topics


class _Token:
    """The node's cancellation token, which no test cancels."""

    def is_cancelled(self) -> bool:
        return False

    async def cancelled(self) -> None:
        await asyncio.Event().wait()


class NodeRunner:
    """The node runner the engine's transport holds: what it reads of it is
    the node's cancellation token, and it opens the endpoints of each robot on
    it, those of one copy once."""

    def __init__(self) -> None:
        self.groups: dict[Optional[str], EndpointGroup] = {}

    def cancellation_token(self) -> _Token:
        return _Token()

    def open_endpoints(self, copy: Optional[str], parts: dict) -> EndpointGroup:
        assert copy not in self.groups, f"the endpoints of {copy} are open already"
        names = [EndpointName(slot, copy, part) for slot in parts for part in parts[slot]]
        group = EndpointGroup(self, copy, [Endpoint(name) for name in names])
        self.groups[copy] = group
        return group

    def link(self, slot: str, copy: Optional[str], part: str, linked: bool = True) -> None:
        """Links a reader to an endpoint, or ends the link of its last one."""
        name = EndpointName(slot, copy, part)
        (endpoint,) = [one for one in self.groups[copy].endpoints() if one.name == name]
        endpoint.linked = linked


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


async def _no_readiness_request(_runner, _handler) -> None:
    """The readiness service of an engine nobody asks: it waits for a request
    that never comes."""
    await asyncio.Event().wait()


@dataclass(frozen=True)
class _ReadyResponse:
    ready: bool


class _ClockPublisher:
    """No deployment names a test's engine the publisher of a clock domain."""

    @staticmethod
    async def for_node(_node_runner) -> None:
        return None


def _topic_module(slot_module: types.ModuleType, slot: str, topic: str) -> types.ModuleType:
    module = types.ModuleType(f"peppygen.paired_topics.{slot}.{topic}")
    module.LINK_ID = slot
    module.arrivals = []
    module.publisher = Publisher()
    module.peers = lambda _runner: list(slot_module.members)
    # A payload is the fields it was built from, so a test reads them back:
    # a tuple of the fields given in order, or a dict of those given by name.
    module.build_message = lambda *fields, **named: named or fields
    module.MessageHeader = lambda **fields: types.SimpleNamespace(**fields)

    async def subscribe(_runner) -> Subscription:
        return Subscription(module.arrivals)

    async def declare_publisher(_runner) -> Publisher:
        return module.publisher

    module.subscribe = subscribe
    module.declare_publisher = declare_publisher
    return module


def _sensor_topic_module(slot: str, topic: str) -> types.ModuleType:
    """The generated module of a topic of a slot that offers named
    endpoints."""
    module = types.ModuleType(f"peppygen.emitted_topics.{slot}.{topic}")
    module.publisher = Publisher()
    module.build_message = lambda *fields, **named: named or fields
    module.MessageHeader = lambda **fields: types.SimpleNamespace(**fields)

    async def declare_publisher(_runner, endpoint: Endpoint) -> SensorPublisher:
        return SensorPublisher(module, endpoint)

    module.declare_publisher = declare_publisher
    return module


def _object_states_module() -> types.ModuleType:
    """The scene's own stream of spawned objects, which belongs to no pair."""
    module = types.ModuleType("peppygen.emitted_topics.objects.object_states")
    module.TOPIC_NAME = "object_states"
    module.publisher = Publisher()
    module.build_message = lambda frame, timestamp, objects: (frame, timestamp, objects)
    module.MessageObjectsItem = lambda **fields: fields

    async def declare_publisher(_runner) -> Publisher:
        return module.publisher

    module.declare_publisher = declare_publisher
    return module


def _install() -> None:
    peppylib = types.ModuleType("peppylib")
    peppylib.NodeRunner = object
    peppylib.PeerPublisher = object
    peppylib.TopicPublisher = object
    peppylib.EndpointWithdrawn = EndpointWithdrawn
    peppylib_clock = types.ModuleType("peppylib.clock")
    peppylib_clock.ClockPublisher = _ClockPublisher
    peppylib.clock = peppylib_clock
    peppylib_encoding = types.ModuleType("peppylib.encoding")
    peppylib_encoding.NANOS_PER_SEC = NANOS_PER_SEC
    peppylib_encoding.convert_time = convert_time
    peppylib.encoding = peppylib_encoding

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
    is_ready.handle_requests = _no_readiness_request
    actions_robots = types.ModuleType("peppygen.exposed_actions.robots")
    actions_robots.attach = attach
    services_robots = types.ModuleType("peppygen.exposed_services.robots")
    services_robots.is_ready = is_ready

    emitted = types.ModuleType("peppygen.emitted_topics")
    emitted_objects = types.ModuleType("peppygen.emitted_topics.objects")
    emitted_objects.object_states = _object_states_module()
    emitted.objects = emitted_objects

    paired = types.ModuleType("peppygen.paired_topics")
    modules = {
        "peppylib": peppylib,
        "peppylib.clock": peppylib_clock,
        "peppylib.encoding": peppylib_encoding,
        "peppygen": peppygen,
        "peppygen.clock": peppygen_clock,
        "peppygen.exposed_actions": types.ModuleType("peppygen.exposed_actions"),
        "peppygen.exposed_actions.robots": actions_robots,
        "peppygen.exposed_services": types.ModuleType("peppygen.exposed_services"),
        "peppygen.exposed_services.robots": services_robots,
        "peppygen.emitted_topics": emitted,
        "peppygen.emitted_topics.objects": emitted_objects,
        "peppygen.emitted_topics.objects.object_states": emitted_objects.object_states,
        "peppygen.paired_topics": paired,
    }
    for slot, topics in PAIRED_TOPICS.items():
        slot_module = types.ModuleType(f"peppygen.paired_topics.{slot}")
        slot_module.members = []
        for topic in topics:
            setattr(slot_module, topic, _topic_module(slot_module, slot, topic))
        setattr(paired, slot, slot_module)
        modules[f"peppygen.paired_topics.{slot}"] = slot_module
    for slot, topics in SENSOR_TOPICS.items():
        slot_module = types.ModuleType(f"peppygen.emitted_topics.{slot}")
        for topic in topics:
            setattr(slot_module, topic, _sensor_topic_module(slot, topic))
        setattr(emitted, slot, slot_module)
        modules[f"peppygen.emitted_topics.{slot}"] = slot_module
    emitted.rgbd_cameras.geometry.MessageDepthToColor = lambda **fields: types.SimpleNamespace(
        **fields
    )
    sys.modules.update(modules)


_install()


def _slot(slot: str) -> types.ModuleType:
    topics = "paired_topics" if slot in PAIRED_TOPICS else "emitted_topics"
    return sys.modules[f"peppygen.{topics}.{slot}"]


def topic(slot: str, name: str) -> types.ModuleType:
    """The generated module of one topic of a slot."""
    return getattr(_slot(slot), name)


def pair(slot: str, *members: Member) -> None:
    """Gives one slot the pairs it holds."""
    _slot(slot).members = list(members)


def reset() -> None:
    """Empties every slot, its queued arrivals and what it published."""
    for slot, topics in PAIRED_TOPICS.items():
        pair(slot)
        for name in topics:
            topic(slot, name).arrivals = []
    for slot, topics in (PAIRED_TOPICS | SENSOR_TOPICS).items():
        for name in topics:
            topic(slot, name).publisher = Publisher()
