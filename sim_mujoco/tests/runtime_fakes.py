"""The node's runtime, faked for the suites that import the engine's transport.

peppylib and the peppygen modules generated from peppy.json5 exist only inside
the node's image, so importing this module installs the smallest module tree
the engine imports, once, ahead of the engine's own imports. Every suite that
needs the runtime imports it, so they all meet the same modules whichever of
them a session collects first.

The topic modules follow the node's six slots of named endpoints: what the
engine emits at each (EMITTED_TOPICS) and the commands it takes at the driven
ones (COMMAND_TOPICS). A publisher records the name of its endpoint beside each
payload, and a command subscription hands the engine what a test sent to the
endpoint, each command with the turn of its writer, until the endpoint is
withdrawn, so nothing here waits on a clock.
"""

from __future__ import annotations

import asyncio
import enum
import math
import sys
import types
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

EMITTED_TOPICS = {
    "arms": ("joint_states",),
    "grippers": ("gripper_states",),
    "bases": ("joint_states",),
    "rgb_cameras": ("video_stream", "stream_info", "geometry"),
    "rgbd_cameras": ("video_stream", "depth_stream", "stream_info", "geometry"),
    "lidars": ("scan_stream",),
}
COMMAND_TOPICS = {
    "arms": "joint_setpoints",
    "grippers": "gripper_setpoints",
    "bases": "joint_setpoints",
}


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


class Turn:
    """One stay of the writer `writer` at an endpoint, as peppylib gives it
    with each command, which `end` ends."""

    def __init__(self, writer: str) -> None:
        self.writer = writer
        self._active = True

    def end(self) -> None:
        self._active = False

    def is_active(self) -> bool:
        return self._active

    def try_apply(self):
        return nullcontext() if self._active else None


class Publisher:
    """The publisher of a topic the node emits to whoever consumes it."""

    def __init__(self) -> None:
        self.sent: list = []

    async def publish(self, payload) -> None:
        self.sent.append(payload)


class ServiceFailure(Exception):
    """A service's error reply, as a generated service module raises it: a
    failure kind and a message."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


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
    """One named endpoint the engine opened, which a test links, unlinks and
    sends commands to."""

    def __init__(self, name: EndpointName) -> None:
        self.name = name
        self.linked = False
        self.withdrawn = False
        # What the command subscription of the endpoint receives: a command
        # with its turn, and None once the endpoint is withdrawn.
        self.commands: asyncio.Queue = asyncio.Queue()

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
            endpoint.commands.put_nowait(None)
        del self._runner.groups[self._copy]


class EndpointPublisher:
    """A publisher at one endpoint: records the endpoint's name beside each
    payload with the topic's publisher, and fails once it is withdrawn."""

    def __init__(self, module: types.ModuleType, endpoint: Endpoint) -> None:
        self._module = module
        self._endpoint = endpoint

    async def publish(self, payload) -> None:
        if self._endpoint.withdrawn:
            raise EndpointWithdrawn(self._endpoint.name)
        self._module.publisher.sent.append((self._endpoint.name, payload))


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

    def _endpoint(self, name: EndpointName) -> Endpoint:
        (endpoint,) = [one for one in self.groups[name.copy].endpoints() if one.name == name]
        return endpoint

    def link(self, slot: str, copy: Optional[str], part: str, linked: bool = True) -> None:
        """Links a reader to an endpoint, or ends the link of its last one."""
        self._endpoint(EndpointName(slot, copy, part)).linked = linked

    def command(self, name: EndpointName, turn: Turn, message) -> None:
        """Sends one command to the endpoint `name`, in `turn`."""
        self._endpoint(name).commands.put_nowait((turn, message))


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


def _emitted_topic_module(slot: str, topic: str) -> types.ModuleType:
    """The generated module of a topic the engine emits at the named endpoints
    of a slot."""
    module = types.ModuleType(f"peppygen.emitted_topics.{slot}.{topic}")
    module.publisher = Publisher()
    module.build_message = _payload
    module.MessageHeader = lambda **fields: types.SimpleNamespace(**fields)

    async def declare_publisher(_runner, endpoint: Endpoint) -> EndpointPublisher:
        return EndpointPublisher(module, endpoint)

    module.declare_publisher = declare_publisher
    return module


def _command_topic_module(slot: str, topic: str) -> types.ModuleType:
    """The generated module of the topic a driven slot takes its commands
    on."""
    module = types.ModuleType(f"peppygen.consumed_topics.{slot}.{topic}")

    async def subscribe(_runner, endpoint: Endpoint) -> types.SimpleNamespace:
        return types.SimpleNamespace(next=endpoint.commands.get)

    module.subscribe = subscribe
    return module


def _install() -> None:
    peppylib = types.ModuleType("peppylib")
    peppylib.NodeRunner = object
    peppylib.TopicPublisher = object
    peppylib.EndpointWithdrawn = EndpointWithdrawn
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

    consumed = types.ModuleType("peppygen.consumed_topics")
    emitted = types.ModuleType("peppygen.emitted_topics")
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
        "peppygen.emitted_topics": emitted,
        "peppygen.emitted_topics.objects": emitted_objects,
        "peppygen.emitted_topics.objects.object_states": object_states,
        "peppygen.consumed_topics": consumed,
    }
    for slot, name in COMMAND_TOPICS.items():
        slot_module = types.ModuleType(f"peppygen.consumed_topics.{slot}")
        setattr(slot_module, name, _command_topic_module(slot, name))
        setattr(consumed, slot, slot_module)
        modules[f"peppygen.consumed_topics.{slot}"] = slot_module
    for slot, topics in EMITTED_TOPICS.items():
        slot_module = types.ModuleType(f"peppygen.emitted_topics.{slot}")
        for topic in topics:
            setattr(slot_module, topic, _emitted_topic_module(slot, topic))
        setattr(emitted, slot, slot_module)
        modules[f"peppygen.emitted_topics.{slot}"] = slot_module
    emitted.rgbd_cameras.geometry.MessageDepthToColor = MessageDepthToColor
    sys.modules.update(modules)


_install()


def topic(slot: str, name: str) -> types.ModuleType:
    """The generated module of one topic the engine emits at a slot."""
    return getattr(sys.modules[f"peppygen.emitted_topics.{slot}"], name)


def reset() -> None:
    """Forgets what every topic published."""
    for slot, topics in EMITTED_TOPICS.items():
        for name in topics:
            topic(slot, name).publisher = Publisher()
    sys.modules["peppygen.emitted_topics.objects.object_states"].publisher = Publisher()
