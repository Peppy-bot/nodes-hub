"""RobotPort against fakes of the generated modules, with the real generated
message types: the slots and the names of their instances, deadlines,
goals and their cancel, the errors of a call, the conversion of messages,
the topic cache and the decoding of raw frames. The last test runs the port
in the generated harness, against the generated mocks of the robot."""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import re
from pathlib import Path
import weakref
from types import SimpleNamespace

import capnp
import cv2
import numpy as np
import peppygen
import pytest
from peppygen.consumed_actions.limb_motion import move_arm
from peppygen.consumed_services.limb_motion import check_arm_move
from peppygen.consumed_services.transform_lookup import lookup_transform
from peppygen.consumed_topics.rgbd_cameras import video_stream
from peppylib import FailureError

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError
from task_director.robot import (
    DEADLINES_S,
    MOVES_ROBOT,
    SLOTS,
    TIME_FIELDS,
    GoalLost,
    RobotPort,
    Slots,
    TopicCache,
    decode_color,
    decode_depth,
    instance_name,
    message_format,
    time_text,
    to_message,
    to_plain,
)

STAMP = "2026-12-11T10:00:00.250000000Z"
TARGET = {"position": [0.3, 0.1, 0.2], "timestamp": STAMP}
CHECK = {"arm_name": "left_arm", "target": TARGET, "duration_s": 0.0}
MOVE = {
    "arm_name": "left_arm",
    "target": {"position": [0.3, 0.1, 0.2]},
    "duration_s": 1.0,
    "settle_position_tolerance_m": 0.02,
    "settle_orientation_tolerance_rad": 0.15,
    "settle_timeout_s": 2.0,
    "contact_gap_m": 0.0,
}


def producer(instance_id: str) -> SimpleNamespace:
    return SimpleNamespace(core_node="cn-local", instance_id=instance_id)


class FakeService:
    """A generated service module: the real Request type, a fake poll."""

    def __init__(self, real):
        self.Request = real.Request
        self.answer: object = real.ResponseData(reachable=True, reason="", duration_s=1.5) if real is check_arm_move else None
        self.calls: list[tuple] = []

    async def poll(self, node_runner, target, request, timeout):
        self.calls.append((target, request, timeout))
        if isinstance(self.answer, Exception):
            raise self.answer
        return SimpleNamespace(data=self.answer)


class Handle:
    """A goal: it ends when the test resolves `ending`, or with `on_cancel`
    when the port cancels it (None: it does not end)."""

    def __init__(self, accepted=True, refusal=None):
        self.accepted = accepted
        self.refusal = refusal
        self._inner = SimpleNamespace(goal_id="goal-1")
        self.ending: asyncio.Future = asyncio.get_running_loop().create_future()
        self.cancels = 0
        self.on_cancel: object = result("CANCELLED", cancel_reason="cancelled by its caller")

    def end(self, status: str, **fields) -> None:
        self.ending.set_result(result(status, **fields))

    async def get_result(self, timeout):
        return await self.ending

    async def cancel_goal(self, timeout):
        self.cancels += 1
        if self.on_cancel is not None and not self.ending.done():
            self.ending.set_result(self.on_cancel)


def result(status: str, *, data=None, failure=None, cancel_reason=None) -> SimpleNamespace:
    return SimpleNamespace(status=SimpleNamespace(name=status), data=data, failure=failure, cancel_reason=cancel_reason)


class FakeAction:
    """A generated action module: the real GoalRequest type, a fake handle."""

    def __init__(self):
        self.GoalRequest = move_arm.GoalRequest
        self.handle: Handle | None = None
        self.error: Exception | None = None
        self.goals: list[tuple] = []
        self.ActionHandle = SimpleNamespace(fire_goal=self.fire_goal)

    async def fire_goal(self, node_runner, target, request, timeout):
        self.goals.append((target, request))
        if self.error is not None:
            raise self.error
        return self.handle


class Subscription:
    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()

    async def next(self):
        item = self.queue.get_nowait() if not self.queue.empty() else await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return item


class FakeTopic:
    def __init__(self):
        self.subscriptions: list[Subscription] = []

    async def subscribe(self, node_runner):
        subscription = Subscription()
        self.subscriptions.append(subscription)
        return subscription


class FakeSlots(Slots):
    """The bound members of each slot and the modules of their members."""

    def __init__(self):
        super().__init__(node_runner="runner")
        self.bound: dict[str, list[tuple[str, SimpleNamespace]]] = {
            "limb_motion": [("backbone", producer("alpha_backbone"))],
            "limb_state": [("backbone", producer("alpha_backbone"))],
            "transform_lookup": [("backbone", producer("alpha_backbone"))],
            "rgbd_cameras": [("chest", producer("alpha_chest")), ("wrist_left", producer("alpha_wrist_left"))],
        }
        self.fakes = {
            ("limb_motion", "check_arm_move"): (FakeService(check_arm_move), "service"),
            ("transform_lookup", "lookup_transform"): (FakeService(lookup_transform), "service"),
            ("limb_motion", "move_arm"): (FakeAction(), "action"),
            ("limb_state", "limb_states"): (FakeTopic(), "topic"),
            ("rgbd_camera", "video_stream"): (FakeTopic(), "topic"),
        }

    def members(self, contract):
        return list(self.bound.get(SLOTS.get(contract, ""), []))

    def module(self, contract, member):
        return self.fakes.get((contract, member))

    def fake(self, contract, member):
        return self.fakes[(contract, member)][0]


def make_port(**kwargs) -> tuple[RobotPort, FakeSlots]:
    slots = FakeSlots()
    return RobotPort(slots, "alpha", **kwargs), slots


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


# --- Messages ------------------------------------------------------------------------------


def test_a_request_becomes_the_generated_message_with_its_times() -> None:
    message = to_message(check_arm_move.Request, CHECK)
    assert message.arm_name == "left_arm" and message.target.position == [0.3, 0.1, 0.2]
    assert message.target.frame is None and message.target.orientation is None
    assert message.target.timestamp == pytest.approx(1796983200.25)
    assert time_text(message.target.timestamp) == STAMP
    lookup = to_message(lookup_transform.Request, {"target_frame": "base_link", "source_frame": "chest", "source_timestamp": STAMP, "timeout_s": 0.5})
    assert lookup.target_timestamp is None and time_text(lookup.source_timestamp) == STAMP


@pytest.mark.parametrize(
    "request_, needle",
    [
        ({**CHECK, "speed": 1}, "`speed` is not a field"),
        ({"arm_name": "left_arm", "duration_s": 0.0}, "`target` is required"),
        ({**CHECK, "duration_s": "fast"}, "`duration_s` must be a number"),
        ({**CHECK, "target": {"position": "ahead"}}, "`target.position` must be a list"),
        ({**CHECK, "target": {**TARGET, "timestamp": "noon"}}, "`target.timestamp`"),
        ({**CHECK, "arm_name": 3}, "`arm_name` must be text"),
    ],
)
def test_a_request_that_does_not_fit_names_the_field(request_, needle) -> None:
    with pytest.raises(ValueError, match=re.escape(needle)):
        to_message(check_arm_move.Request, request_)


def test_a_generated_message_becomes_plain_values() -> None:
    data = move_arm.ResultResponseData(
        final_pose=move_arm.ResultResponseDataFinalPose(frame="base_link", timestamp=1796983200.25, position=[1.0, 2.0, 3.0], orientation=[0.0, 0.0, 0.0, 1.0]),
        ended_on_contact=False,
        action_time=1.5,
    )
    assert to_plain(data) == {
        "final_pose": {"frame": "base_link", "timestamp": STAMP, "position": [1.0, 2.0, 3.0], "orientation": [0.0, 0.0, 0.0, 1.0]},
        "ended_on_contact": False,
        "action_time": 1.5,
    }
    absent = to_plain(lookup_transform.ResponseData(frame="a", child_frame="b", timestamp=None, position=[0.0] * 3, orientation=[0.0] * 4))
    assert "timestamp" not in absent
    frame = video_stream.Message(header=video_stream.MessageHeader(frame="f", timestamp=1.0, capture_index=3, align_mode="none"), encoding="rgb8", width=1, height=1, data=b"\x01\x02\x03")
    assert to_plain(frame)["data"] == base64.b64encode(b"\x01\x02\x03").decode()
    assert to_plain(frame, keep_bytes=True)["data"] == b"\x01\x02\x03"


def test_the_format_of_a_generated_request() -> None:
    assert message_format(check_arm_move.Request) == {
        "arm_name": "string",
        "target": {
            "frame": {"$type": "string", "$optional": True},
            "timestamp": {"$type": "time", "$optional": True},
            "position": {"$type": "array", "$items": "f64"},
            "orientation": {"$type": "array", "$items": "f64", "$optional": True},
        },
        "duration_s": "f64",
    }


def test_every_time_field_of_the_generated_messages_is_known_by_name() -> None:
    schemas = Path(peppygen.__file__).parent / "capnp"
    times = set()
    for schema in schemas.glob("*.capnp"):
        for name in re.findall(r"(\w+) @\d+ :Timestamp;", schema.read_text()):
            times.add(re.sub(r"([A-Z])", lambda match: "_" + match.group(1).lower(), name))
    assert times and times <= TIME_FIELDS, times - TIME_FIELDS


def test_an_instance_is_named_by_its_id_in_the_copy() -> None:
    bound = SimpleNamespace(producer=producer("alpha_wrist_left"), copy=SimpleNamespace(name="alpha", instance_id="wrist_left"))
    assert instance_name(bound) == "wrist_left"
    assert instance_name(SimpleNamespace(producer=producer("chest"), copy=None)) == "chest"


# --- Services -----------------------------------------------------------------------------


MANIFEST = Path(__file__).resolve().parents[1] / "peppy.json5"
# The comments, the strings, the bare keys and the trailing commas of JSON5.
JSON5_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.S)
JSON5_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|[A-Za-z_$][\w$]*(?=\s*:)|,(?=\s*[}\]])')


def read_json5(text: str) -> dict:
    """The JSON5 of a manifest: comments, bare keys and trailing commas."""
    text = JSON5_COMMENT.sub(lambda match: match[0] if match[0].startswith('"') else "", text)
    return json.loads(JSON5_TOKEN.sub(lambda match: match[0] if match[0].startswith('"') else ("" if match[0] == "," else json.dumps(match[0])), text))


def test_every_consumed_action_moves_the_robot_or_has_a_deadline() -> None:
    # A consumed action that moves the robot runs to the caller's deadline;
    # any other gets its own, not the default 30 s, by an entry of DEADLINES_S.
    contract_of = {link: contract for contract, link in SLOTS.items()}
    consumed = read_json5(MANIFEST.read_text())["interfaces"]["actions"]["consumes"]
    members = {(contract_of.get(item["link_id"], item["link_id"]), item["name"]) for item in consumed}
    assert ("limb_motion", "move_arm") in members and len(members) == len(consumed)
    assert sorted(member for member in members if member not in MOVES_ROBOT and member not in DEADLINES_S) == []


async def test_a_service_runs_with_the_deadline_of_its_member() -> None:
    port, slots = make_port()
    service = slots.fake("limb_motion", "check_arm_move")
    assert await port.call("limb_motion", "check_arm_move", CHECK) == {"reachable": True, "reason": "", "duration_s": 1.5}
    target, request, timeout = service.calls[-1]
    assert target.instance_id == "alpha_backbone" and isinstance(request, check_arm_move.Request) and timeout == 5.0
    await port.call("limb_motion", "check_arm_move", CHECK, deadline_s=1.0)
    assert service.calls[-1][2] == 1.0
    await port.call("limb_motion", "check_arm_move", CHECK, deadline_s=120.0)
    assert service.calls[-1][2] == 5.0


@pytest.mark.parametrize(
    "error, outcome, kind",
    [
        (TimeoutError(), FAILED, "timeout"),
        (ConnectionError("gone"), UNAVAILABLE, "unreachable"),
        (FailureError("unreachable", "the arm cannot get there"), FAILED, "unreachable"),
        (check_arm_move.Failure("precondition_failed", "the arm is held"), FAILED, "precondition_failed"),
        (ValueError("'odd' is not a failure kind of check_arm_move (message: 'x')"), FAILED, "undeclared_failure"),
        (RuntimeError("a bug"), FAILED, "call_error"),
    ],
)
async def test_the_errors_of_a_service(error, outcome, kind) -> None:
    port, slots = make_port()
    slots.fake("limb_motion", "check_arm_move").answer = error
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "check_arm_move", CHECK)
    assert (raised.value.operation, raised.value.outcome, raised.value.failure_kind) == ("limb_motion.check_arm_move", outcome, kind)


async def test_a_request_that_does_not_fit_is_refused_before_it_is_sent() -> None:
    port, slots = make_port()
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "check_arm_move", {**CHECK, "speed": 2})
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected")
    assert slots.fake("limb_motion", "check_arm_move").calls == []


@pytest.mark.parametrize("error", [ValueError("invalid fixed list length for field 'position': expected 3, got 2"), TypeError("bad value")])
async def test_a_request_the_generated_module_refuses_is_rejected(error) -> None:
    port, slots = make_port()
    slots.fake("limb_motion", "check_arm_move").answer = error
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "check_arm_move", CHECK)
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected") and str(error) in raised.value.message


async def test_an_unbound_slot_is_not_offered_and_named() -> None:
    port, _ = make_port()
    for contract, member, instance in [
        ("workspace", "describe_workspace", None),
        ("rgb_camera", "video_stream", None),
        ("limb_motion", "check_arm_move", "chest"),
        ("conveyor", "start", None),
    ]:
        with pytest.raises(RobotError) as raised:
            await port.call(contract, member, {}, instance=instance)
        assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "not_offered")
    with pytest.raises(RobotError) as raised:
        await port.call("workspace", "describe_workspace", {})
    assert raised.value.message == "robot alpha offers the task director no workspace:v1 (its slot workspace is not bound)"
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_base", {})
    assert raised.value.failure_kind == "not_offered"
    assert port.offers("limb_motion") and not port.offers("workspace")
    assert port.implementers("rgbd_camera") == ["chest", "wrist_left"]
    assert (await port.request_format("limb_motion", "check_arm_move"))["arm_name"] == "string"


async def test_a_slot_with_several_instances_needs_one_named() -> None:
    port, _ = make_port()
    with pytest.raises(RobotError) as raised:
        await port.read("rgbd_camera", "video_stream")
    assert raised.value.failure_kind == "ambiguous"


# --- Actions ------------------------------------------------------------------------------


def goal_port(**kwargs) -> tuple[RobotPort, FakeAction, Handle]:
    port, slots = make_port(**kwargs)
    action = slots.fake("limb_motion", "move_arm")
    action.handle = Handle()
    return port, action, action.handle


async def test_a_move_follows_its_goal_to_its_result() -> None:
    port, action, handle = goal_port()
    goals: list[str] = []
    data = move_arm.ResultResponseData(
        final_pose=move_arm.ResultResponseDataFinalPose(frame="base_link", timestamp=1.0, position=[0.0] * 3, orientation=[0.0, 0.0, 0.0, 1.0]),
        ended_on_contact=False,
        action_time=1.0,
    )
    handle.end("COMPLETED", data=data)
    answer = await port.call("limb_motion", "move_arm", MOVE, deadline_s=120.0, on_goal=goals.append)
    assert answer["ended_on_contact"] is False and answer["final_pose"]["timestamp"] == "1970-01-01T00:00:01.000000000Z"
    assert goals == ["goal-1"] and isinstance(action.goals[-1][1], move_arm.GoalRequest)


async def test_a_cancel_set_before_the_call_sends_nothing() -> None:
    port, action, _ = goal_port()
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE, cancel=cancel)
    assert raised.value.outcome == CANCELLED and action.goals == []


async def test_a_refused_goal() -> None:
    port, action, _ = goal_port()
    action.handle = Handle(accepted=False, refusal=move_arm.Failure("unreachable", "no plan to the target"))
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.message) == (REFUSED, "unreachable", "no plan to the target")


async def test_a_goal_the_generated_module_refuses_to_build_is_rejected() -> None:
    port, action, _ = goal_port()
    action.error = ValueError("invalid fixed list length for field 'position': expected 3, got 2")
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE)
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected") and "expected 3, got 2" in raised.value.message


async def test_a_goal_refused_with_an_undeclared_kind_is_refused_with_that_kind() -> None:
    port, action, _ = goal_port()
    action.error = ValueError("'busy' is not a failure kind of move_arm (message: \"the arm's planner is busy\")")
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.message) == (REFUSED, "busy", "the arm's planner is busy")


async def test_a_cancel_cancels_the_goal() -> None:
    port, _, handle = goal_port()
    cancel = asyncio.Event()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", MOVE, cancel=cancel))
    await settle()
    cancel.set()
    with pytest.raises(RobotError) as raised:
        await call
    assert raised.value.outcome == CANCELLED and handle.cancels == 1


async def test_a_goal_past_its_deadline_fails_deadline() -> None:
    port, _, handle = goal_port()
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE, deadline_s=0.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "deadline") and handle.cancels == 1


async def test_a_goal_that_does_not_end_after_its_cancel_is_lost() -> None:
    port, _, handle = goal_port(cancel_grace_s=0.0)
    handle.on_cancel = None
    cancel = asyncio.Event()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", MOVE, cancel=cancel))
    await settle()
    cancel.set()
    with pytest.raises(GoalLost) as raised:
        await call
    assert handle.cancels == 1 and "did not end" in raised.value.message


async def test_an_abandoned_call_cancels_its_goal() -> None:
    port, _, handle = goal_port()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", MOVE))
    await settle()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert handle.cancels == 1


@pytest.mark.parametrize(
    "status, fields, outcome, kind",
    [
        ("FAILED", {"failure": move_arm.Failure("precondition_failed", "the arm touched the table")}, FAILED, "precondition_failed"),
        ("FAILED", {}, FAILED, "goal_failed"),
        ("CANCELLED", {"cancel_reason": "the stack is halted"}, CANCELLED, "cancelled"),
    ],
)
async def test_how_a_goal_ended(status, fields, outcome, kind) -> None:
    port, _, handle = goal_port()
    handle.end(status, **fields)
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", MOVE)
    assert (raised.value.outcome, raised.value.failure_kind) == (outcome, kind)


@pytest.mark.parametrize("status", ["ABANDONED", "EXPIRED"])
async def test_a_goal_whose_end_is_unknown_is_lost(status) -> None:
    port, _, handle = goal_port()
    handle.end(status)
    with pytest.raises(GoalLost) as raised:
        await port.call("limb_motion", "move_arm", MOVE)
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "goal_lost")


async def test_a_goal_without_admission_is_lost() -> None:
    port, action, _ = goal_port()
    action.error = TimeoutError()
    with pytest.raises(GoalLost):
        await port.call("limb_motion", "move_arm", MOVE)


# --- Topics --------------------------------------------------------------------------------


def colour(index: int) -> video_stream.Message:
    return video_stream.Message(header=video_stream.MessageHeader(frame="optical", timestamp=float(index), capture_index=index, align_mode="none"), encoding="rgb8", width=1, height=1, data=bytes([index, 0, 0]))


async def test_a_read_gives_the_first_message_of_its_instance_after_it() -> None:
    port, slots = make_port()
    reading = asyncio.create_task(port.read("rgbd_camera", "video_stream", instance="chest"))
    await settle()
    (subscription,) = slots.fake("rgbd_camera", "video_stream").subscriptions
    subscription.queue.put_nowait((producer("alpha_wrist_left"), colour(1)))
    await settle()
    assert not reading.done()  # a frame of another camera
    subscription.queue.put_nowait((producer("alpha_chest"), colour(2)))
    message = await reading
    assert message["header"] == {"frame": "optical", "timestamp": "1970-01-01T00:00:02.000000000Z", "capture_index": 2, "align_mode": "none"}
    assert decode_color(message)[0, 0].tolist() == [2, 0, 0]
    wrist = await port.read("rgbd_camera", "video_stream", instance="wrist_left", min_capture_index=1)
    assert wrist["header"]["capture_index"] == 1
    assert len(slots.fake("rgbd_camera", "video_stream").subscriptions) == 1  # one subscription per stream
    await port.close()


async def test_a_read_with_a_least_capture_index() -> None:
    subscription = Subscription()
    cache = TopicCache(subscription, "video_stream", lambda producer: "chest")
    for index in (4, 5, 6):
        subscription.queue.put_nowait(("chest", colour(index)))
    await settle()
    assert (await cache.read("chest", min_capture_index=5))["header"]["capture_index"] == 5
    waiting = asyncio.create_task(cache.read("chest", min_capture_index=8))
    subscription.queue.put_nowait(("chest", colour(7)))
    await settle()
    assert not waiting.done()
    subscription.queue.put_nowait(("chest", colour(9)))
    assert (await waiting)["header"]["capture_index"] == 9
    await cache.close()


async def test_a_stream_with_no_new_message_is_stale() -> None:
    subscription = Subscription()
    cache = TopicCache(subscription, "video_stream", lambda producer: "chest")
    with pytest.raises(RobotError) as raised:
        await cache.read("chest", wait_s=0.0)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (UNAVAILABLE, "no_message", "chest/video_stream")
    subscription.queue.put_nowait(("chest", colour(1)))
    await settle()
    with pytest.raises(RobotError) as raised:
        await cache.read("chest", wait_s=0.0)
    assert raised.value.failure_kind == "stale"
    subscription.queue.put_nowait(ValueError("does not decode"))
    subscription.queue.put_nowait(capnp.KjException("a malformed message"))
    subscription.queue.put_nowait(("chest", colour(2)))
    await settle()
    assert (await cache.read("chest", min_capture_index=2))["header"]["capture_index"] == 2
    subscription.queue.put_nowait(None)
    await settle()
    with pytest.raises(RobotError) as raised:
        await cache.read("chest", wait_s=1.0)
    assert raised.value.failure_kind == "no_stream" and "the subscription ended" in raised.value.message


# --- Frames --------------------------------------------------------------------------------


def frame(encoding: str, data: bytes, width: int, height: int) -> dict:
    return {"encoding": encoding, "width": width, "height": height, "data": data}


def test_colour_frames_decode_to_rgb() -> None:
    picture = np.zeros((2, 3, 3), dtype=np.uint8)
    picture[:, :] = (200, 30, 10)
    assert decode_color(frame("rgb8", picture.tobytes(), 3, 2))[0, 0].tolist() == [200, 30, 10]
    assert decode_color(frame("bgr8", picture.tobytes(), 3, 2))[0, 0].tolist() == [10, 30, 200]
    assert decode_color(frame("rgb8", base64.b64encode(picture.tobytes()).decode(), 3, 2))[0, 0].tolist() == [200, 30, 10]
    ok, jpeg = cv2.imencode(".jpg", np.full((8, 8, 3), (10, 30, 200), dtype=np.uint8))
    rgb = decode_color(frame("mjpeg", jpeg.tobytes(), 8, 8))
    assert rgb.shape == (8, 8, 3) and abs(int(rgb[4, 4, 0]) - 200) < 8
    with pytest.raises(ValueError, match="needs 18 bytes"):
        decode_color(frame("rgb8", picture.tobytes()[:-1], 3, 2))
    with pytest.raises(ValueError, match="yuyv"):
        decode_color(frame("yuyv", b"", 0, 0))


def test_depth_frames_decode_to_metres() -> None:
    samples = np.array([[0, 650], [1000, 65535]], dtype="<u2")
    depth = decode_depth(frame("z16", samples.tobytes(), 2, 2), 0.001)
    assert depth.dtype == np.float32 and np.isnan(depth[0, 0])
    assert depth[0, 1] == pytest.approx(0.65) and depth[1, 0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        decode_depth(frame("z16", samples.tobytes()[:-2], 2, 2), 0.001)
    with pytest.raises(ValueError, match="depth encoding"):
        decode_depth(frame("rgb8", samples.tobytes(), 2, 2), 0.001)


# --- The generated slots, in the generated harness -----------------------------------------


async def test_the_port_reaches_the_robot_through_the_generated_slots(tmp_path) -> None:
    from peppygen.fixtures import harness
    from peppygen.parameters import Parameters

    async def setup(params, node_runner):
        return []

    parameters = Parameters(model="m", require_landlock=True, runs_root=str(tmp_path), vlm_model="v")
    async with harness.start(setup, parameters=parameters, rgbd_cameras_instance_ids=["chest", "wrist_left"], item_perception_vacant=True) as fixture:
        deps = fixture.mocks.deps
        port = RobotPort(Slots(fixture.node_runner), "alpha")
        assert port.implementers("rgbd_camera") == ["chest", "wrist_left"]
        assert port.offers("limb_motion") and port.offers("item_manipulation")
        assert not port.offers("item_perception") and not port.offers("rgb_camera")

        deps.limb_motion.check_arm_move.enqueue_response(check_arm_move.ResponseData(reachable=True, reason="ok", duration_s=1.5))
        assert await port.call("limb_motion", "check_arm_move", CHECK) == {"reachable": True, "reason": "ok", "duration_s": 1.5}
        (sent,) = deps.limb_motion.check_arm_move.captured()
        assert sent.arm_name == "left_arm" and time_text(sent.target.timestamp) == STAMP

        call = asyncio.create_task(port.call("limb_motion", "move_arm", MOVE, deadline_s=30.0))
        goal = await deps.limb_motion.move_arm.next_goal(5.0)
        assert goal.request.target.position == [0.3, 0.1, 0.2]
        running = await goal.accept()
        pose = move_arm.ResultResponseDataFinalPose(frame="base_link", timestamp=1796983200.25, position=[0.3, 0.1, 0.2], orientation=[0.0, 0.0, 0.0, 1.0])
        await running.complete(move_arm.ResultResponseData(final_pose=pose, ended_on_contact=False, action_time=1.0))
        assert (await call)["final_pose"]["timestamp"] == STAMP

        cancel = asyncio.Event()
        call = asyncio.create_task(port.call("limb_motion", "move_arm", MOVE, cancel=cancel))
        running = await (await deps.limb_motion.move_arm.next_goal(5.0)).accept()
        cancel.set()
        await asyncio.wait_for(running.cancel_signal(), 5.0)
        await running.complete_cancelled("stopped", move_arm.ResultResponseData(final_pose=pose, ended_on_contact=False, action_time=0.5))
        with pytest.raises(RobotError) as raised:
            await call
        assert (raised.value.outcome, raised.value.message) == (CANCELLED, "stopped")

        reading = asyncio.create_task(port.read("rgbd_camera", "video_stream", instance="chest"))
        chest, wrist = deps.rgbd_cameras
        assert await chest.video_stream.wait_for_subscriber(5.0) and await wrist.video_stream.wait_for_subscriber(5.0)
        await wrist.video_stream.publish(colour(1))
        await chest.video_stream.publish(colour(2))
        message = await reading
        assert message["header"]["capture_index"] == 2 and decode_color(message)[0, 0].tolist() == [2, 0, 0]
        await port.close()


async def test_a_closed_stream_lets_its_subscription_go_without_the_cyclic_collector() -> None:
    # A subscription that outlives its reader fills its queue on the wire, and a full queue holds up every message
    # of the node's session: the node stops answering its health checks and the daemon kills it.
    class Inner:
        pass

    class Waiting:
        def __init__(self) -> None:
            self._inner = Inner()

        async def next(self):
            await asyncio.get_running_loop().create_future()

    gc.disable()
    try:
        subscription = Waiting()
        inner = weakref.ref(subscription._inner)
        stream = TopicCache(subscription, "limb_states", lambda producer: "alpha")
        del subscription
        await asyncio.sleep(0.01)
        await stream.close()
        del stream
        await asyncio.sleep(0.01)
        assert inner() is None
    finally:
        gc.enable()
