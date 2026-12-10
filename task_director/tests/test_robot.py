"""RobotPort against fakes of the codec clients: deadlines, the move check,
goals and their cancel, the errors of a call, the topic cache and the
decoding of raw frames. The contract documents are parsed by the real codec."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from peppylib import FailureError, codec

from brainlib.errors import CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError
from task_director.fleet import Instance, Listing, Pin, Robot, Unanswered
from task_director.robot import Contracts, GoalLost, NodeIdentity, RobotPort, TopicCache, decode_color, decode_depth

LIMB_MOTION = """{
  peppy_schema: "contract/v1",
  manifest: { name: "limb_motion", tag: "v1", description: ["Arms."] },
  interfaces: {
    services: [
      { name: "check_arm_move", description: "d", request_message_format: { arm_name: "string" }, response_message_format: { reachable: "bool" } },
    ],
    actions: [
      { name: "move_arm", description: "d", marks: ["moves_robot"],
        goal_service: { request_message_format: { arm_name: "string", duration_s: "f64" } },
        result_service: { response_message_format: { ended_on_contact: "bool" } } },
    ],
  },
}"""
MOTION_PLANNING = """{
  peppy_schema: "contract/v1",
  manifest: { name: "motion_planning", tag: "v1", description: ["Plans."] },
  interfaces: {
    actions: [
      { name: "plan_joint_path", description: "d",
        goal_service: { request_message_format: { arm_name: "string" } },
        result_service: { response_message_format: { frame: "string" } } },
    ],
  },
}"""
LIMB_STATE = """{
  peppy_schema: "contract/v1",
  manifest: { name: "limb_state", tag: "v1", description: ["State."] },
  interfaces: {
    topics: [ { name: "limb_states", description: "d", qos_profile: "reliable", message_format: { timestamp: "string" } } ],
  },
}"""
DOCUMENTS = {"sha-limb": LIMB_MOTION, "sha-plan": MOTION_PLANNING, "sha-state": LIMB_STATE, "sha-plan-2": MOTION_PLANNING}

ALPHA = Robot(
    name="alpha",
    software="running",
    instances=(
        Instance("backbone_inst", "alpha_backbone_inst", "cn-local"),
        Instance("planner_inst", "alpha_planner_inst", "cn-local"),
        Instance("planner_two", "alpha_planner_two", "cn-local"),
    ),
    contracts=(
        Pin("limb_motion", "v1", "sha-limb", ("backbone_inst",)),
        Pin("limb_state", "v1", "sha-state", ("backbone_inst",)),
        Pin("motion_planning", "v1", "sha-plan", ("planner_inst",)),
    ),
)


class PortFleet:
    """The part of Fleet that the port uses."""

    def __init__(self):
        self.refusal: tuple[str, str] | None = None
        self.unanswered = False
        self.checked: list[str] = []
        self.robots = (ALPHA,)

    async def check_move(self, instance: str):
        self.checked.append(instance)
        if self.unanswered:
            raise Unanswered("TimeoutError()")
        return self.refusal

    async def document(self, name: str, tag: str, sha256: str) -> str:
        return DOCUMENTS[sha256]

    async def refresh(self) -> Listing:
        return Listing(halted=False, halted_by="", robots=self.robots, leases=())


class ServiceClient:
    def __init__(self):
        self.answer: object = {"reachable": True}
        self.calls: list[tuple] = []

    async def call(self, messenger, core_node, instance_id, producer, request, timeout):
        self.calls.append((producer, request, timeout))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class Handle:
    """A goal: it ends when the test resolves `ending`, or with `on_cancel`
    when the port cancels it (None: it does not end)."""

    def __init__(self, accepted=True, refusal=None):
        self.accepted = accepted
        self.refusal = refusal
        self.goal_id = "goal-1"
        self.ending: asyncio.Future = asyncio.get_running_loop().create_future()
        self.cancels = 0
        self.on_cancel: object = SimpleNamespace(status="cancelled", result={}, reason="cancelled by its caller", failure_kind=None, failure_message=None)

    def end(self, status: str, **fields) -> None:
        outcome = SimpleNamespace(status=status, result=fields.get("result"), reason=fields.get("reason"), failure_kind=fields.get("failure_kind"), failure_message=fields.get("failure_message"))
        self.ending.set_result(outcome)

    async def result(self, messenger, timeout):
        return await self.ending

    async def cancel(self, messenger, timeout):
        self.cancels += 1
        if self.on_cancel is not None and not self.ending.done():
            self.ending.set_result(self.on_cancel)
        return "signalled"


class ActionClient:
    def __init__(self):
        self.handle: Handle | None = None
        self.error: Exception | None = None
        self.goals: list[tuple] = []

    async def send_goal(self, messenger, core_node, instance_id, producer, goal, goal_timeout_secs):
        self.goals.append((producer, goal))
        if self.error is not None:
            raise self.error
        return self.handle


class Consumer:
    def __init__(self):
        self.queue: asyncio.Queue = asyncio.Queue()

    async def next_message(self):
        item = self.queue.get_nowait() if not self.queue.empty() else await self.queue.get()
        if isinstance(item, Exception):
            raise item
        return None if item is None else ("producer", item)


class FakeContracts(Contracts):
    """The real parsing of the documents, with fake clients and subscriptions."""

    def __init__(self, fleet):
        super().__init__(fleet)
        self.services: dict[str, ServiceClient] = {}
        self.actions: dict[str, ActionClient] = {}
        self.consumers: list[Consumer] = []

    def client(self, contract, sha256, kind, member):
        return (self.services if kind == "service" else self.actions).setdefault(member, ServiceClient() if kind == "service" else ActionClient())

    async def subscribe(self, identity, contract, topic, producer):
        consumer = Consumer()
        self.consumers.append(consumer)
        return consumer


def make_port(**kwargs) -> tuple[RobotPort, PortFleet, FakeContracts]:
    fleet = PortFleet()
    contracts = FakeContracts(fleet)
    port = RobotPort(NodeIdentity("messenger", "cn-local", "task_director_inst"), fleet, contracts, ALPHA, **kwargs)
    return port, fleet, contracts


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


# --- Services -----------------------------------------------------------------------------


async def test_a_service_runs_with_the_deadline_of_its_member() -> None:
    port, fleet, contracts = make_port()
    assert await port.call("limb_motion", "check_arm_move", {"arm_name": "left_arm"}) == {"reachable": True}
    producer, request, timeout = contracts.services["check_arm_move"].calls[-1]
    assert (producer.core_node, producer.instance_id) == ("cn-local", "alpha_backbone_inst")
    assert request == {"arm_name": "left_arm"} and timeout == 5.0
    await port.call("limb_motion", "check_arm_move", {"arm_name": "left_arm"}, deadline_s=1.0)
    assert contracts.services["check_arm_move"].calls[-1][2] == 1.0
    await port.call("limb_motion", "check_arm_move", {"arm_name": "left_arm"}, deadline_s=120.0)
    assert contracts.services["check_arm_move"].calls[-1][2] == 5.0
    assert fleet.checked == []  # no mark moves_robot: no move check


@pytest.mark.parametrize(
    "error, outcome, kind",
    [
        (TimeoutError(), FAILED, "timeout"),
        (ConnectionError("gone"), UNAVAILABLE, "unreachable"),
        (FailureError("unreachable", "the arm cannot get there"), FAILED, "unreachable"),
        (codec.ConversionError("`arm_name` is not a string"), REFUSED, "rejected"),
        (codec.UndeclaredFailureKindError("kind `odd`"), FAILED, "undeclared_failure"),
    ],
)
async def test_the_errors_of_a_service(error, outcome, kind) -> None:
    port, _, contracts = make_port()
    await port.call("limb_motion", "check_arm_move", {"arm_name": "left_arm"})
    contracts.services["check_arm_move"].answer = error
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "check_arm_move", {"arm_name": "left_arm"})
    assert (raised.value.operation, raised.value.outcome, raised.value.failure_kind) == ("limb_motion.check_arm_move", outcome, kind)


async def test_members_the_robot_does_not_offer() -> None:
    port, _, _ = make_port()
    for contract, member, instance, kind in [
        ("workspace", "describe_workspace", None, "not_offered"),
        ("limb_motion", "move_base", None, "not_offered"),
        ("limb_motion", "check_arm_move", "chest", "not_offered"),
    ]:
        with pytest.raises(RobotError) as raised:
            await port.call(contract, member, {}, instance=instance)
        assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, kind)
    assert port.offers("limb_motion") and not port.offers("workspace")
    assert port.implementers("motion_planning") == ["planner_inst"]
    assert await port.request_format("limb_motion", "move_arm") == {"arm_name": "string", "duration_s": "f64"}


async def test_a_contract_on_two_instances_needs_one_named() -> None:
    port, _, contracts = make_port()
    port._robot = Robot(ALPHA.name, ALPHA.software, ALPHA.instances, (*ALPHA.contracts, Pin("motion_planning", "v1", "sha-plan-2", ("planner_two",))))
    with pytest.raises(RobotError) as raised:
        await port.call("motion_planning", "plan_joint_path", {"arm_name": "left_arm"})
    assert raised.value.failure_kind == "ambiguous"
    contracts.actions["plan_joint_path"] = client = ActionClient()
    client.handle = Handle()
    client.handle.end("completed", result={"frame": "base_link"})
    assert await port.call("motion_planning", "plan_joint_path", {"arm_name": "left_arm"}, instance="planner_two") == {"frame": "base_link"}
    assert client.goals[-1][0].instance_id == "alpha_planner_two"


async def test_open_finds_the_robot_in_a_fresh_listing() -> None:
    fleet = PortFleet()
    port = await RobotPort.open(NodeIdentity("m", "cn", "i"), fleet, FakeContracts(fleet), "alpha")
    assert port.robot == "alpha"
    with pytest.raises(RobotError) as raised:
        await RobotPort.open(NodeIdentity("m", "cn", "i"), fleet, FakeContracts(fleet), "beta")
    assert (raised.value.failure_kind, raised.value.message) == ("unknown_robot", "the fleet lists no robot `beta` (it lists alpha)")


# --- Actions ------------------------------------------------------------------------------


def goal_port(**kwargs) -> tuple[RobotPort, PortFleet, Handle]:
    port, fleet, contracts = make_port(**kwargs)
    client = contracts.actions.setdefault("move_arm", ActionClient())
    client.handle = Handle()
    return port, fleet, client.handle


async def test_a_move_asks_the_daemon_first_and_follows_its_goal() -> None:
    port, fleet, handle = goal_port()
    goals: list[str] = []
    handle.end("completed", result={"ended_on_contact": False})
    answer = await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}, deadline_s=120.0, on_goal=goals.append)
    assert answer == {"ended_on_contact": False} and goals == ["goal-1"]
    assert fleet.checked == ["alpha_backbone_inst"]


@pytest.mark.parametrize("refusal, unanswered, kind", [(("leased", "robot alpha is leased by xr_commander"), False, "leased"), (None, True, "unanswered")])
async def test_a_move_the_daemon_refuses_is_not_sent(refusal, unanswered, kind) -> None:
    port, fleet, _ = goal_port()
    fleet.refusal, fleet.unanswered = refusal, unanswered
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0})
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, kind)
    assert port.contracts.actions["move_arm"].goals == []


async def test_a_cancel_set_before_the_call_sends_nothing() -> None:
    port, fleet, _ = goal_port()
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}, cancel=cancel)
    assert raised.value.outcome == CANCELLED and fleet.checked == []


async def test_a_refused_goal() -> None:
    port, _, _ = goal_port()
    port.contracts.actions["move_arm"].handle = Handle(accepted=False, refusal=("busy", "the arm runs another goal"))
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0})
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.message) == (REFUSED, "busy", "the arm runs another goal")


async def test_a_cancel_cancels_the_goal() -> None:
    port, _, handle = goal_port()
    cancel = asyncio.Event()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}, cancel=cancel))
    await settle()
    cancel.set()
    with pytest.raises(RobotError) as raised:
        await call
    assert raised.value.outcome == CANCELLED and handle.cancels == 1


async def test_a_goal_past_its_deadline_fails_deadline() -> None:
    port, _, handle = goal_port()
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}, deadline_s=0.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "deadline") and handle.cancels == 1


async def test_a_goal_that_does_not_end_after_its_cancel_is_lost() -> None:
    port, _, handle = goal_port(cancel_grace_s=0.0)
    handle.on_cancel = None
    cancel = asyncio.Event()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}, cancel=cancel))
    await settle()
    cancel.set()
    with pytest.raises(GoalLost) as raised:
        await call
    assert handle.cancels == 1 and "did not end" in raised.value.message


async def test_an_abandoned_call_cancels_its_goal() -> None:
    port, _, handle = goal_port()
    call = asyncio.create_task(port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0}))
    await settle()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert handle.cancels == 1


@pytest.mark.parametrize(
    "status, fields, outcome, kind",
    [
        ("failed", {"failure_kind": "contact", "failure_message": "the arm touched the table"}, FAILED, "contact"),
        ("failed", {}, FAILED, "goal_failed"),
        ("cancelled", {"reason": "the stack is halted"}, CANCELLED, "cancelled"),
    ],
)
async def test_how_a_goal_ended(status, fields, outcome, kind) -> None:
    port, _, handle = goal_port()
    handle.end(status, **fields)
    with pytest.raises(RobotError) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0})
    assert (raised.value.outcome, raised.value.failure_kind) == (outcome, kind)


@pytest.mark.parametrize("status", ["abandoned", "expired"])
async def test_a_goal_whose_end_is_unknown_is_lost(status) -> None:
    port, _, handle = goal_port()
    handle.end(status)
    with pytest.raises(GoalLost) as raised:
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0})
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "goal_lost")


async def test_a_goal_without_admission_is_lost() -> None:
    port, _, _ = goal_port()
    port.contracts.actions["move_arm"].error = TimeoutError()
    with pytest.raises(GoalLost):
        await port.call("limb_motion", "move_arm", {"arm_name": "left_arm", "duration_s": 1.0})


# --- Topics --------------------------------------------------------------------------------


async def test_a_read_gives_the_first_message_after_it() -> None:
    port, _, contracts = make_port()
    reading = asyncio.create_task(port.read("limb_state", "limb_states"))
    await settle()
    (consumer,) = contracts.consumers
    consumer.queue.put_nowait({"timestamp": "t1"})
    assert await reading == {"timestamp": "t1"}
    reading = asyncio.create_task(port.read("limb_state", "limb_states"))
    await settle()
    assert not reading.done()  # t1 is older than the read
    consumer.queue.put_nowait({"timestamp": "t2"})
    assert await reading == {"timestamp": "t2"}
    assert len(contracts.consumers) == 1  # one subscription per stream
    await port.close()


async def test_a_read_with_a_least_capture_index() -> None:
    consumer = Consumer()
    cache = TopicCache(consumer, "chest/video_stream")
    for index in (4, 5, 6):
        consumer.queue.put_nowait({"header": {"capture_index": index}})
    await settle()
    assert (await cache.read(min_capture_index=5))["header"]["capture_index"] == 5
    waiting = asyncio.create_task(cache.read(min_capture_index=8))
    consumer.queue.put_nowait({"header": {"capture_index": 7}})
    await settle()
    assert not waiting.done()
    consumer.queue.put_nowait({"header": {"capture_index": 9}})
    assert (await waiting)["header"]["capture_index"] == 9
    await cache.close()


async def test_a_stream_with_no_new_message_is_stale() -> None:
    consumer = Consumer()
    cache = TopicCache(consumer, "chest/video_stream")
    with pytest.raises(RobotError) as raised:
        await cache.read(wait_s=0.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "no_message")
    consumer.queue.put_nowait({"header": {"capture_index": 1}})
    await settle()
    with pytest.raises(RobotError) as raised:
        await cache.read(wait_s=0.0)
    assert raised.value.failure_kind == "stale"
    consumer.queue.put_nowait(ValueError("does not decode"))
    consumer.queue.put_nowait(None)
    await settle()
    with pytest.raises(RobotError) as raised:
        await cache.read(wait_s=1.0)
    assert raised.value.failure_kind == "no_stream" and "the subscription ended" in raised.value.message


# --- Frames --------------------------------------------------------------------------------


def frame(encoding: str, data: bytes, width: int, height: int) -> dict:
    return {"encoding": encoding, "width": width, "height": height, "data": base64.b64encode(data).decode()}


def test_colour_frames_decode_to_rgb() -> None:
    picture = np.zeros((2, 3, 3), dtype=np.uint8)
    picture[:, :] = (200, 30, 10)
    assert decode_color(frame("rgb8", picture.tobytes(), 3, 2))[0, 0].tolist() == [200, 30, 10]
    assert decode_color(frame("bgr8", picture.tobytes(), 3, 2))[0, 0].tolist() == [10, 30, 200]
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
