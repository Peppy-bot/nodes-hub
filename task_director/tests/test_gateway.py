"""Offline tests of RobotGateway against a fake native port of the robot
(`FakePort`): the members of its contracts, its streams of raw frames and
the errors that `RobotPort` raises."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import threading
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

from brainlib.errors import BLOCKED, CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError
from brainlib.frame import Frame
from task_director.events import EventLog
from task_director.gateway import GatewayLimits, RobotGateway, contract_schema, time_ns, transform_matrix
from task_director.robot import GoalLost

COLOR_W, COLOR_H = 64, 36
DEPTH_W, DEPTH_H = 32, 18
ARMS = ["left_arm", "right_arm"]


def stamp(index: int) -> str:
    return f"1970-01-01T00:00:{index:02d}.{index:09d}Z"


def color_frame(index: int, frame: str, rgb: tuple[int, int, int], encoding: str = "rgb8") -> dict:
    picture = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    picture[:, :] = rgb if encoding == "rgb8" else rgb[::-1]
    return {
        "header": {"frame": frame, "timestamp": stamp(index), "capture_index": index},
        "encoding": encoding,
        "width": COLOR_W,
        "height": COLOR_H,
        "data": base64.b64encode(picture.tobytes()).decode(),
    }


def depth_frame(index: int, millimetres: int) -> dict:
    samples = np.full((DEPTH_H, DEPTH_W), millimetres, dtype="<u2")
    samples[0, :] = 0
    return {
        "header": {"frame": "chest_optical_frame", "timestamp": stamp(index), "capture_index": index},
        "encoding": "z16",
        "width": DEPTH_W,
        "height": DEPTH_H,
        "data": base64.b64encode(samples.tobytes()).decode(),
    }


def intrinsics(width: int, height: int) -> dict:
    return {"width": width, "height": height, "fx": width, "fy": width, "cx": width / 2 - 0.5, "cy": height / 2 - 0.5, "distortion_model": "none", "distortion": []}


@dataclass
class Goal:
    """An action goal of the fake robot: it completes with `result`, runs
    until its cancel (`never_ends`), or its end is lost (`lost`)."""

    result: dict = field(default_factory=dict)
    never_ends: bool = False
    lost: bool = False


class FakePort:
    """The surface of `RobotPort` that the gateway uses."""

    robot = "alpha"

    def __init__(self):
        self.members: dict[tuple[str, str], Callable[[dict], Any]] = {}
        self.formats: dict[tuple[str, str], dict] = {}
        self.instances: dict[str, list[str]] = {}
        self.streams: dict[tuple[str, str, str | None], Callable[[int | None], dict]] = {}
        self.calls: list[tuple[str, str, dict, str | None]] = []
        self.reads: list[tuple[str, str, str | None, int | None]] = []
        self.cancels = 0
        self.closed = False

    def implementers(self, contract: str) -> list[str]:
        return list(self.instances.get(contract, []))

    def offers(self, contract: str) -> bool:
        return bool(self.instances.get(contract))

    async def request_format(self, contract: str, member: str, *, instance: str | None = None) -> dict:
        if (contract, member) not in self.formats:
            raise RobotError(f"{contract}.{member}", UNAVAILABLE, "not_offered", f"robot alpha implements no {contract}")
        return self.formats[(contract, member)]

    async def call(self, contract, member, request, *, instance=None, cancel=None, deadline_s=None, on_goal=None) -> dict:
        operation = f"{contract}.{member}"
        if cancel is not None and cancel.is_set():
            raise RobotError(operation, CANCELLED, "cancelled", "cancelled before it was sent")
        self.calls.append((contract, member, request, instance))
        handler = self.members.get((contract, member))
        if handler is None:
            raise RobotError(operation, UNAVAILABLE, "not_offered", f"robot alpha implements no {contract}")
        answer = handler(request)
        if not isinstance(answer, Goal):
            return answer
        if on_goal is not None:
            on_goal(f"goal-{len(self.calls)}")
        if answer.lost:
            raise GoalLost(operation, "the end of the goal is unknown")
        if answer.never_ends:
            while not (cancel is not None and cancel.is_set()):
                await asyncio.sleep(0.001)
            self.cancels += 1
            raise RobotError(operation, CANCELLED, "cancelled", "the goal was cancelled")
        return answer.result

    async def read(self, contract, topic, *, instance=None, min_capture_index=None) -> dict:
        self.reads.append((contract, topic, instance, min_capture_index))
        return self.streams[(contract, topic, instance)](min_capture_index)

    async def close(self) -> None:
        self.closed = True

    def sent(self, contract: str, member: str) -> list[dict]:
        return [request for called, name, request, _ in self.calls if (called, name) == (contract, member)]

    def colour_reads(self) -> list:
        return [read for read in self.reads if read[1] == "video_stream"]


def answer(value: dict) -> Callable[[dict], dict]:
    return lambda _request: value


def fail(outcome: str, kind: str, message: str) -> Callable[[dict], Any]:
    def handler(request):
        raise RobotError("x", outcome, kind, message)

    return handler


def stream(indices: list[int], make: Callable[[int], dict]) -> Callable[[int | None], dict]:
    """A stream that gives the next of `indices` at each read (the last one
    repeats); a read with a least capture index skips the lower ones, and is
    stale when none reaches it."""

    def read(min_capture_index: int | None) -> dict:
        while True:
            index = indices.pop(0) if len(indices) > 1 else indices[0]
            if min_capture_index is None or index >= min_capture_index:
                return make(index)
            if len(indices) == 1 and indices[0] < min_capture_index:
                raise RobotError("rgbd_camera.video_stream", UNAVAILABLE, "stale", "no new message in 2.0 s")

    return read


GRAB_FORMAT = {
    "gripper_name": "string",
    "item_id": "string",
    "target": {
        "$type": "object",
        "frame": {"$type": "string", "$optional": True},
        "position": {"$type": "array", "$items": "f64", "$length": 3},
        "orientation": {"$type": "array", "$items": "f64", "$length": 4, "$optional": True},
    },
    "max_effort": {"$type": "f64", "$description": "0 = no preference."},
}
ATTACH_FORMAT = {
    "object_id": "string",
    "link_name": "string",
    "touch_links": {"$type": "array", "$items": "string"},
    "operation": {"$type": "string", "$enum": ["attach", "detach"]},
}


def fake_robot() -> tuple[FakePort, SimpleNamespace]:
    port = FakePort()
    world = SimpleNamespace(
        joints=[0.0] * 14,
        jitter=0.0,
        limb_reads=0,
        color_indices=[10],
        depth_indices=[10],
        wrist_indices=[20],
        lookups=[],
        move_goal=lambda: Goal(result={"final_pose": {"position": [0.3, 0.0, 0.5]}, "ended_on_contact": False, "action_time": 1.0}),
    )
    port.instances = {
        "robot_identity": ["init_inst"],
        "limb_state": ["backbone_inst"],
        "sensor_mounts": ["init_inst"],
        "robot_guide": ["init_inst"],
        "motion_planning": ["planner_inst"],
        "camera_geometry": ["wrist_left", "chest"],
        "rgb_camera": ["wrist_left"],
        "rgbd_camera": ["chest"],
        "transform_lookup": ["transforms_inst"],
        "limb_motion": ["backbone_inst"],
        "postures": ["backbone_inst"],
        "collision_status": ["backbone_inst"],
        "workspace": ["backbone_inst"],
        "robot_stop": ["backbone_inst"],
        "item_perception": ["brain_inst"],
        "item_manipulation": ["brain_inst"],
    }
    members = port.members
    members[("robot_identity", "get_identity")] = answer({"robot": "alpha", "model": "openarm_v2"})
    members[("limb_state", "get_limb_names")] = answer({"arm_names": ARMS, "joints_per_arm": [7, 7], "gripper_names": ["left_gripper", "right_gripper"]})
    members[("sensor_mounts", "describe_sensors")] = answer(
        {
            "robot_frame": "base_link",
            "sensor_names": ["wrist_left", "chest"],
            "sensor_kinds": ["rgb_camera", "rgbd_camera"],
            "sensor_frames": ["wrist_left_optical_frame", "chest_optical_frame"],
            "carried_by": ["left_arm", ""],
        }
    )
    members[("motion_planning", "describe_arms")] = answer(
        {
            "arms": [
                {
                    "name": name,
                    "gripper_name": name.replace("arm", "gripper"),
                    "joint_names": [f"{name}_j{index}" for index in range(7)],
                    "joint_lower_limits": [-1.5] * 7,
                    "joint_upper_limits": [1.5] * 7,
                    "link_names": [f"{name}_tcp"],
                    "grasp_link": f"{name}_tcp",
                    "approach_axis": "+z",
                    "closing_axis": "+y",
                    "gripper_links": [],
                }
                for name in ARMS
            ],
            "body_link_names": ["body"],
        }
    )
    members[("robot_guide", "get_guide")] = answer({"park_arm_names": ARMS, "park_joints_per_arm": [7, 7], "park_joint_positions": list(range(14))})
    members[("camera_geometry", "get_color_intrinsics")] = answer(intrinsics(COLOR_W, COLOR_H))
    members[("camera_geometry", "get_depth_intrinsics")] = answer(intrinsics(DEPTH_W, DEPTH_H))
    members[("rgbd_camera", "depth_stream_info")] = answer({"depth_unit": 0.001})

    def lookup(request: dict) -> dict:
        world.lookups.append(request)
        return {"frame": request["target_frame"], "child_frame": request["source_frame"], "position": [0.1, 0.0, 0.8], "orientation": [1.0, 0.0, 0.0, 0.0]}

    members[("transform_lookup", "lookup_transform")] = lookup
    for contract, member in (("limb_motion", "move_arm"), ("limb_motion", "move_arm_joints"), ("postures", "move_to_ready"), ("postures", "move_to_home"), ("limb_motion", "execute_joint_path")):
        members[(contract, member)] = lambda _request: world.move_goal()
    members[("limb_motion", "move_gripper")] = lambda request: Goal(result={"final_opening": request["opening"], "settled": True})
    members[("robot_stop", "stop")] = answer({"stopped": ["left_arm"]})
    members[("limb_motion", "check_arm_move")] = answer({"reachable": True, "reason": "", "duration_s": 1.5})
    members[("motion_planning", "plan_joint_path")] = lambda request: Goal(
        result={
            "frame": "base_link",
            "arms": [
                {
                    "arm_name": request["arms"][0]["arm_name"],
                    "start_joint_positions": [0.0] * 7,
                    "waypoints": [{"joint_positions": [0.1] * 7, "position": [0.3, -0.2, 0.4], "orientation": [0, 1, 0, 0]}],
                }
            ],
        }
    )
    members[("item_manipulation", "grab_item")] = lambda _request: Goal(result={"success": False, "message": "the grasp closed on nothing", "gripper_name": "left_gripper"})
    port.formats[("item_manipulation", "grab_item")] = GRAB_FORMAT
    members[("item_perception", "scan_items")] = lambda _request: Goal(result={"item_ids": ["i1"], "labels": ["apple"]})
    port.formats[("item_perception", "scan_items")] = {"timeout_s": "f64"}

    def limb_state(_min: int | None) -> dict:
        world.limb_reads += 1
        joints = [value + world.jitter * (world.limb_reads % 2) for value in world.joints]
        return {
            "frame": "base_link",
            "timestamp": stamp(world.limb_reads % 60),
            "arm_names": ARMS,
            "joints_per_arm": [7, 7],
            "joint_positions": joints,
            "grasp_points": [{"position": [0.4, 0.28, 0.56], "orientation": [0, 0, 0, 1]}, {"position": [0.4, -0.28, 0.56], "orientation": [0, 0, 0, 1]}],
            "gripper_names": ["left_gripper", "right_gripper"],
            "gripper_openings": [0.0, 1.0],
        }

    port.streams[("limb_state", "limb_states", None)] = limb_state
    port.streams[("collision_status", "collision_status", None)] = lambda _min: {"distance": 0.12, "stopped": False}
    port.streams[("rgbd_camera", "video_stream", "chest")] = stream(world.color_indices, lambda index: color_frame(index, "chest_optical_frame", (200, 30, 30), "bgr8"))
    port.streams[("rgbd_camera", "depth_stream", "chest")] = stream(world.depth_indices, lambda index: depth_frame(index, 650))
    port.streams[("rgb_camera", "video_stream", "wrist_left")] = stream(world.wrist_indices, lambda index: color_frame(index, "wrist_left_optical_frame", (30, 200, 30)))
    return port, world


def make_gateway(tmp_path, port: FakePort, **limits) -> tuple[RobotGateway, EventLog]:
    events = EventLog(tmp_path / "events.jsonl", task_id="t1")
    limits.setdefault("reconcile_interval_s", 0.01)
    return RobotGateway(port, events, GatewayLimits(**limits)), events


def sent(port: FakePort, contract: str, member: str) -> list[dict]:
    return port.sent(contract, member)


# --- Pure helpers -------------------------------------------------------------------


def test_time_ns_keeps_nanoseconds() -> None:
    assert time_ns("1970-01-01T00:00:01.000000001Z") - time_ns("1970-01-01T00:00:01Z") == 1
    assert time_ns("1970-01-01T01:41:55.054000328Z") > time_ns("1970-01-01T01:41:55.054000327Z")
    assert time_ns("1970-01-01T01:00:00+01:00") == 0
    with pytest.raises(ValueError):
        time_ns("yesterday")


def test_transform_matrix_maps_camera_points_to_base() -> None:
    T = transform_matrix([0.1, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0])  # 180 degrees about x
    point = T @ np.array([0.0, 0.0, 0.5, 1.0])
    assert np.allclose(point[:3], [0.1, 0.0, 0.3])
    quarter = transform_matrix([0, 0, 0], [0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)])
    assert np.allclose(quarter[:3, :3] @ [1, 0, 0], [0, 1, 0])


def test_contract_schema_reads_a_message_format() -> None:
    schema = contract_schema(GRAB_FORMAT)
    assert schema["required"] == ["gripper_name", "item_id", "target", "max_effort"] and schema["additionalProperties"] is False
    target = schema["properties"]["target"]
    assert target["required"] == ["position"]
    assert target["properties"]["position"] == {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    assert schema["properties"]["max_effort"] == {"type": "number"}
    assert contract_schema(ATTACH_FORMAT)["properties"]["operation"] == {"type": "string", "enum": ["attach", "detach"]}
    assert contract_schema({"count": "u8", "id": "u64"})["properties"] == {"count": {"type": "integer", "minimum": 0, "maximum": 255}, "id": {"type": "string"}}
    assert contract_schema({}) == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


# --- Info and state ------------------------------------------------------------------


async def test_info_describes_the_robot(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    info = await gateway.info()
    assert info["robot"] == "alpha" and info["model"] == "openarm_v2" and info["robot_frame"] == "base_link"
    assert [arm["name"] for arm in info["arms"]] == ARMS
    assert info["arms"][0]["grasp_link"] == "left_arm_tcp" and info["arms"][0]["joints"] == 7
    cameras = {camera["name"]: camera for camera in info["cameras"]}
    assert cameras["chest"]["kind"] == "rgbd" and cameras["chest"]["depth_intrinsics"]["width"] == DEPTH_W
    assert cameras["wrist_left"]["kind"] == "rgb" and cameras["wrist_left"]["depth_intrinsics"] is None
    assert cameras["wrist_left"]["carried_by"] == "left_arm"
    assert info["park_pose"]["right_arm"] == list(range(7, 14))
    assert ("camera_geometry", "get_depth_intrinsics", {}, "chest") in port.calls
    calls = len(port.calls)
    await gateway.info()
    assert len(port.calls) == calls  # cached


async def test_info_of_an_unknown_member_is_unavailable(tmp_path) -> None:
    port, _ = fake_robot()
    del port.members[("robot_guide", "get_guide")]
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.info()
    assert (raised.value.operation, raised.value.outcome, raised.value.failure_kind) == ("robot.info", UNAVAILABLE, "not_offered")


async def test_state_reads_limbs_and_collision(tmp_path) -> None:
    port, world = fake_robot()
    world.joints = [float(index) / 10 for index in range(14)]
    gateway, _ = make_gateway(tmp_path, port)
    state = await gateway.state()
    assert state["arms"]["right_arm"]["joints"] == pytest.approx([index / 10 for index in range(7, 14)])
    assert state["arms"]["left_arm"]["position"] == [0.4, 0.28, 0.56]
    assert state["grippers"] == {"left_gripper": 0.0, "right_gripper": 1.0}
    assert state["collision"]["distance"] == 0.12


async def test_state_of_a_robot_without_collision_status(tmp_path) -> None:
    port, _ = fake_robot()
    del port.instances["collision_status"]
    gateway, _ = make_gateway(tmp_path, port)
    state = await gateway.state()
    assert state["collision"] == {} and "right_arm" in state["arms"]


# --- Capture -------------------------------------------------------------------------


async def test_capture_rgbd_synchronized(tmp_path) -> None:
    port, world = fake_robot()
    gateway, events = make_gateway(tmp_path, port)
    frame = await gateway.capture("chest")
    assert isinstance(frame, Frame)
    assert frame.rgb.shape == (COLOR_H, COLOR_W, 3) and frame.rgb.dtype == np.uint8
    assert frame.rgb[10, 10].tolist() == [200, 30, 30]  # bgr8 decoded to RGB
    assert frame.depth is not None and frame.depth.dtype == np.float32
    assert np.isnan(frame.depth[0]).all() and np.nanmedian(frame.depth) == pytest.approx(0.65)
    assert frame.capture_index == 10 and frame.timestamp == stamp(10)
    assert frame.depth_intrinsics is not None and frame.depth_intrinsics.width == DEPTH_W
    assert np.allclose(frame.T_base_camera[:3, 3], [0.1, 0.0, 0.8])
    lookup = world.lookups[-1]
    assert lookup["source_timestamp"] == stamp(10) and lookup["target_frame"] == "base_link"
    assert lookup["source_frame"] == "chest_optical_frame"
    event = events.recent("op")[-1]
    assert event["op"] == "robot.capture" and event["result"]["depth_valid_fraction"] == pytest.approx(17 / 18, abs=1e-3)
    assert "ndarray" not in json.dumps(event)  # the record holds no image arrays


async def test_capture_rereads_the_lower_stream_up_to_the_other_index(tmp_path) -> None:
    port, world = fake_robot()
    world.color_indices[:] = [10, 11, 12]
    world.depth_indices[:] = [12]
    gateway, _ = make_gateway(tmp_path, port)
    frame = await gateway.capture("chest")
    assert frame.capture_index == 12
    assert [read[3] for read in port.colour_reads()] == [None, 12]


async def test_capture_fails_when_streams_never_meet(tmp_path) -> None:
    port, world = fake_robot()
    world.color_indices[:] = [10, 12, 14, 16]
    world.depth_indices[:] = [11, 13, 15, 17]
    gateway, _ = make_gateway(tmp_path, port, capture_sync_attempts=3)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("chest")
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "unsynchronized")


async def test_capture_of_a_stream_that_falls_behind_is_unavailable(tmp_path) -> None:
    port, world = fake_robot()
    world.color_indices[:] = [10]
    world.depth_indices[:] = [11]
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("chest")
    assert (raised.value.operation, raised.value.outcome, raised.value.failure_kind) == ("robot.capture", UNAVAILABLE, "stale")


async def test_capture_after_waits_for_a_newer_frame(tmp_path) -> None:
    port, world = fake_robot()
    world.wrist_indices[:] = [5, 6, 9]
    gateway, _ = make_gateway(tmp_path, port)
    frame = await gateway.capture("wrist_left", after=stamp(7))
    assert frame.capture_index == 9 and frame.depth is None and frame.carried_by == "left_arm"
    assert frame.rgb[0, 0].tolist() == [30, 200, 30]


async def test_capture_after_gives_up_when_stale(tmp_path) -> None:
    port, world = fake_robot()
    world.wrist_indices[:] = [5]
    gateway, _ = make_gateway(tmp_path, port, capture_after_attempts=3)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("wrist_left", after=stamp(7))
    assert raised.value.failure_kind == "stale"


async def test_capture_of_a_frame_that_does_not_decode_fails(tmp_path) -> None:
    port, _ = fake_robot()
    port.streams[("rgb_camera", "video_stream", "wrist_left")] = lambda _min: {**color_frame(20, "wrist_left_optical_frame", (0, 0, 0)), "width": COLOR_W + 1}
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("wrist_left")
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "decode")


async def test_execute_capture_returns_wire_values(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    wire = await gateway.execute("robot.capture", {"camera": "chest"})
    assert isinstance(wire["rgb"], np.ndarray) and wire["capture_index"] == 10
    assert Frame.from_wire(wire).depth.shape == (DEPTH_H, DEPTH_W)


# --- Allowlist and validation ----------------------------------------------------------


@pytest.mark.parametrize("op", ["robot.drive_base", "simulation.world_apply", "vlm.ask", "robot.recent_calls", "__init__"])
async def test_only_allowlisted_operations_run(tmp_path, op: str) -> None:
    port, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, {})
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "not_allowed")
    assert port.calls == [] and port.reads == []
    assert events.recent("op")[-1]["failure_kind"] == "not_allowed"


@pytest.mark.parametrize(
    "op, args, needle",
    [
        ("robot.move_arm", {"arm": "left_arm", "position": [0.3, float("nan"), 0.5]}, "finite"),
        ("robot.move_arm", {"arm": "third_arm", "position": [0.3, 0.0, 0.5]}, "arm"),
        ("robot.move_arm", {"arm": "left_arm", "position": [0.3, 0.0]}, "position"),
        ("robot.move_arm", {"arm": "left_arm", "position": [0.3, 0.0, 0.5], "robot": "beta"}, "robot"),
        ("robot.move_arm", {"arm": "left_arm", "position": [0.3, 0.0, 0.5], "orientation": [0, 0, 0, 0]}, "quaternion"),
        ("robot.move_arm", {"arm": "left_arm", "position": [0.3, 0.0, 0.5], "duration_s": True}, "number"),
        ("robot.move_gripper", {"gripper": "left_gripper", "opening": 1.5}, "opening"),
        ("robot.move_gripper", {"gripper": "left_arm", "opening": 0.5}, "gripper"),
        ("robot.capture", {"camera": "head"}, "camera"),
        ("robot.capture", {"camera": "chest", "after": "soon"}, "after"),
        ("robot.move_arm_joints", {"arm": "left_arm", "joint_positions": [0.0] * 6}, "joint_positions"),
        ("robot.move_arm_joints", {"arm": "left_arm", "joint_positions": [2.0] + [0.0] * 6}, "limit"),
        ("robot.move_arm_planned_joints", {"arm": "left_arm", "joint_positions": [0.0] * 6}, "joint_positions"),
        ("robot.move_arm_planned_joints", {"arm": "left_arm", "joint_positions": [0.0] * 6 + [-1.502]}, "lower limit"),
        ("robot.move_arm_planned_joints", {"arm": "left_arm", "joint_positions": [0.0] * 6 + [float("inf")]}, "finite"),
        ("robot.move_arm_planned_joints", {"arm": "left_arm", "joint_positions": [0.0] * 7, "tolerance_rad": 0.0}, "tolerance_rad"),
        ("robot.check_line", {"arm": "left_arm", "waypoints": [[0.3, 0.2, 0.4]], "start_joint_positions": [0.0] * 6}, "start_joint_positions"),
        ("robot.check_line", {"arm": "left_arm", "waypoints": [{"position": [0.3, 0.2, 0.4], "orientation": [0, 1, 0, 0]}], "start_joint_positions": [0.0] * 6 + [float("nan")]}, "finite"),
        ("robot.check_line", {"arm": "left_arm", "waypoints": [[0.3, 0.2, 0.4]], "start_joint_positions": [0.0] * 7}, "orientation"),
        ("brain.grab_item", {"item_id": "i1", "robot": "beta"}, "robot"),
        ("brain.grab_item", {"item_id": "i1", "gripper_name": "tentacle"}, "gripper"),
        ("brain.grab_item", {"item_id": "i1", "target": {"position": [0.1, 0.2]}}, "target.position"),
        ("brain.scan_items", {"timeout_s": "soon"}, "timeout_s"),
    ],
)
async def test_invalid_arguments_are_refused_before_sending(tmp_path, op: str, args: dict, needle: str) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, args)
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected")
    assert needle in raised.value.message
    assert not [call for call in port.calls if call[0] in ("limb_motion", "postures", "item_manipulation", "item_perception")]
    assert gateway.metrics()["robot_actions"] == 0


async def test_quaternion_is_normalized(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    result = await gateway.execute("robot.move_arm", {"arm": "right_arm", "position": [0.3, -0.2, 0.4], "orientation": [0, 2, 0, 0]})
    assert result["ended_on_contact"] is False
    request = sent(port, "limb_motion", "move_arm")[-1]
    assert "robot" not in request and request["arm_name"] == "right_arm"
    assert request["target"]["orientation"] == [0.0, 1.0, 0.0, 0.0]
    assert request["settle_position_tolerance_m"] == 0.02 and request["contact_gap_m"] == 0.0


async def test_move_arm_planned_plans_then_executes(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    result = await gateway.move_arm_planned("right_arm", [0.3, -0.2, 0.4], [0, 1, 0, 0], free_axis="z")
    plan = sent(port, "motion_planning", "plan_joint_path")[-1]
    assert plan["goal_position_constraints"][0]["link_name"] == "right_arm_tcp"
    assert plan["goal_orientation_constraints"][0]["free_axis"] == "z"
    assert plan["planner"] == "rrt_connect" and plan["goal_joint_constraints"] == [] and plan["path_orientation_constraints"] == []
    run = sent(port, "limb_motion", "execute_joint_path")[-1]
    assert run["arms"][0]["waypoints"] == [{"joint_positions": [0.1] * 7}]
    assert run["arms"][0]["expected_start_joint_positions"] == [0.0] * 7
    assert run["arms"][0]["settle_tolerances_rad"] == [0.05] * 7
    assert result["waypoints"] == 1 and result["final_pose"]["position"] == [0.4, -0.28, 0.56]
    assert gateway.metrics()["robot_actions"] == 1


async def test_move_arm_planned_joints_plans_then_executes(tmp_path) -> None:
    port, world = fake_robot()
    world.move_goal = lambda: Goal(result={"arms": [{"arm_name": "right_arm", "final_joint_positions": [0.1] * 7, "ended_on_contact": False}]})
    gateway, events = make_gateway(tmp_path, port)
    target = [0.1, 0.2, -0.3, 0.4, 0.0, 1.5005, -1.5]  # 1.5005 lies within the 0.001 slack past the limit
    result = await gateway.execute("robot.move_arm_planned_joints", {"arm": "right_arm", "joint_positions": target, "tolerance_rad": 0.02, "planning_time_s": 2.0})
    plan = sent(port, "motion_planning", "plan_joint_path")[-1]
    assert plan["arms"] == [{"arm_name": "right_arm", "start_joint_positions": []}]
    assert plan["goal_joint_constraints"] == [
        {"joint_name": f"right_arm_j{index}", "joint_position": value, "tolerance_above": 0.02, "tolerance_below": 0.02} for index, value in enumerate(target)
    ]
    assert plan["goal_position_constraints"] == [] and plan["goal_orientation_constraints"] == [] and plan["path_orientation_constraints"] == []
    assert plan["allowed_planning_time_s"] == 2.0 and plan["planner"] == "rrt_connect" and plan["refiner"] == "none"
    run = sent(port, "limb_motion", "execute_joint_path")[-1]
    assert run["arms"][0]["arm_name"] == "right_arm" and run["arms"][0]["waypoints"] == [{"joint_positions": [0.1] * 7}]
    assert run["arms"][0]["expected_start_joint_positions"] == [0.0] * 7 and run["arms"][0]["settle_tolerances_rad"] == [0.05] * 7
    assert run["duration_s"] == 0.0 and run["contact_gap_m"] == 0.0
    assert result["final_joint_positions"] == [0.1] * 7 and result["final_pose"]["position"] == [0.4, -0.28, 0.56]
    assert result["planned_joint_positions"] == [0.1] * 7 and result["waypoints"] == 1 and result["ended_on_contact"] is False
    assert gateway.metrics()["robot_actions"] == 1
    op = [event for event in events.recent("op") if event["op"] == "robot.move_arm_planned_joints"][-1]
    assert op["outcome"] == "ok" and op["limb_state_start_ts"] and op["limb_state_end_ts"]


async def test_move_arm_planned_joints_outside_a_limit_moves_nothing(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "rejected", "robot.move_arm_planned_joints")
    assert "joint_positions[1]" in raised.value.message and "upper limit" in raised.value.message
    assert sent(port, "motion_planning", "plan_joint_path") == [] and sent(port, "limb_motion", "execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 0


@pytest.mark.parametrize("kind", ["no_path", "start_in_collision"])
async def test_move_arm_planned_joints_planning_failure_is_failed(tmp_path, kind: str) -> None:
    port, _ = fake_robot()
    port.members[("motion_planning", "plan_joint_path")] = fail("failed", kind, f"{kind} here")
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (FAILED, kind, "robot.move_arm_planned_joints")
    assert raised.value.message == f"planning: {kind} here"
    assert sent(port, "limb_motion", "execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 1 and not gateway.motion_locked


async def test_move_arm_planned_joints_is_governed_like_a_motion(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port, max_robot_actions=1)
    await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "budget")
    gateway.limits.max_robot_actions = None
    gateway.cancel("stop")
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    assert raised.value.failure_kind == "stopping"
    gateway.resume()
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    assert raised.value.failure_kind == "motion_locked"
    assert len(sent(port, "motion_planning", "plan_joint_path")) == 1


async def test_move_arm_planned_joints_cancel_while_executing(tmp_path) -> None:
    port, world = fake_robot()
    world.move_goal = lambda: Goal(never_ends=True)
    gateway, _ = make_gateway(tmp_path, port)
    await gateway.info()

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        gateway.cancel("user stop")

    canceller = asyncio.create_task(cancel_soon())
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("right_arm", [0.0] * 7)
    await canceller
    assert raised.value.outcome == CANCELLED and raised.value.operation == "robot.move_arm_planned_joints"
    assert port.cancels == 1 and gateway.motion_locked


async def test_brain_success_false_is_a_failure(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.execute("brain.grab_item", {"item_id": "i1"})
    assert raised.value.outcome == FAILED and "closed on nothing" in raised.value.message
    request = sent(port, "item_manipulation", "grab_item")[-1]
    assert request == {"gripper_name": "", "item_id": "i1", "max_effort": 0.0, "target": {"position": [0.0, 0.0, 0.0]}}
    assert await gateway.execute("brain.scan_items", {}) == {"item_ids": ["i1"], "labels": ["apple"]}


# --- Budgets, stop, motion lock -------------------------------------------------------


async def test_action_budget_blocks(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port, max_robot_actions=1)
    await gateway.move_gripper("left_gripper", 1.0)
    with pytest.raises(RobotError) as raised:
        await gateway.move_gripper("left_gripper", 0.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "budget")
    assert len(sent(port, "limb_motion", "move_gripper")) == 1
    await gateway.state()  # reads are not robot actions


async def test_cancel_cancels_inflight_and_blocks_new_operations(tmp_path) -> None:
    port, world = fake_robot()
    world.move_goal = lambda: Goal(never_ends=True)
    gateway, events = make_gateway(tmp_path, port)
    await gateway.info()

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        # From another thread, as a service would.
        thread = threading.Thread(target=gateway.cancel, args=("user stop",))
        thread.start()
        thread.join()

    canceller = asyncio.create_task(cancel_soon())
    with pytest.raises(RobotError) as raised:
        await gateway.move_to_ready(3.0)
    await canceller
    assert raised.value.outcome == CANCELLED
    assert port.cancels == 1
    with pytest.raises(RobotError) as raised:
        await gateway.state()
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "stopping")
    assert (await gateway.stop_robot("user stop"))["stopped"] == ["left_arm"]
    assert gateway.motion_locked
    gateway.resume()
    with pytest.raises(RobotError) as raised:
        await gateway.move_to_ready(3.0)
    assert raised.value.failure_kind == "motion_locked"
    await gateway.reconcile()
    assert not gateway.motion_locked
    world.move_goal = lambda: Goal(result={"frame": "base_link"})
    await gateway.move_to_ready(3.0)
    kinds = [event["kind"] for event in events.recent()]
    assert "gateway_cancel" in kinds and "reconciled" in kinds


async def test_lost_motion_locks_until_reconciled(tmp_path) -> None:
    port, world = fake_robot()
    world.move_goal = lambda: Goal(never_ends=True)
    gateway, _ = make_gateway(tmp_path, port)
    await gateway.info()
    world.move_goal = lambda: Goal(lost=True)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm("left_arm", [0.3, 0.2, 0.5])
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "goal_lost")
    assert gateway.motion_locked
    with pytest.raises(RobotError) as raised:
        await gateway.move_gripper("left_gripper", 1.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "motion_locked")
    await gateway.state()  # reads still work
    world.jitter = 0.01  # the arm still moves: reconciliation fails
    with pytest.raises(RobotError) as raised:
        gateway.limits.reconcile_attempts = 3
        await gateway.reconcile()
    assert raised.value.failure_kind == "not_still" and gateway.motion_locked
    world.jitter = 0.0
    state = await gateway.reconcile()
    assert not gateway.motion_locked and "right_arm" in state["arms"]
    assert (await gateway.move_gripper("left_gripper", 1.0))["final_opening"] == 1.0


async def test_events_and_metrics(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, port)
    seen: list[dict] = []
    events.subscribe(seen.append)
    await gateway.move_gripper("right_gripper", 0.5)
    with pytest.raises(RobotError):
        await gateway.move_gripper("right_gripper", 2.0)
    metrics = gateway.metrics()
    assert metrics["operations"]["robot.move_gripper"] == 2
    assert metrics["failures"] == {"refused/rejected": 1}
    assert metrics["robot_actions"] == 1 and metrics["robot_time_s"] >= 0
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    ops = [line for line in lines if line["kind"] == "op" and line["op"] == "robot.move_gripper"]
    assert ops[0]["outcome"] == "ok" and ops[0]["limb_state_start_ts"] and ops[0]["limb_state_end_ts"]
    assert ops[0]["task_id"] == "t1" and "elapsed_s" in ops[0] and "ts" in ops[0] and "t_rel_s" in ops[0]
    assert ops[1]["outcome"] == "refused" and ops[1]["failure_kind"] == "rejected"
    assert any(event["kind"] == "op_start" for event in seen)


async def test_refusal_is_surfaced_not_retried(tmp_path) -> None:
    port, world = fake_robot()
    port.members[("postures", "move_to_ready")] = fail("refused", "leased", "leased by s9")
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.move_to_ready(2.0)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "leased", "robot.move_to_ready")
    assert len(sent(port, "postures", "move_to_ready")) == 1
    assert not gateway.motion_locked


# --- Dry-run planning ---------------------------------------------------------------


async def test_plan_arm_move_plans_and_never_executes(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port, max_robot_actions=0)
    result = await gateway.execute("robot.plan_arm_move", {"arm": "right_arm", "position": [0.3, -0.2, 0.45], "orientation": [0, 1, 0, 0], "free_axis": "z"})
    assert result["reachable"] is True and result["waypoints"] == 1 and result["start_in_collision"] is False
    assert result["final_pose"]["position"] == [0.3, -0.2, 0.4]
    plan = sent(port, "motion_planning", "plan_joint_path")[-1]
    assert plan["goal_orientation_constraints"][0]["free_axis"] == "z" and plan["allowed_planning_time_s"] == 1.0
    assert sent(port, "limb_motion", "execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 0  # not a robot action, allowed with a spent budget


@pytest.mark.parametrize("kind", ["unreachable", "no_path", "start_in_collision"])
async def test_plan_arm_move_failure_is_an_answer(tmp_path, kind: str) -> None:
    port, _ = fake_robot()
    port.members[("motion_planning", "plan_joint_path")] = fail("failed", kind, f"{kind} here")
    gateway, _ = make_gateway(tmp_path, port)
    result = await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert result["reachable"] is False and result["failure_kind"] == kind and result["message"] == f"{kind} here"
    assert result["start_in_collision"] is (kind == "start_in_collision")
    assert sent(port, "motion_planning", "plan_joint_path")[-1]["goal_orientation_constraints"] == []


async def test_plan_arm_move_refusal_raises(tmp_path) -> None:
    port, _ = fake_robot()
    port.members[("motion_planning", "plan_joint_path")] = fail("refused", "precondition_failed", "no depth frame yet")
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "precondition_failed", "robot.plan_arm_move")


async def test_check_line_fills_orientation_and_reports_fraction(tmp_path) -> None:
    port, _ = fake_robot()
    answers = iter([0.42, 1.0])
    port.members[("motion_planning", "plan_cartesian_path")] = lambda args: answer(
        {"frame": "base_link", "start_joint_positions": [0.0] * 7, "waypoints": [{"joint_positions": [0.0] * 7, "position": [0.4, -0.28, 0.5], "orientation": [0, 0, 0, 1]}], "fraction": next(answers)}
    )(args)
    gateway, _ = make_gateway(tmp_path, port)
    partial = await gateway.execute("robot.check_line", {"arm": "right_arm", "waypoints": [[0.4, -0.28, 0.4]]})
    assert partial["reachable"] is False and partial["fraction"] == pytest.approx(0.42) and partial["failure_kind"] == "partial"
    request = sent(port, "motion_planning", "plan_cartesian_path")[-1]
    assert request["link_name"] == "right_arm_tcp" and request["avoid_collisions"] is True and request["start_joint_positions"] == []
    assert request["waypoints"] == [{"position": [0.4, -0.28, 0.4], "orientation": [0, 0, 0, 1]}]  # the grasp point's orientation now
    full = await gateway.check_line("right_arm", [{"position": [0.4, -0.28, 0.4], "orientation": [0, 2, 0, 0]}], avoid_collisions=False)
    assert full["reachable"] is True and full["final_pose"]["position"] == [0.4, -0.28, 0.5]
    request = sent(port, "motion_planning", "plan_cartesian_path")[-1]
    assert request["waypoints"][0]["orientation"] == [0.0, 1.0, 0.0, 0.0] and request["avoid_collisions"] is False


async def test_check_joint_path(tmp_path) -> None:
    port, _ = fake_robot()
    port.members[("motion_planning", "check_joint_path")] = answer({"clear": False, "clear_waypoints": 1, "reason": "link6 0.01 m from the map"})
    gateway, _ = make_gateway(tmp_path, port)
    result = await gateway.check_joint_path("left_arm", [[0.0] * 7, [0.1] * 7])
    assert result == {"clear": False, "clear_waypoints": 1, "reason": "link6 0.01 m from the map"}
    request = sent(port, "motion_planning", "check_joint_path")[-1]
    assert request["arms"][0]["waypoints"][1] == {"joint_positions": [0.1] * 7} and request["arms"][0]["start_joint_positions"] == []
    with pytest.raises(RobotError) as raised:
        await gateway.check_joint_path("left_arm", [[0.0] * 6])
    assert raised.value.failure_kind == "rejected"


async def test_check_line_from_start_joints(tmp_path) -> None:
    port, _ = fake_robot()
    port.members[("motion_planning", "plan_cartesian_path")] = answer(
        {"frame": "base_link", "start_joint_positions": [0.2] * 7, "waypoints": [{"joint_positions": [0.2] * 7, "position": [0.3, -0.2, 0.35], "orientation": [0, 1, 0, 0]}], "fraction": 1.0}
    )
    gateway, _ = make_gateway(tmp_path, port, max_robot_actions=0)
    start = np.array([0.2, -0.1, 0.0, 1.2, 0.0, 0.3, -0.4])
    down = {"position": [0.3, -0.2, 0.35], "orientation": [0, 1, 0, 0]}
    result = await gateway.execute("robot.check_line", {"arm": "right_arm", "waypoints": [down], "start_joint_positions": start})
    assert result["reachable"] is True and result["final_pose"]["position"] == [0.3, -0.2, 0.35]
    request = sent(port, "motion_planning", "plan_cartesian_path")[-1]
    assert request["start_joint_positions"] == start.tolist() and request["waypoints"] == [{"position": [0.3, -0.2, 0.35], "orientation": [0.0, 1.0, 0.0, 0.0]}]
    reads = len(port.reads)
    await gateway.check_line("right_arm", [down], start_joint_positions=None)
    assert sent(port, "motion_planning", "plan_cartesian_path")[-1]["start_joint_positions"] == []
    assert len(port.reads) == reads  # every orientation given: no limb state read
    assert gateway.metrics()["robot_actions"] == 0 and sent(port, "limb_motion", "execute_joint_path") == []


async def test_dry_runs_are_blocked_while_stopping(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    await gateway.info()
    gateway.cancel("stop")
    with pytest.raises(RobotError) as raised:
        await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert raised.value.failure_kind == "stopping"


# --- The cell API against the gateway ------------------------------------------------


async def test_cell_api_calls_fit_the_gateway(tmp_path) -> None:
    """Every brainlib.api call a cell makes binds to the gateway operation it names."""
    from brainlib import api

    port, _ = fake_robot()
    port.members[("motion_planning", "plan_cartesian_path")] = answer({"frame": "base_link", "waypoints": [], "fraction": 1.0})
    port.members[("motion_planning", "check_joint_path")] = answer({"clear": True, "clear_waypoints": 1, "reason": ""})
    port.members[("motion_planning", "apply_attached_collision_object")] = answer({})
    port.formats[("motion_planning", "apply_attached_collision_object")] = ATTACH_FORMAT
    gateway, _ = make_gateway(tmp_path, port)
    loop = asyncio.get_running_loop()

    class Bridge:
        def call(self, op: str, args: dict):
            return asyncio.run_coroutine_threadsafe(gateway.execute(op, args), loop).result(timeout=10)

    def cell() -> list:
        api.set_transport(Bridge())
        try:
            return [
                api.robot.info()["robot"],
                api.robot.state()["timestamp"],
                api.robot.capture("chest").capture_index,
                api.robot.capture("wrist_left", after=stamp(1)).capture_index,
                api.robot.lookup_transform("base_link", "chest_optical_frame").shape,
                api.robot.check_arm_move("right_arm", [0.4, -0.2, 0.5])["reachable"],
                api.robot.plan_arm_move("right_arm", [0.4, -0.2, 0.5], [0, 1, 0, 0], free_axis="z")["reachable"],
                api.robot.check_line("right_arm", [[0.4, -0.2, 0.45], {"position": [0.4, -0.2, 0.4], "orientation": [0, 1, 0, 0]}])["reachable"],
                api.robot.check_joint_path("right_arm", [np.zeros(7)])["clear"],
                api.robot.check_line("right_arm", [{"position": [0.4, -0.2, 0.4], "orientation": [0, 1, 0, 0]}], start_joint_positions=np.full(7, 0.2))["reachable"],
                api.robot.move_arm_planned_joints("right_arm", np.full(7, 0.3), tolerance_rad=0.02, planning_time_s=2, duration_s=1)["waypoints"],
                api.robot.move_arm("right_arm", [0.4, -0.2, 0.5], duration_s=1)["ended_on_contact"],
                api.robot.move_arm_planned("right_arm", [0.4, -0.2, 0.5], [0, 1, 0, 0], free_axis="z")["waypoints"],
                api.robot.move_arm_joints("right_arm", np.zeros(7), duration_s=1)["ended_on_contact"],
                api.robot.move_gripper("right_gripper", 0.5)["final_opening"],
                api.robot.move_to_ready(duration_s=1)["frame"],
                api.robot.move_to_home(duration_s=1)["frame"],
                api.robot.stop("cell stop")["stopped"],
                api.robot.planner.apply_attached_collision_object("test/box", "right_arm_tcp", operation="detach"),
                api.brain.scan_items()["labels"],
            ]
        finally:
            api.set_transport(None)

    values = await asyncio.to_thread(cell)
    assert values[0] == "alpha" and values[2] == 10 and values[4] == (4, 4)
    assert values[5] is True and values[6] is True and values[7] is True and values[8] is True
    assert values[-1] == ["apple"]
    assert values[9] is True and values[10] == 1
    request = sent(port, "motion_planning", "apply_attached_collision_object")[-1]
    assert request == {"object_id": "test/box", "link_name": "right_arm_tcp", "touch_links": [], "operation": "detach"}
    line = sent(port, "motion_planning", "plan_cartesian_path")[-1]
    assert line["start_joint_positions"] == [0.2] * 7
    plan = next(call for call in sent(port, "motion_planning", "plan_joint_path") if call["goal_joint_constraints"])
    assert [item["joint_position"] for item in plan["goal_joint_constraints"]] == [0.3] * 7
    assert {item["tolerance_above"] for item in plan["goal_joint_constraints"]} == {0.02} and plan["allowed_planning_time_s"] == 2.0


# --- The brain backend and the end of a task -----------------------------------------


async def test_a_robot_without_the_brain_contracts_refuses_brain_operations(tmp_path) -> None:
    port, _ = fake_robot()
    del port.instances["item_perception"], port.instances["item_manipulation"]
    gateway, _ = make_gateway(tmp_path, port)
    assert gateway.brain_backend_absent() == "robot alpha implements neither item_perception nor item_manipulation"
    with pytest.raises(RobotError) as raised:
        await gateway.execute("brain.scan_items", {})
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "unavailable")
    assert "robot alpha implements no item_perception" in raised.value.message
    assert sent(port, "item_perception", "scan_items") == []


async def test_stop_robot_stops_each_instance_that_implements_robot_stop(tmp_path) -> None:
    port, _ = fake_robot()
    port.instances["robot_stop"] = ["backbone_inst", "base_inst"]
    gateway, _ = make_gateway(tmp_path, port)
    assert (await gateway.stop_robot("end"))["stopped"] == ["left_arm", "left_arm"]
    assert [instance for contract, _, _, instance in port.calls if contract == "robot_stop"] == ["backbone_inst", "base_inst"]
    del port.instances["robot_stop"]
    with pytest.raises(RobotError) as raised:
        await gateway.stop_robot("end")
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "not_offered")


async def test_stop_robot_stops_every_instance_when_one_fails(tmp_path) -> None:
    port, _ = fake_robot()
    port.instances["robot_stop"] = ["backbone_inst", "base_inst", "torso_inst"]
    answers = iter([fail(UNAVAILABLE, "no_answer", "backbone_inst did not answer"), answer({"stopped": ["left_arm"]}), fail(FAILED, "attempt_failed", "torso_inst broke")])
    port.members[("robot_stop", "stop")] = lambda request: next(answers)(request)
    gateway, _ = make_gateway(tmp_path, port)
    with pytest.raises(RobotError) as raised:
        await gateway.stop_robot("end")
    assert [instance for contract, _, _, instance in port.calls if contract == "robot_stop"] == ["backbone_inst", "base_inst", "torso_inst"]
    assert (raised.value.operation, raised.value.outcome, raised.value.failure_kind) == ("robot.stop", UNAVAILABLE, "no_answer")
    assert raised.value.message == "backbone_inst: backbone_inst did not answer; torso_inst: torso_inst broke"


async def test_close_closes_the_port(tmp_path) -> None:
    port, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, port)
    await gateway.close()
    assert port.closed
