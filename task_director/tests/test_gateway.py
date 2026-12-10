"""Offline tests of RobotGateway against a fake robot_control endpoint."""

from __future__ import annotations

import json
import math
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from brainlib.errors import BLOCKED, CANCELLED, FAILED, REFUSED, UNAVAILABLE, RobotError
from brainlib.frame import Frame
from task_director.events import EventLog
from task_director.gateway import GatewayLimits, RobotGateway, decode_depth, time_ns, transform_matrix
from task_director.mcp import McpClient

from test_mcp import ENDPOINT, FakeEndpoint, Task, direct

COLOR_W, COLOR_H = 64, 36
DEPTH_W, DEPTH_H = 32, 18
ARMS = ["left_arm", "right_arm"]


def stamp(index: int) -> str:
    return f"1970-01-01T00:00:{index:02d}.{index:09d}Z"


def jpeg(color: tuple[int, int, int]) -> bytes:
    picture = np.zeros((COLOR_H, COLOR_W, 3), dtype=np.uint8)
    picture[:, :] = color[::-1]  # BGR for OpenCV
    ok, data = cv2.imencode(".jpg", picture)
    assert ok
    return data.tobytes()


def depth_png(millimetres: int) -> bytes:
    samples = np.full((DEPTH_H, DEPTH_W), millimetres, dtype=np.uint16)
    samples[0, :] = 0
    ok, data = cv2.imencode(".png", samples)
    assert ok
    return data.tobytes()


def intrinsics(width: int, height: int) -> dict:
    return {"width": width, "height": height, "fx": width, "fy": width, "cx": width / 2 - 0.5, "cy": height / 2 - 0.5, "distortion_model": "none", "distortion": []}


def fake_robot() -> tuple[FakeEndpoint, SimpleNamespace]:
    fake = FakeEndpoint()
    world = SimpleNamespace(
        joints=[0.0] * 14,
        jitter=0.0,
        limb_reads=0,
        color_indices=[10],
        depth_indices=[10],
        wrist_indices=[20],
        lookups=[],
        move_task=lambda: Task(polls=2, result={"final_pose": {"position": [0.3, 0.0, 0.5]}, "ended_on_contact": False, "action_time": 1.0}),
    )
    resources = [
        "alpha/robot.limb_state",
        "alpha/robot.collision_status",
        "alpha/chest/depth_camera.latest_frame",
        "alpha/chest/depth_camera.latest_depth_samples",
        "alpha/wrist_left/camera.latest_frame",
    ]
    fake.tools["robot.list"] = direct(
        {
            "robots": [
                {
                    "robot": "alpha",
                    "resources": resources,
                    "members": {"camera": ["wrist_left"], "depth_camera": ["chest"]},
                    "identity": {"robot": "alpha", "model": "openarm_v2"},
                    "limbs": {"arm_names": ARMS, "joints_per_arm": [7, 7], "gripper_names": ["left_gripper", "right_gripper"]},
                }
            ]
        }
    )
    fake.tools["robot.describe_sensors"] = direct(
        {
            "robot_frame": "base_link",
            "sensor_names": ["wrist_left", "chest"],
            "sensor_kinds": ["rgb_camera", "rgbd_camera"],
            "sensor_frames": ["wrist_left_optical_frame", "chest_optical_frame"],
            "carried_by": ["left_arm", ""],
        }
    )
    fake.tools["planner.describe_arms"] = direct(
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
    fake.tools["robot.get_guide"] = direct({"park_arm_names": ARMS, "park_joints_per_arm": [7, 7], "park_joint_positions": list(range(14))})

    def color_intrinsics(args: dict) -> dict:
        size = (COLOR_W, COLOR_H)
        return direct(intrinsics(*size))(args)

    fake.tools["camera_geometry.color_intrinsics"] = color_intrinsics
    fake.tools["camera_geometry.depth_intrinsics"] = direct(intrinsics(DEPTH_W, DEPTH_H))
    fake.tools["depth_camera.depth_info"] = direct({"depth_unit": 0.001})

    def lookup(args: dict) -> dict:
        world.lookups.append(args)
        return direct({"frame": args["target_frame"], "child_frame": args["source_frame"], "position": [0.1, 0.0, 0.8], "orientation": [1.0, 0.0, 0.0, 0.0]})(args)

    fake.tools["robot.lookup_transform"] = lookup
    for name in ("robot.move_arm", "robot.move_arm_joints", "robot.move_to_ready", "robot.move_to_home", "robot.execute_joint_path"):
        fake.tools[name] = lambda _args: world.move_task()
    fake.tools["robot.move_gripper"] = lambda args: Task(polls=1, result={"final_opening": args["opening"], "settled": True})
    fake.tools["robot.stop"] = direct({"stopped": ["left_arm"]})
    fake.tools["robot.check_arm_move"] = direct({"reachable": True, "reason": "", "duration_s": 1.5})
    fake.tools["planner.plan_joint_path"] = lambda args: Task(
        polls=1,
        result={
            "frame": "base_link",
            "arms": [
                {
                    "arm_name": args["arms"][0]["arm_name"],
                    "start_joint_positions": [0.0] * 7,
                    "waypoints": [{"joint_positions": [0.1] * 7, "position": [0.3, -0.2, 0.4], "orientation": [0, 1, 0, 0]}],
                }
            ],
        },
    )
    grab = lambda _args: Task(polls=1, result={"success": False, "message": "the grasp closed on nothing", "gripper_name": "left_gripper"})
    grab.schema = {  # type: ignore[attr-defined]
        "type": "object",
        "properties": {
            "gripper_name": {"type": "string"},
            "item_id": {"type": "string"},
            "target": {
                "type": "object",
                "properties": {"position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}, "orientation": {"type": "array", "items": {"type": "number"}}},
                "required": ["position"],
                "additionalProperties": False,
            },
            "max_effort": {"type": "number"},
            "robot": {"type": "string"},
        },
        "required": ["gripper_name", "item_id", "target", "max_effort", "robot"],
        "additionalProperties": False,
    }
    fake.tools["brain.grab_item"] = grab
    scan = direct({"item_ids": ["i1"], "labels": ["apple"]})
    scan.schema = {"type": "object", "properties": {"timeout_s": {"type": "number"}, "robot": {"type": "string"}}, "required": ["timeout_s", "robot"], "additionalProperties": False}  # type: ignore[attr-defined]
    fake.tools["brain.scan_items"] = scan

    def limb_state() -> tuple[dict, None]:
        world.limb_reads += 1
        joints = [value + world.jitter * (world.limb_reads % 2) for value in world.joints]
        return (
            {
                "frame": "base_link",
                "timestamp": stamp(world.limb_reads % 60),
                "arm_names": ARMS,
                "joints_per_arm": [7, 7],
                "joint_positions": joints,
                "grasp_points": [{"position": [0.4, 0.28, 0.56], "orientation": [0, 0, 0, 1]}, {"position": [0.4, -0.28, 0.56], "orientation": [0, 0, 0, 1]}],
                "gripper_names": ["left_gripper", "right_gripper"],
                "gripper_openings": [0.0, 1.0],
            },
            None,
        )

    def next_index(indices: list[int]) -> int:
        return indices.pop(0) if len(indices) > 1 else indices[0]

    def color() -> tuple[dict, bytes]:
        index = next_index(world.color_indices)
        return ({"header": {"frame": "chest_optical_frame", "timestamp": stamp(index), "capture_index": index}, "encoding": "mjpeg"}, jpeg((200, 30, 30)))

    def depth() -> tuple[dict, bytes]:
        index = next_index(world.depth_indices)
        return ({"header": {"frame": "chest_optical_frame", "timestamp": stamp(index), "capture_index": index}, "encoding": "png"}, depth_png(650))

    def wrist() -> tuple[dict, bytes]:
        index = next_index(world.wrist_indices)
        return ({"header": {"frame": "wrist_left_optical_frame", "timestamp": stamp(index), "capture_index": index}, "encoding": "mjpeg"}, jpeg((30, 200, 30)))

    fake.resources["alpha/robot.limb_state"] = limb_state
    fake.resources["alpha/robot.collision_status"] = lambda: ({"distance": 0.12, "stopped": False}, None)
    fake.resources["alpha/chest/depth_camera.latest_frame"] = color
    fake.resources["alpha/chest/depth_camera.latest_depth_samples"] = depth
    fake.resources["alpha/wrist_left/camera.latest_frame"] = wrist
    return fake, world


def make_gateway(tmp_path, fake: FakeEndpoint, **limits) -> tuple[RobotGateway, EventLog]:
    client = McpClient(ENDPOINT, timeout_s=5.0, transport=fake.transport(), max_poll_interval_s=0.01, min_poll_interval_s=0.001, poll_retries=1)
    events = EventLog(tmp_path / "events.jsonl", task_id="t1")
    limits.setdefault("reconcile_interval_s", 0.01)
    return RobotGateway(client, "alpha", events, GatewayLimits(**limits)), events


def mutating_calls(fake: FakeEndpoint, name: str) -> list[dict]:
    return [request for request in fake.methods("tools/call") if request["params"]["name"] == name]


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


def test_depth_decode_zero_is_nan_and_unit_applies() -> None:
    depth = decode_depth(depth_png(650), 0.001)
    assert depth.dtype == np.float32 and depth.shape == (DEPTH_H, DEPTH_W)
    assert np.isnan(depth[0]).all()
    assert np.allclose(depth[1:], 0.65)


# --- Info and state ------------------------------------------------------------------


async def test_info_describes_the_robot(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    info = await gateway.info()
    assert info["robot"] == "alpha" and info["model"] == "openarm_v2" and info["robot_frame"] == "base_link"
    assert [arm["name"] for arm in info["arms"]] == ARMS
    assert info["arms"][0]["grasp_link"] == "left_arm_tcp" and info["arms"][0]["joints"] == 7
    cameras = {camera["name"]: camera for camera in info["cameras"]}
    assert cameras["chest"]["kind"] == "rgbd" and cameras["chest"]["depth_intrinsics"]["width"] == DEPTH_W
    assert cameras["wrist_left"]["kind"] == "rgb" and cameras["wrist_left"]["depth_intrinsics"] is None
    assert cameras["wrist_left"]["carried_by"] == "left_arm"
    assert info["park_pose"]["right_arm"] == list(range(7, 14))
    calls = len(fake.methods("tools/call"))
    await gateway.info()
    assert len(fake.methods("tools/call")) == calls  # cached


async def test_state_reads_limbs_and_collision(tmp_path) -> None:
    fake, world = fake_robot()
    world.joints = [float(index) / 10 for index in range(14)]
    gateway, _ = make_gateway(tmp_path, fake)
    state = await gateway.state()
    assert state["arms"]["right_arm"]["joints"] == pytest.approx([index / 10 for index in range(7, 14)])
    assert state["arms"]["left_arm"]["position"] == [0.4, 0.28, 0.56]
    assert state["grippers"] == {"left_gripper": 0.0, "right_gripper": 1.0}
    assert state["collision"]["distance"] == 0.12


# --- Capture -------------------------------------------------------------------------


async def test_capture_rgbd_synchronized(tmp_path) -> None:
    fake, world = fake_robot()
    gateway, events = make_gateway(tmp_path, fake)
    frame = await gateway.capture("chest")
    assert isinstance(frame, Frame)
    assert frame.rgb.shape == (COLOR_H, COLOR_W, 3) and frame.rgb.dtype == np.uint8
    assert frame.rgb[10, 10, 0] > 150 and frame.rgb[10, 10, 2] < 80  # RGB order
    assert frame.depth is not None and frame.depth.dtype == np.float32
    assert np.isnan(frame.depth[0]).all() and np.nanmedian(frame.depth) == pytest.approx(0.65)
    assert frame.capture_index == 10 and frame.timestamp == stamp(10)
    assert frame.depth_intrinsics is not None and frame.depth_intrinsics.width == DEPTH_W
    assert np.allclose(frame.T_base_camera[:3, 3], [0.1, 0.0, 0.8])
    lookup = world.lookups[-1]
    assert lookup["source_timestamp"] == stamp(10) and lookup["target_frame"] == "base_link"
    assert lookup["source_frame"] == "chest_optical_frame" and lookup["robot"] == "alpha"
    event = events.recent("op")[-1]
    assert event["op"] == "robot.capture" and event["result"]["depth_valid_fraction"] == pytest.approx(17 / 18, abs=1e-3)
    assert "ndarray" not in json.dumps(event)  # the record holds no image arrays


async def test_capture_rereads_the_lower_index_until_equal(tmp_path) -> None:
    fake, world = fake_robot()
    world.color_indices = [10, 11, 12]
    world.depth_indices = [12]
    gateway, _ = make_gateway(tmp_path, fake)
    frame = await gateway.capture("chest")
    assert frame.capture_index == 12
    color_reads = [r for r in fake.methods("resources/read") if r["params"]["uri"].endswith("latest_frame")]
    assert len(color_reads) == 3


async def test_capture_fails_when_streams_never_meet(tmp_path) -> None:
    fake, world = fake_robot()
    world.color_indices = [10]
    world.depth_indices = [11]
    gateway, _ = make_gateway(tmp_path, fake, capture_sync_attempts=3)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("chest")
    assert (raised.value.outcome, raised.value.failure_kind) == (FAILED, "unsynchronized")


async def test_capture_after_waits_for_a_newer_frame(tmp_path) -> None:
    fake, world = fake_robot()
    world.wrist_indices = [5, 6, 9]
    gateway, _ = make_gateway(tmp_path, fake)
    frame = await gateway.capture("wrist_left", after=stamp(7))
    assert frame.capture_index == 9 and frame.depth is None and frame.carried_by == "left_arm"


async def test_capture_after_gives_up_when_stale(tmp_path) -> None:
    fake, world = fake_robot()
    world.wrist_indices = [5]
    gateway, _ = make_gateway(tmp_path, fake, capture_after_attempts=3)
    with pytest.raises(RobotError) as raised:
        await gateway.capture("wrist_left", after=stamp(7))
    assert raised.value.failure_kind == "stale"


async def test_execute_capture_returns_wire_values(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    wire = await gateway.execute("robot.capture", {"camera": "chest"})
    assert isinstance(wire["rgb"], np.ndarray) and wire["capture_index"] == 10
    assert Frame.from_wire(wire).depth.shape == (DEPTH_H, DEPTH_W)


# --- Allowlist and validation ----------------------------------------------------------


@pytest.mark.parametrize("op", ["robot.drive_base", "simulation.world_apply", "vlm.ask", "robot.recent_calls", "__init__"])
async def test_only_allowlisted_operations_run(tmp_path, op: str) -> None:
    fake, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, {})
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "not_allowed")
    assert fake.requests == []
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
        ("brain.scan_items", {"timeout_s": "soon"}, "timeout_s"),
    ],
)
async def test_invalid_arguments_are_refused_before_sending(tmp_path, op: str, args: dict, needle: str) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.execute(op, args)
    assert (raised.value.outcome, raised.value.failure_kind) == (REFUSED, "rejected")
    assert needle in raised.value.message
    assert not [r for r in fake.methods("tools/call") if r["params"]["name"] == op]
    assert gateway.metrics()["robot_actions"] == 0


async def test_quaternion_is_normalized_and_robot_fixed(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    result = await gateway.execute("robot.move_arm", {"arm": "right_arm", "position": [0.3, -0.2, 0.4], "orientation": [0, 2, 0, 0]})
    assert result["ended_on_contact"] is False
    sent = mutating_calls(fake, "robot.move_arm")[-1]["params"]["arguments"]
    assert sent["robot"] == "alpha" and sent["arm_name"] == "right_arm"
    assert sent["target"]["orientation"] == [0.0, 1.0, 0.0, 0.0]
    assert sent["settle_position_tolerance_m"] == 0.02 and sent["contact_gap_m"] == 0.0


async def test_move_arm_planned_plans_then_executes(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    result = await gateway.move_arm_planned("right_arm", [0.3, -0.2, 0.4], [0, 1, 0, 0], free_axis="z")
    plan = mutating_calls(fake, "planner.plan_joint_path")[-1]["params"]["arguments"]
    assert plan["goal_position_constraints"][0]["link_name"] == "right_arm_tcp"
    assert plan["goal_orientation_constraints"][0]["free_axis"] == "z"
    assert plan["planner"] == "rrt_connect" and plan["goal_joint_constraints"] == [] and plan["path_orientation_constraints"] == []
    run = mutating_calls(fake, "robot.execute_joint_path")[-1]["params"]["arguments"]
    assert run["arms"][0]["waypoints"] == [{"joint_positions": [0.1] * 7}]
    assert run["arms"][0]["expected_start_joint_positions"] == [0.0] * 7
    assert run["arms"][0]["settle_tolerances_rad"] == [0.05] * 7
    assert result["waypoints"] == 1 and result["final_pose"]["position"] == [0.4, -0.28, 0.56]
    assert gateway.metrics()["robot_actions"] == 1


async def test_move_arm_planned_joints_plans_then_executes(tmp_path) -> None:
    fake, world = fake_robot()
    world.move_task = lambda: Task(polls=1, result={"arms": [{"arm_name": "right_arm", "final_joint_positions": [0.1] * 7, "ended_on_contact": False}]})
    gateway, events = make_gateway(tmp_path, fake)
    target = [0.1, 0.2, -0.3, 0.4, 0.0, 1.5005, -1.5]  # 1.5005 lies within the 0.001 slack past the limit
    result = await gateway.execute("robot.move_arm_planned_joints", {"arm": "right_arm", "joint_positions": target, "tolerance_rad": 0.02, "planning_time_s": 2.0})
    plan = mutating_calls(fake, "planner.plan_joint_path")[-1]["params"]["arguments"]
    assert plan["arms"] == [{"arm_name": "right_arm", "start_joint_positions": []}]
    assert plan["goal_joint_constraints"] == [
        {"joint_name": f"right_arm_j{index}", "joint_position": value, "tolerance_above": 0.02, "tolerance_below": 0.02} for index, value in enumerate(target)
    ]
    assert plan["goal_position_constraints"] == [] and plan["goal_orientation_constraints"] == [] and plan["path_orientation_constraints"] == []
    assert plan["allowed_planning_time_s"] == 2.0 and plan["planner"] == "rrt_connect" and plan["refiner"] == "none"
    run = mutating_calls(fake, "robot.execute_joint_path")[-1]["params"]["arguments"]
    assert run["arms"][0]["arm_name"] == "right_arm" and run["arms"][0]["waypoints"] == [{"joint_positions": [0.1] * 7}]
    assert run["arms"][0]["expected_start_joint_positions"] == [0.0] * 7 and run["arms"][0]["settle_tolerances_rad"] == [0.05] * 7
    assert run["duration_s"] == 0.0 and run["contact_gap_m"] == 0.0
    assert result["final_joint_positions"] == [0.1] * 7 and result["final_pose"]["position"] == [0.4, -0.28, 0.56]
    assert result["planned_joint_positions"] == [0.1] * 7 and result["waypoints"] == 1 and result["ended_on_contact"] is False
    assert gateway.metrics()["robot_actions"] == 1
    op = [event for event in events.recent("op") if event["op"] == "robot.move_arm_planned_joints"][-1]
    assert op["outcome"] == "ok" and op["limb_state_start_ts"] and op["limb_state_end_ts"]


async def test_move_arm_planned_joints_outside_a_limit_moves_nothing(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "rejected", "robot.move_arm_planned_joints")
    assert "joint_positions[1]" in raised.value.message and "upper limit" in raised.value.message
    assert mutating_calls(fake, "planner.plan_joint_path") == [] and mutating_calls(fake, "robot.execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 0


@pytest.mark.parametrize("kind", ["no_path", "start_in_collision"])
async def test_move_arm_planned_joints_planning_failure_is_failed(tmp_path, kind: str) -> None:
    fake, _ = fake_robot()
    fake.tools["planner.plan_joint_path"] = lambda _args: Task(
        polls=0, status="failed", error={"code": -32603, "message": "x", "data": {"outcome": "failed", "failure_kind": kind, "message": f"{kind} here"}}
    )
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("left_arm", [0.0] * 7)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (FAILED, kind, "robot.move_arm_planned_joints")
    assert raised.value.message == f"planning: {kind} here"
    assert mutating_calls(fake, "robot.execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 1 and not gateway.motion_locked


async def test_move_arm_planned_joints_is_governed_like_a_motion(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake, max_robot_actions=1)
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
    assert len(mutating_calls(fake, "planner.plan_joint_path")) == 1


async def test_move_arm_planned_joints_cancel_while_executing(tmp_path) -> None:
    import asyncio

    fake, world = fake_robot()
    world.move_task = lambda: Task(never_ends=True)
    gateway, _ = make_gateway(tmp_path, fake)
    await gateway.info()

    async def cancel_soon() -> None:
        await asyncio.sleep(0.05)
        gateway.cancel("user stop")

    canceller = asyncio.create_task(cancel_soon())
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm_planned_joints("right_arm", [0.0] * 7)
    await canceller
    assert raised.value.outcome == CANCELLED and raised.value.operation == "robot.move_arm_planned_joints"
    assert len(fake.methods("tasks/cancel")) == 1 and gateway.motion_locked


async def test_brain_success_false_is_a_failure(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.execute("brain.grab_item", {"item_id": "i1"})
    assert raised.value.outcome == FAILED and "closed on nothing" in raised.value.message
    sent = mutating_calls(fake, "brain.grab_item")[-1]["params"]["arguments"]
    assert sent == {"gripper_name": "", "item_id": "i1", "max_effort": 0.0, "target": {"position": [0.0, 0.0, 0.0]}, "robot": "alpha"}
    assert await gateway.execute("brain.scan_items", {}) == {"item_ids": ["i1"], "labels": ["apple"]}


# --- Budgets, stop, motion lock -------------------------------------------------------


async def test_action_budget_blocks(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake, max_robot_actions=1)
    await gateway.move_gripper("left_gripper", 1.0)
    with pytest.raises(RobotError) as raised:
        await gateway.move_gripper("left_gripper", 0.0)
    assert (raised.value.outcome, raised.value.failure_kind) == (BLOCKED, "budget")
    assert len(mutating_calls(fake, "robot.move_gripper")) == 1
    await gateway.state()  # reads are not robot actions


async def test_cancel_cancels_inflight_and_blocks_new_operations(tmp_path) -> None:
    import asyncio

    fake, world = fake_robot()
    world.move_task = lambda: Task(never_ends=True)
    gateway, events = make_gateway(tmp_path, fake)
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
    assert len(fake.methods("tasks/cancel")) == 1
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
    world.move_task = lambda: Task(polls=1, result={"frame": "base_link"})
    await gateway.move_to_ready(3.0)
    kinds = [event["kind"] for event in events.recent()]
    assert "gateway_cancel" in kinds and "reconciled" in kinds


async def test_lost_motion_locks_until_reconciled(tmp_path) -> None:
    fake, world = fake_robot()
    world.move_task = lambda: Task(never_ends=True)
    gateway, _ = make_gateway(tmp_path, fake)
    await gateway.info()
    fake.fail_tasks_get = 1000
    with pytest.raises(RobotError) as raised:
        await gateway.move_arm("left_arm", [0.3, 0.2, 0.5])
    assert (raised.value.outcome, raised.value.failure_kind) == (UNAVAILABLE, "task_lost")
    assert gateway.motion_locked
    fake.fail_tasks_get = 0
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
    fake, _ = fake_robot()
    gateway, events = make_gateway(tmp_path, fake)
    seen: list[dict] = []
    events.subscribe(seen.append)
    await gateway.move_gripper("right_gripper", 0.5)
    with pytest.raises(RobotError):
        await gateway.move_gripper("right_gripper", 2.0)
    metrics = gateway.metrics()
    assert metrics["operations"]["robot.move_gripper"] == 2
    assert metrics["failures"] == {"refused/rejected": 1}
    assert metrics["robot_actions"] == 1 and metrics["robot_time_s"] > 0
    lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    ops = [line for line in lines if line["kind"] == "op" and line["op"] == "robot.move_gripper"]
    assert ops[0]["outcome"] == "ok" and ops[0]["limb_state_start_ts"] and ops[0]["limb_state_end_ts"]
    assert ops[0]["task_id"] == "t1" and "elapsed_s" in ops[0] and "ts" in ops[0] and "t_rel_s" in ops[0]
    assert ops[1]["outcome"] == "refused" and ops[1]["failure_kind"] == "rejected"
    assert any(event["kind"] == "op_start" for event in seen)


async def test_refusal_is_surfaced_not_retried(tmp_path) -> None:
    fake, world = fake_robot()
    world.move_task = lambda: Task(
        polls=0, status="failed", error={"code": -32603, "message": "x", "data": {"outcome": "refused", "failure_kind": "leased", "message": "leased by s9"}}
    )
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.move_to_ready(2.0)
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "leased", "robot.move_to_ready")
    assert len(mutating_calls(fake, "robot.move_to_ready")) == 1
    assert not gateway.motion_locked


# --- Dry-run planning ---------------------------------------------------------------


async def test_plan_arm_move_plans_and_never_executes(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake, max_robot_actions=0)
    result = await gateway.execute("robot.plan_arm_move", {"arm": "right_arm", "position": [0.3, -0.2, 0.45], "orientation": [0, 1, 0, 0], "free_axis": "z"})
    assert result["reachable"] is True and result["waypoints"] == 1 and result["start_in_collision"] is False
    assert result["final_pose"]["position"] == [0.3, -0.2, 0.4]
    plan = mutating_calls(fake, "planner.plan_joint_path")[-1]["params"]["arguments"]
    assert plan["goal_orientation_constraints"][0]["free_axis"] == "z" and plan["allowed_planning_time_s"] == 1.0
    assert mutating_calls(fake, "robot.execute_joint_path") == []
    assert gateway.metrics()["robot_actions"] == 0  # not a robot action, allowed with a spent budget


@pytest.mark.parametrize("kind", ["unreachable", "no_path", "start_in_collision"])
async def test_plan_arm_move_failure_is_an_answer(tmp_path, kind: str) -> None:
    fake, _ = fake_robot()
    fake.tools["planner.plan_joint_path"] = lambda _args: Task(
        polls=0, status="failed", error={"code": -32603, "message": "x", "data": {"outcome": "failed", "failure_kind": kind, "message": f"{kind} here"}}
    )
    gateway, _ = make_gateway(tmp_path, fake)
    result = await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert result["reachable"] is False and result["failure_kind"] == kind and result["message"] == f"{kind} here"
    assert result["start_in_collision"] is (kind == "start_in_collision")
    assert mutating_calls(fake, "planner.plan_joint_path")[-1]["params"]["arguments"]["goal_orientation_constraints"] == []


async def test_plan_arm_move_refusal_raises(tmp_path) -> None:
    fake, _ = fake_robot()
    fake.tools["planner.plan_joint_path"] = lambda _args: Task(
        polls=0, status="failed", error={"code": -32603, "message": "x", "data": {"outcome": "refused", "failure_kind": "precondition_failed", "message": "no depth frame yet"}}
    )
    gateway, _ = make_gateway(tmp_path, fake)
    with pytest.raises(RobotError) as raised:
        await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert (raised.value.outcome, raised.value.failure_kind, raised.value.operation) == (REFUSED, "precondition_failed", "robot.plan_arm_move")


async def test_check_line_fills_orientation_and_reports_fraction(tmp_path) -> None:
    fake, _ = fake_robot()
    answers = iter([0.42, 1.0])
    fake.tools["planner.plan_cartesian_path"] = lambda args: direct(
        {"frame": "base_link", "start_joint_positions": [0.0] * 7, "waypoints": [{"joint_positions": [0.0] * 7, "position": [0.4, -0.28, 0.5], "orientation": [0, 0, 0, 1]}], "fraction": next(answers)}
    )(args)
    gateway, _ = make_gateway(tmp_path, fake)
    partial = await gateway.execute("robot.check_line", {"arm": "right_arm", "waypoints": [[0.4, -0.28, 0.4]]})
    assert partial["reachable"] is False and partial["fraction"] == pytest.approx(0.42) and partial["failure_kind"] == "partial"
    sent = mutating_calls(fake, "planner.plan_cartesian_path")[-1]["params"]["arguments"]
    assert sent["link_name"] == "right_arm_tcp" and sent["avoid_collisions"] is True and sent["start_joint_positions"] == []
    assert sent["waypoints"] == [{"position": [0.4, -0.28, 0.4], "orientation": [0, 0, 0, 1]}]  # the grasp point's orientation now
    full = await gateway.check_line("right_arm", [{"position": [0.4, -0.28, 0.4], "orientation": [0, 2, 0, 0]}], avoid_collisions=False)
    assert full["reachable"] is True and full["final_pose"]["position"] == [0.4, -0.28, 0.5]
    sent = mutating_calls(fake, "planner.plan_cartesian_path")[-1]["params"]["arguments"]
    assert sent["waypoints"][0]["orientation"] == [0.0, 1.0, 0.0, 0.0] and sent["avoid_collisions"] is False


async def test_check_joint_path(tmp_path) -> None:
    fake, _ = fake_robot()
    fake.tools["planner.check_joint_path"] = direct({"clear": False, "clear_waypoints": 1, "reason": "link6 0.01 m from the map"})
    gateway, _ = make_gateway(tmp_path, fake)
    result = await gateway.check_joint_path("left_arm", [[0.0] * 7, [0.1] * 7])
    assert result == {"clear": False, "clear_waypoints": 1, "reason": "link6 0.01 m from the map"}
    sent = mutating_calls(fake, "planner.check_joint_path")[-1]["params"]["arguments"]
    assert sent["arms"][0]["waypoints"][1] == {"joint_positions": [0.1] * 7} and sent["arms"][0]["start_joint_positions"] == []
    with pytest.raises(RobotError) as raised:
        await gateway.check_joint_path("left_arm", [[0.0] * 6])
    assert raised.value.failure_kind == "rejected"


async def test_check_line_from_start_joints(tmp_path) -> None:
    fake, _ = fake_robot()
    fake.tools["planner.plan_cartesian_path"] = direct(
        {"frame": "base_link", "start_joint_positions": [0.2] * 7, "waypoints": [{"joint_positions": [0.2] * 7, "position": [0.3, -0.2, 0.35], "orientation": [0, 1, 0, 0]}], "fraction": 1.0}
    )
    gateway, _ = make_gateway(tmp_path, fake, max_robot_actions=0)
    start = np.array([0.2, -0.1, 0.0, 1.2, 0.0, 0.3, -0.4])
    down = {"position": [0.3, -0.2, 0.35], "orientation": [0, 1, 0, 0]}
    result = await gateway.execute("robot.check_line", {"arm": "right_arm", "waypoints": [down], "start_joint_positions": start})
    assert result["reachable"] is True and result["final_pose"]["position"] == [0.3, -0.2, 0.35]
    sent = mutating_calls(fake, "planner.plan_cartesian_path")[-1]["params"]["arguments"]
    assert sent["start_joint_positions"] == start.tolist() and sent["waypoints"] == [{"position": [0.3, -0.2, 0.35], "orientation": [0.0, 1.0, 0.0, 0.0]}]
    reads = fake.methods("resources/read")
    await gateway.check_line("right_arm", [down], start_joint_positions=None)
    assert mutating_calls(fake, "planner.plan_cartesian_path")[-1]["params"]["arguments"]["start_joint_positions"] == []
    assert len(fake.methods("resources/read")) == len(reads)  # every orientation given: no limb state read
    assert gateway.metrics()["robot_actions"] == 0 and mutating_calls(fake, "robot.execute_joint_path") == []


async def test_dry_runs_are_blocked_while_stopping(tmp_path) -> None:
    fake, _ = fake_robot()
    gateway, _ = make_gateway(tmp_path, fake)
    await gateway.info()
    gateway.cancel("stop")
    with pytest.raises(RobotError) as raised:
        await gateway.plan_arm_move("left_arm", [0.3, 0.2, 0.45])
    assert raised.value.failure_kind == "stopping"


# --- The cell API against the gateway ------------------------------------------------


async def test_cell_api_calls_fit_the_gateway(tmp_path) -> None:
    """Every brainlib.api call a cell makes binds to the gateway operation it names."""
    import asyncio

    from brainlib import api

    fake, _ = fake_robot()
    fake.tools["planner.plan_cartesian_path"] = direct({"frame": "base_link", "waypoints": [], "fraction": 1.0})
    fake.tools["planner.check_joint_path"] = direct({"clear": True, "clear_waypoints": 1, "reason": ""})
    attach = direct({})
    attach.schema = {  # type: ignore[attr-defined]
        "type": "object",
        "properties": {"object_id": {"type": "string"}, "link_name": {"type": "string"}, "touch_links": {"type": "array", "items": {"type": "string"}}, "operation": {"type": "string"}, "robot": {"type": "string"}},
        "required": ["object_id", "link_name", "touch_links", "operation", "robot"],
        "additionalProperties": False,
    }
    fake.tools["planner.apply_attached_collision_object"] = attach
    gateway, _ = make_gateway(tmp_path, fake)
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
    sent = mutating_calls(fake, "planner.apply_attached_collision_object")[-1]["params"]["arguments"]
    assert sent == {"object_id": "test/box", "link_name": "right_arm_tcp", "touch_links": [], "operation": "detach", "robot": "alpha"}
    line = mutating_calls(fake, "planner.plan_cartesian_path")[-1]["params"]["arguments"]
    assert line["start_joint_positions"] == [0.2] * 7
    plan = next(call for call in mutating_calls(fake, "planner.plan_joint_path") if call["params"]["arguments"]["goal_joint_constraints"])["params"]["arguments"]
    assert [item["joint_position"] for item in plan["goal_joint_constraints"]] == [0.3] * 7
    assert {item["tolerance_above"] for item in plan["goal_joint_constraints"]} == {0.02} and plan["allowed_planning_time_s"] == 2.0
