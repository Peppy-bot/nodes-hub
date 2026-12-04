"""The node under the generated harness, as this brain alone has it: the
answers its camera and robot mocks give the brain at its start, the wrist
camera's stream, and the goals read by their failure, their feedback and the
first search the brain does not refuse. brain_wire_testing holds what every
brain's tests share."""

from __future__ import annotations

import asyncio

from peppygen.consumed_services.camera import depth_stream_info
from peppygen.consumed_services.geometry import get_color_intrinsics, get_depth_intrinsics
from peppygen.consumed_services.sensor_mounts import describe_sensors
from peppygen.consumed_topics.wrist_cameras import video_stream as wrist_video_stream
from peppygen.parameters import Parameters

from brain_wire_testing import ATTEMPTS, CHEST_FRAME, ROBOT_FRAME, WAIT, answer_lookups, ended

# What a search is refused with while the brain lacks the capture or the
# camera's answers.
NO_SOURCE = "no perception source: "

PARAMS = {
    "limbs": "left_arm:left_gripper,right_arm:right_gripper",
    "perception_model": "gemini-robotics-er-2-preview",
    "manipulation_model": "scripted",
    "camera_name": "chest",
    "lookup_timeout_s": 0.5,
    "wrist_cameras": "left_arm:wrist_left,right_arm:wrist_right",
}

# The robot's cameras, each with its frame and its place in the robot frame
# at every time: the chest at the robot's origin looking along +Z, and
# `wrist_left` 0.5 m up looking straight down with its picture's right along
# the robot's +Y.
CAMERAS = {
    "chest": (CHEST_FRAME, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
    "wrist_left": ("wrist_left_color_optical_frame", [0.2, 0.2, 0.5], [0.7071, 0.7071, 0.0, 0.0]),
}


def params(**overrides) -> Parameters:
    return Parameters.from_dict({**PARAMS, **overrides})


def answer_the_camera(h) -> None:
    """The depth unit, the 16 x 12 camera's intrinsics with a 90 degree
    lens, the robot's cameras of CAMERAS, and the place of each in the
    robot frame for every lookup the brain makes."""
    h.mocks.deps.camera.depth_stream_info.enqueue_response(
        depth_stream_info.ResponseData(width=16, height=12, frames_per_second=15, encoding="z16", depth_unit=0.001)
    )
    h.mocks.deps.geometry.get_color_intrinsics.enqueue_response(
        get_color_intrinsics.ResponseData(width=16, height=12, fx=6.0, fy=6.0, cx=8.0, cy=6.0, distortion_model="none", distortion=[])
    )
    h.mocks.deps.geometry.get_depth_intrinsics.enqueue_response(
        get_depth_intrinsics.ResponseData(
            width=16, height=12, fx=6.0, fy=6.0, cx=8.0, cy=6.0, distortion_model="none", distortion=[],
            depth_model="z", min_depth_m=0.1, max_depth_m=10.0, align_mode="depth_to_color",
        )
    )
    h.mocks.deps.sensor_mounts.describe_sensors.enqueue_response(
        describe_sensors.ResponseData(
            robot_frame=ROBOT_FRAME,
            sensor_names=list(CAMERAS),
            sensor_kinds=["rgbd_camera", "rgb_camera"],
            sensor_frames=[frame for frame, _, _ in CAMERAS.values()],
            carried_by=["", "left_arm"],
        )
    )
    answer_lookups(h, CAMERAS)


async def failure_of(fixture, h, request):
    """The failure of a goal that the node accepted and that failed: its
    kind and its message, and no result."""
    result = await ended(fixture, h, request)
    assert result.status == fixture.ResultStatus.FAILED, result
    assert result.data is None
    return result.failure


async def feedback_of(goal) -> list:
    """Each feedback message of `goal`, in order, up to the end of its
    stream, which the node closes when the goal ends."""
    messages = []
    while True:
        try:
            messages.append(await asyncio.wait_for(goal.on_next_feedback(), WAIT))
        except RuntimeError:
            return messages


async def once_the_brain_sees(fixture, h, request):
    """How the first search ended that the brain does not refuse as having
    no perception source: the capture and the camera's answers reach it
    after its goal loops are up. For a brain whose perception model can
    search."""
    for _ in range(ATTEMPTS):
        goal = await fixture.send_goal(h, request, 5.0)
        if goal.accepted:
            return await goal.get_result(WAIT)
        refusal = goal.refusal
        assert refusal.kind is fixture.FailureKind.RESOURCE_UNAVAILABLE and refusal.message.startswith(NO_SOURCE), refusal
    raise AssertionError(f"the brain never saw the capture: {refusal.message}")


async def publish_wrist_until(h, done: asyncio.Event) -> None:
    """The wrist camera's stream: one grey 16 x 12 frame with a later stamp
    after another until `done`, so a step that waits for a frame captured
    after its move always gets one."""
    [camera] = h.mocks.deps.wrist_cameras
    assert await camera.video_stream.wait_for_subscriber(WAIT)
    stamp = 0
    while not done.is_set():
        stamp += 1
        await camera.video_stream.publish(
            wrist_video_stream.Message(
                header=wrist_video_stream.MessageHeader(timestamp=float(stamp), frame=CAMERAS["wrist_left"][0], capture_index=stamp),
                encoding="rgb8", width=16, height=12, data=bytes([128]) * (16 * 12 * 3),
            )
        )
        await asyncio.sleep(0.01)
