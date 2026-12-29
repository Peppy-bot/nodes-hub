"""Tests for the MuJoCo camera path: attaching cameras to a compiled scene,
and the render thread's pacing, framing and failure handling. The scene is a
real (tiny) MJCF compiled by MuJoCo; only the Renderers are fakes, because
rendering needs a GL context the test host may not have.
"""

import dataclasses
import logging
import struct
import sys
import threading
from pathlib import Path

import mujoco
import numpy as np
import pytest
from control_core_py.geometry import normalized

from entries import known
from sim_robot_core.cameras import DEPTH_TO_COLOR, CameraConfig, DepthSpec, pinhole
from sim_robot_core.models import ModelEntry

_ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(_ENGINE_DIR))
sys.path.insert(0, str(_ENGINE_DIR / "exts"))

import camera_sensor
from camera_sensor import (
    _HEARTBEAT_TIMEOUT_S,
    _LATE_REPORT_PERIOD_S,
    MujocoCameraSensor,
    Rig,
    _PoseSnapshot,
    add_cameras,
    add_light_rig,
    widen_offscreen,
)

_SCENE_OFFSCREEN = (320, 240)
_WELDED_LINK = "openarm_body_link0"
_COLOR = (8, 4)  # width, height
_DEPTH = (4, 2)
_FPS = 10


@pytest.fixture(name="scene")
def scene_fixture(tmp_path):
    """A scene with one movable body, one camera of its own, and an offscreen
    buffer smaller than the streams under test."""
    path = tmp_path / "scene.xml"
    path.write_text(
        f"""<mujoco model="test">
          <visual>
            <global offwidth="{_SCENE_OFFSCREEN[0]}" offheight="{_SCENE_OFFSCREEN[1]}"/>
          </visual>
          <worldbody>
            <camera name="scene_cam" pos="0 0 1"/>
            <body name="link_a" pos="0 0 0.5">
              <joint name="hinge_a" type="hinge" axis="0 1 0"/>
              <geom type="box" size="0.1 0.1 0.1"/>
            </body>
          </worldbody>
        </mujoco>"""
    )
    return path


def color_camera(name="wrist", parent="link_a", fps=_FPS):
    return CameraConfig(
        name=name,
        frame=f"{name}_optical_frame",
        parent_link=parent,
        pos=(0.0, 0.0, 0.1),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        fovy_deg=60.0,
        width=_COLOR[0],
        height=_COLOR[1],
        fps=fps,
        depth=None,
    )


def rgbd_camera(name="chest", parent=_WELDED_LINK, fps=_FPS):
    return CameraConfig(
        name=name,
        frame=f"{name}_optical_frame",
        parent_link=parent,
        pos=(0.0, 0.0, 0.2),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        fovy_deg=50.0,
        width=_COLOR[0],
        height=_COLOR[1],
        fps=fps,
        depth=DepthSpec(
            width=_DEPTH[0], height=_DEPTH[1], min_depth_m=0.1, max_range_m=10.0
        ),
    )


def known_model(cameras, link_bodies=None, camera_lights=True):
    """A model whose entry carries these cameras, with the bodies the release
    maps its links to (the welded pedestal to the world body, unless
    `link_bodies` says otherwise) and how the scene is lit."""
    entry = ModelEntry(
        model="test",
        arms=(),
        grippers=(),
        cameras=tuple(cameras),
        lidars=(),
        start_posture={},
        base=None,
    )
    return known(
        "test",
        entry,
        Path("scene.xml"),
        "world",
        engine={"camera_lights": camera_lights},
        link_bodies={_WELDED_LINK: "world"} if link_bodies is None else link_bodies,
    )


def compile_model_with_cameras(path, cameras, **engine):
    """The scene at path compiled with the cameras on, as the launcher loads it."""
    spec = mujoco.MjSpec.from_file(str(path))
    add_cameras(spec, known_model(cameras, **engine), path)
    return spec.compile()


def camera_body(model, name):
    return model.cam_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)]


class FakeRenderer:
    def __init__(self, height, width, depth_m=None):
        self._height = height
        self._width = width
        self._depth_m = depth_m
        self.rendered = []
        self.poses = []
        self.camera_positions = []
        self.closed = False

    def update_scene(self, data, camera):
        self.rendered.append(camera)
        self.poses.append(np.array(data.qpos, copy=True))
        self.camera_positions.append(np.array(data.cam_xpos, copy=True))

    def render(self):
        if self._depth_m is not None:
            return np.full((self._height, self._width), self._depth_m, dtype=np.float32)
        return np.full((self._height, self._width, 3), 7, dtype=np.uint8)

    @property
    def renders_depth(self):
        return self._depth_m is not None

    def enable_depth_rendering(self):
        self._depth_m = 0.0

    def close(self):
        self.closed = True


# The robot every fake frame is published for.
ROBOT = "alpha"


class FakeIO:
    def __init__(self, delivers=True):
        # The cameras nothing reads now.
        self.unread = set()
        self.frames = []
        self.rgbd = []
        self.infos = []
        self.geometries = []
        self.delivers = delivers
        self.now_s = 123.0

    def camera_linked(self, _robot, camera):
        return camera.name not in self.unread

    def timestamp_s(self):
        return self.now_s

    def publish_color_frame(
        self, robot, name, timestamp_s, frame, capture_index, encoding, width, height, data
    ):
        assert robot == ROBOT
        self.frames.append((name, frame, capture_index, encoding, width, height, data, timestamp_s))
        return self.delivers

    def publish_rgbd_frames(
        self, robot, name, timestamp_s, frame, capture_index, align_mode, color, depth
    ):
        assert robot == ROBOT
        self.rgbd.append((name, frame, capture_index, align_mode, color, depth, timestamp_s))
        return self.delivers

    def publish_color_stream_info(self, robot, name, width, height, fps, encoding):
        assert robot == ROBOT
        self.infos.append((name, width, height, fps, encoding))

    def publish_rgbd_stream_info(
        self, robot, name, width, height, fps, encoding,
        depth_width, depth_height, depth_encoding, depth_unit,
    ):
        assert robot == ROBOT
        self.infos.append((name, width, height, fps, encoding,
                           depth_width, depth_height, depth_encoding, depth_unit))

    def publish_color_geometry(self, robot, name, color):
        assert robot == ROBOT
        self.geometries.append((name, color))

    def publish_rgbd_geometry(
        self, robot, name, color, depth, depth_model, min_depth_m, max_depth_m,
        align_mode, frame, depth_to_color,
    ):
        assert robot == ROBOT
        self.geometries.append((name, color, depth, depth_model, min_depth_m, max_depth_m,
                                align_mode, frame, depth_to_color))


@pytest.fixture(name="clock")
def clock_fixture(monkeypatch):
    """A monotonic clock the test sets to an absolute time, so a deadline
    lands on the tick that should carry it rather than a float epsilon short
    of it."""

    class Clock:
        def __init__(self):
            self.now = 0.0

        def set(self, seconds):
            self.now = seconds

    clock = Clock()
    monkeypatch.setattr(camera_sensor.time, "monotonic", lambda: clock.now)
    return clock


def rig(cameras, robot=ROBOT, prefix=""):
    """One robot's rig. These scenes are compiled from a single model rather
    than composed, so their cameras carry no prefix."""
    return Rig(robot=robot, prefix=prefix, cameras=tuple(cameras))


def sensor_with_fakes(model, cameras, io, depth_m=1.5):
    """A sensor plus the renderer dicts its render loop would have built."""
    sensor = MujocoCameraSensor(model, [rig(cameras)], io)
    color = {(c.height, c.width): FakeRenderer(c.height, c.width) for c in cameras}
    depth = {
        (c.depth.height, c.depth.width): FakeRenderer(
            c.depth.height, c.depth.width, depth_m=depth_m
        )
        for c in cameras
        if c.depth is not None
    }
    return sensor, color, depth


def render_due(sensor, model, color, depth, pose=None):
    data = mujoco.MjData(model)
    qpos = np.zeros(model.nq)
    if pose is not None:
        sensor.snapshot(pose)
    sensor._render_due(data, qpos, color, depth)  # pylint: disable=W0212


def test_compile_attaches_a_camera_to_its_parent_body(scene):
    model = compile_model_with_cameras(scene, [color_camera()])
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_a")
    assert camera_body(model, "wrist") == body


def test_compile_attaches_a_camera_to_the_body_its_parent_link_is_mapped_to(scene):
    """The entry names the URDF link, and the model's MJCF may call that
    link's body something else."""
    model = compile_model_with_cameras(
        scene, [color_camera(parent="base_link")], link_bodies={"base_link": "link_a"}
    )
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link_a")
    assert camera_body(model, "wrist") == body


def test_compile_hangs_a_camera_from_the_world_body_its_link_is_mapped_to(scene):
    """The compiler folds a link welded to the world into the world body, and
    the release maps such a link to it."""
    model = compile_model_with_cameras(scene, [rgbd_camera()])
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _WELDED_LINK) == -1
    assert camera_body(model, "chest") == 0


@pytest.mark.parametrize("parent", ["no_such_link", _WELDED_LINK])
def test_compile_rejects_a_parent_link_that_is_no_body_of_the_scene(scene, parent):
    with pytest.raises(RuntimeError) as excinfo:
        compile_model_with_cameras(scene, [color_camera(parent=parent)], link_bodies={})
    message = str(excinfo.value)
    assert parent in message
    assert "link_a" in message


def test_a_camera_the_scene_defines_under_its_name_is_that_camera_at_its_renders_view(scene):
    """A model written from its description carries its cameras where the
    description puts them, and the render gives each its field of view."""
    model = compile_model_with_cameras(scene, [color_camera(name="scene_cam", parent="no_such_link")])
    assert model.ncam == 1
    camera = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "scene_cam")
    assert camera_body(model, "scene_cam") == 0
    assert model.cam_pos[camera] == pytest.approx((0.0, 0.0, 1.0))
    assert model.cam_fovy[camera] == pytest.approx(60.0)


def test_a_camera_the_scene_defines_projecting_through_its_sensor_size_is_refused(scene):
    projected = scene.read_text().replace(
        '<camera name="scene_cam" pos="0 0 1"/>',
        '<camera name="scene_cam" pos="0 0 1" sensorsize="0.004 0.003" focal="0.002 0.002" '
        'resolution="8 6"/>',
    )
    scene.write_text(projected)
    with pytest.raises(RuntimeError, match="camera 'scene_cam' of scene.xml projects through its sensorsize"):
        compile_model_with_cameras(scene, [color_camera(name="scene_cam")])


def test_the_offscreen_buffer_grows_to_cover_every_stream_of_the_scene(scene):
    wide = dataclasses.replace(color_camera(), width=640, height=480)
    spec = mujoco.MjSpec.from_file(str(scene))
    widen_offscreen(spec, [color_camera(), wide])
    model = spec.compile()
    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == (640, 480)


def test_an_offscreen_buffer_already_large_enough_is_left_alone(scene):
    spec = mujoco.MjSpec.from_file(str(scene))
    widen_offscreen(spec, [color_camera(), rgbd_camera()])
    model = spec.compile()
    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == _SCENE_OFFSCREEN


def test_a_scene_rendering_nothing_keeps_its_own_buffer(scene):
    spec = mujoco.MjSpec.from_file(str(scene))
    widen_offscreen(spec, [])
    model = spec.compile()
    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == _SCENE_OFFSCREEN


def test_pose_snapshot_reports_nothing_until_the_physics_thread_writes():
    snapshot = _PoseSnapshot(2)
    out = np.array([9.0, 9.0])
    assert snapshot.read_into(out) is None
    assert out.tolist() == [9.0, 9.0]
    snapshot.write(np.array([1.0, 2.0]), 17.5)
    assert snapshot.read_into(out) == 17.5
    assert out.tolist() == [1.0, 2.0]


def test_no_frames_before_the_physics_thread_publishes_a_pose(scene, clock):
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)

    render_due(sensor, model, color, depth)
    assert io.frames == []
    # Stream info describes the config, not the scene, so it does not wait.
    assert [info[0] for info in io.infos] == ["wrist"]

    clock.set(1.0 / _FPS)
    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))
    assert [name for name, *_ in io.frames] == ["wrist"]


def test_captures_only_the_cameras_whose_deadline_is_due(scene, clock):
    cameras = [color_camera(name="fast", fps=20), color_camera(name="slow", fps=5)]
    model = compile_model_with_cameras(scene, cameras)
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, cameras, io)
    pose = np.zeros(model.nq)

    render_due(sensor, model, color, depth, pose=pose)
    assert sorted(name for name, *_ in io.frames) == ["fast", "slow"]

    io.frames.clear()
    clock.set(1.0 / 20)
    render_due(sensor, model, color, depth, pose=pose)
    assert [name for name, *_ in io.frames] == ["fast"]

    io.frames.clear()
    clock.set(1.0 / 5)
    render_due(sensor, model, color, depth, pose=pose)
    assert sorted(name for name, *_ in io.frames) == ["fast", "slow"]


def test_color_capture_publishes_a_full_rgb8_frame(scene, clock):
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    name, frame, capture_index, encoding, width, height, data, _ = io.frames[0]
    assert (name, frame, capture_index, encoding) == ("wrist", "wrist_optical_frame", 0, "rgb8")
    assert (width, height) == _COLOR
    assert len(data) == _COLOR[0] * _COLOR[1] * 3
    assert set(data) == {7}


def test_rgbd_capture_pairs_color_and_depth_under_one_capture_index(scene, clock):
    camera = rgbd_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [camera], io, depth_m=1.5)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    name, frame, capture_index, align_mode, color_frame, depth_frame, _ = io.rgbd[0]
    assert (name, frame, capture_index, align_mode) == (
        "chest",
        "chest_optical_frame",
        0,
        "depth_to_color",
    )
    assert color_frame[:3] == ("rgb8", _COLOR[0], _COLOR[1])
    assert depth_frame[:3] == ("z16", _DEPTH[0], _DEPTH[1])
    # Depth renders at the depth stream's own size, so no resampling happens.
    assert len(depth_frame[3]) == _DEPTH[0] * _DEPTH[1] * 2
    millimeters = struct.unpack(f"<{_DEPTH[0] * _DEPTH[1]}H", depth_frame[3])
    assert set(millimeters) == {1500}
    assert color[(camera.height, camera.width)].rendered == ["chest"]
    assert depth[(camera.depth.height, camera.depth.width)].rendered == ["chest"]


def test_capture_indices_count_captures_per_camera(scene, clock):
    cameras = [color_camera(name="fast", fps=20), color_camera(name="slow", fps=5)]
    model = compile_model_with_cameras(scene, cameras)
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, cameras, io)
    pose = np.zeros(model.nq)

    for tick in range(3):
        clock.set(tick / 20)
        render_due(sensor, model, color, depth, pose=pose)

    per_camera = {}
    for name, _, capture_index, *_ in io.frames:
        per_camera.setdefault(name, []).append(capture_index)
    assert per_camera["fast"] == [0, 1, 2]
    assert per_camera["slow"] == [0]


def test_stream_info_repeats_on_its_own_slow_cadence(scene, clock):
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)
    pose = np.zeros(model.nq)

    # One second of ticks carries the stream's description twice (the one it
    # opens with, and the 1 Hz repeat) against a full second of frames.
    for tick in range(_FPS + 1):
        clock.set(tick / _FPS)
        render_due(sensor, model, color, depth, pose=pose)
    assert [info[0] for info in io.infos] == ["wrist", "wrist"]
    assert len(io.frames) == _FPS


def test_captures_at_rate_are_never_reported_as_late(scene, clock, caplog):
    model = compile_model_with_cameras(scene, [color_camera()])
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], FakeIO())
    pose = np.zeros(model.nq)

    with caplog.at_level(logging.WARNING):
        for tick in range(2 * _FPS):
            clock.set(tick / _FPS)
            render_due(sensor, model, color, depth, pose=pose)
    assert caplog.messages == []


def test_a_stalled_camera_is_reported_while_it_is_still_stalled(scene, clock, caplog):
    """The report must not wait for recovery: a camera that never delivers
    again is the case worth hearing about."""
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO(delivers=False)
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)
    pose = np.zeros(model.nq)

    io.delivers = True
    render_due(sensor, model, color, depth, pose=pose)
    io.delivers = False
    with caplog.at_level(logging.WARNING):
        for period in (1, 2):
            clock.set(period * _LATE_REPORT_PERIOD_S)
            render_due(sensor, model, color, depth, pose=pose)
    assert caplog.messages == [
        "1 late frame interval(s): worst 1000 ms on alpha/wrist",
        "1 late frame interval(s): worst 2000 ms on alpha/wrist",
    ]


def test_a_camera_nothing_reads_is_neither_rendered_nor_described(scene, clock):
    """It starts with its first reader and stops as the last one leaves, on
    its own: the camera beside it renders throughout."""
    cameras = [color_camera(), rgbd_camera()]
    model = compile_model_with_cameras(scene, cameras)
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, cameras, io)
    pose = np.zeros(model.nq)

    def worked_on_over_a_second(second):
        """The cameras rendered in colour, in depth, and described."""
        for renderer in (*color.values(), *depth.values()):
            renderer.rendered.clear()
        io.infos.clear()
        io.geometries.clear()
        for tick in range(_FPS):
            clock.set(second + tick / _FPS)
            render_due(sensor, model, color, depth, pose=pose)
        return tuple(
            {name for renderer in made.values() for name in renderer.rendered}
            for made in (color, depth)
        ) + ({name for name, *_ in io.infos + io.geometries},)

    io.unread = {"wrist", "chest"}
    assert worked_on_over_a_second(1) == (set(), set(), set())

    io.unread = {"wrist"}
    assert worked_on_over_a_second(2) == ({"chest"}, {"chest"}, {"chest"})

    io.unread = set()
    assert worked_on_over_a_second(3) == ({"wrist", "chest"}, {"chest"}, {"wrist", "chest"})

    io.unread = {"chest"}
    assert worked_on_over_a_second(4) == ({"wrist"}, set(), {"wrist"})


def test_the_time_a_camera_goes_unread_is_no_late_frame_of_it(scene, clock, caplog):
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)
    pose = np.zeros(model.nq)

    with caplog.at_level(logging.WARNING):
        render_due(sensor, model, color, depth, pose=pose)
        io.unread = {"wrist"}
        for period in range(1, 4):
            clock.set(period / _FPS)
            render_due(sensor, model, color, depth, pose=pose)
        clock.set(5 * _LATE_REPORT_PERIOD_S)
        io.unread = set()
        for tick in range(2 * _FPS):
            clock.set(5 * _LATE_REPORT_PERIOD_S + tick / _FPS)
            render_due(sensor, model, color, depth, pose=pose)

    assert caplog.messages == []
    assert len(io.frames) == 1 + 2 * _FPS


def test_a_dropped_publish_is_not_a_delivery(scene, clock):
    model = compile_model_with_cameras(scene, [color_camera()])
    io = FakeIO(delivers=False)
    sensor, color, depth = sensor_with_fakes(model, [color_camera()], io)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    # The frame was rendered and handed to the transport, which dropped it.
    assert len(io.frames) == 1
    assert sensor._streams[(ROBOT, "wrist")].last_delivery_s is None  # pylint: disable=W0212


def test_every_camera_in_a_cycle_is_stamped_with_the_pose_it_shows(scene, clock):
    cameras = [color_camera(name="wrist"), rgbd_camera()]
    model = compile_model_with_cameras(scene, cameras)
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, cameras, io)

    io.now_s = 100.0
    sensor.snapshot(np.zeros(model.nq))
    # Time moves on while the cycle renders; the frames still name the pose.
    io.now_s = 100.5
    render_due(sensor, model, color, depth)

    assert io.frames[0][-1] == 100.0
    assert io.rgbd[0][-1] == 100.0


def test_the_rendered_scene_carries_the_published_pose(scene, clock):
    """The renderer is handed a private MjData; only driving it from a real
    pose proves the snapshot, the kinematics and the camera frames all run."""
    camera = color_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [camera], io)
    hinge = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hinge_a")]

    poses = []
    for angle in (0.0, 0.9):
        pose = np.zeros(model.nq)
        pose[hinge] = angle
        render_due(sensor, model, color, depth, pose=pose)
        clock.set(1.0 / _FPS)
        poses.append(angle)

    renderer = color[(camera.height, camera.width)]
    assert [p[hinge] for p in renderer.poses] == poses
    # The camera hangs off the body the hinge moves, so its world frame moved.
    first, second = renderer.camera_positions
    assert not np.allclose(first, second)


def test_the_snapshot_copies_the_pose_it_is_given(scene):
    """The physics thread hands over its live qpos view, so the snapshot has
    to copy: aliasing would let the solver mutate what the renderer reads."""
    snapshot = _PoseSnapshot(2)
    live = np.array([1.0, 2.0])
    snapshot.write(live, 1.0)
    live[0] = 99.0

    out = np.zeros(2)
    snapshot.read_into(out)
    assert out.tolist() == [1.0, 2.0]


def test_camera_placement_reaches_the_compiled_model(scene):
    """A quaternion read in the wrong order still compiles and still points a
    camera somewhere, so the pose has to be asserted, not just the parent."""
    camera = dataclasses.replace(
        color_camera(), quat_wxyz=(0.6761, -0.2067, -0.0493, -0.7054), fovy_deg=66.0
    )
    model = compile_model_with_cameras(scene, [camera])
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera.name)

    # MuJoCo normalizes what it is given, which reorders nothing: a wxyz read
    # as xyzw still fails here.
    expected = normalized(camera.quat_wxyz)
    assert model.cam_pos[index].tolist() == pytest.approx(list(camera.pos))
    assert model.cam_quat[index].tolist() == pytest.approx(list(expected))
    assert model.cam_fovy[index] == pytest.approx(camera.fovy_deg)


def test_the_camera_light_rig_reaches_the_compiled_model_of_the_scene_it_lights(scene):
    spec = mujoco.MjSpec.from_file(str(scene))
    add_light_rig(spec)
    model = spec.compile()

    assert model.nlight == len(camera_sensor._LIGHT_DIRECTIONS)
    assert not model.light_castshadow.any()
    assert model.vis.headlight.ambient[0] == pytest.approx(
        camera_sensor._HEADLIGHT_AMBIENT
    )


def test_a_scene_no_model_asks_to_light_keeps_its_own_lighting(scene):
    baked = mujoco.MjModel.from_xml_path(str(scene))
    model = compile_model_with_cameras(scene, [color_camera()])

    assert model.nlight == baked.nlight == 0
    assert model.vis.headlight.ambient.tolist() == baked.vis.headlight.ambient.tolist()
    assert model.vis.headlight.diffuse.tolist() == baked.vis.headlight.diffuse.tolist()


def test_an_rgbd_camera_advertises_its_depth_stream(scene, clock):
    camera = rgbd_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [camera], io)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    assert io.infos == [
        ("chest", _COLOR[0], _COLOR[1], _FPS, "rgb8",
         _DEPTH[0], _DEPTH[1], "z16", 0.001)
    ]


def test_renderers_open_at_each_streams_own_size(scene, monkeypatch):
    """Renderer takes (height, width); a transposed pair renders every
    non-square stream sideways and nothing downstream would notice."""
    cameras = [color_camera(), rgbd_camera()]
    model = compile_model_with_cameras(scene, cameras)
    sensor = MujocoCameraSensor(model, [rig(cameras)], FakeIO())
    opened = []

    def fake_renderer(_model, height, width):
        made = FakeRenderer(height, width)
        opened.append(made)
        return made

    monkeypatch.setattr(mujoco, "Renderer", fake_renderer)
    color, depth = sensor._create_renderers([])  # pylint: disable=W0212

    assert sorted((r._height, r._width) for r in opened) == [  # pylint: disable=W0212
        (_DEPTH[1], _DEPTH[0]),
        (_COLOR[1], _COLOR[0]),
    ]
    # Only the depth renderer is switched into depth mode.
    assert depth[(_DEPTH[1], _DEPTH[0])].renders_depth
    assert not color[(_COLOR[1], _COLOR[0])].renders_depth


def test_a_renderer_opened_before_a_failure_is_still_closed(scene, monkeypatch):
    cameras = [color_camera(), rgbd_camera()]
    model = compile_model_with_cameras(scene, cameras)
    sensor = MujocoCameraSensor(model, [rig(cameras)], FakeIO())
    opened = []

    def fail_on_the_second(_model, height, width):
        if len(opened) == 1:
            raise RuntimeError("no GL context")
        made = FakeRenderer(height, width)
        opened.append(made)
        return made

    monkeypatch.setattr(mujoco, "Renderer", fail_on_the_second)
    sensor.start()
    sensor.stop()

    assert len(opened) == 1 and opened[0].closed
    with pytest.raises(RuntimeError, match="camera render thread failed"):
        sensor.raise_if_failed()


def test_background_depth_publishes_as_invalid(scene, clock):
    """MuJoCo returns the far clipping distance for empty space, which is
    past any configured range and must reach the wire as the invalid marker."""
    camera = rgbd_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    far_plane = camera.depth.max_range_m * 5.0
    sensor, color, depth = sensor_with_fakes(model, [camera], io, depth_m=far_plane)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    payload = io.rgbd[0][5][3]
    assert set(struct.unpack(f"<{_DEPTH[0] * _DEPTH[1]}H", payload)) == {0}


def test_a_wedged_renderer_surfaces_on_the_physics_thread(scene, monkeypatch, clock):
    """A renderer that blocks raises nothing, so only the heartbeat catches it."""
    model = compile_model_with_cameras(scene, [color_camera()])
    sensor = MujocoCameraSensor(model, [rig([color_camera()])], FakeIO())
    wedged = threading.Event()
    release = threading.Event()

    class WedgedRenderer(FakeRenderer):
        def render(self):
            wedged.set()
            release.wait(timeout=10.0)
            return super().render()

    monkeypatch.setattr(mujoco, "Renderer", lambda _model, h, w: WedgedRenderer(h, w))
    try:
        sensor.snapshot(np.zeros(model.nq))
        sensor.start()
        # The thread takes its beat at the top of the iteration that then
        # blocks inside render(), so the renderer reaching WedgedRenderer is
        # the point after which no further beat can land, whatever the host
        # does next. Aging the clock past the bound from there is the wedge.
        assert wedged.wait(timeout=5.0)
        clock.set(_HEARTBEAT_TIMEOUT_S + 1.0)
        with pytest.raises(RuntimeError, match="stopped responding"):
            sensor.raise_if_failed()
    finally:
        release.set()
        sensor.stop()


def test_a_dead_renderer_surfaces_on_the_physics_thread(scene, monkeypatch):
    model = compile_model_with_cameras(scene, [color_camera()])
    sensor = MujocoCameraSensor(model, [rig([color_camera()])], FakeIO())

    def explode(*_args, **_kwargs):
        raise RuntimeError("no GL context")

    monkeypatch.setattr(mujoco, "Renderer", explode)
    sensor.raise_if_failed()
    sensor.start()
    sensor.stop()
    with pytest.raises(RuntimeError, match="camera render thread failed"):
        sensor.raise_if_failed()


def test_stop_closes_every_renderer_it_opened(scene, monkeypatch):
    cameras = [color_camera(), rgbd_camera()]
    model = compile_model_with_cameras(scene, cameras)
    sensor = MujocoCameraSensor(model, [rig(cameras)], FakeIO())
    opened = []
    running = threading.Event()

    def fake_renderer(_model, height, width):
        renderer = FakeRenderer(height, width)
        opened.append(renderer)
        if len(opened) == 2:
            running.set()
        return renderer

    monkeypatch.setattr(mujoco, "Renderer", fake_renderer)
    sensor.start()
    assert running.wait(timeout=5.0)
    sensor.stop()

    assert len(opened) == 2
    assert all(renderer.closed for renderer in opened)
    sensor.raise_if_failed()


def test_a_render_thread_that_outlived_its_stop_hands_on_no_counters(scene, monkeypatch):
    """A stop that gave up waiting leaves the thread rendering and counting
    on these counters. The scene composed next counts its own frames, so no
    two threads hand out one frame id between them."""
    monkeypatch.setattr(camera_sensor, "_JOIN_TIMEOUT_S", 0.01)
    cameras = [color_camera(name="wrist")]
    model = compile_model_with_cameras(scene, cameras)
    sensor = MujocoCameraSensor(model, [rig(cameras)], FakeIO())
    still_rendering = threading.Event()
    sensor._thread = threading.Thread(target=still_rendering.wait)  # pylint: disable=W0212
    sensor._thread.start()  # pylint: disable=W0212

    try:
        sensor.stop()

        assert sensor.counters() == {}
    finally:
        still_rendering.set()


def test_a_render_thread_that_stopped_hands_its_counters_on(scene):
    cameras = [color_camera(name="wrist")]
    model = compile_model_with_cameras(scene, cameras)
    sensor = MujocoCameraSensor(model, [rig(cameras)], FakeIO())

    sensor.stop()

    assert list(sensor.counters()) == [(ROBOT, "wrist")]


def test_stop_clears_the_heartbeat_so_shutdown_is_not_a_wedged_renderer(
    scene, monkeypatch, clock
):
    """A stopped thread stops beating on purpose. If stop() left the last beat
    behind, any raise_if_failed() more than the bound after a deliberate stop
    would report a wedged renderer, and the physics loop calls it on every
    step, so an orderly shutdown would surface as a renderer fault."""
    model = compile_model_with_cameras(scene, [color_camera()])
    monkeypatch.setattr(mujoco, "Renderer", lambda _model, h, w: FakeRenderer(h, w))
    sensor = MujocoCameraSensor(model, [rig([color_camera()])], FakeIO())
    sensor.snapshot(np.zeros(model.nq))
    sensor.start()
    sensor.stop()

    # Well past the bound a beating thread would have to meet.
    clock.set(_HEARTBEAT_TIMEOUT_S * 2)
    sensor.raise_if_failed()


def test_geometry_goes_out_with_the_stream_info(scene, clock):
    camera = color_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [camera], io)
    pose = np.zeros(model.nq)

    # The same slow cadence as the stream description: once on opening, then
    # the 1 Hz repeat.
    for tick in range(_FPS + 1):
        clock.set(tick / _FPS)
        render_due(sensor, model, color, depth, pose=pose)

    assert [geometry[0] for geometry in io.geometries] == ["wrist", "wrist"]
    assert io.geometries[0] == ("wrist", pinhole(camera.fovy_deg, _COLOR[0], _COLOR[1]))
    assert len(io.infos) == len(io.geometries)


def test_an_rgbd_camera_says_how_its_depth_sits_against_its_colour(scene, clock):
    camera = rgbd_camera()
    model = compile_model_with_cameras(scene, [camera])
    io = FakeIO()
    sensor, color, depth = sensor_with_fakes(model, [camera], io)

    render_due(sensor, model, color, depth, pose=np.zeros(model.nq))

    # Depth has a renderer of its own at the depth stream's size, so its grid
    # is a centred pinhole of the same field of view, seen from the colour
    # camera's own frame: the identity in the camera's frame.
    assert io.geometries == [
        (
            "chest",
            pinhole(camera.fovy_deg, _COLOR[0], _COLOR[1]),
            pinhole(camera.fovy_deg, _DEPTH[0], _DEPTH[1]),
            "z",
            0.1,
            10.0,
            "depth_to_color",
            "chest_optical_frame",
            DEPTH_TO_COLOR,
        )
    ]
    depth_model = io.geometries[0][2]
    assert (depth_model.cx, depth_model.cy) == ((_DEPTH[0] - 1) / 2, (_DEPTH[1] - 1) / 2)


def test_each_robots_cameras_render_under_its_own_prefix_and_publish_for_it(scene, clock):
    """Two robots of one model carry the same camera name. The scene names
    them apart by their prefixes, and each robot's frames go out at its own
    endpoint under the name its model gives the camera."""

    class FleetIO(FakeIO):
        def __init__(self):
            super().__init__()
            self.published = []

        def publish_color_frame(
            self, robot, name, timestamp_s, frame, capture_index, encoding, width, height, data
        ):
            self.published.append((robot, name))
            return True

        def publish_color_stream_info(self, robot, name, width, height, fps, encoding):
            return None

        def publish_color_geometry(self, robot, name, color):
            return None

    spec = mujoco.MjSpec.from_file(str(scene))
    for prefix in ("alpha/", "bravo/"):
        camera = spec.body("link_a").add_camera()
        camera.name = f"{prefix}wrist"
    model = spec.compile()

    io = FleetIO()
    sensor = MujocoCameraSensor(
        model,
        [
            rig([color_camera()], robot="alpha", prefix="alpha/"),
            rig([color_camera()], robot="bravo", prefix="bravo/"),
        ],
        io,
    )
    color = {(_COLOR[1], _COLOR[0]): FakeRenderer(_COLOR[1], _COLOR[0])}
    clock.set(1.0)
    render_due(sensor, model, color, {}, pose=np.zeros(model.nq))

    assert io.published == [("alpha", "wrist"), ("bravo", "wrist")]
    assert color[(_COLOR[1], _COLOR[0])].rendered == ["alpha/wrist", "bravo/wrist"]
