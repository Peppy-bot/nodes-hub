"""Tests for the capture throttle state machine: warm, promote, read, disarm,
and the consecutive-failure bound, for the frame and the capture index each
picture names, and for where a model's cameras are hung on its robot. Fakes
stand in for annotators and render products; the renderer's own behavior is
exercised only in a live engine."""

import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import robot_description_py

_ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(_ENGINE_DIR))
sys.path.insert(0, str(_ENGINE_DIR / "exts"))

import _world  # noqa: E402
import isaac_models  # noqa: E402
from camera_sensor import _MAX_CAPTURE_FAILURES, IsaacCameraSensor  # noqa: E402
from entries import entry  # noqa: E402
from render_products import RenderProducts  # noqa: E402
from sim_robot_core.cameras import DEPTH_TO_COLOR, CameraConfig, DepthSpec, pinhole  # noqa: E402

_WIDTH, _HEIGHT = 4, 2
_FPS = 10
_HALF_RESOLUTION_DEPTH = DepthSpec(
    width=_WIDTH // 2, height=_HEIGHT // 2, min_depth_m=0.1, max_range_m=1.0
)


class FakeAnnotator:
    def __init__(self):
        self.data = np.zeros((0,), dtype=np.uint8)
        self.attached = True

    def detach(self):
        self.attached = False

    def get_data(self):
        return self.data

    def make_valid(self):
        self.data = np.ones((_HEIGHT, _WIDTH, 4), dtype=np.uint8)


class FakeHydraTexture:
    def __init__(self, log):
        self._log = log

    def set_updates_enabled(self, enabled):
        self._log.append(enabled)

    def set_camera_path(self, path):
        self.camera_path = path


class FakeRenderProduct:
    def __init__(self):
        self.updates = []
        self.hydra_texture = FakeHydraTexture(self.updates)


class FakeIO:
    def __init__(self, delivers=True):
        self.frames = []
        self.infos = []
        self.geometries = []
        self.depth_payloads = []
        self.delivers = delivers
        # The cameras nothing reads now.
        self.unread = set()

    def camera_linked(self, robot, camera):
        return camera.name not in self.unread

    def timestamp_s(self):
        return 123.0

    def publish_color_frame(self, robot, name, timestamp_s, frame, capture_index, *rest):
        self.frames.append((robot, name, frame, capture_index))
        return self.delivers

    def publish_rgbd_frames(self, robot, name, timestamp_s, frame, capture_index, align_mode, color, depth):
        self.frames.append((robot, name, frame, capture_index))
        self.depth_payloads.append(depth)
        return self.delivers

    def publish_color_stream_info(self, *args):
        self.infos.append(args)

    def publish_rgbd_stream_info(self, *args):
        self.infos.append(args)

    def publish_color_geometry(self, *args):
        self.geometries.append(args)

    def publish_rgbd_geometry(self, *args):
        self.geometries.append(args)


def _known(*cameras, **engine):
    """A model carrying `cameras`, as this engine knows it."""
    rig = entry("rig", arms={"arm": ["joint"]}, cameras=tuple(cameras))
    raw = {"stage": "rig/rig.usd", "articulation_root": ".", **engine}
    return isaac_models.stood("rig", rig, isaac_models.parse("rig", raw), {}, {}, "base_link")


def _camera(name="cam", fps=_FPS, depth=None):
    """A camera hung from `link` with its optical frame named after it."""
    return CameraConfig(
        name=name,
        frame=f"{name}_optical_frame",
        parent_link="link",
        pos=(0.0, 0.0, 0.0),
        quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        fovy_deg=60.0,
        width=_WIDTH,
        height=_HEIGHT,
        fps=fps,
        depth=depth,
    )


def _rig(*cameras, throttled=True):
    """A sensor rendering `cameras`, each through a stand-in render product
    and color annotator of its own, and the IO it publishes to."""
    io = FakeIO()
    sensor = IsaacCameraSensor("alpha", "/World/alpha", _known(*cameras), io, RenderProducts())
    annotators = {camera.name: FakeAnnotator() for camera in cameras}
    render_products = {camera.name: FakeRenderProduct() for camera in cameras}
    for camera in cameras:
        sensor._annotators[(camera.name, "color")] = annotators[camera.name]
        sensor._render_products[(camera.name, "color")] = render_products[camera.name]
    sensor._ready = True
    sensor._throttled = throttled
    return sensor, annotators, render_products, io


def _sensor(throttled=True):
    """A sensor rendering one color camera, `cam`."""
    sensor, annotators, render_products, io = _rig(_camera(), throttled=throttled)
    return sensor, annotators["cam"], render_products["cam"], io


class TestThrottledCycle:
    def test_reads_only_on_the_second_step_after_arming(self):
        sensor, annotator, render_product, io = _sensor()
        annotator.make_valid()

        sensor.step(0.0)
        assert render_product.updates == [True]
        assert io.frames == []

        sensor.step(0.0)
        assert io.frames == []

        sensor.step(0.0)
        assert io.frames == [("alpha", "cam", "cam_optical_frame", 0)]
        assert render_product.updates == [True, False]

    def test_empty_annotator_keeps_camera_armed(self):
        sensor, annotator, render_product, io = _sensor()

        for _ in range(5):
            sensor.step(0.0)
        assert io.frames == []
        assert render_product.updates == [True]

        annotator.make_valid()
        sensor.step(0.0)
        assert io.frames == [("alpha", "cam", "cam_optical_frame", 0)]
        assert render_product.updates == [True, False]

    def test_next_cycle_waits_for_the_pacer(self):
        sensor, annotator, render_product, io = _sensor()
        annotator.make_valid()
        for _ in range(3):
            sensor.step(0.0)
        assert io.frames == [("alpha", "cam", "cam_optical_frame", 0)]

        sensor.step(0.0)
        assert render_product.updates == [True, False]

        for _ in range(3):
            sensor.step(1.0 / _FPS)
        assert io.frames == [("alpha", "cam", "cam_optical_frame", 0), ("alpha", "cam", "cam_optical_frame", 1)]
        assert render_product.updates == [True, False, True, False]

    def test_deadline_during_capture_does_not_double_arm(self):
        sensor, _annotator, render_product, _io = _sensor()

        sensor.step(0.0)
        sensor.step(1.0 / _FPS)
        sensor.step(2.0 / _FPS)
        assert render_product.updates == [True]
        assert sensor._warming | sensor._armed == {"cam"}

    def test_persistent_failure_raises_at_bound(self):
        sensor, _annotator, _render_product, _io = _sensor()

        sensor.step(0.0)
        sensor.step(0.0)
        with pytest.raises(RuntimeError, match="consecutive reads"):
            for _ in range(_MAX_CAPTURE_FAILURES):
                sensor.step(0.0)

    def test_transport_drops_are_not_renderer_failures(self):
        """A publish the transport drops is a consumer falling behind, not a
        renderer that disagrees with the config. Counting drops toward the bound
        would raise "renderer output and camera config disagree" at a camera
        whose renderer and config are both correct, and would hold it armed so
        it renders every update while the machine is already late."""
        sensor, annotator, render_product, io = _sensor()
        annotator.make_valid()
        io.delivers = False

        # Well past the bound: if a drop counted, this would raise.
        for frame in range(1, _MAX_CAPTURE_FAILURES + 11):
            sensor.step(frame / _FPS)

        assert sensor._capture_failures["cam"] == 0
        assert io.frames, "frames were rendered and offered to the transport"
        # The camera arms and disarms once per paced cycle. Treating a drop as a
        # failed read skips the disarm, which leaves the render product enabled
        # forever; the repeated False entries are that disarm still happening.
        assert render_product.updates.count(False) > 1

    def test_success_resets_the_failure_count(self):
        sensor, annotator, _render_product, _io = _sensor()
        for _ in range(4):
            sensor.step(0.0)
        assert sensor._capture_failures["cam"] > 0

        annotator.make_valid()
        sensor.step(0.0)
        assert sensor._capture_failures["cam"] == 0


# The engine time one loop of the launcher advances: one step of Isaac's
# fixed-step timeline, which runs at real time under the node's 60 Hz loop
# while no camera renders.
_LOOP_ENGINE_S = 1.0 / 60.0
# A loop on the wall clock longer than a 15 Hz frame's 66.7 ms: the median
# update Isaac measured with four 15 Hz cameras rendering in one update.
_SLOW_LOOP_WALL_S = 0.112


class TestPacedOnTheEngineClock:
    """A camera's frames and stream info are due on the engine clock."""

    def test_slow_loops_arm_each_camera_once_a_period_of_engine_time(self, monkeypatch):
        # The wall clock, on which each loop takes _SLOW_LOOP_WALL_S.
        wall = {"now_s": 0.0}
        monkeypatch.setattr(time, "monotonic", lambda: wall["now_s"])
        cameras = [_camera(f"cam{index}", fps=15) for index in range(4)]
        sensor, annotators, render_products, io = _rig(*cameras)
        for annotator in annotators.values():
            annotator.make_valid()

        # One simulated second.
        armed_on = {camera.name: [] for camera in cameras}
        for loop in range(60):
            arms_before = {name: product.updates.count(True) for name, product in render_products.items()}
            sensor.step(loop * _LOOP_ENGINE_S)
            wall["now_s"] += _SLOW_LOOP_WALL_S
            for name, product in render_products.items():
                if product.updates.count(True) > arms_before[name]:
                    armed_on[name].append(loop)

        # Every 4th loop is a 15 Hz camera's period of engine time.
        assert armed_on == {camera.name: list(range(0, 60, 4)) for camera in cameras}
        assert Counter(name for _, name, _, _ in io.frames) == {camera.name: 15 for camera in cameras}
        assert Counter(name for _, name, *_ in io.infos) == {camera.name: 1 for camera in cameras}


class TestReadBySomething:
    """A camera renders and is described only while something reads it,
    whatever the cameras beside it do."""

    def _step(self, sensor, io, second):
        """One second of steps: the cameras that rendered over it and those
        described."""
        io.infos.clear()
        io.geometries.clear()
        frames = len(io.frames)
        for tick in range(3 * _FPS):
            sensor.step(second + tick / (3 * _FPS))
        described = {name for _, name, *_ in io.infos + io.geometries}
        return {name for _, name, *_ in io.frames[frames:]}, described

    def test_a_camera_starts_with_its_first_reader_and_stops_as_the_last_one_leaves(self):
        sensor, annotators, render_products, io = _rig(_camera("wrist"), _camera("chest"))
        for annotator in annotators.values():
            annotator.make_valid()

        io.unread = {"wrist", "chest"}
        assert self._step(sensor, io, 1) == (set(), set())
        assert [product.updates for product in render_products.values()] == [[], []]

        io.unread = {"wrist"}
        assert self._step(sensor, io, 2) == ({"chest"}, {"chest"})
        assert render_products["wrist"].updates == []

        io.unread = set()
        assert self._step(sensor, io, 3) == ({"wrist", "chest"}, {"wrist", "chest"})

        io.unread = {"chest"}
        assert self._step(sensor, io, 4) == ({"wrist"}, {"wrist"})
        assert render_products["chest"].updates[-1] is False

    @pytest.mark.parametrize("steps_into_the_capture", [1, 2])
    def test_a_camera_whose_last_reader_leaves_in_its_capture_stops_rendering(
        self, steps_into_the_capture
    ):
        sensor, annotator, render_product, io = _sensor()
        for _ in range(steps_into_the_capture):
            sensor.step(0.0)
        assert render_product.updates == [True]

        io.unread = {"cam"}
        annotator.make_valid()
        sensor.step(0.0)

        assert render_product.updates == [True, False]
        assert sensor._armed == set() and sensor._warming == set()
        assert io.frames == []

    def test_a_reader_that_comes_back_finds_no_failed_read_counted(self):
        sensor, _annotator, _render_product, io = _sensor()
        for _ in range(4):
            sensor.step(0.0)
        assert sensor._capture_failures["cam"] > 0

        io.unread = {"cam"}
        sensor.step(0.0)

        assert sensor._capture_failures["cam"] == 0


class TestUnthrottled:
    def test_due_captures_immediately_without_arming(self):
        sensor, annotator, render_product, io = _sensor(throttled=False)
        annotator.make_valid()

        sensor.step(0.0)
        assert io.frames == [("alpha", "cam", "cam_optical_frame", 0)]
        assert render_product.updates == []
        assert sensor._armed == set() and sensor._warming == set()


class TestRgbdCapture:
    def test_throttled_cycle_publishes_subsampled_depth(self):
        camera = _camera("rgbd", depth=_HALF_RESOLUTION_DEPTH)
        io = FakeIO()
        sensor = IsaacCameraSensor("alpha", "/World/alpha", _known(camera), io, RenderProducts())
        color = FakeAnnotator()
        color.make_valid()
        depth = FakeAnnotator()
        depth.data = np.full((_HEIGHT, _WIDTH), 0.5, dtype=np.float32)
        render_product = FakeRenderProduct()
        sensor._annotators[("rgbd", "color")] = color
        sensor._annotators[("rgbd", "depth")] = depth
        sensor._render_products[("rgbd", "color")] = render_product
        sensor._ready = True
        sensor._throttled = True

        for _ in range(3):
            sensor.step(0.0)
        assert io.frames == [("alpha", "rgbd", "rgbd_optical_frame", 0)]
        assert render_product.updates == [True, False]
        (_, _, _, payload) = io.depth_payloads[0]
        assert len(payload) == (_WIDTH // 2) * (_HEIGHT // 2) * 2


class TestTeardown:
    def test_its_render_products_stop_and_go_back_for_the_next_rig_of_their_size(self):
        sensor, annotators, render_products, _io = _rig(_camera("left"), _camera("right"))

        sensor.teardown()

        assert not any(annotator.attached for annotator in annotators.values())
        assert [product.updates for product in render_products.values()] == [[False], [False]]
        lent = [sensor._products.lend(f"/World/bravo/{side}", (_WIDTH, _HEIGHT)) for side in "ab"]
        assert {id(product) for product in lent} == {
            id(product) for product in render_products.values()
        }


class TestGeometry:
    def test_geometry_goes_out_with_the_stream_info(self):
        sensor, _, _, io = _sensor()
        sensor.step(0.0)
        assert len(io.infos) == 1
        assert io.geometries == [("alpha", "cam", pinhole(60.0, _WIDTH, _HEIGHT))]

    def test_an_rgbd_cameras_depth_grid_is_a_centred_pinhole(self):
        camera = _camera("rgbd", depth=_HALF_RESOLUTION_DEPTH)
        io = FakeIO()
        sensor = IsaacCameraSensor("alpha", "/World/alpha", _known(camera), io, RenderProducts())

        sensor._publish_geometry(camera)

        color = pinhole(60.0, _WIDTH, _HEIGHT)
        depth = pinhole(60.0, _WIDTH // 2, _HEIGHT // 2)
        assert io.geometries == [
            (
                "alpha", "rgbd", color, depth, "z", 0.1, 1.0, "depth_to_color", "rgbd_optical_frame",
                DEPTH_TO_COLOR,
            )
        ]
        # The same field of view at the depth stream's size, centred.
        assert depth.fx == pytest.approx(color.fx / 2)
        assert (depth.cx, depth.cy) == ((_WIDTH // 2 - 1) / 2, (_HEIGHT // 2 - 1) / 2)


class TestWhereAModelsCamerasHang:
    """Against real USD: a camera hangs from the prim its parent link is in
    its own model's stage, under its own robot's prim."""

    @pytest.fixture(autouse=True)
    def _usd(self):
        pytest.importorskip("pxr", reason="USD Python wheels are unavailable on this platform")

    @staticmethod
    def _stage(*link_paths):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateInMemory()
        for path in link_paths:
            UsdGeom.Xform.Define(stage, path)
        return stage

    @staticmethod
    def _hang(stage, root: str, known):
        sensor = IsaacCameraSensor("charlo", root, known, FakeIO(), RenderProducts())
        return [
            sensor._define_camera_prim(stage, stage.GetPrimAtPath(root), camera)
            for camera in known.entry.cameras
        ]

    def test_each_picture_names_the_optical_frame_the_robots_description_gives_its_camera(self):
        so101 = _world.known("so101")
        sensor = IsaacCameraSensor("charlo", "/World/charlo", so101, FakeIO(), RenderProducts())
        annotator = FakeAnnotator()
        annotator.data = np.ones((so101.entry.cameras[0].height, so101.entry.cameras[0].width, 4), dtype=np.uint8)
        sensor._annotators[("wrist", "color")] = annotator
        sensor._ready = True

        sensor.step(0.0)

        (described,) = robot_description_py.model("so101").description().cameras
        assert sensor._io.frames == [("charlo", "wrist", described.frame, 0)]

    def test_the_rig_is_the_cameras_of_the_robots_own_model(self):
        so101 = _world.known("so101")
        sensor = IsaacCameraSensor("charlo", "/World/charlo", so101, FakeIO(), RenderProducts())
        assert list(sensor._cameras) == ["wrist"]

        openarm = _world.known("openarm_v2")
        sensor = IsaacCameraSensor("alpha", "/World/alpha", openarm, FakeIO(), RenderProducts())
        assert list(sensor._cameras) == ["wrist_left", "wrist_right", "chest"]

    def test_an_so101s_wrist_camera_hangs_from_its_own_gripper_link(self):
        from pxr import UsdGeom

        # An OpenArm stands beside it, and another SO-101 with the same links.
        stage = self._stage(
            "/World/alpha/openarm_body_link0",
            "/World/bravo/gripper_link",
            "/World/charlo/gripper_link",
        )
        so101 = _world.known("so101")

        assert self._hang(stage, "/World/charlo", so101) == ["/World/charlo/gripper_link/wrist"]

        camera = stage.GetPrimAtPath("/World/charlo/gripper_link/wrist")
        assert camera.IsA(UsdGeom.Camera)
        (wrist,) = _world.known("so101").entry.cameras
        translate, _orient = UsdGeom.Xformable(camera).GetOrderedXformOps()
        assert tuple(translate.Get()) == pytest.approx(wrist.pos)
        assert not stage.GetPrimAtPath("/World/bravo/gripper_link/wrist").IsValid()

    def test_an_openarm_v2s_cameras_hang_from_its_wrists_and_its_pedestal(self):
        stage = self._stage(
            "/World/alpha/openarm_body_link0",
            "/World/alpha/openarm_left_ee_base_link",
            "/World/alpha/openarm_right_ee_base_link",
        )
        openarm = _world.known("openarm_v2")

        assert self._hang(stage, "/World/alpha", openarm) == [
            "/World/alpha/openarm_left_ee_base_link/wrist_left",
            "/World/alpha/openarm_right_ee_base_link/wrist_right",
            "/World/alpha/openarm_body_link0/chest",
        ]

    def test_a_link_hangs_from_the_prim_its_models_entry_maps_it_to(self):
        stage = self._stage("/World/charlo/gripper")
        (wrist,) = _world.known("so101").entry.cameras
        known = _known(wrist, link_prims={"gripper_link": "gripper"})

        assert self._hang(stage, "/World/charlo", known) == ["/World/charlo/gripper/wrist"]

    def test_a_parent_link_the_robots_stage_lacks_is_refused_with_what_it_has(self):
        stage = self._stage("/World/charlo/shoulder_link")
        so101 = _world.known("so101")

        with pytest.raises(RuntimeError) as refused:
            self._hang(stage, "/World/charlo", so101)

        message = str(refused.value)
        assert "camera 'wrist' parent link 'gripper_link' is not under /World/charlo as 'gripper_link'" in message
        assert "shoulder_link" in message
