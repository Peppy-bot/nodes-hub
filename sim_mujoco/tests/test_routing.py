"""Which robot, limb and base a pair names, which robot and sensor an
endpoint is, and what that decides.

Every robot's limbs reach the engine on two pairing slots and its base on a
third, each holding any number of pairs: the copy a pair carries is the robot
that attached under that name, and the link it comes from on the robot's side
is its limb or its base. Its cameras and lidars are endpoints on three more
slots. These cover a setpoint arriving on a pair, a state published back on
one, what a robot holds, and a frame or a scan published at an endpoint.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from robot_description_py import model as bundled
from sim_robot_core.cameras import DEPTH_TO_COLOR, pinhole
from sim_robot_core.models import shipped_entry
from sim_robot_core.object_state import RobotRecord
from sim_robot_core.pairs import Held
from sim_robot_core.registry import Caller, Registry
from sim_robot_core.setpoints import MAX_VALUE, GripperSetpoint, JointSetpoint

import runtime_fakes
from runtime_fakes import EndpointName, MessageDepthToColor, member, pair, queue, topic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import sim_topics  # noqa: E402  (needs the runtime fakes)

# One backbone leads every limb pair of its robot, each from the link named
# after the limb.
ALPHA_LEFT_ARM = member("alpha_backbone_inst", "left_arm", "alpha")
ALPHA_RIGHT_ARM = member("alpha_backbone_inst", "right_arm", "alpha")
ALPHA_LEFT_GRIPPER = member("alpha_backbone_inst", "left_gripper", "alpha")
ALPHA_RIGHT_GRIPPER = member("alpha_backbone_inst", "right_gripper", "alpha")
BRAVO_LEFT_ARM = member("bravo_backbone_inst", "left_arm", "bravo")
CHARLO_ARM = member("charlo_backbone_inst", "arm", "charlo")
CHARLO_GRIPPER = member("charlo_backbone_inst", "gripper", "charlo")
# A camera is an endpoint of the engine, named after its robot and itself.
ALPHA_WRIST_LEFT = EndpointName("rgb_cameras", "alpha", "wrist_left")
ALPHA_WRIST_RIGHT = EndpointName("rgb_cameras", "alpha", "wrist_right")
ALPHA_CHEST = EndpointName("rgbd_cameras", "alpha", "chest")
CHARLO_WRIST = EndpointName("rgb_cameras", "charlo", "wrist")
# A base node leads its robot's wheels from the link named after the base.
INDIA_BASE = member("india_base_inst", "base", "india")
# A lidar is an endpoint of the engine, named after its robot and itself.
INDIA_LIDAR = EndpointName("lidars", "india", "lidar")
# An OpenArm's arm moves seven joints.
OPENARM_ARM = 7


@pytest.fixture(name="scene")
def scene_fixture():
    runtime_fakes.reset()
    loop = asyncio.new_event_loop()
    robots = Registry()
    runner = runtime_fakes.NodeRunner()
    io = sim_topics.SimTopicIO(node_runner=runner, loop=loop, robots=robots, renders=True)
    yield SimpleNamespace(io=io, robots=robots, loop=loop, runner=runner)
    loop.close()


def _admit(scene, name: str, model: str) -> None:
    entry = shipped_entry(model, bundled(model).description())
    scene.robots.admit(name, entry, Caller("sim16", f"{name}_init"))


def _offer(scene, name: str) -> None:
    """Offers the cameras and lidars of a robot admitted before."""
    scene.loop.run_until_complete(scene.io.offer_sensors(scene.robots.of_name(name)))


def _withdraw(scene, name: str) -> None:
    """Takes the cameras and lidars of a robot out, to the end of their
    endpoints."""

    async def leave() -> None:
        scene.io.withdraw_sensors(scene.robots.of_name(name))
        await _drain()

    scene.loop.run_until_complete(leave())


def _arm_setpoint(sender, positions, velocities=(), timestamp=0.0):
    return sender.info, SimpleNamespace(
        positions=list(positions), velocities=list(velocities), timestamp=timestamp
    )


def _arm(positions, velocities=()) -> JointSetpoint:
    """The setpoint the engine takes from these positions and velocities."""
    return JointSetpoint(positions=tuple(positions), velocities=tuple(velocities))


def _gripper_setpoint(sender, opening, max_effort=0.0):
    return sender.info, SimpleNamespace(opening=opening, max_effort=max_effort)


async def _drain(loop_turns: int = 10) -> None:
    """Let scheduled callbacks and done-callbacks run: pure scheduling, no
    wall-clock dependence."""
    for _ in range(loop_turns):
        await asyncio.sleep(0)


def _serve(scene, arms=(), grippers=(), bases=()) -> None:
    """Starts the transport with these setpoints queued on the two limb
    slots and the base slot, waits until each consume task took every
    arrival of its subscription, and stops the service that runs for the
    node's life."""
    ended = [
        queue("arms", "joint_setpoints", arms),
        queue("grippers", "gripper_setpoints", grippers),
        queue("bases", "joint_setpoints", bases),
    ]

    async def serve() -> None:
        await scene.io.start()
        await asyncio.gather(*(event.wait() for event in ended))
        await scene.io.stop()

    scene.loop.run_until_complete(serve())


def _publishes(scene) -> None:
    """Runs what the physics and render threads handed to the node loop."""
    scene.loop.run_until_complete(_drain())


def _sent(slot: str, name: str) -> list:
    return topic(slot, name).publisher.sent


class TestWhichRobotAPairBelongsTo:
    def test_a_pair_belongs_to_the_copy_it_carries(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "bravo", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM, BRAVO_LEFT_ARM)

        _serve(
            scene,
            arms=[
                _arm_setpoint(BRAVO_LEFT_ARM, [0.9] * OPENARM_ARM),
                _arm_setpoint(ALPHA_LEFT_ARM, [0.5] * OPENARM_ARM),
            ],
        )

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([0.5] * OPENARM_ARM)
        assert scene.io.setpoints.arm("bravo", "left_arm") == _arm([0.9] * OPENARM_ARM)

    def test_a_pair_with_no_copy_belongs_to_the_only_robot_in_the_scene(self, scene):
        _admit(scene, "solo", "so101")
        backbone = member("backbone_inst", "arm", None)
        pair("arms", backbone)

        _serve(scene, arms=[_arm_setpoint(backbone, [0.1] * 5)])

        assert scene.io.setpoints.arm("solo", "arm") == _arm([0.1] * 5)
        assert scene.io.held_by("solo") == Held(arms=frozenset({"arm"}))

    def test_a_pair_with_no_copy_names_no_robot_in_a_fleet(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "bravo", "openarm_v2")
        backbone = member("backbone_inst", "left_arm", None)
        pair("arms", backbone)

        _serve(scene, arms=[_arm_setpoint(backbone, [0.5] * OPENARM_ARM)])

        for robot in ("alpha", "bravo"):
            assert scene.io.setpoints.arm(robot, "left_arm") is None
            assert scene.io.held_by(robot).is_empty()

    def test_a_peer_the_slot_does_not_hold_belongs_to_no_robot(self, scene):
        _admit(scene, "alpha", "openarm_v2")

        _serve(scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, [0.5] * OPENARM_ARM)])

        assert scene.io.setpoints.arm("alpha", "left_arm") is None


class TestLimbsOfOneSlot:
    def test_each_arm_of_one_backbone_takes_its_own_setpoint(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM, ALPHA_RIGHT_ARM)

        _serve(
            scene,
            arms=[
                _arm_setpoint(ALPHA_LEFT_ARM, [0.1] * 7, [1.0] * 7),
                _arm_setpoint(ALPHA_RIGHT_ARM, [0.2] * 7, [2.0] * 7),
            ],
        )

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([0.1] * 7, [1.0] * 7)
        assert scene.io.setpoints.arm("alpha", "right_arm") == _arm([0.2] * 7, [2.0] * 7)

    def test_each_arms_state_goes_back_to_the_peer_of_the_same_limb_only(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM, ALPHA_RIGHT_ARM)
        _serve(scene)

        scene.io.publish_arm_states("alpha", "left_arm", [0.1] * 7, [1.0] * 7)
        scene.io.publish_arm_states("alpha", "right_arm", [0.2] * 7, [2.0] * 7)
        _publishes(scene)

        # The engine measures no joint torques, so efforts ride empty.
        assert _sent("arms", "joint_states") == [
            (ALPHA_LEFT_ARM.info, (0.0, [0.1] * 7, [1.0] * 7, [])),
            (ALPHA_RIGHT_ARM.info, (0.0, [0.2] * 7, [2.0] * 7, [])),
        ]

    def test_each_gripper_of_one_backbone_is_driven_and_answered_on_its_own_pair(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("grippers", ALPHA_LEFT_GRIPPER, ALPHA_RIGHT_GRIPPER)

        _serve(
            scene,
            grippers=[
                _gripper_setpoint(ALPHA_RIGHT_GRIPPER, 0.75, max_effort=4.0),
                _gripper_setpoint(ALPHA_LEFT_GRIPPER, 0.25),
            ],
        )
        scene.io.publish_gripper_states("alpha", "right_gripper", 0.7)
        _publishes(scene)

        assert scene.io.setpoints.gripper("alpha", "left_gripper") == GripperSetpoint(0.25, 0.0)
        assert scene.io.setpoints.gripper("alpha", "right_gripper") == GripperSetpoint(0.75, 4.0)
        assert _sent("grippers", "gripper_states") == [
            (ALPHA_RIGHT_GRIPPER.info, (0.0, 0.7, 0.0, 0.0))
        ]

    def test_a_limb_the_robot_holds_no_pair_for_publishes_nothing(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)
        _serve(scene)

        scene.io.publish_arm_states("alpha", "right_arm", [0.2] * 7, [0.0] * 7)
        _publishes(scene)

        assert _sent("arms", "joint_states") == []

    def test_a_state_whose_pair_ended_before_its_publish_is_dropped(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)
        _serve(scene)

        scene.io.publish_arm_states("alpha", "left_arm", [0.1] * 7, [0.0] * 7)
        pair("arms")
        _publishes(scene)

        assert _sent("arms", "joint_states") == []


class TestRobotsOfDifferentModels:
    @pytest.fixture(name="fleet")
    def fleet_fixture(self, scene):
        """An OpenArm and an SO-101 on the same slots."""
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "charlo", "so101")
        pair("arms", ALPHA_LEFT_ARM, ALPHA_RIGHT_ARM, CHARLO_ARM)
        pair("grippers", ALPHA_LEFT_GRIPPER, ALPHA_RIGHT_GRIPPER, CHARLO_GRIPPER)
        return scene

    def test_each_robots_setpoints_reach_its_own_limbs(self, fleet):
        _serve(
            fleet,
            arms=[
                _arm_setpoint(CHARLO_ARM, [0.3] * 5),
                _arm_setpoint(ALPHA_LEFT_ARM, [0.1] * 7),
            ],
            grippers=[_gripper_setpoint(CHARLO_GRIPPER, 1.0)],
        )

        assert fleet.io.setpoints.arm("charlo", "arm") == _arm([0.3] * 5)
        assert fleet.io.setpoints.gripper("charlo", "gripper") == GripperSetpoint(1.0, 0.0)
        assert fleet.io.setpoints.arm("alpha", "left_arm") == _arm([0.1] * 7)
        # A limb belongs to the robot that names it: neither answers to the
        # other's.
        assert fleet.io.setpoints.arm("alpha", "arm") is None
        assert fleet.io.setpoints.arm("charlo", "left_arm") is None
        assert fleet.io.setpoints.gripper("alpha", "gripper") is None

    def test_each_robots_state_goes_back_on_its_own_pairs(self, fleet):
        _serve(fleet)

        fleet.io.publish_arm_states("charlo", "arm", [0.3] * 5, [0.0] * 5)
        fleet.io.publish_gripper_states("charlo", "gripper", 0.5)
        fleet.io.publish_arm_states("alpha", "right_arm", [0.2] * 7, [0.0] * 7)
        _publishes(fleet)

        assert _sent("arms", "joint_states") == [
            (CHARLO_ARM.info, (0.0, [0.3] * 5, [0.0] * 5, [])),
            (ALPHA_RIGHT_ARM.info, (0.0, [0.2] * 7, [0.0] * 7, [])),
        ]
        assert _sent("grippers", "gripper_states") == [(CHARLO_GRIPPER.info, (0.0, 0.5, 0.0, 0.0))]

    def test_each_robot_holds_its_own_pairs(self, fleet):
        assert fleet.io.held_by("charlo") == Held(
            arms=frozenset({"arm"}), grippers=frozenset({"gripper"})
        )
        assert fleet.io.held_by("alpha") == Held(
            arms=frozenset({"left_arm", "right_arm"}),
            grippers=frozenset({"left_gripper", "right_gripper"}),
        )
        assert fleet.io.held_by("bravo").is_empty()


def _wrist_frame(scene, robot: str, data: bytes) -> bool:
    """Publishes one picture of an SO-101's wrist camera."""
    return scene.io.publish_color_frame(
        robot, "wrist", 1.0, "wrist_optical_frame", 0, "rgb8", 4, 2, data
    )


class TestCameras:
    @pytest.fixture(name="rig")
    def rig_fixture(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "charlo", "so101")
        _offer(scene, "alpha")
        _offer(scene, "charlo")
        return scene

    def test_a_color_frame_goes_out_at_its_cameras_endpoint(self, rig):
        assert rig.io.publish_color_frame("charlo", "wrist", 1.5, "wrist_optical_frame", 7, "rgb8", 4, 2, b"wrist")
        _publishes(rig)

        ((name, payload),) = _sent("rgb_cameras", "video_stream")
        header, *frame = payload
        assert name == CHARLO_WRIST
        assert (header.timestamp, header.frame, header.capture_index) == (
            1.5,
            "wrist_optical_frame",
            7,
        )
        assert frame == ["rgb8", 4, 2, b"wrist"]

    def test_a_color_stream_is_described_at_its_own_endpoint(self, rig):
        rig.io.publish_color_stream_info("alpha", "wrist_right", 960, 600, 15, "rgb8")
        _publishes(rig)

        assert _sent("rgb_cameras", "stream_info") == [
            (ALPHA_WRIST_RIGHT, (960, 600, 15, "rgb8"))
        ]

    def test_an_rgbd_capture_goes_out_whole_at_one_endpoint(self, rig):
        assert rig.io.publish_rgbd_frames(
            "alpha",
            "chest",
            2.5,
            "chest_optical_frame",
            3,
            "depth_to_color",
            ("rgb8", 4, 2, b"color"),
            ("z16", 2, 1, b"depth"),
        )
        rig.io.publish_rgbd_stream_info("alpha", "chest", 4, 2, 15, "rgb8", 2, 1, "z16", 0.001)
        _publishes(rig)

        ((color_name, color),) = _sent("rgbd_cameras", "video_stream")
        ((depth_name, depth),) = _sent("rgbd_cameras", "depth_stream")
        assert color_name == depth_name == ALPHA_CHEST
        for header in (color[0], depth[0]):
            assert (header.timestamp, header.frame, header.capture_index, header.align_mode) == (
                2.5,
                "chest_optical_frame",
                3,
                "depth_to_color",
            )
        assert list(color[1:]) == ["rgb8", 4, 2, b"color"]
        assert list(depth[1:]) == ["z16", 2, 1, b"depth"]
        assert _sent("rgbd_cameras", "stream_info") == [
            (ALPHA_CHEST, (4, 2, 15, "rgb8", 2, 1, "z16", 0.001))
        ]
        assert _sent("rgb_cameras", "video_stream") == []

    def test_an_rgbd_geometry_gives_the_depth_to_color_pose_with_no_timestamp(self, rig):
        rig.io.publish_rgbd_geometry(
            "alpha",
            "chest",
            pinhole(58.0, 4, 2),
            pinhole(58.0, 2, 1),
            "z",
            0.1,
            10.0,
            "depth_to_color",
            "chest_optical_frame",
            DEPTH_TO_COLOR,
        )
        _publishes(rig)

        ((name, geometry),) = _sent("rgbd_cameras", "geometry")
        assert name == ALPHA_CHEST
        assert geometry.depth_to_color == MessageDepthToColor(
            frame="chest_optical_frame",
            position=[0.0, 0.0, 0.0],
            orientation=[0.0, 0.0, 0.0, 1.0],
        )

    def test_a_camera_is_its_robots_on_the_slot_of_its_kind(self, rig):
        """A camera its robot lacks is published nowhere: another robot's
        camera of the same slot does not stand in, and neither does the same
        robot's camera on the other slot."""
        assert not rig.io.publish_color_frame("charlo", "wrist_left", 1.0, "wrist_left_optical_frame", 0, "rgb8", 4, 2, b"")
        assert not rig.io.publish_color_frame("alpha", "wrist", 1.0, "wrist_optical_frame", 0, "rgb8", 4, 2, b"")
        assert not rig.io.publish_color_frame("alpha", "chest", 1.0, "chest_optical_frame", 0, "rgb8", 4, 2, b"")
        _publishes(rig)

        assert _sent("rgb_cameras", "video_stream") == []

    def test_a_frame_behind_one_still_in_flight_is_dropped_for_that_camera_alone(self, rig):
        assert rig.io.publish_color_frame("alpha", "wrist_left", 1.0, "wrist_left_optical_frame", 0, "rgb8", 4, 2, b"first")
        # The loop has not run, so the first frame is still in flight.
        assert not rig.io.publish_color_frame("alpha", "wrist_left", 1.1, "wrist_left_optical_frame", 1, "rgb8", 4, 2, b"second")
        assert rig.io.publish_color_frame("alpha", "wrist_right", 1.1, "wrist_right_optical_frame", 0, "rgb8", 4, 2, b"other")
        _publishes(rig)

        assert rig.io.publish_color_frame("alpha", "wrist_left", 1.2, "wrist_left_optical_frame", 2, "rgb8", 4, 2, b"third")
        _publishes(rig)
        delivered = [(name, payload[-1]) for name, payload in _sent("rgb_cameras", "video_stream")]
        assert delivered == [
            (ALPHA_WRIST_LEFT, b"first"),
            (ALPHA_WRIST_RIGHT, b"other"),
            (ALPHA_WRIST_LEFT, b"third"),
        ]

    def test_a_frame_of_a_robot_that_left_is_published_nowhere(self, rig, caplog):
        """Neither the frame on its way as its endpoints end, which is no
        failure to report, nor any later one. The robot that comes back under
        its name films at endpoints of its own."""

        async def leave_with_a_frame_on_its_way() -> None:
            assert _wrist_frame(rig, "charlo", b"on its way")
            rig.io.withdraw_sensors(rig.robots.of_name("charlo"))
            await _drain()

        rig.loop.run_until_complete(leave_with_a_frame_on_its_way())
        assert not _wrist_frame(rig, "charlo", b"late")
        _publishes(rig)
        assert _sent("rgb_cameras", "video_stream") == []
        assert caplog.messages == []

        _offer(rig, "charlo")
        assert _wrist_frame(rig, "charlo", b"back")
        _publishes(rig)
        ((name, payload),) = _sent("rgb_cameras", "video_stream")
        assert (name, payload[-1]) == (CHARLO_WRIST, b"back")

    def test_a_camera_is_linked_on_its_own(self, rig):
        """Neither the same camera of another robot nor another camera of the
        same robot is linked with it."""
        cameras = {
            (robot.name, camera.name): camera
            for robot in rig.robots.robots()
            for camera in robot.entry.cameras
        }

        def linked() -> set:
            return {key for key, camera in cameras.items() if rig.io.camera_linked(key[0], camera)}

        assert linked() == set()
        rig.runner.link("rgb_cameras", "alpha", "wrist_left")
        rig.runner.link("rgbd_cameras", "alpha", "chest")
        assert linked() == {("alpha", "wrist_left"), ("alpha", "chest")}
        rig.runner.link("rgb_cameras", "alpha", "wrist_left", linked=False)
        assert linked() == {("alpha", "chest")}
        _withdraw(rig, "alpha")
        assert linked() == set()

    def test_an_engine_that_renders_no_camera_offers_none(self, scene):
        _admit(scene, "delta", "botshare_base")
        io = sim_topics.SimTopicIO(
            node_runner=scene.runner, loop=scene.loop, robots=scene.robots, renders=False
        )

        scene.loop.run_until_complete(io.offer_sensors(scene.robots.of_name("delta")))

        group = scene.runner.groups["delta"]
        assert group.offered
        assert [endpoint.name for endpoint in group.endpoints()] == [
            EndpointName("lidars", "delta", "lidar")
        ]


class TestLidars:
    @pytest.fixture(name="bases")
    def bases_fixture(self, scene):
        """Two botshare bases, india's lidar offered and juliet's not yet."""
        _admit(scene, "india", "botshare_base")
        _admit(scene, "juliet", "botshare_base")
        _offer(scene, "india")
        return scene

    @staticmethod
    def _lidar(scene, robot: str):
        (lidar,) = scene.robots.of_name(robot).entry.lidars
        return lidar

    def test_a_scan_goes_out_at_its_lidars_endpoint_naming_its_frame(self, bases):
        lidar = self._lidar(bases, "india")
        assert bases.io.publish_scan("india", lidar, 1.5, 7, [2.0, 10000.0, 0.0])
        _publishes(bases)

        ((name, payload),) = _sent("lidars", "scan_stream")
        header, *scan = payload
        assert name == INDIA_LIDAR
        assert (header.timestamp, header.frame, header.capture_index) == (1.5, "lidar_frame", 7)
        assert scan == [
            lidar.sweep.min_angle_rad,
            lidar.sweep.angle_increment_rad,
            lidar.time_increment_s,
            lidar.min_range_m,
            lidar.max_range_m,
            [2.0, 10000.0, 0.0],
            [],
        ]

    def test_a_lidar_is_its_robots_on_the_lidar_slot(self, bases):
        """The lidar of a robot that offers none is read by nobody and
        published nowhere: another robot's does not stand in."""
        assert not bases.io.lidar_linked("india", "lidar")
        bases.runner.link("lidars", "india", "lidar")
        assert bases.io.lidar_linked("india", "lidar")
        assert not bases.io.lidar_linked("juliet", "lidar")
        assert not bases.io.publish_scan("juliet", self._lidar(bases, "juliet"), 1.5, 0, [2.0])
        _publishes(bases)

        assert _sent("lidars", "scan_stream") == []

    def test_a_scan_behind_one_still_in_flight_is_dropped(self, bases):
        lidar = self._lidar(bases, "india")
        assert bases.io.publish_scan("india", lidar, 1.0, 0, [1.0])
        # The loop has not run, so the first scan is still in flight.
        assert not bases.io.publish_scan("india", lidar, 1.1, 1, [1.1])
        _publishes(bases)
        assert bases.io.publish_scan("india", lidar, 1.2, 2, [1.2])
        _publishes(bases)

        assert [payload[0].capture_index for _, payload in _sent("lidars", "scan_stream")] == [0, 2]


class TestSetpoints:
    def test_the_latest_setpoint_of_a_limb_wins(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)

        _serve(
            scene,
            arms=[
                _arm_setpoint(ALPHA_LEFT_ARM, [0.1] * OPENARM_ARM),
                _arm_setpoint(ALPHA_LEFT_ARM, [0.4] * OPENARM_ARM),
            ],
        )

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([0.4] * OPENARM_ARM)

    @pytest.mark.parametrize(
        ("positions", "velocities"),
        [
            ([float("nan")] * OPENARM_ARM, [0.0] * OPENARM_ARM),
            ([0.0] * OPENARM_ARM, [float("inf")] * OPENARM_ARM),
            ([10 * MAX_VALUE] * OPENARM_ARM, []),
            ([0.0] * OPENARM_ARM, [-10 * MAX_VALUE] * OPENARM_ARM),
            ([0.0] * 5, []),
            ([0.0] * OPENARM_ARM, [0.0] * 5),
        ],
    )
    def test_an_arm_setpoint_the_simulation_cannot_hold_never_reaches_the_scene(
        self, scene, positions, velocities
    ):
        """One that is not a number, one past what a simulation holds, and one
        of another joint count than the arm's are dropped as they arrive."""
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)

        _serve(scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, positions, velocities)])

        assert scene.io.setpoints.arm("alpha", "left_arm") is None

    @pytest.mark.parametrize(
        ("opening", "max_effort"),
        [(float("nan"), 0.0), (0.5, float("inf")), (0.5, -1.0)],
    )
    def test_an_unusable_gripper_setpoint_never_reaches_the_scene(self, scene, opening, max_effort):
        _admit(scene, "charlo", "so101")
        pair("grippers", CHARLO_GRIPPER)

        _serve(scene, grippers=[_gripper_setpoint(CHARLO_GRIPPER, opening, max_effort)])

        assert scene.io.setpoints.gripper("charlo", "gripper") is None

    def test_a_robot_that_left_takes_its_setpoints_with_it(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "bravo", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM, BRAVO_LEFT_ARM)
        pair("grippers", ALPHA_LEFT_GRIPPER)
        _serve(
            scene,
            arms=[
                _arm_setpoint(ALPHA_LEFT_ARM, [0.5] * OPENARM_ARM),
                _arm_setpoint(BRAVO_LEFT_ARM, [0.9] * OPENARM_ARM),
            ],
            grippers=[_gripper_setpoint(ALPHA_LEFT_GRIPPER, 0.25)],
        )

        scene.io.setpoints.forget("alpha")

        assert scene.io.setpoints.arm("alpha", "left_arm") is None
        assert scene.io.setpoints.gripper("alpha", "left_gripper") is None
        assert scene.io.setpoints.arm("bravo", "left_arm") == _arm([0.9] * OPENARM_ARM)


class TestTheBase:
    @pytest.mark.parametrize("publisher", [True, False])
    def test_delayed_wheel_rates_expire_on_the_clock_that_stamps_their_state(
        self, scene, monkeypatch, publisher
    ):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        epoch_s = 1_700_000_000
        stamp = 0.0 if publisher else epoch_s + 0.125
        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, -1.0], stamp)])
        io = scene.io
        if publisher:
            io._clock_publisher = object()
        now_ns = epoch_s * 10**9 + 625_000_000
        monkeypatch.setattr(sim_topics.clock, "now_ns", lambda: now_ns)
        assert io.setpoints.base("india", 0.5)[0] is not None
        now_ns += 1
        assert io.setpoints.base("india", 0.500000001 if publisher else 0.5) == (None, True)

    def test_motion_before_the_first_bound_tick_stays_dropped(self, scene, monkeypatch):
        def no_tick():
            raise RuntimeError("no clock tick yet")

        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, 1.0])])
        setpoints = scene.io.setpoints
        monkeypatch.setattr(sim_topics.clock, "now_ns", no_tick)
        assert setpoints.base("india", 0.0) == (None, True)
        monkeypatch.setattr(sim_topics.clock, "now_ns", lambda: 1)
        assert setpoints.base("india", 0.1) == (None, False)

    def test_a_base_setpoint_reaches_the_base_of_the_copy_it_carries(self, scene):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)

        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, 1.5])])

        assert scene.io.setpoints.base("india", 0.0) == (
            JointSetpoint((0.0, 0.0), (1.0, 1.5)), False
        )
        assert scene.io.held_by("india") == Held(bases=frozenset({"base"}))

    @pytest.mark.parametrize(
        ("positions", "velocities"),
        [
            ([0.0], [1.0]),
            ([0.0, 0.0], [1.0]),
            ([0.0, 0.0], []),
            ([0.0, 0.0], [float("nan"), 0.0]),
            ([0.0, 0.0], [0.0, 10 * MAX_VALUE]),
        ],
    )
    def test_a_base_setpoint_the_simulation_cannot_hold_never_reaches_the_wheels(
        self, scene, positions, velocities
    ):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)

        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, positions, velocities)])

        assert scene.io.setpoints.base("india", 0.0) == (None, False)

    def test_a_base_pair_of_a_robot_with_no_base_drives_nothing(self, scene):
        _admit(scene, "charlo", "so101")
        stray = member("charlo_base_inst", "base", "charlo")
        pair("bases", stray)

        _serve(scene, bases=[_arm_setpoint(stray, [0.0, 0.0], [1.0, 1.0])])

        assert scene.io.setpoints.base("charlo", 0.0) == (None, False)

    def test_the_wheels_hold_at_rate_0_once_a_reading_finds_their_pair_gone(self, scene):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, 1.5])])

        scene.io.setpoints.keep_paired_bases()
        assert scene.io.setpoints.base("india", 0.0)[0] is not None
        pair("bases")
        scene.io.setpoints.keep_paired_bases()

        assert scene.io.setpoints.base("india", 0.0) == (None, True)

    def test_a_base_pair_that_comes_back_drives_nothing_until_its_leader_sends(self, scene):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, 1.5])])

        # The base node came back on a pair of its own between two readings.
        back = member("india_base_inst", "base", "india", core_node="sim17")
        pair("bases", back)
        scene.io.setpoints.keep_paired_bases()
        assert scene.io.setpoints.base("india", 0.0) == (None, True)

        _serve(scene, bases=[_arm_setpoint(back, [0.0, 0.0], [0.5, 0.5])])
        scene.io.setpoints.keep_paired_bases()
        assert scene.io.setpoints.base("india", 0.0) == (
            JointSetpoint((0.0, 0.0), (0.5, 0.5)), False
        )

    def test_a_robot_that_left_takes_its_base_setpoint_with_it(self, scene):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        _serve(scene, bases=[_arm_setpoint(INDIA_BASE, [0.0, 0.0], [1.0, 1.5])])

        scene.io.setpoints.forget("india")

        assert scene.io.setpoints.base("india", 0.0) == (None, False)

    def test_the_wheel_state_goes_back_on_the_base_pair_of_its_robot(self, scene):
        _admit(scene, "india", "botshare_base")
        pair("bases", INDIA_BASE)
        _serve(scene)

        scene.io.publish_base_states("india", [0.1, 0.2], [1.0, 1.5])
        _publishes(scene)

        assert _sent("bases", "joint_states") == [(INDIA_BASE.info, (0.0, [0.1, 0.2], [1.0, 1.5], []))]


class TestObjectState:
    """The robots' records, as the bridge captures them on each telemetry
    tick: the stream publishes each capture in world, and get_object_states
    answers the latest one."""

    RECORD = RobotRecord.fixed("alpha", "openarm_v2", (0.0, -1.5, 0.0), (0.0, 0.0, 0.0, 1.0))

    @pytest.fixture(name="standing")
    def standing_fixture(self, scene):
        """alpha, stood: its attach goal reports it standing."""
        _admit(scene, "alpha", "openarm_v2")
        scene.robots.stand("alpha")
        return scene

    def test_a_capture_is_published_in_world_under_its_stamp_with_no_object(self, standing):
        scene = standing
        _serve(scene)

        scene.io.publish_object_states([self.RECORD])
        _publishes(scene)

        stream = sys.modules["peppygen.emitted_topics.objects.object_states"]
        assert stream.publisher.sent == [(None, ("world", 0.0, [], [self.RECORD.fields()]))]

    def test_get_object_states_answers_the_latest_capture(self, standing):
        scene = standing
        _serve(scene)
        scene.io.publish_object_states([])
        scene.io.publish_object_states([self.RECORD])

        answer = scene.io._answer_object_states(None)  # pylint: disable=W0212

        assert (answer.frame, answer.timestamp, answer.objects) == ("world", 0.0, [])
        assert answer.robots == [self.RECORD.fields()]

    def test_a_robot_lists_from_the_feedback_that_reports_it_standing(self, scene):
        """The scene composes a joining robot in before its attach goal
        reports it standing."""
        _admit(scene, "alpha", "openarm_v2")
        _serve(scene)

        scene.io.publish_object_states([self.RECORD])
        assert scene.io._answer_object_states(None).robots == []  # pylint: disable=W0212
        scene.robots.stand("alpha")
        scene.io.publish_object_states([self.RECORD])
        assert scene.io._answer_object_states(None).robots == [self.RECORD.fields()]  # pylint: disable=W0212

    def test_no_capture_yet_is_an_error_reply_and_not_an_empty_scene(self, scene):
        with pytest.raises(runtime_fakes.ServiceFailure) as refusal:
            scene.io._answer_object_states(None)  # pylint: disable=W0212
        assert refusal.value.kind == "precondition_failed"
        assert "MuJoCo has not captured its object state yet" in refusal.value.message
