"""Which robot, limb and base a pair names, which robot and sensor an
endpoint is, and what that decides.

Every robot's limbs reach the engine on two pairing slots and its base on one
more, each holding any number of pairs: the copy a pair carries is the robot
that attached under that name, and the link it comes from on the robot's side
is its limb or its base. Its cameras and lidars are endpoints on three more
slots. These cover a setpoint arriving on a pair, a state published back on
one, what a robot holds, a frame or a scan published at an endpoint, which
robots a rig is rendered for and which lidars are swept.
"""

from __future__ import annotations

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pyjson5
import pytest
from robot_description_py import model as bundled
from sim_robot_core.cameras import DEPTH_TO_COLOR, pinhole
from sim_robot_core.models import shipped_entry
from sim_robot_core.pairs import ARMS, BASES, GRIPPERS, Held
from sim_robot_core.registry import Caller, Registry
from sim_robot_core.sensors import LIDARS, RGB_CAMERAS, RGBD_CAMERAS
from sim_robot_core.setpoints import MAX_VALUE, GripperSetpoint, JointSetpoint

import runtime_fakes
from runtime_fakes import EndpointName, member, pair, topic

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
DELTA_BASE = member("delta_backbone_inst", "base", "delta")
# A lidar is an endpoint of the engine, named after its robot and itself.
DELTA_LIDAR = EndpointName("lidars", "delta", "lidar")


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


def _arm_setpoint(sender, positions, velocities=()):
    return sender.info, SimpleNamespace(positions=list(positions), velocities=list(velocities))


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
    slots and the base slot, and runs each consume task to the end of its
    subscription."""
    topic("arms", "joint_setpoints").arrivals = list(arms)
    topic("grippers", "gripper_setpoints").arrivals = list(grippers)
    topic("bases", "joint_setpoints").arrivals = list(bases)

    async def serve() -> None:
        await scene.io.start()
        await asyncio.gather(*scene.io._tasks)  # pylint: disable=W0212

    scene.loop.run_until_complete(serve())


def _publishes(scene) -> None:
    """Runs what the physics and render threads handed to the node loop."""
    scene.loop.run_until_complete(_drain())


def _sent(slot: str, name: str) -> list:
    return topic(slot, name).publisher.sent


class TestTheNodesSlots:
    @pytest.fixture(name="node")
    def node_fixture(self):
        return pyjson5.loads((Path(__file__).resolve().parents[1] / "peppy.json5").read_text())

    def test_the_node_declares_the_slots_of_every_pair_and_every_sensor(self, node):
        assert node["manifest"]["name"] == "sim_isaac"
        pairings = {
            pairing["link_id"]: (pairing["name"], pairing["role"], pairing["cardinality"])
            for pairing in node["manifest"]["depends_on"]["pairings"]
        }
        assert pairings == {
            ARMS: ("joint_link", "follower", "zero_or_more"),
            GRIPPERS: ("gripper_link", "follower", "zero_or_more"),
            BASES: ("joint_link", "follower", "zero_or_more"),
        }
        named = {
            contract["link_id"]: (contract["name"], contract["cardinality"])
            for contract in node["manifest"]["implements"]
            if "cardinality" in contract
        }
        assert named == {
            RGB_CAMERAS: ("sim_rgb_camera_link", "zero_or_more"),
            RGBD_CAMERAS: ("sim_rgbd_camera_link", "zero_or_more"),
            LIDARS: ("sim_lidar_2d_link", "zero_or_more"),
        }

    def test_the_faked_runtime_carries_the_topics_the_node_declares_on_them(self, node):
        topics = node["interfaces"]["topics"]
        faked = runtime_fakes.PAIRED_TOPICS | runtime_fakes.SENSOR_TOPICS
        declared: dict[str, set] = {}
        for entry in (*topics["emits"], *topics["consumes"]):
            if entry["link_id"] in faked:
                declared.setdefault(entry["link_id"], set()).add(entry["name"])
        assert declared == {slot: set(names) for slot, names in faked.items()}


class TestWhichRobotAPairBelongsTo:
    def test_a_pair_belongs_to_the_copy_it_carries(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        _admit(scene, "bravo", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM, BRAVO_LEFT_ARM)

        _serve(
            scene, arms=[_arm_setpoint(BRAVO_LEFT_ARM, [0.9] * 7), _arm_setpoint(ALPHA_LEFT_ARM, [0.5] * 7)]
        )

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([0.5] * 7)
        assert scene.io.setpoints.arm("bravo", "left_arm") == _arm([0.9] * 7)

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

        _serve(scene, arms=[_arm_setpoint(backbone, [0.5] * 7)])

        for robot in ("alpha", "bravo"):
            assert scene.io.setpoints.arm(robot, "left_arm") is None
            assert scene.io.held_by(robot).is_empty()

    def test_a_peer_the_slot_does_not_hold_belongs_to_no_robot(self, scene):
        _admit(scene, "alpha", "openarm_v2")

        _serve(scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, [0.5] * 7)])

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

    def test_a_rig_is_rendered_for_each_robot_of_which_a_camera_is_read(self, fleet):
        """Whatever its model and whichever slot offers its camera, and for
        no robot that pairs limbs alone."""
        _offer(fleet, "alpha")
        _offer(fleet, "charlo")
        assert fleet.io.filmed_robots() == set()

        fleet.runner.link("rgb_cameras", "charlo", "wrist")
        assert fleet.io.filmed_robots() == {"charlo"}

        fleet.runner.link("rgbd_cameras", "alpha", "chest")
        assert fleet.io.filmed_robots() == {"alpha", "charlo"}

        fleet.runner.link("rgb_cameras", "charlo", "wrist", linked=False)
        assert fleet.io.filmed_robots() == {"alpha"}

    def test_the_cameras_of_a_robot_outside_a_copy_are_named_alone(self, scene):
        entry = shipped_entry("so101", bundled("so101").description())
        scene.robots.admit("init_inst", entry, Caller("sim16", "init_inst"))
        _offer(scene, "init_inst")
        scene.runner.link("rgb_cameras", None, "wrist")

        assert scene.io.filmed_robots() == {"init_inst"}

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
        assert rig.io.publish_color_frame(
            "charlo", "wrist", 1.5, "wrist_optical_frame", 7, "rgb8", 4, 2, b"wrist"
        )
        _publishes(rig)

        ((name, payload),) = _sent("rgb_cameras", "video_stream")
        header, *picture = payload
        assert name == CHARLO_WRIST
        assert vars(header) == {"timestamp": 1.5, "frame": "wrist_optical_frame", "capture_index": 7}
        assert picture == ["rgb8", 4, 2, b"wrist"]

    def test_a_color_stream_is_described_at_its_own_endpoint(self, rig):
        rig.io.publish_color_stream_info("alpha", "wrist_right", 960, 600, 15, "rgb8")
        _publishes(rig)

        assert _sent("rgb_cameras", "stream_info") == [
            (ALPHA_WRIST_RIGHT, (960, 600, 15, "rgb8"))
        ]

    def test_an_rgbd_capture_goes_out_whole_at_one_endpoint(self, rig):
        assert rig.io.publish_rgbd_frames(
            "alpha", "chest", 2.5, "chest_optical_frame", 3, "depth_to_color", ("rgb8", 4, 2, b"color"),
            ("z16", 2, 1, b"depth"),
        )
        rig.io.publish_rgbd_stream_info("alpha", "chest", 4, 2, 15, "rgb8", 2, 1, "z16", 0.001)
        _publishes(rig)

        ((color_name, color),) = _sent("rgbd_cameras", "video_stream")
        ((depth_name, depth),) = _sent("rgbd_cameras", "depth_stream")
        assert color_name == depth_name == ALPHA_CHEST
        for header in (color[0], depth[0]):
            assert vars(header) == {
                "timestamp": 2.5, "frame": "chest_optical_frame", "capture_index": 3, "align_mode": "depth_to_color",
            }
        assert list(color[1:]) == ["rgb8", 4, 2, b"color"]
        assert list(depth[1:]) == ["z16", 2, 1, b"depth"]
        assert _sent("rgbd_cameras", "stream_info") == [
            (ALPHA_CHEST, (4, 2, 15, "rgb8", 2, 1, "z16", 0.001))
        ]
        assert _sent("rgb_cameras", "video_stream") == []

    def test_an_rgbd_cameras_depth_pose_is_a_record_in_the_cameras_frame(self, rig):
        color = pinhole(60.0, 4, 2)
        depth = pinhole(60.0, 2, 1)

        rig.io.publish_rgbd_geometry(
            "alpha", "chest", color, depth, "z", 0.1, 1.0, "depth_to_color", "chest_optical_frame",
            DEPTH_TO_COLOR,
        )
        _publishes(rig)

        ((name, payload),) = _sent("rgbd_cameras", "geometry")
        assert name == ALPHA_CHEST
        assert vars(payload["depth_to_color"]) == {
            "frame": "chest_optical_frame", "position": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        }

    def test_a_camera_is_its_robots_on_the_slot_of_its_kind(self, rig):
        """A camera its robot lacks is published nowhere: another robot's
        camera of the same slot does not stand in, and neither does the same
        robot's camera on the other slot."""
        assert not rig.io.publish_color_frame(
            "charlo", "wrist_left", 1.0, "wrist_left_optical_frame", 0, "rgb8", 4, 2, b""
        )
        assert not rig.io.publish_color_frame(
            "alpha", "wrist", 1.0, "wrist_optical_frame", 0, "rgb8", 4, 2, b""
        )
        assert not rig.io.publish_color_frame(
            "alpha", "chest", 1.0, "chest_optical_frame", 0, "rgb8", 4, 2, b""
        )
        _publishes(rig)

        assert _sent("rgb_cameras", "video_stream") == []

    def test_a_frame_behind_one_still_in_flight_is_dropped_for_that_camera_alone(self, rig):
        assert rig.io.publish_color_frame(
            "alpha", "wrist_left", 1.0, "wrist_left_optical_frame", 0, "rgb8", 4, 2, b"first"
        )
        # The loop has not run, so the first frame is still in flight.
        assert not rig.io.publish_color_frame(
            "alpha", "wrist_left", 1.1, "wrist_left_optical_frame", 1, "rgb8", 4, 2, b"second"
        )
        assert rig.io.publish_color_frame(
            "alpha", "wrist_right", 1.1, "wrist_right_optical_frame", 0, "rgb8", 4, 2, b"other"
        )
        _publishes(rig)

        assert rig.io.publish_color_frame(
            "alpha", "wrist_left", 1.2, "wrist_left_optical_frame", 2, "rgb8", 4, 2, b"third"
        )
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
    @pytest.fixture(name="swept")
    def swept_fixture(self, scene):
        _admit(scene, "delta", "botshare_base")
        _offer(scene, "delta")
        scene.runner.link("lidars", "delta", "lidar")
        return scene

    @staticmethod
    def _lidar():
        (lidar,) = shipped_entry("botshare_base", bundled("botshare_base").description()).lidars
        return lidar

    def test_a_lidar_is_linked_while_something_reads_it(self, swept):
        assert swept.io.linked_lidars() == {("delta", "lidar")}
        assert swept.io.lidar_linked("delta", "lidar")
        # Another lidar of the same robot, and the same lidar of another robot.
        assert not swept.io.lidar_linked("delta", "front_lidar")
        assert not swept.io.lidar_linked("echo", "lidar")

        swept.runner.link("lidars", "delta", "lidar", linked=False)
        assert swept.io.linked_lidars() == set()
        assert not swept.io.lidar_linked("delta", "lidar")

    def test_a_scan_goes_out_at_its_lidars_endpoint_naming_its_frame(self, swept):
        lidar = self._lidar()

        assert swept.io.publish_scan("delta", lidar, 1.5, 7, [0.0, 2.5, 10000.0])
        _publishes(swept)

        ((name, payload),) = _sent("lidars", "scan_stream")
        header, *fields = payload
        assert name == DELTA_LIDAR
        assert vars(header) == {"timestamp": 1.5, "frame": "lidar_frame", "capture_index": 7}
        # The sweep as the botshare base's entry gives it, the ranges its
        # description's gpu_lidar measures, and no intensities.
        assert fields == [
            -math.pi,
            2.0 * math.pi / 3239,
            lidar.time_increment_s,
            0.05,
            40.0,
            [0.0, 2.5, 10000.0],
            [],
        ]

    def test_a_scan_of_a_robot_that_offers_no_lidar_is_published_nowhere(self, swept):
        lidar = self._lidar()

        assert not swept.io.publish_scan("echo", lidar, 1.5, 0, [])
        _withdraw(swept, "delta")
        assert not swept.io.publish_scan("delta", lidar, 1.5, 0, [])
        _publishes(swept)

        assert _sent("lidars", "scan_stream") == []

    def test_a_scan_behind_one_still_in_flight_is_dropped(self, swept):
        lidar = self._lidar()

        assert swept.io.publish_scan("delta", lidar, 0.1, 0, [1.0])
        # The loop has not run, so the first scan is still in flight.
        assert not swept.io.publish_scan("delta", lidar, 0.2, 1, [2.0])
        _publishes(swept)
        assert swept.io.publish_scan("delta", lidar, 0.3, 2, [3.0])
        _publishes(swept)

        assert [payload[0].capture_index for _, payload in _sent("lidars", "scan_stream")] == [0, 2]


class TestSetpoints:
    def test_the_latest_setpoint_of_a_limb_wins(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)

        _serve(
            scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, [0.1] * 7), _arm_setpoint(ALPHA_LEFT_ARM, [0.4] * 7)]
        )

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([0.4] * 7)

    @pytest.mark.parametrize(
        ("positions", "velocities"),
        [
            ([float("nan")] + [0.0] * 6, [0.0] * 7),
            ([0.0] * 7, [float("inf")] + [0.0] * 6),
            ([10.0 * MAX_VALUE] + [0.0] * 6, []),
            ([0.0] * 7, [0.0] * 6 + [-10.0 * MAX_VALUE]),
            ([0.0] * 6, []),
            ([0.0] * 7, [0.0] * 6),
        ],
    )
    def test_an_arm_setpoint_the_shared_parse_refuses_never_reaches_the_scene(self, scene, positions, velocities):
        """A value that is not a number or lies past the largest a simulation
        holds, and a count that is not the arm's."""
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)

        _serve(scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, positions, velocities)])

        assert scene.io.setpoints.arm("alpha", "left_arm") is None

    def test_an_arm_setpoint_at_the_bound_reaches_the_scene(self, scene):
        _admit(scene, "alpha", "openarm_v2")
        pair("arms", ALPHA_LEFT_ARM)

        _serve(scene, arms=[_arm_setpoint(ALPHA_LEFT_ARM, [MAX_VALUE] * 7, [-MAX_VALUE] * 7)])

        assert scene.io.setpoints.arm("alpha", "left_arm") == _arm([MAX_VALUE] * 7, [-MAX_VALUE] * 7)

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
            arms=[_arm_setpoint(ALPHA_LEFT_ARM, [0.5] * 7), _arm_setpoint(BRAVO_LEFT_ARM, [0.9] * 7)],
            grippers=[_gripper_setpoint(ALPHA_LEFT_GRIPPER, 0.25)],
        )

        scene.io.setpoints.forget("alpha")

        assert scene.io.setpoints.arm("alpha", "left_arm") is None
        assert scene.io.setpoints.gripper("alpha", "left_gripper") is None
        assert scene.io.setpoints.arm("bravo", "left_arm") == _arm([0.9] * 7)


def _base_setpoint(sender, positions, velocities=(), timestamp=0.0):
    return sender.info, SimpleNamespace(
        positions=list(positions), velocities=list(velocities), timestamp=timestamp
    )


class TestBases:
    @pytest.fixture(name="rolling")
    def rolling_fixture(self, scene):
        """A botshare base, whose base node leads its wheels on the bases slot."""
        _admit(scene, "delta", "botshare_base")
        pair("bases", DELTA_BASE)
        return scene

    @pytest.mark.parametrize("publisher", [True, False])
    def test_delayed_wheel_rates_expire_on_the_clock_that_stamps_their_state(
        self, rolling, monkeypatch, publisher
    ):
        epoch_s = 1_700_000_000
        stamp = 0.0 if publisher else epoch_s + 0.125
        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [1.0, -1.0], stamp)])
        io = rolling.io
        if publisher:
            io._clock_publisher = object()
        now_ns = epoch_s * 10**9 + 625_000_000
        monkeypatch.setattr(sim_topics.clock, "now_ns", lambda: now_ns)
        assert io.setpoints.base("delta", 0.5)[0] is not None
        now_ns += 1
        assert io.setpoints.base("delta", 0.500000001 if publisher else 0.5) == (None, True)

    def test_motion_before_the_first_bound_tick_stays_dropped(self, rolling, monkeypatch):
        def no_tick():
            raise RuntimeError("no clock tick yet")

        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [1.0, 1.0])])
        setpoints = rolling.io.setpoints
        monkeypatch.setattr(sim_topics.clock, "now_ns", no_tick)
        assert setpoints.base("delta", 0.0) == (None, True)
        monkeypatch.setattr(sim_topics.clock, "now_ns", lambda: 1)
        assert setpoints.base("delta", 0.1) == (None, False)

    def test_a_base_setpoint_reaches_its_robots_wheels_at_its_velocities(self, rolling):
        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [1.0, -1.0])])

        assert rolling.io.setpoints.base("delta", 0.0) == (_arm([0.0, 0.0], [1.0, -1.0]), False)
        assert rolling.io.held_by("delta") == Held(bases=frozenset({"base"}))

    @pytest.mark.parametrize(
        ("positions", "velocities"),
        [
            ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            ([0.0, 0.0], [1.0]),
            ([0.0, 0.0], []),
            ([float("nan"), 0.0], [1.0, 1.0]),
            ([0.0, 0.0], [float("inf"), 0.0]),
            ([0.0, 0.0], [0.0, 10.0 * MAX_VALUE]),
        ],
    )
    def test_a_base_setpoint_the_shared_parse_refuses_never_reaches_the_wheels(self, rolling, positions, velocities):
        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, positions, velocities)])

        assert rolling.io.setpoints.base("delta", 0.0) == (None, False)

    def test_a_base_the_robot_lacks_or_names_otherwise_drives_nothing(self, scene):
        _admit(scene, "charlo", "so101")
        _admit(scene, "delta", "botshare_base")
        charlo_base = member("charlo_base_inst", "base", "charlo")
        delta_wheels = member("delta_backbone_inst", "wheels", "delta")
        pair("bases", charlo_base, delta_wheels)

        _serve(
            scene,
            bases=[
                _base_setpoint(charlo_base, [0.0, 0.0], [1.0, 1.0]),
                _base_setpoint(delta_wheels, [0.0, 0.0], [1.0, 1.0]),
            ],
        )

        assert scene.io.setpoints.base("charlo", 0.0) == (None, False)
        assert scene.io.setpoints.base("delta", 0.0) == (None, False)

    def test_once_its_pair_is_gone_the_wheels_hold_and_a_returning_pair_drives_nothing_until_it_sends(
        self, rolling
    ):
        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [1.0, 1.0])])

        rolling.io.setpoints.keep_paired_bases()
        assert rolling.io.setpoints.base("delta", 0.0)[0] is not None
        pair("bases")
        rolling.io.setpoints.keep_paired_bases()
        assert rolling.io.setpoints.base("delta", 0.0) == (None, True)
        pair("bases", DELTA_BASE)
        rolling.io.setpoints.keep_paired_bases()
        assert rolling.io.setpoints.base("delta", 0.0) == (None, False)

    def test_a_dropped_setpoint_holds_the_wheels_and_a_robot_that_left_takes_its_own(self, rolling):
        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [1.0, 1.0])])

        rolling.io.setpoints.drop_base("delta")
        assert rolling.io.setpoints.base("delta", 0.0) == (None, False)

        _serve(rolling, bases=[_base_setpoint(DELTA_BASE, [0.0, 0.0], [0.5, 0.5])])
        assert rolling.io.setpoints.base("delta", 0.0)[0] is not None
        rolling.io.setpoints.forget("delta")
        assert rolling.io.setpoints.base("delta", 0.0) == (None, False)

    def test_the_wheels_state_goes_back_on_the_bases_pair(self, rolling):
        _serve(rolling)

        rolling.io.publish_base_states("delta", [7.5, -7.5], [1.0, -1.0])
        _publishes(rolling)

        # The engine measures no joint torques, so efforts ride empty.
        assert _sent("bases", "joint_states") == [(DELTA_BASE.info, (0.0, [7.5, -7.5], [1.0, -1.0], []))]
