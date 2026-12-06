"""The MuJoCo model of each robot this engine stands, held to its description,
the URDF and SRDF robot_description bundles: the joints and their limits, the
start posture, where the cameras hang, and the wheels a base rolls on. The models are the release of
Waldo's catalogue that sim_base_images/waldo_catalogue.py pins, read as baked
where PEPPY_ROBOT_ASSETS_DIR holds one, and staged here otherwise, which
needs the network. Either way every file is checked against the pin, so what
is compared with the description is the model the image carries."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
import robot_description_py
from control_core_py.geometry import normalized, rotation_of
from entries import lift_tracking_m, placement_at, staged_release
from sim_robot_core.cameras import camera_pose
from sim_robot_core.position_servo import position_servo
from sim_robot_core.setpoints import JointSetpoint
from bridge_fakes import FakeIO

import runtime_fakes  # noqa: F401  pylint: disable=W0611  (installs the runtime the bridge imports)

import mujoco_models  # noqa: E402  pylint: disable=C0413
from bridge_extension import MujocoBridgeExtension  # noqa: E402  pylint: disable=C0413
from exts.lidar_sensor import MujocoLidarSensor  # noqa: E402  pylint: disable=C0413
from mujoco_models import MujocoModels  # noqa: E402  pylint: disable=C0413
from world import World, compile_spec  # noqa: E402  pylint: disable=C0413

# The name each robot stands under, which every name it answers to carries.
ROBOT = "charlo"
MODELS = ("openarm_v1", "openarm_v2", "so101", "botshare_base", "botshare_openarm_v2")
# The URDFs round their limits to five decimals and the MJCFs write seven.
LIMIT_TOLERANCE_RAD = 1e-4
POSITION_TOLERANCE_M = 1e-4
ORIENTATION_TOLERANCE = 1e-5


@pytest.fixture(name="release", scope="module", autouse=True)
def release_fixture():
    release = staged_release(mujoco_models.ASSETS_DIR)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mujoco_models, "ASSETS_DIR", release)
        yield release


def _described(model: str):
    return robot_description_py.model(model).description()


def _known(model: str):
    return MujocoModels.read().of(model, _described(model))


def _bridged(model: str, io=None, renders: bool = False):
    """The scene composed and started the way a stand starts it, with the
    bridge that steps it."""
    known = _known(model)
    world = World(renders=renders)
    robot = world.add(ROBOT, known, world.free_spot())
    compiled = world.compose().compile()
    data = mujoco.MjData(compiled)
    mujoco.mj_forward(compiled, data)
    bridge = MujocoBridgeExtension(compiled, data, io, world, 50, renders=False, time_base_s=0.0)
    bridge.startup(posture_for=[robot])
    mujoco.mj_forward(compiled, data)
    return known, compiled, data, bridge


def _standing(model: str, renders: bool = False):
    """The scene composed and started the way a stand starts it."""
    known, compiled, data, _ = _bridged(model, renders=renders)
    return known, compiled, data


@pytest.mark.parametrize("model", MODELS)
class TestJoints:
    def test_every_joint_the_description_moves_is_a_joint_of_the_model(self, model):
        known, compiled, _ = _standing(model)
        for joint in known.entry.joints():
            assert mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_JOINT, f"{ROBOT}/{joint}") >= 0

    def test_every_joint_range_is_the_urdfs_limit(self, model):
        known, compiled, _ = _standing(model)
        description = _described(model)
        for joint in known.entry.joints():
            limits = description.joint_limits(joint)
            if math.isinf(limits.lower) and math.isinf(limits.upper):
                # A continuous joint, such as a wheel, turns without end.
                assert not compiled.jnt_limited[compiled.joint(f"{ROBOT}/{joint}").id], joint
                continue
            assert compiled.joint(f"{ROBOT}/{joint}").range == pytest.approx(
                (limits.lower, limits.upper), abs=LIMIT_TOLERANCE_RAD
            ), joint


@pytest.mark.parametrize("model", MODELS)
class TestStartPosture:
    def test_every_joint_starts_where_the_description_says(self, model):
        known, compiled, data = _standing(model)
        started = {
            joint: float(data.qpos[compiled.joint(f"{ROBOT}/{joint}").qposadr[0]])
            for joint in known.entry.start_posture
        }
        assert started == pytest.approx(known.entry.start_posture)

    # A robot the engine compensates carries no static load, so its servos
    # hold each joint at its start; the botshare platform's arms, which the
    # engine leaves uncompensated, settle off it by their load over their
    # servos' stiffness.
    def test_the_servos_hold_every_joint_where_its_static_load_leaves_it(self, model):
        known, compiled, data = _standing(model)
        mujoco.mj_forward(compiled, data)
        settled = {
            joint: start + _static_sag(compiled, data, f"{ROBOT}/{joint}")
            for joint, start in known.entry.start_posture.items()
        }
        for _ in range(200):
            mujoco.mj_step(compiled, data)
        held = {
            joint: float(data.qpos[compiled.joint(f"{ROBOT}/{joint}").qposadr[0]])
            for joint in known.entry.start_posture
        }
        assert held == pytest.approx(settled, abs=1e-3)


def _static_sag(compiled, data, joint: str) -> float:
    """How far the position servos of `joint` let its static load move it off
    their target: the generalized force the joint carries at rest, gravity
    net of the model's compensation (qfrc_bias less qfrc_passive), over the
    stiffness of the servos that drive it, each of which pushes
    kp (target - q) through its gear; 0 for a joint no servo of its own
    drives, such as a finger an equality couples to its pair."""
    model_joint = compiled.joint(joint)
    servos = [
        actuator
        for actuator in range(compiled.nu)
        if compiled.actuator_trntype[actuator] == mujoco.mjtTrn.mjTRN_JOINT
        and compiled.actuator_trnid[actuator][0] == model_joint.id
    ]
    stiffness = sum(-compiled.actuator_biasprm[servo][1] * compiled.actuator_gear[servo][0] ** 2 for servo in servos)
    if stiffness == 0.0:
        return 0.0
    dof = model_joint.dofadr[0]
    return -float(data.qfrc_bias[dof] - data.qfrc_passive[dof]) / stiffness


# The SO-101's tool frame: the fixed joint of the URDF that places it on the
# gripper link, and the site that is it in the MJCF.
_SO101_TOOL_JOINT = "gripper_frame_joint"
_SO101_TOOL_SITE = "gripperframe"
_SO101_BASE_BODY = "base"
# Where each motor joint sits in its range, per configuration.
_CONFIGURATIONS = [
    (0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    (0.1, 0.8, 0.3, 0.6, 0.9, 0.2),
    (0.9, 0.2, 0.7, 0.1, 0.05, 0.8),
    (0.0, 1.0, 0.0, 1.0, 1.0, 1.0),
    (1.0, 0.0, 1.0, 0.0, 0.0, 0.0),
]


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """A URDF rpy as a rotation: fixed-axis roll, pitch, yaw."""
    cr, sr, cp, sp, cy, sy = (
        np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw),
    )
    rot_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    rot_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rot_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rot_z @ rot_y @ rot_x


@pytest.fixture(name="urdf", scope="module")
def urdf_fixture(tmp_path_factory):
    """The SO-101 description's URDF, as MuJoCo reads it beside its meshes."""
    directory = tmp_path_factory.mktemp("so101")
    robot_description_py.model("so101").write_to(directory)
    return mujoco.MjModel.from_xml_path(str(directory / "so101.urdf"))


@pytest.fixture(name="model", scope="module")
def model_fixture():
    """The SO-101's MJCF as a stand compiles it."""
    return compile_spec(_known("so101")).compile()


class TestTheSo101:
    @staticmethod
    def _pose(model, configuration):
        known = _known("so101")
        data = mujoco.MjData(model)
        description = _described("so101")
        for joint, share in zip(known.entry.joints(), configuration):
            limits = description.joint_limits(joint)
            data.qpos[model.joint(joint).qposadr[0]] = limits.lower + share * (limits.upper - limits.lower)
        mujoco.mj_kinematics(model, data)
        return data

    @staticmethod
    def _in_base(data, body: str):
        base = data.body(_SO101_BASE_BODY)
        frame = base.xmat.reshape(3, 3)
        return frame.T @ (data.body(body).xpos - base.xpos), frame.T @ data.body(body).xmat.reshape(3, 3)

    @pytest.mark.parametrize("configuration", _CONFIGURATIONS)
    def test_the_tool_site_is_the_urdfs_tool_frame(self, model, urdf, configuration):
        data = self._pose(model, configuration)
        base = data.body(_SO101_BASE_BODY)
        frame = base.xmat.reshape(3, 3)
        site = data.site(_SO101_TOOL_SITE)
        position = frame.T @ (site.xpos - base.xpos)
        orientation = frame.T @ site.xmat.reshape(3, 3)

        joint = {j.get("name"): j for j in ET.fromstring(robot_description_py.model("so101").urdf).findall("joint")}[_SO101_TOOL_JOINT]
        origin = joint.find("origin")
        offset = np.array([float(v) for v in origin.get("xyz").split()])
        turn = _rpy_matrix(*(float(v) for v in origin.get("rpy").split()))
        parent = self._pose(urdf, configuration).body(joint.find("parent").get("link"))
        parent_mat = parent.xmat.reshape(3, 3)

        assert position == pytest.approx(parent.xpos + parent_mat @ offset, abs=1e-5)
        assert orientation == pytest.approx(parent_mat @ turn, abs=1e-4)

    @pytest.mark.parametrize("configuration", _CONFIGURATIONS)
    def test_the_body_the_wrist_camera_hangs_from_is_the_urdfs_link(self, model, urdf, configuration):
        known = _known("so101")
        (camera,) = known.entry.cameras
        position, orientation = self._in_base(self._pose(model, configuration), known.body_of(camera.parent_link))
        described = self._pose(urdf, configuration).body(camera.parent_link)

        assert position == pytest.approx(described.xpos, abs=1e-5)
        assert orientation == pytest.approx(described.xmat.reshape(3, 3), abs=1e-4)

    def test_the_scene_lights_the_floor_it_lays_for_the_arm(self):
        known, compiled, _ = _standing("so101", renders=True)
        assert (known.camera_lights, known.floor) == (False, True)
        assert compiled.nlight == 1


class TestTheOpenArmV2HeadCamera:
    def test_the_chest_camera_is_the_left_eye_of_the_head_camera_the_model_draws(self):
        """The description puts the chest camera where the CAD seats the ZED
        Mini's left lens front, and the model draws that ZED Mini with its two
        eyes where the same CAD puts them: the stream looks out of the drawn
        lens."""
        known = _known("openarm_v2")
        chest = next(camera for camera in known.entry.cameras if camera.name == "chest")
        model = mujoco.MjModel.from_xml_path(str(known.scene_path()))
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
        carrier = data.body(known.body_of(chest.parent_link))
        frame = carrier.xmat.reshape(3, 3)
        eye = data.cam("camera_head_left")
        position = frame.T @ (eye.xpos - carrier.xpos)
        rotation = frame.T @ eye.xmat.reshape(3, 3)
        described = np.zeros(9)
        mujoco.mju_quat2Mat(described, np.array(normalized(chest.quat_wxyz)))

        assert position == pytest.approx(chest.pos, abs=POSITION_TOLERANCE_M)
        assert rotation == pytest.approx(described.reshape(3, 3), abs=ORIENTATION_TOLERANCE)


class TestTheBotshareBase:
    def test_its_camera_is_the_models_own_where_the_description_puts_its_optical_frame(self):
        """The model's MJCF carries the base camera on the body that holds its
        root link and every link fixed joints join to it, and the engine
        renders that camera at its render's field of view."""
        known = _known("botshare_base")
        (described,) = known.entry.cameras
        description = _described("botshare_base")
        world = World(renders=True)
        world.add(ROBOT, known, world.free_spot())
        compiled = world.compose().compile()
        camera = compiled.camera(f"{ROBOT}/{described.name}")
        carrier = compiled.body(f"{ROBOT}/{known.body_of(description.root_link)}")
        assert compiled.cam_bodyid[camera.id] == carrier.id
        optical = next(
            frame for frame in description.link_frames_at_zero() if frame.child == described.frame
        )
        position, orientation = camera_pose(optical.position, optical.orientation)

        assert compiled.cam_pos[camera.id] == pytest.approx(position, abs=POSITION_TOLERANCE_M)
        assert compiled.cam_quat[camera.id] == pytest.approx(
            normalized(orientation), abs=ORIENTATION_TOLERANCE
        )
        assert compiled.cam_fovy[camera.id] == pytest.approx(described.fovy_deg)

    def test_its_lidar_frame_stands_where_the_description_puts_it(self):
        """The engine stands the lidar's frame at its pose in its link, on
        the body the MJCF gives the link: where the description puts the
        frame on the root link, for a base standing at the origin."""
        known = _known("botshare_base")
        (lidar,) = known.entry.lidars
        world = World(renders=False)
        world.add(ROBOT, known, placement_at(0.0))
        compiled = world.compose().compile()
        data = mujoco.MjData(compiled)
        mujoco.mj_forward(compiled, data)
        sensor = MujocoLidarSensor(compiled, data, world.robots(), io=None)
        (swept,) = sensor._lidars  # pylint: disable=W0212
        frame = sensor._frame(swept)  # pylint: disable=W0212
        described = next(
            link
            for link in _described("botshare_base").link_frames_at_zero()
            if link.child == lidar.frame
        )

        assert swept.body == compiled.body(f"{ROBOT}/{known.body_of(lidar.parent_link)}").id
        assert frame.position == pytest.approx(described.position, abs=POSITION_TOLERANCE_M)
        assert np.ravel(rotation_of(frame.orientation.xyzw)) == pytest.approx(
            np.ravel(rotation_of(described.orientation)), abs=ORIENTATION_TOLERANCE
        )

    def test_it_stands_beside_an_openarm_on_the_settings_they_share(self):
        world = World(renders=False)
        world.add("india", _known("botshare_base"), placement_at(0.0))
        world.add("alpha", _known("openarm_v2"), placement_at(3.0))
        compiled = world.compose().compile()
        joints = {compiled.joint(joint).name for joint in range(compiled.njnt)}
        assert {"india", "india/left_wheel_joint", "alpha/openarm_left_joint1"} <= joints


# How long the carriage stands at each end of the stroke once the stream
# ends there, and at the bottom with no setpoint before the first stroke.
LIFT_HOLD_S = 1.0


class TestTheBotshareOpenArmPlatform:
    @staticmethod
    def _stroke(io, compiled, data, bridge, lift, start: float, end: float) -> list[float]:
        """Streams the lift from `start` to `end` at its top speed, its
        velocity with it, as a leader streams a stroke, then the end at rest
        for LIFT_HOLD_S; the carriage's distance from its servo's target at
        each step."""
        timestep = float(compiled.opt.timestep)
        stride = lift.max_velocity * timestep
        direction = 1.0 if end >= start else -1.0
        stroke_steps = math.ceil(abs(end - start) / stride)
        hold_steps = math.ceil(LIFT_HOLD_S / timestep)
        joint = compiled.joint(f"{ROBOT}/{lift.joint}").qposadr[0]
        lags = []
        for step in range(1, stroke_steps + hold_steps + 1):
            moving = step < stroke_steps
            aim = start + direction * stride * step if moving else end
            io.setpoints.lifts[(ROBOT, lift.name)] = JointSetpoint(
                (aim,), (direction * lift.max_velocity if moving else 0.0,)
            )
            bridge.step()
            command = bridge._limbs[ROBOT].lift_command  # pylint: disable=W0212
            lags.append(abs(command.target - float(data.qpos[joint])))
        return lags

    def test_its_carriage_tracks_its_stroke_up_and_back_and_stands_at_each_end(self):
        """The release's servo on the slide, with the carried weight on the
        slide, follows the lift's whole stroke at its top speed within the lag
        it shows as a stroke starts from rest (about 0.18 mm) at every step,
        up and back down, and stands at each end. The platform first stands
        at the bottom for LIFT_HOLD_S with no setpoint, its servo holding the
        slide: its body rises off its spawn in its first steps, and the
        carriage sinks while the column climbs."""
        io = FakeIO()
        known, compiled, data, bridge = _bridged("botshare_openarm_v2", io)
        lift = known.entry.lift
        slide = compiled.joint(f"{ROBOT}/{lift.joint}")
        joint = slide.qposadr[0]
        servo = position_servo(compiled, slide.name, slide.id, lift.max_effort)
        tracking_m = lift_tracking_m(servo.kv / servo.kp, lift.max_velocity)

        for _ in range(math.ceil(LIFT_HOLD_S / float(compiled.opt.timestep))):
            bridge.step()
        up = self._stroke(io, compiled, data, bridge, lift, lift.lower, lift.upper)
        top = float(data.qpos[joint])
        down = self._stroke(io, compiled, data, bridge, lift, lift.upper, lift.lower)

        assert max(up) <= tracking_m
        assert top == pytest.approx(lift.upper, abs=tracking_m)
        assert max(down) <= tracking_m
        assert float(data.qpos[joint]) == pytest.approx(lift.lower, abs=tracking_m)

