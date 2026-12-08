"""The stage of botshare's OpenArm-ready platform that
scripts/build_botshare_openarm_v2.py writes from its MuJoCo model, held to its
description, the URDF robot_description bundles (the bodies its joints move
and what each weighs, every link at its place on the body that carries it,
the joints with the description's limits, and the place of every body with
the joints away from zero, walked through the joints' frames), to the model
(the mount's mass properties, every geom at its place, each wheel's rate
loop, the lift's servo and each arm and finger servo as its drive, the
fingers whose contacts the model excludes, the contact of the tires and the
casters, and the color each drawn geom takes), to what the engine reads off
it (the stage the engine holds to the description, each wheel's loop, the
lidar's mount and each camera's link), and to the bundle the base image
bakes.

The stage is read as baked where PEPPY_ROBOT_ASSETS_DIR holds one (the base
image's suite), and built here otherwise, from the platform's model in the
release of Waldo's catalogue that sim_base_images/waldo_catalogue.py pins.
BOTSHARE_OPENARM_V2_RELEASE names the directory that release is staged in;
without it the suite stages the release in a directory of its own, which
needs the network. Either way every file of the model is checked against the
release. The suite needs mujoco, which the builder runs on, and USD.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import robot_description_py

from _base_images import IMAGES_DIR, baked_stage, only_on_linux_x86_64, shell_value
from _bundles import check_bundle, check_the_date_is_required, check_the_release_is_the_pinned_one, staged_release
from _stages import (
    bodies_of,
    check_each_body_weighs_the_links_its_fixed_joints_join,
    check_each_wheel_carries_the_rate_loop_its_model_runs_it_with,
    check_every_body_draws_in_its_model_colors_and_hides_its_collisions,
    check_every_geom_stands_where_the_model_places_it,
    check_every_link_stands_where_the_description_places_it,
    check_the_engine_runs_the_loop_the_stage_carries,
    check_the_engine_sweeps_the_lidar_from_its_frame_on_the_mount,
    check_the_mount_carries_its_body_and_lidar_link_combined_about_its_frame,
    check_the_tires_grip_as_the_model_gives_and_the_casters_slide,
    check_the_wheels_turn_without_limits_about_their_axle,
    release_of_mjcf,
    transform_of,
)
from _world import known, world_module

# _stages skips the suite where mujoco or USD is missing, and puts the
# builders and the engine on the path.
import mujoco
from pxr import Usd, UsdGeom, UsdPhysics
from sim_robot_core.position_servo import position_servo

import build_botshare_openarm_v2 as builder
import mujoco_usd

ROBOT = builder.PATHS.robot
# The mass the URDF's links below the lift's joint weigh (kg), from which the
# lift's servo gains are derived (the comment of Waldo's
# tools/botshare/botshare_openarm_v2/botshare_openarm_v2.xml), to the gram the
# derivation gives it.
CARRIED_MASS_KG = 19.794
# Where each joint the test stands away from zero stands in its range: three
# tenths of the way from its lower limit to its upper one, and a wheel, which
# turns without end, at this angle (rad).
SHARE_OF_RANGE = 0.3
WHEEL_ANGLE_RAD = 0.7


@pytest.fixture(scope="module")
def description() -> builder.Description:
    return builder.read_description()


@pytest.fixture(scope="module")
def described():
    """The platform's description as robot_description_py reads it."""
    return robot_description_py.model(builder.ROBOT_ID).description()


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return staged_release(tmp_path_factory, "BOTSHARE_OPENARM_V2_RELEASE", builder.ROBOT_ID)


@pytest.fixture(scope="module")
def model(release):
    """The platform's MuJoCo model, as the builder compiles it."""
    return mujoco_usd.compile_rolling(release, builder.ROBOT_ID)


@pytest.fixture(scope="module")
def entry(release) -> dict:
    """The platform's entry in the release's catalogue."""
    return mujoco_usd.catalogue_entry(release, builder.ROBOT_ID)


@pytest.fixture(scope="module")
def mount(entry) -> str:
    """The name of the MJCF's mount body."""
    return entry["mount"]["body"]


@pytest.fixture(scope="module")
def wrapper(release, entry) -> Path:
    """The platform's MJCF as the release gives it."""
    return release / builder.ROBOT_ID / entry["wrapper"]


@pytest.fixture(scope="module")
def released(wrapper):
    """The platform's MJCF compiled with each of its bodies a body of its
    own, and the model's data with every joint at zero."""
    released = mujoco.MjModel.from_xml_path(str(wrapper))
    data = mujoco.MjData(released)
    mujoco.mj_forward(released, data)
    return released, data


@pytest.fixture(scope="module")
def links(model, mount, description) -> dict:
    """The URDF link each body of the builder's compiled model is."""
    return mujoco_usd.links_of_bodies(model, mount, description.root_link, description.child_links)


@pytest.fixture(scope="module")
def stage_path(tmp_path_factory, description, release) -> Path:
    baked = baked_stage(builder.ROBOT_ID, builder.STAGE_FILENAME)
    if baked is not None:
        return baked
    return builder.build_stage(release, description, tmp_path_factory.mktemp("platform_stage"))


@pytest.fixture(scope="module")
def stage(stage_path) -> Usd.Stage:
    return Usd.Stage.Open(str(stage_path))


@pytest.fixture(scope="module")
def urdf() -> ET.Element:
    return ET.fromstring(robot_description_py.model(builder.ROBOT_ID).urdf)


@only_on_linux_x86_64
def test_the_stage_is_the_one_the_pinned_bundle_holds(stage_path):
    """isaac_assets.env pins the bundle the image bakes and the digest of the
    stage in it, and download_assets.sh refuses a bundle whose stage is
    another. A change of the builder, of the release, of the description
    or of the mujoco pin that moves the stage fails here until the bundle is
    built and pinned again (README, the platform's stage)."""
    pins = (IMAGES_DIR / "isaac_assets.env").read_text()
    assert mujoco_usd.sha256(stage_path.read_bytes()) == shell_value(pins, "BOTSHARE_OPENARM_V2_STAGE_SHA256")


def test_the_bundle_carries_the_four_repositories_notices_and_how_the_stage_changes_their_meshes(release, tmp_path):
    """Beside the stage, the bundle carries the license, licensing policy and
    notice of botshare's two repositories, the license of Enactic's two and
    the provenance of the base's meshes, and MODIFICATIONS.md names the
    three upstreams whose meshes the stage changes."""
    output, manifest, modifications = check_bundle(builder, release, tmp_path)
    assert sorted(builder.NOTICES) == [
        "PROVENANCE.yaml",
        "openamr-platform-sw-LICENSE",
        "openamr-platform-sw-LICENSING.md",
        "openamr-platform-sw-NOTICE.md",
        "openamr-upperbody-sw-LICENSE",
        "openamr-upperbody-sw-LICENSING.md",
        "openamr-upperbody-sw-NOTICE.md",
        "openarm_description-LICENSE.txt",
        "openarm_mujoco-LICENSE",
    ]
    upstreams = [mujoco_usd.upstream_of(release, builder.ROBOT_ID, prefix) for prefix in builder.BUNDLE.upstreams]
    assert re.search(r"https://raw\.githubusercontent\.com/openAMRobot/openamr-platform-sw/[0-9a-f]{40}/", upstreams[0])
    assert re.search(r"https://raw\.githubusercontent\.com/enactic/openarm_description/[0-9a-f]{40}/", upstreams[1])
    assert (
        f"files at {upstreams[0]}, {upstreams[1]} and {upstreams[2]}, under CERN-OHL-P-2.0, MIT and Apache-2.0. "
        "The stage draws the meshes under meshes/visual/ and openarm_mujoco/"
    ) in modifications
    provenance = (output / "PROVENANCE.yaml").read_text()
    assert "chassis_meshes: CERN-OHL-P-2.0" in provenance and "envelopes: MIT" in provenance
    assert manifest["source"]["license"] == "CERN-OHL-P-2.0, MIT and Apache-2.0"


def test_a_build_with_no_date_is_refused(release, tmp_path, capsys):
    check_the_date_is_required(builder, release, tmp_path, capsys)


def test_a_build_from_another_release_or_one_without_the_robot_is_refused(release, tmp_path, capsys):
    check_the_release_is_the_pinned_one(builder, release, tmp_path, capsys)


def test_the_stage_is_z_up_in_metres_with_the_robot_as_its_default_prim(stage):
    assert stage.GetDefaultPrim().GetPath() == ROBOT
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0


def test_the_bodies_are_the_root_link_and_the_links_the_descriptions_joints_move(stage, description):
    bodies = bodies_of(stage, ROBOT)
    moving = (*description.wheels, description.lift, *description.limbs)
    assert bodies[0] == description.root_link
    assert sorted(bodies[1:]) == sorted(description.child_links[joint] for joint in moving)


def test_each_body_weighs_the_links_its_fixed_joints_join_and_the_lift_carries_the_mass_its_gains_take(
    stage, description, urdf
):
    weights = check_each_body_weighs_the_links_its_fixed_joints_join(stage, ROBOT, urdf, description.fixed)
    unlifted = {description.root_link, *(description.child_links[wheel] for wheel in description.wheels)}
    carried = sum(mass for body, mass in weights.items() if body not in unlifted)
    assert carried == pytest.approx(CARRIED_MASS_KG, abs=5e-4)


def test_the_mount_carries_the_mjcfs_mount_and_lidar_link_combined_about_its_frame(
    stage, mount, released, description
):
    check_the_mount_carries_its_body_and_lidar_link_combined_about_its_frame(
        stage, ROBOT, description.root_link, *released, mount
    )


def test_every_geom_of_the_model_stands_on_the_body_it_is_fused_into_where_the_model_places_it(
    stage, mount, released, links
):
    """The lidar's housing on the mount, the lift's column and stop sensors
    on the mount, and the arms' drawn and colliding meshes on their links
    among them."""
    unfused, data = released
    check_every_geom_stands_where_the_model_places_it(stage, ROBOT, unfused, data, mount, links)


def test_every_link_of_the_urdf_stands_where_the_description_places_it(stage, description, described):
    check_every_link_stands_where_the_description_places_it(stage, ROBOT, described, description.fixed)


def test_the_engine_sweeps_the_lidar_from_lidar_frame_on_the_mount(stage, described):
    check_the_engine_sweeps_the_lidar_from_its_frame_on_the_mount(stage, ROBOT, known(builder.ROBOT_ID), described)


def test_the_engine_finds_each_cameras_link_on_the_stage(stage):
    """The engine defines each camera of the platform's rig under the prim
    of the link the camera hangs from."""
    platform = known(builder.ROBOT_ID)
    root = stage.GetPrimAtPath(ROBOT)
    assert sorted(camera.name for camera in platform.entry.cameras) == [
        "base_camera",
        "head_camera",
        "wrist_left",
        "wrist_right",
    ]
    for camera in platform.entry.cameras:
        prim = platform.mount_prim(root, camera.name, camera.parent_link)
        assert prim.GetName() == platform.prim_of(camera.parent_link), camera.name


def test_the_engine_holds_the_stage_to_the_description(stage):
    """Each joint the description moves is a joint of the stage with its
    limits, no other joint moves, and the platform stands free, rooted at
    its robot frame (engine/world.py), so the engine stands it."""
    world = world_module()
    world.World._hold_to_description(stage.GetPrimAtPath(ROBOT), known(builder.ROBOT_ID))


def test_the_engine_holds_the_slide_to_its_servo(stage):
    """The slide's drive is a position drive capped at the lift's largest
    force, as the engine stands a lift's slide (engine/world.py)."""
    world = world_module()
    world.World._hold_slide_to_a_position_drive(stage.GetPrimAtPath(ROBOT), known(builder.ROBOT_ID))


def test_the_robot_roots_its_articulation_and_stands_free(stage, description):
    root = stage.GetPrimAtPath(ROBOT)
    assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
    joints = [prim for prim in Usd.PrimRange(root) if prim.IsA(UsdPhysics.Joint)]
    assert sorted(prim.GetName() for prim in joints) == sorted(
        (*description.wheels, description.lift, *description.limbs)
    )
    assert all(UsdPhysics.Joint(prim).GetBody0Rel().GetTargets() for prim in joints)


def test_the_wheels_turn_without_limits_about_their_axle(stage, description):
    check_the_wheels_turn_without_limits_about_their_axle(
        stage, builder.PATHS, description.wheels, description.child_links, description.root_link
    )


def test_each_wheel_carries_the_rate_loop_its_model_runs_it_with(stage, model, description):
    check_each_wheel_carries_the_rate_loop_its_model_runs_it_with(stage, builder.PATHS, model, description.wheels)


def test_the_engine_runs_the_loop_the_stage_carries(stage, model, description):
    check_the_engine_runs_the_loop_the_stage_carries(stage, ROBOT, model, description.wheels, known(builder.ROBOT_ID))


def test_the_lift_slides_over_its_travel_on_the_servo_its_model_runs_it_with(stage, model, description):
    """A prismatic joint from the mount, which the lift's column is fused
    into, to the carriage, along Z, over the description's travel, with a
    linear force drive of the model's servo on the slide: its kp as the
    stiffness, its kv as the damping and its cap, the URDF's effort, as the
    maximum force, holding the slide at 0, and the slide's armature."""
    lift = description.lift
    joint_id = model.joint(lift).id
    limit = description.limits[lift]
    servo = position_servo(model, lift, joint_id, limit.effort)
    prim = stage.GetPrimAtPath(f"{builder.PATHS.joints}/{lift}")
    prismatic = UsdPhysics.PrismaticJoint(prim)
    assert prim.IsA(UsdPhysics.PrismaticJoint)
    assert prismatic.GetAxisAttr().Get() == "Z"
    assert (prismatic.GetLowerLimitAttr().Get(), prismatic.GetUpperLimitAttr().Get()) == pytest.approx(
        (limit.lower, limit.upper), abs=1e-6
    )
    assert [t.name for t in prismatic.GetBody0Rel().GetTargets()] == [description.root_link]
    assert [t.name for t in prismatic.GetBody1Rel().GetTargets()] == [description.child_links[lift]]
    drive = UsdPhysics.DriveAPI(prim, "linear")
    assert drive.GetTypeAttr().Get() == "force"
    assert drive.GetStiffnessAttr().Get() == pytest.approx(servo.kp)
    assert drive.GetDampingAttr().Get() == pytest.approx(servo.kv)
    assert drive.GetMaxForceAttr().Get() == pytest.approx(limit.effort)
    assert drive.GetTargetPositionAttr().Get() == 0.0
    assert servo.kp > 0.0 and servo.kv > 0.0
    armature = model.dof_armature[int(model.jnt_dofadr[joint_id])]
    assert prim.GetAttribute("physxJoint:armature").Get() == pytest.approx(armature)


def test_the_engine_carries_on_the_slide_the_mass_its_gains_take(stage):
    """What the engine reads off the stage as the platform stands, the mass
    of the carriage and every body below it, is the mass the lift's servo
    gains are derived from (engine/world.py)."""
    world = world_module()
    carried = world.World._carried_mass(stage.GetPrimAtPath(ROBOT), known(builder.ROBOT_ID))
    assert carried == pytest.approx(CARRIED_MASS_KG, abs=5e-4)


def test_each_arm_and_finger_joint_turns_over_its_limits_on_its_servo_or_follows_its_finger(
    stage, model, description
):
    """A revolute joint over the description's limits, in degrees as USD
    writes them; one a servo of the model drives with an angular force drive
    of that servo per degree, capped at the URDF's effort, and one that
    follows another finger with no drive; each with its armature."""
    for joint in description.limbs:
        joint_id = model.joint(joint).id
        limit = description.limits[joint]
        prim = stage.GetPrimAtPath(f"{builder.PATHS.joints}/{joint}")
        revolute = UsdPhysics.RevoluteJoint(prim)
        assert prim.IsA(UsdPhysics.RevoluteJoint), joint
        stood = (revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get())
        assert tuple(math.radians(value) for value in stood) == pytest.approx((limit.lower, limit.upper), abs=1e-6), joint
        servo = position_servo(model, joint, joint_id, limit.effort)
        if joint in description.followers:
            assert servo is None, joint
            assert not prim.HasAPI(UsdPhysics.DriveAPI, "angular"), joint
        else:
            drive = UsdPhysics.DriveAPI(prim, "angular")
            assert drive.GetTypeAttr().Get() == "force", joint
            assert drive.GetStiffnessAttr().Get() == pytest.approx(math.radians(servo.kp)), joint
            assert drive.GetDampingAttr().Get() == pytest.approx(math.radians(servo.kv)), joint
            assert drive.GetMaxForceAttr().Get() == pytest.approx(limit.effort), joint
        armature = model.dof_armature[int(model.jnt_dofadr[joint_id])]
        assert prim.GetAttribute("physxJoint:armature").Get() == pytest.approx(armature), joint
    assert sorted(description.followers) == ["openarm_left_finger_joint2", "openarm_right_finger_joint2"]


def _frame(position, quat) -> np.ndarray:
    """A joint's frame in its body, its position and its USD quaternion."""
    return transform_of(tuple(position), (*quat.GetImaginary(), quat.GetReal()))


def _motion(axis: str, position: float, slides: bool) -> np.ndarray:
    """The transform of a joint's second frame in its first at `position`:
    a slide along its axis `axis` or a turn about it, as PhysX moves it."""
    unit = np.zeros(3)
    unit["XYZ".index(axis)] = 1.0
    matrix = np.eye(4)
    if slides:
        matrix[:3, 3] = position * unit
        return matrix
    turn, rotation = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(turn, unit, position)
    mujoco.mju_quat2Mat(rotation, turn)
    matrix[:3, :3] = rotation.reshape(3, 3)
    return matrix


def _bodies_at(stage, root_link: str, positions: dict[str, float]) -> dict[str, np.ndarray]:
    """Where each body of the stage stands in its root link's frame with
    the joints at `positions`, walked from the root link through each
    joint's frames as PhysX joins them: the child body's frame is the
    parent's, times the joint's frame in the parent, its motion and the
    inverse of its frame in the child."""
    placed = {root_link: np.eye(4)}
    pending = list(stage.GetPrimAtPath(builder.PATHS.joints).GetChildren())
    while pending:
        ready = [prim for prim in pending if UsdPhysics.Joint(prim).GetBody0Rel().GetTargets()[0].name in placed]
        assert ready, [prim.GetName() for prim in pending]
        for prim in ready:
            joint = UsdPhysics.Joint(prim)
            slides = prim.IsA(UsdPhysics.PrismaticJoint)
            axis = (UsdPhysics.PrismaticJoint(prim) if slides else UsdPhysics.RevoluteJoint(prim)).GetAxisAttr().Get()
            in_parent = _frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            in_child = _frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            parent = joint.GetBody0Rel().GetTargets()[0].name
            child = joint.GetBody1Rel().GetTargets()[0].name
            motion = _motion(axis, positions[prim.GetName()], slides)
            placed[child] = placed[parent] @ in_parent @ motion @ np.linalg.inv(in_child)
            pending.remove(prim)
    return placed


def _links_at(described, positions: dict[str, float]) -> dict[str, np.ndarray]:
    """Where each link of the description stands in its root link's frame
    with the joints at `positions`: its fixed joints' transforms and its
    moving joints' at their positions, composed from the root link."""
    transforms = {
        transform.child: transform for transform in (*described.fixed_transforms(), *described.transforms_at(positions))
    }
    placed = {described.root_link: np.eye(4)}

    def place(link: str) -> np.ndarray:
        if link not in placed:
            transform = transforms[link]
            placed[link] = place(transform.parent) @ transform_of(transform.position, transform.orientation)
        return placed[link]

    return {link: place(link) for link in (*transforms, described.root_link)}


def test_each_body_stands_where_the_description_moves_it_with_the_joints_away_from_zero(
    stage, description, described
):
    """Walked through the stage's joint frames, axes and turns, each body
    stands where the description's joints move its link: each joint the
    stage drives at SHARE_OF_RANGE of its range, each wheel at
    WHEEL_ANGLE_RAD, and each finger that follows another where the
    description's mimic puts it."""
    positions = {wheel: WHEEL_ANGLE_RAD for wheel in description.wheels}
    for joint in (description.lift, *description.limbs):
        limit = description.limits[joint]
        positions[joint] = limit.lower + SHARE_OF_RANGE * (limit.upper - limit.lower)
    mimics = {
        finger.joint: finger.mimic
        for arm in described.arms
        for finger in arm.gripper.fingers
        if finger.mimic is not None
    }
    for joint, mimic in mimics.items():
        positions[joint] = mimic.multiplier * positions[mimic.joint] + mimic.offset

    ours = _bodies_at(stage, description.root_link, positions)
    theirs = _links_at(described, positions)

    assert sorted(ours) == sorted(bodies_of(stage, ROBOT))
    for body, pose in ours.items():
        assert pose[:3, 3] == pytest.approx(theirs[body][:3, 3], abs=1e-5), body
        assert pose[:3, :3] == pytest.approx(theirs[body][:3, :3], abs=1e-5), body


def test_each_pair_of_bodies_the_model_excludes_filters_each_others_contacts(stage, wrapper, links):
    """A gripper's two fingers, as the MJCF's contact excludes them."""
    excluded = {
        frozenset((links[exclude.bodyname1], links[exclude.bodyname2]))
        for exclude in mujoco.MjSpec.from_file(str(wrapper)).excludes
    }
    filtered = {
        frozenset((prim.GetName(), target.name))
        for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT))
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI)
        for target in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
    }
    assert filtered == excluded
    assert excluded == {
        frozenset(("openarm_left_ee_link1", "openarm_left_ee_link2")),
        frozenset(("openarm_right_ee_link1", "openarm_right_ee_link2")),
    }


def test_the_tires_grip_as_the_model_gives_and_the_casters_slide(stage, model, description):
    check_the_tires_grip_as_the_model_gives_and_the_casters_slide(
        stage, builder.PATHS, model, description.wheels, description.child_links, description.root_link
    )


def test_every_body_draws_in_its_model_colors_and_hides_its_collisions(stage, model):
    check_every_body_draws_in_its_model_colors_and_hides_its_collisions(stage, ROBOT, model)


# A joint on the body `arm` of the attributes `joint` a test gives it,
# driven by the actuators the test gives it.
_JOINT_MJCF = """<mujoco><worldbody><body name="arm"><joint name="arm" {joint}/>
<geom type="sphere" size="0.1"/></body></worldbody><actuator>{actuators}</actuator></mujoco>"""
_HINGE = 'type="hinge" axis="0 1 0" range="-1 1"'
_SERVO = '<position name="servo" joint="arm" kp="230" kv="2.7" forcerange="-40 40"/>'
# The limits of the joint `arm`, its effort _SERVO's cap. robot_description_py's
# JointLimits comes only from a description, so this stand-in carries the
# fields the builder reads.
_ARM_LIMITS = SimpleNamespace(lower=-1.0, upper=1.0, velocity=1.0, effort=40.0)


@pytest.mark.parametrize(
    ("axis", "token", "turn"),
    [
        ("1 0 0", "X", None),
        ("0 -1 0", "Y", (0.0, 0.0, 0.0, 1.0)),
        ("0 0 -1", "Z", (0.0, 1.0, 0.0, 0.0)),
        ("-1 0 0", "X", (0.0, 0.0, 0.0, 1.0)),
    ],
)
def test_a_joint_turns_about_an_axis_of_its_frame_turned_half_a_turn_for_an_axis_that_points_back(axis, token, turn):
    model = mujoco.MjModel.from_xml_string(_JOINT_MJCF.format(joint=f'type="hinge" axis="{axis}"', actuators=""))
    assert mujoco_usd.joint_axis(model, model.joint("arm").id) == (token, turn)


def test_a_joint_whose_axis_is_no_axis_of_its_body_is_refused():
    model = mujoco.MjModel.from_xml_string(_JOINT_MJCF.format(joint='type="hinge" axis="1 1 0"', actuators=""))
    with pytest.raises(ValueError, match="^joint 'arm' moves about .*, no axis of its body either way"):
        mujoco_usd.joint_axis(model, model.joint("arm").id)


def test_a_drawn_shape_takes_a_material_of_its_color_and_a_geom_its_own(tmp_path):
    """Each color of the drawn shapes names a material of its own, in the
    MJCF's order, and a geom that names a material of the MJCF keeps it."""
    drawn = "".join(
        f'<geom type="box" size="0.1 0.1 0.1" group="{mujoco_usd.VISUAL_GROUP}" rgba="{rgba}"/>'
        for rgba in ("1 0 0 1", "0 1 0 1", "1 0 0 1")
    ) + f'<geom type="sphere" size="0.1" group="{mujoco_usd.VISUAL_GROUP}" material="paint"/>'
    release = release_of_mjcf(tmp_path, builder.ROBOT_ID, drawn, '<material name="paint" rgba="0 0 1 1"/>')

    model = mujoco_usd.compile_rolling(release, builder.ROBOT_ID)

    drawn_materials = [
        model.material(int(model.geom_matid[geom])).name
        for geom in range(model.ngeom)
        if model.geom_group[geom] == mujoco_usd.VISUAL_GROUP
    ]
    assert drawn_materials == ["colour_0", "colour_1", "colour_0", "paint"]
    assert [tuple(model.mat_rgba[model.material(name).id]) for name in ("colour_0", "colour_1")] == [
        pytest.approx((1.0, 0.0, 0.0, 1.0)),
        pytest.approx((0.0, 1.0, 0.0, 1.0)),
    ]


def _bare() -> builder.Description:
    """A description of a platform on two wheels with a lift of one joint
    and an arm of one joint, `arm`, and none of them in an MJCF."""
    return builder.Description(
        digest="digest",
        root_link="base_footprint",
        wheels=("left_wheel_joint", "right_wheel_joint"),
        lift="lift_joint",
        limbs=("arm",),
        followers={},
        limits={},
        child_links={},
        fixed={},
    )


def test_an_mjcf_whose_joints_are_not_the_descriptions_is_refused_naming_both(tmp_path):
    release = release_of_mjcf(
        tmp_path,
        builder.ROBOT_ID,
        '<body name="arm"><joint name="arm" type="slide"/><geom type="sphere" size="0.05"/></body>',
    )
    refusal = (
        "the MJCF moves {'arm': 'slide'}, and the description's wheels, arms and fingers turn and its lift "
        "slides, {'arm': 'hinge', 'left_wheel_joint': 'hinge', 'lift_joint': 'slide', 'right_wheel_joint': "
        "'hinge'}: pin in sim_base_images/waldo_catalogue.py the release whose MJCF Waldo's tools/botshare "
        "wrote from this description"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        builder.build_stage(release, _bare(), tmp_path / "stage")


@pytest.mark.parametrize(
    ("actuators", "followers", "refusal"),
    [
        ("", {}, "joint 'arm': no actuator drives it and the description has it follow no joint"),
        (_SERVO, {"arm": "leader"}, "joint 'arm': the description has it follow 'leader', and an actuator"),
    ],
    ids=["undriven", "driven_follower"],
)
def test_a_limb_joint_driven_otherwise_than_the_description_has_it_follow_is_refused(actuators, followers, refusal):
    model = mujoco.MjModel.from_xml_string(_JOINT_MJCF.format(joint=_HINGE, actuators=actuators))
    description = builder.Description(
        digest="digest",
        root_link="world",
        wheels=(),
        lift="lift_joint",
        limbs=("arm",),
        followers=followers,
        limits={"arm": _ARM_LIMITS},
        child_links={},
        fixed={},
    )
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        builder.define_limb_joint(Usd.Stage.CreateInMemory(), model, model.joint("arm").id, {}, description)
