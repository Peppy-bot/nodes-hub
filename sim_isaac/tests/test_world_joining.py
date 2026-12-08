"""What is authored on a robot as it joins, against real USD: the posture its
model starts in, written to each joint's PhysX state and to the target of
each joint's drive in the units USD keeps them in, each finger that mimics
another bound to it, and gravity taken off the robot's own links and off
nothing else on the stage; and what is read off its stage as it joins, each
wheel's rate loop, the mass its lift's slide carries and the slide's position
drive."""

import dataclasses
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import robot_description_py
from robot_description_py import FingerSpan, Mimic

pytest.importorskip("pxr", reason="USD Python wheels are unavailable on this platform")

from pxr import Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402  pylint: disable=C0413
from entries import entry  # noqa: E402  pylint: disable=C0413
from sim_robot_core.models import Gripper, ModelEntry  # noqa: E402  pylint: disable=C0413

from _world import known, world_module  # noqa: E402  pylint: disable=C0413

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import isaac_models  # noqa: E402  pylint: disable=C0413

_ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def _so101_stage():
    """An SO-101 as its entry expects it on the stage: a prim per link under
    the robot's prim, and a revolute joint named after each joint of the
    shared entry, kept under a scope as an importer leaves them."""
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/charlo", "Xform")
    for link in ("base_link", "shoulder_link", "gripper_link"):
        body = UsdGeom.Xform.Define(stage, f"/World/charlo/{link}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
    for joint in (*_ARM_JOINTS, "gripper"):
        UsdPhysics.RevoluteJoint.Define(stage, f"/World/charlo/joints/{joint}")
    return stage, root


def _state(stage, joint: str, kind: str):
    return stage.GetPrimAtPath(f"/World/charlo/joints/{joint}").GetAttribute(
        f"state:{kind}:physics:position"
    )


def _target(stage, joint: str, kind: str):
    prim = stage.GetPrimAtPath(f"/World/charlo/joints/{joint}")
    return UsdPhysics.DriveAPI(prim, kind).GetTargetPositionAttr()


def _model_starting_in(posture: dict, joints=("slide", "hinge")):
    """A model whose one arm moves `joints` and starts in `posture`."""
    rig = entry("rig", arms={"arm": list(joints)}, start_posture=posture)
    return isaac_models.stood(
        "rig", rig, isaac_models.parse("rig", {"stage": "rig/rig.usd", "articulation_root": "."}), {}, {}, "base_link"
    )


class TestStartPosture:
    def test_an_so101_starts_at_its_home_state_and_is_held_there(self):
        world = world_module()
        stage, root = _so101_stage()
        so101 = known("so101")

        world.World._start_in_posture(root, so101)

        # The arm at its home state and the jaw closed.
        posture = so101.entry.start_posture
        assert set(posture) == {*_ARM_JOINTS, "gripper"}
        for joint, position in posture.items():
            # USD keeps a revolute joint's position in degrees.
            degrees = pytest.approx(math.degrees(position), abs=1e-4)
            assert _state(stage, joint, "angular").Get() == degrees
            assert _target(stage, joint, "angular").Get() == degrees
            prim = stage.GetPrimAtPath(f"/World/charlo/joints/{joint}")
            # usd-core does not register PhysX's schemas, so the applied
            # schema is read as authored.
            applied = prim.GetMetadata("apiSchemas").ApplyOperations([])
            assert f"{world.JOINT_STATE_API}:angular" in applied
            assert "PhysicsDriveAPI:angular" in applied

    def test_a_joint_the_posture_does_not_name_is_left_as_its_stage_has_it(self):
        world = world_module()
        stage, root = _so101_stage()
        # A joint of the stage that no limb of the description moves.
        UsdPhysics.RevoluteJoint.Define(stage, "/World/charlo/joints/idler")
        so101 = known("so101")

        world.World._start_in_posture(root, so101)

        assert "idler" not in so101.entry.start_posture
        assert not _state(stage, "idler", "angular").IsValid()
        assert not _target(stage, "idler", "angular").IsValid()

    def test_a_prismatic_joint_starts_in_metres_and_a_revolute_one_in_degrees(self):
        world = world_module()
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/charlo", "Xform")
        UsdPhysics.PrismaticJoint.Define(stage, "/World/charlo/joints/slide")
        UsdPhysics.RevoluteJoint.Define(stage, "/World/charlo/joints/hinge")

        world.World._start_in_posture(
            root, _model_starting_in({"slide": 0.02, "hinge": math.pi / 2})
        )

        assert _state(stage, "slide", "linear").Get() == pytest.approx(0.02)
        assert _target(stage, "slide", "linear").Get() == pytest.approx(0.02)
        assert _state(stage, "hinge", "angular").Get() == pytest.approx(90.0)
        assert _target(stage, "hinge", "angular").Get() == pytest.approx(90.0)

    def test_a_posture_naming_a_joint_the_stage_lacks_is_refused_with_its_name(self):
        world = world_module()
        stage, root = _so101_stage()
        stage.RemovePrim("/World/charlo/joints/wrist_roll")

        with pytest.raises(
            RuntimeError,
            match=r"the so101 entry starts joints not in so101/so101\.usd: \['wrist_roll'\]",
        ):
            world.World._start_in_posture(root, known("so101"))

    def test_a_link_named_like_a_joint_is_not_taken_for_it(self):
        world = world_module()
        stage, root = _so101_stage()
        stage.RemovePrim("/World/charlo/joints/wrist_roll")
        UsdGeom.Xform.Define(stage, "/World/charlo/wrist_roll")

        with pytest.raises(RuntimeError, match=r"\['wrist_roll'\]"):
            world.World._start_in_posture(root, known("so101"))

    def test_a_joint_a_posture_cannot_place_is_refused(self):
        world = world_module()
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/charlo", "Xform")
        UsdPhysics.SphericalJoint.Define(stage, "/World/charlo/joints/ball")

        with pytest.raises(RuntimeError, match="a robot's limbs move revolute and prismatic joints"):
            world.World._start_in_posture(
                root, _model_starting_in({"ball": 0.1}, joints=("ball",))
            )

    def test_each_robot_is_placed_on_its_own_joints(self):
        """Two robots of one model share every joint name, and each is
        placed under its own prim."""
        world = world_module()
        stage, root = _so101_stage()
        other = stage.DefinePrim("/World/delta", "Xform")
        UsdPhysics.RevoluteJoint.Define(stage, "/World/delta/joints/shoulder_pan")

        world.World._start_in_posture(root, known("so101"))

        assert other.IsValid()
        untouched = stage.GetPrimAtPath("/World/delta/joints/shoulder_pan")
        assert not untouched.GetAttribute("state:angular:physics:position").IsValid()


def _openarm_v2_stage():
    """An OpenArm v2 as its entry expects it on the stage: a revolute joint
    along X named after each joint of the shared entry, under a scope."""
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/charlo", "Xform")
    for joint in known("openarm_v2").entry.joints():
        UsdPhysics.RevoluteJoint.Define(stage, f"/World/charlo/joints/{joint}")
    return stage, root


def _mimic(stage, joint: str, instance: str):
    """The gearing, the offset and the joint followed of the mimic `joint`
    of /World/charlo carries on its degree of freedom `instance`."""
    prim = stage.GetPrimAtPath(f"/World/charlo/joints/{joint}")
    prefix = f"physxMimicJoint:{instance}"
    return (
        prim.GetAttribute(f"{prefix}:gearing").Get(),
        prim.GetAttribute(f"{prefix}:offset").Get(),
        prim.GetRelationship(f"{prefix}:referenceJoint").GetTargets(),
    )


def _rig_of_followers(*pairs):
    """A model whose one gripper drives the first joint of each of `pairs`,
    (followed, follower, multiplier, offset), and has the second follow it."""
    joints, spans, mimics = [], [], []
    for followed, follower, multiplier, offset in pairs:
        joints += [followed, follower]
        spans += [FingerSpan(0.0, 1.0), FingerSpan(offset, offset + multiplier)]
        mimics += [None, Mimic(followed, multiplier, offset)]
    rig = ModelEntry(
        model="rig",
        arms=(),
        grippers=(
            Gripper(name="gripper", joints=tuple(joints), spans=tuple(spans), mimics=tuple(mimics)),
        ),
        cameras=(),
        lidars=(),
        start_posture={joint: 0.0 for joint in joints},
        base=None,
        lift=None,
    )
    raw = {"stage": "rig/rig.usd", "articulation_root": "."}
    return isaac_models.stood("rig", rig, isaac_models.parse("rig", raw), {}, {}, "base_link")


class TestFollowers:
    def test_an_openarms_second_finger_follows_its_first_one_to_one_and_has_no_drive(self):
        world = world_module()
        stage, root = _openarm_v2_stage()
        openarm = known("openarm_v2")

        world.World._start_in_posture(root, openarm)
        world.World._couple_followers(root, openarm)

        for side in ("left", "right"):
            followed, follower = (f"openarm_{side}_finger_joint{n}" for n in (1, 2))
            prim = stage.GetPrimAtPath(f"/World/charlo/joints/{follower}")
            applied = prim.GetMetadata("apiSchemas").ApplyOperations([])
            assert f"{world.MIMIC_JOINT_API}:rotX" in applied
            assert _mimic(stage, follower, "rotX") == (
                -1.0,
                0.0,
                [Sdf.Path(f"/World/charlo/joints/{followed}")],
            )
            # Both start closed; the followed finger's drive holds the pair.
            assert _state(stage, follower, "angular").Get() == pytest.approx(0.0)
            assert not _target(stage, follower, "angular").IsValid()
            assert _target(stage, followed, "angular").Get() == pytest.approx(0.0)

    def test_a_follower_stands_at_its_multiplier_and_offset_in_the_stages_unit(self):
        world = world_module()
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/charlo", "Xform")
        for name in ("hinge", "hinge_mirror"):
            UsdPhysics.RevoluteJoint.Define(stage, f"/World/charlo/joints/{name}")
        for name in ("slide", "slide_mirror"):
            UsdPhysics.PrismaticJoint.Define(stage, f"/World/charlo/joints/{name}").CreateAxisAttr("Y")
        rig = _rig_of_followers(("hinge", "hinge_mirror", -1.0, 0.1), ("slide", "slide_mirror", 2.0, 0.01))

        world.World._couple_followers(root, rig)

        # position + gearing * followed + offset = 0, the offset in degrees on
        # a revolute joint and in metres on a prismatic one.
        gearing, offset, followed = _mimic(stage, "hinge_mirror", "rotX")
        assert (gearing, followed) == (1.0, [Sdf.Path("/World/charlo/joints/hinge")])
        assert offset == pytest.approx(-math.degrees(0.1))
        gearing, offset, followed = _mimic(stage, "slide_mirror", "rotY")
        assert (gearing, followed) == (-2.0, [Sdf.Path("/World/charlo/joints/slide")])
        assert offset == pytest.approx(-0.01)

    def test_a_follower_of_another_kind_than_the_joint_it_follows_is_refused(self):
        world = world_module()
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/charlo", "Xform")
        UsdPhysics.PrismaticJoint.Define(stage, "/World/charlo/joints/slide")
        UsdPhysics.RevoluteJoint.Define(stage, "/World/charlo/joints/hinge")

        with pytest.raises(
            RuntimeError,
            match=r"the rig entry has 'hinge' follow 'slide', and rig/rig\.usd makes one angular and "
            r"the other linear: a finger follows a joint of its own kind",
        ):
            world.World._couple_followers(root, _rig_of_followers(("slide", "hinge", 1.0, 0.0)))

    def test_a_follower_the_stage_lacks_is_refused_with_its_name(self):
        world = world_module()
        stage = Usd.Stage.CreateInMemory()
        root = stage.DefinePrim("/World/charlo", "Xform")
        UsdPhysics.RevoluteJoint.Define(stage, "/World/charlo/joints/hinge")

        with pytest.raises(
            RuntimeError,
            match=r"the rig entry couples finger joints not in rig/rig\.usd: \['hinge_mirror'\]",
        ):
            world.World._couple_followers(
                root, _rig_of_followers(("hinge", "hinge_mirror", 1.0, 0.0))
            )


class TestGravityCompensation:
    def test_gravity_comes_off_every_link_of_the_robot_and_off_nothing_else(self):
        world = world_module()
        stage, root = _so101_stage()
        # A spawned object, and another robot, beside it on the stage.
        crate = UsdGeom.Xform.Define(stage, "/World/RuntimeObjects/crate").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(crate)
        other = UsdGeom.Xform.Define(stage, "/World/delta/base_link").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(other)

        compensated = world.World._compensate_gravity(root)

        assert compensated == 3
        for link in ("base_link", "shoulder_link", "gripper_link"):
            prim = stage.GetPrimAtPath(f"/World/charlo/{link}")
            assert prim.GetAttribute(world.DISABLE_GRAVITY).Get() is True
            applied = prim.GetMetadata("apiSchemas").ApplyOperations([])
            assert world.PHYSX_RIGID_BODY_API in applied
        for prim in (crate, other):
            assert not prim.GetAttribute(world.DISABLE_GRAVITY).IsValid()

    def test_a_prim_that_is_no_rigid_body_is_left_alone(self):
        world = world_module()
        stage, root = _so101_stage()

        world.World._compensate_gravity(root)

        scope = stage.GetPrimAtPath("/World/charlo/joints")
        assert not scope.GetAttribute(world.DISABLE_GRAVITY).IsValid()
        assert not root.GetAttribute(world.DISABLE_GRAVITY).IsValid()

    def test_links_are_reached_by_what_they_are_not_by_what_they_are_called(self):
        """The SO-101's links carry no robot's prefix."""
        world = world_module()
        stage, root = _so101_stage()

        assert world.World._compensate_gravity(root) == 3


def _described_stage(model: str, slack: float = 0.0):
    """A stage of `model` whose joints are its description's: each joint a
    limb moves a revolute or prismatic joint under a scope, its limits the
    description's in USD's units and single precision, each finger that
    follows another `slack` of its travel wider on each side, as an importer
    leaves a mimic joint."""
    model_known = known(model)
    followers = {joint for gripper in model_known.entry.grippers for joint, _ in gripper.followers()}
    kinds = {
        joint.get("name"): joint.get("type")
        for joint in ET.fromstring(robot_description_py.model(model).urdf).findall("joint")
    }
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/charlo", "Xform")
    for name, (lower, upper) in model_known.position_limits.items():
        widen = slack * (upper - lower) if name in followers else 0.0
        lower, upper = lower - widen, upper + widen
        path = f"/World/charlo/joints/{name}"
        if kinds[name] == "prismatic":
            joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        else:
            joint = UsdPhysics.RevoluteJoint.Define(stage, path)
            lower, upper = math.degrees(lower), math.degrees(upper)
        joint.CreateLowerLimitAttr(float(np.float32(lower)))
        joint.CreateUpperLimitAttr(float(np.float32(upper)))
    return stage, root, model_known


class TestStageHeldToTheDescription:
    @pytest.mark.parametrize("model", ["openarm_v1", "openarm_v2", "so101"])
    def test_a_stage_of_the_descriptions_joints_and_limits_is_held(self, model):
        world = world_module()
        _, root, model_known = _described_stage(model)

        world.World._hold_to_description(root, model_known)

    def test_a_limit_off_the_descriptions_is_refused_naming_the_joint(self):
        world = world_module()
        stage, root, model_known = _described_stage("openarm_v2")
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/charlo/joints/openarm_left_joint2"))
        joint.GetUpperLimitAttr().Set(joint.GetUpperLimitAttr().Get() + 0.5)

        with pytest.raises(RuntimeError, match=r"openarm/openarm_bimanual_v2\.usd is not the openarm_v2 its description describes: 'openarm_left_joint2' moves over"):
            world.World._hold_to_description(root, model_known)

    @pytest.mark.parametrize("model", ["openarm_v1", "openarm_v2"])
    def test_a_follower_finger_held_wider_than_its_description_is_held(self, model):
        world = world_module()
        _, root, model_known = _described_stage(model, slack=0.1)

        world.World._hold_to_description(root, model_known)

    def test_a_follower_finger_held_narrower_than_its_description_is_refused(self):
        world = world_module()
        _, root, model_known = _described_stage("openarm_v2", slack=-0.1)

        with pytest.raises(RuntimeError, match=r"'openarm_left_finger_joint2' moves over"):
            world.World._hold_to_description(root, model_known)

    def test_a_joint_the_description_fixes_is_held_while_it_is_locked(self):
        world = world_module()
        stage, root, model_known = _described_stage("openarm_v1")
        hand = UsdPhysics.RevoluteJoint.Define(stage, "/World/charlo/joints/openarm_left_hand")
        hand.CreateLowerLimitAttr(0.0)
        hand.CreateUpperLimitAttr(5.7e-13)

        world.World._hold_to_description(root, model_known)

        hand.GetUpperLimitAttr().Set(10.0)
        with pytest.raises(RuntimeError, match=r"'openarm_left_hand' moves over \[0, 0\.174533\], and the description moves no joint"):
            world.World._hold_to_description(root, model_known)

    def test_a_joint_the_stage_lacks_is_refused(self):
        world = world_module()
        stage, root, model_known = _described_stage("so101")
        stage.RemovePrim("/World/charlo/joints/wrist_roll")

        with pytest.raises(RuntimeError, match=r"'wrist_roll' is no revolute or prismatic joint of it"):
            world.World._hold_to_description(root, model_known)


_WHEELS = {"left_wheel_joint": "left_wheel_link", "right_wheel_joint": "right_wheel_link"}


# Each wheel's rate loop as a stage authors it: a velocity drive of its
# proportional gain, per degree, capped at its torque, and its integral gain:
# 128 and 64, and 96 and 32 N m/rad.
_LOOPS = {
    "left_wheel_joint": (math.radians(128.0), 16.0, 64.0),
    "right_wheel_joint": (math.radians(96.0), 12.0, 32.0),
}
_INTEGRAL_GAIN = "peppy:rateLoop:integralGain"


def _rolling_stage():
    """A botshare base as its entry expects it on the stage: its robot frame,
    base_footprint, a rigid body no joint moves, and each wheel a rigid body
    on a revolute joint without limits that carries its rate loop, kept
    under a scope."""
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/delta", "Xform")
    for link in ("base_footprint", *_WHEELS.values()):
        UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Xform.Define(stage, f"/World/delta/{link}").GetPrim())
    for joint, wheel in _WHEELS.items():
        revolute = UsdPhysics.RevoluteJoint.Define(stage, f"/World/delta/joints/{joint}")
        revolute.CreateBody0Rel().SetTargets(["/World/delta/base_footprint"])
        revolute.CreateBody1Rel().SetTargets([f"/World/delta/{wheel}"])
        drive = UsdPhysics.DriveAPI.Apply(revolute.GetPrim(), "angular")
        damping, cap, integral = _LOOPS[joint]
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(damping)
        drive.CreateMaxForceAttr(cap)
        revolute.GetPrim().CreateAttribute(_INTEGRAL_GAIN, Sdf.ValueTypeNames.Float, True).Set(integral)
    return stage, root, known("botshare_base")


class TestARollingStage:
    def test_a_base_standing_free_on_wheels_that_turn_without_end_is_held(self):
        world = world_module()
        _, root, model_known = _rolling_stage()

        world.World._hold_to_description(root, model_known)

    def test_a_wheel_with_limits_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        wheel = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/World/delta/joints/left_wheel_joint"))
        wheel.CreateLowerLimitAttr(-180.0)
        wheel.CreateUpperLimitAttr(180.0)

        with pytest.raises(
            RuntimeError,
            match=r"'left_wheel_joint' moves over \[-3\.14159, 3\.14159\] where the description gives \[-inf, inf\]",
        ):
            world.World._hold_to_description(root, model_known)

    def test_a_base_held_to_the_world_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        fixed = UsdPhysics.FixedJoint.Define(stage, "/World/delta/root_joint")
        fixed.CreateBody1Rel().SetTargets(["/World/delta/base_footprint"])

        with pytest.raises(RuntimeError, match=r"'root_joint' holds it to the world, and a robot that rolls stands free"):
            world.World._hold_to_description(root, model_known)

    def test_a_robot_frame_that_is_no_rigid_body_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        stage.GetPrimAtPath("/World/delta/base_footprint").RemoveAPI(UsdPhysics.RigidBodyAPI)

        with pytest.raises(RuntimeError, match=r"its robot frame 'base_footprint' is no rigid body of it"):
            world.World._hold_to_description(root, model_known)

    def test_a_robot_frame_hung_from_another_body_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        hung = UsdPhysics.FixedJoint.Define(stage, "/World/delta/joints/hang")
        hung.CreateBody0Rel().SetTargets(["/World/delta/left_wheel_link"])
        hung.CreateBody1Rel().SetTargets(["/World/delta/base_footprint"])

        with pytest.raises(RuntimeError, match=r"'hang' hangs its robot frame 'base_footprint' from another body"):
            world.World._hold_to_description(root, model_known)


class TestAWheelsLoop:
    def test_each_wheel_runs_the_loop_its_stage_carries_left_then_right(self):
        world = world_module()
        _, root, model_known = _rolling_stage()

        loops = world.World._wheel_loops(root, model_known)

        assert world.INTEGRAL_GAIN_ATTRIBUTE == _INTEGRAL_GAIN
        assert [(loop.proportional_gain, loop.integral_gain, loop.max_torque) for loop in loops] == [
            (pytest.approx(128.0), pytest.approx(64.0), pytest.approx(16.0)),
            (pytest.approx(96.0), pytest.approx(32.0), pytest.approx(12.0)),
        ]

    def test_a_robot_with_no_base_runs_no_loop(self):
        world = world_module()
        _, root, model_known = _described_stage("so101")

        assert world.World._wheel_loops(root, model_known) == ()

    def test_a_wheel_whose_drive_has_a_stiffness_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        prim = stage.GetPrimAtPath("/World/delta/joints/right_wheel_joint")
        UsdPhysics.DriveAPI(prim, "angular").GetStiffnessAttr().Set(1.0)

        with pytest.raises(RuntimeError, match=r"drives the wheel 'right_wheel_joint' with no velocity drive"):
            world.World._wheel_loops(root, model_known)

    def test_a_wheel_with_no_drive_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        stage.GetPrimAtPath("/World/delta/joints/left_wheel_joint").RemoveAPI(UsdPhysics.DriveAPI, "angular")

        with pytest.raises(RuntimeError, match=r"drives the wheel 'left_wheel_joint' with no velocity drive"):
            world.World._wheel_loops(root, model_known)

    @pytest.mark.parametrize(
        ("attribute", "named"),
        [
            ("drive:angular:physics:damping", "damping"),
            ("drive:angular:physics:maxForce", "maximum force"),
            (_INTEGRAL_GAIN, _INTEGRAL_GAIN),
        ],
    )
    @pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_wheel_whose_loop_takes_no_positive_number_is_refused(self, attribute, named, value):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        stage.GetPrimAtPath("/World/delta/joints/right_wheel_joint").GetAttribute(attribute).Set(value)

        with pytest.raises(RuntimeError, match=rf"gives the wheel 'right_wheel_joint' \{{'{named}'"):
            world.World._wheel_loops(root, model_known)

    def test_a_wheel_with_no_integral_gain_is_refused(self):
        world = world_module()
        stage, root, model_known = _rolling_stage()
        stage.GetPrimAtPath("/World/delta/joints/left_wheel_joint").RemoveProperty(_INTEGRAL_GAIN)

        with pytest.raises(RuntimeError, match=rf"gives the wheel 'left_wheel_joint' \{{'{_INTEGRAL_GAIN}': None\}}"):
            world.World._wheel_loops(root, model_known)

    def test_a_wheels_drive_capped_at_nothing_is_refused(self):
        """A drive left at USD's default force has no cap."""
        world = world_module()
        stage, root, model_known = _rolling_stage()
        stage.GetPrimAtPath("/World/delta/joints/left_wheel_joint").GetAttribute(
            "drive:angular:physics:maxForce"
        ).Clear()

        with pytest.raises(RuntimeError, match=r"gives the wheel 'left_wheel_joint' \{'maximum force': inf\}"):
            world.World._wheel_loops(root, model_known)


# The stiffness of the lifting stage's slide drive (N/m).
_SLIDE_STIFFNESS = 26000.0


def _lifting_stage(masses: dict[str, float]):
    """botshare's OpenArm-ready platform as the mass its lift carries and the
    drive of its slide read it: each body of `masses` a rigid body of that
    mass under the robot's prim, the slide hanging the carriage from the
    robot frame on a linear position drive capped at the lift's largest
    force, an arm link and a finger hanging from the carriage joint by joint,
    and a wheel from the robot frame."""
    platform = known("botshare_openarm_v2")
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/World/lima", "Xform")
    for body, mass in masses.items():
        prim = UsdGeom.Xform.Define(stage, f"/World/lima/{body}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    for joint, kind, parent, child in (
        ("lift_joint", UsdPhysics.PrismaticJoint, "base_footprint", "lift_carriage_link"),
        ("openarm_left_joint1", UsdPhysics.RevoluteJoint, "lift_carriage_link", "openarm_left_link1"),
        ("openarm_left_finger_joint1", UsdPhysics.RevoluteJoint, "openarm_left_link1", "openarm_left_left_finger"),
        ("left_wheel_joint", UsdPhysics.RevoluteJoint, "base_footprint", "left_wheel_link"),
    ):
        hung = kind.Define(stage, f"/World/lima/joints/{joint}")
        hung.CreateBody0Rel().SetTargets([f"/World/lima/{parent}"])
        hung.CreateBody1Rel().SetTargets([f"/World/lima/{child}"])
    slide = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/World/lima/joints/lift_joint"), "linear")
    slide.CreateStiffnessAttr(_SLIDE_STIFFNESS)
    slide.CreateMaxForceAttr(platform.entry.lift.max_effort)
    return stage, root, platform


# What each body of the lifting stage weighs (kg): what the slide carries
# sums to 7.5.
_MASSES = {
    "base_footprint": 40.0,
    "left_wheel_link": 2.0,
    "lift_carriage_link": 4.0,
    "openarm_left_link1": 3.0,
    "openarm_left_left_finger": 0.5,
}


class TestTheLiftsLoad:
    def test_the_slide_carries_the_body_it_moves_and_every_body_hanging_from_it(self):
        world = world_module()
        _, root, model_known = _lifting_stage(_MASSES)

        assert world.World._carried_mass(root, model_known) == pytest.approx(7.5)

    def test_a_robot_with_no_lift_carries_nothing(self):
        world = world_module()
        _, root, model_known = _rolling_stage()

        assert world.World._carried_mass(root, model_known) is None

    @pytest.mark.parametrize("mass", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_carried_body_whose_mass_is_no_positive_number_is_refused_naming_it(self, mass):
        world = world_module()
        _, root, model_known = _lifting_stage({**_MASSES, "openarm_left_left_finger": mass})

        with pytest.raises(
            RuntimeError,
            match=r"gives the bodies the slide 'lift_joint' of its lift carries \{'openarm_left_left_finger'",
        ):
            world.World._carried_mass(root, model_known)

    def test_a_carried_body_with_no_mass_is_refused_naming_it(self):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        stage.GetPrimAtPath("/World/lima/openarm_left_link1").RemoveAPI(UsdPhysics.MassAPI)

        with pytest.raises(RuntimeError, match=r"\{'openarm_left_link1': None\}"):
            world.World._carried_mass(root, model_known)

    def test_a_stage_with_no_slide_is_refused(self):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        stage.RemovePrim("/World/lima/joints/lift_joint")

        with pytest.raises(RuntimeError, match=r"has no joint 'lift_joint', the slide of its lift"):
            world.World._carried_mass(root, model_known)

    def test_a_slide_that_hangs_no_body_is_refused(self):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        UsdPhysics.Joint(stage.GetPrimAtPath("/World/lima/joints/lift_joint")).GetBody1Rel().ClearTargets(True)

        with pytest.raises(RuntimeError, match=r"hangs no body from the slide 'lift_joint' of its lift"):
            world.World._carried_mass(root, model_known)


class TestASlidesDrive:
    def test_a_slide_on_a_position_drive_and_a_robot_with_no_lift_are_held(self):
        world = world_module()
        _lifting, root, model_known = _lifting_stage(_MASSES)
        _rolling, base_root, base_known = _rolling_stage()

        world.World._hold_slide_to_a_position_drive(root, model_known)
        world.World._hold_slide_to_a_position_drive(base_root, base_known)

    def test_a_slide_with_no_drive_is_refused(self):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        stage.GetPrimAtPath("/World/lima/joints/lift_joint").RemoveAPI(UsdPhysics.DriveAPI, "linear")

        with pytest.raises(RuntimeError, match=r"drives the slide 'lift_joint' of its lift with no position drive"):
            world.World._hold_slide_to_a_position_drive(root, model_known)

    @pytest.mark.parametrize("stiffness", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_slide_whose_drive_has_no_positive_stiffness_is_refused(self, stiffness):
        """A drive with no stiffness holds a velocity, and the slide's targets
        are positions."""
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        prim = stage.GetPrimAtPath("/World/lima/joints/lift_joint")
        UsdPhysics.DriveAPI(prim, "linear").GetStiffnessAttr().Set(stiffness)

        with pytest.raises(RuntimeError, match=r"drives the slide 'lift_joint' of its lift with no position drive"):
            world.World._hold_slide_to_a_position_drive(root, model_known)

    @pytest.mark.parametrize("damping", [-1.0, float("inf"), float("nan")])
    def test_a_slide_whose_drive_has_no_finite_damping_of_0_or_more_is_refused(self, damping):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        prim = stage.GetPrimAtPath("/World/lima/joints/lift_joint")
        UsdPhysics.DriveAPI(prim, "linear").CreateDampingAttr(damping)

        with pytest.raises(RuntimeError, match=r"gives the drive of the slide 'lift_joint' of its lift the damping"):
            world.World._hold_slide_to_a_position_drive(root, model_known)

    @pytest.mark.parametrize("share", [0.5, 1.0 + 1e-5, float("inf"), float("nan")])
    def test_a_slide_whose_drive_is_capped_at_another_force_than_its_lifts_is_refused(self, share):
        """The cap of an older effort, or none: MuJoCo refuses the same servo
        as the robot stands (sim_robot_core.position_servo)."""
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        effort = model_known.entry.lift.max_effort
        prim = stage.GetPrimAtPath("/World/lima/joints/lift_joint")
        UsdPhysics.DriveAPI(prim, "linear").GetMaxForceAttr().Set(effort * share)

        with pytest.raises(
            RuntimeError,
            match=rf"caps the drive of the slide 'lift_joint' of its lift at .+ N, and the lift's largest force "
            rf"is {effort:g} N",
        ):
            world.World._hold_slide_to_a_position_drive(root, model_known)

    def test_a_slide_whose_drive_is_left_at_usds_default_force_is_refused(self):
        """USD's default force caps nothing."""
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        stage.GetPrimAtPath("/World/lima/joints/lift_joint").GetAttribute("drive:linear:physics:maxForce").Clear()

        with pytest.raises(RuntimeError, match=r"caps the drive of the slide 'lift_joint' of its lift at inf N"):
            world.World._hold_slide_to_a_position_drive(root, model_known)

    def test_a_cap_the_stage_keeps_in_single_precision_is_the_lifts_force(self):
        world = world_module()
        stage, root, platform = _lifting_stage(_MASSES)
        effort = 812.3
        lift = dataclasses.replace(platform.entry.lift, max_effort=effort)
        model_known = dataclasses.replace(platform, entry=dataclasses.replace(platform.entry, lift=lift))
        drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/lima/joints/lift_joint"), "linear")
        drive.GetMaxForceAttr().Set(effort)

        assert drive.GetMaxForceAttr().Get() != effort
        world.World._hold_slide_to_a_position_drive(root, model_known)

    def test_a_stage_with_no_slide_is_refused(self):
        world = world_module()
        stage, root, model_known = _lifting_stage(_MASSES)
        stage.RemovePrim("/World/lima/joints/lift_joint")

        with pytest.raises(RuntimeError, match=r"has no joint 'lift_joint', the slide of its lift"):
            world.World._hold_slide_to_a_position_drive(root, model_known)
