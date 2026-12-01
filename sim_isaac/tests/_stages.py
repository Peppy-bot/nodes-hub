"""What the stage suites of the robots that roll check of a stage that
scripts/mujoco_usd.py writes from a MuJoCo model of Waldo's catalogue
(define_rolling_robot): where each prim stands, what each body weighs, the
place of every geom on the body it is fused into, the place of every link of
the URDF, the wheels' joints and rate loops as the model gives them and as
the engine reads them back, the contact of the tires and the casters, the
colour each drawn geom takes and the lidar's mount; and a release of a model
a test writes itself."""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from control_core_py.geometry import rotation_of

pytest.importorskip("mujoco")
pytest.importorskip("pxr")
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402  pylint: disable=C0413

_SIM_ISAAC_DIR = Path(__file__).resolve().parents[1]
for _directory in (_SIM_ISAAC_DIR / "scripts", _SIM_ISAAC_DIR / "engine", _SIM_ISAAC_DIR / "engine" / "exts"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import lidar_sensor  # noqa: E402  pylint: disable=C0413
import mujoco_usd  # noqa: E402  pylint: disable=C0413
from _world import world_module  # noqa: E402  pylint: disable=C0413
from wheel_loop import INTEGRAL_GAIN_ATTRIBUTE  # noqa: E402  pylint: disable=C0413


def transform_of(position, xyzw) -> np.ndarray:
    """The column-vector transform of a pose: `position` and the unit
    quaternion `xyzw`."""
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_of(tuple(xyzw))
    matrix[:3, 3] = position
    return matrix


def world_transform(prim) -> np.ndarray:
    """A prim's world transform as a column-vector matrix."""
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T


def prim_named(stage, robot: str, name: str):
    """The one prim of `stage` named `name` under the robot's prim `robot`."""
    (prim,) = [prim for prim in Usd.PrimRange(stage.GetPrimAtPath(robot)) if prim.GetName() == name]
    return prim


def link_frames(described) -> dict[str, np.ndarray]:
    """Where each link of the robot_description_py description `described`
    stands in its root link's frame with every joint at zero."""
    return {
        frame.child: transform_of(frame.position, frame.orientation) for frame in described.link_frames_at_zero()
    }


def urdf_mass_of(urdf: ET.Element, link: str) -> float:
    mass = urdf.find(f"link[@name='{link}']/inertial/mass")
    return 0.0 if mass is None else float(mass.get("value"))


def _inertia_about(mass: float, centre: np.ndarray, axes: np.ndarray, principal, point: np.ndarray) -> np.ndarray:
    """The inertia tensor about `point` of a body of `mass` at `centre`
    whose principal moments `principal` lie along the columns of `axes`."""
    offset = centre - point
    return axes @ np.diag(principal) @ axes.T + mass * (offset @ offset * np.eye(3) - np.outer(offset, offset))


def combined_in(model, data, frame: int, bodies: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The centre of mass of `bodies` of `model` and their inertia tensor
    about it, in the frame of the body `frame`."""
    to_frame = data.xmat[frame].reshape(3, 3).T
    masses = [float(model.body_mass[body]) for body in bodies]
    centres = [to_frame @ (data.xipos[body] - data.xpos[frame]) for body in bodies]
    axes = [to_frame @ data.ximat[body].reshape(3, 3) for body in bodies]
    centre = sum(m * c for m, c in zip(masses, centres, strict=True)) / sum(masses)
    inertia = sum(
        _inertia_about(m, c, a, model.body_inertia[body], centre)
        for body, m, c, a in zip(bodies, masses, centres, axes, strict=True)
    )
    return centre, inertia


def stood_mass_properties(prim) -> tuple[float, np.ndarray, np.ndarray]:
    """The mass, the centre of mass and the inertia tensor about it that a
    body's MassAPI gives, in the body's frame."""
    api = UsdPhysics.MassAPI(prim)
    axes = api.GetPrincipalAxesAttr().Get()
    rotation = np.array(rotation_of((*axes.GetImaginary(), axes.GetReal())))
    inertia = rotation @ np.diag(api.GetDiagonalInertiaAttr().Get()) @ rotation.T
    return api.GetMassAttr().Get(), np.array(api.GetCenterOfMassAttr().Get()), inertia


def carrier_of(model, mount: int, body: int) -> int:
    """The body of `model` that `body` is fused into: the first body up from
    it that is the mount or that a joint moves."""
    while body != mount and model.body_jntnum[body] == 0:
        body = int(model.body_parentid[body])
    return body


def placed(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The position and the rotation of a column-vector transform, its scale
    taken out of the rotation."""
    rotation = matrix[:3, :3]
    return matrix[:3, 3], rotation / np.linalg.norm(rotation, axis=0)


def same_place(geom, other, turn: float) -> bool:
    """Whether two geoms, each its parent's path, its position and its
    rotation, stand under one prim at one place: their positions within
    1e-6 m and their rotations within 1e-6 and `turn` more."""
    (path, position, rotation), (other_path, other_position, other_rotation) = geom, other
    return (
        path == other_path
        and np.allclose(position, other_position, rtol=0.0, atol=1e-6)
        and np.allclose(rotation, other_rotation, rtol=0.0, atol=1e-6 + turn)
    )


# The unit roundoff of a float32: a Gf.Quatf holds each component of a
# quaternion within this fraction of it.
FLOAT32_ROUNDOFF = 2.0**-24


def quatf_turn(prim) -> float:
    """The largest angle (rad) by which USD's reading of the Gf.Quatf orient
    ops of `prim` and of its ancestors turns it off the rotations they were
    written from: a quaternion whose real part a Gf.Quatf rounds turns by up
    to 2 FLOAT32_ROUNDOFF / |(x, y, z)|, the more the nearer it is to the
    identity, which it stores exactly (0.0102 of vector part turns by
    5.1e-6 rad, within its 1.17e-5)."""
    turn = 0.0
    while prim.IsValid() and not prim.IsPseudoRoot():
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() != UsdGeom.XformOp.TypeOrient:
                continue
            vector = float(np.linalg.norm(list(op.Get().GetImaginary())))
            turn += 2.0 * FLOAT32_ROUNDOFF / vector if vector > 0.0 else 0.0
        prim = prim.GetParent()
    return turn


def bound_physics(prim):
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    return material.GetPrim().GetName() if material else None


def bodies_of(stage, robot: str) -> list[str]:
    """The names of the rigid bodies under the robot's prim `robot`, in the
    stage's order."""
    return [prim.GetName() for prim in stage.GetPrimAtPath(robot).GetChildren() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]


def check_each_body_weighs_the_links_its_fixed_joints_join(stage, robot: str, urdf: ET.Element, fixed: dict) -> dict:
    """Each body weighs what the URDF's links it is fused from weigh: the
    link that is the body and every link its fixed joints join to it
    (mujoco_usd.body_of, `fixed` holding every fixed joint by the link it
    places). Returns that mass of each body, by its name."""
    links = [link.get("name") for link in urdf.findall("link")]
    expected = {
        body: sum(urdf_mass_of(urdf, link) for link in links if mujoco_usd.body_of(link, fixed) == body)
        for body in bodies_of(stage, robot)
    }
    for body, mass in expected.items():
        stood = UsdPhysics.MassAPI(stage.GetPrimAtPath(f"{robot}/{body}")).GetMassAttr().Get()
        assert stood == pytest.approx(mass, rel=1e-6), body
    return expected


def check_the_mount_carries_its_body_and_lidar_link_combined_about_its_frame(
    stage, robot: str, root_link: str, unfused, data, mount: str
) -> None:
    """lidar_link, the body of its own the MJCF gives the lidar's housing,
    welded to the mount, is part of the mount on the stage, the root link's
    body: their masses added, at their joint centre of mass, their inertias
    moved to it. `unfused` is the MJCF compiled with each of its bodies a
    body of its own, and `data` its data with every joint at zero."""
    mount_id, lidar_id = unfused.body(mount).id, unfused.body("lidar_link").id
    assert (unfused.body_parentid[lidar_id], unfused.body_jntnum[lidar_id]) == (mount_id, 0)
    centre, inertia = combined_in(unfused, data, mount_id, [mount_id, lidar_id])

    stood_mass, stood_centre, stood_inertia = stood_mass_properties(stage.GetPrimAtPath(f"{robot}/{root_link}"))

    assert stood_mass == pytest.approx(unfused.body_mass[mount_id] + unfused.body_mass[lidar_id], rel=1e-6)
    assert stood_centre == pytest.approx(centre, abs=1e-6)
    assert stood_inertia == pytest.approx(inertia, abs=1e-6)


def check_every_geom_stands_where_the_model_places_it(stage, robot: str, unfused, data, mount: str, links: dict) -> None:
    """Each geom of the MJCF, compiled with each of its bodies a body of its
    own (`unfused`, `data` with every joint at zero), is drawn or collides
    under the prim of the body that carries it, a body no joint moves fused
    into the body it hangs from, at the place the MJCF gives it, turned off
    it by no more than its stored quaternions allow (`quatf_turn`). Each
    geom stands at one place on the stage, and each geom the stage holds at
    one of the MJCF's. `links` names the link each body of the compiled model
    is (mujoco_usd.links_of_bodies)."""
    mount_id = unfused.body(mount).id

    def carrier_path(geom: int) -> str:
        carrier = unfused.body(carrier_of(unfused, mount_id, int(unfused.geom_bodyid[geom]))).name
        folder = "visuals" if unfused.geom_group[geom] == mujoco_usd.VISUAL_GROUP else "collisions"
        return f"{robot}/{links[carrier]}/{folder}"

    placed_by_model = [
        (carrier_path(geom), data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3)) for geom in range(unfused.ngeom)
    ]
    stood = [
        ((str(prim.GetParent().GetPath()), *placed(world_transform(prim))), quatf_turn(prim))
        for body in bodies_of(stage, robot)
        for folder in ("visuals", "collisions")
        for prim in stage.GetPrimAtPath(f"{robot}/{body}/{folder}").GetChildren()
    ]
    assert [sum(same_place(geom, other, turn) for other, turn in stood) for geom in placed_by_model] == [1] * len(
        placed_by_model
    )
    assert [sum(same_place(geom, other, turn) for other in placed_by_model) for geom, turn in stood] == [1] * len(stood)


def check_every_link_stands_where_the_description_places_it(stage, robot: str, described, fixed: dict) -> None:
    """Each link of the description `described` is one prim under the prim
    of the body that carries it (mujoco_usd.body_of, `fixed` holding every
    fixed joint by the link it places), which a camera hanging from it is
    defined under and a lidar's frame placed by, at the place the
    description gives it with every joint at zero."""
    for link, theirs in link_frames(described).items():
        prim = prim_named(stage, robot, link)
        assert prim.GetPath().HasPrefix(f"{robot}/{mujoco_usd.body_of(link, fixed)}"), link
        ours = world_transform(prim)
        assert ours[:3, 3] == pytest.approx(theirs[:3, 3], abs=1e-6), link
        assert ours[:3, :3] == pytest.approx(theirs[:3, :3], abs=1e-6), link


def check_the_engine_sweeps_the_lidar_from_its_frame_on_the_mount(stage, robot: str, known, described) -> None:
    """The engine mounts the robot's one lidar in the rigid body that carries
    the prim of its parent link: the mount, the root link's body, whose
    colliders its rays pass, at the place the description gives the lidar's
    frame. `known` is the engine's model of the robot."""
    (lidar,) = known.entry.lidars

    lidar_mount = lidar_sensor.mount_of(stage.GetPrimAtPath(robot), known, lidar)

    frame = link_frames(described)[lidar.frame]
    assert lidar_mount.body_path == f"{robot}/{described.root_link}"
    assert lidar_mount.frame_in_body.position == pytest.approx(tuple(frame[:3, 3]), abs=1e-6)
    rotation = np.array(rotation_of(lidar_mount.frame_in_body.orientation.xyzw))
    assert rotation == pytest.approx(frame[:3, :3], abs=1e-6)


def check_the_wheels_turn_without_limits_about_their_axle(
    stage, paths: mujoco_usd.StagePaths, wheels: tuple[str, ...], child_links: dict, root_link: str
) -> None:
    """Each wheel's joint turns about its axle, Y of its frame, without
    limits, from the root link's body to the wheel, its frame on the chassis
    the wheel's place."""
    for joint in wheels:
        link = child_links[joint]
        revolute = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"{paths.joints}/{joint}"))
        assert revolute.GetAxisAttr().Get() == "Y"
        assert revolute.GetLowerLimitAttr().Get() == -math.inf
        assert revolute.GetUpperLimitAttr().Get() == math.inf
        assert [t.name for t in revolute.GetBody0Rel().GetTargets()] == [root_link]
        assert [t.name for t in revolute.GetBody1Rel().GetTargets()] == [link]
        wheel = world_transform(stage.GetPrimAtPath(f"{paths.robot}/{link}"))
        assert tuple(revolute.GetLocalPos0Attr().Get()) == pytest.approx(tuple(wheel[:3, 3]), abs=1e-6)


def check_each_wheel_carries_the_rate_loop_its_model_runs_it_with(
    stage, paths: mujoco_usd.StagePaths, model, wheels: tuple[str, ...]
) -> None:
    """A velocity drive, no stiffness, of the proportional gain per degree
    as USD writes an angular drive's, capped at the loop's torque, the
    integral gain in the joint's attribute of its own, and the armature of
    the model's wheel."""
    for joint in wheels:
        loop = mujoco_usd.rate_loop_of(model, joint)
        assert loop.proportional_gain > 0.0 and loop.integral_gain > 0.0 and loop.cap > 0.0
        prim = stage.GetPrimAtPath(f"{paths.joints}/{joint}")
        drive = UsdPhysics.DriveAPI(prim, "angular")
        assert drive.GetTypeAttr().Get() == "force"
        assert drive.GetStiffnessAttr().Get() == 0.0
        assert drive.GetDampingAttr().Get() == pytest.approx(math.radians(loop.proportional_gain))
        assert drive.GetMaxForceAttr().Get() == pytest.approx(loop.cap)
        assert prim.GetAttribute(INTEGRAL_GAIN_ATTRIBUTE).Get() == pytest.approx(loop.integral_gain)
        armature = model.dof_armature[int(model.jnt_dofadr[model.joint(joint).id])]
        assert prim.GetAttribute("physxJoint:armature").Get() == pytest.approx(armature)


def check_the_engine_runs_the_loop_the_stage_carries(stage, robot: str, model, wheels: tuple[str, ...], known) -> None:
    """What the engine reads back off the stage as each wheel stands is the
    loop the model runs it with. `known` is the engine's model of the
    robot."""
    world = world_module()
    loops = world.World._wheel_loops(stage.GetPrimAtPath(robot), known)
    expected = [mujoco_usd.rate_loop_of(model, joint) for joint in wheels]
    assert [(loop.proportional_gain, loop.integral_gain, loop.max_torque) for loop in loops] == [
        (
            pytest.approx(rate.proportional_gain, rel=1e-6),
            pytest.approx(rate.integral_gain, rel=1e-6),
            pytest.approx(rate.cap),
        )
        for rate in expected
    ]


def check_the_tires_grip_as_the_model_gives_and_the_casters_slide(
    stage, paths: mujoco_usd.StagePaths, model, wheels: tuple[str, ...], child_links: dict, root_link: str
) -> None:
    """Each wheel's one collider, a cylinder, takes the material of its
    tire's MJCF friction, which the larger of two wins; every sphere on the
    root link's body is a caster, as many as the MJCF's colliders that take
    no friction, in the frictionless material the smaller of two wins; and
    every other collider takes no material of its own."""
    for joint in wheels:
        link = child_links[joint]
        wheel = model.body(link).id
        (tire_geom,) = [
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == wheel and model.geom_group[geom] != mujoco_usd.VISUAL_GROUP
        ]
        friction = float(model.geom_friction[tire_geom][0])
        (tire,) = stage.GetPrimAtPath(f"{paths.robot}/{link}/collisions").GetChildren()
        assert tire.IsA(UsdGeom.Cylinder)
        assert bound_physics(tire) == mujoco_usd.tire_name(friction)
        tire_material = stage.GetPrimAtPath(f"{paths.materials}/{mujoco_usd.tire_name(friction)}")
        assert UsdPhysics.MaterialAPI(tire_material).GetDynamicFrictionAttr().Get() == pytest.approx(friction)
        assert tire_material.GetAttribute("physxMaterial:frictionCombineMode").Get() == "max"
    chassis = stage.GetPrimAtPath(f"{paths.robot}/{root_link}/collisions").GetChildren()
    casters = [shape for shape in chassis if shape.IsA(UsdGeom.Sphere)]
    frictionless = [geom for geom in range(model.ngeom) if model.geom_condim[geom] == mujoco_usd.FRICTIONLESS_CONDIM]
    assert len(casters) == len(frictionless)
    assert all(bound_physics(shape) == "caster" for shape in casters)
    assert all(bound_physics(shape) is None for shape in chassis if not shape.IsA(UsdGeom.Sphere))
    wheel_links = {child_links[joint] for joint in wheels}
    others = [
        shape
        for body in bodies_of(stage, paths.robot)
        if body != root_link and body not in wheel_links
        for shape in stage.GetPrimAtPath(f"{paths.robot}/{body}/collisions").GetChildren()
    ]
    assert all(bound_physics(shape) is None for shape in others)
    caster = stage.GetPrimAtPath(f"{paths.materials}/caster")
    assert UsdPhysics.MaterialAPI(caster).GetDynamicFrictionAttr().Get() == 0.0
    assert caster.GetAttribute("physxMaterial:frictionCombineMode").Get() == "min"


def check_every_body_draws_in_its_model_colours_and_hides_its_collisions(stage, robot: str, model) -> None:
    """Each body draws something, each drawn geom in the material of the
    model's name, of its colour, and each body's colliders hide as guides."""
    colors = {model.material(i).name: tuple(float(v) for v in model.mat_rgba[i][:3]) for i in range(model.nmat)}
    for body in bodies_of(stage, robot):
        drawn = stage.GetPrimAtPath(f"{robot}/{body}/visuals").GetChildren()
        assert drawn, body
        for mesh in drawn:
            material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
            name = material.GetPrim().GetName()
            surface = UsdShade.Shader(stage.GetPrimAtPath(f"{material.GetPath()}/surface"))
            assert tuple(surface.GetInput("diffuseColor").Get()) == pytest.approx(colors[name], abs=1e-6)
        collisions = stage.GetPrimAtPath(f"{robot}/{body}/collisions")
        assert UsdGeom.Imageable(collisions).GetPurposeAttr().Get() == "guide"
        assert all(shape.HasAPI(UsdPhysics.CollisionAPI) for shape in collisions.GetChildren())


def release_of_mjcf(directory: Path, robot_id: str, inside: str, assets: str = "") -> Path:
    """A release of the robot `robot_id` in `directory`: its MJCF's mount,
    the body `base`, holds `inside`, and the MJCF's assets are `assets`."""
    (directory / robot_id).mkdir()
    (directory / robot_id / "base.xml").write_text(
        f'<mujoco><asset>{assets}</asset><worldbody><body name="base">'
        f'<geom type="sphere" size="0.2"/>{inside}</body></worldbody></mujoco>'
    )
    (directory / "robots.json").write_text(
        json.dumps([{"id": robot_id, "wrapper": "base.xml", "mount": {"body": "base"}}])
    )
    return directory
