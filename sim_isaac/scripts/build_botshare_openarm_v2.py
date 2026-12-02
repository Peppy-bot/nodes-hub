#!/usr/bin/env python3
"""Build the Isaac Sim stage of botshare's OpenArm-ready platform from its
MuJoCo model.

The platform is botshare.ai's OpenAMRobot 2.0 base with a lift carrying two
OpenArm 2.0 arms, robot_description's model botshare_openarm_v2. Its model is
the one in the release of Waldo's catalogue: the MJCF Waldo's tools/botshare
writes from the platform's URDF, with the base's meshes its tree stages from
botshare's openamr-platform-sw, the arms' collision meshes from Enactic's
openarm_description and their drawn meshes from Enactic's openarm_mujoco. The
MuJoCo node bakes the same model and Waldo loads it, so the three engines
stand the same robot, and the URDF is the one source of its geometry.

MuJoCo compiles the MJCF with its mount body hanging from the world on a free
joint, as Waldo hangs a rolling robot, and each body no joint moves fused into
the body it hangs from (the compiler's fusestatic), and the stage is written
from the compiled model as the botshare base's is (scripts/mujoco_usd.py,
`define_rolling_robot`):

- the mount body is the URDF's root link, base_footprint, with the sum of the
  inertials of every link fixed to it, lidar_link's among them; each body a
  joint moves is the link the URDF joint of the same name places: a wheel,
  the lift's carriage, an arm link or a finger;
- each link the URDF fixes to a body is a prim under the prim of the link it
  hangs from, placed by the URDF's fixed joint, so each camera and the lidar
  stand under the link they hang from, on the body that carries that link;
- each drawn geom is a mesh or a shape in the MJCF's material where the geom
  names one, the arms' and the fingers', else in a material named after its
  mesh, of its colour, or for a shape named after its colour; each collision
  geom a hidden collider, a caster's frictionless and a tire's of the
  friction the MJCF gives it;
- each wheel's hinge is a revolute joint without limits with the wheel's
  armature and its rate loop, as on the base;
- the lift's slide is a prismatic joint along its axis with the
  description's travel and a linear force drive of the MJCF's position servo
  on it: its kp as the drive's stiffness (N/m), its kv as its damping
  (N*s/m) and its force cap, the URDF's effort, as its maximum force (N);
- each arm joint and finger joint is a revolute joint about its axis with
  the description's limits and the MJCF's armature; one that a position
  servo of the MJCF drives has an angular force drive of that servo, its kp
  and kv per degree, as USD writes an angular drive's, and its force cap,
  and one that follows another finger, as the description's mimic and the
  MJCF's equality couple it, has no drive: the engine binds it to the finger
  it follows (engine/world.py);
- each pair of bodies the MJCF's contact excludes, a gripper's two fingers,
  filters each other's contacts;
- the robot's prim roots the articulation with no joint to the world: the
  platform rolls on its wheels.

The joints are the description's wheels, lift, arm joints and fingers, and
the stage refuses any other, and any body the compiled model holds besides
the mount and the bodies those joints move.

CPU only: it needs the `mujoco`, `usd-core`, `numpy`, `robot_description_py`,
`control_core_py` and `sim_robot_core` packages, no Isaac Sim.

    python3 build_botshare_openarm_v2.py --release <staged release> --output <directory> \\
        --date <YYYY-MM-DD> [--archive <bundle.tar.gz>]

`--release` is a directory `waldo_catalogue.py fetch <directory> --robot
botshare_openarm_v2` staged, which holds the platform's model under
botshare_openarm_v2/. The builder refuses any other directory, and gives the
command that stages it.

The output directory holds the bundle: the stage, the license, the licensing
policy and the notice of each of botshare's two repositories, the license of
each of Enactic's two, the provenance of the base's meshes, which gives their
licences, MODIFICATIONS.md, which says how the stage changes the meshes, by
whom and on `--date`, and a manifest of what built it (the release and the
tree the model came from, the digest of this script and of mujoco_usd.py,
the digest robot_description_py gives the platform's model, the date, and
the versions of the tools). `--archive` packs it into the bundle the Isaac
base image downloads, so a build of the same release on the same date packs
to the same bytes.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import robot_description_py
from mujoco_usd import (
    Bundle,
    StagePaths,
    bundle_parser,
    catalogue_entry,
    child_links_of,
    compile_rolling,
    define_articulation_root,
    define_position_drive,
    define_rolling_robot,
    finish_bundle,
    fixed_links_of,
    joint_axis,
    links_of_bodies,
    open_stage,
    place_joint,
    refuse_unlinked_bodies,
    set_armature,
    write_bundle,
)
from pxr import Sdf, UsdPhysics
from sim_robot_core.position_servo import position_servo

ROBOT_ID = "botshare_openarm_v2"
STAGE_FILENAME = "botshare_openarm_v2.usd"
PATHS = StagePaths(robot=f"/{ROBOT_ID}")
# The license files of the repositories the platform's tree stages its parts
# from, each by its name in its repository: botshare's openamr-platform-sw,
# the base's, and openamr-upperbody-sw, the lift's, whose LICENSING.md each
# maps MIT to the software and CERN-OHL-P-2.0 to the meshes derived from the
# hardware's CAD, and Enactic's openarm_description and openarm_mujoco, the
# arms', each under Apache-2.0.
LICENSE_FILES = {
    "openamr-platform-sw": ("LICENSE", "LICENSING.md", "NOTICE.md"),
    "openamr-upperbody-sw": ("LICENSE", "LICENSING.md", "NOTICE.md"),
    "openarm_description": ("LICENSE.txt",),
    "openarm_mujoco": ("LICENSE",),
}
# What the bundle carries beside the stage, each by its path in the model's
# tree: each license file as `<repository>-<name>`, from the tree's
# license/<repository>/, and the provenance of the base's meshes, whose
# licence block gives CERN-OHL-P-2.0 for the chassis meshes derived from the
# hardware's CAD and MIT for the generated envelopes.
NOTICES = {
    **{
        f"{repository}-{name}": f"license/{repository}/{name}"
        for repository, names in LICENSE_FILES.items()
        for name in names
    },
    "PROVENANCE.yaml": "meshes/PROVENANCE.yaml",
}
BUNDLE = Bundle(
    robot_id=ROBOT_ID,
    stage=STAGE_FILENAME,
    builder=Path(__file__),
    license="CERN-OHL-P-2.0, MIT and Apache-2.0",
    upstreams=("meshes/", "assets/", "openarm_mujoco/"),
    changes=(
        "The stage draws the meshes under meshes/visual/ and openarm_mujoco/ and collides with the meshes under "
        "assets/ as the platform's MJCF in Waldo's catalogue does: the triangles of each a USD mesh under the "
        "prim of the body that carries it, each body no joint moves fused into the body it hangs from, at its "
        "place with every joint at zero, a drawn mesh in the material the MJCF draws it in or in one named "
        "after the mesh, of its MJCF colour. The bodies, their inertials and colliders, the wheels' joints and "
        "rate loops, the lift's slide and its servo, and the arms' and fingers' joints and servos come from "
        "that MJCF."
    ),
    notices=NOTICES,
)

_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
# How the MJCF moves each joint, by its joint type.
_MOTIONS = {_HINGE: "hinge", _SLIDE: "slide"}


@dataclass(frozen=True)
class Description:
    """What the builder takes of the platform's description: the digest of
    its model, its root link, its wheel joints, left then right, its lift's
    joint, the joints its arms and fingers move, the joint each finger that
    follows another follows, the limits of the lift's joint and of each arm
    and finger joint, the link each joint of the URDF places, and every
    fixed joint by the link it places."""

    digest: str
    root_link: str
    wheels: tuple[str, str]
    lift: str
    limbs: tuple[str, ...]
    followers: dict[str, str]
    limits: dict[str, robot_description_py.JointLimits]
    child_links: dict[str, str]
    fixed: dict[str, robot_description_py.LinkTransform]


def read_description() -> Description:
    """The platform's description as robot_description_py bundles it. The
    bindings give the root link, the wheels, the lift, the arms and their
    grippers, the joint limits and the fixed joints; ElementTree reads the
    link each joint places. A description that gives no lift is refused."""
    model = robot_description_py.model(ROBOT_ID)
    described = model.description()
    base = described.differential_base()
    lift = described.lift()
    if lift is None:
        raise ValueError(
            f"the description of {ROBOT_ID} gives no lift: its SRDF names a group of the lift's one prismatic "
            "joint, as lift_state defines a lift"
        )
    fingers = [finger for arm in described.arms for finger in arm.gripper.fingers]
    limbs = (*(joint for arm in described.arms for joint in arm.joints), *(finger.joint for finger in fingers))
    return Description(
        digest=model.digest,
        root_link=described.root_link,
        wheels=(base.left.joint, base.right.joint),
        lift=lift.joint,
        limbs=limbs,
        followers={finger.joint: finger.mimic.joint for finger in fingers if finger.mimic is not None},
        limits={joint: described.joint_limits(joint) for joint in (lift.joint, *limbs)},
        child_links=child_links_of(model.urdf),
        fixed=fixed_links_of(described),
    )


def refuse_other_joints(model: mujoco.MjModel, description: Description) -> None:
    """Refuses an MJCF whose hinges and slides are not the description's
    joints, each moved as the description moves it: the wheels and every arm
    and finger joint on a hinge, the lift's joint on a slide."""
    moved = {
        model.joint(joint_id).name: _MOTIONS[int(model.jnt_type[joint_id])]
        for joint_id in range(model.njnt)
        if int(model.jnt_type[joint_id]) in _MOTIONS
    }
    described = {
        **{joint: _MOTIONS[_HINGE] for joint in (*description.wheels, *description.limbs)},
        description.lift: _MOTIONS[_SLIDE],
    }
    if moved != described:
        raise ValueError(
            f"the MJCF moves {dict(sorted(moved.items()))}, and the description's wheels, arms and fingers turn "
            f"and its lift slides, {dict(sorted(described.items()))}: pin in sim_base_images/waldo_catalogue.py "
            "the release whose MJCF Waldo's tools/botshare wrote from this description"
        )


def define_lift_joint(stage, model: mujoco.MjModel, joint: str, links: dict, limit) -> None:
    """The lift's slide: a prismatic joint along its axis between the body
    it hangs from and the carriage, with the description's travel, the
    MJCF's armature and a linear force drive of the slide's position servo,
    its target the slide's position with every joint at zero. A slide no
    servo drives is refused."""
    joint_id = model.joint(joint).id
    axis, turn = joint_axis(model, joint_id)
    servo = position_servo(model, joint, joint_id, limit.effort)
    if servo is None:
        raise ValueError(
            f"the lift's joint '{joint}': no actuator drives it; drive it with one <position> actuator, its kp "
            "and kv the servo's gains"
        )
    prim = UsdPhysics.PrismaticJoint.Define(stage, f"{PATHS.joints}/{joint}")
    place_joint(prim, PATHS, model, joint_id, links, axis, turn)
    prim.CreateLowerLimitAttr(limit.lower)
    prim.CreateUpperLimitAttr(limit.upper)
    define_position_drive(prim, UsdPhysics.Tokens.linear, servo.kp, servo.kv, servo.cap)
    set_armature(prim.GetPrim(), model, joint_id)


def define_limb_joint(stage, model: mujoco.MjModel, joint_id: int, links: dict, description: Description) -> None:
    """An arm joint or a finger joint: a revolute joint about its axis with
    the description's limits, in degrees as USD writes them, and the MJCF's
    armature; one a position servo drives with an angular force drive of
    that servo, per degree, and one that follows another finger with no
    drive. A joint no servo drives that follows no finger, and one a servo
    drives that the description has follow another, are refused."""
    joint = model.joint(joint_id).name
    axis, turn = joint_axis(model, joint_id)
    limit = description.limits[joint]
    servo = position_servo(model, joint, joint_id, limit.effort)
    followed = description.followers.get(joint)
    if servo is None and followed is None:
        raise ValueError(
            f"joint '{joint}': no actuator drives it and the description has it follow no joint; drive it with "
            "one <position> actuator"
        )
    if servo is not None and followed is not None:
        raise ValueError(
            f"joint '{joint}': the description has it follow '{followed}', and an actuator of the MJCF drives "
            "it; drive the joint it follows alone, and couple the two with an equality"
        )
    prim = UsdPhysics.RevoluteJoint.Define(stage, f"{PATHS.joints}/{joint}")
    place_joint(prim, PATHS, model, joint_id, links, axis, turn)
    prim.CreateLowerLimitAttr(math.degrees(limit.lower))
    prim.CreateUpperLimitAttr(math.degrees(limit.upper))
    if servo is not None:
        # USD writes an angular drive's gains per degree.
        define_position_drive(
            prim, UsdPhysics.Tokens.angular, math.radians(servo.kp), math.radians(servo.kv), servo.cap
        )
    set_armature(prim.GetPrim(), model, joint_id)


def filter_excluded_pairs(stage, model: mujoco.MjModel, links: dict) -> None:
    """Each pair of bodies the MJCF's contact excludes, as PhysX's filtered
    pairs: the prim of the pair's first body filters the second's. MuJoCo
    keeps an excluded pair as its signature, the first body's id shifted 16
    bits up plus the second's."""
    for signature in model.exclude_signature:
        first, second = divmod(int(signature), 1 << 16)
        prim = stage.GetPrimAtPath(f"{PATHS.robot}/{links[model.body(first).name]}")
        UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().AddTarget(
            Sdf.Path(f"{PATHS.robot}/{links[model.body(second).name]}")
        )


def build_stage(release: Path, description: Description, output: Path) -> Path:
    model = compile_rolling(release, ROBOT_ID)
    refuse_other_joints(model, description)
    mount = catalogue_entry(release, ROBOT_ID)["mount"]["body"]
    links = links_of_bodies(model, mount, description.root_link, description.child_links)
    refuse_unlinked_bodies(model, links, "joints")
    path, stage, robot = open_stage(output, STAGE_FILENAME, PATHS)
    define_rolling_robot(stage, PATHS, model, links, description.wheels, description.child_links, description.fixed)
    define_lift_joint(stage, model, description.lift, links, description.limits[description.lift])
    for joint_id in range(model.njnt):
        if model.joint(joint_id).name in description.limbs:
            define_limb_joint(stage, model, joint_id, links, description)
    filter_excluded_pairs(stage, model, links)
    define_articulation_root(robot)
    stage.GetRootLayer().Save()
    return path


def main(argv=None) -> int:
    args = bundle_parser(__doc__, ROBOT_ID).parse_args(argv)
    description = read_description()
    stage_path = build_stage(args.release, description, args.output)
    write_bundle(BUNDLE, args.release, args.output, description.digest, args.date)
    finish_bundle(stage_path, args.output, args.archive)
    return 0


if __name__ == "__main__":
    sys.exit(main())
