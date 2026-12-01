#!/usr/bin/env python3
"""Build the botshare base's Isaac Sim stage from its MuJoCo model.

The botshare base is botshare.ai's OpenAMRobot 2.0 base, robot_description's
model botshare_base. Its model is the one in the release of Waldo's catalogue:
the MJCF Waldo's tools/botshare writes from the base's URDF, with the
meshes its tree stages from botshare's openamr-platform-sw. The MuJoCo node
bakes the same model and Waldo loads it, so the three engines stand the same
robot, and the URDF is the one source of its geometry.

MuJoCo compiles the MJCF with its mount body hanging from the world on a free
joint, as Waldo hangs a rolling robot, and each body no joint moves fused
into the body it hangs from (the compiler's fusestatic), and the stage is
written from the compiled model:

- the mount body is the URDF's root link, base_footprint, with the sum of the
  inertials of every link fixed to it: the MJCF's mount and each body fused
  into it, lidar_link, which carries the lidar's housing and its scan site,
  their masses added, their inertias combined about the mount's frame, and
  their geoms drawn on the mount at their place; each body a hinge moves is
  the link the URDF joint of the same name places, a wheel;
- each link the URDF fixes to a body is a prim under the prim of the link it
  hangs from, placed by the URDF's fixed joint, so a camera or a lidar stands
  under the link it hangs from, on the body that carries that link;
- each drawn geom is a mesh in a material named after the mesh, of its colour,
  and each collision geom a hidden collider: a geom that takes no friction
  (condim 1, a caster's sphere) in a frictionless material that wins over any
  other, and a wheel's collider in a material of the friction the MJCF gives
  it, named by that friction, the larger of two winning, as MuJoCo combines
  two geoms' friction;
- each hinge is a revolute joint without limits about its axis, with the
  wheel's armature and its rate loop. The MJCF runs the loop as a velocity
  actuator, its kv the loop's proportional gain, and an integrated-velocity
  actuator, its kp the loop's integral gain, the two capped together by the
  joint's actuatorfrcrange. The joint's drive is a velocity drive: no
  stiffness, the proportional gain as its damping and the cap as its maximum
  force; the integral gain is the joint's attribute of its own,
  INTEGRAL_GAIN_ATTRIBUTE, per radian. The engine reads the three back as the
  loop it runs (engine/wheel_loop.py);
- the robot's prim roots the articulation with no joint to the world: the
  base rolls on its wheels.

The hinges are the wheels of the description's differential base, and the
stage refuses any other, and any body the compiled model holds besides the
mount and the wheels.

CPU only: it needs the `mujoco`, `usd-core`, `numpy`, `robot_description_py`,
`control_core_py` and `sim_robot_core` packages, no Isaac Sim.

    python3 build_botshare_base.py --release <staged release> --output <directory> \\
        --date <YYYY-MM-DD> [--archive <bundle.tar.gz>]

`--release` is a directory `waldo_catalogue.py fetch <directory> --robot
botshare_base` staged, which holds the base's model under botshare_base/. The
builder refuses any other directory, and gives the command that stages it.

The output directory holds the bundle: the stage, the license, the licensing
policy and the notice of botshare's repository, the provenance of its
meshes, which gives their licences, MODIFICATIONS.md, which says how the
stage changes the meshes, by whom and on `--date`, and a manifest of what
built it (the release and the tree the model came from, the digest of this
script and of mujoco_usd.py, the digest robot_description_py gives the
base's model, the date, and the versions of the tools). `--archive` packs it
into the bundle the Isaac base image downloads, as build_so101.py packs the
SO-101's, so a build of the same release on the same date packs to the same
bytes.
"""

from __future__ import annotations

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
    define_rolling_robot,
    finish_bundle,
    fixed_links_of,
    links_of_bodies,
    open_stage,
    refuse_unlinked_bodies,
    write_bundle,
)

ROBOT_ID = "botshare_base"
STAGE_FILENAME = "botshare_base.usd"
PATHS = StagePaths(robot=f"/{ROBOT_ID}")
# The files of botshare's repository the bundle carries beside the stage,
# each by its path in the model's tree: the repository's license, licensing
# policy and notice, and the provenance of its meshes, whose licence block
# gives CERN-OHL-P-2.0 for the chassis meshes derived from the hardware's CAD
# and MIT for the generated envelopes.
NOTICES = {
    "LICENSE": "license/LICENSE",
    "LICENSING.md": "license/LICENSING.md",
    "NOTICE.md": "license/NOTICE.md",
    "PROVENANCE.yaml": "meshes/PROVENANCE.yaml",
}
BUNDLE = Bundle(
    robot_id=ROBOT_ID,
    stage=STAGE_FILENAME,
    builder=Path(__file__),
    license="CERN-OHL-P-2.0 and MIT",
    upstreams=("meshes/",),
    changes=(
        "The stage draws the meshes under meshes/visual/ as the base's MJCF in Waldo's catalogue draws them: "
        "the triangles of each a USD mesh under the prim of the body that carries it, each body no "
        "joint moves fused into the body it hangs from, at its place with every joint at zero, in a "
        "material named after the mesh, of its MJCF color. "
        "The bodies, their inertials and colliders, and the wheels' joints and rate loops come "
        "from that MJCF."
    ),
    notices=NOTICES,
)


@dataclass(frozen=True)
class Description:
    """What the builder takes of the base's description: the digest of its
    model, its root link, its wheel joints, left then right, the link each
    joint of the URDF places, and every fixed joint by the link it places."""

    digest: str
    root_link: str
    wheels: tuple[str, str]
    child_links: dict[str, str]
    fixed: dict[str, robot_description_py.LinkTransform]


def read_description() -> Description:
    """The base's description as robot_description_py bundles it. The
    bindings give the root link, the wheels and the fixed joints;
    ElementTree reads the link each joint places."""
    model = robot_description_py.model(ROBOT_ID)
    described = model.description()
    base = described.differential_base()
    return Description(
        digest=model.digest,
        root_link=described.root_link,
        wheels=(base.left.joint, base.right.joint),
        child_links=child_links_of(model.urdf),
        fixed=fixed_links_of(described),
    )


def build_stage(release: Path, description: Description, output: Path) -> Path:
    model = compile_rolling(release, ROBOT_ID)
    hinges = sorted(
        model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    )
    if hinges != sorted(description.wheels):
        raise ValueError(f"the MJCF turns {hinges}, and the description's differential base {description.wheels}")
    mount = catalogue_entry(release, ROBOT_ID)["mount"]["body"]
    links = links_of_bodies(model, mount, description.root_link, description.child_links)
    refuse_unlinked_bodies(model, links, "hinges")
    path, stage, robot = open_stage(output, STAGE_FILENAME, PATHS)
    define_rolling_robot(stage, PATHS, model, links, description.wheels, description.child_links, description.fixed)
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
