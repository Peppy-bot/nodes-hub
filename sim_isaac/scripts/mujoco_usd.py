"""Writing an Isaac Sim stage from a compiled MuJoCo model of Waldo's
catalogue: the poses, the materials, the meshes and the geoms of its bodies,
the release the model came from, what a bundle carries beside its stage (the
upstream notices, MODIFICATIONS.md and the manifest), the arguments a
builder takes, the release among them held to the one
sim_base_images/waldo_catalogue.py pins, and the reproducible archive a
bundle is published as. The builders of the robots' stages (build_so101.py,
build_botshare_base.py, build_botshare_openarm_v2.py) share it.

A robot that rolls, botshare's base and the platform that carries a lift and
two arms on it, is written the same way whatever it carries: its MJCF
compiled with its mount body free and each body no joint moves fused into
the body it hangs from (`compile_rolling`), each body a rigid body of the
URDF link it is (`links_of_bodies`, `define_body`), each link the URDF fixes
to a body a prim under it (`define_fixed_links`), each wheel's hinge a
revolute joint with the rate loop its MJCF runs it with
(`define_wheel_joint`), the contact of its tires and casters, and the
robot's prim the root of its articulation (`define_articulation_root`).

CPU only: it needs the `mujoco`, `usd-core`, `numpy`, `control_core_py`
and `sim_robot_core` packages.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import math
import sys
import tarfile
import textwrap
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import mujoco
import numpy as np
from control_core_py.geometry import wxyz_of_xyzw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from sim_robot_core.rate_loop import wheel_rate_loop

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim_base_images"))
import waldo_catalogue  # noqa: E402  pylint: disable=C0413

# The engine's wheel loop, pure Python, names the attribute the stage carries.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from wheel_loop import INTEGRAL_GAIN_ATTRIBUTE  # noqa: E402  pylint: disable=C0413

MANIFEST_FILENAME = "bundle_manifest.json"
MODIFICATIONS_FILENAME = "MODIFICATIONS.md"
# Who modifies the upstream files a bundle's stage is made from.
MODIFIER = "Peppy Inc"
# The width MODIFICATIONS.md wraps its paragraphs at.
MODIFICATIONS_WIDTH = 79

# The geom group of Waldo's catalogue MJCFs that is drawn; every other group
# collides.
VISUAL_GROUP = 2
# The contact dimension of a geom that takes no friction.
FRICTIONLESS_CONDIM = 1

ARTICULATION_POSITION_ITERATIONS = 32
ARTICULATION_VELOCITY_ITERATIONS = 1


@dataclass(frozen=True)
class Bundle:
    """What a robot's bundle carries beside its stage, as its builder gives
    it: the robot's id in Waldo's catalogue, the stage's file name, the
    builder script, the license of the upstream files the stage is made
    from, the prefix in the robot's tree of each set of those files ("" for
    the tree's base, else the prefix of the overlay that lays them), how the
    stage changes them, and the upstream notices, each bundle file name by
    its path in the tree."""

    robot_id: str
    stage: str
    builder: Path
    license: str
    upstreams: tuple[str, ...]
    changes: str
    notices: dict[str, str]


@dataclass(frozen=True)
class StagePaths:
    """Where a robot's stage keeps its prims: the robot's prim, the stage's
    default prim, and under it the scopes of its joints, of the materials
    it is drawn in and of its physics materials."""

    robot: str

    @property
    def joints(self) -> str:
        return f"{self.robot}/joints"

    @property
    def looks(self) -> str:
        return f"{self.robot}/Looks"

    @property
    def materials(self) -> str:
        return f"{self.robot}/PhysicsMaterials"


@dataclass(frozen=True)
class RateLoop:
    """A wheel's rate loop as the MJCF runs it: the proportional gain, its
    velocity actuator's kv (N*m*s/rad), the integral gain, its
    integrated-velocity actuator's kp (N*m/rad), and the cap of the two
    (N*m)."""

    proportional_gain: float
    integral_gain: float
    cap: float


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pinned_release(text: str, robot_id: str) -> Path:
    """The directory `--release` names, refused unless it holds the release
    waldo_catalogue.py pins, staged with `robot_id`'s model. A refusal gives
    the command that stages it."""
    release = Path(text)
    staging = (
        "stage the release waldo_catalogue.py pins in a new directory, a path that does not exist yet, with "
        f"`python3 sim_base_images/waldo_catalogue.py fetch <new directory> --robot {robot_id}` "
        "and give that directory as --release"
    )
    try:
        waldo_catalogue.verify(release)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"{release} does not hold the release waldo_catalogue.py pins ({error}): {staging}"
        ) from None
    if not (release / robot_id).is_dir():
        raise argparse.ArgumentTypeError(
            f"the release staged at {release} holds no model of '{robot_id}': {staging}"
        )
    return release


def catalogue_entry(release: Path, robot_id: str) -> dict:
    """The entry of `robot_id` in the release's robots.json."""
    robots = json.loads((release / "robots.json").read_text())
    entries = [robot for robot in robots if robot["id"] == robot_id]
    if not entries:
        raise ValueError(
            f"the release staged at {release} lists no robot '{robot_id}' (it lists "
            f"{[robot['id'] for robot in robots]}): set the builder's ROBOT_ID to the id it lists for the robot"
        )
    if len(entries) > 1:
        raise ValueError(
            f"the release staged at {release} lists the robot '{robot_id}' {len(entries)} times: pin a release "
            "that lists it once, RELEASE_DIGEST in sim_base_images/waldo_catalogue.py"
        )
    return entries[0]


def release_source(release: Path, robot_id: str) -> dict:
    """The release of Waldo's catalogue a staged model of `robot_id` came
    from, and the tree of it."""
    index = json.loads((release / "index.json").read_text())
    return {"release": index["prefix"], "tree": catalogue_entry(release, robot_id)["tree"]}


def upstream_of(release: Path, robot_id: str, prefix: str) -> str:
    """Where the upstream files at `prefix` in the tree of `robot_id` come
    from: the base of its source for "", else the base of its overlay of
    that prefix."""
    source = catalogue_entry(release, robot_id)["source"]
    if not prefix:
        return source["base"]
    # A source with no overlay carries no "overlays".
    overlays = source.get("overlays", ())
    laid = [overlay["prefix"] for overlay in overlays]
    bases = [overlay["base"] for overlay in overlays if overlay["prefix"] == prefix]
    if not bases:
        raise ValueError(
            f"the robot '{robot_id}' of the release staged at {release} lays no overlay at '{prefix}' "
            f"(its overlays lay at {laid}): set each of `upstreams` in the builder's BUNDLE to '' for the "
            "tree's base or to a prefix an overlay lays at"
        )
    if len(bases) > 1:
        raise ValueError(
            f"the robot '{robot_id}' of the release staged at {release} lays {len(bases)} overlays at "
            f"'{prefix}' (its overlays lay at {laid}): set each of `upstreams` in the builder's BUNDLE to '' "
            "for the tree's base or to a prefix one overlay lays at"
        )
    return bases[0]


def bundle_date(text: str) -> datetime.date:
    """The date of a build, from its `--date` argument."""
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is no date: give the date of the build as YYYY-MM-DD") from None


def bundle_parser(doc: str, robot_id: str) -> argparse.ArgumentParser:
    """The arguments of the builder of `robot_id`'s bundle: the staged release
    it reads (pinned_release), the directory it writes the bundle into, the
    date of the build, and the archive to pack the bundle into."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--release",
        type=lambda text: pinned_release(text, robot_id),
        required=True,
        help=f"the release of Waldo's catalogue waldo_catalogue.py pins, staged with the model of {robot_id}",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--date",
        type=bundle_date,
        required=True,
        help="the date of the build, YYYY-MM-DD, which MODIFICATIONS.md and the manifest record",
    )
    parser.add_argument("--archive", type=Path, help="pack the output into this .tar.gz")
    return parser


def _listed(items: list[str]) -> str:
    """`items` as a sentence lists them: `a`, `a and b`, `a, b and c`."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def modifications(bundle: Bundle, release: Path, date: datetime.date) -> str:
    """The text of MODIFICATIONS.md: which upstream files the stage is a
    modified form of, under which license, how it changes them, and who
    made it, when, with what and from which release."""
    source = release_source(release, bundle.robot_id)
    upstreams = [upstream_of(release, bundle.robot_id, prefix) for prefix in bundle.upstreams]
    paragraphs = (
        f"{bundle.stage} is a modified form of the files at "
        f"{_listed(upstreams)}, under {bundle.license}. "
        f"{bundle.changes}",
        f"{MODIFIER} made it on {date.isoformat()} with sim_isaac/scripts/{bundle.builder.name} and "
        f"sim_isaac/scripts/{Path(__file__).name} of Peppy-bot/nodes-hub, from the release "
        f"{source['release']} of Waldo's catalogue, its tree {source['tree']}.",
    )
    wrapped = (
        textwrap.fill(paragraph, MODIFICATIONS_WIDTH, break_long_words=False, break_on_hyphens=False)
        for paragraph in paragraphs
    )
    return "# Modifications\n\n" + "\n\n".join(wrapped) + "\n"


def write_bundle(
    bundle: Bundle, release: Path, output: Path, description_digest: str, date: datetime.date
) -> None:
    """Writes beside the stage in `output` the upstream notices `bundle`
    carries, as the release stages them, MODIFICATIONS.md, and the manifest
    of what built the bundle: the release and the tree the model came from
    and its license, the digest robot_description_py gives the model, the
    digest of each script that built it, who modified the upstream files
    and when, the versions of the tools, and the digest of every file."""
    tree = release / bundle.robot_id
    for name, path in bundle.notices.items():
        (output / name).write_bytes((tree / path).read_bytes())
    (output / MODIFICATIONS_FILENAME).write_text(modifications(bundle, release, date))
    manifest = {
        "version": 2,
        "stage": bundle.stage,
        "source": {**release_source(release, bundle.robot_id), "license": bundle.license},
        "description": {"model": bundle.robot_id, "digest": description_digest},
        "builder": {script.name: sha256(script.read_bytes()) for script in (bundle.builder, Path(__file__))},
        "modified": {"by": MODIFIER, "date": date.isoformat()},
        "tools": {
            "mujoco": mujoco.__version__,
            "usd": ".".join(str(v) for v in Usd.GetVersion()),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "files": {
            name: sha256((output / name).read_bytes())
            for name in (bundle.stage, *bundle.notices, MODIFICATIONS_FILENAME)
        },
    }
    (output / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2) + "\n")


def finish_bundle(stage_path: Path, output: Path, archive: Path | None) -> None:
    """Reports the stage's size and packs `output` into `archive`, where one
    is given, reporting the archive's SHA-256."""
    print(f"{stage_path}: {stage_path.stat().st_size} bytes")
    if archive is not None:
        print(f"{archive}: sha256 {pack(output, archive)}")


def gf_quat(wxyz, kind=Gf.Quatf):
    w, x, y, z = (float(v) for v in wxyz)
    return kind(w, x, y, z)


def set_pose(prim, pos, quat_wxyz, scale=None) -> None:
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*(float(v) for v in pos)))
    xform.AddOrientOp().Set(gf_quat(quat_wxyz))
    xform.AddScaleOp().Set(Gf.Vec3f(*(scale if scale is not None else (1.0, 1.0, 1.0))))


def material_for(stage, looks: str, model, geom_id: int, cache: dict) -> UsdShade.Material:
    """One preview-surface material per colour the model draws, under
    `looks`, named after the model's material, or `geom_colour` for a
    colour the geom carries itself."""
    mat_id = int(model.geom_matid[geom_id])
    rgba = model.mat_rgba[mat_id] if mat_id >= 0 else model.geom_rgba[geom_id]
    name = model.material(mat_id).name if mat_id >= 0 else "geom_colour"
    key = (name, tuple(round(float(v), 4) for v in rgba))
    if key in cache:
        return cache[key]
    material = UsdShade.Material.Define(stage, f"{looks}/{name}")
    shader = UsdShade.Shader.Define(stage, f"{looks}/{name}/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(*(float(v) for v in rgba[:3]))
    )
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    cache[key] = material
    return material


def define_mesh(stage, path: str, model, mesh_id: int) -> UsdGeom.Mesh:
    """The compiled mesh, in the frame MuJoCo placed its geom in."""
    vert_adr, vert_num = int(model.mesh_vertadr[mesh_id]), int(model.mesh_vertnum[mesh_id])
    face_adr, face_num = int(model.mesh_faceadr[mesh_id]), int(model.mesh_facenum[mesh_id])
    points = model.mesh_vert[vert_adr : vert_adr + vert_num]
    faces = model.mesh_face[face_adr : face_adr + face_num]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * face_num))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).reshape(-1)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    low, high = points.min(axis=0), points.max(axis=0)
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, low)), Gf.Vec3f(*map(float, high))])
    return mesh


def define_geom(
    stage, parent: str, name: str, model, geom_id: int, visual_group: int, looks: str, materials: dict
):
    """One geom of a link, drawn when its group is `visual_group` and
    collided with otherwise. Returns its prim."""
    visual = int(model.geom_group[geom_id]) == visual_group
    kind = int(model.geom_type[geom_id])
    size = model.geom_size[geom_id]
    path = f"{parent}/{'visuals' if visual else 'collisions'}/{name}"
    pos, quat = model.geom_pos[geom_id], model.geom_quat[geom_id]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        prim = define_mesh(stage, path, model, int(model.geom_dataid[geom_id])).GetPrim()
        set_pose(prim, pos, quat)
        approximation = UsdPhysics.Tokens.convexHull
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(2.0)
        cube.CreateExtentAttr([Gf.Vec3f(-1, -1, -1), Gf.Vec3f(1, 1, 1)])
        prim = cube.GetPrim()
        set_pose(prim, pos, quat, scale=tuple(float(v) for v in size))
        approximation = None
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(float(size[0]))
        prim = sphere.GetPrim()
        set_pose(prim, pos, quat)
        approximation = None
    elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        capsule = UsdGeom.Capsule.Define(stage, path)
        capsule.CreateRadiusAttr(float(size[0]))
        capsule.CreateHeightAttr(2.0 * float(size[1]))
        capsule.CreateAxisAttr(UsdGeom.Tokens.z)
        prim = capsule.GetPrim()
        set_pose(prim, pos, quat)
        approximation = None
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        cylinder = UsdGeom.Cylinder.Define(stage, path)
        cylinder.CreateRadiusAttr(float(size[0]))
        cylinder.CreateHeightAttr(2.0 * float(size[1]))
        cylinder.CreateAxisAttr(UsdGeom.Tokens.z)
        prim = cylinder.GetPrim()
        set_pose(prim, pos, quat)
        approximation = None
    else:
        raise ValueError(f"geom {geom_id} has a type this builder does not write: {kind}")
    if visual:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material_for(stage, looks, model, geom_id, materials))
        return prim
    UsdPhysics.CollisionAPI.Apply(prim)
    if approximation is not None:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    return prim


def child_links_of(urdf: str) -> dict[str, str]:
    """The link each joint of the URDF `urdf` places, by the joint's name,
    as ElementTree reads its <joint> elements."""
    return {joint.get("name"): joint.find("child").get("link") for joint in ET.fromstring(urdf).findall("joint")}


def fixed_links_of(described) -> dict:
    """Every fixed joint of the robot_description_py description
    `described`, by the link it places."""
    return {fixed.child: fixed for fixed in described.fixed_transforms()}


def compile_rolling(release: Path, robot_id: str) -> mujoco.MjModel:
    """The MJCF of `robot_id`'s entry in the release staged at `release`,
    compiled with its mount body free, as Waldo hangs a rolling robot from
    the world, each body no joint moves fused into the body it hangs from,
    its mass and inertia combined with that body's and its geoms and sites
    moved onto it, and each drawn geom in a material: the MJCF's own where
    the geom names one, else one named after its mesh, of its MJCF colour,
    and for a drawn shape that is no mesh one named `colour_<n>`, the n-th
    colour from 0 of such shapes in the MJCF's order. A mesh drawn in two
    colours is refused."""
    entry = catalogue_entry(release, robot_id)
    spec = mujoco.MjSpec.from_file(str(release / robot_id / entry["wrapper"]))
    colours: dict[str, tuple[float, ...]] = {}
    shapes: dict[tuple[float, ...], str] = {}
    for geom in spec.geoms:
        if geom.group != VISUAL_GROUP or geom.material:
            continue
        colour = tuple(float(value) for value in geom.rgba)
        if not geom.meshname:
            geom.material = shapes.setdefault(colour, f"colour_{len(shapes)}")
            continue
        if colours.setdefault(geom.meshname, colour) != colour:
            raise ValueError(f"the MJCF draws the mesh '{geom.meshname}' in two colours")
        geom.material = geom.meshname
    for mesh, colour in colours.items():
        spec.add_material(name=mesh, rgba=list(colour))
    for colour, name in shapes.items():
        spec.add_material(name=name, rgba=list(colour))
    spec.compiler.fusestatic = True
    spec.body(entry["mount"]["body"]).add_freejoint()
    return spec.compile()


def links_of_bodies(
    model: mujoco.MjModel, mount: str, root_link: str, child_links: dict[str, str]
) -> dict[str, str]:
    """The URDF link each body of the compiled model is, by the body's name:
    the mount body is the root link, and the body a joint of the URDF moves
    is the link that joint places, `child_links` naming the link each joint
    of the URDF places. A body only a joint the URDF lacks moves is none of
    its links."""
    links = {mount: root_link}
    for joint_id in range(model.njnt):
        link = child_links.get(model.joint(joint_id).name)
        if link is not None:
            links[model.body(int(model.jnt_bodyid[joint_id])).name] = link
    return links


def refuse_unlinked_bodies(model: mujoco.MjModel, links: dict[str, str], movers: str) -> None:
    """Refuses a compiled model whose bodies, MuJoCo's world aside, are not
    the bodies `links` makes links of, the mount and the bodies `movers`
    move, naming both lists."""
    bodies = [model.body(i).name for i in range(1, model.nbody)]
    if sorted(bodies) != sorted(links):
        raise ValueError(
            f"the MJCF's bodies, each body no joint moves fused into the one it hangs from, are {bodies}, and the "
            f"ones its mount and its {movers} make links of are {sorted(links)}"
        )


def rate_loop_of(model: mujoco.MjModel, joint: str) -> RateLoop:
    """The rate loop the MJCF runs the wheel `joint` with, as
    sim_robot_core.rate_loop's rule holds its actuators, the rule the MuJoCo
    node holds the same MJCF to, capped together by its actuatorfrcrange,
    the same either way, as a PhysX drive's one maximum force caps it.
    Anything else is refused naming what the wheel needs."""
    joint_id = model.joint(joint).id
    loop = wheel_rate_loop(model, joint, joint_id)
    low, high = (float(value) for value in model.jnt_actfrcrange[joint_id])
    # MuJoCo compiles a limited range only with its low below its high, so an
    # even range caps at a torque above zero.
    if not model.jnt_actfrclimited[joint_id] or low != -high:
        raise ValueError(
            f"wheel '{joint}': its actuators are capped at [{low:g}, {high:g}]; give the joint an "
            "actuatorfrcrange of -cap cap"
        )
    return RateLoop(
        proportional_gain=loop.proportional_gain, integral_gain=loop.integral_gain, cap=high
    )


def body_of(link: str, fixed: dict) -> str:
    """The body a link is fused into: the first link up its fixed joints,
    `fixed` holding every fixed joint by the link it places."""
    while link in fixed:
        link = fixed[link].parent
    return link


def define_fixed_links(stage, body_path: str, body: str, fixed: dict) -> None:
    """Each link fixed to `body`, a prim under the prim of the link it hangs
    from, placed by its fixed joint."""
    paths = {body: body_path}

    def path_of(link: str) -> str:
        if link not in paths:
            joint = fixed[link]
            paths[link] = f"{path_of(joint.parent)}/{link}"
            prim = UsdGeom.Xform.Define(stage, paths[link]).GetPrim()
            set_pose(prim, joint.position, wxyz_of_xyzw(joint.orientation))
        return paths[link]

    for link in sorted(fixed):
        if body_of(link, fixed) == body:
            path_of(link)


def physics_material(stage, paths: StagePaths, name: str, friction: float, combine: str) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, f"{paths.materials}/{name}")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    prim = material.GetPrim()
    prim.AddAppliedSchema("PhysxMaterialAPI")
    prim.CreateAttribute(
        "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, False, Sdf.VariabilityUniform
    ).Set(combine)
    return material


def tire_name(friction: float) -> str:
    """The name of the material of a tire of friction `friction`: `tire_`
    and the friction's shortest exact decimal, its point written `p`, so
    each friction names a material of its own."""
    return "tire_" + format(Decimal(repr(friction)), "f").replace(".", "p")


def contact_of(stage, paths: StagePaths, model, geom_id: int, wheel: bool, contacts: dict):
    """The physics material of a collision geom, each defined once under its
    name, the key of `contacts`: `caster`, frictionless, for a geom that
    takes no friction, the one `tire_name` names for a wheel's collider, of
    its MJCF friction, and none for any other geom."""
    if int(model.geom_condim[geom_id]) == FRICTIONLESS_CONDIM:
        name, friction, combine = "caster", 0.0, "min"
    elif wheel:
        friction = float(model.geom_friction[geom_id][0])
        name, combine = tire_name(friction), "max"
    else:
        return None
    if name not in contacts:
        contacts[name] = physics_material(stage, paths, name, friction, combine)
    return contacts[name]


def define_body(
    stage,
    paths: StagePaths,
    model,
    data,
    body_id: int,
    link: str,
    wheel: bool,
    fixed: dict,
    looks: dict,
    contacts: dict,
) -> str:
    """One body, the URDF link `link`: its prim at its pose with every joint
    at zero, its inertial, its geoms and the links fixed to it, each of its
    colliders in the material its contact takes, a tire's where it is a
    `wheel`. `looks` and `contacts` hold the drawn and the physics
    materials written so far."""
    path = f"{paths.robot}/{link}"
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    set_pose(prim, data.xpos[body_id], data.xquat[body_id])
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(model.body_mass[body_id]))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(v) for v in model.body_ipos[body_id])))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(v) for v in model.body_inertia[body_id])))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(*(float(v) for v in model.body_iquat[body_id])))
    UsdGeom.Xform.Define(stage, f"{path}/visuals")
    collisions = UsdGeom.Xform.Define(stage, f"{path}/collisions")
    UsdGeom.Imageable(collisions).CreatePurposeAttr(UsdGeom.Tokens.guide)
    geoms = [geom_id for geom_id in range(model.ngeom) if int(model.geom_bodyid[geom_id]) == body_id]
    for index, geom_id in enumerate(geoms):
        geom = define_geom(stage, path, f"geom_{index}", model, geom_id, VISUAL_GROUP, paths.looks, looks)
        if int(model.geom_group[geom_id]) == VISUAL_GROUP:
            continue
        contact = contact_of(stage, paths, model, geom_id, wheel, contacts)
        if contact is not None:
            UsdShade.MaterialBindingAPI.Apply(geom).Bind(contact, UsdShade.Tokens.weakerThanDescendants, "physics")
    define_fixed_links(stage, path, link, fixed)
    return path


# The axes of a joint's frame by their USD tokens, each with the half turn
# (w, x, y, z) of the frame that carries the axis onto its opposite: about z
# for x and y, about x for z.
_FRAME_AXES = (
    (UsdPhysics.Tokens.x, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    (UsdPhysics.Tokens.y, (0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
    (UsdPhysics.Tokens.z, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.0)),
)


def joint_axis(model, joint_id: int) -> tuple[str, tuple[float, ...] | None]:
    """The axis of its frame the joint `joint_id` of `model` turns about or
    slides along, by its USD token, and the half turn of the frame
    (place_joint) for a joint whose MJCF axis points along that axis's
    opposite, None for one along the axis itself. A joint whose axis is no
    axis of its body, either way, is refused naming it."""
    axis = model.jnt_axis[joint_id]
    for token, along, half_turn in _FRAME_AXES:
        if np.allclose(axis, along, rtol=0.0, atol=1e-9):
            return token, None
        if np.allclose(axis, -np.array(along), rtol=0.0, atol=1e-9):
            return token, half_turn
    raise ValueError(
        f"joint '{model.joint(joint_id).name}' moves about {axis}, no axis of its body either way: "
        "turn the joint's body so its axis is one"
    )


def place_joint(prim, paths: StagePaths, model, joint_id: int, links: dict, axis: str, turn=None) -> None:
    """Hangs the joint `prim`, the MJCF's joint `joint_id`, between the
    prims of its body's parent and of its body, `links` naming the URDF link
    each body is, about or along the axis `axis` of its frame: the frame of
    its body moved to the joint's anchor, and turned by `turn` (w, x, y, z)
    where it is given (joint_axis). In the parent it sits where every joint
    at zero puts the child."""
    child = int(model.jnt_bodyid[joint_id])
    parent = int(model.body_parentid[child])
    prim.CreateBody0Rel().SetTargets([f"{paths.robot}/{links[model.body(parent).name]}"])
    prim.CreateBody1Rel().SetTargets([f"{paths.robot}/{links[model.body(child).name]}"])
    prim.CreateAxisAttr(axis)
    anchor = model.jnt_pos[joint_id]
    rotated = np.zeros(3)
    mujoco.mju_rotVecQuat(rotated, anchor, model.body_quat[child])
    prim.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in model.body_pos[child] + rotated)))
    in_parent = model.body_quat[child]
    if turn is not None:
        in_parent = np.zeros(4)
        mujoco.mju_mulQuat(in_parent, model.body_quat[child], np.array(turn))
    prim.CreateLocalRot0Attr(Gf.Quatf(*(float(v) for v in in_parent)))
    prim.CreateLocalPos1Attr(Gf.Vec3f(*(float(v) for v in anchor)))
    prim.CreateLocalRot1Attr(Gf.Quatf(*((1.0, 0.0, 0.0, 0.0) if turn is None else turn)))


def define_wheel_joint(stage, paths: StagePaths, model, joint: str, links: dict) -> None:
    """A wheel's hinge: a revolute joint without limits between its parent
    body and the wheel, with the wheel's armature and its rate loop: a
    velocity drive of its proportional gain capped at its torque, and its
    integral gain."""
    joint_id = model.joint(joint).id
    axis = model.jnt_axis[joint_id]
    if not np.allclose(axis, (0.0, 1.0, 0.0), atol=1e-9):
        raise ValueError(f"wheel joint '{joint}' turns about {axis}, not its body's y")
    loop = rate_loop_of(model, joint)
    prim = UsdPhysics.RevoluteJoint.Define(stage, f"{paths.joints}/{joint}")
    place_joint(prim, paths, model, joint_id, links, UsdPhysics.Tokens.y)
    drive = UsdPhysics.DriveAPI.Apply(prim.GetPrim(), UsdPhysics.Tokens.angular)
    drive.CreateTypeAttr(UsdPhysics.Tokens.force)
    drive.CreateStiffnessAttr(0.0)
    # USD writes an angular drive's gains per degree.
    drive.CreateDampingAttr(math.radians(loop.proportional_gain))
    drive.CreateMaxForceAttr(loop.cap)
    joint_prim = prim.GetPrim()
    joint_prim.CreateAttribute(INTEGRAL_GAIN_ATTRIBUTE, Sdf.ValueTypeNames.Float, True).Set(
        loop.integral_gain
    )
    set_armature(joint_prim, model, joint_id)


def define_position_drive(prim, kind: str, stiffness: float, damping: float, cap: float) -> None:
    """A force drive of `kind`, angular or linear, on the joint `prim`: its
    stiffness, its damping and its maximum force as given, in the units USD
    writes a drive of its kind in (per degree on an angular one), and its
    target the joint's position with every joint at zero."""
    drive = UsdPhysics.DriveAPI.Apply(prim.GetPrim(), kind)
    drive.CreateTypeAttr(UsdPhysics.Tokens.force)
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateDampingAttr(damping)
    drive.CreateMaxForceAttr(cap)
    drive.CreateTargetPositionAttr(0.0)


def set_armature(joint_prim, model, joint_id: int) -> None:
    """Gives the joint prim the armature of the MJCF's joint `joint_id`."""
    joint_prim.AddAppliedSchema("PhysxJointAPI")
    joint_prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float, False).Set(
        float(model.dof_armature[int(model.jnt_dofadr[joint_id])])
    )


def define_articulation_root(robot) -> None:
    """Roots the articulation at the robot's prim, with no joint to the
    world: the robot stands free on its wheels."""
    prim = robot.GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxArticulationAPI")
    prim.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(
        ARTICULATION_POSITION_ITERATIONS
    )
    prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(
        ARTICULATION_VELOCITY_ITERATIONS
    )


def open_stage(output: Path, filename: str, paths: StagePaths):
    """A new stage `filename` in the directory `output`, z up in metres and
    kilograms, its default prim the robot's prim, with the scopes of its
    drawn materials, its physics materials and its joints. Returns its path,
    the stage and the robot's prim."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    robot = UsdGeom.Xform.Define(stage, paths.robot)
    stage.SetDefaultPrim(robot.GetPrim())
    UsdGeom.Scope.Define(stage, paths.looks)
    UsdGeom.Scope.Define(stage, paths.materials)
    UsdGeom.Scope.Define(stage, paths.joints)
    return path, stage, robot


def define_rolling_robot(
    stage, paths: StagePaths, model, links: dict, wheels: tuple[str, ...], child_links: dict, fixed: dict
) -> None:
    """Every body of the compiled rolling robot `model` but MuJoCo's world,
    which holds nothing of it, each the rigid body of the URDF link `links`
    names it, with every joint at zero (define_body), and the hinge of each
    of its `wheels`, left then right, with the wheel's rate loop
    (define_wheel_joint); `child_links` names the link each joint of its
    URDF places and `fixed` holds every fixed joint by the link it places."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    wheel_links = {child_links[joint] for joint in wheels}
    looks: dict = {}
    contacts: dict = {}
    for body_id in range(1, model.nbody):
        link = links[model.body(body_id).name]
        define_body(stage, paths, model, data, body_id, link, link in wheel_links, fixed, looks, contacts)
    for joint in wheels:
        define_wheel_joint(stage, paths, model, joint, links)


def pack(directory: Path, archive: Path) -> str:
    """Packs `directory` into `archive` reproducibly and returns the archive's
    SHA-256, the key it is published under."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(directory.iterdir()):
            info = tar.gettarinfo(str(path), arcname=path.name)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            info.mode = 0o644
            with path.open("rb") as source:
                tar.addfile(info, source)
    with archive.open("wb") as target, gzip.GzipFile(
        fileobj=target, mode="wb", mtime=0, filename=""
    ) as compressed:
        compressed.write(buffer.getvalue())
    return sha256(archive.read_bytes())
