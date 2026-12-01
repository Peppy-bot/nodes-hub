"""The botshare base's stage scripts/build_botshare_base.py writes from its
MuJoCo model, held to its description, the URDF robot_description bundles
(the bodies its fixed joints fuse with the sum of their masses, every link
at its place on the body that carries it, the wheels' continuous joints),
to the model (the mount's mass properties, its own and those of the bodies
no joint moves on it combined, every geom at its place, each wheel's rate
loop as its drive, the contact of its tires and casters, and the color of
each mesh), to what the engine reads off it (each wheel's loop and the
lidar's mount), and to the bundle the base image bakes.

The stage is read as baked where PEPPY_ROBOT_ASSETS_DIR holds one (the base
image's suite), and built here otherwise, from the base's model in the
release of Waldo's catalogue that sim_base_images/waldo_catalogue.py pins.
BOTSHARE_RELEASE names the directory that release is staged in; without it
the suite stages the release in a directory of its own, which needs the
network. Either way every file of the model is checked against the release.
The suite needs mujoco, which the builder runs on, and USD.
"""

from __future__ import annotations

import json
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
    check_every_body_draws_in_its_model_colours_and_hides_its_collisions,
    check_every_geom_stands_where_the_model_places_it,
    check_every_link_stands_where_the_description_places_it,
    check_the_engine_runs_the_loop_the_stage_carries,
    check_the_engine_sweeps_the_lidar_from_its_frame_on_the_mount,
    check_the_mount_carries_its_body_and_lidar_link_combined_about_its_frame,
    check_the_tires_grip_as_the_model_gives_and_the_casters_slide,
    check_the_wheels_turn_without_limits_about_their_axle,
    release_of_mjcf,
)
from _world import known

# _stages skips the suite where mujoco or USD is missing, and puts the
# builders and the engine on the path.
import mujoco
from pxr import Usd, UsdGeom, UsdPhysics

import build_botshare_base as builder
import mujoco_usd

ROBOT = builder.PATHS.robot
BODIES = ("base_footprint", "left_wheel_link", "right_wheel_link")
WHEELS = ("left_wheel_joint", "right_wheel_joint")


@pytest.fixture(scope="module")
def description() -> builder.Description:
    return builder.read_description()


@pytest.fixture(scope="module")
def release(tmp_path_factory) -> Path:
    return staged_release(tmp_path_factory, "BOTSHARE_RELEASE", builder.ROBOT_ID)


@pytest.fixture(scope="module")
def model(release):
    """The base's MuJoCo model, as the builder compiles it."""
    return mujoco_usd.compile_rolling(release, builder.ROBOT_ID)


@pytest.fixture(scope="module")
def entry(release) -> dict:
    """The base's entry in the release's catalogue."""
    return mujoco_usd.catalogue_entry(release, builder.ROBOT_ID)


@pytest.fixture(scope="module")
def mount(entry) -> str:
    """The name of the MJCF's mount body."""
    return entry["mount"]["body"]


@pytest.fixture(scope="module")
def released(release, entry):
    """The base's MJCF as the release gives it, compiled with each of its
    bodies a body of its own, and the model's data with every joint at zero."""
    released = mujoco.MjModel.from_xml_path(str(release / builder.ROBOT_ID / entry["wrapper"]))
    data = mujoco.MjData(released)
    mujoco.mj_forward(released, data)
    return released, data


@pytest.fixture(scope="module")
def stage_path(tmp_path_factory, description, release) -> Path:
    baked = baked_stage(builder.ROBOT_ID, builder.STAGE_FILENAME)
    if baked is not None:
        return baked
    return builder.build_stage(release, description, tmp_path_factory.mktemp("botshare_stage"))


@pytest.fixture(scope="module")
def stage(stage_path) -> Usd.Stage:
    return Usd.Stage.Open(str(stage_path))


@pytest.fixture(scope="module")
def urdf() -> ET.Element:
    return ET.fromstring(robot_description_py.model(builder.ROBOT_ID).urdf)


@pytest.fixture(scope="module")
def described():
    """The base's description as robot_description_py reads it."""
    return robot_description_py.model(builder.ROBOT_ID).description()


@only_on_linux_x86_64
def test_the_stage_is_the_one_the_pinned_bundle_holds(stage_path):
    """isaac_assets.env pins the bundle the image bakes and the digest of the
    stage in it, and download_assets.sh refuses a bundle whose stage is
    another. A change of the builder, of the release, of the description
    or of the mujoco pin that moves the stage fails here until the bundle is
    built and pinned again (README, the botshare base's stage)."""
    pins = (IMAGES_DIR / "isaac_assets.env").read_text()
    assert mujoco_usd.sha256(stage_path.read_bytes()) == shell_value(pins, "BOTSHARE_BASE_STAGE_SHA256")


def test_the_bundle_carries_botshares_notices_and_how_the_stage_changes_its_meshes(release, tmp_path):
    """Beside the stage, the bundle carries the license, licensing policy and
    notice of botshare's repository and the provenance of its meshes, whose
    licence block is the source of the manifest's license, and
    MODIFICATIONS.md names the meshes the stage changes."""
    output, manifest, modifications = check_bundle(builder, release, tmp_path)
    assert re.search(
        r"files at https://raw\.githubusercontent\.com/openAMRobot/openamr-platform-sw/[0-9a-f]{40}/"
        r"ros2/src/openamrobot_description/meshes/, under CERN-OHL-P-2\.0 and MIT\. The stage draws the "
        r"meshes under meshes/visual/",
        modifications,
    )
    provenance = (output / "PROVENANCE.yaml").read_text()
    assert "chassis_meshes: CERN-OHL-P-2.0" in provenance and "envelopes: MIT" in provenance
    assert manifest["source"]["license"] == "CERN-OHL-P-2.0 and MIT"


def test_a_build_with_no_date_is_refused(release, tmp_path, capsys):
    check_the_date_is_required(builder, release, tmp_path, capsys)


def test_a_build_from_another_release_or_one_without_the_robot_is_refused(release, tmp_path, capsys):
    check_the_release_is_the_pinned_one(builder, release, tmp_path, capsys)


def _release_of(tmp_path: Path, *robots: dict) -> Path:
    """A staged release that lists `robots` in its robots.json."""
    (tmp_path / "robots.json").write_text(json.dumps(list(robots)))
    return tmp_path


_SO101 = {"id": "so101", "source": {"base": "https://example.org/so101"}}
_MESHES = {"prefix": "meshes/", "base": "https://example.org/meshes"}


def test_a_staged_release_that_lists_no_robot_of_the_bundle_is_refused(tmp_path):
    release = _release_of(tmp_path, _SO101)
    refusal = (
        f"the release staged at {release} lists no robot 'botshare_base' (it lists ['so101']): set the builder's "
        "ROBOT_ID to the id it lists for the robot"
    )

    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.catalogue_entry(release, "botshare_base")


def test_a_staged_release_that_lists_the_bundles_robot_twice_is_refused(tmp_path):
    base = {"id": "botshare_base", "source": {"base": "https://example.org/base"}}
    release = _release_of(tmp_path, base, _SO101, base)
    refusal = (
        f"the release staged at {release} lists the robot 'botshare_base' 2 times: pin a release that lists it "
        "once, RELEASE_DIGEST in sim_base_images/waldo_catalogue.py"
    )

    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.catalogue_entry(release, "botshare_base")


@pytest.mark.parametrize(
    ("overlays", "laid"), [(None, []), ([{"prefix": "urdf/", "base": "https://example.org/urdf"}], ["urdf/"])],
    ids=["no-overlays", "another-prefix"],
)
def test_an_upstream_no_overlay_of_the_robot_lays_is_refused(tmp_path, overlays, laid):
    source = {"base": "https://example.org/base"} | ({} if overlays is None else {"overlays": overlays})
    release = _release_of(tmp_path, {"id": "botshare_base", "source": source})
    refusal = (
        f"the robot 'botshare_base' of the release staged at {release} lays no overlay at 'meshes/' (its overlays "
        f"lay at {laid}): set each of `upstreams` in the builder's BUNDLE to '' for the tree's base or to a prefix "
        "an overlay lays at"
    )

    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.upstream_of(release, "botshare_base", "meshes/")


def test_an_upstream_two_overlays_of_the_robot_lay_is_refused(tmp_path):
    source = {"base": "https://example.org/base", "overlays": [_MESHES, _MESHES]}
    release = _release_of(tmp_path, {"id": "botshare_base", "source": source})
    refusal = (
        f"the robot 'botshare_base' of the release staged at {release} lays 2 overlays at 'meshes/' (its overlays "
        "lay at ['meshes/', 'meshes/']): set each of `upstreams` in the builder's BUNDLE to '' for the tree's base "
        "or to a prefix one overlay lays at"
    )

    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.upstream_of(release, "botshare_base", "meshes/")


def test_an_upstream_is_the_base_of_the_one_overlay_laid_at_its_prefix_or_the_trees_base(tmp_path):
    visual = {"prefix": "meshes/visual/", "base": "https://example.org/visual"}
    source = {"base": "https://example.org/base", "overlays": [_MESHES, visual]}
    release = _release_of(tmp_path, {"id": "botshare_base", "source": source})

    assert mujoco_usd.upstream_of(release, "botshare_base", "meshes/") == "https://example.org/meshes"
    assert mujoco_usd.upstream_of(release, "botshare_base", "meshes/visual/") == "https://example.org/visual"
    assert mujoco_usd.upstream_of(release, "botshare_base", "") == "https://example.org/base"


def test_the_stage_is_z_up_in_metres_with_the_robot_as_its_default_prim(stage):
    assert stage.GetDefaultPrim().GetPath() == ROBOT
    assert UsdGeom.GetStageUpAxis(stage) == "Z"
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1.0


def test_the_bodies_are_the_root_link_and_the_wheels(stage, description):
    bodies = bodies_of(stage, ROBOT)
    assert bodies == list(BODIES)
    assert bodies[0] == description.root_link


def test_each_body_weighs_the_links_its_fixed_joints_join(stage, description, urdf):
    """The chassis carries every link fixed to the root; a wheel its own."""
    weights = check_each_body_weighs_the_links_its_fixed_joints_join(stage, ROBOT, urdf, description.fixed)
    assert set(weights) == set(BODIES)
    assert weights["base_footprint"] == pytest.approx(51.263, abs=1e-9)


def test_the_mount_carries_the_mjcfs_mount_and_lidar_link_combined_about_its_frame(
    stage, mount, released, description
):
    check_the_mount_carries_its_body_and_lidar_link_combined_about_its_frame(
        stage, ROBOT, description.root_link, *released, mount
    )


def test_every_geom_of_the_model_stands_on_the_body_it_is_fused_into_where_the_model_places_it(
    stage, model, mount, released, description
):
    """The lidar's housing among them, on the mount."""
    unfused, data = released
    links = mujoco_usd.links_of_bodies(model, mount, description.root_link, description.child_links)
    check_every_geom_stands_where_the_model_places_it(stage, ROBOT, unfused, data, mount, links)


def test_every_link_of_the_urdf_stands_where_the_description_places_it(stage, description, described):
    """lidar_link and lidar_frame on the mount among them."""
    assert {mujoco_usd.body_of(link, description.fixed) for link in ("lidar_link", "lidar_frame")} == {
        description.root_link
    }
    check_every_link_stands_where_the_description_places_it(stage, ROBOT, described, description.fixed)


def test_the_engine_sweeps_the_lidar_from_lidar_frame_on_the_mount(stage, described):
    check_the_engine_sweeps_the_lidar_from_its_frame_on_the_mount(stage, ROBOT, known(builder.ROBOT_ID), described)


def test_the_wheels_turn_without_limits_about_their_axle(stage, description):
    check_the_wheels_turn_without_limits_about_their_axle(
        stage, builder.PATHS, description.wheels, description.child_links, description.root_link
    )
    assert description.wheels == WHEELS


def test_the_robot_roots_its_articulation_and_stands_free(stage):
    root = stage.GetPrimAtPath(ROBOT)
    assert root.HasAPI(UsdPhysics.ArticulationRootAPI)
    joints = [prim for prim in Usd.PrimRange(root) if prim.IsA(UsdPhysics.Joint)]
    assert sorted(prim.GetName() for prim in joints) == list(WHEELS)


def test_each_wheel_carries_the_rate_loop_its_model_runs_it_with(stage, model, description):
    check_each_wheel_carries_the_rate_loop_its_model_runs_it_with(stage, builder.PATHS, model, description.wheels)


# A wheel on a hinge of the attributes `joint` a test gives it, driven by the
# actuators the test gives it.
_WHEEL_MJCF = """<mujoco><worldbody><body><joint name="wheel" type="hinge" {joint}/>
<geom type="sphere" size="0.1"/></body></worldbody><actuator>{actuators}</actuator></mujoco>"""
# A hinge whose actuator force its range caps at 16 N m either way.
_CAPPED = 'actuatorfrclimited="true" actuatorfrcrange="-16 16"'
# The two actuators a wheel's rate loop runs on.
_RATE_LOOP = '<velocity name="p" joint="wheel" kv="64"/><intvelocity name="i" joint="wheel" kp="128"/>'


def _wheel_driven_by(actuators: str, joint: str = _CAPPED):
    return mujoco.MjModel.from_xml_string(_WHEEL_MJCF.format(joint=joint, actuators=actuators))


def test_a_wheel_driven_as_the_engines_run_it_gives_its_loop():
    model = _wheel_driven_by(_RATE_LOOP)

    assert mujoco_usd.rate_loop_of(model, "wheel") == mujoco_usd.RateLoop(
        proportional_gain=64.0, integral_gain=128.0, cap=16.0
    )


@pytest.mark.parametrize(
    ("actuators", "refusal"),
    [
        (
            '<position name="p" joint="wheel" kp="64"/>'
            '<intvelocity name="i" joint="wheel" kp="128"/>',
            "wheel 'wheel': 2 actuators drive it; drive the wheel with one <velocity> actuator",
        ),
        (
            '<velocity name="p" joint="wheel" kv="64"/>'
            '<intvelocity name="i" joint="wheel" kp="128" actrange="-1 1"/>',
            "wheel 'wheel': its actuator 'i' clamps its activation; a wheel turns without end",
        ),
    ],
    ids=["position_servo", "clamped_integral"],
)
def test_a_wheel_the_mujoco_node_refuses_is_refused(actuators, refusal):
    """The builder holds the MJCF to the rule the MuJoCo node holds it to
    (sim_robot_core.rate_loop), so a bundle never bakes a wheel that engine
    refuses."""
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}"):
        mujoco_usd.rate_loop_of(_wheel_driven_by(actuators), "wheel")


@pytest.mark.parametrize(
    ("joint", "cap"),
    [
        ('actuatorfrclimited="false" actuatorfrcrange="-16 16"', "[-16, 16]"),
        ('actuatorfrclimited="true" actuatorfrcrange="-8 16"', "[-8, 16]"),
    ],
    ids=["no_limit", "uneven"],
)
def test_a_wheel_capped_at_no_one_torque_either_way_is_refused(joint, cap):
    refusal = f"wheel 'wheel': its actuators are capped at {cap}; give the joint an actuatorfrcrange of -cap cap"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.rate_loop_of(_wheel_driven_by(_RATE_LOOP, joint), "wheel")


def test_a_wheel_that_turns_about_an_axis_other_than_its_bodys_y_is_refused():
    model = _wheel_driven_by(_RATE_LOOP, f'{_CAPPED} axis="1 0 0"')
    refusal = f"wheel joint 'wheel' turns about {model.jnt_axis[0]}, not its body's y"
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        mujoco_usd.define_wheel_joint(Usd.Stage.CreateInMemory(), builder.PATHS, model, "wheel", {})


# The description of a base on the wheels left_wheel_joint and right_wheel_joint.
_TWO_WHEELS = builder.Description(
    digest="digest",
    root_link="base_footprint",
    wheels=("left_wheel_joint", "right_wheel_joint"),
    child_links={"left_wheel_joint": "left_wheel_link", "right_wheel_joint": "right_wheel_link"},
    fixed={},
)


def _release(directory: Path, inside: str, assets: str = "") -> Path:
    """A release of the base in `directory`: its MJCF's mount, the body
    `base`, holds `inside`, and the MJCF's assets are `assets`."""
    return release_of_mjcf(directory, builder.ROBOT_ID, inside, assets)


def _wheel_body(joint: str) -> str:
    """A body `<joint>_body` that the hinge `joint` turns about its y."""
    return (
        f'<body name="{joint}_body"><joint name="{joint}" type="hinge" axis="0 1 0"/>'
        '<geom type="sphere" size="0.05"/></body>'
    )


def test_a_mesh_drawn_in_two_colours_is_refused(tmp_path):
    drawn = "".join(
        f'<geom type="mesh" mesh="shell" group="{mujoco_usd.VISUAL_GROUP}" rgba="{rgba}"/>'
        for rgba in ("1 0 0 1", "0 1 0 1")
    )
    release = _release(tmp_path, drawn, '<mesh name="shell" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>')
    with pytest.raises(ValueError, match="^the MJCF draws the mesh 'shell' in two colours$"):
        mujoco_usd.compile_rolling(release, builder.ROBOT_ID)


def test_hinges_other_than_the_descriptions_wheels_are_refused(tmp_path):
    release = _release(tmp_path, _wheel_body("left_wheel_joint"))
    refusal = (
        "the MJCF turns ['left_wheel_joint'], and the description's differential base "
        "('left_wheel_joint', 'right_wheel_joint')"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        builder.build_stage(release, _TWO_WHEELS, tmp_path / "stage")


def test_a_body_a_joint_other_than_a_wheels_moves_is_refused(tmp_path):
    bumper = '<body name="bumper"><joint name="bumper" type="slide"/><geom type="sphere" size="0.05"/></body>'
    release = _release(tmp_path, _wheel_body("left_wheel_joint") + _wheel_body("right_wheel_joint") + bumper)
    refusal = (
        "the MJCF's bodies, each body no joint moves fused into the one it hangs from, are "
        "['base', 'left_wheel_joint_body', 'right_wheel_joint_body', 'bumper'], and the ones its mount and its "
        "hinges make links of are ['base', 'left_wheel_joint_body', 'right_wheel_joint_body']"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(refusal)}$"):
        builder.build_stage(release, _TWO_WHEELS, tmp_path / "stage")


def test_bodies_no_joint_moves_fuse_into_the_body_they_hang_from(tmp_path):
    """A body no joint moves, on the mount or on another such body, is part
    of the mount: its mass adds to the mount's and its geoms stand on it."""
    bracket = (
        '<body name="bracket" pos="0.1 0 0"><geom type="sphere" size="0.05"/>'
        '<body name="bumper" pos="0.1 0 0"><geom type="sphere" size="0.05"/></body></body>'
    )
    release = _release(tmp_path, bracket)
    unfused = mujoco.MjModel.from_xml_path(str(release / builder.ROBOT_ID / "base.xml"))

    model = mujoco_usd.compile_rolling(release, builder.ROBOT_ID)

    assert [model.body(body).name for body in range(model.nbody)] == ["world", "base"]
    assert model.body_mass[1] == pytest.approx(sum(unfused.body_mass))
    assert sorted(float(x) for x in model.geom_pos[:, 0]) == pytest.approx([0.0, 0.1, 0.2])


def test_the_engine_runs_the_loop_the_stage_carries(stage, model, description):
    check_the_engine_runs_the_loop_the_stage_carries(stage, ROBOT, model, description.wheels, known(builder.ROBOT_ID))


def test_the_tires_grip_as_the_model_gives_and_the_casters_slide(stage, model, description):
    check_the_tires_grip_as_the_model_gives_and_the_casters_slide(
        stage, builder.PATHS, model, description.wheels, description.child_links, description.root_link
    )
    chassis = stage.GetPrimAtPath(f"{ROBOT}/base_footprint/collisions").GetChildren()
    assert sum(shape.IsA(UsdGeom.Sphere) for shape in chassis) == 4


def test_each_tire_friction_names_a_material_of_its_own():
    """Two tires of one friction share its material, and a tire of another
    friction takes one of its own."""
    frictions = (1.0, 0.8, 1.0)
    model = SimpleNamespace(
        geom_condim=np.full(len(frictions), 3),
        geom_friction=np.array([(friction, 0.005, 0.0001) for friction in frictions]),
    )
    stage = Usd.Stage.CreateInMemory()
    contacts: dict = {}
    tires = [
        mujoco_usd.contact_of(stage, builder.PATHS, model, geom, True, contacts) for geom in range(len(frictions))
    ]
    assert [tire.GetPath().name for tire in tires] == ["tire_1p0", "tire_0p8", "tire_1p0"]
    assert [
        UsdPhysics.MaterialAPI(tire.GetPrim()).GetDynamicFrictionAttr().Get() for tire in tires
    ] == pytest.approx(frictions)


def test_every_body_draws_its_meshes_in_their_model_colors_and_hides_its_collisions(stage, model):
    check_every_body_draws_in_its_model_colours_and_hides_its_collisions(stage, ROBOT, model)
