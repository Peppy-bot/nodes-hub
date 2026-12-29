"""Where a robot stands on the stage, against real USD: the order an xform's
ops are listed in decides where a turned robot ends up, a referenced model
brings its own ops, a placement is a pose in world whose unit quaternion the
prim turns to, a robot that rolls stands where its wheels carried it, and
each join, leave and move has the floor judged again under the robots."""

import math
import sys
from types import ModuleType

import pytest
from control_core_py.geometry import (
    Point,
    Pose,
    PoseTarget,
    UnitQuaternion,
    product,
    quaternion_of_yaw,
)
from pxr import Gf, Sdf, Usd, UsdGeom

from _world import known, placement_at
from _world import world_module as _world_module

QUARTER_TURN = math.pi / 2
# A base turned a quarter, its body pitched 0.1 rad nose down on its casters.
TILTED = Pose.parse(
    (3.0, 0.5, 0.01), product(quaternion_of_yaw(QUARTER_TURN), (0.0, math.sin(0.05), 0.0, math.cos(0.05)))
)


@pytest.fixture(name="place")
def _place():
    return _world_module().World.place


def _prim(carries_orient: bool):
    """A prim as a reference leaves it: some models carry an orient op of
    their own and no translate. The stage comes back with it, because a prim
    outlives nothing."""
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    if carries_orient:
        UsdGeom.Xformable(prim).AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0, 0, 0)))
    return stage, prim


def _base_of(prim):
    """Where the robot's own origin ends up in the world."""
    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    return local.Transform(Gf.Vec3d(0, 0, 0))


@pytest.mark.parametrize("carries_orient", [False, True], ids=["bare", "model-has-orient"])
def test_a_turned_robot_stands_where_it_was_placed(place, carries_orient):
    _stage, prim = _prim(carries_orient)

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    base = _base_of(prim)
    assert base[0] == pytest.approx(1.0, abs=1e-6), base
    assert base[1] == pytest.approx(0.0, abs=1e-6), base


@pytest.mark.parametrize("carries_orient", [False, True], ids=["bare", "model-has-orient"])
def test_the_robot_turns_about_its_own_base(place, carries_orient):
    _stage, prim = _prim(carries_orient)

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    # A point a metre ahead of the base swings to a metre to its left.
    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    ahead = local.Transform(Gf.Vec3d(1, 0, 0))
    assert ahead[0] == pytest.approx(1.0, abs=1e-6), ahead
    assert ahead[1] == pytest.approx(1.0, abs=1e-6), ahead


def test_the_placement_ops_lead_whatever_the_model_carried(place):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    xform = UsdGeom.Xformable(prim)
    xform.AddOrientOp().Set(Gf.Quatf(1.0, Gf.Vec3f(0, 0, 0)))
    xform.AddScaleOp().Set(Gf.Vec3f(2.0, 2.0, 2.0))

    place(prim, (0.0, 0.0, 0.0), quaternion_of_yaw(0.0))

    assert [op.GetOpName() for op in xform.GetOrderedXformOps()] == [
        "xformOp:translate",
        "xformOp:orient",
        "xformOp:scale",
    ]


def test_a_placement_naming_no_orientation_moves_the_prim_and_keeps_its_turn(place):
    _stage, prim = _prim(carries_orient=True)
    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    place(prim, (0.0, 2.0, 0.0))

    base = _base_of(prim)
    assert base[0] == pytest.approx(0.0, abs=1e-6), base
    assert base[1] == pytest.approx(2.0, abs=1e-6), base
    # Still a quarter turn: a point a metre ahead of the base is a metre to
    # its left of where it stands.
    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    ahead = local.Transform(Gf.Vec3d(1, 0, 0))
    assert ahead[0] == pytest.approx(0.0, abs=1e-6), ahead
    assert ahead[1] == pytest.approx(3.0, abs=1e-6), ahead
    assert [op.GetOpName() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()][:2] == [
        "xformOp:translate",
        "xformOp:orient",
    ]


def _live(monkeypatch, stage):
    """Hands `stage` to the world through omni.usd as the live stage."""
    fake_usd = ModuleType("omni.usd")
    fake_usd.get_context = lambda: type("Ctx", (), {"get_stage": staticmethod(lambda: stage)})()
    monkeypatch.setitem(sys.modules, "omni.usd", fake_usd)
    # `import omni.usd` then reads it off the parent package.
    monkeypatch.setattr(sys.modules["omni"], "usd", fake_usd, raising=False)


def _stage_of(monkeypatch, world_module, *placements, models=("openarm_v2", "so101")):
    """A world standing alpha and bravo, of `models`, at `placements`, on a
    live USD stage the world reaches through omni.usd, with that stage and
    alpha's prim. The stage comes back with them, because a prim outlives
    nothing."""
    stage = Usd.Stage.CreateInMemory()
    alpha = stage.DefinePrim("/World/alpha", "Xform")
    stage.DefinePrim("/World/bravo", "Xform")

    world = world_module.World(head_camera_pack=None)
    world._robots = {
        name: world_module.Robot(instance=name, known=known(model), placement=at)
        for name, model, at in zip(("alpha", "bravo"), models, placements)
    }
    _live(monkeypatch, stage)
    return stage, world, alpha


def test_a_move_carries_the_record_with_the_prim(monkeypatch, place):
    world_module = _world_module()
    at = placement_at(0.0)
    _stage, world, alpha = _stage_of(monkeypatch, world_module, at, at)

    moved = world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), quaternion_of_yaw(QUARTER_TURN)))

    # The listing follows the prim, so the scene does not report a stale spot
    # or a stale heading.
    assert moved.placement == Pose.parse((2.0, -1.0, 0.0), quaternion_of_yaw(QUARTER_TURN))
    assert world._robots["alpha"].placement == moved.placement
    # It is the robot it was, of the model it joined as.
    assert (moved.instance, moved.model) == ("alpha", "openarm_v2")
    assert _base_of(alpha)[0] == pytest.approx(2.0, abs=1e-6)
    assert _base_of(alpha)[1] == pytest.approx(-1.0, abs=1e-6)
    # The prim faces the heading it was moved to: a point a metre ahead of
    # the base swings to a metre to its left.
    local = UsdGeom.Xformable(alpha).GetLocalTransformation(Usd.TimeCode.Default())
    ahead = local.Transform(Gf.Vec3d(1, 0, 0))
    assert ahead[0] == pytest.approx(2.0, abs=1e-6), ahead
    assert ahead[1] == pytest.approx(0.0, abs=1e-6), ahead
    # The robot that was not asked to move stands where it was, as it was.
    assert world._robots["bravo"].placement == at


def test_a_move_whose_target_gives_no_orientation_keeps_the_heading(monkeypatch, place):
    world_module = _world_module()
    facing = Pose.parse((0.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))
    _stage, world, alpha = _stage_of(monkeypatch, world_module, facing)

    moved = world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), None))

    assert moved.placement == Pose(Point((2.0, -1.0, 0.0)), facing.orientation)
    local = UsdGeom.Xformable(alpha).GetLocalTransformation(Usd.TimeCode.Default())
    ahead = local.Transform(Gf.Vec3d(1, 0, 0))
    assert ahead[0] == pytest.approx(2.0, abs=1e-6), ahead
    assert ahead[1] == pytest.approx(0.0, abs=1e-6), ahead


def test_moving_a_robot_that_does_not_stand_says_so(monkeypatch):
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    with pytest.raises(KeyError, match="charlie"):
        world.move("charlie", PoseTarget.parse((0.0, 0.0, 0.0), None))


def test_a_spot_promised_to_an_admitted_robot_is_not_offered_twice():
    """Standing a robot happens later, on the thread that steps the scene, so
    between admitting two robots the first is not standing anywhere yet."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)

    first = world.free_spot()
    second = world.free_spot(promised=(first,))

    assert second.position != first.position
    # A spot the engine lays out faces as authored.
    assert first.orientation == second.orientation == UnitQuaternion.IDENTITY
    assert world.occupied(first, promised=(first,))
    assert not world.occupied(second, promised=(first,))


def test_a_robot_with_no_name_is_refused():
    world_module = _world_module()

    with pytest.raises(ValueError, match="stands under the name of the copy it runs as"):
        world_module.name_in_the_stage("")


def test_a_name_standing_twice_is_refused():
    """Admission has already found the caller a name, so a second robot
    under it is the stage saying what the registry did not."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    spot = placement_at(0.0)
    world._robots["alpha"] = world_module.Robot(  # pylint: disable=W0212
        instance="alpha", known=known("openarm_v2"), placement=spot
    )

    with pytest.raises(ValueError, match=r"'alpha' is still on the stage"):
        world.add("alpha", known("openarm_v2"), spot)


def test_taking_out_a_robot_that_stands_nowhere_changes_nothing():
    """A take-out that raced a stage the robot never reached leaves the
    robots standing alone."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    world._robots["alpha"] = world_module.Robot(  # pylint: disable=W0212
        instance="alpha",
        known=known("openarm_v2"),
        placement=placement_at(0.0),
    )

    world.remove("ghost")

    assert [robot.instance for robot in world.robots()] == ["alpha"]


def test_the_robots_of_a_stage_are_listed_in_the_order_they_joined():
    """Every name a robot answers to carries its own, so the order is what
    a reader of `stack list` and of this engine's log sees."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    for name, spot in (("alpha", 0.0), ("bravo", 1.5), ("charlo", 3.0)):
        world._robots[name] = world_module.Robot(  # pylint: disable=W0212
            instance=name,
            known=known("openarm_v2"),
            placement=placement_at(spot),
        )

    assert [robot.instance for robot in world.robots()] == ["alpha", "bravo", "charlo"]


def test_a_robot_nearer_than_the_lattice_leaves_them_counts_as_on_the_spot():
    """It is the distance between two placements that counts, not which
    lattice square each falls in: two robots nearer together than the lattice
    leaves them resolve their overlap by throwing each other."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    pitch = world_module.SPOT_PITCH_M
    promised = placement_at(pitch * 0.49)

    # Hand-picked spots either side of a lattice line, 2 cm apart.
    beside = placement_at(pitch * 0.51)

    assert world.occupied(beside, promised=(promised,))
    # A spot a whole pitch from the one promised is free, wherever the
    # lattice's own lines fall between them.
    clear = placement_at(pitch * 0.49 + pitch)
    assert not world.occupied(clear, promised=(promised,))


def test_the_robot_standing_in_the_way_is_the_one_named():
    """A spot is held by a robot standing on it as much as by one promised
    it, and which of the two decides what the caller is told."""
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    spot = placement_at(0.0)
    world._robots["alpha"] = world_module.Robot(  # pylint: disable=W0212
        instance="alpha", known=known("openarm_v2"), placement=spot
    )

    assert world.standing_within(spot).instance == "alpha"
    assert world.occupied(spot)
    assert world.standing_within(placement_at(world_module.SPOT_PITCH_M)) is None


def test_a_name_carrying_the_prim_separator_is_refused():
    """Every robot is a prim of the stage under its own name, so a name
    carrying the separator nests one robot inside another's path."""
    world_module = _world_module()

    with pytest.raises(ValueError, match=r"peppy stack join LAUNCHER -i left_arm"):
        world_module.name_in_the_stage("left/arm")

    assert world_module.name_in_the_stage("alpha") == "alpha"


def test_a_full_stage_is_refused_the_way_a_taken_spot_is(monkeypatch):
    """Admission answers the goal with the reason its robot was refused, and
    reads every one of those reasons off a ValueError. Two rings put a robot
    on the origin and on the eight spots around it."""
    world_module = _world_module()
    monkeypatch.setattr(world_module, "_MAX_RINGS", 2)
    world = world_module.World(head_camera_pack=None)
    pitch = world_module.SPOT_PITCH_M
    taken = tuple(placement_at(row * pitch, column * pitch) for row in (-1, 0, 1) for column in (-1, 0, 1))

    with pytest.raises(ValueError, match=r"every spot this stage lays out is taken"):
        world.free_spot(taken)


def test_the_listing_waits_while_a_robot_is_being_stood():
    """Robots are stood on the thread that steps the scene and listed on the
    one serving the contracts, and the listing waits for a stand to finish
    before it reads the stage."""
    import threading

    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    at = placement_at(0.0)

    inside = threading.Event()
    finish = threading.Event()

    def slow_add():
        with world._lock:
            inside.set()
            finish.wait(5)
            world._robots["alpha"] = world_module.Robot(
                instance="alpha", known=known("openarm_v2"), placement=at
            )

    stepping = threading.Thread(target=slow_add)
    stepping.start()
    assert inside.wait(5), "the stepping thread never took the world"

    listed = []
    reader = threading.Thread(target=lambda: listed.append(world.robots()))
    reader.start()
    reader.join(0.2)
    assert reader.is_alive(), "the listing read the world mid-change"

    finish.set()
    stepping.join(5)
    reader.join(5)
    assert [robot.instance for robot in listed[0]] == ["alpha"]


@pytest.mark.parametrize(
    "precision",
    [
        UsdGeom.XformOp.PrecisionDouble,
        UsdGeom.XformOp.PrecisionFloat,
        UsdGeom.XformOp.PrecisionHalf,
    ],
    ids=["double", "float", "half"],
)
def test_a_model_turns_whatever_width_its_orient_op_was_authored_at(place, precision):
    """USD refuses a quaternion of the wrong width, and a referenced model
    brings whichever its author chose."""
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    UsdGeom.Xformable(prim).AddOrientOp(precision)

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    ahead = local.Transform(Gf.Vec3d(1, 0, 0))
    assert ahead[0] == pytest.approx(1.0, abs=1e-2), ahead
    assert ahead[1] == pytest.approx(1.0, abs=1e-2), ahead


@pytest.mark.parametrize(
    ("name", "value_type", "value"),
    [
        ("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(9, 9, 9)),
        ("xformOp:translate", Sdf.ValueTypeNames.Float3, Gf.Vec3f(9, 9, 9)),
        ("xformOp:translate", Sdf.ValueTypeNames.Half3, Gf.Vec3h(9, 9, 9)),
        ("xformOp:orient", Sdf.ValueTypeNames.Quatd, Gf.Quatd(0, 1, 0, 0)),
        ("xformOp:orient", Sdf.ValueTypeNames.Quatf, Gf.Quatf(0, 1, 0, 0)),
        ("xformOp:orient", Sdf.ValueTypeNames.Quath, Gf.Quath(0, 1, 0, 0)),
    ],
    ids=["translate-double", "translate-float", "translate-half", "orient-double", "orient-float", "orient-half"],
)
def test_an_op_a_model_brings_and_leaves_out_of_its_order_is_written_at_its_own_width(
    place, name, value_type, value
):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    prim.CreateAttribute(name, value_type, custom=False).Set(value)

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    assert prim.GetAttribute(name).GetTypeName() == value_type
    _assert_carries(prim, ahead=(1.0, 1.0, 0.0), above=(1.0, 0.0, 1.0))


def _assert_carries(prim, ahead, above):
    """The prim carries the point a metre ahead of its origin to `ahead` and
    the one a metre above it to `above`, which together tell its position,
    its turn and its size."""
    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    assert tuple(local.Transform(Gf.Vec3d(1, 0, 0))) == pytest.approx(ahead, abs=1e-3)
    assert tuple(local.Transform(Gf.Vec3d(0, 0, 1))) == pytest.approx(above, abs=1e-3)


def _turned_by_a_rotate(xform):
    xform.AddRotateZYXOp().Set(Gf.Vec3f(30, 40, 50))


def _turned_about_one_axis(xform):
    xform.AddRotateXOp().Set(90.0)


def _turned_about_a_pivot(xform):
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "pivot").Set(Gf.Vec3f(1, 2, 3))
    xform.AddRotateXYZOp().Set(Gf.Vec3f(30, 40, 50))
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionFloat, "pivot", isInverseOp=True)


def _turned_and_moved_by_a_matrix(xform):
    matrix = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 1, 0), 50))
    matrix.SetTranslateOnly(Gf.Vec3d(5, 6, 7))
    xform.AddTransformOp().Set(matrix)


def _turned_in_the_frame_of_a_matrix(xform):
    frame = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 1), 40))
    frame.SetTranslateOnly(Gf.Vec3d(5, 6, 7))
    xform.AddTransformOp(opSuffix="frame").Set(frame)
    xform.AddRotateXOp().Set(90.0)
    xform.AddTransformOp(opSuffix="frame", isInverseOp=True)


_TURNED = [
    _turned_by_a_rotate, _turned_about_one_axis, _turned_about_a_pivot, _turned_and_moved_by_a_matrix,
    _turned_in_the_frame_of_a_matrix,
]


@pytest.mark.parametrize("turned", _TURNED)
def test_the_pose_asked_for_replaces_the_turn_and_the_offset_a_model_brings(place, turned):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    turned(UsdGeom.Xformable(prim))

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))

    _assert_carries(prim, ahead=(1.0, 1.0, 0.0), above=(1.0, 0.0, 1.0))


def test_a_model_sized_by_a_matrix_keeps_its_size(place):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    size = Gf.Matrix4d().SetScale(Gf.Vec3d(0.5, 2.0, 3.0))
    turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 1, 0), 50))
    UsdGeom.Xformable(prim).AddTransformOp().Set(size * turn)

    place(prim, (0.0, 0.0, 0.0), quaternion_of_yaw(0.0))

    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    assert Gf.IsClose(local, size, 1e-9), local


@pytest.mark.parametrize("turned", _TURNED)
def test_a_placement_naming_no_orientation_keeps_the_turn_a_model_brings_and_not_its_offset(place, turned):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    turned(UsdGeom.Xformable(prim))
    authored = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    position = Gf.Vec3d(0, 2, 0)

    place(prim, tuple(position))

    ahead, above = (tuple(position + authored.TransformDir(axis)) for axis in (Gf.Vec3d(1, 0, 0), Gf.Vec3d(0, 0, 1)))
    _assert_carries(prim, ahead=ahead, above=above)
    # A second placement stands it the same way: the turn is its own now.
    place(prim, tuple(position))
    _assert_carries(prim, ahead=ahead, above=above)


def test_a_placement_naming_no_scale_keeps_the_size_and_one_naming_it_replaces_it(place):
    stage = Usd.Stage.CreateInMemory()
    prim = stage.DefinePrim("/openarm/alpha", "Xform")
    UsdGeom.Xformable(prim).AddScaleOp().Set(Gf.Vec3f(3, 3, 3))

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(0.0))
    _assert_carries(prim, ahead=(4.0, 0.0, 0.0), above=(1.0, 0.0, 3.0))

    place(prim, (1.0, 0.0, 0.0), quaternion_of_yaw(0.0), (2.0, 2.0, 2.0))
    _assert_carries(prim, ahead=(3.0, 0.0, 0.0), above=(1.0, 0.0, 2.0))


def test_a_prim_placed_with_an_orientation_about_x_lies_on_its_side(place):
    """The placement takes any unit quaternion, not only a turn about +z: a
    quarter turn about +x carries a point above the origin to its left."""
    _stage, prim = _prim(False)
    half = math.sqrt(0.5)

    place(prim, (0.0, 0.0, 0.0), (half, 0.0, 0.0, half))

    local = UsdGeom.Xformable(prim).GetLocalTransformation(Usd.TimeCode.Default())
    above = local.Transform(Gf.Vec3d(0, 0, 1))
    assert above[1] == pytest.approx(-1.0, abs=1e-6), above
    assert above[2] == pytest.approx(0.0, abs=1e-6), above


def test_a_robot_that_rolls_is_recorded_where_its_wheels_carried_it_tilted_as_its_body_is():
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    world._robots = {"delta": world_module.Robot(instance="delta", known=known("botshare_base"), placement=placement_at(0.0))}

    world.roll(1.0, {"delta": (TILTED, (0.2, 0.0, 0.0), (0.0, 0.0, 0.3))})

    (robot,) = world.robots()
    record = robot.record()
    assert (record.position, record.orientation) == (TILTED.position.position, TILTED.orientation.xyzw)
    assert (record.linear_velocity, record.angular_velocity) == ((0.2, 0.0, 0.0), (0.0, 0.0, 0.3))
    # It stands at that position, facing the heading its wheels turned it to.
    assert robot.placement.position.position == (3.0, 0.5, 0.01)
    assert robot.placement.orientation.xyzw[:2] == (0.0, 0.0)
    assert robot.placement.orientation.yaw() == pytest.approx(QUARTER_TURN)
    # The next robot is given room from where it rolled to.
    assert world.occupied(placement_at(3.0, 0.5))
    assert not world.occupied(placement_at(0.0))
    # A robot that left is not recorded again.
    world._robots.clear()
    world.roll(2.0, {"delta": (TILTED, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))})
    assert world.robots() == []


def test_a_robot_fixed_to_the_world_is_recorded_at_its_placement_at_rest():
    placement = Pose.parse((1.0, 0.0, 0.0), quaternion_of_yaw(QUARTER_TURN))
    robot = _world_module().Robot(instance="alpha", known=known("so101"), placement=placement)

    record = robot.record()

    assert (record.robot, record.model) == ("alpha", "so101")
    assert (record.position, record.orientation) == (
        robot.placement.position.position,
        robot.placement.orientation.xyzw,
    )
    assert (record.linear_velocity, record.angular_velocity) == ((0.0,) * 3, (0.0,) * 3)


def test_a_robot_that_rolls_is_set_down_once_it_is_moved_and_a_standing_one_is_not(monkeypatch, place):
    world_module = _world_module()
    _stage, world, _alpha = _stage_of(
        monkeypatch, world_module, placement_at(0.0), placement_at(3.0), models=("botshare_base", "so101")
    )

    world.roll(1.0, {"alpha": (TILTED, (0.2, 0.0, 0.0), (0.0, 0.0, 0.3))})
    moved = world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), None))
    world.move("bravo", PoseTarget.parse((4.0, 0.0, 0.0), None))

    assert world.take_set_down({"alpha", "bravo"}) == {"alpha"}
    assert world.take_set_down({"alpha", "bravo"}) == set()
    # Set down at its new placement, at rest.
    record = moved.record()
    assert (record.position, record.orientation) == (
        moved.placement.position.position,
        moved.placement.orientation.xyzw,
    )
    assert (record.linear_velocity, record.angular_velocity) == ((0.0,) * 3, (0.0,) * 3)


def test_a_moved_robot_whose_views_do_not_read_is_set_down_by_the_first_step_that_reads_them(monkeypatch, place):
    world_module = _world_module()
    _stage, world, _alpha = _stage_of(
        monkeypatch, world_module, placement_at(0.0), placement_at(3.0), models=("botshare_base", "so101")
    )

    world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), None))

    assert world.take_set_down({"bravo"}) == set()
    assert world.take_set_down({"alpha", "bravo"}) == {"alpha"}


def test_a_moved_robot_that_leaves_before_its_views_read_is_never_set_down(monkeypatch, place):
    """A robot that joins later under its name stands where it joins."""
    world_module = _world_module()
    _stage, world, _alpha = _stage_of(
        monkeypatch, world_module, placement_at(0.0), placement_at(3.0), models=("botshare_base", "so101")
    )

    world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), None))
    world.remove("alpha")

    assert world.take_set_down({"alpha", "bravo"}) == set()


def test_a_robot_that_rolls_is_stood_where_it_rolled_before_the_stage_is_edited(monkeypatch, place):
    """A timeline that stops sets every body back on its prim."""
    world_module = _world_module()
    _stage, world, alpha = _stage_of(
        monkeypatch, world_module, placement_at(0.0), placement_at(3.0), models=("botshare_base", "so101")
    )
    world.roll(
        1.0,
        {
            "alpha": (Pose.parse((1.5, -0.5, 0.0), quaternion_of_yaw(QUARTER_TURN)), (0.2, 0.0, 0.0), (0.0, 0.0, 0.3)),
            "bravo": (placement_at(9.0), (0.0,) * 3, (0.0,) * 3),
        },
    )

    world.stand_where_rolled()

    assert _base_of(alpha)[:2] == pytest.approx((1.5, -0.5), abs=1e-6)
    # The record holds as the stage does, still where it stands.
    (stood, _) = world.robots()
    record = stood.record()
    assert (record.position, record.orientation) == (
        stood.placement.position.position,
        stood.placement.orientation.xyzw,
    )
    assert (record.linear_velocity, record.angular_velocity) == ((0.0,) * 3, (0.0,) * 3)
    bravo = _stage.GetPrimAtPath("/World/bravo")
    assert not UsdGeom.Xformable(bravo).GetOrderedXformOps(), "a robot fixed to the world is left as it stands"


def test_a_robot_that_joins_stands_on_the_stages_floor_until_the_floor_is_judged_under_it(monkeypatch):
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    monkeypatch.setattr(world, "_reference", lambda robot, pack: ())
    stage = Usd.Stage.CreateInMemory()
    _live(monkeypatch, stage)

    world.add("alpha", known("botshare_base"), placement_at(2.0, -1.0))

    assert stage.GetPrimAtPath(world_module.GROUND_PRIM).IsValid()
    assert world.take_floor_judgment() is True
    assert world.take_floor_judgment() is False
    assert world.floor_spots() == [(2.0, -1.0)]


def test_a_robot_that_leaves_has_the_floor_judged_again(monkeypatch):
    world_module = _world_module()
    _stage, world, _alpha = _stage_of(monkeypatch, world_module, placement_at(0.0), placement_at(3.0))
    monkeypatch.setattr(world_module.World, "_unreference", staticmethod(lambda robot: None))

    world.remove("ghost")
    assert world.take_floor_judgment() is False

    world.remove("alpha")

    assert world.take_floor_judgment() is True
    assert world.floor_spots() == [(3.0, 0.0)]


def test_a_robot_that_is_moved_stands_on_the_stages_floor_until_the_floor_is_judged_where_it_now_stands(
    monkeypatch, place
):
    world_module = _world_module()
    stage, world, _alpha = _stage_of(monkeypatch, world_module, placement_at(0.0), placement_at(3.0))

    world.move("alpha", PoseTarget.parse((2.0, -1.0, 0.0), None))

    assert stage.GetPrimAtPath(world_module.GROUND_PRIM).IsValid()
    assert world.take_floor_judgment() is True
    assert world.floor_spots() == [(2.0, -1.0), (3.0, 0.0)]


def test_the_stages_floor_where_it_stands_is_not_laid_again(monkeypatch):
    world_module = _world_module()
    stage = Usd.Stage.CreateInMemory()
    world_module.World.lay_floor(stage)
    laid = []
    monkeypatch.setattr(world_module.World, "lay_floor", staticmethod(laid.append))
    world = world_module.World(head_camera_pack=None)

    world.lay_floor_until_judged(stage)

    assert laid == []
    assert world.take_floor_judgment() is True


def test_a_listing_pairs_the_records_with_the_engine_time_of_the_step_that_recorded_them():
    world_module = _world_module()
    world = world_module.World(head_camera_pack=None)
    world._robots = {"delta": world_module.Robot(instance="delta", known=known("botshare_base"), placement=placement_at(0.0))}
    assert world.listing()[0] is None

    world.roll(1.0, {"delta": (TILTED, (0.2, 0.0, 0.0), (0.0, 0.0, 0.3))})

    recorded_s, (robot,) = world.listing()
    assert (recorded_s, robot.record().position) == (1.0, TILTED.position.position)
