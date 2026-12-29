"""Spawns on a real USD stage, of assets these tests write: the object stands
at the pose and the scale its command gives whatever its asset's root brings,
and a spawn that fails leaves the stage as it found it."""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from control_core_py.geometry import quaternion_of_yaw
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from _world import _ENGINE_DIR, world_module

_OBJECT = "/World/RuntimeObjects/obj_1"
_POSITION = (0.7, 0.0, 0.8)
_TURN = quaternion_of_yaw(0.5)
_SCALE = 6.0


@pytest.fixture(name="stage")
def _stage():
    return Usd.Stage.CreateInMemory()


@pytest.fixture(name="launcher")
def _launcher(monkeypatch, stage):
    """The launcher on `stage`, its Isaac modules stood in, with the world
    that places what it spawns."""
    world = world_module()
    omni_usd = ModuleType("omni.usd")
    omni_usd.get_context = lambda: SimpleNamespace(get_stage=lambda: stage)
    bridge_extension = ModuleType("bridge_extension")
    bridge_extension.IsaacBridgeExtension = Mock()
    monkeypatch.setitem(sys.modules, "omni.usd", omni_usd)
    monkeypatch.setattr(sys.modules["omni"], "usd", omni_usd, raising=False)
    monkeypatch.setitem(sys.modules, "bridge_extension", bridge_extension)
    spec = importlib.util.spec_from_file_location("_launcher_spawn_under_test", _ENGINE_DIR / "_launcher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RuntimeCommanderServer", Mock())
    launcher = module.SimLauncher(
        Mock(), world.World(head_camera_pack=None), Mock(), Mock(), Mock(), Mock(), object(), Mock(),
        frame_rate_hz=60, render_mode="RealTimePathTracing", anti_aliasing=3, boot=Mock(),
    )
    launcher._extension = Mock(spec=["remove_from_stage"])
    launcher._extension.remove_from_stage.side_effect = lambda remove: remove()
    return launcher


def _asset(directory, *root_ops, listed=()):
    """An asset file: a cube under a root that holds `root_ops`, each an
    attribute's name, type and value, and lists those of `listed` in its
    order."""
    path = directory / "asset.usda"
    asset = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(asset, "/block")
    asset.SetDefaultPrim(root.GetPrim())
    UsdGeom.Cube.Define(asset, "/block/cube")
    for name, value_type, value in root_ops:
        root.GetPrim().CreateAttribute(name, value_type, custom=False).Set(value)
    root.CreateXformOpOrderAttr(list(listed))
    asset.Save()
    return path


def _spawn(launcher, asset, **fields):
    launcher._runtime_spawn_usd({
        "name": "obj_1", "path": str(asset), "position": list(_POSITION), "orientation": list(_TURN),
        "scale": [_SCALE] * 3, "physics": "static", "mass": 0.0, **fields,
    })


def _standing(stage):
    """The object's position, its orientation as (x, y, z, w) and the length
    each of its axes is scaled to."""
    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(_OBJECT)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    turn = matrix.RemoveScaleShear().ExtractRotationQuat()
    return (
        tuple(matrix.ExtractTranslation()),
        (*turn.GetImaginary(), turn.GetReal()),
        tuple(matrix.GetRow3(axis).GetLength() for axis in range(3)),
    )


def _assert_stands_as_asked(stage):
    position, orientation, scale = _standing(stage)
    assert position == pytest.approx(_POSITION, abs=1e-3)
    assert orientation == pytest.approx(_TURN, abs=1e-3)
    assert scale == pytest.approx((_SCALE,) * 3, abs=1e-2)


def test_a_block_whose_order_leaves_out_its_orient_is_spawned(launcher, stage, tmp_path):
    """The coloured blocks of NVIDIA's library: the block they reference
    brings `orient` at double precision, and their own order turns by
    `rotateZYX` in its place."""
    asset = _asset(
        tmp_path,
        ("xformOp:translate", Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)),
        ("xformOp:orient", Sdf.ValueTypeNames.Quatd, Gf.Quatd(1)),
        ("xformOp:rotateZYX", Sdf.ValueTypeNames.Double3, Gf.Vec3d(0, 0, 0)),
        ("xformOp:scale", Sdf.ValueTypeNames.Double3, Gf.Vec3d(1, 1, 1)),
        listed=("xformOp:translate", "xformOp:rotateZYX", "xformOp:scale"),
    )

    _spawn(launcher, asset)

    _assert_stands_as_asked(stage)
    assert stage.GetPrimAtPath(f"{_OBJECT}/cube").HasAPI(UsdPhysics.CollisionAPI)


_VEC3 = {"double": Sdf.ValueTypeNames.Double3, "float": Sdf.ValueTypeNames.Float3, "half": Sdf.ValueTypeNames.Half3}
_VEC3_VALUES = {"double": Gf.Vec3d, "float": Gf.Vec3f, "half": Gf.Vec3h}
_QUATERNION = {"double": Sdf.ValueTypeNames.Quatd, "float": Sdf.ValueTypeNames.Quatf, "half": Sdf.ValueTypeNames.Quath}
_QUATERNION_VALUES = {"double": Gf.Quatd, "float": Gf.Quatf, "half": Gf.Quath}


def _own_op(op, width):
    """`op` of an asset's root, authored at `width` with a value of its own."""
    if op == "orient":
        return ("xformOp:orient", _QUATERNION[width], _QUATERNION_VALUES[width](0, 1, 0, 0))
    return (f"xformOp:{op}", _VEC3[width], _VEC3_VALUES[width](3, 3, 3))


@pytest.mark.parametrize("listed", [False, True], ids=["left-out-of-the-order", "listed"])
@pytest.mark.parametrize("width", ["double", "float", "half"])
@pytest.mark.parametrize("op", ["translate", "orient", "scale"])
def test_an_asset_is_spawned_as_asked_whatever_width_its_root_op_was_authored_at(
    launcher, stage, tmp_path, op, width, listed
):
    own = _own_op(op, width)

    _spawn(launcher, _asset(tmp_path, own, listed=(own[0],) if listed else ()))

    _assert_stands_as_asked(stage)


def _turned_asset(directory):
    """An asset whose root turns it a quarter about +x."""
    return _asset(
        directory,
        ("xformOp:rotateZYX", Sdf.ValueTypeNames.Double3, Gf.Vec3d(90, 0, 0)),
        listed=("xformOp:rotateZYX",),
    )


def test_an_asset_with_a_turn_of_its_own_faces_the_way_the_command_asks(launcher, stage, tmp_path):
    _spawn(launcher, _turned_asset(tmp_path))

    _assert_stands_as_asked(stage)


def test_an_asset_with_a_turn_of_its_own_stands_as_authored_when_the_command_asks_for_no_orientation(
    launcher, stage, tmp_path
):
    _spawn(launcher, _turned_asset(tmp_path), orientation=None)

    position, orientation, scale = _standing(stage)
    assert position == pytest.approx(_POSITION, abs=1e-3)
    assert orientation == pytest.approx((2 ** -0.5, 0.0, 0.0, 2 ** -0.5), abs=1e-3)
    assert scale == pytest.approx((_SCALE,) * 3, abs=1e-2)


@pytest.mark.parametrize(
    "refused",
    [{"scale": [_SCALE]}, {"position": [0.7, 0.0]}, {"physics": "fluid"}],
    ids=["at-its-scale", "at-its-pose", "at-its-physics"],
)
def test_a_spawn_that_fails_leaves_no_object_and_its_name_free(launcher, stage, tmp_path, refused):
    asset = _asset(tmp_path)

    with pytest.raises((IndexError, TypeError, ValueError)):
        _spawn(launcher, asset, **refused)

    assert not stage.GetPrimAtPath(_OBJECT).IsValid()
    # PhysX has the prim's physics to forget, as with every removal.
    launcher._extension.remove_from_stage.assert_called_once()

    _spawn(launcher, asset)
    _assert_stands_as_asked(stage)
