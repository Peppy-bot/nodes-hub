"""Runtime scene edits on a fake USD stage: replacing the scene, clearing it,
removing objects, what each does to the cached physics views, and which
runtime commands may touch an object scene_manipulation spawned."""

import importlib.util
import logging
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from control_core_py.geometry import PoseTarget, quaternion_of_yaw

from _scene_actions import scene_actions_module

_ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
_RUNTIME_COMMAND = Path(__file__).resolve().parents[1] / "scripts" / "runtime_command.py"
_SCENE = "/World/RuntimeScene"
_OBJECTS = "/World/RuntimeObjects"
_FLOOR = "/World/ground"
_ASSET_ROOT = "https://assets.example/Isaac/6.2"
_PROPS = {
    "props/blocks/red_block": {
        "asset_id": "props/blocks/red_block", "display_name": "red block", "kind": "object",
        "path": "Isaac/Props/Blocks/red_block.usd", "category": "Blocks",
    },
}


class FakePrim:
    def __init__(self, path, valid=True):
        self.path = path
        self.valid = valid
        self.references = []
        self.translate = None
        self.orientation = None
        self.scale = None

    def IsValid(self):
        return self.valid

    def GetReferences(self):
        return SimpleNamespace(AddReference=self.references.append)


class FakeStage:
    """Prims by path; removal takes descendants with it, as USD does."""

    def __init__(self):
        self.prims = {}
        self.removed = []

    def GetPrimAtPath(self, path):
        return self.prims.get(str(path)) or FakePrim(str(path), valid=False)

    def DefinePrim(self, path, kind):
        assert kind == "Xform"
        prim = FakePrim(str(path))
        self.prims[str(path)] = prim
        return prim

    def RemovePrim(self, path):
        path = str(path)
        self.removed.append(path)
        for existing in list(self.prims):
            if existing == path or existing.startswith(path + "/"):
                del self.prims[existing]


def _stand(prim, position, orientation=None, scale=None):
    """World.place on the fake stage: the prim records where it was stood,
    the way it was turned, a unit quaternion (x, y, z, w), and its scale, or
    keeps its turn or its size when none is given."""
    prim.translate = tuple(position)
    if orientation is not None:
        prim.orientation = tuple(orientation)
    if scale is not None:
        prim.scale = tuple(scale)


class FakeXformOp:
    """Sets the prim attribute of its kind: translate or scale."""

    def __init__(self, prim, kind):
        self.prim = prim
        self.kind = kind

    def GetOpType(self):
        return self.kind

    def Set(self, value):
        setattr(self.prim, self.kind, value)


@pytest.fixture
def scene(monkeypatch):
    stage = FakeStage()

    omni = ModuleType("omni")
    omni.usd = ModuleType("omni.usd")
    omni.usd.get_context = lambda: SimpleNamespace(get_stage=lambda: stage)
    pxr = ModuleType("pxr")
    pxr.Gf = SimpleNamespace(Vec3d=lambda x, y, z: (x, y, z), Vec3f=lambda x, y, z: (x, y, z))
    pxr.Sdf = SimpleNamespace(Path=str)
    pxr.UsdGeom = SimpleNamespace(
        XformOp=SimpleNamespace(TypeTranslate="translate", TypeScale="scale"),
        Xformable=lambda prim: SimpleNamespace(
            GetOrderedXformOps=lambda: [],
            AddTranslateOp=lambda: FakeXformOp(prim, "translate"),
            AddScaleOp=lambda: FakeXformOp(prim, "scale"),
        ),
    )
    # Only imported: every object spawned here is spawned without physics.
    pxr.Usd = SimpleNamespace()
    pxr.UsdPhysics = SimpleNamespace()
    storage = ModuleType("isaacsim.storage.native")
    storage.get_assets_root_path = lambda: _ASSET_ROOT + "/"
    bridge_module = ModuleType("bridge_extension")
    bridge_module.IsaacBridgeExtension = Mock()
    for name, module in {
        "omni": omni, "omni.usd": omni.usd, "pxr": pxr,
        "isaacsim": ModuleType("isaacsim"), "isaacsim.storage": ModuleType("isaacsim.storage"),
        "isaacsim.storage.native": storage, "bridge_extension": bridge_module,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(_ENGINE_DIR))
    spec = importlib.util.spec_from_file_location("_launcher_scene_under_test", _ENGINE_DIR / "_launcher.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RuntimeCommanderServer", Mock())

    scene_actions = Mock()
    world = Mock()
    world.place.side_effect = _stand
    launcher = module.SimLauncher(
        Mock(), world, Mock(), Mock(), Mock(), Mock(), object(), scene_actions, frame_rate_hz=60,
        render_mode="RealTimePathTracing", anti_aliasing=3, boot=Mock(),
    )
    # Specced against the real bridge, so a call to a method the bridge
    # lacks raises.
    bridge = Mock(spec=["remove_from_stage", "step", "shutdown", "is_ready"])
    bridge.remove_from_stage.side_effect = lambda remove: remove()
    launcher._extension = bridge
    return SimpleNamespace(
        launcher=launcher, stage=stage, bridge=bridge, scene_actions=scene_actions, world=world,
    )


def test_a_removal_takes_the_views_again_and_runs_no_update(scene):
    scene.stage.DefinePrim(_FLOOR, "Xform")

    assert scene.launcher._remove_prim(scene.stage, _FLOOR)

    assert [name for name, _, _ in scene.bridge.mock_calls] == ["remove_from_stage"]
    assert scene.stage.removed == [_FLOOR]
    scene.launcher._sim_app.update.assert_not_called()


def _load(scene, path, scale=None):
    command = {"path": path}
    if scale is not None:
        command["scale"] = scale
    scene.launcher._runtime_load_isaac_scene(command)


def test_first_scene_load_references_the_asset_and_keeps_the_physics_views(scene):
    _load(scene, "Isaac/Environments/Simple_Warehouse/warehouse.usd", [2.0, 2.0, 2.0])

    prim = scene.stage.prims[_SCENE]
    assert prim.references == [f"{_ASSET_ROOT}/Isaac/Environments/Simple_Warehouse/warehouse.usd"]
    assert prim.scale == (2.0, 2.0, 2.0)
    assert scene.stage.removed == []
    scene.bridge.remove_from_stage.assert_not_called()


def test_loading_another_scene_replaces_the_current_one_and_invalidates_the_views(scene, caplog):
    caplog.set_level(logging.INFO)
    _load(scene, "Isaac/Environments/Simple_Warehouse/warehouse.usd")
    _load(scene, "Isaac/Environments/Simple_Warehouse/full_warehouse.usd")

    prim = scene.stage.prims[_SCENE]
    assert prim.references == [f"{_ASSET_ROOT}/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"]
    assert prim.scale == (1.0, 1.0, 1.0)
    assert scene.stage.removed == [_SCENE]
    scene.bridge.remove_from_stage.assert_called_once()
    assert f"Replacing runtime scene {_SCENE}" in caplog.text


def test_a_load_keeps_the_stages_floor_until_the_floor_is_judged(scene):
    _load(scene, "Isaac/Environments/Grid/default_environment.usd")

    scene.world.lay_floor_until_judged.assert_called_once_with(scene.stage)
    assert scene.stage.removed == []


def test_a_clear_lays_the_stages_floor_again_and_has_the_floor_judged(scene):
    _load(scene, "Isaac/Environments/Simple_Warehouse/warehouse.usd")
    scene.world.reset_mock()

    scene.launcher._runtime_clear_scene()

    scene.world.lay_floor_until_judged.assert_called_once_with(scene.stage)


def _judge(scene, monkeypatch, spots, heights):
    """One judgment of the floor, due, under `spots`, the scene's floor at
    `heights` there by a fake scene query."""
    scene.world.take_floor_judgment.return_value = True
    scene.world.floor_spots.return_value = spots
    found = dict(zip(spots, heights))
    monkeypatch.setattr(scene.launcher, "_floor_height", lambda x, y: found[(x, y)])
    scene.launcher._judge_floor()


def test_the_stages_floor_comes_up_once_the_scenes_holds_every_robot(scene, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    scene.stage.DefinePrim(_FLOOR, "Xform")

    _judge(scene, monkeypatch, [(0.0, 0.0), (2.0, -1.0)], [0.0, 0.0002])

    assert scene.stage.removed == [_FLOOR]
    scene.bridge.remove_from_stage.assert_called_once()
    assert "the stage's floor is taken up" in caplog.text


@pytest.mark.parametrize("height", [-0.007, -0.1407, 0.0153, None], ids=["7-mm-under", "0.14-m-under", "above", "none"])
def test_the_stages_floor_stays_while_the_scenes_misses_a_robot(scene, monkeypatch, height):
    scene.stage.DefinePrim(_FLOOR, "Xform")

    _judge(scene, monkeypatch, [(0.0, 0.0), (2.0, 0.0)], [0.0, height])

    assert scene.stage.removed == []
    scene.world.lay_floor.assert_not_called()


def test_a_later_robot_over_no_floor_lays_the_stages_floor(scene, monkeypatch):
    scene.stage.DefinePrim(_FLOOR, "Xform")
    _judge(scene, monkeypatch, [(0.0, 0.0)], [0.0])
    assert scene.stage.removed == [_FLOOR]

    _judge(scene, monkeypatch, [(0.0, 0.0), (2.0, 0.0)], [0.0, None])

    scene.world.lay_floor.assert_called_once_with(scene.stage)


def test_no_judgment_is_made_until_an_edit_asks_for_one(scene, monkeypatch):
    scene.world.take_floor_judgment.return_value = False
    monkeypatch.setattr(scene.launcher, "_floor_height", Mock(side_effect=AssertionError("no query")))
    scene.stage.DefinePrim(_FLOOR, "Xform")

    scene.launcher._judge_floor()

    assert _FLOOR in scene.stage.prims


def test_scene_scale_needs_three_values(scene):
    with pytest.raises(ValueError, match="exactly 3 values"):
        _load(scene, "Isaac/Environments/Grid/default_environment.usd", [1.0, 1.0])
    assert _SCENE not in scene.stage.prims


def test_clear_scene_invalidates_the_views_only_when_a_scene_was_loaded(scene, caplog):
    caplog.set_level(logging.INFO)
    scene.launcher._runtime_clear_scene()
    scene.bridge.remove_from_stage.assert_not_called()
    assert "No runtime scene to remove" in caplog.text

    _load(scene, "Isaac/Environments/Office/office.usd")
    scene.launcher._runtime_clear_scene()
    assert _SCENE not in scene.stage.prims
    scene.bridge.remove_from_stage.assert_called_once()
    assert f"Removed runtime scene {_SCENE}" in caplog.text


def test_removing_a_runtime_object_invalidates_the_views_but_a_missing_one_does_not(scene, caplog):
    caplog.set_level(logging.INFO)
    scene.launcher._runtime_remove({"name": "obj_missing"})
    scene.bridge.remove_from_stage.assert_not_called()
    assert "Runtime object 'obj_missing' does not exist" in caplog.text

    scene.stage.DefinePrim("/World/RuntimeObjects/obj_1", "Xform")
    scene.launcher._runtime_remove({"name": "obj_1"})
    assert "/World/RuntimeObjects/obj_1" not in scene.stage.prims
    scene.bridge.remove_from_stage.assert_called_once()
    assert "Removed runtime object 'obj_1'" in caplog.text


def test_removals_before_the_bridge_exists_drop_the_scene_alone(scene):
    scene.launcher._extension = None
    _load(scene, "Isaac/Environments/Office/office.usd")
    scene.launcher._runtime_clear_scene()
    assert scene.stage.removed == [_SCENE]


def test_every_removal_drops_the_rigid_body_view_the_object_state_reads(scene):
    scene.stage.DefinePrim("/World/RuntimeObjects/obj_1", "Xform")
    scene.launcher._runtime_remove({"name": "obj_1"})
    scene.launcher._runtime_remove({"name": "obj_missing"})
    # The bridge drops it (IsaacBridgeExtension.remove_from_stage).
    assert scene.bridge.remove_from_stage.call_count == 1
    scene.scene_actions.invalidate_physics_views.assert_not_called()

    scene.launcher._extension = None
    _load(scene, "Isaac/Environments/Office/office.usd")
    scene.launcher._runtime_clear_scene()
    assert scene.scene_actions.invalidate_physics_views.call_count == 1


class StageReader:
    """The object reader on the fake stage: each spawned object as the prim
    at its path has it, or a failure naming the prim a capture cannot find,
    as the real reader fails."""

    def __init__(self, stage):
        self._stage = stage

    def invalidate(self):
        pass

    def read(self, spawned):
        records = []
        for obj in spawned:
            path = f"{_OBJECTS}/{obj['object_id']}"
            prim = self._stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"no prim at {path}")
            records.append((obj["object_id"], list(prim.references), prim.translate))
        return records


@pytest.fixture
def scene_manipulation(scene, monkeypatch):
    """The real scene_manipulation provider as the launcher's, reading the fake stage."""
    module = scene_actions_module(monkeypatch, "_scene_manipulation_under_test")

    world = Mock(spec=["robots", "listing"])
    world.robots.return_value = []
    world.listing.return_value = (10.0, [])
    robots = Mock(spec=["standing"])
    robots.standing.return_value = {}
    stamps = SimpleNamespace(
        capture_timestamp_s=lambda: 10.0,
        placement_timestamp_s=lambda recorded_s: 10.0 if recorded_s is None else recorded_s,
    )
    io = module.SceneActionIO(object(), Mock(), stamps, world, robots)
    io._object_reader = StageReader(scene.stage)
    io.set_assets(_PROPS)
    scene.launcher._scene_actions = io
    return io


def _target(position, orientation=None):
    """A goal's target in world at the latest time, as the generated code
    hands it over: no timestamp, and its orientation None for none."""
    return SimpleNamespace(
        frame="world",
        timestamp=None,
        position=list(position),
        orientation=None if orientation is None else list(orientation),
    )


# A half turn about +z, as a unit quaternion [x, y, z, w].
_HALF_TURN = (0.0, 0.0, 1.0, 0.0)


def _spawn(scene, scene_manipulation, orientation=None, scale=1.0):
    result = scene_manipulation._execute(scene.launcher, "spawn_object", {
        "asset_id": "props/blocks/red_block", "target": _target([0.5, 0.0, 0.8], orientation), "scale": scale,
        "physics": "none", "mass": None,
    })
    return result["object_id"]


def _captured(scene_manipulation):
    snapshot = scene_manipulation.capture_object_states()
    assert snapshot is not None, scene_manipulation._unavailable
    return list(snapshot.objects)


@pytest.mark.parametrize("command", [
    {"command": "remove"},
    {"command": "spawn_usd", "path": "/elsewhere/prop.usd", "position": [1.0, 0.0, 0.8]},
    {"command": "spawn_isaac_asset", "path": "Isaac/Props/Blocks/blue_block.usd", "position": [1.0, 0.0, 0.8]},
], ids=["remove", "spawn_usd", "spawn_isaac_asset"])
def test_the_runtime_commander_refuses_to_remove_or_replace_a_scene_manipulation_object(scene, scene_manipulation, command):
    object_id = _spawn(scene, scene_manipulation)
    spawned = [(object_id, [f"{_ASSET_ROOT}/Isaac/Props/Blocks/red_block.usd"], (0.5, 0.0, 0.8))]
    assert _captured(scene_manipulation) == spawned

    with pytest.raises(ValueError, match=f"'{object_id}' is a scene_manipulation object; edit it through scene_manipulation"):
        scene.launcher.execute_runtime_command({**command, "name": object_id})

    # Nothing left the stage or the registry, so the capture still lists it.
    assert scene.stage.removed == []
    scene.bridge.remove_from_stage.assert_not_called()
    assert scene_manipulation.owns(object_id)
    assert _captured(scene_manipulation) == spawned


def test_the_runtime_commander_still_moves_a_scene_manipulation_object(scene, scene_manipulation):
    object_id = _spawn(scene, scene_manipulation)

    scene.launcher.execute_runtime_command({"command": "move_object", "name": object_id, "position": [0.2, 0.3, 0.9]})

    assert [(record[0], record[2]) for record in _captured(scene_manipulation)] == [(object_id, (0.2, 0.3, 0.9))]


def test_the_runtime_commander_still_spawns_and_removes_other_names(scene, scene_manipulation, tmp_path):
    object_id = _spawn(scene, scene_manipulation)
    usd = tmp_path / "prop.usd"
    usd.write_text("#usda 1.0\n")

    scene.launcher.execute_runtime_command({
        "command": "spawn_usd", "name": "MyObject", "path": str(usd), "position": [1.0, 0.0, 0.8],
    })
    prim = scene.stage.prims[f"{_OBJECTS}/MyObject"]
    assert (prim.references, prim.translate) == ([str(usd.resolve())], (1.0, 0.0, 0.8))

    scene.launcher.execute_runtime_command({"command": "remove", "name": "MyObject"})
    assert f"{_OBJECTS}/MyObject" not in scene.stage.prims
    # The commander's own objects never enter the object state.
    assert [record[0] for record in _captured(scene_manipulation)] == [object_id]


def test_a_spawned_object_stands_where_it_was_asked_turned_to_its_orientation_at_its_scale(
    scene, scene_manipulation
):
    object_id = _spawn(scene, scene_manipulation, orientation=_HALF_TURN, scale=2.0)

    prim = scene.stage.prims[f"{_OBJECTS}/{object_id}"]
    assert (prim.translate, prim.orientation, prim.scale) == ((0.5, 0.0, 0.8), _HALF_TURN, (2.0, 2.0, 2.0))
    # The world stands it, as it stands a robot.
    scene.world.place.assert_called_once_with(prim, [0.5, 0.0, 0.8], _HALF_TURN, [2.0, 2.0, 2.0])


def test_a_spawned_object_whose_target_gives_no_orientation_stands_as_authored(scene, scene_manipulation):
    object_id = _spawn(scene, scene_manipulation)

    prim = scene.stage.prims[f"{_OBJECTS}/{object_id}"]
    scene.world.place.assert_called_once_with(prim, [0.5, 0.0, 0.8], None, [1.0, 1.0, 1.0])


def test_a_move_with_an_orientation_stands_the_object_anew_and_one_without_keeps_it(scene, scene_manipulation):
    object_id = _spawn(scene, scene_manipulation, orientation=_HALF_TURN)
    prim = scene.stage.prims[f"{_OBJECTS}/{object_id}"]
    scene.world.place.reset_mock()

    quarter_turn = (0.0, 0.0, 2 ** -0.5, 2 ** -0.5)
    result = scene_manipulation._execute(scene.launcher, "move_object", {
        "object_id": object_id, "target": _target([1.0, 0.0, 0.8], quarter_turn),
    })
    assert result == {}
    ((_, position, orientation), _) = scene.world.place.call_args
    assert (position, orientation) == ([1.0, 0.0, 0.8], pytest.approx(quarter_turn))
    assert (prim.translate, prim.orientation) == ((1.0, 0.0, 0.8), orientation)

    scene.world.place.reset_mock()
    result = scene_manipulation._execute(scene.launcher, "move_object", {
        "object_id": object_id, "target": _target([2.0, 0.0, 0.8]),
    })
    assert result == {}
    scene.world.place.assert_called_once_with(prim, [2.0, 0.0, 0.8], None)
    assert (prim.translate, prim.orientation) == ((2.0, 0.0, 0.8), orientation)


def test_a_runtime_spawn_naming_no_yaw_stands_as_authored(scene, scene_manipulation, tmp_path):
    # scene_manipulation owns neither name, so the commander spawns both.
    usd = tmp_path / "prop.usd"
    usd.write_text("#usda 1.0\n")

    scene.launcher.execute_runtime_command({
        "command": "spawn_usd", "name": "Authored", "path": str(usd), "position": [1.0, 0.0, 0.8],
    })
    scene.launcher.execute_runtime_command({
        "command": "spawn_usd", "name": "Turned", "path": str(usd), "position": [1.0, 1.0, 0.8], "yaw": -0.75,
    })

    assert scene.stage.prims[f"{_OBJECTS}/Authored"].orientation is None
    assert scene.stage.prims[f"{_OBJECTS}/Turned"].orientation == quaternion_of_yaw(-0.75)


def test_a_runtime_robot_move_hands_the_world_the_position_turned_by_the_yaw(scene):
    scene.launcher.execute_runtime_command({
        "command": "move_robot_root", "robot": "alpha", "position": [1.5, 0.0, 0.0], "yaw": 0.5,
    })

    scene.world.move.assert_called_once_with("alpha", PoseTarget.parse([1.5, 0.0, 0.0], quaternion_of_yaw(0.5)))


def test_a_runtime_robot_move_naming_no_yaw_is_refused(scene):
    with pytest.raises(KeyError, match="yaw"):
        scene.launcher.execute_runtime_command({
            "command": "move_robot_root", "robot": "alpha", "position": [1.5, 0.0, 0.0],
        })

    scene.world.move.assert_not_called()


def test_scene_manipulation_still_removes_its_own_objects(scene, scene_manipulation):
    object_id = _spawn(scene, scene_manipulation)

    result = scene_manipulation._execute(scene.launcher, "remove_object", {"object_id": object_id})

    assert result == {}
    assert scene.stage.removed == [f"{_OBJECTS}/{object_id}"]
    assert not scene_manipulation.owns(object_id)
    assert _captured(scene_manipulation) == []


def _runtime_command_script():
    spec = importlib.util.spec_from_file_location("_runtime_command_under_test", _RUNTIME_COMMAND)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_runtime_command_script_subcommand_runs_its_runtime_handler(scene, monkeypatch, capsys, tmp_path):
    scene_usd = tmp_path / "scene.usd"
    prop_usd = tmp_path / "prop.usd"
    for usd in (scene_usd, prop_usd):
        usd.write_text("#usda 1.0\n")
    # One invocation of each subcommand, in an order each handler can act on.
    invocations = {
        "robot": ["robot", "alpha", "1.5", "0.0", "0.0", "1.57"],
        "scene-usd": ["scene-usd", str(scene_usd)],
        "scene-isaac": ["scene-isaac", "Isaac/Environments/Office/office.usd"],
        "clear-scene": ["clear-scene"],
        "spawn": ["spawn", "MyObject", str(prop_usd), "1.0", "0.0", "0.8"],
        "spawn-isaac": ["spawn-isaac", "MyBlock", "Isaac/Props/Blocks/blue_block.usd", "1.0", "0.5", "0.8"],
        "move": ["move", "MyObject", "1.2", "0.2", "0.8"],
        "remove": ["remove", "MyObject"],
    }
    script = _runtime_command_script()
    monkeypatch.setattr(sys, "argv", ["runtime_command.py", "--help"])
    with pytest.raises(SystemExit):
        script.main()
    offered = re.search(r"\{([^}]*)\}", capsys.readouterr().out).group(1).split(",")
    assert sorted(offered) == sorted(invocations)

    sent = []
    monkeypatch.setattr(script, "send_command", sent.append)
    scene.scene_actions.owns.return_value = False
    for argv in invocations.values():
        monkeypatch.setattr(sys, "argv", ["runtime_command.py", *argv])
        script.main()
        scene.launcher.execute_runtime_command(sent[-1])

    scene.world.move.assert_called_once_with("alpha", PoseTarget.parse([1.5, 0.0, 0.0], quaternion_of_yaw(1.57)))
    assert scene.stage.removed == [_SCENE, _SCENE, f"{_OBJECTS}/MyObject"]
    assert [(call.args[0].path, call.args[1]) for call in scene.world.place.call_args_list] == [
        (f"{_OBJECTS}/MyObject", [1.0, 0.0, 0.8]),
        (f"{_OBJECTS}/MyBlock", [1.0, 0.5, 0.8]),
        (f"{_OBJECTS}/MyObject", [1.2, 0.2, 0.8]),
    ]
    assert scene.stage.prims[f"{_OBJECTS}/MyBlock"].references == [
        f"{_ASSET_ROOT}/Isaac/Props/Blocks/blue_block.usd"
    ]
