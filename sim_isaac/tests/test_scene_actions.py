"""The scene_manipulation and object_state provider: what get_assets_list and
get_asset answer before and after discovery, the kind template among them,
what load_scene and clear_scene do to spawned objects, what get_object_states
answers: an error reply until a capture, then the latest capture in world
under its own stamp, every completed edit included, what get_object answers
for one object of that capture, what get_robots_list answers, how a goal's
target, force and timestamp reach the stage, what a load_scene or
spawn_object goal reports on its feedback, and the failure kind of each goal
refused when it arrives, a goal in a frame other than world, each
load_template goal and each resize_object goal among them, of each goal whose
command fails, and of each error reply."""

import asyncio
import contextlib
import json
import logging
import math
import threading
from concurrent.futures import Future
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import pyjson5
import pytest
from control_core_py.geometry import IDENTITY, Point, Pose, PoseTarget, UnitQuaternion
from sim_robot_core.object_state import ObjectRecord
from sim_robot_core.world import UnknownFrame, base_target, in_world

from _scene_actions import scene_actions_module
from _world import known, refusal_of, world_module
from runtime_fakes import CANCEL_REASONS


def _request(**fields):
    """A service request as the generated code hands it over: its fields
    under `data`, an absent optional field None."""
    return SimpleNamespace(data=SimpleNamespace(**fields))


def _refused(provider, call, kind):
    """The message of the SceneFailure of `kind` that `call` raises."""
    with pytest.raises(provider.module.SceneFailure) as refused:
        call()
    assert refused.value.kind == kind, refused.value.message
    return refused.value.message


def _assets_request(kind=None, category=None, query=None, work_surface_kind=None):
    return _request(kind=kind, category=category, query=query, work_surface_kind=work_surface_kind)


def _objects_request(source=None, category=None):
    return _request(source=source, category=category)


def _object_request(object_id):
    return _request(object_id=object_id)


def _target(position, orientation=None, frame="world", timestamp=None):
    """A goal's target as the generated code hands it over: a pose in
    `frame`, world for None, at `timestamp`, the latest time for None, its
    orientation None for none."""
    return SimpleNamespace(
        frame=frame,
        timestamp=timestamp,
        position=list(position),
        orientation=None if orientation is None else list(orientation),
    )


# A quarter turn about +z, as a unit quaternion [x, y, z, w].
_QUARTER_TURN = [0.0, 0.0, 2 ** -0.5, 2 ** -0.5]


class _World:
    """The stage's robots, as SceneActionIO reads them, and each move it
    hands the stage, as the robot's name and its target."""

    def __init__(self, robots):
        self._robots = list(robots)
        self.moved = []

    def robots(self):
        return list(self._robots)

    def listing(self):
        return None, list(self._robots)

    def move(self, name, target):
        self.moved.append((name, target))


class _Registry:
    """The robots the engine has stood, by name, as SceneActionIO reads
    them."""

    def __init__(self, *names):
        self._names = names

    def standing(self):
        return {name: SimpleNamespace(name=name) for name in self._names}


def _world(*robots):
    """The stage's robots, as world.py holds them, each given as (instance,
    model, position, orientation), the pose of its base in world, at rest, or
    with its linear and angular velocities after them."""
    at_rest = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    robot = world_module().Robot
    return _World(
        robot(
            instance=instance,
            known=known(model),
            placement=Pose.parse(position, orientation),
            linear_velocity=(moving or [at_rest])[0][0],
            angular_velocity=(moving or [at_rest])[0][1],
        )
        for instance, model, position, orientation, *moving in robots
    )


class FakeStamps:
    """SimTopicIO's stamps: a capture's, None while the engine cannot stamp
    yet, and the world's records': the step that recorded them, or a
    capture's before the first such step."""

    def __init__(self):
        self.now_s = 10.0

    def capture_timestamp_s(self):
        return self.now_s

    def placement_timestamp_s(self, recorded_s):
        return self.capture_timestamp_s() if recorded_s is None else recorded_s


class FakeReader:
    """The engine side of a capture: each spawned object where the fake stage
    has it, at rest, or a failure when the stage has lost it."""

    def __init__(self, stage, record):
        self._stage = stage
        self._record = record
        self.failure = None
        self.reads = 0

    def read(self, spawned):
        self.reads += 1
        if self.failure is not None:
            raise RuntimeError(self.failure)
        return [
            self._record(
                object_id=obj["object_id"], name=obj["name"], asset_id=obj["asset_id"], physics=obj["physics"],
                mass=obj["mass"], scale=obj["scale"], position=tuple(self._stage[obj["object_id"]]),
                orientation=(0.0, 0.0, 0.0, 1.0), linear_velocity=(0.0, 0.0, 0.0), angular_velocity=(0.0, 0.0, 0.0),
            )
            for obj in spawned
        ]


@pytest.fixture
def provider(monkeypatch):
    module = scene_actions_module(monkeypatch, "_scene_actions_under_test")

    stamps = FakeStamps()
    world = _world(("alpha", "openarm_v2", (0.0, 0.0, 0.0), IDENTITY))
    io = module.SceneActionIO(object(), Mock(), stamps, world, _Registry("alpha"))
    # The stage by object_id: where the launcher put each object.
    stage = {}
    reader = FakeReader(stage, ObjectRecord)
    io._object_reader = reader
    launcher = Mock()
    launcher._runtime_spawn_isaac_asset.side_effect = lambda command: stage.__setitem__(command["name"], command["position"])
    launcher._runtime_move_object.side_effect = lambda command: stage.__setitem__(command["name"], command["position"])
    launcher._runtime_remove.side_effect = lambda command: stage.pop(command["name"], None)
    return SimpleNamespace(
        module=module, io=io, launcher=launcher, stamps=stamps, reader=reader,
        stage=stage, world=world,
    )


_CATALOGUE = {
    "scene/full_warehouse": {
        "asset_id": "scene/full_warehouse", "display_name": "Full Warehouse", "kind": "scene",
        "path": "Isaac/Environments/Simple_Warehouse/full_warehouse.usd", "category": "Scenes",
    },
    "props/blocks/red_block": {
        "asset_id": "props/blocks/red_block", "display_name": "red block", "kind": "object",
        "path": "Isaac/Props/Blocks/red_block.usd", "category": "Blocks",
    },
    "props/blocks/blue_block": {
        "asset_id": "props/blocks/blue_block", "display_name": "blue block", "kind": "object",
        "path": "Isaac/Props/Blocks/blue_block.usd", "category": "Blocks",
    },
}


def test_assets_are_refused_with_a_reason_until_discovery_hands_them_over(provider):
    assets = _refused(provider, lambda: provider.io._handle_get_assets(_assets_request()), "precondition_failed")
    assert "still discovering its asset catalogue" in assets
    categories = _refused(provider, lambda: provider.io._handle_get_asset_categories(None), "precondition_failed")
    assert "still discovering its asset catalogue" in categories

    provider.io.set_assets({})
    response = provider.io._handle_get_assets(_assets_request())
    assert json.loads(response.assets_json) == []

    provider.io.set_assets(_CATALOGUE)
    response = provider.io._handle_get_assets(_assets_request())
    assert [a["asset_id"] for a in json.loads(response.assets_json)] == [
        "props/blocks/blue_block", "props/blocks/red_block", "scene/full_warehouse",
    ]
    assert all("path" not in a for a in json.loads(response.assets_json))
    assert all(a["description"] == "" for a in json.loads(response.assets_json))


def _listed(provider, **filters):
    response = provider.io._handle_get_assets(_assets_request(**filters))
    return [a["asset_id"] for a in json.loads(response.assets_json)]


def test_the_catalogue_is_narrowed_by_each_filter_and_a_bad_kind_is_refused(provider):
    provider.io.set_assets(_CATALOGUE)

    assert _listed(provider, kind="scene") == ["scene/full_warehouse"]
    assert _listed(provider, category="Blocks") == ["props/blocks/blue_block", "props/blocks/red_block"]
    # The text is looked for whatever the case, in the id and the name.
    assert _listed(provider, query="RED") == ["props/blocks/red_block"]
    assert _listed(provider, query="Full Ware") == ["scene/full_warehouse"]
    assert _listed(provider, kind="object", category="Blocks", query="blue") == ["props/blocks/blue_block"]
    assert _listed(provider, query="no such asset") == []
    assert _listed(provider, kind="scene", category="Blocks") == []

    refused = _refused(provider, lambda: provider.io._handle_get_assets(_assets_request(kind="robot")), "rejected")
    assert refused == "kind must be scene, object or template"


def test_a_kind_of_work_surface_lists_nothing_as_isaac_keeps_no_work_surface(provider):
    """A request that leaves work_surface_kind out lists the catalogue, and
    one that names a kind of work surface, known or not, lists nothing,
    whatever the other filters."""
    provider.io.set_assets(_CATALOGUE)

    assert _listed(provider) == _listed(provider, work_surface_kind=None) != []
    for work_surface_kind in ["table", "shelf", "no_such_kind"]:
        assert _listed(provider, work_surface_kind=work_surface_kind) == []
        assert _listed(provider, kind="object", work_surface_kind=work_surface_kind) == []


@pytest.mark.parametrize("field", ["kind", "category", "query", "work_surface_kind"])
def test_a_catalogue_filter_sent_empty_is_refused_naming_it(provider, field):
    """A filter left out narrows nothing; one sent empty is refused, saying
    to leave it out."""
    provider.io.set_assets(_CATALOGUE)

    refused = _refused(provider, lambda: provider.io._handle_get_assets(_assets_request(**{field: ""})), "rejected")

    assert refused == f"{field} is empty: leave it out for no filter"


def _asset_request(asset_id):
    return _request(asset_id=asset_id)


def test_the_full_entry_of_an_asset_is_its_listed_entry_and_an_unknown_one_is_refused(provider):
    refused = _refused(
        provider, lambda: provider.io._handle_get_asset(_asset_request("props/blocks/red_block")), "precondition_failed",
    )
    assert "still discovering its asset catalogue" in refused

    provider.io.set_assets(_CATALOGUE)
    listed = json.loads(provider.io._handle_get_assets(_assets_request()).assets_json)
    for entry in listed:
        response = provider.io._handle_get_asset(_asset_request(entry["asset_id"]))
        assert json.loads(response.asset_json) == entry

    for unknown in ("props/blocks/green_block", ""):
        request = _asset_request(unknown)
        refused = _refused(provider, lambda request=request: provider.io._handle_get_asset(request), "rejected")
        assert refused == f"Unknown asset_id: {unknown}"


def test_an_asset_is_listed_given_and_loaded_by_its_key_in_the_catalogue(provider):
    """The asset id of an asset is its key in the discovered catalogue, whatever id its own entry holds or lacks: the
    listing, get_asset and load_scene name each asset by that key, and get_asset refuses any other id."""

    catalogue = {
        "scene/office": {
            "display_name": "Office", "kind": "scene", "path": "Isaac/Environments/Office/office.usd",
            "category": "Scenes",
        },
        "props/blocks/red_block": {
            "asset_id": "props/blocks/crimson_block", "display_name": "red block", "kind": "object",
            "path": "Isaac/Props/Blocks/red_block.usd", "category": "Blocks",
        },
    }
    provider.io.set_assets(catalogue)

    listed = json.loads(provider.io._handle_get_assets(_assets_request()).assets_json)
    assert sorted(entry["asset_id"] for entry in listed) == sorted(catalogue)
    for asset_id in catalogue:
        given = json.loads(provider.io._handle_get_asset(_asset_request(asset_id)).asset_json)
        assert given["asset_id"] == asset_id

    for stray in ("", "props/blocks/crimson_block"):
        request = _asset_request(stray)
        refused = _refused(provider, lambda request=request: provider.io._handle_get_asset(request), "rejected")
        assert refused == f"Unknown asset_id: {stray}"

    provider.io._execute(provider.launcher, "load_scene", {"asset_id": "scene/office", "scale": 1.0})
    assert provider.io._handle_get_scene(None).asset_id == "scene/office"


def test_the_categories_count_the_catalogue_in_listing_order(provider):
    provider.io.set_assets(_CATALOGUE)

    response = provider.io._handle_get_asset_categories(None)

    assert [(c.kind, c.category, c.count) for c in response.categories] == [
        ("object", "Blocks", 2), ("scene", "Scenes", 1),
    ]


def test_the_kind_template_is_taken_and_lists_nothing_as_isaac_holds_no_template(provider):
    """get_assets_list takes the kind template and lists nothing for it, with any other filter too; no category is of
    that kind, and get_asset refuses a template id as it refuses any id that names no asset."""
    provider.io.set_assets(_CATALOGUE)

    assert _listed(provider, kind="template") == []
    assert _listed(provider, kind="template", category="Blocks", query="block") == []

    categories = provider.io._handle_get_asset_categories(None).categories
    assert {category.kind for category in categories} == {"scene", "object"}

    request = _asset_request("template/kitchen")
    refused = _refused(provider, lambda: provider.io._handle_get_asset(request), "rejected")
    assert refused == "Unknown asset_id: template/kitchen"


def test_the_inventory_lists_every_spawned_object_with_its_category_and_pose(provider):
    provider.io.set_assets(_CATALOGUE)
    red, blue = _spawn(provider), _spawn(provider, "props/blocks/blue_block")
    provider.stage[blue] = [1.0, 2.0, 3.0]
    provider.io.capture_object_states()

    response = provider.io._handle_get_objects_list(_objects_request())

    assert (response.frame, response.timestamp) == ("world", 10.0)
    assert [vars(item) for item in response.objects] == [
        {
            "object_id": red, "name": "red_block", "asset_id": "props/blocks/red_block", "category": "Blocks",
            "source": "spawned",
            "physics": "dynamic", "mass": 0.1, "scale": 1.0, "position": [0.5, 0.0, 0.8],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        },
        {
            "object_id": blue, "name": "blue_block", "asset_id": "props/blocks/blue_block", "category": "Blocks",
            "source": "spawned",
            "physics": "dynamic", "mass": 0.1, "scale": 1.0, "position": [1.0, 2.0, 3.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
        },
    ]
    # Every object of this stage was spawned: the scene places none, and the
    # stage places no riser.
    spawned = provider.io._handle_get_objects_list(_objects_request(source="spawned"))
    assert [item.object_id for item in spawned.objects] == [red, blue]
    scene = provider.io._handle_get_objects_list(_objects_request(source="scene"))
    assert scene.objects == []
    risers = provider.io._handle_get_objects_list(_objects_request(source="riser"))
    assert risers.objects == []
    blocks = provider.io._handle_get_objects_list(_objects_request(category="Blocks"))
    assert len(blocks.objects) == 2
    none = provider.io._handle_get_objects_list(_objects_request(category="Furniture"))
    assert none.objects == []

    refused = _refused(
        provider, lambda: provider.io._handle_get_objects_list(_objects_request(source="placed")), "rejected"
    )
    assert refused == "source must be spawned, scene or riser"


@pytest.mark.parametrize("field", ["source", "category"])
def test_an_inventory_filter_sent_empty_is_refused_naming_it(provider, field):
    """A filter left out narrows nothing; one sent empty is refused, saying
    to leave it out."""
    provider.io.set_assets(_CATALOGUE)
    _spawn(provider)
    provider.io.capture_object_states()

    refused = _refused(
        provider, lambda: provider.io._handle_get_objects_list(_objects_request(**{field: ""})), "rejected"
    )

    assert refused == f"{field} is empty: leave it out for no filter"


def test_the_inventory_is_unavailable_with_the_captures_reason_until_a_capture(provider):
    unavailable = _refused(
        provider, lambda: provider.io._handle_get_objects_list(_objects_request()), "precondition_failed"
    )

    assert "has not captured its object state yet" in unavailable


# What a get_object answer holds besides its pose: this stage keeps no
# landmark and simulates no state of an object.
_NO_LANDMARK_AND_NO_STATE = {
    "landmarks": [], "bounds": None, "breakage": None, "contents": None, "membranes": None, "absorbed": None,
    "crush": None, "heat": None, "heaters": None,
}


def _assert_no_object(provider, object_id, kind, reason):
    """A get_object error reply: its kind and its reason."""
    assert _refused(provider, lambda: provider.io._handle_get_object(_object_request(object_id)), kind) == reason


def test_the_inventory_and_one_object_give_the_asked_name_as_the_capture_holds_it(provider):
    """Both give the name the spawn asked for, whatever its feeder, read
    from the capture that gives the pose: an object removed after that
    capture answers under its name until the next one."""
    provider.io.set_assets(_CATALOGUE)
    crate = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate", feeder="hopper_1"))
    object_id = crate["object_id"]
    provider.io.capture_object_states()
    provider.io._execute(provider.launcher, "remove_object", {"object_id": object_id})

    listed = provider.io._handle_get_objects_list(_objects_request()).objects
    one = provider.io._handle_get_object(_object_request(object_id))

    assert [(item.object_id, item.name) for item in listed] == [(object_id, "crate")]
    assert (one.object_id, one.name) == (object_id, "crate")


def test_one_object_answers_its_pose_and_scale_with_no_landmark_and_no_state(provider):
    provider.io.set_assets(_CATALOGUE)
    _spawn(provider)
    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(
        asset_id="props/blocks/blue_block", scale=1.5, **_STATIC,
    ))
    blue = result["object_id"]
    provider.stage[blue] = [1.0, 2.0, 3.0]
    provider.io.capture_object_states()

    response = provider.io._handle_get_object(_object_request(blue))

    assert vars(response) == {
        "frame": "world", "timestamp": 10.0, "object_id": blue, "name": "blue_block",
        "asset_id": "props/blocks/blue_block",
        "position": [1.0, 2.0, 3.0], "orientation": [0.0, 0.0, 0.0, 1.0], "scale": 1.5,
        **_NO_LANDMARK_AND_NO_STATE,
    }
    # The pose is the one get_objects_list lists from the same capture.
    (listed,) = [item for item in provider.io._handle_get_objects_list(_objects_request()).objects
                 if item.object_id == blue]
    assert (listed.position, listed.orientation, listed.scale) == (
        response.position, response.orientation, response.scale,
    )


def test_one_object_is_refused_when_its_id_names_no_spawned_object(provider):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.io.capture_object_states()

    _assert_no_object(provider, "obj_missing", "rejected", "Unknown object_id: obj_missing")
    _assert_no_object(provider, "", "rejected", "Unknown object_id: ")

    # A removed object is gone from the capture that follows its removal.
    provider.io._execute(provider.launcher, "remove_object", {"object_id": object_id})
    provider.io.capture_object_states()
    _assert_no_object(provider, object_id, "rejected", f"Unknown object_id: {object_id}")


def test_one_object_is_unavailable_with_the_captures_reason_until_a_capture(provider):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)

    _assert_no_object(provider, object_id, "precondition_failed", provider.module._NOT_CAPTURED)
    assert "has not captured its object state yet" in provider.module._NOT_CAPTURED


def test_the_loaded_scene_is_named_after_a_load_and_empty_after_a_clear(provider):
    provider.io.set_assets(_CATALOGUE)
    opening = provider.io._handle_get_scene(None)
    assert vars(opening) == {"asset_id": "", "scale": 1.0}

    provider.io._execute(provider.launcher, "load_scene", {"asset_id": "scene/full_warehouse", "scale": 2.0})
    loaded = provider.io._handle_get_scene(None)
    assert vars(loaded) == {"asset_id": "scene/full_warehouse", "scale": 2.0}

    provider.io._execute(provider.launcher, "clear_scene", {})
    cleared = provider.io._handle_get_scene(None)
    assert (cleared.asset_id, cleared.scale) == ("", 1.0)


def _spawn_request(**fields):
    """A spawn goal's payload, a dynamic red block at one place in world
    turned as authored, with `fields` over it."""
    return {
        "asset_id": "props/blocks/red_block", "target": _target([0.5, 0.0, 0.8]), "scale": 1.0,
        "physics": "dynamic", "mass": 0.1, **fields,
    }


# The fields of a static spawn, which reads no mass.
_STATIC = {"physics": "static", "mass": None}


def _spawn(provider, asset_id="props/blocks/red_block"):
    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(asset_id=asset_id))
    assert list(result) == ["object_id", "name"]
    return result["object_id"]


def _spawned_ids(provider):
    return [record.object_id for record in provider.io.capture_object_states().objects]


def test_load_scene_removes_spawned_objects_then_replaces_the_scene(provider):
    provider.io.set_assets(_CATALOGUE)
    first, second = _spawn(provider), _spawn(provider)
    provider.launcher.reset_mock()

    result = provider.io._execute(provider.launcher, "load_scene", {"asset_id": "scene/full_warehouse", "scale": 2.0})

    assert result == {}
    assert provider.launcher.mock_calls == [
        call._runtime_remove({"name": first}),
        call._runtime_remove({"name": second}),
        call._runtime_load_isaac_scene({
            "path": "Isaac/Environments/Simple_Warehouse/full_warehouse.usd", "scale": [2.0, 2.0, 2.0],
        }),
    ]
    assert _spawned_ids(provider) == []


def test_clear_scene_removes_spawned_objects_then_the_scene(provider):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()

    result = provider.io._execute(provider.launcher, "clear_scene", {})

    assert result == {}
    assert provider.launcher.mock_calls == [
        call._runtime_remove({"name": object_id}),
        call._runtime_clear_scene(),
    ]
    assert _spawned_ids(provider) == []


@pytest.mark.parametrize(("asset_id", "message"), [
    ("scene/missing", "Unknown asset_id: scene/missing"),
    ("props/blocks/red_block", "Asset is not a scene: props/blocks/red_block"),
])
def test_load_scene_rejects_unknown_or_non_scene_assets_before_touching_the_stage(provider, asset_id, message):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()

    refused = _refused(
        provider,
        lambda: provider.io._execute(provider.launcher, "load_scene", {"asset_id": asset_id, "scale": 1.0}),
        "rejected",
    )
    assert refused == message
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == [object_id]


def test_the_listing_names_every_robot_the_stage_stands_in_world_as_of_now(provider):
    provider.stamps.now_s = 12.5

    response = provider.io._handle_get_robots(None)

    assert (response.frame, response.timestamp) == ("world", 12.5)
    (listed,) = response.robots
    assert vars(listed) == {
        "robot": "alpha", "model": "openarm_v2", "position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0],
        "attached": True,
    }


def test_a_listing_pairs_the_stamp_of_the_step_that_recorded_a_rolling_robot_with_its_pose(provider):
    """A listing answered between a step's record_engine_time and its roll
    gives the previous step with its pose; one after the roll, the new pair."""
    module = world_module()
    world = module.World(head_camera_pack=None)
    world._robots = {
        "india": module.Robot(instance="india", known=known("botshare_base"), placement=Pose.parse((0.0, 0.0, 0.0), IDENTITY))
    }
    provider.io._world = world
    provider.io._robots = _Registry("india")
    step_s = 1.0 / 60.0
    world.roll(1.0, {"india": (Pose.parse((0.1, 0.0, 0.0), IDENTITY), (0.15, 0.0, 0.0), (0.0, 0.0, 0.0))})
    # The next step's engine time is recorded; its roll has not run yet.
    provider.stamps.now_s = 1.0 + step_s

    between = provider.io._handle_get_robots(None)

    assert (between.timestamp, between.robots[0].position) == (1.0, [0.1, 0.0, 0.0])
    world.roll(1.0 + step_s, {"india": (Pose.parse((0.1025, 0.0, 0.0), IDENTITY), (0.15, 0.0, 0.0), (0.0, 0.0, 0.0))})
    after = provider.io._handle_get_robots(None)
    assert (after.timestamp, after.robots[0].position) == (1.0 + step_s, [0.1025, 0.0, 0.0])


def test_the_object_states_give_each_standing_robot_at_its_placement_at_rest(provider):
    provider.io._world = _world(
        ("alpha", "openarm_v2", (0.0, 0.0, 0.0), IDENTITY),
        ("bravo", "so101", (0.0, -1.5, 0.0), _QUARTER_TURN),
    )
    provider.io._robots = _Registry("alpha", "bravo")
    provider.io.capture_object_states()

    robots = provider.io._handle_get_object_states(None).robots

    half = math.sqrt(0.5)
    assert [vars(robot) for robot in robots] == [
        {
            "robot": "alpha", "model": "openarm_v2", "position": [0.0, 0.0, 0.0],
            "orientation": [0.0, 0.0, 0.0, 1.0],
            "linear_velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0],
        },
        {
            "robot": "bravo", "model": "so101", "position": [0.0, -1.5, 0.0],
            "orientation": [0.0, 0.0, pytest.approx(half), pytest.approx(half)],
            "linear_velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0],
        },
    ]


def test_a_robot_that_rolls_is_recorded_where_its_wheels_carried_it_moving_as_they_move_it(provider):
    """The record is the robot's placement and velocities as the stage last
    read them, the step the snapshot is stamped with."""
    provider.io._world = _world(
        ("delta", "botshare_base", (2.0, 1.0, 0.0), _QUARTER_TURN, ((0.0, 0.3, 0.0), (0.0, 0.0, 0.5))),
    )
    provider.io._robots = _Registry("delta")
    provider.io.capture_object_states()

    (robot,) = provider.io._handle_get_object_states(None).robots

    half = math.sqrt(0.5)
    assert vars(robot) == {
        "robot": "delta", "model": "botshare_base", "position": [2.0, 1.0, 0.0],
        "orientation": [0.0, 0.0, pytest.approx(half), pytest.approx(half)],
        "linear_velocity": [0.0, 0.3, 0.0], "angular_velocity": [0.0, 0.0, 0.5],
    }


def test_the_object_states_give_a_robot_from_when_the_engine_has_stood_it(provider):
    # bravo is on the stage, and the engine has not stood it yet: its attach
    # has not reported it standing.
    provider.io._world = _world(
        ("alpha", "openarm_v2", (0.0, 0.0, 0.0), IDENTITY),
        ("bravo", "so101", (0.0, -1.5, 0.0), IDENTITY),
    )
    provider.io.capture_object_states()
    assert [r.robot for r in provider.io._handle_get_object_states(None).robots] == ["alpha"]

    provider.io._robots = _Registry("alpha", "bravo")
    provider.io.capture_object_states()
    assert [r.robot for r in provider.io._handle_get_object_states(None).robots] == [
        "alpha",
        "bravo",
    ]


def test_an_empty_stage_gives_no_robot(provider):
    provider.io._world = _world()
    provider.io.capture_object_states()

    assert provider.io._handle_get_object_states(None).robots == []


def test_the_listing_follows_the_robots_that_join(provider):
    provider.io._world = _world(
        ("alpha", "openarm_v2", (0.0, 0.0, 0.0), IDENTITY),
        ("bravo", "openarm_v1", (0.0, -1.5, 0.0), _QUARTER_TURN),
    )

    listed = provider.io._handle_get_robots(None).robots

    assert [r.robot for r in listed] == ["alpha", "bravo"]
    assert [r.attached for r in listed] == [True, True]
    assert listed[1].model == "openarm_v1"
    assert listed[1].position == [0.0, -1.5, 0.0]
    # Each faces the way it was placed.
    assert listed[0].orientation == list(IDENTITY)
    assert listed[1].orientation == pytest.approx(_QUARTER_TURN)


def test_moving_a_robot_by_name_hands_the_stage_that_robot_and_its_target(provider):
    provider.io._world = _world(
        ("alpha", "openarm_v2", (0.0, 0.0, 0.0), IDENTITY),
        ("bravo", "openarm_v1", (0.0, -1.5, 0.0), _QUARTER_TURN),
    )

    turned = provider.io._execute(
        provider.launcher, "move_robot", {"robot": "bravo", "target": _target([1.0, -2.0, 0.0], [0.0, 0.0, 1.0, 0.0])}
    )
    kept = provider.io._execute(provider.launcher, "move_robot", {"robot": "alpha", "target": _target([2.0, 0.0, 0.0])})

    assert (turned, kept) == ({}, {})
    assert provider.io._world.moved == [
        ("bravo", PoseTarget(Point((1.0, -2.0, 0.0)), UnitQuaternion((0.0, 0.0, 1.0, 0.0)))),
        # A target with no orientation keeps the heading the base has, which
        # the stage holds.
        ("alpha", PoseTarget(Point((2.0, 0.0, 0.0)), None)),
    ]
    assert provider.launcher.mock_calls == []


def test_a_robot_the_stage_does_not_stand_is_refused_before_the_stage(provider):
    refused = _refused(
        provider,
        lambda: provider.io._execute(
            provider.launcher, "move_robot", {"robot": "ghost", "target": _target([1.0, 0.0, 0.0])}
        ),
        "resource_unavailable",
    )

    assert "no robot stands as 'ghost'" in refused

    assert provider.io._world.moved == []


@pytest.mark.parametrize("orientation", [
    [2 ** -0.5, 0.0, 0.0, 2 ** -0.5], [0.0, 0.1, 0.0, 0.995], [float("nan"), 0.0, 0.0, 1.0],
], ids=["about_x", "tilted", "not_a_number"])
def test_a_robot_move_to_a_heading_that_is_no_turn_about_z_is_refused_before_the_stage(provider, orientation):
    refused = _refused(
        provider,
        lambda: provider.io._execute(
            provider.launcher, "move_robot", {"robot": "alpha", "target": _target([1.0, 0.0, 0.0], orientation)}
        ),
        "rejected",
    )

    assert refused == refusal_of(lambda: base_target("world", None, [1.0, 0.0, 0.0], orientation))
    assert provider.io._world.moved == []


def test_a_spawn_with_no_orientation_reaches_the_stage_as_authored(provider):
    provider.io.set_assets(_CATALOGUE)

    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(**_STATIC))

    (spawned,) = provider.launcher._runtime_spawn_isaac_asset.call_args.args
    assert (spawned["name"], spawned["position"]) == (result["object_id"], [0.5, 0.0, 0.8])
    assert "orientation" not in spawned


def test_a_spawn_with_an_orientation_reaches_the_stage_normalized(provider):
    provider.io.set_assets(_CATALOGUE)

    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(
        target=_target([0.5, 0.0, 0.8], [0.0, 0.0, 0.0, 1.0005]), **_STATIC,
    ))

    (spawned,) = provider.launcher._runtime_spawn_isaac_asset.call_args.args
    assert spawned["name"] == result["object_id"]
    assert spawned["orientation"] == [0.0, 0.0, 0.0, 1.0]


@pytest.mark.parametrize("orientation", [
    [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0051], [float("nan"), 0.0, 0.0, 1.0], [0.0, 0.0, 1.0],
], ids=["far_from_unit", "past_the_tolerance", "not_a_number", "three_entries"])
def test_an_orientation_the_shared_parse_refuses_is_refused_on_spawn_and_move(provider, orientation):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()
    target = _target([0.5, 0.0, 0.8], orientation)

    on_spawn = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "spawn_object", _spawn_request(target=target, **_STATIC),
    ), "rejected")
    on_move = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "move_object", {"object_id": object_id, "target": target},
    ), "rejected")

    assert on_spawn == on_move == refusal_of(lambda: PoseTarget.parse(target.position, target.orientation))

    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == [object_id]


def test_a_snap_is_refused_on_spawn_and_move_before_the_stage(provider):
    """Isaac keeps no landmark, so a goal that names a snap is refused and
    mints, builds and moves nothing."""
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()
    snap = SimpleNamespace(object_id=object_id, landmark="outlet", own_landmark="inlet")

    on_spawn = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "spawn_object", _spawn_request(**_STATIC, snap_to=snap),
    ), "rejected")
    on_move = _refused(provider, lambda: provider.io._execute(provider.launcher, "move_object", {
        "object_id": object_id, "target": _target([0.0, 0.0, 0.0]), "snap_to": snap,
    }), "rejected")

    assert on_spawn == on_move == (
        "this simulation keeps no landmark of an object, so it places nothing by a snap: give the goal a target "
        "instead of snap_to"
    )

    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == [object_id]


def test_a_spawn_and_a_move_with_neither_target_nor_snap_are_refused_before_the_stage(provider):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()

    on_spawn = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "spawn_object", _spawn_request(**_STATIC, target=None, snap_to=None),
    ), "rejected")
    on_move = _refused(provider, lambda: provider.io._execute(provider.launcher, "move_object", {
        "object_id": object_id, "target": None, "snap_to": None,
    }), "rejected")

    assert on_spawn == on_move == "the goal gives neither target nor snap_to: give the goal a target"

    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == [object_id]


def test_a_move_carries_its_orientation_to_the_stage_and_keeps_it_otherwise(provider):
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()

    result = provider.io._execute(provider.launcher, "move_object", {
        "object_id": object_id, "target": _target([1.0, 0.0, 0.8], [0.0, 0.0, 1.0, 0.0]),
    })
    assert result == {}
    assert provider.launcher.mock_calls == [
        call._runtime_move_object({"name": object_id, "position": [1.0, 0.0, 0.8], "orientation": [0.0, 0.0, 1.0, 0.0]})
    ]

    provider.launcher.reset_mock()
    provider.io._execute(provider.launcher, "move_object", {"object_id": object_id, "target": _target([2.0, 0.0, 0.8])})
    assert provider.launcher.mock_calls == [call._runtime_move_object({"name": object_id, "position": [2.0, 0.0, 0.8]})]


def test_a_goals_frame_and_timestamp_place_its_value_in_world_at_any_time(provider):
    """world does not move, so a target stamped at any time stands where one
    with no timestamp, at the latest time, does, a target that names no
    frame stands in world, and a force at any time pushes as one at the
    latest time."""
    provider.io.set_assets(_CATALOGUE)

    for target in (
        _target([0.5, 0.0, 0.8], _QUARTER_TURN),
        _target([0.5, 0.0, 0.8], _QUARTER_TURN, timestamp=12.5),
        _target([0.5, 0.0, 0.8], _QUARTER_TURN, frame=None),
    ):
        provider.io._execute(provider.launcher, "spawn_object", _spawn_request(target=target))
    object_id = _spawn(provider)
    provider.io._execute(provider.launcher, "apply_force", {
        "object_id": object_id, "frame": "world", "timestamp": 12.5, "force": [1.0, 0.0, 0.0], "duration_s": 0.5,
    })

    at_latest, at_a_time, in_no_frame, _ = provider.launcher._runtime_spawn_isaac_asset.call_args_list
    spawned = [call.args[0] for call in (at_latest, at_a_time, in_no_frame)]
    assert [spawn["position"] for spawn in spawned] == [[0.5, 0.0, 0.8]] * 3
    assert [spawn["orientation"] for spawn in spawned] == [pytest.approx(_QUARTER_TURN)] * 3
    provider.launcher._runtime_apply_force.assert_called_once_with(
        {"name": object_id, "force": [1.0, 0.0, 0.0], "duration_s": 0.5}
    )


@pytest.mark.parametrize("timestamp", [-1.0, float("nan")], ids=["before_the_epoch", "not_a_number"])
def test_a_timestamp_the_shared_parse_refuses_is_refused_and_spawns_nothing(provider, timestamp):
    provider.io.set_assets(_CATALOGUE)

    refused = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "spawn_object", _spawn_request(target=_target([0.5, 0.0, 0.8], timestamp=timestamp)),
    ), "rejected")

    assert refused == refusal_of(lambda: in_world("world", timestamp, None))
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == []


def test_a_spawn_that_gives_no_name_is_named_after_its_asset_and_numbered_while_taken(provider):
    provider.io.set_assets(_CATALOGUE)

    results = [provider.io._execute(provider.launcher, "spawn_object", _spawn_request()) for _ in range(3)]

    assert [result["name"] for result in results] == ["red_block", "red_block_2", "red_block_3"]


def test_a_spawn_with_only_a_feeder_is_named_after_its_asset(provider):
    provider.io.set_assets(_CATALOGUE)

    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(feeder="hopper_1"))

    assert result["name"] == "red_block"
    assert _spawned_ids(provider) == [result["object_id"]]


@pytest.mark.parametrize(("field", "refusal"), [
    ("name", "name is empty: leave it out and the simulation names the object from its asset"),
    ("feeder", "feeder is empty: leave it out for a spawn of the setup"),
])
def test_a_spawn_sending_its_name_or_its_feeder_empty_is_refused_and_mints_nothing(provider, field, refusal):
    provider.io.set_assets(_CATALOGUE)

    refused = _refused(
        provider, lambda: provider.io._execute(provider.launcher, "spawn_object", _spawn_request(**{field: ""})),
        "rejected",
    )

    assert refused == refusal
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == []


# Isaac's catalogue gives no asset a mass: a dynamic spawn gives its object
# one.
_NO_MASS = "the catalogue gives props/blocks/red_block no mass: give a dynamic spawn a mass"


@pytest.mark.parametrize(("fields", "refusal"), [
    ({"mass": None}, _NO_MASS),
    ({"mass": 0.0}, "mass must be a finite number greater than zero"),
    ({"mass": -0.5}, "mass must be a finite number greater than zero"),
    ({"physics": "static", "mass": 0.1}, "mass is read by a dynamic spawn alone: leave it out for physics static"),
    ({"physics": "none", "mass": 0.1}, "mass is read by a dynamic spawn alone: leave it out for physics none"),
], ids=["dynamic_absent", "dynamic_zero", "dynamic_below_zero", "static_given", "none_given"])
def test_a_spawn_whose_mass_its_physics_does_not_take_is_refused_and_mints_nothing(provider, fields, refusal):
    provider.io.set_assets(_CATALOGUE)

    refused = _refused(
        provider, lambda: provider.io._execute(provider.launcher, "spawn_object", _spawn_request(**fields)),
        "rejected",
    )

    assert refused == refusal
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == []


@pytest.mark.parametrize(("fields", "mass"), [
    ({"physics": "dynamic", "mass": 0.35}, 0.35),
    ({"physics": "static", "mass": None}, 0.0),
    ({"physics": "none", "mass": None}, 0.0),
], ids=["dynamic", "static", "none"])
def test_a_spawn_stands_its_object_with_the_mass_its_physics_takes(provider, fields, mass):
    """A dynamic object takes the mass its spawn gives; a static or
    visual-only one simulates none and reports 0."""
    provider.io.set_assets(_CATALOGUE)

    result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(**fields))

    (spawned,) = provider.launcher._runtime_spawn_isaac_asset.call_args.args
    assert spawned["mass"] == mass
    (record,) = provider.io.capture_object_states().objects
    assert (record.object_id, record.mass) == (result["object_id"], mass)


def test_an_asset_id_with_an_empty_last_segment_names_its_object_object(provider):
    assert provider.module._object_name(None, "props/blocks/", set()) == "object"
    assert provider.module._object_name(None, "props/blocks/", {"object"}) == "object_2"


def test_the_last_segment_of_an_asset_id_is_made_a_name_lowercase_with_underscores(provider):
    assert provider.module._object_name(None, "props/x/Red-Block", set()) == "red_block"


@pytest.mark.parametrize("name", ["Red_Block", "red-block", "red block"])
def test_a_spawn_asking_a_name_of_another_form_is_refused_and_mints_nothing(provider, name):
    provider.io.set_assets(_CATALOGUE)

    refusal = _refused(
        provider, lambda: provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name=name)), "rejected",
    )

    assert refusal == f"object name '{name}' is not a name: lowercase letters, digits and _"
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == []


def test_a_spawn_asking_a_taken_name_is_refused_and_mints_nothing(provider):
    provider.io.set_assets(_CATALOGUE)
    first = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate"))
    assert first["name"] == "crate"

    refusal = _refused(
        provider, lambda: provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate")), "rejected",
    )

    assert refusal == (
        "object name 'crate' is taken by a spawned object; give another name, or leave name out and the simulation "
        "names it"
    )
    assert _spawned_ids(provider) == [first["object_id"]]


@pytest.mark.parametrize("removal", ["remove_object", "load_scene", "clear_scene"])
def test_a_name_is_free_again_once_its_object_is_removed(provider, removal):
    provider.io.set_assets(_CATALOGUE)
    first = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate"))
    provider.io._execute(provider.launcher, removal, {
        "remove_object": {"object_id": first["object_id"]},
        "load_scene": {"asset_id": "scene/full_warehouse", "scale": 1.0},
        "clear_scene": {},
    }[removal])

    again = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate"))

    assert again["name"] == "crate"
    assert _spawned_ids(provider) == [again["object_id"]]


@pytest.mark.parametrize("feeder", ["Hopper-1", "hopper 1"])
def test_a_spawn_naming_a_feeder_of_another_form_is_refused_and_mints_nothing(provider, feeder):
    provider.io.set_assets(_CATALOGUE)

    refusal = _refused(
        provider, lambda: provider.io._execute(provider.launcher, "spawn_object", _spawn_request(feeder=feeder)),
        "rejected",
    )

    assert refusal == f"feeder '{feeder}' is not a name: lowercase letters, digits and _"
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == []


def test_it_owns_exactly_the_objects_it_spawned_and_has_not_removed(provider):
    provider.io.set_assets(_CATALOGUE)
    first, second = _spawn(provider), _spawn(provider)
    assert (provider.io.owns(first), provider.io.owns(second), provider.io.owns("MyObject")) == (True, True, False)

    provider.io._execute(provider.launcher, "remove_object", {"object_id": first})
    assert (provider.io.owns(first), provider.io.owns(second)) == (False, True)

    provider.io._execute(provider.launcher, "clear_scene", {})
    assert not provider.io.owns(second)


def _assert_unavailable(provider, reason):
    """Unavailable is not an empty scene: get_object_states gives an error
    reply with `precondition_failed`, and nothing rides along."""
    unavailable = _refused(provider, lambda: provider.io._handle_get_object_states(None), "precondition_failed")
    assert reason in unavailable


def test_object_state_is_unavailable_with_a_reason_until_a_stamped_capture(provider):
    _assert_unavailable(provider, "has not captured its object state yet")

    # A publisher that has not stepped cannot stamp: no snapshot, no read.
    provider.stamps.now_s = None
    assert provider.io.capture_object_states() is None
    provider.io.process_pending(provider.launcher)
    _assert_unavailable(provider, "has not captured its object state yet")
    assert provider.reader.reads == 0


def test_the_first_frame_answers_an_empty_scene_in_world_before_any_stream_tick(provider):
    provider.io.process_pending(provider.launcher)

    response = provider.io._handle_get_object_states(None)
    assert (response.frame, response.timestamp, response.objects) == ("world", 10.0, [])
    assert provider.launcher.mock_calls == []

    # A snapshot exists, so later frames with nothing queued leave it alone.
    provider.io.process_pending(provider.launcher)
    assert provider.reader.reads == 1


def test_records_carry_what_each_object_was_spawned_with_in_spawn_order(provider):
    provider.io.set_assets(_CATALOGUE)
    spawned = [
        ("props/blocks/red_block", "dynamic", 0.25, 1.5),
        ("props/blocks/blue_block", "static", None, 0.5),
        ("props/blocks/red_block", "none", None, 3.0),
    ]
    object_ids = []
    for index, (asset_id, physics, mass, scale) in enumerate(spawned):
        result = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(
            asset_id=asset_id, target=_target([float(index), 0.0, 0.8]), scale=scale, physics=physics, mass=mass,
        ))
        object_ids.append(result["object_id"])

    provider.io.capture_object_states()
    objects = provider.io._handle_get_object_states(None).objects

    # A static or visual-only object simulates no mass and reports 0.
    assert [vars(item) for item in objects] == [
        {
            "object_id": object_id, "asset_id": asset_id, "physics": physics,
            "mass": 0.0 if mass is None else mass, "scale": scale,
            "position": [float(index), 0.0, 0.8], "orientation": [0.0, 0.0, 0.0, 1.0],
            "linear_velocity": [0.0, 0.0, 0.0], "angular_velocity": [0.0, 0.0, 0.0],
        }
        for index, (object_id, (asset_id, physics, mass, scale)) in enumerate(zip(object_ids, spawned))
    ]


def test_the_answer_carries_its_capture_stamp_never_the_request_time(provider):
    captured = provider.io.capture_object_states()
    assert captured.timestamp_s == 10.0

    provider.stamps.now_s = 99.0
    assert [provider.io._handle_get_object_states(None).timestamp for _ in range(2)] == [10.0, 10.0]

    # The stream publishes the capture the service answers, and the next
    # capture replaces both.
    assert provider.io.capture_object_states().timestamp_s == 99.0
    assert provider.io._handle_get_object_states(None).timestamp == 99.0


def _submit(provider, operation, payload):
    """Queue a command as a goal would, and record what get_object_states
    answers at the instant the goal learns how its command ended: its
    result, or the SceneFailure of a command that did not run."""
    future = Future()
    seen = []
    future.add_done_callback(
        lambda done: seen.append((done.exception() or done.result(), provider.io._handle_get_object_states(None)))
    )
    provider.io._pending.put(provider.module._PendingCommand(operation=operation, payload=payload, future=future))
    return seen


def test_a_read_once_an_edit_completes_observes_it(provider):
    provider.io.set_assets(_CATALOGUE)
    provider.io.process_pending(provider.launcher)

    provider.stamps.now_s = 11.0
    spawned = _submit(provider, "spawn_object", _spawn_request())
    provider.io.process_pending(provider.launcher)
    ((result, response),) = spawned
    object_id = result["object_id"]
    assert [(item.object_id, item.position) for item in response.objects] == [(object_id, [0.5, 0.0, 0.8])]
    assert response.timestamp == 11.0

    provider.stamps.now_s = 12.0
    moved = _submit(provider, "move_object", {"object_id": object_id, "target": _target([0.2, 0.3, 0.9])})
    removed = _submit(provider, "remove_object", {"object_id": object_id})
    provider.io.process_pending(provider.launcher)
    ((_, after_move),) = moved
    ((_, after_remove),) = removed
    assert [item.position for item in after_move.objects] == [[0.2, 0.3, 0.9]]
    assert after_remove.objects == []
    assert (after_move.timestamp, after_remove.timestamp) == (12.0, 12.0)


def test_a_failed_goal_still_completes_after_a_capture(provider):
    provider.io.set_assets(_CATALOGUE)
    failed = _submit(provider, "remove_object", {"object_id": "obj_missing"})
    provider.io.process_pending(provider.launcher)

    ((failure, response),) = failed
    assert (failure.kind, failure.message) == ("rejected", "Unknown object_id: obj_missing")
    assert response.objects == []


def test_a_failed_capture_is_unavailable_with_its_reason_rather_than_an_older_snapshot(provider, caplog):
    provider.io.process_pending(provider.launcher)
    provider.reader.failure = "PhysX simulates no rigid body at /World/RuntimeObjects/obj_1"

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            assert provider.io.capture_object_states() is None

    _assert_unavailable(
        provider,
        "Isaac could not capture its object state: PhysX simulates no rigid body at /World/RuntimeObjects/obj_1",
    )
    assert len([r for r in caplog.records if "could not capture" in r.message]) == 1, "one line per failure"

    # Frames with nothing queued do not retry: a read that keeps failing
    # would otherwise rebuild the physics view every frame.
    reads = provider.reader.reads
    provider.io.process_pending(provider.launcher)
    assert provider.reader.reads == reads

    # The next state tick's capture brings it back.
    provider.reader.failure = None
    provider.stamps.now_s = 20.0
    provider.io.capture_object_states()
    assert provider.io._handle_get_object_states(None).timestamp == 20.0


# A liveness bound only: a broken goal ends its test instead of hanging it.
# No assertion reads it.
_LIVENESS_S = 30.0


class _Commands(Queue):
    """The queue of scene commands for the Isaac main thread. It logs each
    command a goal queues, and tells the test that one is queued."""

    def __init__(self, events):
        super().__init__()
        self._events = events
        self.queued = threading.Event()

    def put(self, item, block=True, timeout=None):
        self._events.append(("queued", item.operation))
        super().put(item, block, timeout)
        self.queued.set()


class _Handle:
    """An action handle that offers its goals in order, then closes as it
    does when the node shuts down. It asks the engine to decide on each, as
    the generated handle does, records each decision, and hands over a goal
    the engine admitted; a goal it refused is never handed over."""

    def __init__(self, *goals):
        self._goals = list(goals)
        self.decisions = []

    async def handle_goal_next_request(self, decide):
        while self._goals:
            goal = self._goals.pop(0)
            decision = decide(goal.request())
            self.decisions.append(decision)
            if decision.refusal is None:
                return goal
        return None


def _progress(*, bytes_fetched, files_ready, building, bytes_ready, bytes_total, bytes_per_second):
    """A progress message as a goal publishes it: every field of the
    contract's feedback, by keyword, in the contract's order."""

    return (bytes_fetched, files_ready, building, bytes_ready, bytes_total, bytes_per_second)


class _Goal:
    """A goal of a scene action, as its generated context carries it. It
    logs each progress message it sends and how it ends, and hands each
    message to the test as it sends it. A goal given a cancel cause has
    received its cancel signal for that cause."""

    def __init__(self, data, events, cause=None):
        self._request = SimpleNamespace(data=data)
        self._events = events
        self._cause = cause
        self.taken = asyncio.Queue()

    def request(self):
        return self._request

    def goal_id(self):
        return "goal-1"

    def is_cancelled(self):
        return self._cause is not None

    def cancel_cause(self):
        return self._cause

    def cancel_reason(self):
        return CANCEL_REASONS.get(self._cause)

    async def publish_feedback(self, **fields):
        progress = _progress(**fields)
        self._events.append(("progress", progress))
        self.taken.put_nowait(progress)

    async def complete(self, **result):
        self._events.append(("completed", result))

    async def fail(self, kind, message):
        self._events.append(("failed", kind, message))

    async def complete_cancelled(self, reason, **result):
        self._events.append(("cancelled", reason, result))


class _StuckPublish(_Goal):
    """A goal whose progress message is never sent: its publish never
    ends."""

    def publish_feedback(self, **fields):
        self._events.append(("offered", _progress(**fields)))
        return asyncio.Event().wait()


class _FailingPublish(_Goal):
    """A goal whose progress publish fails."""

    async def publish_feedback(self, **fields):
        self._events.append(("offered", _progress(**fields)))
        raise RuntimeError("the feedback stream is closed")


# Each action that reports its progress: the launcher method that builds
# what its goal names, the request of that goal, and the fields of the result
# the goal completes with.
_LOAD = SimpleNamespace(
    action="load_scene", build="_runtime_load_isaac_scene",
    request=SimpleNamespace(asset_id="scene/full_warehouse", scale=1.0),
    result=[],
)
_SPAWN = SimpleNamespace(
    action="spawn_object", build="_runtime_spawn_isaac_asset",
    request=SimpleNamespace(
        asset_id="props/blocks/red_block", target=_target([0.5, 0.0, 0.8]), scale=1.0, physics="dynamic",
        mass=0.1, name=None, feeder=None, snap_to=None,
    ),
    result=["object_id", "name"],
)
_REPORTING_ACTIONS = pytest.mark.parametrize("goal", [_LOAD, _SPAWN], ids=lambda goal: goal.action)

_ACCEPTED = (0, 0, False, 0, 0, 0)
_BUILDING = (0, 0, True, 0, 0, 0)


def _hold_the_build(provider, goal, events, finish):
    """Makes the launcher's build of what `goal` names hold the Isaac main
    thread until the test sets `finish`, as USD resolving a scene or an
    object does, then do what it does and log it."""
    method = getattr(provider.launcher, goal.build)
    builds = method.side_effect

    def build(command):
        finish.wait(_LIVENESS_S)
        if builds is not None:
            builds(command)
        events.append(("built", command["path"]))

    method.side_effect = build


def _serve_one(provider, goal, context):
    """Starts serving `goal.action` with one goal, `context`, offered."""
    provider.io._action_handles = {goal.action: _Handle(context)}
    return asyncio.create_task(provider.io._serve_action(goal.action))


@_REPORTING_ACTIONS
def test_a_goal_reports_its_acceptance_before_its_command_then_its_build_once_the_main_thread_starts_it(
    provider, goal
):
    provider.io.set_assets(_CATALOGUE)
    events = []
    commands = _Commands(events)
    provider.io._pending = commands
    finish = threading.Event()
    _hold_the_build(provider, goal, events, finish)
    isaac_frame = threading.Thread(target=provider.io.process_pending, args=(provider.launcher,))

    async def serve():
        context = _Goal(goal.request, events)
        serving = _serve_one(provider, goal, context)

        assert await asyncio.wait_for(context.taken.get(), _LIVENESS_S) == _ACCEPTED
        # Taken before the command even reached the queue.
        assert events[0] == ("progress", _ACCEPTED)

        # Queued, the command waits for the main thread, and the goal says
        # nothing more.
        await asyncio.to_thread(commands.queued.wait, _LIVENESS_S)
        assert context.taken.empty()

        isaac_frame.start()
        assert await asyncio.wait_for(context.taken.get(), _LIVENESS_S) == _BUILDING
        # The main thread holds the build: the message came while it runs.
        assert not [event for event in events if event[0] == "built"]

        finish.set()
        await asyncio.wait_for(serving, _LIVENESS_S)
        return context

    context = asyncio.run(serve())
    isaac_frame.join(_LIVENESS_S)

    built = _CATALOGUE[goal.request.asset_id]["path"]
    assert events[:-1] == [
        ("progress", _ACCEPTED), ("queued", goal.action), ("progress", _BUILDING), ("built", built),
    ]
    (outcome, result) = events[-1]
    assert (outcome, list(result)) == ("completed", goal.result)
    assert context.taken.empty()


def _serve_to(provider, goal, context_class, caplog):
    """Serves one goal of `goal.action` through a `context_class` goal
    context, the main thread running its command once it is queued. Returns
    what happened, in order, and checks the reports ended with a warning."""
    provider.io.set_assets(_CATALOGUE)
    events = []
    commands = _Commands(events)
    provider.io._pending = commands

    async def serve():
        serving = _serve_one(provider, goal, context_class(goal.request, events))
        await asyncio.to_thread(commands.queued.wait, _LIVENESS_S)
        provider.io.process_pending(provider.launcher)
        # The loop comes back for the next goal, which ends it here.
        await asyncio.wait_for(serving, _LIVENESS_S)

    with caplog.at_level(logging.WARNING):
        asyncio.run(serve())

    assert [r for r in caplog.records if "its progress is no longer reported" in r.message]
    return events


def _assert_the_command_ran_after_the_one_offer(provider, goal, events):
    """Nothing is offered once a message was not sent, and the command runs
    to its result all the same."""
    assert [event for event in events if event[0] in ("offered", "progress")] == [("offered", _ACCEPTED)]
    getattr(provider.launcher, goal.build).assert_called_once()
    (outcome, result) = events[-1]
    assert (outcome, list(result)) == ("completed", goal.result)


@_REPORTING_ACTIONS
def test_a_message_never_sent_holds_neither_its_goal_nor_the_next(provider, goal, monkeypatch, caplog):
    # No publish ever completes, so the bound ends the first without
    # waiting.
    monkeypatch.setattr(provider.module, "_REPORT_TIMEOUT_S", 0)

    events = _serve_to(provider, goal, _StuckPublish, caplog)

    _assert_the_command_ran_after_the_one_offer(provider, goal, events)


@_REPORTING_ACTIONS
def test_a_failed_publish_holds_neither_its_goal_nor_the_next(provider, goal, caplog):
    events = _serve_to(provider, goal, _FailingPublish, caplog)

    _assert_the_command_ran_after_the_one_offer(provider, goal, events)


def _serve_goals(provider, action, *contexts, run_commands=True):
    """Serves `action` with `contexts` offered in order, the main thread
    running each command it is given, until the handle closes. Returns the
    handle, which holds the engine's decisions."""
    handle = _Handle(*contexts)
    provider.io._action_handles = {action: handle}

    async def serve():
        serving = asyncio.create_task(provider.io._serve_action(action))
        while not serving.done():
            if run_commands:
                provider.io.process_pending(provider.launcher)
            await asyncio.sleep(0)
        await serving

    asyncio.run(asyncio.wait_for(serve(), _LIVENESS_S))
    return handle


def _refusal(decision):
    return (decision.refusal.kind, decision.refusal.message)


@pytest.mark.parametrize(("action", "request_data", "refusal"), [
    ("load_scene", SimpleNamespace(asset_id="scene/missing", scale=1.0),
     ("rejected", "Unknown asset_id: scene/missing")),
    ("load_scene", SimpleNamespace(asset_id="scene/full_warehouse", scale=0.0),
     ("rejected", "scale must be a finite number greater than zero")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "asset_id": "scene/full_warehouse"}),
     ("rejected", "Asset is not an object: scene/full_warehouse")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "target": _target([float("nan"), 0.0, 0.0])}),
     ("rejected", refusal_of(lambda: Point.parse([float("nan"), 0.0, 0.0])))),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "mass": float("nan")}),
     ("rejected", "mass must be a finite number greater than zero")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "mass": 0.0}),
     ("rejected", "mass must be a finite number greater than zero")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "mass": None}), ("rejected", _NO_MASS)),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "physics": "static"}),
     ("rejected", "mass is read by a dynamic spawn alone: leave it out for physics static")),
    ("move_object", SimpleNamespace(object_id="obj_missing", target=_target([0.0, 0.0, 0.0]), snap_to=None),
     ("rejected", "Unknown object_id: obj_missing")),
    ("remove_object", SimpleNamespace(object_id="obj_missing"), ("rejected", "Unknown object_id: obj_missing")),
    ("apply_force", SimpleNamespace(
        object_id="obj_missing", frame="world", timestamp=None, force=[1.0, 0.0, 0.0], duration_s=0.5,
    ), ("rejected", "Unknown object_id: obj_missing")),
    ("apply_force", SimpleNamespace(
        object_id="obj_missing", frame="world", timestamp=None, force=[float("inf"), 0.0, 0.0], duration_s=0.5,
    ), ("rejected", "force must contain exactly 3 finite values [Fx, Fy, Fz]")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "name": "Crate"}),
     ("rejected", "object name 'Crate' is not a name: lowercase letters, digits and _")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "feeder": "Hopper-1"}),
     ("rejected", "feeder 'Hopper-1' is not a name: lowercase letters, digits and _")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "name": ""}),
     ("rejected", "name is empty: leave it out and the simulation names the object from its asset")),
    ("spawn_object", SimpleNamespace(**{**vars(_SPAWN.request), "feeder": ""}),
     ("rejected", "feeder is empty: leave it out for a spawn of the setup")),
    ("move_robot", SimpleNamespace(robot="ghost", target=_target([0.0, 0.0, 0.0])),
     ("resource_unavailable", "no robot stands as 'ghost' in this simulation, which stands alpha")),
])
def test_a_goal_whose_command_the_stage_cannot_take_is_refused_when_it_arrives(
    provider, action, request_data, refusal
):
    """The engine checks a goal when it arrives: a refused goal never
    queues a command, and its client reads the kind and the reason."""
    provider.io.set_assets(_CATALOGUE)
    events = []
    commands = _Commands(events)
    provider.io._pending = commands

    handle = _serve_goals(provider, action, _Goal(request_data, events), run_commands=False)

    assert [_refusal(decision) for decision in handle.decisions] == [refusal]
    assert events == []


@pytest.mark.parametrize("frame", ["base_link", "odom"])
def test_a_goal_in_a_frame_other_than_world_is_refused_with_unknown_frame_before_the_scene_changes(
    provider, frame
):
    """world is the one frame of the simulation: a spawn, a move of an
    object, a push and a move of a robot that each name another frame are
    refused with `unknown_frame` when they arrive, naming the frame and
    saying to send world, and nothing is minted, moved or pushed."""
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    provider.launcher.reset_mock()
    events = []
    provider.io._pending = _Commands(events)
    goals = {
        "spawn_object": SimpleNamespace(**{**vars(_SPAWN.request), "target": _target([1.0, 0.0, 0.8], frame=frame)}),
        "move_object": SimpleNamespace(object_id=object_id, target=_target([1.0, 0.0, 0.8], frame=frame), snap_to=None),
        "apply_force": SimpleNamespace(
            object_id=object_id, frame=frame, timestamp=None, force=[1.0, 0.0, 0.0], duration_s=0.5,
        ),
        "move_robot": SimpleNamespace(robot="alpha", target=_target([1.0, 0.0, 0.0], frame=frame)),
    }

    refusals = {
        action: [_refusal(decision) for decision in _serve_goals(
            provider, action, _Goal(request, events), run_commands=False,
        ).decisions]
        for action, request in goals.items()
    }

    unknown = refusal_of(lambda: in_world(frame, None, None), UnknownFrame)
    assert frame in unknown and "world" in unknown
    assert refusals == {action: [("unknown_frame", unknown)] for action in goals}
    assert events == []
    assert provider.launcher.mock_calls == []
    assert provider.io._world.moved == []
    assert [(record.object_id, record.position) for record in provider.io.capture_object_states().objects] == [
        (object_id, (0.5, 0.0, 0.8)),
    ]


def test_a_goal_that_arrives_before_the_catalogue_is_refused_until_it_is_discovered(provider):
    """The asset a load names may be one the catalogue lists once it is
    discovered, so the refusal is a precondition, not the asset."""
    events = []
    load = SimpleNamespace(asset_id="scene/full_warehouse", scale=1.0)

    before = _serve_goals(provider, "load_scene", _Goal(load, events))
    provider.io.set_assets(_CATALOGUE)
    after = _serve_goals(provider, "load_scene", _Goal(load, events))

    ((kind, message),) = [_refusal(decision) for decision in before.decisions]
    assert kind == "precondition_failed"
    assert "still discovering its asset catalogue" in message
    assert [decision.refusal for decision in after.decisions] == [None]
    assert [event for event in events if event[0] != "progress"] == [("completed", {})]


def test_the_engine_serves_each_action_the_node_exposes_on_the_scene_slot(provider):
    """The manifest exposes each action of scene_manipulation on the scene slot, as peppy asks of a node that
    implements the contract, and the engine serves each of them, load_template and resize_object among them."""
    node = pyjson5.loads((Path(__file__).resolve().parents[1] / "peppy.json5").read_text())
    exposed = {action["name"] for action in node["interfaces"]["actions"]["exposes"] if action["link_id"] == "scene"}

    assert exposed == set(provider.module._ACTIONS)


def _template_goals(events):
    """load_template goals as their generated context carries them: a seed the simulation draws, a seed given, and
    an id that names a scene."""
    return [
        _Goal(SimpleNamespace(template="template/kitchen", seeded=None), events),
        _Goal(SimpleNamespace(template="template/kitchen", seeded=SimpleNamespace(seed=7)), events),
        _Goal(SimpleNamespace(template="scene/full_warehouse", seeded=None), events),
    ]


def test_each_load_template_goal_is_refused_with_rejected_and_changes_nothing(provider):
    """Isaac holds no template, so it refuses each load_template goal with `rejected` when it arrives, before the
    catalogue is discovered as after: no command is queued, and the loaded scene and the spawned objects stay."""
    events = []
    provider.io._pending = _Commands(events)

    before = _serve_goals(provider, "load_template", *_template_goals(events))
    provider.io.set_assets(_CATALOGUE)
    provider.io._execute(provider.launcher, "load_scene", {"asset_id": "scene/full_warehouse", "scale": 1.0})
    object_id = _spawn(provider)
    provider.launcher.reset_mock()
    after = _serve_goals(provider, "load_template", *_template_goals(events))

    no_template = (
        "rejected", "this simulation holds no template, so it loads none: load a scene with load_scene instead",
    )
    assert [_refusal(decision) for decision in (*before.decisions, *after.decisions)] == [no_template] * 6
    assert events == []
    assert provider.launcher.mock_calls == []
    assert provider.io._handle_get_scene(None).asset_id == "scene/full_warehouse"
    assert _spawned_ids(provider) == [object_id]


def test_each_resize_object_goal_is_refused_with_rejected_and_changes_nothing(provider):
    """Isaac gives an object its size when it spawns it and changes no size after that, so it refuses each
    resize_object goal with `rejected` when it arrives, before the catalogue is discovered as after, for an object
    that stands on the stage as for an id that names none: no command is queued, and the spawned object stays as it
    was spawned."""
    events = []
    provider.io._pending = _Commands(events)

    def goals(object_id):
        return [
            _Goal(SimpleNamespace(object_id=object_id, scale=2.0, height_m=None), events),
            _Goal(SimpleNamespace(object_id=object_id, scale=None, height_m=0.4), events),
            _Goal(SimpleNamespace(object_id="obj_none", scale=0.5, height_m=None), events),
        ]

    before = _serve_goals(provider, "resize_object", *goals("obj_none"))
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    spawned = provider.io._object(object_id)
    provider.launcher.reset_mock()
    after = _serve_goals(provider, "resize_object", *goals(object_id))

    no_resize = (
        "rejected",
        "this simulation resizes no object where it stands: remove the object with remove_object and spawn it at "
        "another scale with spawn_object instead",
    )
    assert [_refusal(decision) for decision in (*before.decisions, *after.decisions)] == [no_resize] * 6
    assert events == []
    assert provider.launcher.mock_calls == []
    assert _spawned_ids(provider) == [object_id]
    assert provider.io._object(object_id) == spawned


def test_a_goal_whose_object_is_gone_by_the_time_its_command_runs_fails_with_the_same_kind(provider):
    """A push is admitted while its object stands, and a remove runs before
    the push's command reaches the main thread: the check there finds no
    object, and the goal fails with the kind its refusal would have had."""
    provider.io.set_assets(_CATALOGUE)
    object_id = _spawn(provider)
    events = []
    push = _Goal(
        SimpleNamespace(object_id=object_id, frame="world", timestamp=None, force=[1.0, 0.0, 0.0], duration_s=0.5),
        events,
    )
    assert provider.io._decide(provider.module.apply_force, "apply_force", push.request()).refusal is None
    provider.io._execute(provider.launcher, "remove_object", {"object_id": object_id})

    async def run_the_push():
        pushing = asyncio.create_task(provider.io._run_goal("apply_force", push))
        while not pushing.done():
            provider.io.process_pending(provider.launcher)
            await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(run_the_push(), _LIVENESS_S))

    assert events == [("failed", "rejected", f"Unknown object_id: {object_id}")]
    provider.launcher._runtime_apply_force.assert_not_called()


def test_the_main_thread_checks_a_spawns_name_again_before_it_spawns(provider):
    """The Isaac main thread checks a spawn's name again before it spawns:
    a goal admitted while its name is free, whose name a spawned object
    holds when its command runs, fails with `rejected` and spawns
    nothing."""
    provider.io.set_assets(_CATALOGUE)
    events = []
    spawn = _Goal(SimpleNamespace(**{**vars(_SPAWN.request), "name": "crate"}), events)
    assert provider.io._decide(provider.module.spawn_object, "spawn_object", spawn.request()).refusal is None
    first = provider.io._execute(provider.launcher, "spawn_object", _spawn_request(name="crate"))

    async def run_the_spawn():
        spawning = asyncio.create_task(provider.io._run_goal("spawn_object", spawn))
        while not spawning.done():
            provider.io.process_pending(provider.launcher)
            await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(run_the_spawn(), _LIVENESS_S))

    assert [event for event in events if event[0] != "progress"] == [(
        "failed", "rejected",
        "object name 'crate' is taken by a spawned object; give another name, or leave name out and the simulation "
        "names it",
    )]
    assert _spawned_ids(provider) == [first["object_id"]]
    provider.launcher._runtime_spawn_isaac_asset.assert_called_once()


def test_a_move_of_a_robot_that_left_before_its_command_ran_fails_with_resource_unavailable(provider):
    """A move is admitted while its robot stands, and the robot leaves the
    stage before the move's command reaches the main thread: the check there
    finds no robot, and the goal fails with the kind of its refusal."""
    events = []
    move = _Goal(SimpleNamespace(robot="alpha", target=_target([1.0, 0.0, 0.0])), events)
    assert provider.io._decide(provider.module.move_robot, "move_robot", move.request()).refusal is None
    provider.io._world = _world()

    async def run_the_move():
        moving = asyncio.create_task(provider.io._run_goal("move_robot", move))
        while not moving.done():
            provider.io.process_pending(provider.launcher)
            await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(run_the_move(), _LIVENESS_S))

    assert events == [
        ("failed", "resource_unavailable", "no robot stands as 'alpha' in this simulation, which stands none")
    ]
    assert provider.io._world.moved == []


def test_a_command_isaac_does_not_carry_out_fails_its_goal_with_attempt_failed(provider):
    provider.io.set_assets(_CATALOGUE)
    provider.launcher._runtime_clear_scene.side_effect = RuntimeError("the stage is locked")
    events = []

    _serve_goals(provider, "clear_scene", _Goal(None, events))

    assert events == [("failed", "attempt_failed", "the stage is locked")]


@pytest.mark.parametrize("cause", ["caller", "sender_gone"])
def test_a_goal_cancelled_while_its_command_ran_completes_with_what_the_command_did(provider, cause):
    """A cancel does not stop a command once it is queued: the spawned
    object stands, so the goal completes and gives its id and its name."""
    provider.io.set_assets(_CATALOGUE)
    events = []

    _serve_goals(provider, "spawn_object", _Goal(_SPAWN.request, events, cause=cause))

    (outcome, result) = events[-1]
    assert (outcome, result["name"]) == ("completed", "red_block")
    assert provider.io.owns(result["object_id"])


def test_a_served_spawn_stands_its_object_under_the_name_its_goal_gives(provider):
    provider.io.set_assets(_CATALOGUE)
    events = []
    request = SimpleNamespace(**{**vars(_SPAWN.request), "name": "crate", "feeder": "hopper_1"})

    _serve_goals(provider, "spawn_object", _Goal(request, events))

    (outcome, result) = events[-1]
    assert (outcome, result["name"]) == ("completed", "crate")
    assert provider.io.owns(result["object_id"])


def test_a_service_that_stops_is_logged_and_waited_out_before_it_listens_again(provider, monkeypatch, caplog):
    """A request stream that ends and a service that cannot listen are each
    logged and waited out for a second, so the loop cannot hot-spin."""
    module = provider.module
    stops = [None, RuntimeError("the session is closed"), asyncio.CancelledError()]
    pauses = []

    async def handle_requests(_runner, _handler):
        raise_or_end = stops.pop(0)
        if raise_or_end is not None:
            raise raise_or_end

    async def pause(seconds):
        pauses.append(seconds)

    module.get_assets_list.handle_requests = handle_requests
    monkeypatch.setattr(asyncio, "sleep", pause)

    async def serve_until_cancelled():
        with contextlib.suppress(asyncio.CancelledError):
            await provider.io._serve_service(module.get_assets_list, provider.io._handle_get_assets)

    with caplog.at_level(logging.WARNING):
        asyncio.run(serve_until_cancelled())

    assert pauses == [1.0, 1.0]
    messages = [record.getMessage() for record in caplog.records]
    assert "get_assets_list service: its request stream ended" in messages
    assert "get_assets_list service failed" in messages


def test_a_service_gives_a_scene_failure_as_an_error_reply_of_its_own_member(provider):
    """Each service answers through the generated handler, which turns the
    Failure of its member into an error reply of that kind."""
    module = provider.module
    replies = []

    async def handle_requests(_runner, handler):
        try:
            replies.append(handler(_assets_request()))
        except module.get_assets_list.Failure as failure:
            replies.append(failure)
        raise asyncio.CancelledError

    module.get_assets_list.handle_requests = handle_requests

    async def serve_once():
        with contextlib.suppress(asyncio.CancelledError):
            await provider.io._serve_service(module.get_assets_list, provider.io._handle_get_assets)

    asyncio.run(serve_once())

    (failure,) = replies
    assert failure.kind == "precondition_failed"
    assert "still discovering its asset catalogue" in failure.message


def test_uncontained_liquid_reports_no_pools_and_needs_a_capture(provider):
    unavailable = _refused(
        provider, lambda: provider.io._handle_get_uncontained_liquid(SimpleNamespace()), "precondition_failed"
    )
    assert "has not captured its object state yet" in unavailable

    provider.io.capture_object_states()
    response = provider.io._handle_get_uncontained_liquid(SimpleNamespace())
    assert vars(response) == {"frame": "world", "timestamp": 10.0, "pools": []}


def test_a_spawn_with_fill_is_refused_with_rejected(provider):
    provider.io.set_assets(_CATALOGUE)
    provider.launcher.reset_mock()
    fill = SimpleNamespace(fluid="water", fraction=0.5)

    refusal = _refused(provider, lambda: provider.io._execute(
        provider.launcher, "spawn_object", _spawn_request(**_STATIC, fill=fill),
    ), "rejected")

    assert refusal == "this simulation simulates no contained liquid: leave fill out"
    assert provider.launcher.mock_calls == []
