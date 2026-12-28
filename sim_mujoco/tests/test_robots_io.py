"""Who may join this engine's scene: any robot of a model the engine has an
entry for, standing on the spot it asked for or one of the engine's own,
staying for as long as its pairs are its model's, and ready once it holds
every limb. A refusal and the end of a stay each give the failure kind or
the reason that the simulation_robot contract names."""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, Mock, call

import pytest
import robot_description_py
from control_core_py.geometry import GeometryError, quaternion_of_yaw
from entries import placement_at, staged_release
from sim_robot_core.pairs import Held
from sim_robot_core.registry import Caller, Registry
from sim_robot_core.world import UnknownFrame, attach_placement

import runtime_fakes  # pylint: disable=W0611  (installs the runtime robots_io imports)
from runtime_fakes import CANCEL_REASONS, FailureKind

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import mujoco_models  # noqa: E402  pylint: disable=C0413
from mujoco_models import MujocoModels  # noqa: E402  pylint: disable=C0413
from robots_io import Ending, RobotsIO, _Promise  # noqa: E402  pylint: disable=C0413
from edits import Edits  # noqa: E402  pylint: disable=C0413
from world import World  # noqa: E402  pylint: disable=C0413

# The shipped models, from the pinned release of Waldo's catalogue.
MODELS = MujocoModels.read(assets_dir=staged_release(mujoco_models.ASSETS_DIR))


def _known(model: str):
    """The model a robot of `model` stands as, as its bundled description
    describes it."""
    return MODELS.of(model, robot_description_py.model(model).description())


def _asks_for(
    position=(0.0, 0.0, 0.0),
    orientation=(0.0, 0.0, 0.0, 1.0),
    frame: str = "world",
    timestamp: float | None = None,
):
    """The placement a request carries, as the contract hands it over: a
    pose in `frame` at `timestamp`, the latest time for None, facing as
    authored unless `orientation` says otherwise."""
    return SimpleNamespace(
        frame=frame, timestamp=timestamp, position=list(position), orientation=list(orientation)
    )


def _refusal_of(placement, refusal=GeometryError) -> str:
    """The message the shared placement of a robot's base refuses
    `placement` with: a GeometryError, or `refusal`."""
    with pytest.raises(refusal) as refused:
        attach_placement(placement)
    return str(refused.value)


def _promised(model: str = "openarm_v2", placement=None) -> _Promise:
    """What the admission of a robot of `model` promises it: `placement`,
    the origin when None, and its model."""
    return _Promise(placement=placement or placement_at(0.0), known=_known(model))
CALLER = Caller(core_node="sim16", instance_id="alpha_init_inst")

# What a robot holds once every limb of its model is paired.
OPENARM_LIMBS = Held(
    arms=frozenset({"left_arm", "right_arm"}),
    grippers=frozenset({"left_gripper", "right_gripper"}),
)
SO101_LIMBS = Held(arms=frozenset({"arm"}), grippers=frozenset({"gripper"}))

# The pair grace time every pair grace test gives, in the words a stay's
# ending says it.
PAIR_GRACE_S = 2.0
PAIR_GRACE = "2.0s, the pair grace time this scene gives"
# What each model's side of a mismatch names.
OPENARM_V2_HAS = (
    "the model openarm_v2 has arms ['left_arm', 'right_arm'], "
    "grippers ['left_gripper', 'right_gripper'], bases []"
)
SO101_HAS = "the model so101 has arms ['arm'], grippers ['gripper'], bases []"


def _topics(**answers) -> Mock:
    """What a robot's stay touches of the engine's topics: the setpoints it
    leaves behind and the cameras and lidars it offers. `answers` are what
    else a test reads."""
    topics = Mock(spec=["setpoints", "offer_sensors", "withdraw_sensors", *answers])
    topics.offer_sensors = AsyncMock()
    topics.configure_mock(**answers)
    return topics


def _robots_io() -> RobotsIO:
    """A RobotsIO with only the parts admitting a robot touches, over the
    models this engine ships an entry for."""
    io = RobotsIO.__new__(RobotsIO)
    io._models = MODELS
    io._robots = Registry()
    io._world = World(renders=False)
    io._loop = SimpleNamespace(time=lambda: 0.0)
    io._handovers = {}
    io._promises = {}
    io._admitted = None
    io._io = _topics()
    return io


def _request(
    robot: str = "alpha",
    model: str = "openarm_v2",
    placement=None,
    instance: str = "alpha_init_inst",
    described_as: Optional[str] = None,
    srdf: Optional[str] = None,
):
    """An attach goal of a robot of `model`, which carries the bundled
    description of `described_as` (`model` when None), its SRDF written as
    `srdf` when one is given."""
    files = robot_description_py.model(described_as or model)
    return SimpleNamespace(
        core_node="sim16",
        instance_id=instance,
        data=SimpleNamespace(
            robot=robot,
            model=model,
            placement=placement,
            urdf=files.urdf,
            srdf=files.srdf if srdf is None else srdf,
        ),
    )


def _accepted(decision) -> bool:
    return decision.refusal is None


def _refused(decision, kind: FailureKind) -> str:
    """The message of a refusal of `kind`."""
    assert decision.refusal is not None, "the goal was accepted"
    assert decision.refusal.kind is kind, decision.refusal
    return decision.refusal.message


# The reason the goal of a robot that its caller took out ends cancelled with.
CANCELLED_BY_ITS_CALLER = "cancelled by its caller"
# The reason the goal that held a robot ends cancelled with, once another goal
# of the same caller holds it.
HANDED_OVER = "another goal of the same caller holds the robot now"


@pytest.mark.parametrize("model", ["openarm_v1", "openarm_v2", "so101"])
def test_a_robot_of_a_model_the_engine_stands_is_admitted_with_the_limbs_of_its_description(model):
    io = _robots_io()
    decision = io._admit(_request(model=model))
    assert _accepted(decision)
    admitted = io._robots.of_name("alpha")
    assert admitted.model == model
    arms = robot_description_py.model(model).description().arms
    assert admitted.entry.arm_names() == [arm.name for arm in arms]
    assert admitted.entry.gripper_names() == [arm.gripper.name for arm in arms]
    assert io._promises["alpha"].known.entry == admitted.entry


def test_a_description_that_does_not_read_is_rejected():
    io = _robots_io()
    decision = io._admit(_request(srdf="<robot"))
    assert _refused(decision, FailureKind.REJECTED).startswith("the SRDF does not parse:")
    assert io._robots.robots() == []


def test_another_description_of_the_model_than_the_simulation_was_built_with_is_rejected():
    io = _robots_io()
    srdf = robot_description_py.model("so101").srdf.replace("<robot", "<robot ", 1)
    decision = io._admit(_request(model="so101", srdf=srdf))
    message = _refused(decision, FailureKind.REJECTED)
    assert message.startswith("model so101: the robot attaches with another description"), message
    assert io._robots.robots() == []


def test_a_description_the_models_entry_does_not_fit_is_rejected():
    io = _robots_io()
    decision = io._admit(_request(model="openarm_v2", described_as="so101"))
    assert "the cameras of the description are ['wrist']" in _refused(decision, FailureKind.REJECTED)
    assert io._robots.robots() == []


def test_a_model_the_engine_has_no_entry_for_is_rejected_with_the_ones_it_stands():
    io = _robots_io()
    decision = io._admit(_request(model="openarm_v9", described_as="openarm_v2"))
    assert _refused(decision, FailureKind.REJECTED) == (
        "unknown model 'openarm_v9': this engine stands botshare_base, openarm_v1, openarm_v2, so101"
    )
    assert io._robots.robots() == []


def test_a_robot_that_asks_for_no_spot_is_promised_one_of_the_engines_own():
    io = _robots_io()

    assert _accepted(io._admit(_request()))

    assert io._promises["alpha"].placement == placement_at(0.0)


def test_a_robot_stands_on_the_spot_it_asked_for_turned_about_z_at_any_timestamp():
    io = _robots_io()
    asked = _asks_for((1.0, -2.0, 0.0), quaternion_of_yaw(0.5), timestamp=12.5)

    assert _accepted(io._admit(_request(placement=asked)))

    assert io._promises["alpha"].placement == placement_at(1.0, -2.0, yaw=0.5)


def test_a_spot_another_robot_was_promised_is_refused_with_what_to_ask_instead():
    io = _robots_io()
    assert _accepted(io._admit(_request()))

    taken = _asks_for()
    decision = io._admit(_request(robot="charlo", instance="charlo_init_inst", placement=taken))

    refusal = _refused(decision, FailureKind.PRECONDITION_FAILED)
    assert "'alpha' is about to stand within 1.5 m of [0.0, 0.0, 0.0]" in refusal
    assert "turn its `placement.auto` on" in refusal
    # The name goes back with the refusal, so the copy may ask again.
    assert io._robots.of_name("charlo") is None


@pytest.mark.parametrize(
    "placement",
    [
        _asks_for((float("nan"), 0.0, 0.0)),
        _asks_for(orientation=(2**-0.5, 0.0, 0.0, 2**-0.5)),
        _asks_for(orientation=(0.0, 0.0, 0.0, 1.0051)),
        _asks_for(timestamp=-1.0),
    ],
    ids=["not_finite", "turned_about_x", "no_unit_quaternion", "before_the_epoch"],
)
def test_a_placement_no_contract_takes_is_rejected_before_anything_is_reserved(placement):
    """A robot attached at NaN compiles and simulates nothing, and a base
    faces a turn about +z alone, so such a placement is rejected as the robot
    is admitted, with the shared parse's message, before its name is
    reserved."""
    io = _robots_io()

    decision = io._admit(_request(placement=placement))

    assert _refused(decision, FailureKind.REJECTED) == _refusal_of(placement)
    assert io._robots.robots() == []
    assert io._promises == {}


@pytest.mark.parametrize("frame", ["base_footprint", "odom"])
def test_a_placement_in_a_frame_other_than_world_is_refused_with_unknown_frame_before_anything_changes(
    frame,
):
    """world is the one frame of the simulation: an attach whose placement
    names another frame is refused with `unknown_frame`, naming the frame and
    saying to send world, and no name is reserved and no spot promised."""
    io = _robots_io()
    placement = _asks_for((3.0, 0.0, 0.0), frame=frame)

    decision = io._admit(_request(placement=placement))

    message = _refused(decision, FailureKind.UNKNOWN_FRAME)
    assert message == _refusal_of(placement, UnknownFrame)
    assert frame in message and "world" in message
    assert io._robots.robots() == []
    assert io._promises == {}


def test_a_second_robot_joins_beside_the_first_on_a_spot_of_its_own():
    io = _robots_io()
    assert _accepted(io._admit(_request()))

    decision = io._admit(_request(robot="charlo", model="so101", instance="charlo_init_inst"))

    assert _accepted(decision)
    assert {robot.name for robot in io._robots.robots()} == {"alpha", "charlo"}
    assert io._promises["charlo"].placement != io._promises["alpha"].placement


def test_the_name_is_free_again_once_the_robot_left():
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    io._robots.release("alpha")
    assert _accepted(io._admit(_request(robot="charlo", model="so101", instance="charlo_init_inst")))


def test_a_robot_with_no_name_is_rejected():
    decision = _robots_io()._admit(_request(robot=""))
    assert "the copy it runs as" in _refused(decision, FailureKind.REJECTED)


def test_another_caller_naming_the_standing_robot_is_refused():
    """The name is the sharper answer than the engine's capacity: it names
    the instance whose robot stands under it."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    decision = io._admit(_request(instance="other_init_inst"))
    assert "already stands as 'alpha'" in _refused(decision, FailureKind.PRECONDITION_FAILED)


def test_a_second_robot_of_the_same_caller_is_refused():
    """A caller holds one robot: attaching another while its first stands is
    a request the scene cannot take now."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    decision = io._admit(_request(robot="charlo"))
    assert "already stands a robot in this scene, as 'alpha'" in _refused(
        decision, FailureKind.PRECONDITION_FAILED
    )


def test_a_second_robot_outside_a_robot_copy_is_refused():
    """The cameras and lidars of a robot outside a copy are named with no
    robot, so a scene that stands two could not tell theirs apart. A robot
    that runs as a copy still joins beside it."""
    io = _robots_io()
    assert _accepted(io._admit(_request(robot="first_init", instance="first_init")))

    decision = io._admit(_request(robot="second_init", instance="second_init"))

    assert "stands outside a robot copy" in _refused(decision, FailureKind.PRECONDITION_FAILED)
    assert _accepted(io._admit(_request(robot="bravo", instance="bravo_init_inst")))


def test_a_copy_re_registering_its_own_robot_is_admitted():
    """Its initializer died and came back: the same instance attaching the
    robot it stands is accepted, and the robot is never stood again."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    io._robots.stand("alpha")

    decision = io._admit(_request())

    assert _accepted(decision)
    assert list(io._robots.standing()) == ["alpha"], "one entity, not two"
    assert io._handover("alpha").is_set() is False, "the new goal's own signal is fresh"


def test_a_re_registration_of_a_robot_that_still_joins_is_busy_until_it_stands():
    """The robot the caller attached has not stood yet: a second goal for it
    is refused with `busy`, and the first goal goes on. Once the robot
    stands, the same goal takes it over."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    decision = io._admit(_request())
    assert "already joining 'alpha'" in _refused(decision, FailureKind.BUSY)
    io._robots.stand("alpha")
    assert _accepted(io._admit(_request()))


def test_a_robot_that_joins_keeps_its_name_from_another_caller():
    """Only the caller's own robot is `busy` while it joins: once it stands,
    the name stays its own, so another caller is refused for good."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    decision = io._admit(_request(instance="other_init_inst"))
    assert "already stands as 'alpha'" in _refused(decision, FailureKind.PRECONDITION_FAILED)


def test_a_re_registration_naming_another_model_is_refused():
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    io._robots.stand("alpha")
    decision = io._admit(_request(model="so101"))
    assert "stands 'alpha' as openarm_v2" in _refused(decision, FailureKind.PRECONDITION_FAILED)


def _built(pair_grace_s: float = PAIR_GRACE_S) -> RobotsIO:
    """A RobotsIO built the way the launch builds it, so the order its parts
    are given in is the order it reads them."""
    return RobotsIO(
        None,
        asyncio.new_event_loop(),
        MODELS,
        Registry(),
        World(renders=False),
        Edits(),
        _topics(held_by=Mock()),
        pair_grace_s,
    )


def test_a_robots_io_reads_each_part_as_the_launch_gives_it():
    """Its registry and its scene are two arguments of one type each, and a
    launch passes them positionally: swapped, the engine reads every robot
    off the scene and every spot off the registry."""
    io = _built()

    assert isinstance(io._robots, Registry)
    assert isinstance(io._world, World)
    assert io._models is MODELS


def test_a_pair_grace_time_no_robot_can_keep_is_refused_as_the_engine_is_built():
    """The pair grace time is how long a robot whose pairs are gone stays, so
    one that is zero or below takes every robot out as it stands."""
    with pytest.raises(ValueError, match="robot_pair_grace_ms must be positive"):
        _built(pair_grace_s=0.0)


class _Pairs:
    """What each robot holds on the slots of the limbs and of the base, as
    the engine reads its pairs, the setpoints each reading drops of the bases
    whose pair is gone, and the cameras and lidars each robot offers."""

    def __init__(self, held: dict) -> None:
        self.held = dict(held)
        self.setpoints = Mock(spec=["keep_paired_bases", "forget"])
        self.offer_sensors = AsyncMock()
        self.withdraw_sensors = Mock()

    def held_by(self, robot: str) -> Held:
        return self.held.get(robot, Held())


def _caller(robot: str) -> Caller:
    return Caller(core_node="sim16", instance_id=f"{robot}_init_inst")


def _io_at(
    now_s: float, held: Held, model: str = "openarm_v2", reached_s: Optional[float] = 0.0
) -> RobotsIO:
    """A RobotsIO whose robot `alpha` of `model` holds `held`, read at `now_s`
    with the pair grace time this scene gives. Its pair grace time runs from
    `reached_s`, when a limb or its base first reached it, and not at all when that is
    None."""
    return _fleet_io_at(now_s, {"alpha": (model, held)}, reached_s)


def _fleet_io_at(now_s: float, fleet: dict, reached_s: Optional[float] = 0.0) -> RobotsIO:
    """A RobotsIO whose robots, each given as name: (model, what it holds),
    are read at `now_s` with the pair grace time this scene gives. Their pair
    grace times run from `reached_s`, when a limb or a base first reached each, and not
    at all when that is None."""
    io = _robots_io()
    for name, (model, _held) in fleet.items():
        io._robots.admit(name, _known(model).entry, _caller(name))
        if reached_s is not None:
            io._robots.note_driven_part_reached(name, reached_s)
    io._loop = SimpleNamespace(time=lambda: now_s)
    io._io = _Pairs({name: held for name, (_model, held) in fleet.items()})
    io._pair_grace_s = PAIR_GRACE_S
    return io


class _Answers:
    """The answers a goal context takes, and why it received its cancel
    signal: "caller" unless a test says otherwise."""

    def __init__(self, cause: str = "caller"):
        self.answers = []
        self.cause = cause

    def cancel_cause(self):
        return self.cause

    def cancel_reason(self):
        return CANCEL_REASONS.get(self.cause)

    async def complete(self):
        self.answers.append(("completed",))

    async def fail(self, kind, message):
        self.answers.append(("failed", kind, message))

    async def complete_cancelled(self, reason):
        self.answers.append(("cancelled", reason))


def _done(result=None) -> concurrent.futures.Future:
    """A change the thread that steps the scene has already made."""
    future: concurrent.futures.Future = concurrent.futures.Future()
    future.set_result(result)
    return future


def _ending_io() -> RobotsIO:
    io = _robots_io()
    io._edits = Mock(spec=["submit"])
    io._edits.submit.return_value = _done()
    io._io = _topics()
    io._promises["alpha"] = _promised()
    return io


class _Goal(_Answers):
    """A goal context carrying `request`, whose holder never cancels."""

    def __init__(self, request):
        super().__init__()
        self._request = request

    def request(self):
        return self._request

    async def cancel_signal(self):
        await asyncio.Event().wait()


@pytest.mark.parametrize("model", ["openarm_v2", "so101"])
def test_a_scene_that_cannot_stand_the_robot_answers_its_own_goal(model):
    """The stand runs on the thread that steps the scene; a scene that
    cannot take the robot says so on that robot's goal, and its name goes
    back."""
    io = _robots_io()
    io._io = _topics()
    io._robots.admit("alpha", _known(model).entry, CALLER)
    io._promises["alpha"] = _promised(model)
    refused: concurrent.futures.Future = concurrent.futures.Future()
    refused.set_exception(RuntimeError("the test scene stands nothing"))
    io._edits = Mock(spec=["submit"])
    io._edits.submit.return_value = refused
    goal = _Goal(_request(model=model))

    asyncio.run(io._stay(goal))

    io._edits.submit.assert_called_once()
    assert goal.answers == [
        ("failed", FailureKind.ATTEMPT_FAILED, "the scene could not stand the robot: the test scene stands nothing")
    ]
    assert io._robots.of_name("alpha") is None, "the name goes back"
    assert "alpha" not in io._promises, "and so does its spot"


def test_standing_a_robot_composes_the_scene_around_it_and_takes_it_back_out_on_a_refusal():
    """The scene is let go of, changed and taken up again, and a scene that
    will not compile leaves the robots that were standing where they were."""
    io = _robots_io()
    io._io = _topics()
    io._robots = Mock(spec=["renew", "release", "stand"])
    composed = []
    io.binds_with(lambda: composed.append("rebind"), lambda: composed.append("unbind"))
    known = _known("openarm_v2")

    io.stand("alpha", known, placement_at(0.0))

    assert composed == ["unbind", "rebind"]
    assert [robot.instance for robot in io._world.robots()] == ["alpha"]

    def refuse():
        raise RuntimeError("this scene compiles nothing")

    io.binds_with(refuse, lambda: composed.append("unbind"))
    with pytest.raises(RuntimeError, match="this scene compiles nothing"):
        io.stand("charlo", known, placement_at(3.0))

    assert [robot.instance for robot in io._world.robots()] == ["alpha"], "the fleet is unchanged"


def test_taking_a_robot_out_composes_the_scene_around_the_ones_that_remain():
    io = _robots_io()
    io._io = _topics()
    io._robots = Mock(spec=["renew", "release", "stand"])
    composed = []
    io.binds_with(lambda: composed.append("rebind"), lambda: composed.append("unbind"))
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))
    composed.clear()

    io.unstand("alpha")

    assert composed == ["unbind", "rebind"]
    assert io._world.robots() == []
    io._io.setpoints.forget.assert_called_once_with("alpha")


class _Unreachable(_Answers):
    """A goal context whose holder cannot be told anything."""

    async def publish_feedback(self, standing):
        raise RuntimeError("the holder is away")


def test_a_robot_whose_holder_cannot_be_told_it_stands_is_taken_out():
    io = _ending_io()
    goal = _Unreachable()

    assert asyncio.run(io._standing(goal, "alpha")) is False

    io._edits.submit.assert_called_once()
    assert "alpha" not in io._promises
    assert goal.answers == [
        (
            "failed",
            FailureKind.RESOURCE_UNAVAILABLE,
            "the robot's holder could not be told it stands: the holder is away",
        )
    ]


def test_a_stay_ending_with_the_engine_asks_nothing_of_the_stopping_scene():
    io = _ending_io()
    io._robots = Mock(spec=["release"])
    goal = _Answers()

    asyncio.run(io._take_out(goal, "alpha", Ending.STOPPED, "the engine stopped"))

    io._edits.submit.assert_not_called()
    io._robots.release.assert_called_once_with("alpha")
    assert "alpha" not in io._promises
    assert goal.answers == [("failed", FailureKind.RESOURCE_UNAVAILABLE, "the engine stopped")]


def test_a_stay_that_lapsed_takes_the_robot_out_of_the_scene_first():
    io = _ending_io()
    goal = _Answers()

    asyncio.run(
        io._take_out(goal, "alpha", Ending.LAPSED, "its pairs were gone for the pair grace time")
    )

    io._edits.submit.assert_called_once()
    assert "alpha" not in io._promises
    assert goal.answers == [
        ("failed", FailureKind.RESOURCE_UNAVAILABLE, "its pairs were gone for the pair grace time")
    ]


class TestPairGrace:
    def test_a_robot_holding_its_models_pairs_keeps_its_place_however_stale_its_pair_grace_time(
        self,
    ):
        """The watcher's tick starts a pair grace time again from the pairs
        it reads, and a node loop too busy to run it leaves the pair grace
        time stale: a robot still holding its pairs is not taken out for
        that."""
        io = _io_at(now_s=10.0, held=OPENARM_LIMBS)
        robot = io._robots.of_name("alpha")

        assert io._lapse(robot) is None
        assert robot.last_paired_s == 10.0

    def test_a_robot_holding_no_pair_for_the_pair_grace_time_lapses(self):
        io = _io_at(now_s=10.0, held=Held())

        assert io._lapse(io._robots.of_name("alpha")) == (
            f"this robot held no pair for {PAIR_GRACE}"
        )

    def test_a_robot_whose_limbs_left_keeps_its_place_for_the_pair_grace_time(self):
        io = _io_at(now_s=PAIR_GRACE_S, held=Held())
        robot = io._robots.of_name("alpha")

        assert io._lapse(robot) is None
        assert robot.last_paired_s == 0.0, (
            "a pair grace time still running is not one started again"
        )

    def test_a_robot_no_limb_reached_keeps_its_place_however_long_its_nodes_take(self):
        """Its stay is its goal's until a limb reaches it, so a backbone slow
        to come up finds the robot standing."""
        io = _io_at(now_s=1_000_000.0, held=Held(), reached_s=None)
        robot = io._robots.of_name("alpha")

        assert io._lapse(robot) is None
        assert robot.last_paired_s is None

    def test_the_first_limb_to_reach_a_robot_starts_its_pair_grace_time(self):
        """Limbs of another model reach it: not its own, so from their
        arrival on it has the pair grace time to be paired as its model."""
        io = _io_at(now_s=10.0, held=OPENARM_LIMBS, model="so101", reached_s=None)
        robot = io._robots.of_name("alpha")

        assert io._lapse(robot) is None
        assert robot.last_paired_s == 10.0
        io._loop = SimpleNamespace(time=lambda: 10.0 + PAIR_GRACE_S + 0.1)
        assert io._lapse(robot).startswith(
            f"this robot's pairs were not its model's for {PAIR_GRACE}"
        )

    def test_a_robot_missing_a_limb_lapses_naming_both_lists(self):
        held = Held(arms=OPENARM_LIMBS.arms, grippers=frozenset({"left_gripper"}))
        io = _io_at(now_s=10.0, held=held)

        assert io._lapse(io._robots.of_name("alpha")) == (
            f"this robot's pairs were not its model's for {PAIR_GRACE}: its pairs name "
            f"arms ['left_arm', 'right_arm'], grippers ['left_gripper'], bases [], and {OPENARM_V2_HAS}"
        )

    def test_a_robot_paired_as_another_model_has_its_stay_ended_naming_both_lists(self):
        """It joined as an SO-101 and its backbone leads an OpenArm's limbs,
        which reached it at 0 s: no pair of its own ever drives it, so its
        pair grace time never starts again."""
        io = _io_at(now_s=10.0, held=OPENARM_LIMBS, model="so101")
        # The pair grace time is read at once instead of after a share of it.
        io._pair_grace_check_period = lambda: 0.0
        io._stopping = asyncio.Event()
        goal = _Goal(_request(model="so101"))

        ending, why = asyncio.run(io._watch(goal, "alpha", io._handover("alpha")))

        assert ending is Ending.LAPSED
        assert why == (
            f"this robot's pairs were not its model's for {PAIR_GRACE}: its pairs name "
            "arms ['left_arm', 'right_arm'], grippers ['left_gripper', 'right_gripper'], "
            f"bases [], and {SO101_HAS}"
        )
        assert io._robots.of_name("alpha").last_paired_s == 0.0

    @pytest.mark.parametrize(
        ("model", "held", "renewed_s"),
        [
            ("openarm_v2", OPENARM_LIMBS, 10.0),
            ("so101", SO101_LIMBS, 10.0),
            ("so101", OPENARM_LIMBS, 0.0),
            ("openarm_v2", Held(arms=OPENARM_LIMBS.arms), 0.0),
            ("openarm_v2", Held(), 0.0),
            ("botshare_base", Held(bases=frozenset({"base"})), 10.0),
            ("botshare_base", Held(), 0.0),
        ],
    )
    def test_the_watcher_restarts_a_pair_grace_time_only_while_the_pairs_are_the_models(
        self, model, held, renewed_s
    ):
        io = _io_at(now_s=10.0, held=held, model=model)

        async def one_tick() -> None:
            watcher = asyncio.create_task(io._watch_pairs())
            # One turn of the loop runs the watcher up to the pause between
            # two ticks.
            await asyncio.sleep(0)
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

        asyncio.run(one_tick())

        assert io._robots.of_name("alpha").last_paired_s == renewed_s
        assert io._io.setpoints.keep_paired_bases.call_count == 1, (
            "each reading drops the setpoints of bases whose pair is gone"
        )


class TestAFleetsPairGraceTimes:
    """Every robot of a fleet holds its own pairs on the slots this engine
    declares for arms, grippers and bases, so each one's pair grace time and
    each one's readiness is read off its own."""

    def test_each_robot_is_held_to_its_own_model(self):
        """An SO-101 stands beside an OpenArm on the same slots. Each holds
        its own model's limbs, and neither is asked for the other's."""
        io = _fleet_io_at(
            now_s=10.0,
            fleet={"alpha": ("openarm_v2", OPENARM_LIMBS), "charlo": ("so101", SO101_LIMBS)},
        )

        for name in ("alpha", "charlo"):
            robot = io._robots.of_name(name)
            assert io._lapse(robot) is None
            assert robot.last_paired_s == 10.0

    def test_one_robots_mismatch_ends_its_own_stay_and_no_others(self):
        """The SO-101's backbone leads an OpenArm's limbs, so its pair grace
        time runs out while the OpenArm beside it keeps its place."""
        io = _fleet_io_at(
            now_s=10.0,
            fleet={"alpha": ("openarm_v2", OPENARM_LIMBS), "charlo": ("so101", OPENARM_LIMBS)},
        )

        assert io._lapse(io._robots.of_name("charlo")) is not None
        assert io._lapse(io._robots.of_name("alpha")) is None

    def test_each_pair_grace_time_is_read_off_its_own_robots_pairs(self):
        """Reading one robot's pair grace time starts that robot's again and
        no other's."""
        io = _fleet_io_at(
            now_s=10.0,
            fleet={
                "alpha": ("openarm_v2", OPENARM_LIMBS),
                "bravo": ("openarm_v2", Held(arms=OPENARM_LIMBS.arms)),
            },
        )

        io._lapse(io._robots.of_name("alpha"))

        renewed = {robot.name: robot.last_paired_s for robot in io._robots.robots()}
        assert renewed == {"alpha": 10.0, "bravo": 0.0}

    def test_the_watcher_restarts_each_pair_grace_time_only_while_its_own_pairs_are_its_models(
        self,
    ):
        """The watcher reads every robot on one tick, and a robot's pair
        grace time starts again on that tick only while its own pairs are the
        ones its model asks for: one robot holding its limbs starts nobody
        else's pair grace time again."""
        io = _fleet_io_at(
            now_s=10.0,
            fleet={
                "alpha": ("openarm_v2", OPENARM_LIMBS),
                "bravo": ("openarm_v2", Held(arms=OPENARM_LIMBS.arms)),
                "charlo": ("so101", SO101_LIMBS),
                "delta": ("so101", OPENARM_LIMBS),
                "echo": ("openarm_v1", Held()),
            },
        )

        async def one_tick() -> None:
            watcher = asyncio.create_task(io._watch_pairs())
            # One turn of the loop runs the watcher up to the pause between
            # two ticks.
            await asyncio.sleep(0)
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

        asyncio.run(one_tick())

        renewed = {robot.name: robot.last_paired_s for robot in io._robots.robots()}
        assert renewed == {
            "alpha": 10.0,
            "bravo": 0.0,
            "charlo": 10.0,
            "delta": 0.0,
            "echo": 0.0,
        }

    def test_each_robot_is_ready_on_its_own_pairs(self):
        """Readiness answers for the robot its caller runs, so a robot whose
        limbs are all held is ready beside one whose are not."""
        io = _fleet_io_at(
            now_s=10.0,
            fleet={"alpha": ("openarm_v2", OPENARM_LIMBS), "bravo": ("openarm_v2", Held())},
        )
        for name in ("alpha", "bravo"):
            io._robots.stand(name)

        assert self._ready(io, "alpha") is True
        assert self._ready(io, "bravo") is False

    @staticmethod
    def _ready(io: RobotsIO, robot: str) -> bool:
        caller = _caller(robot)
        request = SimpleNamespace(core_node=caller.core_node, instance_id=caller.instance_id)
        return io._ready(request).ready


class _Leaving(_Answers):
    """A goal whose holder lets go the moment the stay waits on it."""

    def __init__(self, cause: str = "caller"):
        super().__init__(cause)
        self.let_go = asyncio.Event()

    def request(self):
        return _request()

    async def publish_feedback(self, standing):
        return None

    async def cancel_signal(self):
        await self.let_go.wait()


class _Withdrawing(_Answers):
    """A goal whose holder lets go while its robot still waits for the
    thread that steps the scene."""

    def request(self):
        return _request()

    async def cancel_signal(self):
        return None


def _standing_io() -> RobotsIO:
    """A RobotsIO with a robot admitted and its stand still waiting."""
    io = _robots_io()
    io._edits = Edits()
    io._io = _topics()
    io._robots.admit("alpha", _known("openarm_v2").entry, CALLER)
    io._promises["alpha"] = _promised()
    io._admitted = None
    return io


def test_a_robot_that_left_before_it_stood_gives_back_its_name_and_its_spot():
    """Its stand still waits for the thread that steps the scene, so the
    stand is withdrawn: nothing stood, the next copy takes the name, and the
    goal ends cancelled for the cause of its cancel."""
    io = _standing_io()
    goal = _Withdrawing()

    stood = asyncio.run(io._stand(goal, "alpha", "openarm_v2"))

    assert stood is False
    assert io._robots.of_name("alpha") is None
    assert io._promises == {}
    assert goal.answers == [("cancelled", CANCELLED_BY_ITS_CALLER)]


def test_a_robot_the_scene_refused_gives_back_its_name_and_its_spot():
    """The scene answered the stand with why it will not take the robot, so
    what the admission held goes back with the answer."""
    io = _standing_io()
    io.binds_with(lambda: None, lambda: None)
    io._world.add("alpha", _known("openarm_v2"), placement_at(0.0))
    goal = _Goal(_request())

    async def stand_and_drain():
        standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
        await asyncio.sleep(0)
        io._edits.drain()
        return await standing

    assert asyncio.run(stand_and_drain()) is False
    assert io._robots.of_name("alpha") is None
    assert io._promises == {}
    ((outcome, kind, message),) = goal.answers
    assert (outcome, kind) == ("failed", FailureKind.ATTEMPT_FAILED)
    assert "the scene could not stand the robot" in message


async def _stood(io: RobotsIO, goal) -> bool:
    """Whether the robot of `goal` stands, the thread that steps the scene
    taking up each change as it comes."""
    io.binds_with(lambda: None, lambda: None)
    standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
    while not standing.done():
        await asyncio.sleep(0)
        io._edits.drain()
    return await standing


def test_a_robot_that_stood_is_recorded_as_standing():
    """What marks it standing is what tells a copy re-registering that its
    own robot is there to be handed over."""
    io = _standing_io()

    assert asyncio.run(_stood(io, _Goal(_request()))) is True
    assert io._robots.of_name("alpha").standing()


def test_a_robot_offers_its_cameras_and_lidars_in_the_scene_before_it_is_said_to_stand():
    """The links of a copy that joins are judged once its robot is reported
    to stand, so its cameras and lidars are offered by then."""
    io = _standing_io()
    found = []

    async def offer(robot):
        found.append(
            (robot.name, [stands.instance for stands in io._world.robots()], robot.standing())
        )

    io._io.offer_sensors = offer

    assert asyncio.run(_stood(io, _Goal(_request()))) is True
    assert found == [("alpha", ["alpha"], False)]
    io._io.withdraw_sensors.assert_not_called()


def test_a_robot_whose_cameras_and_lidars_cannot_be_offered_is_taken_out():
    io = _standing_io()
    robot = io._robots.of_name("alpha")
    io._io.offer_sensors.side_effect = RuntimeError("the daemon is away")
    goal = _Goal(_request())

    assert asyncio.run(_stood(io, goal)) is False

    assert goal.answers == [
        (
            "failed",
            FailureKind.RESOURCE_UNAVAILABLE,
            "the robot's cameras and lidars could not be offered: the daemon is away",
        )
    ]
    assert io._robots.of_name("alpha") is None
    assert io._world.robots() == []
    assert io._promises == {}
    assert io._io.withdraw_sensors.call_args_list == [call(robot)]


@pytest.mark.parametrize(
    ("ending", "withdrawn"),
    [
        (Ending.LEFT, True),
        (Ending.LAPSED, True),
        (Ending.FAILED, True),
        (Ending.HANDED_OVER, False),
        (Ending.STOPPED, False),
    ],
)
def test_the_cameras_and_lidars_of_a_robot_go_as_it_leaves_the_scene(ending, withdrawn):
    """A robot handed over stays where it stands, so what reads its sensors
    reads on. An engine that stops ends every endpoint of its own."""
    io = _ending_io()
    io._robots.admit("alpha", _known("openarm_v2").entry, CALLER)
    robot = io._robots.of_name("alpha")

    asyncio.run(io._take_out(_Answers(), "alpha", ending, "why"))

    assert io._io.withdraw_sensors.call_args_list == ([call(robot)] if withdrawn else [])


def test_a_stopping_engine_ends_every_stay_and_every_loop():
    """A robot whose engine is going down is told so on its own goal, and
    nothing of this engine is left running behind it."""
    io = _robots_io()
    io._stopping = asyncio.Event()

    async def run_and_stop():
        io._tasks = [asyncio.create_task(asyncio.Event().wait())]
        io._stays = {asyncio.create_task(asyncio.Event().wait())}
        watched = list(io._tasks) + list(io._stays)
        await io.stop()
        return watched

    watched = asyncio.run(run_and_stop())

    assert io._stopping.is_set()
    assert all(task.cancelled() for task in watched)


class TestHowOftenAStayChecksItsPairGrace:
    """A stay wakes on a share of its pair grace time so a robot whose pairs
    are gone leaves within it, and no faster than the floor, because every wake is a
    turn of the node loop the whole engine shares."""

    def test_the_period_is_a_share_of_the_pair_grace_time(self):
        io = _robots_io()
        io._pair_grace_s = 8.0

        assert io._pair_grace_check_period() == 8.0 * 0.25

    def test_a_short_pair_grace_time_is_checked_no_faster_than_the_floor(self):
        """`robot_pair_grace_ms` takes any positive number, and a pair grace
        time of one millisecond would wake the node loop a thousand times a
        second."""
        io = _robots_io()
        io._pair_grace_s = 0.001

        assert io._pair_grace_check_period() == 0.05

    def test_every_pair_grace_time_is_checked_inside_itself(self):
        io = _robots_io()
        for pair_grace_s in (0.001, 0.05, 1.0, 8.0, 600.0):
            io._pair_grace_s = pair_grace_s
            assert 0.0 < io._pair_grace_check_period()
            assert io._pair_grace_check_period() <= max(pair_grace_s, 0.05)


def test_forgetting_a_robot_drops_its_spot_its_signal_and_its_setpoints():
    """What a robot's joining held is a spot promised and a signal its own
    goal waits on, and a name given back leaves neither behind, nor what the
    robot commanded: a robot joining again under its name drives nothing
    until its own leaders send."""
    io = _robots_io()
    io._promises["alpha"] = _promised()
    io._handover("alpha")

    io._forget("alpha")

    assert io._promises == {}
    assert io._handovers == {}
    io._io.setpoints.forget.assert_called_once_with("alpha")


class TestHowAStayEnds:
    """A stay waits for one of the ways it can end and says which it was.
    Every one of them answers the goal differently, and the answer is what
    the copy holding the robot reads."""

    @staticmethod
    def _watching() -> RobotsIO:
        io = _fleet_io_at(now_s=0.0, fleet={"alpha": ("openarm_v2", OPENARM_LIMBS)})
        io._stopping = asyncio.Event()
        return io

    def test_a_robot_handed_over_ends_its_stay_where_it_stands(self):
        """The signal the goal taking the robot over sets is what this stay
        is waiting on."""
        io = self._watching()
        handover = io._handover("alpha")
        handover.set()

        ending, why = asyncio.run(io._watch(_Leaving(), "alpha", handover))

        assert ending is Ending.HANDED_OVER
        assert why == HANDED_OVER

    @pytest.mark.parametrize(
        ("cause", "reason"),
        [("caller", CANCELLED_BY_ITS_CALLER), ("sender_gone", "its sender is gone")],
    )
    def test_a_holder_that_lets_go_ends_its_stay_for_the_cause_of_its_cancel(self, cause, reason):
        """`peppy stack remove` cancels the goal, which is how a copy takes
        its robot out of the scene. An initializer that is gone for longer
        than the sender grace cancels it too."""
        io = self._watching()
        goal = _Leaving(cause)

        async def let_go():
            goal.let_go.set()
            return await io._watch(goal, "alpha", io._handover("alpha"))

        ending, why = asyncio.run(let_go())

        assert ending is Ending.LEFT
        assert why == reason

    def test_a_stopping_engine_ends_every_stay(self):
        io = self._watching()
        io._stopping.set()
        io._pair_grace_check_period = lambda: 0.0

        ending, why = asyncio.run(io._watch(_Leaving(), "alpha", io._handover("alpha")))

        assert ending is Ending.STOPPED
        assert why == "the engine stopped"

    def test_a_name_given_back_under_a_stay_ends_it(self):
        """Whatever gave the name back took the robot with it, so the stay
        has nothing left to watch."""
        io = self._watching()
        io._robots.release("alpha")
        io._pair_grace_check_period = lambda: 0.0

        ending, why = asyncio.run(io._watch(_Leaving(), "alpha", io._handover("alpha")))

        assert ending is Ending.STOPPED
        assert why == "the name was given back"

    def test_a_stay_that_ends_leaves_nothing_waiting_behind_it(self):
        """Its two waiters are a task each, and a stay that ends without
        them leaks one per robot that ever stood."""
        io = self._watching()
        handover = io._handover("alpha")
        handover.set()

        async def watch_and_count():
            await io._watch(_Leaving(), "alpha", handover)
            await asyncio.sleep(0)
            watching = asyncio.current_task()
            return [
                task for task in asyncio.all_tasks() if task is not watching and not task.done()
            ]

        assert asyncio.run(watch_and_count()) == []


def test_a_robot_that_left_is_taken_out_and_answered_as_cancelled():
    """A goal its holder cancelled ends cancelled, which is what tells the
    copy its robot left because it asked."""
    io = _ending_io()
    goal = _Answers()

    asyncio.run(io._take_out(goal, "alpha", Ending.LEFT, CANCELLED_BY_ITS_CALLER))

    io._edits.submit.assert_called_once()
    assert goal.answers == [("cancelled", CANCELLED_BY_ITS_CALLER)]


def test_a_robot_that_lapsed_fails_its_goal_as_gone():
    """The engine took the robot out for a reason of its own: its goal fails
    with `resource_unavailable`, and the message says why."""
    io = _ending_io()
    goal = _Answers()

    asyncio.run(io._take_out(goal, "alpha", Ending.LAPSED, "its pairs were not its model's"))

    assert goal.answers == [
        ("failed", FailureKind.RESOURCE_UNAVAILABLE, "its pairs were not its model's")
    ]


def test_a_robot_whose_pairs_lapsed_on_its_watch_fails_its_goal_naming_its_pairs():
    """A stay whose pair grace time ran out takes its robot out of the scene,
    and the failed goal says that it held no pair."""
    io = _io_at(now_s=10.0, held=Held())
    io._robots.stand("alpha")
    io._pair_grace_check_period = lambda: 0.0
    io._stopping = asyncio.Event()
    io._edits = Mock(spec=["submit"])
    io._edits.submit.return_value = _done()
    io._io = _topics(held_by=Mock(return_value=Held()))
    goal = _Hosting()

    asyncio.run(io._stay(goal))

    io._edits.submit.assert_called_once()
    assert io._robots.of_name("alpha") is None
    assert goal.answers == [
        (
            "failed",
            FailureKind.RESOURCE_UNAVAILABLE,
            f"this robot held no pair for {PAIR_GRACE}",
        )
    ]


class TestReadiness:
    @staticmethod
    def _ready(held: Held, model: str = "openarm_v2", standing: bool = True, caller: Caller = CALLER) -> bool:
        io = _io_at(now_s=1.0, held=held, model=model)
        if standing:
            io._robots.stand("alpha")
        request = SimpleNamespace(core_node=caller.core_node, instance_id=caller.instance_id)
        return io._ready(request).ready

    def test_a_robot_holding_every_limb_is_ready(self):
        assert self._ready(OPENARM_LIMBS)

    def test_a_robot_missing_one_limb_is_never_ready(self):
        for missing in ("left_arm", "right_arm"):
            assert not self._ready(Held(arms=OPENARM_LIMBS.arms - {missing}, grippers=OPENARM_LIMBS.grippers))
        for missing in ("left_gripper", "right_gripper"):
            assert not self._ready(Held(arms=OPENARM_LIMBS.arms, grippers=OPENARM_LIMBS.grippers - {missing}))

    def test_a_one_arm_so101_is_ready_with_its_arm_and_its_gripper(self):
        assert self._ready(SO101_LIMBS, model="so101")
        assert not self._ready(Held(arms=SO101_LIMBS.arms), model="so101")
        assert not self._ready(Held(grippers=SO101_LIMBS.grippers), model="so101")

    def test_limbs_of_another_model_make_no_robot_ready(self):
        assert not self._ready(OPENARM_LIMBS, model="so101")
        assert not self._ready(SO101_LIMBS, model="openarm_v2")

    def test_a_base_is_ready_once_its_base_is_paired(self):
        assert self._ready(Held(bases=frozenset({"base"})), model="botshare_base")
        assert not self._ready(Held(), model="botshare_base")
        assert not self._ready(SO101_LIMBS, model="botshare_base")

    def test_a_robot_the_scene_has_not_stood_yet_is_not_ready(self):
        assert not self._ready(OPENARM_LIMBS, standing=False)

    def test_an_instance_with_no_robot_in_the_scene_is_not_ready(self):
        stranger = Caller(core_node="sim16", instance_id="bravo_init_inst")
        assert not self._ready(OPENARM_LIMBS, caller=stranger)


def test_a_goal_handed_over_leaves_its_robot_standing():
    """A copy whose initializer came back takes its own robot over: the goal
    that hosted it ends cancelled without asking the scene for anything."""
    io = _ending_io()
    goal = _Answers()

    asyncio.run(io._take_out(goal, "alpha", Ending.HANDED_OVER, HANDED_OVER))

    io._edits.submit.assert_not_called()
    assert goal.answers == [("cancelled", HANDED_OVER)]


@pytest.mark.parametrize("change", ["stand", "unstand"])
def test_a_scene_that_will_not_let_go_is_taken_up_again(change):
    """Letting go of the scene is part of the change that asked for it, so a
    scene that will not let go leaves the engine holding one it can step."""
    io = _robots_io()
    io._io = _topics()
    composed = []

    def refuse_to_let_go():
        composed.append("unbind refused")
        raise RuntimeError("this scene will not let go")

    io.binds_with(lambda: None, lambda: None)
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))
    composed.clear()
    io.binds_with(lambda: composed.append("rebind"), refuse_to_let_go)

    with pytest.raises(RuntimeError, match="this scene will not let go"):
        if change == "stand":
            io.stand("bravo", _known("openarm_v2"), placement_at(3.0))
        else:
            io.unstand("alpha")

    assert composed == ["unbind refused", "rebind"]


def test_a_stand_that_cannot_compose_the_scene_puts_the_previous_one_back():
    """The scene is let go of before it is changed, so a robot the scene will
    not take leaves the robots that were standing stepping as they were."""
    io = _robots_io()
    io._io = _topics()
    io._robots = Mock(spec=["renew", "release", "stand"])
    composed = []
    refusals = iter([RuntimeError("this scene compiles nothing")])

    def rebind():
        refusal = next(refusals, None)
        composed.append("refused" if refusal else "rebind")
        if refusal:
            raise refusal

    io.binds_with(lambda: None, lambda: composed.append("unbind"))
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))
    composed.clear()
    io.binds_with(rebind, lambda: composed.append("unbind"))

    with pytest.raises(RuntimeError, match="this scene compiles nothing"):
        io.stand("charlo", _known("openarm_v2"), placement_at(3.0))

    # The scene was composed again without the robot that could not join.
    assert composed == ["unbind", "refused", "rebind"]
    assert [robot.instance for robot in io._world.robots()] == ["alpha"]


def test_a_copy_that_comes_straight_back_keeps_the_spot_it_was_promised():
    """Taking a robot out gives its name back while the scene is composed
    again, so the copy is admitted inside that window: what its own goal was
    promised must survive the goal that is leaving."""
    io = _ending_io()
    goal = _Answers()
    promised = _promised(placement=placement_at(1.5))

    def admit_the_copy_again(_change):
        # The copy is admitted while the take-out waits for the thread that
        # steps the scene, and is promised a spot of its own.
        io._promises["alpha"] = promised
        return _done()

    io._edits.submit = admit_the_copy_again

    asyncio.run(io._take_out(goal, "alpha", Ending.LEFT, CANCELLED_BY_ITS_CALLER))

    assert io._promises["alpha"] == promised


def test_a_copy_that_comes_straight_back_is_stood_afresh():
    """Taking a robot out waits for the thread that steps the scene, which is
    a whole scene composed and compiled. A copy admitted inside that window
    decides what happens to it by what it finds: a name still taken is its
    own robot to be handed over, and this robot is already on its way out, so
    everything its joining held goes back before the scene is asked."""
    io = _ending_io()
    io._robots.admit("alpha", _known("openarm_v2").entry, CALLER)
    held_when_the_scene_was_asked = []

    def take_the_robot_out(_change):
        held_when_the_scene_was_asked.append(io._robots.of_name("alpha"))
        return _done()

    io._edits.submit = take_the_robot_out

    asyncio.run(io._take_out(_Answers(), "alpha", Ending.LEFT, CANCELLED_BY_ITS_CALLER))

    assert held_when_the_scene_was_asked == [None]
    assert io._promises == {}


def test_a_name_carrying_the_scene_separator_is_refused_without_touching_the_scene():
    """Every name a robot answers to in the scene is its own name and that
    separator. The refusal comes with the admission, so no robot standing is
    torn down and composed again for a name the scene was never going to
    carry."""
    io = _robots_io()
    composed = []
    io.binds_with(lambda: composed.append("rebind"), lambda: composed.append("unbind"))

    decision = io._admit(_request(robot="left/arm"))

    assert "peppy stack join LAUNCHER -i left_arm" in _refused(decision, FailureKind.REJECTED)
    assert composed == []
    assert io._world.robots() == []


def test_a_spot_a_robot_stands_on_is_refused_naming_that_robot():
    """A robot standing on the spot is named as standing, where a copy only
    promised it is named as about to."""
    io = _robots_io()
    io.binds_with(lambda: None, lambda: None)
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))

    decision = io._admit(
        _request(
            robot="charlo",
            instance="charlo_init_inst",
            placement=_asks_for((0.1, 0.0, 0.0)),
        )
    )

    assert "'alpha' stands within 1.5 m" in _refused(decision, FailureKind.PRECONDITION_FAILED)


def test_a_copy_that_comes_straight_back_takes_the_spot_it_had():
    """Its name went back when its stay ended, so the robot still standing
    under that name is on its way out: the spot it stands on is the one the
    copy is coming back to, and nothing else may be told to move for it."""
    io = _robots_io()
    io.binds_with(lambda: None, lambda: None)
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))

    # The take-out gave the name back; the robot has yet to leave the scene.
    asked_again = io._admit(_request(instance="alpha_init_2"))
    io._forget("alpha")
    io._robots.release("alpha")
    where_it_stands = io._admit(
        _request(
            instance="alpha_init_3",
            placement=_asks_for(),
        )
    )

    assert _accepted(asked_again)
    assert _accepted(where_it_stands)
    assert io._promises["alpha"].placement == placement_at(0.0)


def test_a_goal_that_never_reached_its_stay_gives_back_what_it_reserved():
    """A goal is accepted on a hop of its own after this engine has answered
    for it, and a robot with no stay has nothing watching its pair grace
    time."""
    io = _robots_io()

    assert _accepted(io._admit(_request()))
    io._withdraw()

    assert io._robots.of_name("alpha") is None
    assert io._promises == {}
    # A copy coming after it is admitted, under the name and on the spot.
    assert _accepted(io._admit(_request(instance="alpha_init_2")))


def test_withdrawing_again_leaves_the_copy_that_took_the_name_alone():
    """Serving the attaches withdraws whenever it fails and goes back to
    waiting, so it withdraws again having admitted nothing in between. One
    admission is given back once: the name is the next copy's by then."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    io._withdraw()

    # The name the withdrawal freed is taken by a copy of its own.
    io._robots.admit("alpha", _known("openarm_v2").entry, _caller("alpha_2"))
    io._robots.stand("alpha")
    io._withdraw()

    assert io._robots.of_name("alpha").standing()


def test_a_goal_lost_on_its_way_back_frees_the_name_it_reserved():
    """The engine answers for a goal and the runtime accepts it on a hop of
    its own, which can fail: what the admission reserved is given back by
    the loop that finds the accept unfinished."""
    io = _robots_io()

    class _Lost:
        async def handle_goal_next_request(self, admit):
            admit(_request())
            raise RuntimeError("the peer went away before it was accepted")

    async def serve_once():
        server = asyncio.create_task(io._serve_attach(_Lost()))
        await asyncio.sleep(0)
        server.cancel()

    asyncio.run(serve_once())

    assert io._robots.of_name("alpha") is None
    assert io._promises == {}


class _Hosting(_Answers):
    """A goal whose holder follows its stay and never lets go."""

    def request(self):
        return _request()

    async def publish_feedback(self, standing):
        return None

    async def cancel_signal(self):
        await asyncio.Event().wait()


def test_the_stay_taking_a_robot_over_ends_the_one_hosting_it_and_not_itself():
    """The goal hosting the robot ends where the goal taking it over exists.
    Ending it takes the signal this stay then waits on, so the stay reads
    the one the handover leaves behind and keeps hosting the robot."""
    io = _fleet_io_at(now_s=0.0, fleet={"alpha": ("openarm_v2", OPENARM_LIMBS)})
    io._robots.stand("alpha")
    io._stopping = asyncio.Event()
    hosted = io._handover("alpha")
    goal = _Hosting()

    async def take_over() -> tuple:
        stay = asyncio.create_task(io._stay(goal))
        # Enough turns for the stay to end the goal it took the robot from
        # and to settle into watching the robot's pair grace time.
        for _ in range(50):
            await asyncio.sleep(0)
        # What the stay had done by the time it was watching.
        watching = not stay.done(), list(goal.answers)
        stay.cancel()
        await asyncio.gather(stay, return_exceptions=True)
        return watching

    still_hosting, answered = asyncio.run(take_over())

    assert hosted.is_set()
    assert still_hosting
    assert answered == []


def test_adopting_a_robot_reserves_nothing_and_ends_nobody():
    """Admitting an adoption takes nothing and ends nobody: the robot keeps
    the stay hosting it until the stay taking it over exists, so the host it
    has is the one watching its pair grace time throughout."""
    io = _robots_io()
    assert _accepted(io._admit(_request()))
    io._robots.stand("alpha")
    hosted = io._handover("alpha")

    assert _accepted(io._admit(_request()))

    assert io._admitted is None
    assert not hosted.is_set()
    assert io._robots.of_name("alpha") is not None


def test_a_spot_the_robot_coming_back_stands_on_is_its_own():
    """Its name went back when its stay ended and the scene has yet to let
    it go, so the lattice offers it the spot it is standing on."""
    io = _robots_io()
    io.binds_with(lambda: None, lambda: None)
    io.stand("alpha", _known("openarm_v2"), placement_at(0.0))
    world = io._world

    assert world.occupied(placement_at(0.0))
    assert not world.occupied(placement_at(0.0), leaving="alpha")
    assert world.free_spot((), "alpha") == placement_at(0.0)


def test_a_goal_whose_spot_was_taken_back_gives_its_name_back():
    io = _robots_io()
    io._io = _topics()
    io._robots.admit("alpha", _known("openarm_v2").entry, CALLER)
    goal = _Goal(_request())

    asyncio.run(io._stay(goal))

    assert io._robots.of_name("alpha") is None
    assert goal.answers == [
        ("failed", FailureKind.ATTEMPT_FAILED, "the name was given back before the robot stood")
    ]


def test_the_attach_goal_keeps_the_robot_of_a_gone_sender_for_the_pair_grace_time():
    """The sender grace of the attach action is the pair grace time, set
    before the engine serves its first goal: peppy keeps the goal of an
    initializer that is gone for that long before it cancels it, so an
    initializer that comes back within it registers the robot that still
    stands."""
    io = _built(pair_grace_s=PAIR_GRACE_S)

    async def start_and_stop():
        await io.start()
        # One turn of the loop runs the attach loop up to its closed stream.
        await asyncio.sleep(0)
        await io.stop()

    asyncio.run(start_and_stop())

    handle = runtime_fakes.ATTACH_HANDLES[-1]
    assert handle.sender_grace_s == PAIR_GRACE_S
    assert handle.sender_grace_s_when_served == PAIR_GRACE_S


def test_an_initializer_that_comes_back_takes_its_robot_over_and_the_old_goal_ends_cancelled():
    """The first initializer of the copy is gone and its goal still runs, in
    its sender grace. The initializer that comes back attaches the robot
    again: the robot stays where it stands, the old goal ends cancelled with
    the reason the contract gives, and the new goal hosts the robot."""
    io = _fleet_io_at(now_s=0.0, fleet={"alpha": ("openarm_v2", OPENARM_LIMBS)})
    io._robots.stand("alpha")
    io._stopping = asyncio.Event()
    io._edits = Mock(spec=["submit"])
    gone, back = _Hosting(), _Hosting()

    async def come_back() -> tuple:
        first = asyncio.create_task(io._stay(gone))
        # Enough turns for each stay to settle into watching the robot.
        for _ in range(50):
            await asyncio.sleep(0)
        assert _accepted(io._admit(_request()))
        second = asyncio.create_task(io._stay(back))
        for _ in range(50):
            await asyncio.sleep(0)
        hosting = not second.done()
        second.cancel()
        await asyncio.gather(first, second, return_exceptions=True)
        return first.done(), hosting

    first_ended, still_hosting = asyncio.run(come_back())

    assert first_ended
    assert gone.answers == [("cancelled", HANDED_OVER)]
    assert still_hosting
    io._edits.submit.assert_not_called()
    io._io.offer_sensors.assert_not_called()
    io._io.withdraw_sensors.assert_not_called()
