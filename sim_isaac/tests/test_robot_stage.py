"""Standing a robot on the stage, what happens when it cannot be stood, and
how a robot leaves it.

Standing lets go of the stage before it changes it: the views stop reading and
the timeline stops. Whatever the change does, the stage has to be taken up
again, or the robots already on it are frozen for good. A robot stays for as
long as its goal runs, and it is ready as soon as it stands, whether or not
something drives it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock, call

import pytest
import robot_description_py
from sim_robot_core.registry import Caller, Registry

from _world import known, placement_at
import runtime_fakes  # noqa: F401  pylint: disable=W0611  (installs the runtime robots_io imports)
from runtime_fakes import CANCEL_REASONS, FailureKind, robot_topics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from edits import Edits  # noqa: E402  pylint: disable=C0413
from isaac_models import IsaacModels  # noqa: E402  pylint: disable=C0413
from robots_io import Ending, RobotsIO, _Promise  # noqa: E402  pylint: disable=C0413

MODELS = IsaacModels.read()
OPENARM_V1 = known("openarm_v1")
OPENARM_V2 = known("openarm_v2")
SO101 = known("so101")


def _robots_io(world):
    """A RobotsIO with only the parts standing a robot touches."""
    io = RobotsIO.__new__(RobotsIO)
    io._world = world
    io._robots = Mock(spec=["release"])
    io._io = robot_topics()
    io._bind = Mock()
    io._unbind_stage = Mock()
    io.binds_with(io._bind, io._unbind_stage)
    return io


def test_a_robot_that_stands_leaves_the_stage_taken_up():
    world = Mock(spec=["add", "remove"])
    io = _robots_io(world)

    spot = Mock()
    io.stand("alpha", SO101, spot)

    # The stage is handed the model the robot joined as.
    world.add.assert_called_once_with("alpha", SO101, spot)
    io._bind.assert_called_once_with()
    io._unbind_stage.assert_called_once_with()


def test_a_robot_the_stage_refuses_leaves_it_taken_up_anyway():
    """A duplicate name, a model with no stage, or any USD error raises out of
    World.add, after the stage has already been let go of."""
    world = Mock(spec=["add", "remove"])
    world.add.side_effect = ValueError("alpha already stands in the stage")
    io = _robots_io(world)

    with pytest.raises(ValueError, match="already stands"):
        io.stand("alpha", OPENARM_V2, Mock())

    io._bind.assert_called_once_with()
    world.remove.assert_not_called()


def test_a_robot_the_engine_cannot_resolve_is_taken_back_out():
    world = Mock(spec=["add", "remove"])
    io = _robots_io(world)
    io._bind.side_effect = [RuntimeError("joints are not the ones driven"), None]

    with pytest.raises(RuntimeError, match="joints"):
        io.stand("bravo", OPENARM_V1, Mock())

    world.remove.assert_called_once_with("bravo")
    assert io._bind.call_count == 2


def test_a_robot_that_cannot_be_taken_out_leaves_the_stage_taken_up():
    world = Mock(spec=["add", "remove"])
    world.remove.side_effect = KeyError("charlie")
    io = _robots_io(world)

    with pytest.raises(KeyError):
        io.unstand("charlie")

    io._bind.assert_called_once_with()


def test_taking_a_robot_out_is_all_the_stage_is_asked_for():
    """What a robot's joining held went back when its stay ended, before the
    stage was asked to let the robot go, so a copy that comes straight back
    finds its name free and is stood afresh."""
    world = Mock(spec=["add", "remove"])
    io = _robots_io(world)
    order = []
    world.remove.side_effect = lambda *_: order.append("left the stage")
    io._io.setpoints.forget.side_effect = lambda *_: order.append("setpoints dropped")

    io._rebind = Mock(side_effect=lambda: order.append("scene resolved"))

    io.unstand("alpha")

    assert order == ["left the stage", "setpoints dropped", "scene resolved"]
    io._robots.release.assert_not_called()


def test_a_removal_that_fails_takes_the_stage_back_up():
    """The stage is let go of inside the change that asks for it, so a robot
    that cannot be taken out leaves the robots beside it stepping."""
    world = Mock(spec=["add", "remove"])
    world.remove.side_effect = KeyError("alpha")
    io = _robots_io(world)
    resolved = []
    io._rebind = Mock(side_effect=lambda: resolved.append("scene resolved"))

    with pytest.raises(KeyError):
        io.unstand("alpha")

    assert resolved == ["scene resolved"]


class _Goal:
    """The parts of an attach goal a robot's stand reads and answers. Its
    holder cancels it, once it lets go."""

    def __init__(self, request=None):
        self.leave = asyncio.Event()
        self.answers = []
        self.feedback = []
        self._request = request

    def request(self):
        return self._request

    async def cancel_signal(self):
        await self.leave.wait()

    def cancel_cause(self):
        return "caller"

    def cancel_reason(self):
        return CANCEL_REASONS[self.cancel_cause()]

    async def publish_feedback(self, standing):
        self.feedback.append(standing)

    async def complete(self):
        self.answers.append(("completed",))

    async def fail(self, kind, message):
        self.answers.append(("failed", kind, message))

    async def complete_cancelled(self, reason):
        self.answers.append(("cancelled", reason))


def _joining_io(model: str = "openarm_v2"):
    """A RobotsIO with one robot of `model` admitted and waiting for the
    thread that steps the scene, which takes nothing up until a test drains
    the edits."""
    io = RobotsIO.__new__(RobotsIO)
    io._edits = Edits()
    io._promises = {"alpha": _Promise(placement=Mock(), known=known(model))}
    io._handovers = {}
    io._robots = Mock(spec=["release", "stand", "of_name"])
    io._models = MODELS
    # What the robot commanded, which a stand that never happens drops.
    io._io = robot_topics()
    return io


def test_a_stand_whose_spot_was_taken_back_gives_the_name_back():
    """Whatever took the spot back took the name with it, and this goal is
    the one holding it: a name nothing gives back is a name no copy can
    ever join under again."""
    io = _joining_io()
    io._promises = {}
    goal = _Goal()

    assert asyncio.run(io._stand(goal, "alpha", "openarm_v2")) is False

    io._robots.release.assert_called_once_with("alpha")
    assert goal.answers == [
        ("failed", FailureKind.ATTEMPT_FAILED, "the name was given back before the robot stood")
    ]


def test_a_stay_whose_name_went_back_before_it_began_answers_its_own_goal():
    """The stay reads the robot it was admitted for, and a name given back
    under it leaves nothing to stand."""
    io = _joining_io()
    io._robots = Mock(spec=["release", "stand", "of_name"])
    io._robots.of_name.return_value = None
    goal = _Goal(_request("alpha", "openarm_v2"))

    asyncio.run(io._stay(goal))

    assert goal.answers == [
        ("failed", FailureKind.ATTEMPT_FAILED, "the name was given back before the robot stood")
    ]


def test_a_robot_that_leaves_before_the_stage_takes_it_up_never_stands():
    """Its stand still waits for the thread that steps the scene, so the
    stand is withdrawn and the name given back at once: a copy removed and
    joined straight back finds its name free."""
    io = _joining_io()

    async def leave_while_waiting():
        goal = _Goal()
        standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
        await asyncio.sleep(0)
        goal.leave.set()
        return goal, await asyncio.wait_for(standing, 5)

    goal, stood = asyncio.run(leave_while_waiting())

    assert stood is False
    assert goal.answers == [("cancelled", "cancelled by its caller")]
    io._robots.release.assert_called_once_with("alpha")
    io._robots.stand.assert_not_called()
    assert "alpha" not in io._promises
    assert io._edits.drain() == 0


def test_a_robot_that_leaves_while_the_stage_stands_it_is_stood_first():
    """A stand the thread has taken up runs to its end; the stay that follows
    sees the robot leave and takes it out."""
    io = _joining_io()
    taken_up, finish = threading.Event(), threading.Event()

    def stand(*_):
        taken_up.set()
        finish.wait(5)

    io.stand = stand

    async def leave_while_standing():
        goal = _Goal()
        standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
        await asyncio.sleep(0)
        stage = threading.Thread(target=io._edits.drain)
        stage.start()
        await asyncio.get_running_loop().run_in_executor(None, taken_up.wait, 5)
        goal.leave.set()
        await asyncio.sleep(0.05)
        finish.set()
        stood = await asyncio.wait_for(standing, 5)
        stage.join(5)
        return goal, stood

    goal, stood = asyncio.run(leave_while_standing())

    assert stood is True
    assert goal.answers == []
    assert goal.feedback == [], "the stay tells the holder, once, that it stands"
    io._robots.stand.assert_called_once_with("alpha")
    io._robots.release.assert_not_called()


@pytest.mark.parametrize("model", ["openarm_v1", "openarm_v2", "so101"])
def test_a_stand_asks_the_stage_for_the_robots_own_model(model):
    """The model the robot was promised as it was admitted, as its
    description describes it."""
    io = _joining_io(model)
    promised = io._promises["alpha"]
    asked = []
    io.stand = lambda *stood: asked.append(stood)

    async def stand_once():
        goal = _Goal()
        standing = asyncio.create_task(io._stand(goal, "alpha", model))
        await asyncio.sleep(0)
        io._edits.drain()
        return await asyncio.wait_for(standing, 5)

    assert asyncio.run(stand_once()) is True
    assert asked == [("alpha", promised.known, promised.placement)]


async def _stood(io: RobotsIO, goal) -> bool:
    """Whether the robot of `goal` stands, the thread that steps the scene
    taking up each change as it comes."""
    standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
    while not standing.done():
        await asyncio.sleep(0)
        io._edits.drain()
    return await standing


def test_a_robot_offers_its_parts_in_the_scene_before_it_is_said_to_stand():
    """The links of a copy that joins are judged once its robot is reported
    to stand, so its limbs, its base and its sensors are offered by then."""
    io = _joining_io()
    order = []
    io.stand = lambda *_: order.append("on the stage")
    io._robots.stand.side_effect = lambda _: order.append("standing")

    async def offer(robot):
        assert robot is io._robots.of_name.return_value
        order.append("offered")

    io._io.offer = offer

    assert asyncio.run(_stood(io, _Goal())) is True
    assert order == ["on the stage", "offered", "standing"]
    io._io.withdraw.assert_not_called()


def test_a_robot_whose_parts_cannot_be_offered_is_taken_out():
    io = _joining_io()
    io.stand = Mock()
    io.unstand = Mock()
    io._io.offer.side_effect = RuntimeError("the daemon is away")
    goal = _Goal()

    assert asyncio.run(_stood(io, goal)) is False

    assert goal.answers == [
        (
            "failed",
            FailureKind.RESOURCE_UNAVAILABLE,
            "the robot's parts could not be offered: the daemon is away",
        )
    ]
    io._robots.stand.assert_not_called()
    io._robots.release.assert_called_once_with("alpha")
    io.unstand.assert_called_once_with("alpha")
    assert io._io.withdraw.call_args_list == [call(io._robots.release.return_value)]


@pytest.mark.parametrize(
    ("ending", "withdrawn"),
    [
        (Ending.LEFT, True),
        (Ending.FAILED, True),
        (Ending.HANDED_OVER, False),
        (Ending.STOPPED, False),
    ],
)
def test_the_parts_of_a_robot_go_as_it_leaves_the_stage(ending, withdrawn):
    """A robot handed over stays where it stands, so what drives its limbs
    and reads its sensors goes on. An engine that stops ends every endpoint of
    its own."""
    io = _joining_io()
    io._edits = Mock(spec=["submit"])
    io._edits.submit.return_value = _done()

    asyncio.run(io._take_out(_Goal(), "alpha", ending, "why"))

    assert io._io.withdraw.call_args_list == (
        [call(io._robots.release.return_value)] if withdrawn else []
    )


def _done():
    """A future the thread that steps the scene has already answered."""
    future = concurrent.futures.Future()
    future.set_result(None)
    return future


class _UnreachableGoal(_Goal):
    """A goal whose holder cannot be told anything."""

    async def publish_feedback(self, standing):
        raise RuntimeError("the holder is away")


def test_a_robot_whose_holder_cannot_be_told_it_stands_is_taken_out():
    io = _joining_io()
    io._edits = Mock(spec=["submit"])
    io._edits.submit.return_value = _done()
    goal = _UnreachableGoal()

    assert asyncio.run(io._standing(goal, "alpha")) is False

    io._edits.submit.assert_called_once()
    assert goal.answers == [
        (
            "failed",
            FailureKind.RESOURCE_UNAVAILABLE,
            "the robot's holder could not be told it stands: the holder is away",
        )
    ]


def test_a_stay_ending_with_the_engine_asks_nothing_of_the_stopping_stage():
    io = _joining_io()
    io._edits = Mock(spec=["submit"])
    goal = _Goal()

    asyncio.run(io._take_out(goal, "alpha", Ending.STOPPED, "the engine stopped"))

    io._edits.submit.assert_not_called()
    io._robots.release.assert_called_once_with("alpha")
    assert "alpha" not in io._promises
    assert goal.answers == [("failed", FailureKind.RESOURCE_UNAVAILABLE, "the engine stopped")]


def _caller(robot: str) -> Caller:
    return Caller(core_node="sim16", instance_id=f"{robot}_init_inst")


def _fleet_io(fleet: dict[str, str]) -> RobotsIO:
    """A RobotsIO whose robots, each given as name: model, all stand."""
    io = RobotsIO.__new__(RobotsIO)
    io._models = MODELS
    io._robots = Registry()
    for name, model in fleet.items():
        io._robots.admit(name, known(model).entry, _caller(name))
        io._robots.stand(name)
    io._io = robot_topics()
    io._handovers = {}
    return io


async def _loop_turns(turns: int = 50) -> None:
    """Enough turns of the loop for a stay to settle into watching its robot."""
    for _ in range(turns):
        await asyncio.sleep(0)


class _Staying(_Goal):
    """A goal whose holder never cancels."""

    async def cancel_signal(self):
        await asyncio.Event().wait()


class _Withdrawing(_Goal):
    """A goal whose holder lets go while its robot still waits for the
    thread that steps the scene."""

    async def cancel_signal(self):
        return None


def test_a_robot_that_left_before_it_stood_gives_back_its_name_and_its_spot():
    """Its stand still waits for the thread that steps the scene, so the
    stand is withdrawn: nothing stood, and the next copy takes the name."""
    io = _joining_io()
    io._io = robot_topics()

    stood = asyncio.run(io._stand(_Withdrawing(), "alpha", "openarm_v2"))

    assert stood is False
    io._robots.release.assert_called_once_with("alpha")
    assert io._promises == {}


def test_a_robot_the_stage_refused_gives_back_its_name_and_its_spot():
    """The stage answered the stand with why it will not take the robot, so
    what the admission held goes back with the answer."""
    io = _joining_io()
    io._io = robot_topics()
    io._robots = Mock(spec=["release", "stand", "of_name"])
    io._unbind = lambda: None
    io._rebind = lambda: None
    io._world = Mock(spec=["add", "remove"])
    io._world.add.side_effect = RuntimeError("the stage will not take it")
    goal = _Goal()

    async def stand_and_drain():
        standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
        await asyncio.sleep(0)
        io._edits.drain()
        return await standing

    assert asyncio.run(stand_and_drain()) is False
    io._robots.release.assert_called_once_with("alpha")
    assert io._promises == {}
    ((outcome, kind, message),) = goal.answers
    assert (outcome, kind) == ("failed", FailureKind.ATTEMPT_FAILED)
    assert "the stage will not take it" in message


def test_a_robot_that_stood_is_recorded_as_standing():
    """What marks it standing is what tells a copy re-registering that its
    own robot is there to be handed over."""
    io = _joining_io()
    io._io = robot_topics()
    io._robots = Mock(spec=["release", "stand", "of_name"])
    io._unbind = lambda: None
    io._rebind = lambda: None
    io._world = Mock(spec=["add", "remove"])
    goal = _Goal()

    async def stand_and_drain():
        standing = asyncio.create_task(io._stand(goal, "alpha", "openarm_v2"))
        await asyncio.sleep(0)
        io._edits.drain()
        return await standing

    assert asyncio.run(stand_and_drain()) is True
    io._robots.stand.assert_called_once_with("alpha")


def test_a_stopping_engine_ends_every_stay_and_every_loop():
    """A robot whose engine is going down is told so on its own goal, and
    nothing of this engine is left running behind it."""
    io = RobotsIO.__new__(RobotsIO)

    async def run_and_stop():
        io._tasks = [asyncio.create_task(asyncio.Event().wait())]
        io._stays = {asyncio.create_task(asyncio.Event().wait())}
        watched = list(io._tasks) + list(io._stays)
        await io.stop()
        return watched

    watched = asyncio.run(run_and_stop())

    assert all(task.cancelled() for task in watched)


class _Leaving(_Goal):
    """A goal whose holder lets go the moment the stay waits on it."""

    def __init__(self):
        super().__init__()
        self.let_go = asyncio.Event()

    async def cancel_signal(self):
        await self.let_go.wait()


class TestHowAStayEnds:
    """A stay waits for one of the ways it can end and says which it was.
    Every one of them answers the goal differently, and the answer is what
    the copy holding the robot reads."""

    def test_a_robot_handed_over_ends_its_stay_where_it_stands(self):
        """The signal the goal taking the robot over sets is what this stay
        is waiting on."""
        io = _fleet_io({"alpha": "openarm_v2"})
        handover = io._handover("alpha")
        handover.set()

        ending, why = asyncio.run(io._watch(_Leaving(), "alpha", handover))

        assert ending is Ending.HANDED_OVER
        assert why == "another goal of the same caller holds the robot now"

    def test_a_holder_that_lets_go_ends_its_stay(self):
        """`peppy stack remove` cancels the goal, which is how a copy takes
        its robot off the stage."""
        io = _fleet_io({"alpha": "openarm_v2"})
        goal = _Leaving()

        async def let_go():
            goal.let_go.set()
            return await io._watch(goal, "alpha", io._handover("alpha"))

        ending, why = asyncio.run(let_go())

        assert ending is Ending.LEFT
        assert why == "cancelled by its caller"

    def test_a_stopping_engine_ends_the_stay(self):
        """The engine cancels the task of each stay as it stops."""
        io = _fleet_io({"alpha": "openarm_v2"})

        async def stop_while_watching():
            stay = asyncio.create_task(io._watch(_Staying(), "alpha", io._handover("alpha")))
            await _loop_turns()
            stay.cancel()
            return await stay

        ending, why = asyncio.run(stop_while_watching())

        assert ending is Ending.STOPPED
        assert why == "the engine stopped"

    def test_a_robot_nothing_drives_keeps_its_place_however_long_that_takes(self):
        """Its stay ends with its goal alone: no writer ever reaches the
        robot, and a clock that jumps 11 days ends nothing."""
        io = _fleet_io({"alpha": "openarm_v2"})

        async def stay_on() -> bool:
            stay = asyncio.create_task(io._watch(_Staying(), "alpha", io._handover("alpha")))
            await _loop_turns()
            loop = asyncio.get_running_loop()
            started_s = loop.time()
            loop.time = lambda: started_s + 1_000_000.0
            await _loop_turns()
            staying = not stay.done()
            stay.cancel()
            await asyncio.gather(stay, return_exceptions=True)
            return staying

        assert asyncio.run(stay_on())
        assert io._robots.of_name("alpha").standing()

    def test_a_stay_that_ends_leaves_nothing_waiting_behind_it(self):
        """Its two waiters are a task each, and a stay that ends without
        them leaks one per robot that ever stood."""
        io = _fleet_io({"alpha": "openarm_v2"})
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


class TestReadiness:
    """A robot is ready as soon as it stands: nothing has to drive it."""

    @staticmethod
    def _ready(io: RobotsIO, robot: str) -> bool:
        caller = _caller(robot)
        request = SimpleNamespace(core_node=caller.core_node, instance_id=caller.instance_id)
        return io._ready(request).ready

    @pytest.mark.parametrize("model", ["openarm_v1", "openarm_v2", "so101", "botshare_base"])
    def test_a_robot_that_stands_is_ready_with_nothing_driving_it(self, model):
        assert self._ready(_fleet_io({"alpha": model}), "alpha")

    def test_a_robot_the_stage_has_not_stood_yet_is_not_ready(self):
        io = _fleet_io({"alpha": "openarm_v2"})
        io._robots.admit("bravo", OPENARM_V2.entry, _caller("bravo"))

        assert self._ready(io, "alpha")
        assert not self._ready(io, "bravo")

    def test_an_instance_with_no_robot_is_not_ready(self):
        assert not self._ready(_fleet_io({"alpha": "openarm_v2"}), "stranger")


class _Spots:
    """The stage's spots, every one of them free."""

    def free_spot(self, promised=(), leaving=None):
        return placement_at(1.5 * len(promised))


def _admitting() -> RobotsIO:
    """A RobotsIO with only the parts admitting a robot touches, over the
    models this engine ships an entry for."""
    io = RobotsIO.__new__(RobotsIO)
    io._models = MODELS
    io._robots = Registry()
    io._world = _Spots()
    io._handovers = {}
    io._promises = {}
    return io


def _request(robot: str, model: str, described_as: Optional[str] = None, srdf: Optional[str] = None):
    """The attach goal of `robot`, a robot of `model`, which carries the
    bundled description of `described_as` (`model` when None), its SRDF
    written as `srdf` when one is given."""
    caller = _caller(robot)
    files = robot_description_py.model(described_as or model)
    return SimpleNamespace(
        core_node=caller.core_node,
        instance_id=caller.instance_id,
        data=SimpleNamespace(
            robot=robot,
            model=model,
            placement=None,
            urdf=files.urdf,
            srdf=files.srdf if srdf is None else srdf,
        ),
    )


class TestAdmission:
    @pytest.mark.parametrize(
        ("model", "arm_names", "arm_joints", "gripper_names"),
        [
            ("openarm_v1", ["left_arm", "right_arm"], [7, 7], ["left_gripper", "right_gripper"]),
            ("openarm_v2", ["left_arm", "right_arm"], [7, 7], ["left_gripper", "right_gripper"]),
            ("so101", ["arm"], [5], ["gripper"]),
        ],
    )
    def test_a_robot_is_admitted_with_the_limbs_of_its_description_under_its_robots_names(
        self, model, arm_names, arm_joints, gripper_names
    ):
        io = _admitting()

        decision = io._admit(_request("alpha", model))

        assert decision.refusal is None
        admitted = io._robots.of_name("alpha")
        assert admitted.model == model
        assert (
            admitted.entry.arm_names(),
            admitted.entry.arm_joint_counts(),
            admitted.entry.gripper_names(),
        ) == (arm_names, arm_joints, gripper_names)
        # The robot stands as the model its description describes.
        assert io._promises["alpha"].known.entry == admitted.entry

    def test_a_model_the_engine_has_no_entry_for_is_rejected_with_the_ones_it_stands(self):
        io = _admitting()

        decision = io._admit(_request("alpha", "openarm_v9", described_as="openarm_v2"))

        assert decision.refusal.kind is FailureKind.REJECTED
        assert decision.refusal.message == (
            "unknown model 'openarm_v9': this engine stands botshare_base, openarm_v1, openarm_v2, so101"
        )
        assert io._robots.robots() == []
        assert io._promises == {}

    def test_a_description_that_does_not_read_is_rejected(self):
        io = _admitting()

        decision = io._admit(_request("alpha", "openarm_v2", srdf="<robot"))

        assert decision.refusal.kind is FailureKind.REJECTED
        assert decision.refusal.message.startswith("the SRDF does not parse:")
        assert io._robots.robots() == []
        assert io._promises == {}

    def test_a_description_the_models_entry_does_not_fit_is_rejected(self):
        io = _admitting()

        decision = io._admit(_request("alpha", "openarm_v2", described_as="so101"))

        assert decision.refusal.kind is FailureKind.REJECTED
        assert "the cameras of the description are ['wrist']" in decision.refusal.message
        assert io._robots.robots() == []
        assert io._promises == {}

    def test_an_so101_is_admitted_beside_an_openarm_each_on_a_spot_of_its_own(self):
        io = _admitting()

        assert io._admit(_request("alpha", "openarm_v2")).refusal is None
        assert io._admit(_request("charlo", "so101")).refusal is None

        assert {robot.name: robot.model for robot in io._robots.robots()} == {
            "alpha": "openarm_v2",
            "charlo": "so101",
        }
        spots = [promise.placement.position for promise in io._promises.values()]
        assert len(set(spots)) == 2
