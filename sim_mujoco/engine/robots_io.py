#!/usr/bin/env python3
"""The simulation_robot contract, on the node loop.

A robot joins by attaching with the copy it runs as, the model it is and
where it stands, and its goal runs for as long as it is in the scene. Its
limbs and its base are endpoints of the engine that it offers as it stands, so
nothing here carries motion: what this serves is who may join, where, how long
they stay, and whether the robot that joined is ready to be driven. A robot
stays for as long as its goal runs, whether or not something drives it.

The scene belongs to the thread that steps it, so standing a robot and
taking one out are handed to that thread and waited on: both compose and
compile the scene again, which no other thread may do while physics reads
it.
"""

from __future__ import annotations

import asyncio
import enum
import logging
from dataclasses import dataclass
from typing import Optional

from control_core_py.geometry import Pose
from peppygen.exposed_actions.robots import attach
from peppygen.exposed_services.robots import is_ready
from robot_description_py import RobotDescription

from sim_robot_core.models import hold_to_bundled
from sim_robot_core.registry import Caller, Registry, StillJoining
from sim_robot_core.world import attach_placement, failure_kind_of

from edits import Edits
from mujoco_models import MujocoModel, MujocoModels
from world import SPOT_PITCH_M, World, name_in_the_scene, within_one_spot

# Pause after a runtime error before serving again, so a broken transport
# cannot hot-spin a loop or flood the log.
_RETRY_BACKOFF_S = 1.0
# The same, for the readiness service, which is back well inside a
# readiness poll.
_READY_RETRY_BACKOFF_S = 0.05
# The reason the goal that held a robot ends cancelled with, once another
# goal of the same caller holds the robot.
_HANDED_OVER = "another goal of the same caller holds the robot now"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Promise:
    """What an admitted robot that does not stand yet was promised: where it
    stands, and the model it stands as, as its description describes it."""

    placement: Pose
    known: MujocoModel


class Ending(enum.Enum):
    """How a robot's stay ended. The goal of a robot that left or was handed
    over ends cancelled, and the goal of any other stay fails with
    `resource_unavailable`: the engine took the robot out."""

    #: Its goal received its cancel signal: a cancel of its caller, or a
    #: sender gone for longer than the sender grace.
    LEFT = "left"
    #: Another goal of the same caller hosts the robot now.
    HANDED_OVER = "handed over"
    #: The engine is going down and takes the robot with it.
    STOPPED = "stopped"
    #: Its parts could not be offered, or its holder could not be told it
    #: stands, so it is taken out.
    FAILED = "failed"


class RobotsIO:
    """Serves how a robot joins the scene and whether it is ready: who may
    attach, where they stand, how long they stay, and whether each stands."""

    def __init__(
        self,
        node_runner,
        models: MujocoModels,
        robots: Registry,
        world: World,
        edits: Edits,
        io,
        sender_grace_s: float,
    ) -> None:
        self._node_runner = node_runner
        # The models this engine stands, each with the limbs, the base, the
        # cameras and the lidars a robot of it offers.
        self._models = models
        self._robots = robots
        # The robots standing in the scene, and the scene they compose.
        self._world = world
        # The changes waiting for the thread that steps the scene.
        self._edits = edits
        # The endpoints of each robot's parts, which are what it is driven
        # through.
        self._io = io
        if sender_grace_s <= 0.0:
            raise ValueError(
                f"robot_sender_grace_ms must be positive, got {sender_grace_s * 1000:g}"
            )
        self._sender_grace_s = sender_grace_s
        # Set by the launch once the engine exists: a scene that changed has
        # to be composed again before it is stepped, and the engine reading
        # the scene lets go of it first.
        self._rebind = lambda: None
        self._unbind = lambda: None
        # Where the robots admitted but not standing yet were promised to
        # stand and the model each stands as, beside the name the admission
        # in flight reserved. The node loop admits, stands and forgets, so
        # one admission finishes with both before the next reads either.
        self._promises: dict[str, _Promise] = {}
        self._tasks: list[asyncio.Task] = []
        self._stays: set[asyncio.Task] = set()
        # The signal that ends each robot's stay without taking the robot out
        # of the scene, which is how a re-registering copy takes its own
        # robot over. Node loop only.
        self._handovers: dict[str, asyncio.Event] = {}
        # The name an admission reserved, until the goal it was reserved for
        # reaches its stay. Node loop only.
        self._admitted: Optional[str] = None

    def binds_with(self, rebind, unbind=None) -> None:
        """How the engine composes the scene again once it changed, and how
        it lets go of the scene first. Standing a robot and taking one out
        both replace the model the engine reads."""
        self._rebind = rebind
        self._unbind = unbind or (lambda: None)

    def stand(self, name: str, known: MujocoModel, placement: Pose) -> None:
        """Stands a robot of the model `known` and composes the scene around
        it, on the thread that steps the scene. A robot the scene cannot take
        (a model asking for other simulation settings, a camera or a lidar
        whose body its MJCF lacks) is taken back out, so one robot that
        cannot join never takes the scene down."""
        try:
            self._unbind()
            self._world.add(name, known, placement)
            try:
                self._rebind()
            except Exception:
                self._world.remove(name)
                raise
        except Exception:
            # Standing let go of the scene before it changed it. Whatever
            # went wrong, the scene is taken up again here, so it keeps
            # running after a robot fails to join.
            self._rebind()
            raise

    def unstand(self, name: str) -> None:
        """Takes a robot out and composes the scene around the robots that
        remain, on the thread that steps the scene. What the robot's joining
        held went back before this was asked for, so the scene is all that is
        left to change."""
        try:
            self._unbind()
            self._world.remove(name)
            self._io.setpoints.forget(name)
        finally:
            self._rebind()

    async def start(self) -> None:
        """Exposes the contract and spawns its loops. Runs on the node loop
        before the sim thread starts, so a robot that attaches early waits
        while the scene compiles and then stands. A robot whose initializer
        is gone stays for the sender grace of its attach goal, so an
        initializer that comes back within it registers the robot that still
        stands."""
        handle = await attach.ActionHandle.expose(self._node_runner)
        await handle.set_sender_grace(self._sender_grace_s)
        self._tasks = [
            asyncio.create_task(self._serve_attach(handle)),
            asyncio.create_task(self._serve_ready()),
        ]
        logger.info(
            "the scene is open: robots attach with a model of %s, sender grace %.1fs",
            ", ".join(self._models.names()),
            self._sender_grace_s,
        )

    async def stop(self) -> None:
        """Ends every stay and stops serving. A robot whose engine is going
        down is told so on its own goal."""
        for task in self._tasks:
            task.cancel()
        for task in list(self._stays):
            task.cancel()
        await asyncio.gather(*self._tasks, *self._stays, return_exceptions=True)

    async def _serve_attach(self, handle: attach.ActionHandle) -> None:
        while True:
            try:
                context = await handle.handle_goal_next_request(self._admit)
                if context is None:
                    self._withdraw()
                    return
                self._admitted = None
                stay = asyncio.create_task(self._stay(context))
                self._stays.add(stay)
                stay.add_done_callback(self._stays.discard)
            except asyncio.CancelledError:
                raise
            except Exception:  # pylint: disable=W0718
                self._withdraw()
                logger.exception("attach failed")
                await asyncio.sleep(_RETRY_BACKOFF_S)

    def _withdraw(self) -> None:
        """Gives back what an admission reserved for a goal that never
        reached its stay. A goal is accepted on a hop of its own after this
        engine has answered for it, and nothing ends a robot with no stay, so
        its name and its spot are held by nobody."""
        name, self._admitted = self._admitted, None
        if name is None:
            return
        self._forget(name)
        self._robots.release(name)
        logger.warning(
            "the robot admitted as '%s' never reached its stay: its name and its spot "
            "are free again",
            name,
        )

    def _admit(self, request: attach.GoalRequest) -> attach.GoalDecision:
        """Whether a robot may join: the model must be one this engine
        stands, its entry must fit the robot's description, the placement
        must be free, and the name must be free or already this caller's own
        robot. Admitting reserves the name, or hands this caller's standing
        robot over to the goal being admitted.

        A placement in a frame other than world is refused with
        `unknown_frame`. A request this engine never takes (a name it cannot
        stand a robot under, a model it has no entry for, a description that
        does not read, that the entry does not fit or that is not the one this
        simulation was built with, a placement that no contract takes or that
        turns about an axis other than +z) is refused with
        `rejected`. The robot of the caller while it still joins is refused
        with `busy`: the same attach takes it over once it stands. A request the scene cannot take now (a name or a spot
        another robot holds, a second robot of the caller, another model for
        the robot the caller stands) is refused with `precondition_failed`.
        The name of a robot that leaves is free once its stay ends, before
        the scene lets the robot go, so no robot that leaves refuses a
        name."""
        caller = Caller(core_node=request.core_node, instance_id=request.instance_id)
        self._admitted = None
        try:
            robot_name = name_in_the_scene(request.data.robot)
            description = RobotDescription.parse(request.data.urdf, request.data.srdf)
            known = self._models.of(request.data.model, description)
            hold_to_bundled(request.data.model, description)
            asked = attach_placement(request.data.placement)
        except ValueError as error:
            return attach.GoalDecision.refuse(
                attach.FailureKind(failure_kind_of(error)), str(error)
            )
        try:
            adopted = self._robots.admit(robot_name, known.entry, caller)
        except StillJoining as error:
            return attach.GoalDecision.refuse(attach.FailureKind.BUSY, str(error))
        except ValueError as error:
            return attach.GoalDecision.refuse(attach.FailureKind.PRECONDITION_FAILED, str(error))
        if adopted:
            # The robot stands where it stands; only its host changes,
            # and the stay taking it over is what ends the one hosting
            # it now.
            return attach.GoalDecision.accept()
        try:
            placement = self._placement(asked, robot_name)
        except ValueError as error:
            self._robots.release(robot_name)
            return attach.GoalDecision.refuse(attach.FailureKind.PRECONDITION_FAILED, str(error))
        self._promises[robot_name] = _Promise(placement=placement, known=known)
        self._admitted = robot_name
        return attach.GoalDecision.accept()

    def _placement(self, asked: Optional[Pose], name: str) -> Pose:
        """Where the robot stands: what it asked for, or a spot of the
        engine's own. A spot another robot stands on is refused, because two
        robots in one place resolve their overlap by throwing each other.
        Standing a robot happens later, on the thread that steps the scene,
        so the spots already promised count as taken too."""
        promised = tuple(promise.placement for promise in self._promises.values())
        if asked is None:
            return self._world.free_spot(promised, name)
        holder = self._whoever_holds(asked, name)
        if holder is not None:
            raise ValueError(
                f"{holder} within {SPOT_PITCH_M:g} m of {list(asked.position.position)}: stand "
                "this robot further off, or turn its `placement.auto` on and take the spot "
                "this scene gives it"
            )
        return asked

    def _whoever_holds(self, placement: Pose, name: str) -> Optional[str]:
        """Who is in the way of a robot joining as `name`: the robot standing
        there, or the copy promised the spot while it waits to stand. None
        while the spot is free. A robot standing under `name` itself is the
        one coming back: its name went back when its stay ended, and the
        scene has yet to let it go."""
        standing = self._world.standing_within(placement, name)
        if standing is not None:
            return f"'{standing.instance}' stands"
        promised = next(
            (
                held
                for held, promise in self._promises.items()
                if within_one_spot(placement, promise.placement)
            ),
            None,
        )
        return None if promised is None else f"'{promised}' is about to stand"

    def _handover(self, name: str) -> asyncio.Event:
        """The signal that ends the goal hosting `name` while the robot stays
        in the scene."""
        return self._handovers.setdefault(name, asyncio.Event())

    def _hand_over(self, name: str) -> None:
        """Ends the goal hosting `name` and arms the signal for the goal that
        takes it over."""
        self._handover(name).set()
        self._handovers[name] = asyncio.Event()

    async def _stay(self, context: attach.GoalContext) -> None:
        """One robot's stay in the scene: it joins, it is driven through the
        endpoints of its parts, and it leaves when the goal is cancelled or
        when the engine stops.

        A goal admitted for the robot its caller already stands takes that
        stay over instead: the scene is untouched, and the goal that hosted
        the robot ends without taking it out."""
        request = context.request()
        name = request.data.robot
        model = request.data.model
        robot = self._robots.of_name(name)
        if robot is None:
            await context.fail(
                attach.FailureKind.ATTEMPT_FAILED,
                "the name was given back before the robot stood",
            )
            return
        adopted = robot.standing()
        if adopted:
            # The goal that hosted this robot ends here, where the goal
            # taking it over exists. Ending it takes the signal this stay then
            # waits on, so the two happen in this order.
            self._hand_over(name)
            logger.info("robot '%s' (%s) is hosted by its new goal", name, model)
        handover = self._handover(name)
        if not adopted and not await self._stand(context, name, model):
            return
        if not await self._standing(context, name):
            return
        ending, why = await self._watch(context, name, handover)
        await self._take_out(context, name, ending, why)

    async def _stand(self, context: attach.GoalContext, name: str, model: str) -> bool:
        """Puts the robot in the scene, answering the goal itself when the
        scene will not take it (failed with `attempt_failed`), or when the
        robot leaves while its stand still waits for the thread that steps
        the scene (cancelled): that stand is withdrawn and the name given
        back at once. False when the robot never stood."""
        promise = self._promises.get(name)
        if promise is None:
            # Whatever took the spot back took the name with it, and this
            # goal is the one holding it now.
            self._robots.release(name)
            await context.fail(
                attach.FailureKind.ATTEMPT_FAILED,
                "the name was given back before the robot stood",
            )
            return False
        edit = self._edits.submit(lambda: self.stand(name, promise.known, promise.placement))
        standing = asyncio.wrap_future(edit)
        leaving = asyncio.ensure_future(context.cancel_signal())
        try:
            await asyncio.wait({standing, leaving}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            leaving.cancel()
        if edit.cancel():
            self._forget(name)
            self._robots.release(name)
            logger.info("robot '%s' left before it stood", name)
            await context.complete_cancelled(context.cancel_reason())
            return False
        try:
            await standing
        except Exception as error:  # pylint: disable=W0718
            logger.warning("robot '%s' could not join: %s", name, error)
            self._forget(name)
            self._robots.release(name)
            await context.fail(
                attach.FailureKind.ATTEMPT_FAILED,
                f"the scene could not stand the robot: {error}",
            )
            return False
        if not await self._offer_parts(context, name):
            return False
        self._robots.stand(name)
        logger.info("robot '%s' (%s) is in the scene", name, model)
        return True

    async def _offer_parts(self, context: attach.GoalContext, name: str) -> bool:
        """Offers the limbs, the base, the cameras and the lidars of the robot,
        ahead of the report that it stands, so each link of its copy is judged
        by then. False when they could not be offered: the robot is taken
        out."""
        try:
            await self._io.offer(self._robots.of_name(name))
        except Exception as error:  # pylint: disable=W0718
            await self._take_out(
                context,
                name,
                Ending.FAILED,
                f"the robot's parts could not be offered: {error}",
            )
            return False
        return True

    async def _standing(self, context: attach.GoalContext, name: str) -> bool:
        """Tells the goal's holder the robot stands. False when it could not
        be told: a robot whose holder cannot follow its stay is taken out."""
        try:
            await context.publish_feedback(standing=True)
        except Exception as error:  # pylint: disable=W0718
            await self._take_out(
                context,
                name,
                Ending.FAILED,
                f"the robot's holder could not be told it stands: {error}",
            )
            return False
        return True

    async def _take_out(
        self, context: attach.GoalContext, name: str, ending: Ending, why: str
    ) -> None:
        """Ends a robot's stay the way it ended: a robot handed over stays
        standing for its new goal, one whose engine is stopping goes down
        with the scene, and any other is taken out of the scene first. The
        goal of a robot that left or was handed over ends cancelled for
        `why`; the goal of any other fails with `resource_unavailable`, and
        `why` is its message."""
        if ending is Ending.HANDED_OVER:
            logger.info("robot '%s' is hosted by another goal of its copy", name)
            await context.complete_cancelled(why)
            return
        # Everything this robot's joining held goes back before the scene is
        # asked to let it go. Taking a robot out waits for the thread that
        # steps the scene, which is a whole scene composed and compiled, and
        # a copy that comes straight back is admitted inside that window. It
        # finds its name free, so it is stood afresh, under the name and on
        # the spot it is promised then.
        self._forget(name)
        robot = self._robots.release(name)
        if ending is not Ending.STOPPED:
            if robot is not None:
                self._io.withdraw(robot)
            try:
                await asyncio.wrap_future(self._edits.submit(lambda: self.unstand(name)))
            except Exception as error:  # pylint: disable=W0718
                logger.error(
                    "robot '%s' could not be taken out: %s. It stands with no host "
                    "until this simulation restarts",
                    name,
                    error,
                )
        if ending is Ending.LEFT:
            await context.complete_cancelled(why)
        else:
            await context.fail(attach.FailureKind.RESOURCE_UNAVAILABLE, why)

    async def _watch(
        self, context: attach.GoalContext, name: str, handover: asyncio.Event
    ) -> tuple[Ending, str]:
        """Waits for the robot's stay to end, and says how it ended and why.
        A robot that left gives the cause of the cancel of its goal."""
        cancel = asyncio.create_task(context.cancel_signal())
        handed = asyncio.create_task(handover.wait())
        try:
            done, _ = await asyncio.wait({cancel, handed}, return_when=asyncio.FIRST_COMPLETED)
            if handed in done:
                return Ending.HANDED_OVER, _HANDED_OVER
            return Ending.LEFT, context.cancel_reason()
        except asyncio.CancelledError:
            return Ending.STOPPED, "the engine stopped"
        finally:
            cancel.cancel()
            handed.cancel()

    def _forget(self, name: str) -> None:
        """Drops what this robot's joining held, and what it commanded,
        leaving the scene alone: a robot that joins again under its name
        drives nothing until its own writers send."""
        self._handovers.pop(name, None)
        self._promises.pop(name, None)
        self._io.setpoints.forget(name)

    async def _serve_ready(self) -> None:
        """Answers is_ready for the life of the node. When the service stops,
        its request stream ended or it could not listen, the log says why and
        the loop listens again _READY_RETRY_BACKOFF_S later, so a service that
        stops at once cannot hot-spin it."""
        while True:
            try:
                await is_ready.handle_requests(self._node_runner, self._ready)
            except asyncio.CancelledError:
                raise
            except Exception:  # pylint: disable=W0718
                logger.exception("readiness service failed")
            else:
                logger.warning("readiness service: its request stream ended")
            await asyncio.sleep(_READY_RETRY_BACKOFF_S)

    def _ready(self, request: is_ready.Request) -> is_ready.Response:
        """Whether the asking instance's robot is ready to be driven: it stands
        in the scene, where every limb and the base of its model is an endpoint
        that takes a writer and gives its state. A robot's parts go ready
        together, so one answer covers them all."""
        caller = Caller(core_node=request.core_node, instance_id=request.instance_id)
        robot = self._robots.of_caller(caller)
        return is_ready.Response(ready=robot is not None and robot.standing())
