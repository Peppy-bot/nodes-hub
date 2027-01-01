"""In-process harness tests: the node booted against mocked followers, mocked
leaders and a mocked daemon, covering the teleop path, the relays, the action
surface, the fleet hold and the workspace services end to end."""

import asyncio
import contextlib
import inspect
import itertools
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import peppygen
import peppygen.clock
import peppylib.clock
import pytest
import robot_description_py
from conftest import (
    CLOSE,
    FAR,
    FAR_SHORT_BY_MORE_THAN,
    FOLLOWER_STALE_TIMEOUT_S,
    HALTED,
    HALTER,
    LEADING,
    MAX_JOINT_ACCELERATION_RAD_S2,
    MEASURED,
    NEAR,
    NO_LISTING,
    START_TOLERANCE_RAD,
    STOP_ANSWER_TIMEOUT_S,
    TREE_TOLERANCE,
    RestartingClock,
    assert_rectangle_inside_reach,
    joint_path_goal,
    make_layer,
    path_result_joints,
    place_in_robot_frame,
)
from control_core_py_testing.clock import ManualClock
from control_core_py_testing.fleet import (
    MoveAsk,
    ScriptedFleet,
    serve_fleet_changes,
    serve_fleet_check_move,
)
from control_core_py import runtime
from control_core_py.geometry import (
    angle_shortest_path,
    inverse,
    product,
    quaternion_of_yaw,
    rotate,
)
from path_timing_py import JointTrajectory
from peppygen.consumed_topics.arm import joint_states as arm_states_topic
from peppygen.consumed_topics.gripper import gripper_states as gripper_states_topic
from peppygen.consumed_topics.leader_arm import joint_setpoints as leader_setpoints_topic
from peppygen.consumed_topics.leader_gripper import (
    gripper_setpoints as leader_gripper_setpoints_topic,
)
from peppygen.consumed_topics.leader_pose import pose_setpoints as leader_pose_topic
from peppygen.emitted_topics.leader_arm import joint_states as leader_joint_states_topic
from peppygen.exposed_actions.limb_motion import move_arm as move_arm_prod
from peppygen.exposed_actions.limb_motion import move_arm_joints as move_arm_joints_prod
from peppygen.exposed_actions.limb_motion import move_gripper as move_gripper_prod
from peppygen.exposed_actions.postures import move_to_home as move_to_home_prod
from peppygen.exposed_actions.postures import move_to_ready as move_to_ready_prod
from peppygen.fixtures import harness
from peppygen.fixtures.consumed_topics.leader_arm import joint_setpoints as joint_setpoints_fx
from peppygen.fixtures.consumed_topics.leader_gripper import (
    gripper_setpoints as gripper_setpoints_fx,
)
from peppygen.fixtures.consumed_topics.leader_pose import pose_setpoints as pose_setpoints_fx
from peppygen.fixtures.exposed_actions.limb_motion import (
    execute_joint_path as execute_joint_path_fx,
)
from peppygen.fixtures.exposed_actions.limb_motion import move_arm as move_arm_fx
from peppygen.fixtures.exposed_actions.limb_motion import (
    move_arm_joints as move_arm_joints_fx,
)
from peppygen.fixtures.exposed_actions.limb_motion import (
    move_gripper as move_gripper_fx,
)
from peppygen.fixtures.exposed_actions.postures import move_to_home as move_to_home_fx
from peppygen.fixtures.exposed_actions.postures import move_to_ready as move_to_ready_fx
from peppygen.consumed_services.transform_lookup import lookup_transform
from peppygen.exposed_services.limb_motion import check_arm_move as check_arm_move_prod
from peppygen.exposed_services.robot_stop import stop as robot_stop_prod
from peppygen.exposed_services.workspace import check_positions as check_positions_prod
from peppygen.exposed_services.workspace import (
    describe_workspace as describe_workspace_prod,
)
from peppygen.fixtures.exposed_services.limb_motion import (
    check_arm_move as check_arm_move_fx,
)
from peppygen.fixtures.exposed_services.robot_stop import stop as robot_stop_fx
from peppygen.fixtures.exposed_services.limb_state import (
    get_limb_names as get_limb_names_fx,
)
from peppygen.fixtures.exposed_services.workspace import (
    check_positions as check_positions_fx,
)
from peppygen.fixtures.exposed_services.workspace import (
    describe_workspace as describe_workspace_fx,
)
from peppygen.mock.deps.robot_identity import (
    GetDescriptionResponseData,
    GetIdentityResponseData,
)
from peppygen.parameters import Parameters
from peppylib import WriteAccess, WriteAccessHeld, WriteAccessRefused
from workspace_core_py import REACH_TOLERANCE

from so101.staleness import COMMAND_SILENCE_LIMIT_S, WIRE_AGE_LIMIT_S

from so101_backbone import __main__ as backbone
from so101_backbone import description_check, placement, postures
from so101_backbone.__main__ import setup
from so101_backbone.actions import ARM_WORDS, GRIPPER_WORDS
from so101_backbone.coordinator import (
    CLOCK_WENT_BACK,
    GRIPPER_STILL_WINDOW_S,
    PUBLISH_FAILED,
    Coordinator,
)
from so101_backbone.kinematics import LINE_POSITION_BAR_M, Kinematics
from so101_backbone.model import ARM, DESCRIPTION, MODEL, ROBOT_FRAME, urdf_path

TIMEOUT_S = 10.0
# The bound of an answer that measures reach: the first starts the worker
# process and measures a whole surface. A hang guard, not a measure of speed.
WORKSPACE_TIMEOUT_S = 60.0

# The grasp pose of MEASURED, solved once at import, outside the event loop of
# every test: building a solver takes longer than the follower's state stays
# fresh, and each test reads that state while its feeder runs.
MEASURED_POSE = Kinematics(urdf_path()).forward_kinematics(MEASURED)


def make_parameters(**overrides) -> Parameters:
    base = {
        "upstream_mode": "joints",
        "control_rate_hz": 100,
        "max_joint_velocity_rad_s_1": 8.0,
        "max_joint_velocity_rad_s_2": 8.0,
        "max_joint_velocity_rad_s_3": 8.0,
        "max_joint_velocity_rad_s_4": 8.0,
        "max_joint_velocity_rad_s_5": 8.0,
        "max_joint_acceleration_rad_s2_1": MAX_JOINT_ACCELERATION_RAD_S2,
        "max_joint_acceleration_rad_s2_2": MAX_JOINT_ACCELERATION_RAD_S2,
        "max_joint_acceleration_rad_s2_3": MAX_JOINT_ACCELERATION_RAD_S2,
        "max_joint_acceleration_rad_s2_4": MAX_JOINT_ACCELERATION_RAD_S2,
        "max_joint_acceleration_rad_s2_5": MAX_JOINT_ACCELERATION_RAD_S2,
        "max_stream_ee_velocity_m_s": 1e9,
        "max_gripper_rate_frac_s": 8.0,
        "start_tolerance_rad": START_TOLERANCE_RAD,
        "lookup_timeout_s": 0.1,
        "stop_answer_timeout_s": STOP_ANSWER_TIMEOUT_S,
        "follower_stale_timeout_s": FOLLOWER_STALE_TIMEOUT_S,
    }
    return Parameters(**{**base, **overrides})


# The robot that the initializer of the tests names, and their fleet lists.
ROBOT = "so101_under_test"


async def answer_identity(h, model):
    """Answers the node's request for who the robot is with `model`."""
    responder = await h.mocks.deps.robot_identity.get_identity.next_request(TIMEOUT_S)
    await responder.respond(GetIdentityResponseData(robot=ROBOT, model=model, core_node="harness"))


async def answer_description(h, digest):
    """Answers the node's request for the robot's description with the SO-101
    model's files and `digest`."""
    responder = await h.mocks.deps.robot_identity.get_description.next_request(TIMEOUT_S)
    await responder.respond(
        GetDescriptionResponseData(urdf=MODEL.urdf, srdf=MODEL.srdf, meshes=[], digest=digest)
    )


async def answer_as_the_initializer_of(h, model):
    """Answers every request of the node for who the robot is and for its
    description as the initializer of a robot of `model` does, until cancelled."""
    served = robot_description_py.model(model)
    identity = h.mocks.deps.robot_identity.get_identity
    description = h.mocks.deps.robot_identity.get_description

    async def identities():
        while True:
            responder = await identity.next_request(TIMEOUT_S)
            await responder.respond(
                GetIdentityResponseData(robot="robot_under_test", model=model, core_node="harness")
            )

    async def descriptions():
        while True:
            responder = await description.next_request(TIMEOUT_S)
            await responder.respond(
                GetDescriptionResponseData(
                    urdf=served.urdf, srdf=served.srdf, meshes=[], digest=served.digest
                )
            )

    await asyncio.gather(identities(), descriptions())


IDENTITY = (0.0, 0.0, 0.0, 1.0)


class BaseTree:
    """transform_lookup's answers from a robot's tree of the robot frame on a
    base that odom places at each stamp of `base_at`, a mapping of a time (s)
    to the robot frame's (position, orientation) in odom, as the contract
    defines a lookup: where the source frame stood at source_timestamp in the
    target frame as it stands at target_timestamp, each None for the newest stamp,
    through odom, the root of the robot frame's chain; a frame in itself at
    one time stands at the origin. A frame other than odom and the robot frame
    is refused with unknown_frame, and a time the base holds no stamp of with
    extrapolation. The answer's timestamp is that of the target frame's
    place, None for one that holds at every time. An empty `base_at` is a robot
    on no base: its robot frame alone, which holds at every time. Each lookup
    waits for `answers`, which a test clears to hold them."""

    def __init__(self, base_at=None):
        self.base_at = dict(base_at or {})
        self.answers = asyncio.Event()
        self.answers.set()

    def _resolved(self, timestamp: float | None) -> float | None:
        if timestamp is not None or not self.base_at:
            return timestamp
        return max(self.base_at)

    def _in_odom(self, frame: str, timestamp: float | None):
        """Where `frame` stands in odom at `timestamp`."""
        if frame == "odom" or not self.base_at:
            return (0.0, 0.0, 0.0), IDENTITY
        if timestamp not in self.base_at:
            raise lookup_transform.Failure(
                lookup_transform.FailureKind.EXTRAPOLATION,
                f"the transform odom -> {ROBOT_FRAME} has no value at {timestamp}",
            )
        return self.base_at[timestamp]

    def answer(self, request) -> lookup_transform.ResponseData:
        for frame in (request.source_frame, request.target_frame):
            if frame != ROBOT_FRAME and (frame != "odom" or not self.base_at):
                raise lookup_transform.Failure(
                    lookup_transform.FailureKind.UNKNOWN_FRAME,
                    f"no transform of the tree names the frame {frame}",
                )
        source_at = self._resolved(request.source_timestamp)
        target_at = self._resolved(request.target_timestamp)
        source_position, source_orientation = self._in_odom(request.source_frame, source_at)
        target_position, target_orientation = self._in_odom(request.target_frame, target_at)
        turn_back = inverse(target_orientation)
        offset = tuple(s - t for s, t in zip(source_position, target_position))
        return lookup_transform.ResponseData(
            frame=request.target_frame,
            child_frame=request.source_frame,
            timestamp=target_at if self.base_at else None,
            position=list(rotate(turn_back, offset)),
            orientation=list(product(turn_back, source_orientation)),
        )


async def serve_tree(h, tree: BaseTree) -> None:
    """Answer every lookup_transform request of the node from `tree` until
    cancelled."""
    lookups = h.mocks.deps.transform_lookup.lookup_transform
    while True:
        try:
            request, responder = await lookups.next_request(TIMEOUT_S)
        except TimeoutError:
            continue
        await tree.answers.wait()
        try:
            answer = tree.answer(request)
        except lookup_transform.Failure as failure:
            await responder.respond_failure(failure.kind, failure.message)
            continue
        await responder.respond(answer)


def serve_fleet(h, fleet: ScriptedFleet) -> list[asyncio.Task]:
    """Serve `fleet` on the harness's mock of the target `fleet`: the node's
    follows of `changes` and its check_move. Gives the tasks that serve."""
    mock = h.mocks.deps.fleet
    return [
        serve_fleet_changes(peppygen, mock.changes, fleet),
        serve_fleet_check_move(peppygen, mock.check_move, fleet),
    ]


async def serving(h) -> None:
    """Return once the node serves its moves, its robot stop and its plan
    check, which it does from its first fleet listing on: its plan check
    then refuses a check of an arm it does not have."""
    request = check_arm_move_prod.RequestData(
        arm_name="no_arm",
        target=robot_frame_target(NEAR, IDENTITY, check_arm_move_prod.RequestDataTarget),
        duration_s=0.0,
    )
    with pytest.raises(check_arm_move_fx.Failure) as raised:
        await check_arm_move_fx.poll(h, request, TIMEOUT_S)
    assert raised.value.kind is check_arm_move_fx.FailureKind.REJECTED


@contextlib.asynccontextmanager
async def booted(parameters=None, tree=None, **options):
    """The node booted on `parameters` (make_parameters() when None) and the
    harness `options`, its initializer serving the description this backbone
    was built with, and its transform_lookup answering from `tree`, a robot
    on no base when None. Its fleet stays silent."""
    if parameters is None:
        parameters = make_parameters()
    async with harness.start(setup, parameters=parameters, **options) as h:
        server = asyncio.create_task(serve_tree(h, tree or BaseTree()))
        try:
            await answer_identity(h, MODEL.id)
            await answer_description(h, MODEL.digest)
            yield h
        finally:
            server.cancel()


@contextlib.asynccontextmanager
async def started_on_fleet(parameters=None, tree=None, fleet=None, **options):
    """The node booted as `booted` boots it, its daemon serving `fleet`, a
    ScriptedFleet of ROBOT with no halt and no lease unless given, once the
    node serves on its first listing of it."""
    fleet = fleet if fleet is not None else ScriptedFleet(ROBOT)
    async with booted(parameters, tree, **options) as h:
        servers = serve_fleet(h, fleet)
        try:
            await serving(h)
            yield h, fleet
        finally:
            for server in servers:
                server.cancel()


def halted_fleet() -> ScriptedFleet:
    """A ScriptedFleet of ROBOT whose stack HALTER halted."""
    fleet = ScriptedFleet(ROBOT)
    fleet.halt(HALTER)
    return fleet


@contextlib.asynccontextmanager
async def started(parameters=None, tree=None, **options):
    """The node booted as `booted` boots it, once it serves on the fleet
    listing of a stack that is not halted."""
    async with started_on_fleet(parameters, tree, **options) as (h, _fleet):
        yield h


def robot_frame_target(position, orientation, target=move_arm_prod.GoalRequestDataTarget):
    """A target of move_arm (or, with `target` its type, of check_arm_move) in
    the robot frame at the latest time."""
    return target(
        frame=ROBOT_FRAME, timestamp=None, position=list(position), orientation=list(orientation)
    )


def points_in(frame, timestamp, positions) -> check_positions_prod.RequestData:
    """A check_positions request of `positions` in `frame`, the robot frame for
    None, at `timestamp`."""
    return check_positions_prod.RequestData(
        frame=frame,
        timestamp=timestamp,
        points=[
            check_positions_prod.RequestDataPointsItem(position=list(position))
            for position in positions
        ],
    )


def in_robot_frame(positions) -> check_positions_prod.RequestData:
    """A check_positions request of `positions` in the robot frame at the latest time."""
    return points_in(ROBOT_FRAME, None, positions)


async def setup_returned(h):
    while not h.setup_finished():
        await asyncio.sleep(0.01)


async def leader_of(device, fixture: ModuleType, instance_id="leader"):
    """The publisher of the leader `instance_id`, the writer of `device` for
    as long as it is linked."""
    return await fixture.Publisher.declare(
        await device.writer_as(instance_id, WriteAccess.WhileLinked)
    )


async def joint_leader(h):
    """The publisher of the leader of the arm's joints, linked to `h`."""
    return await leader_of(h.devices.leader_arm, joint_setpoints_fx)


async def pose_leader(h):
    """The publisher of the leader of the arm's pose, linked to `h`."""
    return await leader_of(h.devices.leader_pose, pose_setpoints_fx)


async def gripper_leader(h):
    """The publisher of the leader of the gripper, linked to `h`."""
    return await leader_of(h.devices.leader_gripper, gripper_setpoints_fx)


async def next_arm_setpoint(h):
    """The next setpoint the arm's follower takes from the node."""
    _turn, setpoint = await h.mocks.deps.arm.joint_setpoints.next()
    return setpoint


async def next_gripper_setpoint(h):
    """The next setpoint the gripper's follower takes from the node."""
    _turn, setpoint = await h.mocks.deps.gripper.gripper_setpoints.next()
    return setpoint


async def publish_measured(h, positions=MEASURED, opening=0.0, stamp_s=None):
    """Publish the follower's state, stamped `stamp_s`, or the time of the
    machine's clock now when None."""
    stamp_s = time.time() if stamp_s is None else stamp_s
    await h.mocks.deps.arm.joint_states.publish(
        arm_states_topic.Message(
            timestamp=stamp_s, positions=positions, velocities=[], efforts=[]
        )
    )
    await h.mocks.deps.gripper.gripper_states.publish(
        gripper_states_topic.Message(
            timestamp=stamp_s, opening=opening, effort=0.0, max_effort=0.0
        )
    )


async def keep_measured_fresh(h, positions=MEASURED, opening=0.0):
    while True:
        await publish_measured(h, positions, opening)
        await asyncio.sleep(0.01)


async def feeding_measured(h, positions=MEASURED, opening=0.0) -> asyncio.Task:
    """Keeps the follower's measured state fresh and returns the feeder once
    the node holds it. The node refuses a goal until it has adopted the
    follower's state as its anchor, and it relays a sample up the leader
    slots only after adopting it, so one relayed arm state and one relayed
    gripper state gate every goal."""
    feeder = asyncio.create_task(keep_measured_fresh(h, positions, opening))
    try:
        await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), TIMEOUT_S)
        await asyncio.wait_for(h.emitted.leader_gripper_gripper_states.next(), TIMEOUT_S)
    except BaseException:
        feeder.cancel()
        raise
    return feeder


NS_PER_S = 1_000_000_000
# The time of the first tick of the tests' simulations (ns since the epoch),
# and the ticks of a simulated second: the 60 of Isaac, unless a test runs
# the 100 of MuJoCo and Waldo.
SIMULATION_START_NS = 1_700_000_000 * NS_PER_S
TICKS_PER_S = 60
# The control rate of the launchers' so101_backbone (Hz).
LAUNCHER_CONTROL_RATE_HZ = 60
# The most simulated time (s) a test's simulation runs for: a hang guard.
SIMULATION_LIMIT_S = 30.0


class Simulation:
    """The simulator of the clock domain of a node booted with
    clock="consumer": it ticks the instance's clock 1/`ticks_per_s` of
    simulated time apart and reports the follower's state at a tick's time,
    the follower standing at `positions` and `opening`, which a test moves.
    From `lead` on, a leader streams joints at each report.
    `taken` lists the setpoints an obeying follower took (see simulating)."""

    def __init__(self, h, positions, opening, ticks_per_s: int) -> None:
        self._h = h
        self.ticks_per_s = ticks_per_s
        self.ticks = 0
        self.positions = list(positions)
        self.opening = opening
        self._leader = None
        self._led_to: list[float] = []
        self.taken: list[tuple[str, object]] = []

    @property
    def now_s(self) -> float:
        """The time of the newest tick, as the instance's clock reads it."""
        return self._time_ns() / NS_PER_S

    def _time_ns(self) -> int:
        return SIMULATION_START_NS + round(self.ticks * NS_PER_S / self.ticks_per_s)

    async def tick(self, ticks: int = 1) -> None:
        """Tick the clock `ticks` ticks on, or back for a negative count, in
        one tick, which returns once the instance's clock reads it."""
        self.ticks += ticks
        await self._h.clock.tick(self._time_ns())

    async def lead(self, positions) -> None:
        """Link a leader that streams `positions` at each report from here
        on."""
        self._leader, self._led_to = await joint_leader(self._h), positions

    async def report(self) -> None:
        """Report the follower's state at the newest tick, and return once the
        node holds it, which it relays up the leader slots."""
        if self._leader is not None:
            await publish_leader_target(self._leader, self._led_to, self.now_s)
        await publish_measured(self._h, self.positions, self.opening, self.now_s)
        emitted = self._h.emitted
        await asyncio.wait_for(emitted.leader_arm_joint_states.next(), TIMEOUT_S)
        await asyncio.wait_for(emitted.leader_gripper_gripper_states.next(), TIMEOUT_S)

    async def frame(self) -> None:
        """A tick, then the follower's state at it."""
        await self.tick()
        await self.report()

    async def run_until(self, awaitable):
        """What `awaitable` gives, frames running until it gives it, for at
        most SIMULATION_LIMIT_S of simulated time."""
        waiting = asyncio.ensure_future(awaitable)
        try:
            while not waiting.done():
                assert self.ticks < SIMULATION_LIMIT_S * self.ticks_per_s, "the simulation ran out"
                await self.frame()
            return waiting.result()
        finally:
            waiting.cancel()


@contextlib.asynccontextmanager
async def simulating(h, positions=MEASURED, opening=0.0, obeys=False, ticks_per_s=TICKS_PER_S):
    """The Simulation of `h` at `ticks_per_s`, from its first tick, at which
    the follower reports its state. With `obeys`, the follower stands on each
    setpoint it takes, which `taken` lists in the order it took them, each as
    ("arm", positions) or ("gripper", opening)."""
    simulation = Simulation(h, positions, opening, ticks_per_s)

    async def take_arm_setpoints():
        while True:
            setpoint = await next_arm_setpoint(h)
            simulation.positions = list(setpoint.positions)
            simulation.taken.append(("arm", simulation.positions))

    async def take_gripper_setpoints():
        while True:
            setpoint = await next_gripper_setpoint(h)
            simulation.opening = setpoint.opening
            simulation.taken.append(("gripper", setpoint.opening))

    takers = (
        [asyncio.create_task(take()) for take in (take_arm_setpoints, take_gripper_setpoints)]
        if obeys
        else []
    )
    try:
        # The first tick, at the domain's start.
        await simulation.tick(0)
        await simulation.report()
        yield simulation
    finally:
        for taker in takers:
            taker.cancel()


async def next_arm_setpoint_where(h, matches) -> list[float]:
    """The positions of the next downstream arm setpoint that `matches`
    accepts, each read bounded by TIMEOUT_S."""
    while True:
        setpoint = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
        if matches(setpoint.positions):
            return setpoint.positions


async def arm_commanded_back_to(h, stood) -> None:
    """Read the downstream arm setpoints of a move that left the arm behind
    at `stood` until one commands the arm there again: the setpoints first
    run ahead of `stood`, then one lands on it."""
    await next_arm_setpoint_where(h, lambda positions: positions != pytest.approx(stood))
    await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(stood))


async def test_the_joints_stream_passes_through_unchanged_and_relays_state():
    transparent = {f"max_joint_velocity_rad_s_{joint}": 1e9 for joint in range(1, 6)}
    async with started(parameters=make_parameters(**transparent)) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        try:
            # The relay carries the measured state back up the leader slot.
            relayed = await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), TIMEOUT_S)
            assert relayed.positions == pytest.approx(MEASURED)

            target = [p + 1.0 for p in MEASURED]
            stamps: list[float] = []
            streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), target, stamps))
            try:
                first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
                # Pass-through: the leader's exact values go downstream (the
                # target lies inside the joint limits, and the joint velocity
                # limits and the EE cap are transparent here).
                assert first.positions == pytest.approx(target)
                assert first.efforts == []
                # And the downstream stamp is the leader's capture stamp,
                # not this node's publish time.
                assert any(
                    abs(first.timestamp - s) < 1e-6 for s in stamps
                )
            finally:
                streamer.cancel()
        finally:
            feeder.cancel()


async def test_the_backbone_checks_the_served_description_after_its_setup_returned():
    # Setup returns before the initializer answers: it may start after this node.
    async with harness.start(setup, parameters=make_parameters()) as h:
        await asyncio.wait_for(setup_returned(h), TIMEOUT_S)
        await answer_identity(h, MODEL.id)
        await answer_description(h, MODEL.digest)


async def test_a_backbone_whose_initializer_serves_another_description_ends():
    other = "the digest of another description"
    refusal = (
        f"serves the description {other} of so101, and this backbone was built with {MODEL.digest}"
    )
    async with harness.start(setup, parameters=make_parameters()) as h:
        # The check this test runs asks beside the one the node runs; the
        # initializer answers both with the other description.
        checking = asyncio.ensure_future(description_check.check(h.node_runner))
        await answer_identity(h, MODEL.id)
        await answer_identity(h, MODEL.id)
        await answer_description(h, other)
        await answer_description(h, other)
        with pytest.raises(ValueError, match=refusal):
            await asyncio.wait_for(checking, TIMEOUT_S)


async def test_a_backbone_whose_initializer_serves_another_model_ends_naming_both():
    other = "openarm_v2"
    refusal = (
        f"the robot's initializer serves model {other}, and this backbone drives so101: "
        "link robot_identity to the initializer of an so101 robot"
    )
    async with harness.start(setup, parameters=make_parameters()) as h:
        # The check this test runs asks beside the one the node runs; the
        # initializer of an OpenArm v2 answers both.
        checking = asyncio.ensure_future(description_check.check(h.node_runner))
        initializer = asyncio.ensure_future(answer_as_the_initializer_of(h, other))
        try:
            with pytest.raises(ValueError, match=refusal):
                await asyncio.wait_for(checking, TIMEOUT_S)
        finally:
            initializer.cancel()


async def test_the_limb_names_are_answered_before_any_snapshot():
    # No follower reports here, so no readout has been published: the names
    # and the joint count behind them come from the robot itself.
    async with started() as h:
        names = await get_limb_names_fx.poll(h, TIMEOUT_S)
        assert names.arm_names == ["arm"]
        assert names.joints_per_arm == [5]
        assert names.gripper_names == ["gripper"]


async def next_stamped_from(subscription, timestamp: float):
    """The first message of `subscription` stamped at `timestamp` or later,
    each read bounded by TIMEOUT_S."""
    while True:
        message = await asyncio.wait_for(subscription.next(), TIMEOUT_S)
        if message.timestamp >= timestamp:
            return message


async def snapshot_with_its_transforms(h):
    """A limb_states snapshot and the transforms message of the same stamp,
    read in step, so a message either subscription dropped is passed over."""
    limb, tree = h.emitted.limb_state_limb_states, h.emitted.transforms_transforms
    snapshot = await next_stamped_from(limb, -math.inf)
    message = await next_stamped_from(tree, snapshot.timestamp)
    while message.timestamp != snapshot.timestamp:
        snapshot = await next_stamped_from(limb, message.timestamp)
        if snapshot.timestamp != message.timestamp:
            message = await next_stamped_from(tree, snapshot.timestamp)
    return snapshot, message


async def test_each_snapshot_goes_out_with_the_transforms_of_its_joints():
    # The process starts within the harness's start, so the start every
    # message carries lies between the two clock readings around it.
    before_start_s = time.time()
    async with started() as h:
        after_start_s = time.time()
        feeder = await feeding_measured(h, opening=0.5)
        try:
            snapshot, message = await snapshot_with_its_transforms(h)
            later = await next_stamped_from(h.emitted.transforms_transforms, math.nextafter(message.timestamp, math.inf))
        finally:
            feeder.cancel()

    assert message.timestamp == snapshot.timestamp
    assert before_start_s <= message.start_timestamp <= after_start_s
    assert later.start_timestamp == message.start_timestamp
    fixed = [(t.parent, t.child, t.position, t.orientation) for t in DESCRIPTION.fixed_transforms()]
    moving = [(t.frame, t.child_frame, t.position, t.orientation) for t in message.transforms]
    position, orientation = place_in_robot_frame(fixed + moving, ARM.grasp_link)
    (grasp_point,) = snapshot.grasp_points
    assert snapshot.frame == ROBOT_FRAME
    assert max(abs(a - b) for a, b in zip(position, grasp_point.position)) <= TREE_TOLERANCE
    assert angle_shortest_path(orientation, grasp_point.orientation) <= TREE_TOLERANCE


async def test_malformed_follower_state_neither_anchors_nor_relays():
    # Measured state is a trust boundary: a NaN vector must not become a
    # governor anchor, and must not be relayed upstream as if the follower
    # had said something coherent. Wrong-length vectors are the contract's
    # job now and cannot even be built; see the cardinality test below.
    async with started() as h:
        for positions in ([float("nan")] * 5,):
            await h.mocks.deps.arm.joint_states.publish(
                arm_states_topic.Message(
                    timestamp=time.time(), positions=positions, velocities=[], efforts=[]
                )
            )
        await asyncio.sleep(0.2)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), 0.3)

        # A well-formed sample still gets through, so the drop was the guard
        # and not a dead relay.
        await publish_measured(h)
        relayed = await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), TIMEOUT_S)
        assert relayed.positions == pytest.approx(MEASURED)


async def test_backlog_replayed_follower_state_is_not_anchored_or_relayed():
    # Peppy subscriptions are per-producer FIFOs, so a backlog drained after
    # a stall arrives with fresh arrival stamps; only the producer's wire
    # stamp can tell it apart from current measurement.
    async with started() as h:
        await h.mocks.deps.arm.joint_states.publish(
            arm_states_topic.Message(
                timestamp=time.time() - 60.0, positions=MEASURED, velocities=[], efforts=[]
            )
        )
        await asyncio.sleep(0.2)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), 0.3)


async def test_pose_mode_streams_downstream_under_the_leader_capture_stamp():
    # The pose path reads a different upstream slot, solves IK inside the
    # tick, and rate-steps the result; none of that may cost the leader's
    # capture stamp, or the follower's wire-age deadman judges this node's
    # publish time instead of when the headset sampled the hand.
    async with started(
        parameters=make_parameters(upstream_mode="pose"),
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        stamps: list[float] = []
        streamer = asyncio.create_task(
            _stream_leader_pose(
                await pose_leader(h), ROBOT_FRAME, ((0.15, 0.0, 0.2), IDENTITY), stamps
            )
        )
        try:
            downstream = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            assert len(downstream.positions) == 5
            assert downstream.efforts == []
            assert _one_of(stamps, downstream.timestamp), (
                "the pose stream published under this node's clock, not the leader's stamp"
            )
        finally:
            streamer.cancel()
            feeder.cancel()


async def publish_leader_target(leader, target, stamp_s: float) -> None:
    """Publish `target` on the joint stream of `leader`, stamped `stamp_s`."""
    await leader.publish(
        leader_setpoints_topic.Message(
            timestamp=stamp_s, positions=list(target), velocities=[], efforts=[]
        )
    )


async def _stream_leader_target(leader, target, stamps: list[float], stamp_of=time.time):
    """Publish `target` on the joint stream of `leader` every 20 ms until
    cancelled, each stamped at the time `stamp_of` gives as it is sent,
    appended to `stamps`."""
    while True:
        stamp = stamp_of()
        stamps.append(stamp)
        await publish_leader_target(leader, target, stamp)
        await asyncio.sleep(0.02)


async def _stream_leader_pose(leader, frame, pose, stamps: list, timestamp_of=time.time):
    """Publish `pose` (position, orientation) in `frame` on the pose stream of
    `leader` every 20 ms until cancelled, each at the time `timestamp_of` gives
    as it is sent, None for the latest time, appended to `stamps`."""
    position, orientation = pose
    while True:
        stamp = timestamp_of()
        stamps.append(stamp)
        await leader.publish(
            leader_pose_topic.Message(
                frame=frame,
                timestamp=stamp,
                position=list(position),
                orientation=list(orientation),
            )
        )
        await asyncio.sleep(0.02)


def _one_of(stamps: list, timestamp: float) -> bool:
    """Whether `timestamp`, as the wire carries it, is one of `stamps`."""
    return any(abs(timestamp - stamp) < 1e-6 for stamp in stamps)


async def test_move_arm_joints_completes_and_reports():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # The mocked follower keeps measuring MEASURED, within the 0.1 rad
            # settle tolerance of every joint's target, so the move completes
            # at its planned end.
            target = [p + 0.05 for p in MEASURED]
            goal = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm", joint_positions=target, duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED
            assert result.data.final_joint_positions == pytest.approx(MEASURED)
            # The trajectory's last downstream setpoint lands on the target.
            last = None
            while True:
                try:
                    last = await asyncio.wait_for(next_arm_setpoint(h), 0.5)
                except TimeoutError:
                    break
            assert last is not None
            assert last.positions == pytest.approx(target)
        finally:
            feeder.cancel()


async def test_a_joint_path_completes_and_reports():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # The path turns at its inner waypoint and ends on the target. The
            # mocked follower keeps measuring MEASURED, within the 0.1 rad
            # settle tolerance of every joint's target, so the move completes
            # at its planned end.
            inner = [MEASURED[0] + 0.3, *MEASURED[1:]]
            target = [p + 0.05 for p in MEASURED]
            goal = await execute_joint_path_fx.send_goal(
                h, joint_path_goal(inner, target, expected_start=MEASURED), TIMEOUT_S
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == execute_joint_path_fx.ResultStatus.COMPLETED
            assert path_result_joints(result.data.arms) == pytest.approx(MEASURED)
            # The trajectory's last downstream setpoint lands on the target.
            last = None
            while True:
                try:
                    last = await asyncio.wait_for(next_arm_setpoint(h), 0.5)
                except TimeoutError:
                    break
            assert last is not None
            assert last.positions == pytest.approx(target)
        finally:
            feeder.cancel()


async def test_move_arm_joints_outside_its_tolerances_fails_with_timeout():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # The mocked follower never leaves MEASURED, 0.2 rad from every
            # joint's target, outside the 0.1 rad tolerance.
            goal = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.2 for p in MEASURED],
                    duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=0.3,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.FAILED
            # A failed goal gives no result.
            assert result.data is None
            assert result.failure.kind is move_arm_joints_fx.FailureKind.TIMEOUT
            # Every joint is 0.2 rad short; the one named is whichever float
            # sum lands a few ulps farther out.
            assert re.fullmatch(
                r"still 0\.200 rad from the target at joint [1-5], \d+\.\d s after the planned end",
                result.failure.message,
            ), result.failure.message
            # The failed move commands the arm where it stands.
            await arm_commanded_back_to(h, MEASURED)
        finally:
            feeder.cancel()


async def test_a_blocked_arm_completes_its_move_on_contact_and_is_commanded_where_it_stands():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # The mocked follower never leaves MEASURED, as an arm that an
            # object blocks, 0.2 rad from every joint's target: its grasp
            # point falls farther than the goal's contact gap behind the
            # commanded one.
            goal = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.2 for p in MEASURED],
                    duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=0.3,
                    contact_gap_m=0.005,
                ),
                TIMEOUT_S,
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED
            assert result.data.ended_on_contact
            assert result.data.final_joint_positions == pytest.approx(MEASURED)
            await arm_commanded_back_to(h, MEASURED)
        finally:
            feeder.cancel()


async def test_a_joint_path_outside_its_tolerances_fails_with_timeout():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # The mocked follower never leaves MEASURED, 0.2 rad from every
            # joint's target, outside the 0.1 rad tolerance.
            goal = await execute_joint_path_fx.send_goal(
                h, joint_path_goal([p + 0.2 for p in MEASURED], settle_timeout_s=0.3), TIMEOUT_S
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == execute_joint_path_fx.ResultStatus.FAILED
            # A failed goal gives no result.
            assert result.data is None
            assert result.failure.kind is execute_joint_path_fx.FailureKind.TIMEOUT
            # Every joint is 0.2 rad short; the one named is whichever float
            # sum lands a few ulps farther out.
            assert re.fullmatch(
                r"still 0\.200 rad from the target at joint [1-5], \d+\.\d s after the planned end",
                result.failure.message,
            ), result.failure.message
        finally:
            feeder.cancel()


async def test_second_goal_is_refused_while_busy_and_a_cancel_ends_the_first():
    async with started() as h:
        # The in-flight goal outlives follower_stale_timeout_s, and a plan
        # failed for staleness would cancel before cancel_goal ever runs.
        feeder = await feeding_measured(h)
        try:
            slow = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.5 for p in MEASURED],
                    duration_s=5.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert slow.accepted
            second = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm", joint_positions=MEASURED, duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert second.refusal == move_arm_joints_fx.Failure(
                move_arm_joints_fx.FailureKind.PRECONDITION_FAILED,
                "arm is already executing a motion",
            )
            cancel = await slow.cancel_goal(TIMEOUT_S)
            assert cancel.state == move_arm_joints_fx.CancelState.SIGNALLED
            result = await slow.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == "cancelled by its caller"
            assert len(result.data.final_joint_positions) == 5
        finally:
            feeder.cancel()


async def test_a_goal_of_either_joint_member_is_refused_while_a_path_runs():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            slow = await execute_joint_path_fx.send_goal(
                h, joint_path_goal([p + 0.5 for p in MEASURED], duration_s=5.0), TIMEOUT_S
            )
            assert slow.accepted
            # A second goal of either joint-space member finds the arm busy.
            second = await execute_joint_path_fx.send_goal(
                h, joint_path_goal(MEASURED), TIMEOUT_S
            )
            assert second.refusal == execute_joint_path_fx.Failure(
                execute_joint_path_fx.FailureKind.PRECONDITION_FAILED,
                "arm is already executing a motion",
            )
            joints = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm", joint_positions=MEASURED, duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert joints.refusal == move_arm_joints_fx.Failure(
                move_arm_joints_fx.FailureKind.PRECONDITION_FAILED,
                "arm is already executing a motion",
            )
            cancel = await slow.cancel_goal(TIMEOUT_S)
            assert cancel.state == execute_joint_path_fx.CancelState.SIGNALLED
            result = await slow.get_result(TIMEOUT_S)
            assert result.status == execute_joint_path_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == "cancelled by its caller"
            assert len(path_result_joints(result.data.arms)) == 5
        finally:
            feeder.cancel()


async def test_goal_without_follower_state_is_refused():
    async with started() as h:
        goal = await move_arm_joints_fx.send_goal(
            h,
            move_arm_joints_prod.GoalRequestData(
                arm_name="arm", joint_positions=MEASURED, duration_s=0.0,
                settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                contact_gap_m=None,
            ),
            TIMEOUT_S,
        )
        assert goal.refusal.kind is move_arm_joints_fx.FailureKind.RESOURCE_UNAVAILABLE
        assert "no fresh follower state" in goal.refusal.message


async def test_a_joint_path_without_follower_state_is_refused():
    async with started() as h:
        goal = await execute_joint_path_fx.send_goal(h, joint_path_goal(MEASURED), TIMEOUT_S)
        assert goal.refusal.kind is execute_joint_path_fx.FailureKind.RESOURCE_UNAVAILABLE
        assert "no fresh follower state" in goal.refusal.message


async def test_posture_and_gripper_actions():
    async with started() as h:
        # The mocked follower stands at Ready, so move_to_ready settles there.
        feeder = await feeding_measured(h, positions=postures.READY_POSITIONS_RAD)
        try:
            posture = await move_to_ready_fx.send_goal(
                h,
                move_to_ready_prod.GoalRequestData(duration_s=0.0),
                TIMEOUT_S,
            )
            assert posture.accepted
            result = await posture.get_result(TIMEOUT_S)
            assert result.status == move_to_ready_fx.ResultStatus.COMPLETED

            grip = await move_gripper_fx.send_goal(
                h,
                move_gripper_prod.GoalRequestData(
                    gripper_name="gripper", opening=0.5, max_effort=None, settle_timeout_s=2.0
                ),
                TIMEOUT_S,
            )
            assert grip.accepted
            grip_result = await grip.get_result(TIMEOUT_S)
            assert grip_result.status == move_gripper_fx.ResultStatus.COMPLETED
            # The mocked follower never moves its jaws: past the planned end
            # of its travel the goal finds them standing still and reports
            # where they stand.
            assert grip_result.data.settled
            assert grip_result.data.final_opening == 0.0
            assert grip_result.data.action_time >= GRIPPER_STILL_WINDOW_S
            # The ramp's last downstream opening is the target.
            last = None
            while True:
                try:
                    last = await asyncio.wait_for(next_gripper_setpoint(h), 0.5)
                except TimeoutError:
                    break
            assert last is not None
            assert math.isclose(last.opening, 0.5)
        finally:
            feeder.cancel()


async def test_a_posture_result_names_the_arm_and_its_measured_grasp_point():
    # One scenario for two facts of the result of each posture move:
    # - the result names the arm;
    # - it gives the grasp point of the measured joints, not of the posture.
    # The mocked follower measures the arm 0.05 rad off the posture in every
    # joint, inside the posture's settle.
    kinematics = Kinematics(urdf_path())
    async with started(clock="consumer") as h, simulating(h) as simulation:
        for production, fixture, posture in (
            (move_to_ready_prod, move_to_ready_fx, postures.READY_POSITIONS_RAD),
            (move_to_home_prod, move_to_home_fx, postures.HOME_POSITIONS_RAD),
        ):
            near = [p + 0.05 for p in posture]
            measured_position, measured_orientation = kinematics.forward_kinematics(near)
            simulation.positions = near
            await simulation.frame()
            goal = await fixture.send_goal(
                h,
                production.GoalRequestData(duration_s=0.0),
                TIMEOUT_S,
            )
            assert goal.accepted
            result = await simulation.run_until(goal.get_result(TIMEOUT_S))
            assert result.status == fixture.ResultStatus.COMPLETED
            assert (result.data.frame, result.data.arm_names) == (ROBOT_FRAME, ["arm"])
            assert result.data.timestamp > 0.0, "the capture time of the measurement"
            (grasp_point,) = result.data.grasp_points
            assert grasp_point.position == pytest.approx(list(measured_position))
            assert grasp_point.orientation == pytest.approx(list(measured_orientation))
            posture_position, _orientation = kinematics.forward_kinematics(posture)
            assert math.dist(grasp_point.position, posture_position) > 1e-3


async def test_move_to_home_closes_the_gripper_before_the_arm_moves():
    # The mocked follower stands on each setpoint, from Ready with the
    # gripper fully open. The goal completes once the arm stands at Home, so
    # every setpoint that counts is taken when its result comes.
    async with (
        started(clock="consumer") as h,
        simulating(h, postures.READY_POSITIONS_RAD, 1.0, obeys=True) as simulation,
    ):
        goal = await move_to_home_fx.send_goal(
            h,
            move_to_home_prod.GoalRequestData(duration_s=0.0),
            TIMEOUT_S,
        )
        assert goal.accepted
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert result.status == move_to_home_fx.ResultStatus.COMPLETED
        assert result.data.arm_names == ["arm"]

        taken = simulation.taken
        limbs = [limb for limb, _setpoint in taken]
        assert "arm" in limbs, "move_to_home sent the arm no setpoint"
        arm_starts = limbs.index("arm")
        assert "gripper" not in limbs[arm_starts:], "the arm moved before the close ended"
        # The close ramps the gripper down from fully open to closed.
        openings = [setpoint for limb, setpoint in taken if limb == "gripper"]
        assert openings, "move_to_home sent the gripper no opening"
        assert openings == sorted(openings, reverse=True)
        assert openings[-1] == 0.0
        # The arm then leaves Ready and stands at Home, within the
        # tolerance of a posture move.
        arm_setpoints = [setpoint for limb, setpoint in taken if limb == "arm"]
        assert arm_setpoints[-1] == pytest.approx(postures.HOME_POSITIONS_RAD, abs=0.1)


async def test_a_posture_the_arm_does_not_reach_fails_with_timeout():
    # The mocked follower always measures MEASURED, as an arm that an object
    # holds where it stands: move_to_ready fails, naming the joint.
    async with started(clock="consumer") as h, simulating(h) as simulation:
        goal = await move_to_ready_fx.send_goal(
            h,
            move_to_ready_prod.GoalRequestData(duration_s=0.0),
            TIMEOUT_S,
        )
        assert goal.accepted
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert result.status == move_to_ready_fx.ResultStatus.FAILED
        assert result.failure.kind is move_to_ready_fx.FailureKind.TIMEOUT
        assert " rad from the target at joint 5, " in result.failure.message


async def test_a_max_effort_is_accepted_and_ignored():
    # Contract semantics: an absent max_effort is no preference, a positive
    # one a preference the implementer may ignore; the action runs the
    # opening either way, so generic limb_motion clients work unmodified.
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            goal = await move_gripper_fx.send_goal(
                h,
                move_gripper_prod.GoalRequestData(
                    gripper_name="gripper", opening=0.5, max_effort=2.0, settle_timeout_s=2.0
                ),
                TIMEOUT_S,
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == move_gripper_fx.ResultStatus.COMPLETED
        finally:
            feeder.cancel()


async def test_a_gripper_goals_max_effort_never_reaches_the_follower():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            goal = await move_gripper_fx.send_goal(
                h,
                move_gripper_prod.GoalRequestData(
                    gripper_name="gripper", opening=0.5, max_effort=2.0, settle_timeout_s=2.0
                ),
                TIMEOUT_S,
            )
            assert goal.accepted
            # No leader sends gripper setpoints. Thus the first setpoint that
            # the follower receives is a step of this goal to its opening.
            setpoint = await asyncio.wait_for(next_gripper_setpoint(h), TIMEOUT_S)
            assert 0.0 < setpoint.opening <= 0.5
            assert setpoint.max_effort == 0.0
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == move_gripper_fx.ResultStatus.COMPLETED
        finally:
            feeder.cancel()


async def test_malformed_pose_goal_is_refused_and_the_server_survives():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # A zero quaternion once killed the move_arm server permanently.
            bad = await move_arm_fx.send_goal(
                h,
                move_arm_prod.GoalRequestData(
                    arm_name="arm",
                    target=robot_frame_target([0.1, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0]),
                    duration_s=0.0,
                    settle_position_tolerance_m=0.01,
                    settle_orientation_tolerance_rad=0.5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert bad.refusal.kind is move_arm_fx.FailureKind.REJECTED
            assert bad.refusal.message.startswith(
                "the target: the orientation [0, 0, 0, 0] has a squared norm of 0,"
            ), bad.refusal.message
            # The server must still decide the next goal (reachability of the
            # target pose is not the point; a decision is).
            again = await move_arm_fx.send_goal(
                h,
                move_arm_prod.GoalRequestData(
                    arm_name="arm",
                    target=robot_frame_target([0.0, 0.0, 0.42], [0.0, 0.0, 0.0, 1.0]),
                    duration_s=0.0,
                    settle_position_tolerance_m=0.01,
                    settle_orientation_tolerance_rad=0.5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            if not again.accepted:
                assert "squared norm" not in again.refusal.message
        finally:
            feeder.cancel()


async def test_out_of_limit_goal_is_refused():
    async with started() as h:
        await publish_measured(h)
        goal = await move_arm_joints_fx.send_goal(
            h,
            move_arm_joints_prod.GoalRequestData(
                arm_name="arm", joint_positions=[9.0] * 5, duration_s=0.0,
                settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                contact_gap_m=None,
            ),
            TIMEOUT_S,
        )
        assert goal.refusal == move_arm_joints_fx.Failure(
            move_arm_joints_fx.FailureKind.REJECTED,
            "the target puts joint 1 at 9.0 rad, outside its limits [-1.91986, 1.91986]",
        )


async def test_unknown_arm_name_is_refused():
    async with started() as h:
        await publish_measured(h)
        goal = await move_arm_joints_fx.send_goal(
            h,
            move_arm_joints_prod.GoalRequestData(
                arm_name="left_arm", joint_positions=MEASURED, duration_s=0.0,
                settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                contact_gap_m=None,
            ),
            TIMEOUT_S,
        )
        assert goal.refusal.kind is move_arm_joints_fx.FailureKind.REJECTED
        assert "unknown arm_name" in goal.refusal.message


async def test_a_joint_path_goal_this_robot_does_not_take_is_refused():
    async with started() as h:
        await publish_measured(h)
        for goal_data, refusal in (
            (
                joint_path_goal(MEASURED, [9.0] * 5),
                "waypoint 2 puts joint 1 at 9.0 rad, outside its limits [-1.91986, 1.91986]",
            ),
            (
                joint_path_goal(MEASURED, arm_names=["left_arm"]),
                'unknown arm_name: this robot\'s arm is "arm"',
            ),
            (
                joint_path_goal(MEASURED, arm_names=["arm", "arm"]),
                'arms must name this robot\'s arm, "arm", once',
            ),
            (
                joint_path_goal(MEASURED, arm_names=[]),
                'arms must name this robot\'s arm, "arm", once',
            ),
            # The manifest leaves the expected start free: the handler
            # refuses another length, the empty placeholder included, saying
            # to leave it out.
            (
                joint_path_goal(MEASURED, expected_start=[0.0] * 4),
                "expected_start_joint_positions has 4 joint positions: give one per joint of "
                "the arm, 5, or leave it out for no start check",
            ),
            (
                joint_path_goal(MEASURED, expected_start=[]),
                "expected_start_joint_positions has 0 joint positions: give one per joint of "
                "the arm, 5, or leave it out for no start check",
            ),
        ):
            goal = await execute_joint_path_fx.send_goal(h, goal_data, TIMEOUT_S)
            assert goal.refusal == execute_joint_path_fx.Failure(
                execute_joint_path_fx.FailureKind.REJECTED, refusal
            )


async def test_a_path_runs_on_its_expected_start_or_none_and_fails_away_from_it():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # Joint 2 stands 0.2 rad from where the caller expects it, past
            # the start tolerance: the goal is accepted, and fails with no
            # result.
            assert START_TOLERANCE_RAD < 0.2
            expected = [MEASURED[0], MEASURED[1] + 0.2, *MEASURED[2:]]
            target = [p + 0.05 for p in MEASURED]
            away = await execute_joint_path_fx.send_goal(
                h, joint_path_goal(target, expected_start=expected), TIMEOUT_S
            )
            assert away.accepted
            failed = await away.get_result(TIMEOUT_S)
            assert failed.status == execute_joint_path_fx.ResultStatus.FAILED
            assert failed.data is None
            assert failed.failure.kind is execute_joint_path_fx.FailureKind.PRECONDITION_FAILED
            assert failed.failure.message.startswith(
                "arm stands 0.200 rad from expected_start_joint_positions at joint 2"
            ), failed.failure.message
            # The arm stands on the expected start, or the goal names none,
            # which is not checked: the path runs.
            for expected_start in (MEASURED, None):
                on = await execute_joint_path_fx.send_goal(
                    h, joint_path_goal(target, expected_start=expected_start), TIMEOUT_S
                )
                assert on.accepted
                result = await on.get_result(TIMEOUT_S)
                assert result.status == execute_joint_path_fx.ResultStatus.COMPLETED
        finally:
            feeder.cancel()


async def test_a_path_past_the_ceiling_at_the_caps_fails_with_rejected():
    # At 0.03 rad/s a leg of 1 rad on joint 1 takes some 33 s, and the path
    # out and back some 67 s, past the 60 s ceiling: the goal is accepted,
    # and fails with no result.
    slow = {f"max_joint_velocity_rad_s_{joint}": 0.03 for joint in range(1, 6)}
    out = [MEASURED[0] + 1.0, *MEASURED[1:]]
    out_and_back_s = JointTrajectory.through(
        (MEASURED, out, MEASURED), (0.03,) * 5, (MAX_JOINT_ACCELERATION_RAD_S2,) * 5, 0.0
    ).duration_s
    assert out_and_back_s > 60.0
    async with started(parameters=make_parameters(**slow)) as h:
        feeder = await feeding_measured(h)
        try:
            goal = await execute_joint_path_fx.send_goal(
                h, joint_path_goal(out, MEASURED), TIMEOUT_S
            )
            assert goal.accepted
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == execute_joint_path_fx.ResultStatus.FAILED
            assert result.data is None
            assert result.failure == execute_joint_path_fx.Failure(
                execute_joint_path_fx.FailureKind.REJECTED,
                f"the joint velocity and acceleration caps take {out_and_back_s:.1f} s to run "
                "this path, past the 60 s a move may take; split it into paths of fewer waypoints",
            )
        finally:
            feeder.cancel()


async def test_stale_timestamped_leader_input_is_dropped():
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            # Legal shape, ancient capture stamp: the age gate must drop it,
            # so nothing streams downstream.
            leader = await joint_leader(h)
            for _ in range(5):
                await leader.publish(
                    leader_setpoints_topic.Message(
                        timestamp=time.time() - 60.0,
                        positions=[1.0] * 5,
                        velocities=[],
                        efforts=[],
                    )
                )
                await asyncio.sleep(0.02)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(next_arm_setpoint(h), 0.4)
        finally:
            feeder.cancel()


async def test_the_wire_refuses_a_joint_path_waypoint_of_the_wrong_width():
    """The manifest pins each waypoint of a joint path to five joints, so a
    goal with a waypoint of another width cannot be put on the wire. Asserted
    here for the reason the test below gives."""
    async with started() as h:
        with pytest.raises(ValueError, match="expected 5"):
            await execute_joint_path_fx.send_goal(
                h, joint_path_goal(MEASURED, [0.0] * 4), TIMEOUT_S
            )


async def test_the_wire_refuses_a_joint_vector_of_the_wrong_width():
    """The manifest pins joint_link positions to five, so a wrong-width
    vector cannot be put on the wire at all. Asserted here because a refine
    block is easy to drop from a manifest by accident, and its loss would be
    invisible: the node would simply go back to trusting whatever arrived."""
    with pytest.raises(ValueError, match="expected 5"):
        leader_joint_states_topic.build_message(
            timestamp=time.time(), positions=[0.0] * 4, velocities=[], efforts=[]
        )


async def assert_announced(h, reason: str) -> None:
    """The next announcement on robot_stop's stops: the stop of `reason`,
    sent by the instance of the harness."""
    announced = await asyncio.wait_for(h.emitted.robot_stop_stops.next(), TIMEOUT_S)
    assert announced is not None, "stops subscription closed"
    assert announced.reason == reason
    assert announced.sender_core_node == harness.FIXTURE_CORE_NODE
    assert announced.sender_instance == harness.FIXTURE_INSTANCE_ID


async def test_a_step_sends_the_grippers_setpoint_before_the_arms(monkeypatch):
    # What each step of the control loop sent, in order.
    steps = []
    both_sent = asyncio.Event()
    arm_tick = Coordinator.arm_tick

    def beginning_a_step(self, now):
        steps.append([])
        return arm_tick(self, now)

    def recording(limb, published):
        def record(self, delivered, command):
            steps[-1].append(limb)
            if len(steps[-1]) == 2:
                both_sent.set()
            published(self, delivered, command)

        return record

    monkeypatch.setattr(Coordinator, "arm_tick", beginning_a_step)
    for limb in ("arm", "gripper"):
        name = f"{limb}_published"
        monkeypatch.setattr(Coordinator, name, recording(limb, getattr(Coordinator, name)))
    # A gripper rate of 0.1 per second keeps the full-travel gripper move in
    # flight while the arm moves.
    async with started(parameters=make_parameters(max_gripper_rate_frac_s=0.1)) as h:
        feeder = await feeding_measured(h)
        try:
            jaws = await move_gripper_fx.send_goal(
                h,
                move_gripper_prod.GoalRequestData(
                    gripper_name="gripper", opening=1.0, max_effort=None, settle_timeout_s=2.0
                ),
                TIMEOUT_S,
            )
            assert jaws.accepted
            arm = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.5 for p in MEASURED],
                    duration_s=5.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert arm.accepted
            await asyncio.wait_for(both_sent.wait(), TIMEOUT_S)
            assert next(sent for sent in steps if len(sent) == 2) == ["gripper", "arm"]
        finally:
            feeder.cancel()


async def test_a_stop_ends_the_moves_in_flight_and_a_later_goal_runs():
    # A gripper rate of 0.1 per second gives the full-travel gripper move
    # below a planned end 10 s out, so the stop finds it in flight.
    async with started(
        parameters=make_parameters(max_gripper_rate_frac_s=0.1)
    ) as h:
        feeder = await feeding_measured(h)
        try:
            idle = await robot_stop_fx.poll(
                h, robot_stop_prod.RequestData(reason="nothing yet"), TIMEOUT_S
            )
            assert idle.stopped == []
            # A stop that ends nothing is announced all the same.
            await assert_announced(h, "nothing yet")

            slow = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.5 for p in MEASURED],
                    duration_s=5.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert slow.accepted
            jaws = await move_gripper_fx.send_goal(
                h,
                move_gripper_prod.GoalRequestData(
                    gripper_name="gripper", opening=1.0, max_effort=None, settle_timeout_s=2.0
                ),
                TIMEOUT_S,
            )
            assert jaws.accepted
            # Both plans stream before the stop: a setpoint of each is out.
            await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            await asyncio.wait_for(next_gripper_setpoint(h), TIMEOUT_S)

            answer = await robot_stop_fx.poll(
                h, robot_stop_prod.RequestData(reason="the operator asked"), TIMEOUT_S
            )
            assert answer.stopped == ["arm", "gripper"]
            await assert_announced(h, "the operator asked")

            # Each goal the stop ended ends cancelled, with a reason that
            # names the stop and its reason, and with its result.
            result = await slow.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == "stopped: the operator asked"
            assert len(result.data.final_joint_positions) == 5
            result = await jaws.get_result(TIMEOUT_S)
            assert result.status == move_gripper_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == "stopped: the operator asked"
            assert not result.data.settled

            # The stop does not latch: a later goal runs to its end.
            later = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm", joint_positions=MEASURED, duration_s=0.0,
                    settle_tolerances_rad=[0.1] * 5, settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert later.accepted
            result = await later.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED
        finally:
            feeder.cancel()


@pytest.mark.parametrize("reason", [None, ""], ids=["no reason", "an empty reason"])
async def test_a_stop_with_no_reason_or_an_empty_one_runs_and_is_announced_with_an_empty_reason(reason):
    # The robot stop never refuses its request for its reason: a request
    # that gives none, or an empty one, ends the move in flight with the
    # reason `stopped` and is announced with an empty reason.
    async with started() as h:
        feeder = await feeding_measured(h)
        try:
            slow = await move_arm_joints_fx.send_goal(
                h,
                move_arm_joints_prod.GoalRequestData(
                    arm_name="arm",
                    joint_positions=[p + 0.5 for p in MEASURED],
                    duration_s=5.0,
                    settle_tolerances_rad=[0.1] * 5,
                    settle_timeout_s=2.0,
                    contact_gap_m=None,
                ),
                TIMEOUT_S,
            )
            assert slow.accepted
            await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)

            answer = await robot_stop_fx.poll(
                h, robot_stop_prod.RequestData(reason=reason), TIMEOUT_S
            )
            assert answer.stopped == ["arm"]
            await assert_announced(h, "")
            result = await slow.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == "stopped"
        finally:
            feeder.cancel()


async def test_the_plan_check_answers_without_moving():
    position, orientation = MEASURED_POSE
    async with started(clock="consumer") as h, simulating(h) as simulation:
        check = check_arm_move_prod.RequestData(
            arm_name="arm",
            target=robot_frame_target(
                [position[0], position[1], position[2] + 0.02], list(orientation), check_arm_move_prod.RequestDataTarget
            ),
            duration_s=0.0,
        )
        answer = await check_arm_move_fx.poll(h, check, TIMEOUT_S)
        assert (answer.reachable, answer.reason) == (True, "")
        assert answer.duration_s > 0.0

        far = check_arm_move_prod.RequestData(
            arm_name="arm",
            target=robot_frame_target(
                [position[0] + 2.0, position[1], position[2]], list(orientation), check_arm_move_prod.RequestDataTarget
            ),
            duration_s=0.0,
        )
        answer = await check_arm_move_fx.poll(h, far, TIMEOUT_S)
        assert not answer.reachable
        assert answer.reason.startswith("goal pose not planned")
        assert answer.duration_s == 0.0

        # Nothing streamed downstream over the steps after them: the checks
        # moved nothing.
        for _ in range(3):
            await simulation.frame()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(next_arm_setpoint(h), 0.5)

        # A check that move_arm would refuse gets an error reply with the
        # kind of that refusal.
        unknown = check_arm_move_prod.RequestData(
            arm_name="left_arm",
            target=robot_frame_target(
                list(position), list(orientation), check_arm_move_prod.RequestDataTarget
            ),
            duration_s=0.0,
        )
        with pytest.raises(check_arm_move_fx.Failure) as raised:
            await check_arm_move_fx.poll(h, unknown, TIMEOUT_S)
        assert raised.value.kind is check_arm_move_fx.FailureKind.REJECTED
        assert "unknown arm_name" in raised.value.message


async def test_a_move_arm_goal_with_no_plan_fails_with_unreachable():
    position, orientation = MEASURED_POSE
    async with started(clock="consumer") as h, simulating(h):
        goal = await move_arm_fx.send_goal(
            h,
            move_arm_prod.GoalRequestData(
                arm_name="arm",
                target=robot_frame_target([position[0] + 2.0, position[1], position[2]], list(orientation)),
                duration_s=0.0,
                settle_position_tolerance_m=0.01,
                settle_orientation_tolerance_rad=0.5,
                settle_timeout_s=2.0,
                contact_gap_m=None,
            ),
            TIMEOUT_S,
        )
        assert goal.accepted
        result = await goal.get_result(TIMEOUT_S)
        assert result.status == move_arm_fx.ResultStatus.FAILED
        assert result.data is None
        assert result.failure.kind is move_arm_fx.FailureKind.UNREACHABLE
        assert result.failure.message.startswith("goal pose not planned")


async def test_a_streaming_leader_refuses_goals_and_checks_with_leader_streaming():
    # The node refuses for no fresh follower state before it looks at the
    # leader, and the follower's state stays fresh while the clock stands
    # still: the refusal is the leader's.
    position, orientation = MEASURED_POSE
    async with started(clock="consumer") as h, simulating(h) as simulation:
        streamer = asyncio.create_task(
            _stream_leader_target(await joint_leader(h), list(MEASURED), [], lambda: simulation.now_s)
        )
        try:
            # The leader's target reached the follower: the node follows the
            # leader, which holds the arm while it streams.
            await simulation.run_until(next_arm_setpoint(h))

            posture = await move_to_ready_fx.send_goal(
                h, move_to_ready_prod.GoalRequestData(duration_s=0.0), TIMEOUT_S
            )
            assert posture.refusal.kind is move_to_ready_fx.FailureKind.LEADER_STREAMING
            assert posture.refusal.message.startswith("a leader is streaming arm commands")

            check = check_arm_move_prod.RequestData(
                arm_name="arm",
                target=robot_frame_target(
                    list(position), list(orientation), check_arm_move_prod.RequestDataTarget
                ),
                duration_s=0.0,
            )
            with pytest.raises(check_arm_move_fx.Failure) as raised:
                await check_arm_move_fx.poll(h, check, TIMEOUT_S)
            assert raised.value.kind is check_arm_move_fx.FailureKind.LEADER_STREAMING
        finally:
            streamer.cancel()


async def test_a_streaming_leader_refuses_a_joint_path_with_leader_streaming():
    async with started() as h:
        feeder = await feeding_measured(h)
        streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), list(MEASURED), []))
        try:
            # The leader's target reached the follower: the node follows the
            # leader, which holds the arm while it streams.
            await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)

            path = await execute_joint_path_fx.send_goal(h, joint_path_goal(MEASURED), TIMEOUT_S)
            assert path.refusal.kind is execute_joint_path_fx.FailureKind.LEADER_STREAMING
            assert path.refusal.message.startswith("a leader is streaming arm commands")
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_the_workspace_answers_on_reach_alone_from_bringup():
    # No follower reports: the answers read the design, never the arm.
    async with started() as h:
        surface = await describe_workspace_fx.poll(
            h, describe_workspace_prod.RequestData(surface_height=0.0), WORKSPACE_TIMEOUT_S
        )
        assert surface.perception_camera == ""
        assert surface.workable
        assert surface.area >= 0.03
        assert_rectangle_inside_reach(surface)
        assert surface.view is None
        assert surface.frame == ROBOT_FRAME

        request = in_robot_frame((NEAR, CLOSE, FAR))
        points = await check_positions_fx.poll(h, request, WORKSPACE_TIMEOUT_S)
        assert points.perception_camera == ""
        assert not points.all_workable
        near, close, far = points.results
        for result, asked in zip(points.results, (NEAR, CLOSE, FAR), strict=True):
            assert result.position == pytest.approx(list(asked))
            assert (result.frame, result.timestamp) == (ROBOT_FRAME, None)
        assert (near.workable, near.reachable, near.arm, near.short_by) == (True, True, "arm", 0.0)
        assert (close.workable, close.reachable, close.arm) == (False, False, "")
        assert 0.0 <= close.short_by <= REACH_TOLERANCE
        assert (far.workable, far.reachable, far.arm) == (False, False, "")
        assert far.short_by > FAR_SHORT_BY_MORE_THAN
        assert {(p.in_view, p.view) for p in points.results} == {(False, "no_camera")}
        # Each point's message says that its view is not checked.
        assert all("view is not checked" in p.message for p in points.results)


async def test_the_workspace_gives_an_error_reply_to_what_is_not_a_request():
    async with started() as h:
        with pytest.raises(describe_workspace_fx.Failure) as raised:
            await describe_workspace_fx.poll(
                h, describe_workspace_prod.RequestData(surface_height=math.nan), TIMEOUT_S
            )
        assert raised.value == describe_workspace_fx.Failure(
            describe_workspace_fx.FailureKind.REJECTED, "surface_height must be a finite number"
        )

        # An empty list is refused before its frame is placed, a point that is
        # not finite by its place in the request, from 1, and a request with
        # no frame, each with `rejected`.
        for request, message in (
            (in_robot_frame(()), "points must hold at least one point"),
            (points_in("nowhere", None, ()), "points must hold at least one point"),
            (
                in_robot_frame((NEAR, (math.nan, 0.0, 0.0))),
                (
                    "point 2: a position must be finite: got x NaN, y 0, z 0; give a finite "
                    "number of meters on each axis"
                ),
            ),
            (
                points_in("", None, (NEAR,)),
                (
                    "the frame is empty: name a frame of the robot's tree, such as the robot "
                    "frame that sensor_mounts' describe_sensors names"
                ),
            ),
        ):
            with pytest.raises(check_positions_fx.Failure) as raised:
                await check_positions_fx.poll(h, request, TIMEOUT_S)
            assert raised.value == check_positions_fx.Failure(
                check_positions_fx.FailureKind.REJECTED, message
            )


# ---- Placement by the robot's tree -----------------------------------------------

# The tests' base: where odom places the robot frame at `THEN` and, after a
# move of the base, at `NOW`, the latest time its tree holds.
THEN = 1_700_000_100.0
NOW = 1_700_000_102.0
BASE_THEN = ((0.0, 0.0, 0.0), IDENTITY)
BASE_NOW = ((0.10, 0.05, 0.0), quaternion_of_yaw(0.2))


def placed_by(base, pose):
    """`pose` (position, orientation), given in the robot frame of `base`,
    in the frame `base` is placed in."""
    (base_position, base_orientation), (position, orientation) = base, pose
    moved = rotate(base_orientation, position)
    return (
        tuple(m + b for m, b in zip(moved, base_position)),
        product(base_orientation, orientation),
    )


def seen_from(base, pose):
    """`pose`, given in the frame `base` is placed in, in the robot frame of
    `base`."""
    (base_position, base_orientation), (position, orientation) = base, pose
    turn_back = inverse(base_orientation)
    offset = tuple(p - b for p, b in zip(position, base_position))
    return rotate(turn_back, offset), product(turn_back, orientation)


def the_place():
    """The place the goals of the tests name, 2 cm above the grasp point of
    MEASURED: in the robot frame where it stands at NOW; in odom; and in the
    robot frame as it stood at THEN."""
    position, orientation = MEASURED_POSE
    in_robot = ((position[0], position[1], position[2] + 0.02), tuple(orientation))
    in_odom = placed_by(BASE_NOW, in_robot)
    return in_robot, in_odom, seen_from(BASE_THEN, in_odom)


async def grasp_point_commanded_to(h, kinematics, place) -> None:
    """Read the downstream arm setpoints until one puts the grasp point
    within the line's precision of `place`, failing after TIMEOUT_S."""

    def at_the_place(positions) -> bool:
        reached, _orientation = kinematics.forward_kinematics(tuple(positions))
        return math.dist(reached, place) <= 2 * LINE_POSITION_BAR_M

    await asyncio.wait_for(next_arm_setpoint_where(h, at_the_place), TIMEOUT_S)


async def commands_the_grasp_point_to(h, kinematics, goal_data, place) -> None:
    """Send the move_arm goal `goal_data` and read its downstream setpoints
    until one puts the grasp point within the line's precision of `place`,
    failing after TIMEOUT_S; the goal is cancelled then."""
    goal = await move_arm_fx.send_goal(h, goal_data, TIMEOUT_S)
    assert goal.accepted, goal.refusal
    try:
        await grasp_point_commanded_to(h, kinematics, place)
    finally:
        await goal.cancel_goal(TIMEOUT_S)
        await goal.get_result(TIMEOUT_S)


def pose_goal(frame, timestamp, pose):
    """A move_arm goal of the arm to `pose` in `frame` at `timestamp`."""
    position, orientation = pose
    return move_arm_prod.GoalRequestData(
        arm_name="arm",
        target=move_arm_prod.GoalRequestDataTarget(
            frame=frame, timestamp=timestamp, position=list(position), orientation=list(orientation)
        ),
        duration_s=0.0,
        settle_position_tolerance_m=0.01,
        settle_orientation_tolerance_rad=0.5,
        settle_timeout_s=2.0,
        contact_gap_m=None,
    )


async def test_a_goal_is_placed_where_its_frame_stood_at_its_time_as_the_base_moves():
    # Against a tree whose odom to robot frame moves between a pose's time
    # and its goal's acceptance, the backbone places a pose given in odom,
    # and the same pose in the robot frame with the time of that pose, at one
    # place in odom, and a robot-frame pose with no timestamp where the robot
    # frame stands at acceptance: it asks transform_lookup for the target's
    # frame at the target's time in the robot frame at the latest time.
    in_robot, in_odom, in_robot_then = the_place()
    tree = BaseTree({THEN: BASE_THEN, NOW: BASE_NOW})
    kinematics = Kinematics(urdf_path())
    async with started(clock="consumer", tree=tree) as h, simulating(h) as simulation:
        checked = []
        for frame, timestamp, pose in (
            ("odom", None, in_odom),
            ("odom", THEN, in_odom),
            (ROBOT_FRAME, THEN, in_robot_then),
            (ROBOT_FRAME, None, in_robot_then),
        ):
            request = points_in(frame, timestamp, (pose[0],))
            answer = await check_positions_fx.poll(h, request, WORKSPACE_TIMEOUT_S)
            checked.extend(answer.results)
        odom_latest, odom_then, robot_then, robot_latest = checked
        for result in (odom_latest, odom_then, robot_then):
            assert result.position == pytest.approx(list(in_robot[0]), abs=1e-9)
            assert (result.frame, result.timestamp) == (ROBOT_FRAME, NOW)
        assert robot_latest.position == pytest.approx(list(in_robot_then[0]), abs=1e-9)
        assert math.dist(in_robot_then[0], in_robot[0]) > 0.05, (
            "the base moves far enough between the two times to tell the places apart"
        )

        for frame, timestamp, pose in (
            (ROBOT_FRAME, THEN, in_robot_then),
            ("odom", None, in_odom),
            (ROBOT_FRAME, None, in_robot),
        ):
            await simulation.run_until(
                commands_the_grasp_point_to(
                    h, kinematics, pose_goal(frame, timestamp, pose), in_robot[0]
                )
            )
        asked = [
            (r.source_frame, r.source_timestamp, r.target_frame, r.target_timestamp)
            for r in h.mocks.deps.transform_lookup.lookup_transform.captured()
        ][-3:]
        assert asked == [
            (ROBOT_FRAME, THEN, ROBOT_FRAME, None),
            ("odom", None, ROBOT_FRAME, None),
            (ROBOT_FRAME, None, ROBOT_FRAME, None),
        ]


async def test_a_goal_the_tree_cannot_place_is_refused_before_the_arm_moves():
    # A goal in a frame the tree does not hold is refused with unknown_frame,
    # and one in the robot frame at a time older than the tree holds with
    # extrapolation, each when the backbone decides on the goal, before
    # anything moves; a plan check and a check of points get the same kind as
    # an error reply, naming what they could not place. A target and points
    # with no frame lie in the robot frame, so at that time they get
    # extrapolation too.
    in_robot, _in_odom, _in_robot_then = the_place()
    tree = BaseTree({THEN: BASE_THEN, NOW: BASE_NOW})
    async with started(clock="consumer", tree=tree) as h, simulating(h) as simulation:
        for frame, timestamp, kind, cause in (
            ("nowhere", None, move_arm_fx.FailureKind.UNKNOWN_FRAME,
             "the target: no transform of the tree names the frame nowhere"),
            (ROBOT_FRAME, THEN - 20.0, move_arm_fx.FailureKind.EXTRAPOLATION,
             f"the target: the transform odom -> {ROBOT_FRAME} has no value"),
            (None, THEN - 20.0, move_arm_fx.FailureKind.EXTRAPOLATION,
             f"the target: the transform odom -> {ROBOT_FRAME} has no value"),
        ):
            goal = await move_arm_fx.send_goal(h, pose_goal(frame, timestamp, in_robot), TIMEOUT_S)
            assert goal.refusal is not None, "a goal the tree cannot place is refused"
            assert goal.refusal.kind is kind, goal.refusal
            assert goal.refusal.message.startswith(cause), goal.refusal.message

        for frame, timestamp, kind in (
            ("nowhere", None, check_arm_move_fx.FailureKind.UNKNOWN_FRAME),
            (None, THEN - 20.0, check_arm_move_fx.FailureKind.EXTRAPOLATION),
        ):
            check = check_arm_move_prod.RequestData(
                arm_name="arm",
                target=check_arm_move_prod.RequestDataTarget(
                    frame=frame,
                    timestamp=timestamp,
                    position=list(in_robot[0]),
                    orientation=list(in_robot[1]),
                ),
                duration_s=0.0,
            )
            with pytest.raises(check_arm_move_fx.Failure) as raised:
                await check_arm_move_fx.poll(h, check, TIMEOUT_S)
            assert raised.value.kind is kind, raised.value

        with pytest.raises(check_positions_fx.Failure) as raised:
            await check_positions_fx.poll(h, points_in(None, THEN - 20.0, (NEAR,)), TIMEOUT_S)
        assert raised.value.kind is check_positions_fx.FailureKind.EXTRAPOLATION, raised.value

        points = points_in("nowhere", None, (NEAR, CLOSE))
        with pytest.raises(check_positions_fx.Failure) as raised:
            await check_positions_fx.poll(h, points, TIMEOUT_S)
        assert raised.value.kind is check_positions_fx.FailureKind.UNKNOWN_FRAME
        assert raised.value.message.startswith(
            "the points: no transform of the tree names the frame nowhere"
        ), raised.value.message

        # The refusals commanded nothing: the first setpoint downstream
        # after them is the leader's.
        stamps: list[float] = []
        leader = asyncio.create_task(
            _stream_leader_target(await joint_leader(h), MEASURED, stamps, lambda: simulation.now_s)
        )
        try:
            first = await simulation.run_until(next_arm_setpoint(h))
        finally:
            leader.cancel()
        assert _one_of(stamps, first.timestamp), "a refused goal commanded the arm"


async def asked_to_place(h, frame) -> None:
    """Wait until the node asked transform_lookup to place `frame`, failing
    after TIMEOUT_S."""
    lookups = h.mocks.deps.transform_lookup.lookup_transform
    deadline = time.monotonic() + TIMEOUT_S
    while not any(r.source_frame == frame for r in lookups.captured()):
        assert time.monotonic() < deadline, f"the node did not ask to place {frame}"
        await asyncio.sleep(0.01)


async def test_a_lookup_in_flight_is_waited_for_however_much_simulated_time_passes():
    tree = BaseTree()
    async with (
        started(at_the_launchers_rate(), tree, clock="consumer") as h,
        simulating(h) as simulation,
    ):
        tree.answers.clear()
        check = asyncio.create_task(
            check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
        )
        await asked_to_place(h, ROBOT_FRAME)
        await simulation.tick(60 * TICKS_PER_S)
        await simulation.report()
        tree.answers.set()
        assert (await check).reachable


async def test_a_pose_setpoint_is_placed_by_its_frame_and_one_the_tree_cannot_place_is_dropped():
    # A setpoint in a frame the tree does not hold counts as no setpoint: the
    # first setpoint downstream after it is one of the setpoints in odom that
    # follow it. A setpoint in odom at a time is placed by where odom stood
    # then in the robot frame at the latest time, and the arm is commanded
    # onto the placed pose.
    in_robot, in_odom, _in_robot_then = the_place()
    assert math.dist(in_odom[0], in_robot[0]) > 0.05, (
        "odom stands far enough from the robot frame to tell a placed setpoint from one taken as it comes"
    )
    tree = BaseTree({THEN: BASE_THEN, NOW: BASE_NOW})
    kinematics = Kinematics(urdf_path())
    async with started(
        parameters=make_parameters(upstream_mode="pose"), tree=tree
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        unplaced: list[float] = []
        leader = await pose_leader(h)
        streamer = asyncio.create_task(_stream_leader_pose(leader, "nowhere", in_robot, unplaced))
        try:
            await asked_to_place(h, "nowhere")
            streamer.cancel()
            in_odom_at: list[float] = []
            streamer = asyncio.create_task(_stream_leader_pose(leader, "odom", in_odom, in_odom_at))
            first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            assert _one_of(in_odom_at, first.timestamp), "a setpoint the tree cannot place moved the arm"
            await grasp_point_commanded_to(h, kinematics, in_robot[0])
            asked = h.mocks.deps.transform_lookup.lookup_transform.captured()[-1]
            assert asked.source_frame == "odom" and _one_of(in_odom_at, asked.source_timestamp)
            assert (asked.target_frame, asked.target_timestamp) == (ROBOT_FRAME, None)
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_robot_frame_setpoint_at_a_time_is_placed_where_the_robot_frame_stood_then():
    # Against a tree whose odom to robot frame moves between a setpoint's time
    # and the latest time, a setpoint in the robot frame at its time names
    # where the robot frame stood then, as pose_link places one: the arm is
    # commanded onto that place as the robot frame stands at the latest time.
    in_robot, _in_odom, in_robot_then = the_place()
    assert math.dist(in_robot_then[0], in_robot[0]) > 0.05, (
        "the base moves far enough between the two times to tell the places apart"
    )
    # The tree holds the base at BASE_THEN at each time a setpoint is sent,
    # and at BASE_NOW at its latest time, past every one of them.
    tree = BaseTree({time.time() + 3600.0: BASE_NOW})

    def a_time_the_base_stood_then() -> float:
        stamp = time.time()
        tree.base_at[stamp] = BASE_THEN
        return stamp

    kinematics = Kinematics(urdf_path())
    async with started(
        parameters=make_parameters(upstream_mode="pose"), tree=tree
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        sent_at: list[float] = []
        streamer = asyncio.create_task(
            _stream_leader_pose(
                await pose_leader(h), ROBOT_FRAME, in_robot_then, sent_at, a_time_the_base_stood_then
            )
        )
        try:
            await grasp_point_commanded_to(h, kinematics, in_robot[0])
            asked = h.mocks.deps.transform_lookup.lookup_transform.captured()[-1]
            assert asked.source_frame == ROBOT_FRAME and _one_of(sent_at, asked.source_timestamp)
            assert (asked.target_frame, asked.target_timestamp) == (ROBOT_FRAME, None)
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_robot_frame_setpoint_with_no_timestamp_is_taken_as_it_comes_and_stamped_then():
    # A setpoint in the robot frame with no timestamp, at the latest time, has
    # no age: the gate passes it, the backbone asks the tree nothing, and the
    # arm is commanded onto it under the time it was taken, which lies
    # between the two clock readings around the stream.
    in_robot, _in_odom, _in_robot_then = the_place()
    kinematics = Kinematics(urdf_path())
    async with started(
        parameters=make_parameters(upstream_mode="pose")
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        before_s = time.time()
        streamer = asyncio.create_task(
            _stream_leader_pose(await pose_leader(h), ROBOT_FRAME, in_robot, [], lambda: None)
        )
        try:
            first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            after_s = time.time()
            assert before_s <= first.timestamp <= after_s
            await grasp_point_commanded_to(h, kinematics, in_robot[0])
            assert h.mocks.deps.transform_lookup.lookup_transform.captured() == []
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_pose_setpoint_backlog_replayed_after_a_stall_is_dropped_by_age():
    # Setpoints stamped past the wire age limit, as a stalled transport
    # replays a held backlog, are dropped by their age: the first setpoint
    # downstream is one of the fresh setpoints that follow them.
    in_robot, _in_odom, _in_robot_then = the_place()
    async with started(
        parameters=make_parameters(upstream_mode="pose")
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        held: list[float] = []
        leader = await pose_leader(h)
        streamer = asyncio.create_task(
            _stream_leader_pose(
                leader, ROBOT_FRAME, in_robot, held, lambda: time.time() - 2 * WIRE_AGE_LIMIT_S
            )
        )
        try:
            while len(held) < 5:
                await asyncio.sleep(0.01)
            streamer.cancel()
            fresh: list[float] = []
            streamer = asyncio.create_task(_stream_leader_pose(leader, ROBOT_FRAME, in_robot, fresh))
            first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            assert _one_of(fresh, first.timestamp), "a setpoint of the backlog moved the arm"
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_the_backbone_starts_and_moves_with_no_controller():
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h, obeys=True) as simulation,
    ):
        pose = await simulation.run_until(h.emitted.leader_pose_pose_states.next())
        assert (pose.frame, pose.position) == (ROBOT_FRAME, pytest.approx(MEASURED_POSE[0]))
        for data, action in (
            (joints_goal_data(LED), move_arm_joints_fx),
            (gripper_goal_data(0.5), move_gripper_fx),
        ):
            goal = await action.send_goal(h, data, TIMEOUT_S)
            assert goal.accepted
            result = await simulation.run_until(goal.get_result(TIMEOUT_S))
            assert result.status == action.ResultStatus.COMPLETED
        for device in (h.devices.leader_arm, h.devices.leader_pose, h.devices.leader_gripper):
            assert device.writer() is None


async def test_the_backbone_starts_with_no_follower_and_refuses_its_moves():
    async with started(arm_vacant=True, gripper_vacant=True) as h:
        for data, action, words in (
            (joints_goal_data(MEASURED), move_arm_joints_fx, ARM_WORDS),
            (gripper_goal_data(0.5), move_gripper_fx, GRIPPER_WORDS),
        ):
            refused = await action.send_goal(h, data, TIMEOUT_S)
            assert (refused.refusal.kind, refused.refusal.message) == (
                action.FailureKind.RESOURCE_UNAVAILABLE,
                words.no_fresh_state,
            )


async def test_a_move_fails_once_the_backbone_is_no_writer_of_the_arm():
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        goal = await move_arm_joints_fx.send_goal(
            h, joints_goal_data(LED, duration_s=5.0), TIMEOUT_S
        )
        assert goal.accepted
        await simulation.run_until(next_arm_setpoint(h))

        await h.mocks.deps.arm.device.free()

        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert result.status == move_arm_joints_fx.ResultStatus.FAILED
        assert (result.failure.kind, result.failure.message) == (
            PUBLISH_FAILED.kind,
            PUBLISH_FAILED.message,
        )


@pytest.mark.parametrize(
    ("mode", "followed", "refused", "reason"),
    [
        (
            "joints",
            joint_leader,
            pose_leader,
            'upstream_mode "joints", so it follows no pose_link:v1 writer: link a node that '
            'writes joint_link:v1 to leader_arm, or start the backbone with upstream_mode "pose"',
        ),
        (
            "pose",
            pose_leader,
            joint_leader,
            'upstream_mode "pose", so it follows no joint_link:v1 writer: link a node that '
            'writes pose_link:v1 to leader_pose, or start the backbone with upstream_mode "joints"',
        ),
    ],
    ids=["a pose writer in joints mode", "a joint writer in pose mode"],
)
async def test_a_writer_of_the_other_command_kind_is_refused_as_it_links(
    mode, followed, refused, reason
):
    async with started(make_parameters(upstream_mode=mode)) as h:
        with pytest.raises(WriteAccessRefused, match=re.escape(reason)):
            await refused(h)
        await followed(h)
        await gripper_leader(h)


@dataclass(frozen=True)
class Stream:
    """One stream of setpoints a leader sends the node under `mode`, on its
    `slot`: its `topic` and the `fixture` that sends it, the setpoint of a
    time, and the next setpoint downstream of the limb it leads."""

    slot: str
    mode: str
    topic: ModuleType
    fixture: ModuleType
    setpoint: Callable[[float], object]
    next_downstream: Callable


JOINTS = Stream(
    slot="leader_arm",
    mode="joints",
    topic=leader_setpoints_topic,
    fixture=joint_setpoints_fx,
    setpoint=lambda stamp_s: leader_setpoints_topic.Message(
        timestamp=stamp_s, positions=[p + 0.3 for p in MEASURED], velocities=[], efforts=[]
    ),
    next_downstream=next_arm_setpoint,
)
POSES = Stream(
    slot="leader_pose",
    mode="pose",
    topic=leader_pose_topic,
    fixture=pose_setpoints_fx,
    setpoint=lambda stamp_s: leader_pose_topic.Message(
        frame=ROBOT_FRAME, timestamp=stamp_s, position=[0.15, 0.0, 0.2], orientation=list(IDENTITY)
    ),
    next_downstream=next_arm_setpoint,
)
OPENINGS = Stream(
    slot="leader_gripper",
    mode="joints",
    topic=leader_gripper_setpoints_topic,
    fixture=gripper_setpoints_fx,
    setpoint=lambda stamp_s: leader_gripper_setpoints_topic.Message(
        timestamp=stamp_s, opening=0.5, max_effort=0.0
    ),
    next_downstream=next_gripper_setpoint,
)


class Controller:
    """One of the controllers that take turns on the slot of `stream`."""

    def __init__(self, stream: Stream, writer, commands) -> None:
        self._stream = stream
        self._writer = writer
        self._commands = commands
        self._grant = None

    @classmethod
    async def of(cls, h, stream: Stream, instance_id: str) -> "Controller":
        device = getattr(h.devices, stream.slot)
        writer = await device.writer_as(instance_id, WriteAccess.OnDemand)
        return cls(stream, writer, await stream.fixture.Publisher.declare(writer))

    async def acquire(self) -> None:
        self._grant = await self._writer.acquire()

    async def release(self) -> None:
        await self._grant.release()

    async def command(self, stamp_s: float) -> None:
        await self._commands.publish_in_turn(self._grant.turn, self._stream.setpoint(stamp_s))


class Pause:
    """A pause of the node between the arrival of a setpoint on `topic` and
    its use. `arrived` is set once a setpoint arrived, the node goes on once
    the test sets `go_on`, and `used` is set once it asks for the next one."""

    def __init__(self, topic: ModuleType, monkeypatch) -> None:
        self.arrived, self.go_on, self.used = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self._subscribe = topic.subscribe
        monkeypatch.setattr(topic, "subscribe", self._paused)

    async def _paused(self, node_runner):
        subscription = await self._subscribe(node_runner)

        async def next_setpoint():
            if self.arrived.is_set():
                self.used.set()
            setpoint = await subscription.next()
            self.arrived.set()
            await self.go_on.wait()
            return setpoint

        return SimpleNamespace(next=next_setpoint)


async def first_downstream_of_the_next_turn(h, simulation, stream, pause, second) -> None:
    """Let the node use the setpoint of the turn that ended, and take steps
    on it. Then `second` commands, and the first setpoint downstream is its
    own: a setpoint downstream carries the stamp of its leader's."""
    await asyncio.wait_for(pause.used.wait(), TIMEOUT_S)
    for _ in range(3):
        await simulation.frame()
    await second.command(simulation.now_s)
    commanded_s = simulation.now_s
    downstream = await simulation.run_until(stream.next_downstream(h))
    assert downstream.timestamp == pytest.approx(commanded_s, abs=1e-6)


@pytest.mark.parametrize("stream", [JOINTS, POSES, OPENINGS], ids=["joints", "pose", "gripper"])
async def test_a_setpoint_paused_past_the_end_of_its_turn_moves_nothing(stream, monkeypatch):
    pause = Pause(stream.topic, monkeypatch)
    async with (
        started(at_the_launchers_rate(upstream_mode=stream.mode), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        first = await Controller.of(h, stream, "first")
        second = await Controller.of(h, stream, "second")
        await first.acquire()
        await first.command(simulation.now_s)
        await asyncio.wait_for(pause.arrived.wait(), TIMEOUT_S)
        with pytest.raises(WriteAccessHeld, match="first"):
            await second.acquire()

        await first.release()
        await second.acquire()
        pause.go_on.set()
        await first_downstream_of_the_next_turn(h, simulation, stream, pause, second)


async def test_a_pose_the_tree_places_past_the_end_of_its_turn_moves_nothing(monkeypatch):
    pause = Pause(POSES.topic, monkeypatch)
    pause.go_on.set()
    tree = BaseTree()
    async with (
        started(at_the_launchers_rate(upstream_mode="pose"), tree, clock="consumer") as h,
        simulating(h) as simulation,
    ):
        first = await Controller.of(h, POSES, "first")
        second = await Controller.of(h, POSES, "second")
        tree.answers.clear()
        await first.acquire()
        await first.command(simulation.now_s)
        await asked_to_place(h, ROBOT_FRAME)

        await first.release()
        await second.acquire()
        tree.answers.set()
        await first_downstream_of_the_next_turn(h, simulation, POSES, pause, second)


async def test_a_pose_setpoint_whose_handling_fails_is_dropped_and_the_stream_goes_on(monkeypatch):
    # A failure that is neither a refusal nor a setpoint no contract takes,
    # here a fault of the lookup's call, drops its setpoint with a log line,
    # and the stream takes the setpoints that follow it.
    in_robot, _in_odom, _in_robot_then = the_place()
    look_up = placement.lookup_transform.poll
    faulted = asyncio.Event()

    async def poll(node_runner, producer, request, timeout):
        if request.source_frame == "faulty":
            faulted.set()
            raise TypeError("a fault of the call")
        return await look_up(node_runner, producer, request, timeout)

    monkeypatch.setattr(placement.lookup_transform, "poll", poll)
    async with started(
        parameters=make_parameters(upstream_mode="pose")
    ) as h:
        feeder = asyncio.create_task(keep_measured_fresh(h))
        leader = await pose_leader(h)
        streamer = asyncio.create_task(_stream_leader_pose(leader, "faulty", in_robot, []))
        try:
            await asyncio.wait_for(faulted.wait(), TIMEOUT_S)
            streamer.cancel()
            taken: list[float] = []
            streamer = asyncio.create_task(_stream_leader_pose(leader, ROBOT_FRAME, in_robot, taken))
            first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            assert _one_of(taken, first.timestamp)
        finally:
            streamer.cancel()
            feeder.cancel()


async def the_control_loop_runs(h) -> None:
    """Return once the control loop takes and answers a robot stop, which it
    does as the stop arrives."""
    answer = await robot_stop_fx.poll(
        h, robot_stop_prod.RequestData(reason="a tick of the test"), TIMEOUT_S
    )
    assert answer.stopped == []


async def commanded_where_it_stands(h) -> None:
    """Return once the node commands the arm at MEASURED, where it stands;
    TimeoutError past TIMEOUT_S while it commands it elsewhere."""
    await asyncio.wait_for(
        next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(MEASURED)),
        TIMEOUT_S,
    )


async def relayed_arm_state(h, positions) -> None:
    """Return once the node relays the follower's arm state at `positions`:
    from then on it measures the arm there, while the feeder publishes
    nothing else."""
    while True:
        state = await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), TIMEOUT_S)
        if state.positions == pytest.approx(positions):
            return


def joints_goal_data(positions, duration_s=0.0) -> move_arm_joints_prod.GoalRequestData:
    """A move_arm_joints goal to `positions` over `duration_s`, settling
    within 0.1 rad per joint."""
    return move_arm_joints_prod.GoalRequestData(
        arm_name="arm",
        joint_positions=list(positions),
        duration_s=duration_s,
        settle_tolerances_rad=[0.1] * 5,
        settle_timeout_s=2.0,
        contact_gap_m=None,
    )


def gripper_goal_data(opening) -> move_gripper_prod.GoalRequestData:
    return move_gripper_prod.GoalRequestData(
        gripper_name="gripper", opening=opening, max_effort=None, settle_timeout_s=2.0
    )


def plan_check_of_measured_pose() -> check_arm_move_prod.RequestData:
    """A check_arm_move request to the grasp pose of MEASURED."""
    position, orientation = MEASURED_POSE
    return check_arm_move_prod.RequestData(
        arm_name="arm",
        target=robot_frame_target(
            list(position), list(orientation), check_arm_move_prod.RequestDataTarget
        ),
        duration_s=0.0,
    )


# Where the leader streams the arm in the tests of the fleet hold, away from
# MEASURED and inside the joint limits.
LED = [p + 0.3 for p in MEASURED]
# Where the arm measures once something pushes it during a halt, away from
# MEASURED and farther than one step of a stream from LED.
PUSHED = [p - 0.2 for p in MEASURED]
# The farthest a stream moves each joint in one tick under make_parameters:
# the joint velocity limit over the control rate.
_STREAMED = make_parameters()
STREAM_STEP_RAD = _STREAMED.max_joint_velocity_rad_s_1 / _STREAMED.control_rate_hz


async def test_a_halt_ends_a_planned_move_and_commands_the_arm_where_it_stands():
    async with started_on_fleet() as (h, fleet):
        feeder = await feeding_measured(h)
        try:
            slow = await move_arm_joints_fx.send_goal(
                h, joints_goal_data([p + 0.5 for p in MEASURED], duration_s=5.0), TIMEOUT_S
            )
            assert slow.accepted
            # The plan runs the command ahead of the arm, which stands still.
            await next_arm_setpoint_where(
                h, lambda positions: positions != pytest.approx(MEASURED, abs=0.01)
            )

            fleet.halt(HALTER)

            result = await slow.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == HALTED
            await commanded_where_it_stands(h)
        finally:
            feeder.cancel()


async def test_a_halt_the_daemon_confirms_refuses_goals_and_plan_checks_with_halted():
    async with started_on_fleet(fleet=halted_fleet()) as (h, fleet):
        feeder = await feeding_measured(h)
        try:
            refused = await move_arm_joints_fx.send_goal(h, joints_goal_data(MEASURED), TIMEOUT_S)
            assert (refused.refusal.kind, refused.refusal.message) == (
                move_arm_joints_fx.FailureKind.HALTED,
                HALTED,
            )
            with pytest.raises(check_arm_move_fx.Failure) as raised:
                await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
            assert (raised.value.kind, raised.value.message) == (
                check_arm_move_fx.FailureKind.HALTED,
                HALTED,
            )
            # The node asked the daemon before each refusal, about the robot
            # of its own instance.
            assert fleet.asked() == [MoveAsk(h.instance_id, None)] * 2
        finally:
            feeder.cancel()


async def test_a_halt_holds_the_arm_against_its_leader_and_the_clear_lets_it_lead_at_once():
    async with started_on_fleet() as (h, fleet):
        feeder = await feeding_measured(h)
        streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), LED, []))
        try:
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))

            fleet.halt(HALTER)

            # The arm, which the leader led, is commanded where it stands,
            # and the control loop runs on while the leader streams.
            await commanded_where_it_stands(h)
            await the_control_loop_runs(h)
            # Something pushes the arm, and the node measures it there before
            # the clear.
            feeder.cancel()
            feeder = await feeding_measured(h, positions=PUSHED)
            await relayed_arm_state(h, PUSHED)

            fleet.clear_halt()

            # The command after the hold steps toward the leader from where
            # the arm measures at the clear: the leader led the arm nowhere
            # during the halt. The arm follows its leader at once, and a goal
            # on the gripper, which no leader streams, runs.
            after_hold = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
            assert after_hold.positions == pytest.approx([p + STREAM_STEP_RAD for p in PUSHED])
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))
            grip = await move_gripper_fx.send_goal(h, gripper_goal_data(0.5), TIMEOUT_S)
            assert grip.accepted
            result = await grip.get_result(TIMEOUT_S)
            assert result.status == move_gripper_fx.ResultStatus.COMPLETED
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_goal_checked_after_a_clear_the_node_has_not_heard_goes_through():
    async with started_on_fleet(fleet=halted_fleet()) as (h, fleet):
        feeder = await feeding_measured(h)
        try:
            # The stack is cleared, and the feed keeps the clear from the
            # node.
            fleet.hold_feed()
            fleet.clear_halt()
            admitted = await move_arm_joints_fx.send_goal(h, joints_goal_data(MEASURED), TIMEOUT_S)
            assert admitted.accepted
            result = await admitted.get_result(TIMEOUT_S)
            assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED
        finally:
            feeder.cancel()


async def test_a_lease_holders_goal_after_a_clear_the_node_has_not_heard_runs_to_its_end():
    async with started_on_fleet(clock="consumer", fleet=halted_fleet()) as (h, fleet):
        async with simulating(h, obeys=True) as simulation:
            # The stack is cleared and a lease holder takes the robot, and
            # the feed keeps both from the node. The daemon refuses the
            # backbone, which holds no lease, with `leased`.
            fleet.hold_feed()
            fleet.clear_halt()
            fleet.start_lease("director_inst", "tidy the table")
            admitted = await move_arm_joints_fx.send_goal(
                h, joints_goal_data(LED, duration_s=1.0), TIMEOUT_S
            )
            assert admitted.accepted

            # The follow gives the changes late: none of them ends the move.
            fleet.release_feed()

            result = await simulation.run_until(admitted.get_result(TIMEOUT_S))
            assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED


# The labels of the servers that move or stop the robot: one per exposed
# action, the robot stop and the plan check.
MOVING_SERVERS = {
    "move_arm_joints",
    "execute_joint_path",
    "move_to_ready",
    "move_to_home",
    "move_arm",
    "move_gripper",
    "robot_stop",
    "check_arm_move",
}


def record_servers(monkeypatch) -> list[str]:
    """The labels of the servers the node starts from here on with
    serve_action or control_core_py's runtime.serve, in the order it starts
    them."""
    started: list[str] = []

    def recording(serve):
        def record(*args, **kwargs):
            started.append(inspect.signature(serve).bind(*args, **kwargs).arguments["label"])
            return serve(*args, **kwargs)

        return record

    monkeypatch.setattr(backbone, "serve_action", recording(backbone.serve_action))
    monkeypatch.setattr(runtime, "serve", recording(runtime.serve))
    return started


async def test_setup_returns_on_a_silent_fleet_and_the_node_serves_from_its_first_listing(
    monkeypatch,
):
    # That the node follows no leader before the listing is ordered by the
    # event loop alone in the tests of a new coordinator (test_coordinator).
    started = record_servers(monkeypatch)
    fleet = ScriptedFleet(ROBOT)
    fleet.silence()
    async with booted() as h:
        servers = serve_fleet(h, fleet)
        feeder = await feeding_measured(h)
        streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), LED, []))
        try:
            # The daemon took the node's follow and gives it nothing.
            await asyncio.wait_for(fleet.followed(1), TIMEOUT_S)
            await asyncio.wait_for(setup_returned(h), TIMEOUT_S)
            # The daemon holds the listing back until the test lets it go: the
            # node has started no server that moves or stops the robot.
            assert MOVING_SERVERS.isdisjoint(started), started

            # The daemon answers again: the silent follow ends as lost, and
            # the node's next follow lists the fleet.
            fleet.answer_again()

            await serving(h)
            assert MOVING_SERVERS <= set(started), started
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))
        finally:
            for task in (streamer, feeder, *servers):
                task.cancel()


async def test_a_lost_feed_holds_the_robot_and_refuses_with_resource_unavailable():
    async with started_on_fleet() as (h, fleet):
        feeder = await feeding_measured(h)
        streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), LED, []))
        try:
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))

            # The daemon falls silent and loses the node's follow: each
            # follow of the node from here on gets nothing.
            fleet.silence()
            fleet.lose_follow()

            await commanded_where_it_stands(h)
            grip = await move_gripper_fx.send_goal(h, gripper_goal_data(0.5), TIMEOUT_S)
            assert (grip.refusal.kind, grip.refusal.message) == (
                move_gripper_fx.FailureKind.RESOURCE_UNAVAILABLE,
                NO_LISTING,
            )
            with pytest.raises(check_arm_move_fx.Failure) as raised:
                await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
            assert (raised.value.kind, raised.value.message) == (
                check_arm_move_fx.FailureKind.RESOURCE_UNAVAILABLE,
                NO_LISTING,
            )
            # The node refuses with no listing without asking the daemon.
            assert fleet.asked() == []
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_refollow_starts_at_its_listing():
    async with started_on_fleet() as (h, fleet):
        feeder = await feeding_measured(h)
        streamer = asyncio.create_task(_stream_leader_target(await joint_leader(h), LED, []))
        try:
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))
            fleet.lose_follow()
            await commanded_where_it_stands(h)

            # The node follows again, and the listing of that follow ends the
            # hold: the arm follows its leader again.
            await asyncio.wait_for(fleet.followed(2), TIMEOUT_S)
            await next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))

            # The changes after that listing count.
            fleet.halt(HALTER)
            await commanded_where_it_stands(h)
        finally:
            streamer.cancel()
            feeder.cancel()


async def test_a_halt_leaves_the_gripper_where_it_is_commanded():
    # The jaws stand on an object at 0.4 while a gripper goal closes them
    # slowly, at 0.001 of the travel per tick, so the halt finds it in
    # flight.
    on_object = 0.4
    async with started_on_fleet(parameters=make_parameters(max_gripper_rate_frac_s=0.1)) as (
        h,
        fleet,
    ):
        feeder = await feeding_measured(h, opening=on_object)
        try:
            close = await move_gripper_fx.send_goal(h, gripper_goal_data(0.1), TIMEOUT_S)
            assert close.accepted
            await asyncio.wait_for(next_gripper_setpoint(h), TIMEOUT_S)

            fleet.halt(HALTER)

            result = await close.get_result(TIMEOUT_S)
            assert result.status == move_gripper_fx.ResultStatus.CANCELLED
            assert result.cancel_reason == HALTED
            # The control loop runs on through the halt.
            await the_control_loop_runs(h)

            # A goal after a clear the node has not heard opens the jaws from
            # where they stand.
            fleet.hold_feed()
            fleet.clear_halt()
            reopen = await move_gripper_fx.send_goal(h, gripper_goal_data(0.9), TIMEOUT_S)
            assert reopen.accepted
            # Every opening before the first of the reopening is one the
            # close commanded, below where the jaws stand: the halt commanded
            # the gripper nothing.
            openings = []
            while not openings or openings[-1] <= on_object:
                setpoint = await asyncio.wait_for(next_gripper_setpoint(h), TIMEOUT_S)
                openings.append(setpoint.opening)
            *closing, reopening = openings
            assert all(opening < on_object for opening in closing), openings
            assert reopening == pytest.approx(on_object + 0.001)
        finally:
            feeder.cancel()


# The node on the clock of a simulation: booted with clock="consumer" at the
# launchers' control rate, its time moved by the tests' ticks alone.


def at_the_launchers_rate(**overrides) -> Parameters:
    """make_parameters at the launchers' control rate."""
    return make_parameters(control_rate_hz=LAUNCHER_CONTROL_RATE_HZ, **overrides)


async def leader_streams(h) -> None:
    """Return once the node holds a sample of the leader's arm stream: its
    plan check refuses with leader_streaming."""
    while True:
        try:
            await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
        except check_arm_move_fx.Failure as refused:
            assert refused.kind is check_arm_move_fx.FailureKind.LEADER_STREAMING, refused
            return


def steps_reached(ticks: int, control_rate_hz: int, ticks_per_s: int) -> int:
    """How many steps of a loop at `control_rate_hz` a clock that ticks
    `ticks_per_s` times a second reaches in `ticks` ticks after its first."""
    return ticks * control_rate_hz // ticks_per_s


def control_steps(clock, period_s, coordinator, layer):
    """The steps of the control loop on `clock`, their body the test's."""
    running = SimpleNamespace(cancelled=lambda: asyncio.Event().wait())
    return contextlib.aclosing(
        backbone._steps_taking_stops(clock, period_s, coordinator, layer, running)
    )


async def test_a_step_whose_body_overruns_the_next_steps_time_gets_that_step_late_and_now(
    monkeypatch,
):
    # The steps of the machine's clock, 0.01 s apart, read its time from the
    # test's clock. The body of the first step suspends on a publish and runs
    # on 0.035 s past its time, 0.025 s past the second step's: the loop asks
    # for the second step once the body has run, and takes it at once, late.
    machine_time = ManualClock()
    monkeypatch.setattr(peppylib.clock, "time", machine_time)
    coordinator, layer = make_layer()
    clock = peppygen.clock.PeppyClock.wall()
    async with control_steps(clock, 0.01, coordinator, layer) as taken:
        waiting = asyncio.create_task(anext(taken))
        await machine_time.advance(0.01)
        first = await asyncio.wait_for(waiting, TIMEOUT_S)
        assert (first.at, first.late) == (0.01, 0.0)
        await asyncio.sleep(0)
        overran_to_s = await machine_time.advance(0.035)
        second = await asyncio.wait_for(anext(taken), TIMEOUT_S)
        assert second.at == overran_to_s
        assert second.late == pytest.approx(0.025)


async def test_follower_states_one_tick_apart_stay_fresh_and_a_move_runs():
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h, obeys=True) as simulation,
    ):
        goal = await move_arm_joints_fx.send_goal(
            h, joints_goal_data(LED, duration_s=0.5), TIMEOUT_S
        )
        assert goal.accepted
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert result.status == move_arm_joints_fx.ResultStatus.COMPLETED
        assert result.data.final_joint_positions == pytest.approx(LED, abs=0.1)


async def test_follower_states_further_apart_than_the_window_are_stale_and_a_move_is_refused():
    window_ticks = round(FOLLOWER_STALE_TIMEOUT_S * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        # The state of the first tick stays fresh through the window: the
        # plan check answers.
        await simulation.tick(window_ticks)
        answer = await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
        assert answer.reachable
        # A tick past it the state is stale, and a move is refused.
        await simulation.tick()
        refused = await move_arm_joints_fx.send_goal(h, joints_goal_data(LED), TIMEOUT_S)
        assert (refused.refusal.kind, refused.refusal.message) == (
            move_arm_joints_fx.FailureKind.RESOURCE_UNAVAILABLE,
            ARM_WORDS.no_fresh_state,
        )


@pytest.mark.parametrize(
    ("control_rate_hz", "ticks_per_s"),
    [(100, TICKS_PER_S), (LAUNCHER_CONTROL_RATE_HZ, TICKS_PER_S), (LAUNCHER_CONTROL_RATE_HZ, 100)],
    ids=["coarser", "equal", "finer"],
)
async def test_a_clock_coarser_or_finer_than_the_control_period_keeps_every_cap(
    control_rate_hz, ticks_per_s
):
    # The leader streams a target 1 rad off along the first joint, capped at
    # 0.5 rad/s, the end effector's cap lifted: every step the ticks reach
    # moves the joint its cap for one control period, whether a tick reaches
    # no step, one or more, so a simulated second moves it 0.5 rad.
    cap = 0.5
    target = [MEASURED[0] + 1.0, *MEASURED[1:]]
    period_s = 1.0 / control_rate_hz
    parameters = make_parameters(control_rate_hz=control_rate_hz, max_joint_velocity_rad_s_1=cap)
    async with (
        started(parameters, clock="consumer") as h,
        simulating(h, ticks_per_s=ticks_per_s) as simulation,
    ):
        leader = await joint_leader(h)
        await publish_leader_target(leader, target, simulation.now_s)
        await leader_streams(h)
        commanded = MEASURED[0]
        for tick in range(1, ticks_per_s + 1):
            await publish_leader_target(leader, target, simulation.now_s)
            await simulation.frame()
            due = steps_reached(tick, control_rate_hz, ticks_per_s) - steps_reached(
                tick - 1, control_rate_hz, ticks_per_s
            )
            for _ in range(due):
                setpoint = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
                assert setpoint.positions[0] - commanded <= cap * period_s * (1.0 + 1e-9)
                commanded = setpoint.positions[0]
        assert commanded == pytest.approx(MEASURED[0] + cap, abs=1e-9)


@pytest.mark.parametrize("jumped_s", [0.1, 0.9])
async def test_a_target_that_comes_after_a_jump_of_the_clock_moves_a_limb_by_a_tenth_of_a_second_at_most(
    jumped_s,
):
    # Both limbs hold where they stand on their leader's stream when one tick
    # jumps the clock. The follower's state and a target far off come before
    # the control loop takes the steps of that tick.
    cap = 0.5
    period_s = 1.0 / LAUNCHER_CONTROL_RATE_HZ
    stands, opening = MEASURED, 0.2
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        clock = await peppygen.clock.init(h.node_runner)
        coordinator, layer = make_layer(
            clock=clock,
            control_rate_hz=LAUNCHER_CONTROL_RATE_HZ,
            max_joint_velocity_rad_s=(cap,) * 5,
            max_gripper_rate_frac_s=cap,
        )

        def led_to(joints, target_opening) -> None:
            coordinator.measured_joints.set(stands)
            coordinator.measured_gripper.set(opening)
            coordinator.leader_joints.take(LEADING, joints)
            coordinator.leader_gripper.take(LEADING, target_opening)

        # Each step's command of the arm's joints and the gripper's opening.
        commands = [(*stands, opening)]
        async with control_steps(clock, period_s, coordinator, layer) as steps:

            async def take_step():
                step = await anext(steps)
                arm, gripper = coordinator.arm_tick(step.at), coordinator.gripper_tick(step.at)
                coordinator.arm_published(True, arm)
                coordinator.gripper_published(True, gripper)
                commands.append((*arm, gripper))
                return step

            led_to(stands, opening)
            holding = asyncio.create_task(take_step())
            await asyncio.sleep(0)
            await simulation.tick()
            step = await asyncio.wait_for(holding, TIMEOUT_S)
            assert commands[-1] == pytest.approx(commands[0])

            await simulation.tick(round(jumped_s * TICKS_PER_S))
            led_to([joint + 1.0 for joint in stands], 1.0)
            while clock.monotonic() - step.at > period_s / 2:
                step = await asyncio.wait_for(take_step(), TIMEOUT_S)

        def travel(before, after) -> float:
            return max(abs(b - a) for a, b in zip(before, after, strict=True))

        for before, after in itertools.pairwise(commands):
            assert travel(before, after) <= cap * period_s + 1e-9
        assert 0.0 < travel(commands[0], commands[-1]) <= cap * 0.1 + 1e-9


async def test_a_leader_that_stops_streaming_loses_the_limb_after_its_window_of_simulated_time():
    window_ticks = round(COMMAND_SILENCE_LIMIT_S * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        await publish_leader_target(await joint_leader(h), MEASURED, simulation.now_s)
        await leader_streams(h)
        # The leader's one sample keeps the arm through the deadman's window.
        for _ in range(window_ticks):
            await simulation.frame()
        with pytest.raises(check_arm_move_fx.Failure) as raised:
            await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
        assert raised.value.kind is check_arm_move_fx.FailureKind.LEADER_STREAMING
        # A tick past it the leader has let go: the plan check answers.
        await simulation.frame()
        answer = await check_arm_move_fx.poll(h, plan_check_of_measured_pose(), TIMEOUT_S)
        assert answer.reachable


async def test_a_move_that_does_not_settle_fails_at_its_settle_timeout_of_simulated_time():
    # An object holds the arm at MEASURED, where the follower measures it
    # all along. The move plays its 0.5 s from its first step at the
    # earliest, then gives the arm the settle timeout's 2.0 s.
    timeout_ticks = round((0.5 + 2.0) * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        goal = await move_arm_joints_fx.send_goal(
            h, joints_goal_data(LED, duration_s=0.5), TIMEOUT_S
        )
        assert goal.accepted
        accepted_at = simulation.ticks
        for _ in range(timeout_ticks - 1):
            await simulation.frame()
        busy = await move_arm_joints_fx.send_goal(h, joints_goal_data(MEASURED), TIMEOUT_S)
        assert (busy.refusal.kind, busy.refusal.message) == (
            move_arm_joints_fx.FailureKind.PRECONDITION_FAILED,
            ARM_WORDS.busy,
        ), "the move failed before its settle timeout of simulated time"
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert simulation.ticks >= accepted_at + timeout_ticks
        assert result.status == move_arm_joints_fx.ResultStatus.FAILED
        assert result.failure.kind is move_arm_joints_fx.FailureKind.TIMEOUT
        assert re.fullmatch(
            r"still 0\.300 rad from the target at joint [1-5], 2\.0 s after the planned end",
            result.failure.message,
        ), result.failure.message


async def test_a_gripper_move_completes_once_the_jaws_stand_still_for_the_window_of_simulated_time():
    # An object holds the jaws at 0.6 while the goal closes them: the jaws
    # stand still from the first tick on, and the goal completes where they
    # stand once they stood still for the still window past the end of the
    # ramp.
    still_ticks = round(GRIPPER_STILL_WINDOW_S * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h, opening=0.6) as simulation,
    ):
        goal = await move_gripper_fx.send_goal(h, gripper_goal_data(0.0), TIMEOUT_S)
        assert goal.accepted
        accepted_at = simulation.ticks
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert simulation.ticks >= accepted_at + still_ticks
        assert result.status == move_gripper_fx.ResultStatus.COMPLETED
        assert (result.data.settled, result.data.final_opening) == (True, 0.6)


async def test_a_stop_is_answered_while_the_clock_stands_still():
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        goal = await move_arm_joints_fx.send_goal(
            h, joints_goal_data(LED, duration_s=1.0), TIMEOUT_S
        )
        assert goal.accepted
        await simulation.run_until(next_arm_setpoint(h))
        # No tick comes from here on.
        answer = await robot_stop_fx.poll(
            h, robot_stop_prod.RequestData(reason="the operator asked"), TIMEOUT_S
        )
        assert answer.stopped == ["arm"]
        result = await goal.get_result(TIMEOUT_S)
        assert result.status == move_arm_joints_fx.ResultStatus.CANCELLED
        assert result.cancel_reason == "stopped: the operator asked"


async def test_a_clock_that_steps_back_ends_the_move_in_flight():
    # An object holds the arm at MEASURED. The simulation restarts during
    # the move: its clock steps back, which fails the move, and the arm is
    # commanded the joints it measures since.
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        goal = await move_arm_joints_fx.send_goal(
            h, joints_goal_data(LED, duration_s=1.0), TIMEOUT_S
        )
        assert goal.accepted

        def at_measured(positions) -> bool:
            return positions == pytest.approx(list(MEASURED))

        await simulation.run_until(
            next_arm_setpoint_where(h, lambda positions: not at_measured(positions))
        )
        await simulation.tick(-3)
        result = await simulation.run_until(goal.get_result(TIMEOUT_S))
        assert result.status == move_arm_joints_fx.ResultStatus.FAILED
        assert (result.failure.kind, result.failure.message) == (
            move_arm_joints_fx.FailureKind.RESOURCE_UNAVAILABLE,
            CLOCK_WENT_BACK.message,
        )
        await simulation.run_until(next_arm_setpoint_where(h, at_measured))


# A restart of the simulation, in ticks of its clock: 10 s back, so each stamp
# after it lies before SIMULATION_START_NS.
RESTART_TICKS = -10 * TICKS_PER_S


async def test_a_clock_that_steps_back_and_stands_there_ends_the_moves_in_flight():
    # The simulation restarts during a move of each limb, with the arm at
    # PUSHED and the jaws wide open, and stands at its start.
    parameters = at_the_launchers_rate()
    async with (
        started(parameters, clock="consumer") as h,
        simulating(h) as simulation,
    ):
        async def command_at(next_setpoint, stamp):
            command = await asyncio.wait_for(next_setpoint(h), TIMEOUT_S)
            assert command.timestamp == stamp
            return command

        async def accepted_moves():
            arm = await move_arm_joints_fx.send_goal(
                h, joints_goal_data(LED, duration_s=1.0), TIMEOUT_S
            )
            gripper = await move_gripper_fx.send_goal(h, gripper_goal_data(0.5), TIMEOUT_S)
            assert arm.accepted and gripper.accepted
            return (move_arm_joints_fx, arm), (move_gripper_fx, gripper)

        moves = await accepted_moves()
        # One tick reaches two control steps with the same publish time.
        # Each step sends the gripper first, so reading the second arm
        # command leaves the second gripper command queued across the reset.
        await simulation.tick(2)
        before_restart = simulation.now_s
        await command_at(next_gripper_setpoint, before_restart)
        await command_at(next_arm_setpoint, before_restart)
        await command_at(next_arm_setpoint, before_restart)

        await simulation.tick(RESTART_TICKS)
        for action, goal in moves:
            result = await goal.get_result(TIMEOUT_S)
            assert result.status == action.ResultStatus.FAILED
            assert (result.failure.kind, result.failure.message) == (
                action.FailureKind.RESOURCE_UNAVAILABLE,
                CLOCK_WENT_BACK.message,
            )

        simulation.positions, simulation.opening = PUSHED, 1.0
        await simulation.report()
        await accepted_moves()
        await simulation.frame()
        await command_at(next_gripper_setpoint, before_restart)
        arm = await command_at(next_arm_setpoint, simulation.now_s)
        gripper = await command_at(next_gripper_setpoint, simulation.now_s)
        assert arm.positions == pytest.approx(PUSHED)
        step = parameters.max_gripper_rate_frac_s / parameters.control_rate_hz
        assert gripper.opening == pytest.approx(simulation.opening - step)


# The ticks a test sends while the simulation's clock stands still.
STANDING_TICKS = 20


async def test_no_setpoint_goes_out_at_a_restart_until_time_passes():
    # One tick holds two steps of the control loop. The simulation restarts
    # once the loop took the first, and the follower, at PUSHED, and the
    # leader report at the start, where the clock stands.
    step_rad = _STREAMED.max_joint_velocity_rad_s_1 / LAUNCHER_CONTROL_RATE_HZ
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        clock = await peppygen.clock.init(h.node_runner)
        coordinator, layer = make_layer(
            clock=clock,
            control_rate_hz=LAUNCHER_CONTROL_RATE_HZ,
            max_joint_velocity_rad_s=(_STREAMED.max_joint_velocity_rad_s_1,) * 5,
        )
        async with control_steps(
            clock, 1.0 / LAUNCHER_CONTROL_RATE_HZ, coordinator, layer
        ) as steps:

            async def next_setpoint():
                return coordinator.arm_tick((await anext(steps)).at)

            async def starting_over():
                while coordinator.clock_went_back():
                    await asyncio.sleep(0)

            first = asyncio.create_task(next_setpoint())
            await asyncio.sleep(0)
            await simulation.tick(2)
            await asyncio.wait_for(first, TIMEOUT_S)
            await simulation.tick(RESTART_TICKS)
            coordinator.measured_joints.set(PUSHED)
            coordinator.leader_joints.take(LEADING, LED)

            setpoint = asyncio.create_task(next_setpoint())
            for _ in range(STANDING_TICKS):
                await simulation.tick(0)
            await asyncio.wait_for(starting_over(), TIMEOUT_S)
            assert not setpoint.done()
            await simulation.tick()
            assert await asyncio.wait_for(setpoint, TIMEOUT_S) == pytest.approx(
                [pushed + step_rad for pushed in PUSHED]
            )


@pytest.mark.parametrize("comes", ["with the restart", "after it"])
async def test_a_step_due_before_the_clock_went_back_drives_nothing(monkeypatch, comes):
    # A leader leads both limbs, and a step of the run before the restart is on
    # its way to the loop. The follower and the leader report again where the
    # clock stands, a full step of each limb away from one another.
    clock = RestartingClock()
    due = asyncio.Queue()
    runs = iter([SimpleNamespace(next_step=due.get)])
    steps = clock.steps
    monkeypatch.setattr(clock, "steps", lambda period_s: next(runs, None) or steps(period_s))
    coordinator, layer = make_layer(
        clock=clock, max_joint_velocity_rad_s=(2.0,) * 5, max_gripper_rate_frac_s=1.0
    )

    def deliver(positions):
        coordinator.measured_joints.set(positions)
        coordinator.leader_joints.take(LEADING, LED)
        coordinator.measured_gripper.set(0.5)
        coordinator.leader_gripper.take(LEADING, 0.0)

    async with control_steps(clock, 0.01, coordinator, layer) as taken:
        deliver(MEASURED)
        due.put_nowait(peppygen.clock.Step(await clock.advance(0.01), 0.0))
        first = await asyncio.wait_for(anext(taken), TIMEOUT_S)
        coordinator.arm_published(True, coordinator.arm_tick(first.at))
        coordinator.gripper_published(True, coordinator.gripper_tick(first.at))

        waiting = asyncio.create_task(anext(taken))
        before = peppygen.clock.Step(await clock.advance(0.01), 0.0)
        clock.restart()
        deliver(PUSHED)
        if comes == "after it":
            await clock.advance(0.0)
        due.put_nowait(before)
        restarted_at = await clock.advance(0.0)
        assert not waiting.done()
        # Once the loop has started over, nothing waits on the steps before.
        assert due.empty() == (comes == "with the restart")

        await clock.advance(0.01)
        step = await asyncio.wait_for(waiting, TIMEOUT_S)
        assert step.at == pytest.approx(restarted_at + 0.01)
        assert coordinator.arm_tick(step.at) == pytest.approx([p + 0.02 for p in PUSHED])
        assert coordinator.gripper_tick(step.at) == pytest.approx(0.49)


@pytest.mark.parametrize(
    ("goes_back_in", "sends"),
    [("tick", []), ("delivered send", ["gripper"]), ("failed send", ["gripper"])],
)
async def test_a_step_the_clock_goes_back_in_sends_no_more_and_completes_no_move(
    monkeypatch, goes_back_in, sends
):
    # The gripper's move completes on the delivery of the step's setpoint, and
    # the arm follows a leader. The simulation restarts in the gripper's tick,
    # or while the gripper's setpoint is on its way, delivered or failed since.
    clock = RestartingClock()
    coordinator, layer = make_layer(clock=clock)
    coordinator.measured_joints.set(MEASURED)
    coordinator.leader_joints.take(LEADING, LED)
    coordinator.measured_gripper.set(0.5)
    assert coordinator.try_claim_gripper()
    move = coordinator.adopt_gripper_plan(0.5, settle_timeout_s=0.0, chase_base=0.5)
    gripper_tick = coordinator.gripper_tick
    sent = []
    restarted = asyncio.Event()

    def ticking(now):
        command = gripper_tick(now)
        if goes_back_in == "tick":
            clock.restart()
        return command

    async def send_gripper(_follower, _message):
        sent.append("gripper")
        await restarted.wait()
        if goes_back_in == "failed send":
            raise RuntimeError("the send failed")

    async def send_arm(_follower, _message):
        sent.append("arm")

    def declaring(send):
        async def declare_publisher(_node_runner):
            return SimpleNamespace(publish=send)

        return declare_publisher

    monkeypatch.setattr(coordinator, "gripper_tick", ticking)
    for topic, access, send in (
        (backbone.follower_gripper_setpoints, backbone.gripper_access, send_gripper),
        (backbone.follower_joint_setpoints, backbone.arm_access, send_arm),
    ):
        monkeypatch.setattr(topic, "declare_publisher", declaring(send))
        monkeypatch.setattr(access, "bound_producer", lambda _node_runner: "follower")
    running = SimpleNamespace(cancelled=lambda: asyncio.Event().wait())
    loop = asyncio.create_task(
        backbone._run_control(None, clock, coordinator, layer, 0.01, running)
    )
    await clock.advance(0.01)
    if goes_back_in != "tick":
        clock.restart()
    restarted.set()
    await clock.advance(0.0)
    assert sent == sends
    assert move.done.is_set() and move.failed == CLOCK_WENT_BACK
    loop.cancel()


async def test_a_stop_handed_as_the_clock_steps_back_ends_the_move_as_a_stop():
    clock = RestartingClock()
    coordinator, layer = make_layer(clock=clock)
    coordinator.measured_gripper.set(1.0)
    assert coordinator.try_claim_gripper()
    move = coordinator.adopt_gripper_plan(0.5, settle_timeout_s=2.0, chase_base=1.0)
    running = SimpleNamespace(cancelled=lambda: asyncio.Event().wait())
    loop = asyncio.create_task(
        anext(backbone._steps_taking_stops(clock, 0.01, coordinator, layer, running))
    )
    await asyncio.sleep(0)
    stopping = asyncio.create_task(layer.request_stop("the operator asked"))
    await asyncio.sleep(0)
    clock.restart()
    assert await asyncio.wait_for(stopping, TIMEOUT_S) == ["gripper"]
    assert (move.stopped, move.failed) == ("stopped: the operator asked", None)
    loop.cancel()


async def test_a_streamed_arm_starts_over_where_it_measures_once_the_clock_steps_back():
    # The leader holds LED, and its stream has brought the arm's command
    # there when the simulation restarts with the arm at PUSHED.
    step_rad = _STREAMED.max_joint_velocity_rad_s_1 / LAUNCHER_CONTROL_RATE_HZ
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        await simulation.lead(LED)
        await simulation.run_until(
            next_arm_setpoint_where(h, lambda positions: positions == pytest.approx(LED))
        )
        await simulation.tick(RESTART_TICKS)
        simulation.positions = PUSHED
        await simulation.report()

        async def first_since_the_restart():
            while True:
                setpoint = await next_arm_setpoint(h)
                if setpoint.timestamp < SIMULATION_START_NS / NS_PER_S:
                    return setpoint

        first = await simulation.run_until(first_since_the_restart())
        for pushed, commanded in zip(PUSHED, first.positions, strict=True):
            assert pushed < commanded <= pushed + step_rad + 1e-9


async def test_the_state_the_follower_gave_before_the_clock_stepped_back_counts_no_more():
    ticks_per_readout = round(backbone._READOUT_PERIOD_S * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        await simulation.tick(ticks_per_readout)
        await asyncio.wait_for(h.emitted.limb_state_limb_states.next(), TIMEOUT_S)
        await simulation.report()
        await simulation.tick(RESTART_TICKS)
        refused = await move_arm_joints_fx.send_goal(h, joints_goal_data(LED), TIMEOUT_S)
        assert not refused.accepted
        assert (refused.refusal.kind, refused.refusal.message) == (
            move_arm_joints_fx.FailureKind.RESOURCE_UNAVAILABLE,
            ARM_WORDS.no_fresh_state,
        )
        # A step of the readouts comes with no state since the restart, and
        # the next one with the state the follower reports after it.
        await simulation.tick(ticks_per_readout)
        await simulation.report()
        reported_s = simulation.now_s
        await simulation.tick(ticks_per_readout)
        snapshot = await asyncio.wait_for(h.emitted.limb_state_limb_states.next(), TIMEOUT_S)
        assert snapshot.timestamp == pytest.approx(reported_s, abs=1e-6)


async def test_nothing_moves_before_the_first_tick():
    # The follower reports and a leader streams before the clock's first
    # tick, each stamped at its time.
    first_tick_s = SIMULATION_START_NS / NS_PER_S
    async with started(at_the_launchers_rate(), clock="consumer") as h:
        await publish_measured(h, MEASURED, 0.0, first_tick_s)
        await publish_leader_target(await joint_leader(h), LED, first_tick_s)
        # The node holds no state of the follower yet: a move is refused, and
        # a robot stop finds nothing to end.
        refused = await move_arm_joints_fx.send_goal(h, joints_goal_data(LED), TIMEOUT_S)
        assert (refused.refusal.kind, refused.refusal.message) == (
            move_arm_joints_fx.FailureKind.RESOURCE_UNAVAILABLE,
            ARM_WORDS.no_fresh_state,
        )
        idle = await robot_stop_fx.poll(
            h, robot_stop_prod.RequestData(reason="nothing yet"), TIMEOUT_S
        )
        assert idle.stopped == []
        # From the first tick on, the node holds the follower's state, and
        # the step after it follows the leader.
        await h.clock.tick(SIMULATION_START_NS)
        relayed = await asyncio.wait_for(h.emitted.leader_arm_joint_states.next(), TIMEOUT_S)
        assert relayed.timestamp == first_tick_s
        await h.clock.tick(SIMULATION_START_NS + NS_PER_S // TICKS_PER_S)
        first = await asyncio.wait_for(next_arm_setpoint(h), TIMEOUT_S)
        assert first.timestamp == first_tick_s, "the leader's sample led the arm"



async def test_a_readout_comes_once_every_readout_period_of_simulated_time(monkeypatch):
    # The machine's clock stands still. The follower reports at the tick
    # before each step of the readouts, and the snapshot of that step carries
    # the report's stamp.
    monkeypatch.setattr(peppylib.clock, "time", ManualClock())
    ticks_per_step = round(backbone._READOUT_PERIOD_S * TICKS_PER_S)
    async with (
        started(at_the_launchers_rate(), clock="consumer") as h,
        simulating(h) as simulation,
    ):
        for _ in range(3):
            await simulation.tick(ticks_per_step - 1)
            await simulation.report()
            reported_s = simulation.now_s
            await simulation.tick()
            snapshot = await asyncio.wait_for(h.emitted.limb_state_limb_states.next(), TIMEOUT_S)
            assert snapshot.timestamp == pytest.approx(reported_s, abs=1e-6)
