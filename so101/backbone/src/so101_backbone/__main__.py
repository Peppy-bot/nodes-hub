"""Wiring: parse parameters, check the description the robot's initializer
serves, build the kinematics, limits, the placement of commands by the
robot's tree, the halt gate and the coordinator on the instance's clock, and
run the control loop on that clock's steps, the follow of the fleet, the
upstream consumers, the state relays, the readouts (limb_states and the
joints' transforms), the limb name service and the workspace services, and,
from the first fleet listing on, the robot stop, the plan check and one
server per exposed action. Each task that reads the clock reads it from the
clock's first time on."""

from __future__ import annotations

import asyncio
import contextlib
import math
import time
from collections.abc import AsyncIterator

import peppygen
import peppygen.clock
from control_core_py import runtime
from control_core_py.halt import (
    HaltGate,
    HoldEdge,
    confirm_fleet_halt,
    follow_fleet_changes,
    serve_once_listed,
)
from control_core_py.runtime import CancellationToken, SetpointError
from peppygen import NodeBuilder, NodeRunner
from peppygen.consumed_topics.arm import joint_states as follower_joint_states
from peppygen.consumed_topics.gripper import gripper_states as follower_gripper_states
from peppygen.consumed_topics.leader_arm import joint_setpoints as leader_joint_setpoints
from peppygen.consumed_topics.leader_gripper import (
    gripper_setpoints as leader_gripper_setpoints,
)
from peppygen.consumed_topics.leader_pose import pose_setpoints as leader_pose_setpoints
from peppygen.emitted_topics.arm import joint_setpoints as follower_joint_setpoints
from peppygen.emitted_topics.gripper import gripper_setpoints as follower_gripper_setpoints
from peppygen.emitted_topics.leader_arm import joint_states as leader_joint_states
from peppygen.emitted_topics.leader_gripper import gripper_states as leader_gripper_states
from peppygen.emitted_topics.leader_pose import pose_states as leader_pose_states
from peppygen.emitted_topics.limb_state import limb_states
from peppygen.emitted_topics.robot_stop import stops as robot_stops
from peppygen.emitted_topics.transforms import transforms
from peppygen.exposed_actions.limb_motion import (
    execute_joint_path,
    move_arm,
    move_arm_joints,
    move_gripper,
)
from peppygen.exposed_actions.postures import move_to_home, move_to_ready
from peppygen.exposed_services.limb_motion import check_arm_move
from peppygen.exposed_services.robot_stop import stop as robot_stop
from peppygen.exposed_services.limb_state import get_limb_names
from peppygen.parameters import Parameters
from peppygen.write_access import arm as arm_access
from peppygen.write_access import gripper as gripper_access
from peppygen.write_access import leader_arm as leader_arm_access
from peppygen.write_access import leader_pose as leader_pose_access
from peppylib import Turn
from so101.setpoints import parse_gripper_setpoint, parse_joint_setpoints
from so101.staleness import WIRE_AGE_LIMIT_S

from so101_backbone import description_check, postures, workspace_service
from so101_backbone import limits as limits_mod
from so101_backbone import params as params_mod
from so101_backbone.actions import (
    ActionLayer,
    PendingSlot,
    drive_taking,
    note_ignored_max_effort,
    serve_action,
)
from so101_backbone.coordinator import CLOCK_WENT_BACK, Coordinator
from so101_backbone.failures import Refusal
from so101_backbone.kinematics import Kinematics
from so101_backbone.model import ARM, DESCRIPTION, ROBOT_FRAME, urdf_path
from so101_backbone.params import UpstreamMode
from so101_backbone.placement import Placer
from so101_backbone.reach import fit_reach_ball
from so101_backbone.transforms import transforms_message
from so101_backbone.wire import parse_arm_states, parse_gripper_states, parse_pose_setpoint
from so101_backbone.workspace import ReachWorker

runtime.configure("so101_backbone")

# Cadence (s of the instance's clock) of the FK-backed human/monitor readouts,
# decimated off the control loop; their only consumers are panels and monitors.
_READOUT_PERIOD_S = 0.05

# This robot's limb tables as limb_state carries them, one arm and one
# gripper: the labels on every snapshot and the answer get_limb_names gives.
_ARM_NAMES = [ARM.name]
_JOINTS_PER_ARM = [len(ARM.joints)]
_GRIPPER_NAMES = [ARM.gripper.name]


def _limb_names(_request) -> get_limb_names.Response:
    """The limb vocabulary this robot answers to, held whatever its limbs are
    measuring and whoever is leading."""
    return get_limb_names.Response(
        arm_names=_ARM_NAMES,
        joints_per_arm=_JOINTS_PER_ARM,
        gripper_names=_GRIPPER_NAMES,
    )


async def _steps_taking_stops(
    clock: peppygen.clock.PeppyClock,
    period_s: float,
    coordinator: Coordinator,
    layer: ActionLayer,
    token: CancellationToken,
) -> AsyncIterator[peppygen.clock.Step]:
    """Each step of `clock`, one every `period_s`, until the token cancels.
    Each wake takes the robot stops handed to the loop, as each arrives, while
    no step is due, and ahead of each step, so the limbs' setpoints of a step
    are the ones they leave. The step waited for stays pending across such a
    wake. A wake that finds that the clock went back starts the limbs over
    (Coordinator.start_over) and the steps with them, so the first step since
    comes one period after that wake. The next step is asked for once the body
    of the step before it has run, so a body that runs past the next step's
    time gets that step late."""
    steps = clock.steps(period_s)
    next_step = None
    tick = asyncio.ensure_future(clock.next_tick())
    stop = asyncio.ensure_future(layer.stops_handed())
    cancelled = asyncio.ensure_future(token.cancelled())
    try:
        while True:
            if next_step is None:
                next_step = asyncio.ensure_future(steps.next_step())
            await asyncio.wait(
                [next_step, tick, stop, cancelled], return_when=asyncio.FIRST_COMPLETED
            )
            if cancelled.done():
                return
            # A stop that raises answers its own caller.
            layer.take_stops()
            if stop.done():
                stop = asyncio.ensure_future(layer.stops_handed())
            if tick.done():
                tick = asyncio.ensure_future(clock.next_tick())
            if coordinator.clock_went_back():
                runtime.log(f"every move in flight ends: {CLOCK_WENT_BACK.message}")
                coordinator.start_over()
                next_step.cancel()
                steps, next_step = clock.steps(period_s), None
                continue
            if next_step.done():
                step, next_step = next_step.result(), None
                yield step
    finally:
        for waiting in (next_step, tick, stop, cancelled):
            if waiting is not None:
                waiting.cancel()


async def _run_control(
    node_runner: NodeRunner,
    clock: peppygen.clock.PeppyClock,
    coordinator: Coordinator,
    layer: ActionLayer,
    period_s: float,
    token: CancellationToken,
):
    """The control loop: one step every `period_s` of the clock's monotonic
    reading, each ticking both limbs at the step's time and publishing what
    they command to the limb's follower. A limb with no follower linked has
    no fresh state, so it commands nothing."""
    arm_follower = arm_access.bound_producer(node_runner)
    gripper_follower = gripper_access.bound_producer(node_runner)
    arm_pub = await follower_joint_setpoints.declare_publisher(node_runner)
    gripper_pub = await follower_gripper_setpoints.declare_publisher(node_runner)
    arm_computing = runtime.Latch()
    gripper_computing = runtime.Latch()
    arm_failing = runtime.Latch()
    gripper_failing = runtime.Latch()

    def stamped(stamp: float | None) -> float:
        """Streamed samples keep the leader's capture stamp so the wire never
        hides this hop's latency; plan samples are authored here and stamped
        now."""
        return stamp if stamp is not None else clock.now()

    async def publish_setpoint(publisher, follower, failing, report, command, build, label):
        """Publish one tick's setpoint and report its fate. The fate feeds the
        plan lifecycle: a goal completes only when its final sample is
        delivered, and an undelivered mid-plan sample fails the plan it came
        from. The command travels through rather than being captured, so an
        abort landing during the publish cannot change what gets reported.
        Once the clock went back the step is of the run before: its setpoint
        stays unsent, the fate of one on its way stays unreported, and the
        start over ends the plan it came from."""
        if coordinator.clock_went_back():
            return
        try:
            await publisher.publish(follower, build(command))
        except Exception as e:
            failing.trip(f"{label} publish failing: {e!r}")
            fate = (False, None)
        else:
            failing.clear()
            fate = (True, command)
        if not coordinator.clock_went_back():
            report(*fate)

    async with contextlib.aclosing(
        _steps_taking_stops(clock, period_s, coordinator, layer, token)
    ) as taken:
        async for step in taken:
            now = step.at
            # Guarded per limb: the motion authority's loop must survive anything
            # one limb's tick computation (IK included) throws, holding that limb
            # via silence while the other keeps streaming.
            arm_target = gripper_target = None
            try:
                arm_target = coordinator.arm_tick(now)
                arm_computing.clear()
            except Exception as e:
                arm_computing.trip(f"arm tick failed: {e!r}")
            try:
                gripper_target = coordinator.gripper_tick(now)
                gripper_computing.clear()
            except Exception as e:
                gripper_computing.trip(f"gripper tick failed: {e!r}")
            # The gripper's setpoint goes first: the follower writes both to its
            # bus once the arm's arrives.
            if gripper_target is not None:
                await publish_setpoint(
                    gripper_pub,
                    gripper_follower,
                    gripper_failing,
                    coordinator.gripper_published,
                    gripper_target,
                    lambda command: follower_gripper_setpoints.build_message(
                        stamped(coordinator.gripper_tick_stamp_s), command, 0.0
                    ),
                    "gripper setpoint",
                )
            if arm_target is not None:
                await publish_setpoint(
                    arm_pub,
                    arm_follower,
                    arm_failing,
                    coordinator.arm_published,
                    arm_target,
                    lambda command: follower_joint_setpoints.build_message(
                        stamped(coordinator.arm_tick_stamp_s), list(command), [], []
                    ),
                    "arm setpoint",
                )


# The leader slot of the arm that each mode follows, and the contract of the
# slot's writer.
_ARM_LEADERS = {
    UpstreamMode.JOINTS: (leader_arm_access, "joint_link:v1"),
    UpstreamMode.POSE: (leader_pose_access, "pose_link:v1"),
}


def _refuse_the_other_kind(node_runner: NodeRunner, mode: UpstreamMode) -> None:
    """Refuse, as it links, every writer of the arm's leader slot that `mode`
    does not follow: nothing reads its setpoints."""
    other = UpstreamMode.POSE if mode is UpstreamMode.JOINTS else UpstreamMode.JOINTS
    followed, contract = _ARM_LEADERS[mode]
    refused, refused_contract = _ARM_LEADERS[other]
    reason = (
        f'this backbone runs with upstream_mode "{mode.value}", so it follows no '
        f"{refused_contract} writer: link a node that writes {contract} to "
        f'{followed.LINK_ID}, or start the backbone with upstream_mode "{other.value}"'
    )
    refused.admit_writers(node_runner, lambda _writer, _access: reason)


async def _consume(
    node_runner: NodeRunner,
    clock: peppygen.clock.PeppyClock,
    topic_module,
    stale_timeout_s: float,
    token: CancellationToken,
    label: str,
    handle,
):
    """One upstream leader stream over the shared gated consume, from the
    clock's first time on: `handle` gets each setpoint with the turn of the
    leader that sent it."""
    subscription = await topic_module.subscribe(node_runner)
    await clock.started()
    await runtime.consume_gated(subscription, token, label, clock.now, stale_timeout_s, handle)


async def _consume_pose_setpoints(
    node_runner: NodeRunner,
    clock: peppygen.clock.PeppyClock,
    coordinator: Coordinator,
    placer: Placer,
    token: CancellationToken,
):
    """The leader's pose stream over the shared gated consume: each setpoint
    parsed into a pose in its frame at its time, then placed in the robot
    frame by the robot's tree, as pose_link places a setpoint. A setpoint
    stamped at a time keeps its stamp downstream; one with no timestamp, at
    the latest time, is stamped as it is taken. A setpoint the tree cannot
    place is rejected, as one no contract takes is."""

    async def handle(turn: Turn, m) -> None:
        setpoint = parse_pose_setpoint(m.frame, m.timestamp, m.position, m.orientation)
        try:
            pose = await placer.place_setpoint(setpoint)
        except Refusal as e:
            raise SetpointError(str(e)) from None
        coordinator.leader_pose.take(
            turn,
            (pose.position.position, pose.orientation.xyzw),
            wire_timestamp_s=clock.now() if m.timestamp is None else m.timestamp,
        )

    await _consume(
        node_runner, clock, leader_pose_setpoints, WIRE_AGE_LIMIT_S, token,
        "leader pose_setpoints", handle,
    )


async def _relay_states(
    node_runner: NodeRunner,
    clock: peppygen.clock.PeppyClock,
    *,
    source_module,
    sink_module,
    label: str,
    state_timeout_s: float,
    token: CancellationToken,
    parse,
    apply,
):
    """One measured-state relay, from the clock's first time on: fold the
    follower's state into the coordinator and republish it upstream.

    Measured state is a trust boundary like any other input, so `parse`
    returns None for a message that must neither anchor motion nor be
    relayed as if the follower said something coherent. A sample stamped far
    from now, past or future, gets the same backlog-replay defense the
    leader streams get. `apply` adopts the parsed value and returns the
    message to relay.
    """
    subscription = await source_module.subscribe(node_runner)
    publisher = await sink_module.declare_publisher(node_runner)
    malformed = runtime.Latch()
    stale = runtime.Latch()
    failing = runtime.Latch()
    await clock.started()
    async for _producer, m in runtime.messages(subscription, token, label):
        parsed = parse(m)
        if parsed is None:
            malformed.trip(f"malformed {label} from the follower; dropping")
            continue
        malformed.clear()
        age_s = clock.now() - m.timestamp
        if not math.isfinite(age_s) or abs(age_s) > state_timeout_s:
            stale.trip(f"{label} stale or future-stamped on arrival; not anchoring")
            continue
        stale.clear()
        try:
            await publisher.publish(apply(m, parsed))
            failing.clear()
        except Exception as e:
            failing.trip(f"{label} relay failing: {e!r}")


def _adopt_arm_states(coordinator: Coordinator):
    def apply(m, positions):
        coordinator.measured_joints.set(positions, wire_timestamp_s=m.timestamp)
        return leader_joint_states.build_message(
            m.timestamp, list(m.positions), list(m.velocities), list(m.efforts)
        )

    return apply


def _adopt_gripper_states(coordinator: Coordinator):
    def apply(m, opening):
        coordinator.measured_gripper.set(opening, wire_timestamp_s=m.timestamp)
        return leader_gripper_states.build_message(m.timestamp, opening, m.effort, m.max_effort)

    return apply


async def _publish_readouts(
    node_runner: NodeRunner,
    clock: peppygen.clock.PeppyClock,
    coordinator: Coordinator,
    kinematics: Kinematics,
    started_s: float,
    token: CancellationToken,
):
    """The FK-backed readouts on the clock's steps, one solve per snapshot:
    limb_states (the whole-robot readout; any stale limb skips the step, a
    partial robot is not a snapshot), the transforms of the arm's and the
    gripper's joints of that snapshot, which started over at `started_s`, and
    the pose_states of leader_pose, which pose_link publishes whichever
    command kind the arm takes. Every pose is in the robot frame, and stamps
    are the measurement's capture time."""
    limb_publisher = await limb_states.declare_publisher(node_runner)
    transforms_publisher = await transforms.declare_publisher(node_runner)
    pose_publisher = await leader_pose_states.declare_publisher(node_runner)
    failing = runtime.Latch()
    steps = clock.steps(_READOUT_PERIOD_S)
    async for _ in runtime.steps(steps, token):
        measured = coordinator.fresh_measured_joints()
        if measured is None:
            continue
        try:
            timestamp = coordinator.measured_joints.wire_timestamp_s
            assert timestamp is not None, (
                "the relay sets the capture stamp with the value it belongs to"
            )
            position, orientation = kinematics.forward_kinematics(measured)
            await pose_publisher.publish(
                leader_pose_states.build_message(
                    ROBOT_FRAME, timestamp, list(position), list(orientation)
                )
            )
            opening = coordinator.fresh_measured_gripper()
            if opening is not None:
                grasp_point = limb_states.MessageGraspPointsItem(
                    position=list(position), orientation=list(orientation)
                )
                await limb_publisher.publish(
                    limb_states.build_message(
                        ROBOT_FRAME,
                        timestamp,
                        _ARM_NAMES,
                        _JOINTS_PER_ARM,
                        list(measured),
                        [grasp_point],
                        _GRIPPER_NAMES,
                        [opening],
                    )
                )
                await transforms_publisher.publish(
                    transforms_message(timestamp, measured, opening, started_s)
                )
            failing.clear()
        except Exception as e:
            failing.trip(f"readout publish failing: {e!r}")


async def _announce_stop(announcements, request, reason: str) -> None:
    """Announce the stop that `request` asks for on robot_stop's stops, with
    `reason` and the instance that sent it, before the control loop runs it:
    a node that runs a sequence of moves for a goal of its own sees a stop
    that comes while none of its moves is in flight. An announcement that
    fails is logged, and the stop runs all the same."""
    try:
        await announcements.publish(
            robot_stops.build_message(reason, request.core_node, request.instance_id)
        )
    except Exception as e:
        runtime.log(f"stops: the stop of {request.instance_id} goes unannounced: {e!r}")


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    # Every transform this process publishes starts over when it starts, on
    # the machine's clock, where transforms gives a publisher's starts.
    started_s = time.time()
    config = params_mod.parse(params)
    _refuse_the_other_kind(node_runner, config.upstream_mode)
    clock = await peppygen.clock.init(node_runner)

    # The point-to-point solver is a second instance: move_arm solves run off
    # the event loop and must not share the control tick's solver state. The
    # plan check solves on a third, since a check and a move can solve at once.
    kinematics = Kinematics(urdf_path())
    point_solver = Kinematics(urdf_path())
    check_solver = Kinematics(urdf_path())
    limits = limits_mod.from_description(DESCRIPTION)

    reach = fit_reach_ball(kinematics, limits)
    runtime.log(
        f"reach ball center=({reach.center[0]:.3f}, {reach.center[1]:.3f}, "
        f"{reach.center[2]:.3f}) radius={reach.radius:.3f}"
    )
    coordinator = Coordinator(config, kinematics, limits, reach, clock)
    placer = Placer(node_runner, ROBOT_FRAME, config.lookup_timeout_s)
    gate = HaltGate()
    layer = ActionLayer(
        coordinator,
        config,
        limits,
        placer,
        clock.now,
        gate,
        lambda: confirm_fleet_halt(peppygen, node_runner, gate),
    )

    async def act_on(edge: HoldEdge | None) -> None:
        layer.act_on(edge)

    runtime.log(f"upstream_mode={config.upstream_mode.value}")

    token = node_runner.cancellation_token()
    period_s = 1.0 / config.control_rate_hz
    effort_unsupported = runtime.Latch()

    def on_joint_setpoints(turn: Turn, m):
        coordinator.leader_joints.take(
            turn,
            parse_joint_setpoints(m.positions, m.velocities, m.efforts),
            wire_timestamp_s=m.timestamp,
        )

    def on_gripper_setpoints(turn: Turn, m):
        opening = parse_gripper_setpoint(m.opening, m.max_effort)
        # The opening still streams, and the follower's states already
        # advertise max_effort 0 (no effort control).
        note_ignored_max_effort(effort_unsupported, m.max_effort > 0.0, "leader")
        coordinator.leader_gripper.take(turn, opening, wire_timestamp_s=m.timestamp)

    tasks = [
        asyncio.create_task(_run_control(node_runner, clock, coordinator, layer, period_s, token)),
        asyncio.create_task(follow_fleet_changes(peppygen, node_runner, gate, act_on)),
        asyncio.create_task(
            _relay_states(
                node_runner,
                clock,
                source_module=follower_joint_states,
                sink_module=leader_joint_states,
                label="arm joint_states",
                state_timeout_s=WIRE_AGE_LIMIT_S,
                token=token,
                parse=parse_arm_states,
                apply=_adopt_arm_states(coordinator),
            )
        ),
        asyncio.create_task(
            _relay_states(
                node_runner,
                clock,
                source_module=follower_gripper_states,
                sink_module=leader_gripper_states,
                label="gripper_states",
                state_timeout_s=WIRE_AGE_LIMIT_S,
                token=token,
                parse=parse_gripper_states,
                apply=_adopt_gripper_states(coordinator),
            )
        ),
        asyncio.create_task(
            _consume(
                node_runner, clock, leader_gripper_setpoints, WIRE_AGE_LIMIT_S, token,
                "leader gripper_setpoints", on_gripper_setpoints,
            )
        ),
        asyncio.create_task(
            runtime.serve(node_runner, get_limb_names, _limb_names, "get_limb_names")
        ),
        # The initializer that serves the description may start after this
        # node: the check asks once setup has returned, and a description of
        # another build ends the node.
        asyncio.create_task(description_check.check(node_runner)),
    ]
    if config.upstream_mode is UpstreamMode.JOINTS:
        tasks.append(
            asyncio.create_task(
                _consume(
                    node_runner, clock, leader_joint_setpoints, WIRE_AGE_LIMIT_S, token,
                    "leader joint_setpoints", on_joint_setpoints,
                )
            )
        )
    else:
        tasks.append(
            asyncio.create_task(
                _consume_pose_setpoints(node_runner, clock, coordinator, placer, token)
            )
        )

    def server(module, make_decide, driver, label):
        # One pending slot per server: a failed delivery on one action can
        # only ever walk back its own admission.
        pending = PendingSlot()
        return (module, make_decide(pending), drive_taking(pending, driver), pending, label)

    def drive_posture(ctx, plan):
        return layer.drive_posture(
            ctx, plan, kinematics, move_to_ready.ResultGraspPointsItem
        )

    def drive_home(ctx, move):
        return layer.drive_home(ctx, move, kinematics, move_to_home.ResultGraspPointsItem)

    action_servers = [
        server(move_arm_joints,
               lambda p: layer.decide_arm_joints(move_arm_joints, p),
               layer.drive_arm, "move_arm_joints"),
        server(execute_joint_path, layer.decide_joint_path, layer.drive_joint_path,
               "execute_joint_path"),
        server(move_to_ready,
               lambda p: layer.decide_posture(move_to_ready, postures.READY_POSITIONS_RAD, p),
               drive_posture, "move_to_ready"),
        server(move_to_home,
               lambda p: layer.decide_home(move_to_home, postures.HOME_POSITIONS_RAD, p),
               drive_home, "move_to_home"),
        server(move_arm,
               lambda p: layer.decide_pose(move_arm, p),
               lambda ctx, goal: layer.drive_pose(ctx, goal, point_solver, kinematics),
               "move_arm"),
        server(move_gripper,
               lambda p: layer.decide_gripper(move_gripper, p),
               layer.drive_gripper, "move_gripper"),
    ]
    # robot_stop's stop, the robot stop the robot's MCP endpoint calls: it is
    # announced on stops with the instance that sent it, then the control
    # loop runs it, and a stop the loop does not take and answer in time gets
    # an error reply with `attempt_failed`. A request that gives no reason is
    # announced and run with the reason "", which stop_reason names
    # `stopped`.
    stop_announcements = await robot_stops.declare_publisher(node_runner)

    async def on_robot_stop(request) -> robot_stop.Response:
        reason = "" if request.data.reason is None else request.data.reason
        await _announce_stop(stop_announcements, request, reason)
        try:
            stopped = await layer.request_stop(reason)
        except Refusal as e:
            raise robot_stop.Failure(e.kind, str(e)) from None
        return robot_stop.Response(stopped=stopped)

    async def on_check_arm_move(request) -> check_arm_move.Response:
        d = request.data
        try:
            check = await layer.check_arm_move(d.arm_name, d.target, d.duration_s, check_solver)
        except Refusal as e:
            # The error reply of a check that move_arm would refuse, with
            # the kind of that refusal.
            raise check_arm_move.Failure(e.kind, str(e)) from None
        return check_arm_move.Response(
            reachable=check.reachable, reason=check.reason, duration_s=check.duration_s
        )

    # The moves, the robot stop and the plan check serve from the first fleet
    # listing on (serve_once_listed, which alone starts them): until then the
    # backbone does not know whether the stack is halted, and robot_stop's
    # fleet hold holds the robot.
    async def serve_moving() -> None:
        async with asyncio.TaskGroup() as group:
            for module, decide, drive, pending, label in action_servers:
                group.create_task(
                    serve_action(node_runner, module, token, decide, drive, layer, pending, label)
                )
            group.create_task(runtime.serve(node_runner, robot_stop, on_robot_stop, "robot_stop"))
            group.create_task(
                runtime.serve(node_runner, check_arm_move, on_check_arm_move, "check_arm_move")
            )

    tasks.append(asyncio.create_task(serve_once_listed(token, gate, serve_moving)))
    tasks.append(
        asyncio.create_task(
            _publish_readouts(node_runner, clock, coordinator, kinematics, started_s, token)
        )
    )
    # The workspace answers measure reach in a worker process of their own,
    # with its own solver on the same model bytes, so the control loop above
    # keeps its rate while a surface is measured.
    tasks.append(
        asyncio.create_task(
            workspace_service.serve(node_runner, ReachWorker(urdf_path()), placer)
        )
    )
    return tasks


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
