"""Wiring: parse parameters, check the description the robot's initializer
serves, build the kinematics, limits, the placement of commands by the
robot's tree and the coordinator, and run the control tick, the upstream
consumers, the state relays, the readouts (limb_states and the joints'
transforms), the limb name service, the robot stop and the plan check, one
server per exposed action, and the workspace services."""

from __future__ import annotations

import asyncio
import math
import time

import peppygen.clock
from control_core_py import runtime
from control_core_py.runtime import CancellationToken, SetpointError
from peppygen import NodeBuilder, NodeRunner
from peppygen.emitted_topics.limb_state import limb_states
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
from peppygen.paired_topics.arm import joint_setpoints as follower_joint_setpoints
from peppygen.paired_topics.arm import joint_states as follower_joint_states
from peppygen.paired_topics.gripper import (
    gripper_setpoints as follower_gripper_setpoints,
)
from peppygen.paired_topics.gripper import gripper_states as follower_gripper_states
from peppygen.paired_topics.leader_arm import joint_setpoints as leader_joint_setpoints
from peppygen.paired_topics.leader_arm import joint_states as leader_joint_states
from peppygen.paired_topics.leader_gripper import (
    gripper_setpoints as leader_gripper_setpoints,
)
from peppygen.paired_topics.leader_gripper import gripper_states as leader_gripper_states
from peppygen.paired_topics.leader_pose import pose_setpoints as leader_pose_setpoints
from peppygen.paired_topics.leader_pose import pose_states as leader_pose_states
from peppygen.parameters import Parameters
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
from so101_backbone.coordinator import Coordinator, JointsCommand, PoseCommand
from so101_backbone.failures import Refusal
from so101_backbone.kinematics import Kinematics
from so101_backbone.model import ARM, DESCRIPTION, ROBOT_FRAME, urdf_path
from so101_backbone.placement import Placer
from so101_backbone.reach import fit_reach_ball
from so101_backbone.transforms import transforms_message
from so101_backbone.wire import parse_arm_states, parse_gripper_states, parse_pose_setpoint
from so101_backbone.workspace import ReachWorker

runtime.configure("so101_backbone")

# Cadence of the FK-backed human/monitor readouts, decimated off the control
# loop; their only consumers are panels and monitors.
_READOUT_PERIOD_S = 0.05

# This robot's limb tables as limb_state carries them, one arm and one
# gripper: the labels on every snapshot and the answer get_limb_names gives.
_ARM_NAMES = [ARM.name]
_JOINTS_PER_ARM = [len(ARM.joints)]
_GRIPPER_NAMES = [ARM.gripper.name]


def _now_s() -> float:
    return peppygen.clock.now_ns() / 1e9


def _limb_names(_request) -> get_limb_names.Response:
    """The limb vocabulary this robot answers to, held whatever its limbs are
    measuring and whoever is leading."""
    return get_limb_names.Response(
        arm_names=_ARM_NAMES,
        joints_per_arm=_JOINTS_PER_ARM,
        gripper_names=_GRIPPER_NAMES,
    )


async def _run_control(
    node_runner: NodeRunner,
    coordinator: Coordinator,
    layer: ActionLayer,
    period_s: float,
    token: CancellationToken,
):
    arm_pub = await follower_joint_setpoints.declare_publisher(node_runner)
    gripper_pub = await follower_gripper_setpoints.declare_publisher(node_runner)
    arm_computing = runtime.Latch()
    gripper_computing = runtime.Latch()
    arm_failing = runtime.Latch()
    gripper_failing = runtime.Latch()
    rate = runtime.RateMeter("control loop", 1.0 / period_s)

    def stamped(stamp: float | None) -> float:
        """Streamed samples keep the leader's capture stamp so the wire never
        hides this hop's latency; plan samples are authored here and stamped
        now."""
        return stamp if stamp is not None else _now_s()

    async def publish_setpoint(publisher, failing, report, command, build, label):
        """Publish one tick's setpoint and report its fate. The fate feeds the
        plan lifecycle: a goal completes only when its final sample is
        delivered, and an undelivered mid-plan sample fails the plan it came
        from. The command travels through rather than being captured, so an
        abort landing during the publish cannot change what gets reported."""
        try:
            await publisher.publish(build(command))
        except Exception as e:
            failing.trip(f"{label} publish failing: {e!r}")
            report(False, None)
            return
        failing.clear()
        report(True, command)

    async for _ in runtime.ticks(period_s, token):
        rate.tick()
        # The robot stops handed since the last tick run first, so the limbs'
        # setpoints below are the ones the stops leave. A stop that raises
        # answers its own caller.
        layer.take_stops()
        now = time.monotonic()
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
        if arm_target is not None:
            await publish_setpoint(
                arm_pub,
                arm_failing,
                coordinator.arm_published,
                arm_target,
                lambda command: follower_joint_setpoints.build_message(
                    stamped(coordinator.arm_tick_stamp_s), list(command), [], []
                ),
                "arm setpoint",
            )
        if gripper_target is not None:
            await publish_setpoint(
                gripper_pub,
                gripper_failing,
                coordinator.gripper_published,
                gripper_target,
                lambda command: follower_gripper_setpoints.build_message(
                    stamped(coordinator.gripper_tick_stamp_s), command, 0.0
                ),
                "gripper setpoint",
            )


async def _consume(
    node_runner: NodeRunner,
    topic_module,
    stale_timeout_s: float,
    token: CancellationToken,
    label: str,
    handle,
):
    """One upstream leader slot's stream over the shared gated consume, which
    hands `handle` each message with its peer."""
    subscription = await topic_module.subscribe(node_runner)
    await runtime.consume_gated(subscription, token, label, _now_s, stale_timeout_s, handle)


async def _consume_pose_setpoints(
    node_runner: NodeRunner,
    coordinator: Coordinator,
    placer: Placer,
    token: CancellationToken,
):
    """The leaders' pose streams over the shared gated consume: each setpoint
    parsed into a pose in its frame at its time, then, when the leader hold
    keeps its leader, placed in the robot frame by the robot's tree, as
    pose_link places a setpoint, and noted on the hold at its arrival. A
    setpoint stamped at a time keeps its stamp downstream; one with no
    timestamp, at the latest time, is stamped as it is taken. A setpoint the
    tree cannot place is rejected, as one no contract takes is, and marks no
    leader."""

    async def handle(peer, m) -> None:
        arrival_s = time.monotonic()
        setpoint = parse_pose_setpoint(m.frame, m.timestamp, m.position, m.orientation)
        if not coordinator.keeps_leader(peer.producer, arrival_s):
            return
        try:
            pose = await placer.place_setpoint(setpoint)
        except Refusal as e:
            raise SetpointError(str(e)) from None
        coordinator.keep_arm_command(
            peer.producer,
            PoseCommand(pose.position.position, pose.orientation.xyzw),
            arrival_s,
            _now_s() if m.timestamp is None else m.timestamp,
        )

    await _consume(
        node_runner, leader_pose_setpoints, WIRE_AGE_LIMIT_S, token,
        "leader pose_setpoints", handle,
    )


class _ToEveryMember:
    """The publisher of a topic on a leader slot that holds several leaders:
    each message goes to every leader the slot holds."""

    def __init__(self, publisher) -> None:
        self._publisher = publisher

    async def publish(self, payload) -> None:
        """Send `payload` to every member of the slot. A send that fails stops
        no send to another member; the first failure is raised once every
        member was sent to."""
        failures = []
        for peer in self._publisher.peers():
            try:
                await self._publisher.publish_to(peer, payload)
            except Exception as e:
                failures.append(e)
        if failures:
            raise failures[0]


async def _declare_to_every_member(node_runner: NodeRunner, topic_module) -> _ToEveryMember:
    """The publisher of `topic_module`, a topic of a leader slot that holds
    several leaders, sending to every member."""
    return _ToEveryMember(await topic_module.declare_publisher(node_runner))


async def _relay_states(
    node_runner: NodeRunner,
    *,
    source_module,
    declare_sink,
    label: str,
    state_timeout_s: float,
    token: CancellationToken,
    parse,
    apply,
):
    """One measured-state relay: fold the follower's state into the
    coordinator and republish it upstream, through the publisher
    `declare_sink` declares.

    Measured state is a trust boundary like any other input, so `parse`
    returns None for a message that must neither anchor motion nor be
    relayed as if the follower said something coherent. A sample stamped far
    from now, past or future, gets the same backlog-replay defense the
    leader streams get. `apply` adopts the parsed value and returns the
    message to relay.
    """
    subscription = await source_module.subscribe(node_runner)
    publisher = await declare_sink()
    malformed = runtime.Latch()
    stale = runtime.Latch()
    failing = runtime.Latch()
    async for _producer, m in runtime.messages(subscription, token, label):
        parsed = parse(m)
        if parsed is None:
            malformed.trip(f"malformed {label} from the follower; dropping")
            continue
        malformed.clear()
        age_s = _now_s() - m.timestamp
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
    coordinator: Coordinator,
    kinematics: Kinematics,
    started_s: float,
    token: CancellationToken,
):
    """The FK-backed readouts, one solve per snapshot: limb_states (the
    pairing-free whole-robot readout; any stale limb skips the tick, a
    partial robot is not a snapshot), the transforms of the arm's and the
    gripper's joints of that snapshot, which started over at `started_s`,
    and the pose_states to every leader on the pose slot. Every pose is in
    the robot frame, and stamps are the measurement's capture time."""
    limb_publisher = await limb_states.declare_publisher(node_runner)
    transforms_publisher = await transforms.declare_publisher(node_runner)
    pose_publisher = await _declare_to_every_member(node_runner, leader_pose_states)
    failing = runtime.Latch()
    async for _ in runtime.ticks(_READOUT_PERIOD_S, token):
        measured = coordinator.fresh_measured_joints()
        if measured is None:
            continue
        try:
            timestamp = coordinator.measured_joints.wire_timestamp_s
            assert timestamp is not None, (
                "the relay sets the capture stamp with the value it belongs to"
            )
            position, orientation = kinematics.forward_kinematics(measured)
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
            # Last: a leader that leaves the pose slot while it is sent to
            # costs this tick no snapshot.
            await pose_publisher.publish(
                leader_pose_states.build_message(
                    ROBOT_FRAME, timestamp, list(position), list(orientation)
                )
            )
            failing.clear()
        except Exception as e:
            failing.trip(f"readout publish failing: {e!r}")


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    # Every transform this process publishes starts over when it starts.
    started_s = time.time()
    config = params_mod.parse(params)
    await peppygen.clock.init(node_runner)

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
    coordinator = Coordinator(config, kinematics, limits, reach)
    placer = Placer(node_runner, ROBOT_FRAME, config.lookup_timeout_s)
    layer = ActionLayer(coordinator, config, limits, placer, _now_s)

    token = node_runner.cancellation_token()
    period_s = 1.0 / config.control_rate_hz
    effort_unsupported = runtime.Latch()

    # Each leader's setpoints are noted on the leader hold at their arrival,
    # keyed by their producer.
    def on_joint_setpoints(peer, m):
        arrival_s = time.monotonic()
        joints = parse_joint_setpoints(m.positions, m.velocities, m.efforts)
        coordinator.keep_arm_command(peer.producer, JointsCommand(joints), arrival_s, m.timestamp)

    def on_gripper_setpoints(peer, m):
        arrival_s = time.monotonic()
        opening = parse_gripper_setpoint(m.opening, m.max_effort)
        # The opening still streams, and the follower's states already
        # advertise max_effort 0 (no effort control).
        note_ignored_max_effort(effort_unsupported, m.max_effort, "leader")
        coordinator.keep_gripper_opening(peer.producer, opening, arrival_s, m.timestamp)

    tasks = [
        asyncio.create_task(_run_control(node_runner, coordinator, layer, period_s, token)),
        asyncio.create_task(
            _relay_states(
                node_runner,
                source_module=follower_joint_states,
                declare_sink=lambda: leader_joint_states.declare_publisher(node_runner),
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
                source_module=follower_gripper_states,
                declare_sink=lambda: _declare_to_every_member(node_runner, leader_gripper_states),
                label="gripper_states",
                state_timeout_s=WIRE_AGE_LIMIT_S,
                token=token,
                parse=parse_gripper_states,
                apply=_adopt_gripper_states(coordinator),
            )
        ),
        asyncio.create_task(
            _consume(
                node_runner, leader_joint_setpoints, WIRE_AGE_LIMIT_S, token,
                "leader joint_setpoints", on_joint_setpoints,
            )
        ),
        asyncio.create_task(_consume_pose_setpoints(node_runner, coordinator, placer, token)),
        asyncio.create_task(
            _consume(
                node_runner, leader_gripper_setpoints, WIRE_AGE_LIMIT_S, token,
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
    tasks.extend(
        asyncio.create_task(
            serve_action(node_runner, module, token, decide, drive, layer, pending, label)
        )
        for module, decide, drive, pending, label in action_servers
    )

    # robot_stop's stop, the robot stop the robot's MCP endpoint calls: the
    # control loop runs it, and a stop the loop does not take and answer in
    # time gets an error reply with `attempt_failed`.
    async def on_robot_stop(request) -> robot_stop.Response:
        try:
            stopped = await layer.request_stop(request.data.reason)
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

    tasks.append(
        asyncio.create_task(runtime.serve(node_runner, robot_stop, on_robot_stop, "robot_stop"))
    )
    tasks.append(
        asyncio.create_task(
            runtime.serve(node_runner, check_arm_move, on_check_arm_move, "check_arm_move")
        )
    )
    tasks.append(
        asyncio.create_task(
            _publish_readouts(node_runner, coordinator, kinematics, started_s, token)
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
