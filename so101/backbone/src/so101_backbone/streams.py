"""The keep step of the leader slots' setpoints: each setpoint is parsed,
then noted on the coordinator's leader hold at its arrival, keyed by its
leader, the producer of the message. A pose is placed in the robot frame
between the hold's answer and the note, and only when the hold keeps its
leader. A setpoint that does not parse, and a pose the tree cannot place,
raise SetpointError before any note: they keep no hold and mark no limb.

Each step takes `arrival_s`, the time.monotonic reading as the setpoint
arrived, which the coordinator's limb stamps read too. The states go back to
every leader of a slot that holds several (ToEveryMember)."""

from __future__ import annotations

from collections.abc import Callable

from control_core_py.runtime import Latch, SetpointError
from so101.setpoints import parse_gripper_setpoint, parse_joint_setpoints

from so101_backbone.actions import note_ignored_max_effort
from so101_backbone.coordinator import Coordinator, JointsCommand, PoseCommand
from so101_backbone.failures import Refusal
from so101_backbone.wire import parse_pose_setpoint


def keep_joint_setpoints(coordinator: Coordinator, peer, m, arrival_s: float) -> None:
    """Keep the joint setpoints `m` of the leader `peer` streams on the joint
    slot, which arrived at `arrival_s`."""
    joints = parse_joint_setpoints(m.positions, m.velocities, m.efforts)
    coordinator.keep_arm_command(peer.producer, JointsCommand(joints), arrival_s, m.timestamp)


def keep_gripper_setpoint(
    coordinator: Coordinator, effort_unsupported: Latch, peer, m, arrival_s: float
) -> None:
    """Keep the gripper setpoint `m` of the leader `peer` streams on the
    gripper slot, which arrived at `arrival_s`. The max_effort of a kept
    setpoint is logged once a run on `effort_unsupported`."""
    opening = parse_gripper_setpoint(m.opening, m.max_effort)
    if coordinator.keep_gripper_opening(peer.producer, opening, arrival_s, m.timestamp):
        # The opening still streams, and the follower's states already
        # advertise max_effort 0 (no effort control).
        note_ignored_max_effort(effort_unsupported, m.max_effort, "leader")


async def keep_pose_setpoint(
    coordinator: Coordinator, placer, now_s: Callable[[], float], peer, m, arrival_s: float
) -> None:
    """Keep the pose setpoint `m` of the leader `peer` streams on the pose
    slot, which arrived at `arrival_s`: parsed into a pose in its frame at its
    time, placed by `placer` in the robot frame as pose_link places a
    setpoint, and noted. A setpoint stamped at a time keeps its stamp
    downstream; one with no timestamp, at the latest time, is stamped with
    `now_s`, the node's clock, as it is taken. A setpoint the tree cannot
    place is rejected, as one no contract takes is. The note decides again
    after the placement: a leader that lost the hold meanwhile is dropped."""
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
        now_s() if m.timestamp is None else m.timestamp,
    )


class ToEveryMember:
    """The publisher of a topic on a leader slot that holds several leaders:
    each message goes to every leader the slot holds."""

    def __init__(self, publisher) -> None:
        self._publisher = publisher

    async def publish(self, payload) -> None:
        """Send `payload` to every member of the slot. A send that fails stops
        no send to another member, and the first failure is raised once every
        member was sent to. A member that left the slot during its send is
        refused it, and that refusal is no failure."""
        failures = []
        for peer in self._publisher.peers():
            try:
                await self._publisher.publish_to(peer, payload)
            except Exception as e:
                if peer in self._publisher.peers():
                    failures.append(e)
        if failures:
            raise failures[0]


async def declare_to_every_member(node_runner, topic_module) -> ToEveryMember:
    """The publisher of `topic_module`, a topic of a leader slot that holds
    several leaders, sending to every member."""
    return ToEveryMember(await topic_module.declare_publisher(node_runner))
