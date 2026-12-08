"""The keep step of the leader slots' setpoints (so101_backbone.streams) on a
coordinator, under the set clock: each leader is the producer of its
setpoints, and a setpoint that does not parse or that the tree cannot place
keeps no hold. Times are binary fractions of a second, so each sum at the
deadman's edge is exact. And the send of a state to every leader of a slot."""

import asyncio
from types import SimpleNamespace

import peppylib
import pytest
from conftest import RobotFramePlacer, make_coordinator, tick_arm_at
from control_core_py.runtime import Latch, SetpointError
from so101.staleness import COMMAND_SILENCE_LIMIT_S

from so101_backbone.model import ROBOT_FRAME
from so101_backbone.streams import (
    ToEveryMember,
    keep_gripper_setpoint,
    keep_joint_setpoints,
    keep_pose_setpoint,
)


def leader(instance_id: str) -> peppylib.PeerInfo:
    """The peer of a leader slot's message, sent by `instance_id`."""
    return peppylib.PeerInfo(peppylib.ProducerRef("core", instance_id), "leader_link")


HANDS = leader("hands")
HEADSET = leader("headset")
TARGET = (1.0, 1.1, 1.2, 1.3, 1.4)
IDENTITY = (0.0, 0.0, 0.0, 1.0)
# The smallest step past the deadman's edge the tests take.
PAST_S = 2.0**-20


def node_now_s() -> float:
    """The node's clock, which stamps a pose setpoint with no timestamp."""
    return 1234.5


def joint_setpoints(positions):
    return SimpleNamespace(timestamp=None, positions=list(positions), velocities=[], efforts=[])


def gripper_setpoint(opening: float, max_effort: float = 0.0):
    return SimpleNamespace(timestamp=None, opening=opening, max_effort=max_effort)


def pose_setpoint(frame: str, timestamp=None, orientation=IDENTITY):
    return SimpleNamespace(
        frame=frame, timestamp=timestamp, position=[0.1, 0.0, 0.2], orientation=list(orientation)
    )


async def test_a_holder_whose_poses_the_tree_cannot_place_loses_the_hold_after_the_window(
    fake_kinematics, clock
):
    c = make_coordinator(fake_kinematics)
    placer = RobotFramePlacer()
    await keep_pose_setpoint(c, placer, node_now_s, HANDS, pose_setpoint(ROBOT_FRAME), 100.0)
    # The hands stream on, in a frame the tree refuses: none of it is a
    # setpoint, so their newest stays 100.0.
    for at_s in (100.0625, 100.125, 100.25):
        clock.now_s = at_s
        with pytest.raises(SetpointError, match="nowhere"):
            await keep_pose_setpoint(c, placer, node_now_s, HANDS, pose_setpoint("nowhere"), at_s)
    edge_s = 100.0 + COMMAND_SILENCE_LIMIT_S
    clock.now_s = edge_s
    keep_joint_setpoints(c, HEADSET, joint_setpoints(TARGET), edge_s)
    assert tick_arm_at(c, clock, edge_s) == fake_kinematics.solution
    clock.now_s = edge_s + PAST_S
    keep_joint_setpoints(c, HEADSET, joint_setpoints(TARGET), edge_s + PAST_S)
    assert tick_arm_at(c, clock, edge_s + PAST_S) == TARGET


async def malformed_joints(c, peer, arrival_s):
    keep_joint_setpoints(c, peer, joint_setpoints(TARGET[:4]), arrival_s)


async def malformed_opening(c, peer, arrival_s):
    keep_gripper_setpoint(c, Latch(), peer, gripper_setpoint(float("nan")), arrival_s)


async def malformed_pose(c, peer, arrival_s):
    await keep_pose_setpoint(
        c, RobotFramePlacer(), node_now_s, peer,
        pose_setpoint(ROBOT_FRAME, orientation=(0.0, 0.0, 0.0, 0.0)), arrival_s,
    )


@pytest.mark.parametrize("send_malformed", [malformed_joints, malformed_opening, malformed_pose])
async def test_a_malformed_setpoint_keeps_no_hold(fake_kinematics, clock, send_malformed):
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(0.5)
    with pytest.raises(SetpointError):
        await send_malformed(c, HANDS, clock.now_s)
    # No leader holds: the headset's setpoints of the same time are kept.
    keep_joint_setpoints(c, HEADSET, joint_setpoints(TARGET), clock.now_s)
    keep_gripper_setpoint(c, Latch(), HEADSET, gripper_setpoint(0.25), clock.now_s)
    assert tick_arm_at(c, clock, clock.now_s) == TARGET
    assert c.gripper_tick(clock.now_s) == 0.25


def test_the_max_effort_of_the_holders_openings_alone_is_logged(fake_kinematics, clock):
    # The dropped leader's max_effort between the holder's ends no run: the
    # holder's run logs once.
    c = make_coordinator(fake_kinematics)
    lines = []
    effort_unsupported = Latch(lines.append)
    for sender, max_effort in [(HANDS, 0.5), (HEADSET, 0.0), (HANDS, 0.5), (HEADSET, 0.5)]:
        keep_gripper_setpoint(
            c, effort_unsupported, sender, gripper_setpoint(0.25, max_effort), clock.now_s
        )
    assert lines == ["leader max_effort ignored: gripper ceiling is fixed in firmware; suppressing repeats"]


class GatedPlacer(RobotFramePlacer):
    """Places as RobotFramePlacer does once the test sets `release`, and sets
    `placing` as it starts."""

    def __init__(self) -> None:
        self.placing = asyncio.Event()
        self.release = asyncio.Event()

    async def place(self, stamped, what: str):
        self.placing.set()
        await self.release.wait()
        return await super().place(stamped, what)


async def test_a_pose_whose_leader_lost_the_hold_while_it_was_placed_is_dropped(
    fake_kinematics, clock
):
    c = make_coordinator(fake_kinematics)
    placer = GatedPlacer()
    keep_joint_setpoints(c, HEADSET, joint_setpoints(TARGET), 100.0)
    # The hands' pose arrives once the headset has been silent past the
    # deadman, so it is placed; the headset's opening arrives meanwhile.
    clock.now_s = 100.375
    placed = asyncio.ensure_future(
        keep_pose_setpoint(
            c, placer, node_now_s, HANDS, pose_setpoint(ROBOT_FRAME, timestamp=100.375), 100.375
        )
    )
    await placer.placing.wait()
    clock.now_s = 100.4375
    keep_gripper_setpoint(c, Latch(), HEADSET, gripper_setpoint(0.25), 100.4375)
    placer.release.set()
    await placed
    assert not c.leader_streams_arm()
    assert tick_arm_at(c, clock, 100.5) is None


class RefusingPeerPublisher:
    """A multi slot's publisher whose slot holds `peers`, refusing a send to
    each peer of `refused`."""

    def __init__(self, peers, refused):
        self._peers = list(peers)
        self._refused = set(refused)
        self.sent = []

    def peers(self):
        return list(self._peers)

    async def publish_to(self, peer, payload):
        if peer in self._refused:
            raise RuntimeError(f"{peer} refused the send")
        self.sent.append((peer, payload))


async def test_a_send_to_every_member_goes_on_past_a_member_that_refuses_and_raises_after():
    publisher = RefusingPeerPublisher(["first", "refusing", "last"], refused=["refusing"])
    with pytest.raises(RuntimeError, match="refusing refused the send"):
        await ToEveryMember(publisher).publish(b"state")
    assert publisher.sent == [("first", b"state"), ("last", b"state")]


class LeavingPeerPublisher(RefusingPeerPublisher):
    """A multi slot's publisher whose members of `leaving` leave the slot as
    they are sent to, and are refused the send, as peppylib refuses a peer
    the slot no longer holds."""

    def __init__(self, peers, leaving):
        super().__init__(peers, refused=leaving)

    async def publish_to(self, peer, payload):
        if peer in self._refused:
            self._peers.remove(peer)
        await super().publish_to(peer, payload)


async def test_a_member_that_leaves_during_its_send_is_no_failure():
    publisher = LeavingPeerPublisher(["first", "leaving", "last"], leaving=["leaving"])
    await ToEveryMember(publisher).publish(b"state")
    assert publisher.sent == [("first", b"state"), ("last", b"state")]
