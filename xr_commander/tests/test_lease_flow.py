"""The lease follows the grip on the wire: the pose stream and the posture
button against the generated mocks of the daemon target `fleet`, of the
robot's `robot_stop` and of its postures, on an injected clock.

Each test follows a fixed order of events: the clock moves only once every
loop of the test waits on it, so one tick is one step of each loop, and an
engaged hand or its release burst sends one pose per tick. The robot's
follower reports its measured pose at every tick, as a live one does. Where
a test proves that nothing was streamed, it moves the measured pose before
the next squeeze: the stream sends in order on one wire, so the first message
being the new pose proves that nothing went out before it.
"""

import asyncio
import contextlib
from itertools import groupby

import peppygen.clock
import pytest
from control_core_py.robot_leases import ChangeKind, LeaseEventKind
from control_core_py_testing.clock import ManualClock
from control_core_py_testing.fleet import ScriptedLease, lease_feedback
from peppygen.consumed_actions.fleet import changes, lease
from peppygen.consumed_actions.postures import move_to_home
from peppygen.consumed_services.fleet import check_move
from peppygen.consumed_services.robot_stop import stop
from peppygen.paired_topics.right_arm import pose_setpoints as right_arm_pose_setpoints
from peppygen.paired_topics.right_gripper import (
    gripper_setpoints as right_gripper_setpoints,
)

from tests.helpers import (
    CALL_S,
    DIRECTOR,
    DIRECTOR_LEASE,
    ELSEWHERE,
    HALTED,
    HALTER,
    HELD_TICKS,
    HOME_REACHED,
    OTHER_FRAME,
    POSE,
    REPORTED_AT_S,
    ROBOT,
    ROBOT_FRAME,
    SETTINGS,
    TICK_S,
    WIRE_TICKS,
    ScriptedHeadset,
    TickedRig,
    accept_both,
    backbone_answers_stop,
    boot_clocked,
    daemon_answers_check_move,
    daemon_answers_release,
    daemon_answers_take,
    driver_on_the_wire,
    eventually,
    fleet_feedback,
    fleet_view,
    listed,
    pose_at,
    posture_done,
    reported,
    robots_of,
    running,
    settle,
    wire_stops,
)
from xr_commander import fleet, postures, publish
from xr_commander.clutch import HandClutch
from xr_commander.devices import Hand, primary_pressed
from xr_commander.fleet import LEASE_NAME, Timing
from xr_commander.grip_world import ROBOT_NOTE, Engaged, Idle, Requesting

# Where the hand drives the arm in the halt test: neither the arm's pose nor
# the pose it moves to later.
HAND_AWAY = pose_at((0.1, 0.0, 0.0))


class Rig(TickedRig):
    """The headset's right hand on one robot of the fleet listing, with the
    daemon, the robot's robot_stop and its postures played by the mocks.
    The driver is listed with the robot unless the rig `follows_fleet`: the
    goals of the fleet then give it its listing."""

    def __init__(self, h, clock: ManualClock, *, follows_fleet: bool = False) -> None:
        super().__init__(clock)
        self.h = h
        robots = robots_of(h)
        goals = postures.PostureGoals(
            h.node_runner,
            {"home": move_to_home},
            SETTINGS.posture_move_duration_s,
            clock,
        )
        self.driver = driver_on_the_wire(h, wire_stops(h, robots), clock, goals)
        if not follows_fleet:
            listed(self.driver, ROBOT)
        self.robots = robots
        self.session = ScriptedHeadset(clock)
        self.measured = publish.MeasuredPoses(clock.monotonic)
        self.peer = robots.peer_of(right_arm_pose_setpoints, robots.chosen())
        # Where the follower measures the arm, and the frame it reports it
        # in; it reports at every tick.
        self.arm_at = POSE
        self.arm_frame = ROBOT_FRAME
        self.daemon = h.mocks.deps.fleet
        self.stops = h.mocks.deps.robot_stop[0].robot_stop_stop
        self.postures = h.mocks.deps.postures[0].move_to_home
        self.wire = h.mocks.pairings.right_arm[0].pose_setpoints

    def phase(self):
        """The right hand's grip phase."""
        return self.driver.world.grips.right.phase

    def engaged(self) -> bool:
        return isinstance(self.phase(), Engaged)

    def must_release(self) -> bool:
        return self.driver.world.hands.right.must_release

    def holds(self) -> bool:
        """Whether the headset holds the robot."""
        return self.driver.world.robot(ROBOT).hold is not None

    def grip_holds(self) -> bool:
        """Whether the right hand's grip is a reason of the robot's hold."""
        hold = self.driver.world.robot(ROBOT).hold
        return hold is not None and hold.has(Hand.RIGHT)

    def pose_stream(self, token):
        return publish.stream_pose(
            self.h.node_runner,
            topic_module=right_arm_pose_setpoints,
            gripper_module=right_gripper_setpoints,
            handedness="right",
            driver=self.driver,
            clutch=HandClutch(1.0),
            session=self.session,
            measured=self.measured,
            robots=self.robots,
            settings=SETTINGS,
            token=token,
            clock=self.clock,
        )

    def follow(self, token):
        """The two long goals of the fleet, with the driver as their
        listener."""
        return fleet.follow_fleet(
            self.h.node_runner,
            self.driver,
            changes_module=changes,
            lease_module=lease,
            timing=Timing(call_timeout_s=CALL_S, retry_s=1.0),
            token=token,
            clock=self.clock,
        )

    def posture_button(self, token):
        return postures.run_posture_button(
            action_module=move_to_home,
            pressed=primary_pressed,
            session=self.session,
            robots=self.robots,
            driver=self.driver,
            settings=SETTINGS,
            token=token,
            clock=self.clock,
        )

    def hold(self, *, squeeze=False, a=False, hand=POSE):
        """The right hand at `hand`, its grip and its A button."""
        self.session.press(pose=hand, right=(a, False, squeeze))

    async def tick(self, count=1):
        """The follower reports the arm's pose at every tick."""
        for _ in range(count):
            self.measured.set(self.peer, reported(self.arm_at, self.arm_frame))
            await super().tick()

    async def answer_take(self, refusal=None):
        await daemon_answers_take(self.daemon, ROBOT, refusal)

    async def answer_stop(self):
        await backbone_answers_stop(self.stops, ["right_arm"])

    async def answer_release(self):
        await daemon_answers_release(self.daemon, ROBOT)

    async def answer_check_move(self, refusal=None):
        await daemon_answers_check_move(self.daemon, ROBOT, refusal)

    async def press_a(self):
        """A press of A from rest: the posture button asks to take the
        robot."""
        self.hold()
        await self.tick()
        self.hold(a=True)
        await self.tick()

    async def release_grip(self):
        """Release the grip, and tick until the hand has seen the release and
        the grip is idle."""
        self.hold(squeeze=False)
        await self.ticks_until(
            lambda: not self.must_release() and isinstance(self.phase(), Idle)
        )

    async def squeeze_and_take(self):
        """A squeeze that takes the robot: the take, then the stop, then the
        grip engages, and its next tick streams from the measured pose."""
        self.hold(squeeze=True)
        await self.tick()
        await self.answer_take()
        await self.answer_stop()
        await eventually(self.engaged)
        await self.tick()

    async def next_streamed(self):
        """One tick, then the next pose on the wire: for a hand that streams
        at every tick."""
        await self.tick()
        return await asyncio.wait_for(self.wire.next(), CALL_S)

    async def streamed_until(self, position: float) -> list[float]:
        """The positions on the wire before the first at `position`."""
        before = []
        for _ in range(WIRE_TICKS):
            streamed = position_of(await self.next_streamed())
            if streamed == pytest.approx(position):
                return before
            before.append(streamed)
        raise AssertionError(f"the wire never reached {position}")


@contextlib.asynccontextmanager
async def rig(*loops: str, follows_fleet: bool = False):
    """The rig with the named loops of the headset running."""
    async with boot_clocked(
        robot_stop_instance_ids=[ROBOT],
        postures_instance_ids=[ROBOT],
        right_arm_members={ROBOT: None},
        right_gripper_members={ROBOT: None},
    ) as h:
        the_rig = Rig(h, ManualClock(), follows_fleet=follows_fleet)
        async with running(*(getattr(the_rig, loop) for loop in loops)) as tasks:
            the_rig.loops = tasks
            yield the_rig


def position_of(message) -> float:
    return message.position[0]


def runs(positions: list[float]) -> list[tuple[float, int]]:
    """Each run of one position on the wire, and its length."""
    return [
        (position, len(list(run)))
        for position, run in groupby(round(position, 6) for position in positions)
    ]


NO_RESULT = move_to_home.ResultResponseData(
    frame=ROBOT_FRAME, timestamp=REPORTED_AT_S, arm_names=[], grasp_points=[]
)


def halt(r: "Rig") -> None:
    r.driver.fleet_changed(fleet_view([ROBOT], halted_by=HALTER))


def clear_halt(r: "Rig") -> None:
    r.driver.fleet_changed(fleet_view([ROBOT]))


async def start_home(r: "Rig"):
    """A press of A that takes the robot and starts its move home: the
    accepted goal."""
    await r.press_a()
    await r.answer_take()
    await r.answer_stop()
    await r.answer_check_move()
    return await (await r.postures.next_goal(CALL_S)).accept()


async def test_a_squeeze_takes_the_lease_then_stops_the_moves_then_streams():
    async with rig("pose_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        await r.answer_take()
        # The stop is asked and not answered yet: the stream waits on it, so
        # the hand does not engage.
        request, responder = await r.stops.next_request(CALL_S)
        assert request.reason == LEASE_NAME
        await settle()
        assert isinstance(r.phase(), Requesting)
        await responder.respond(stop.ResponseData(stopped=["right_arm"]))
        await eventually(r.engaged)
        first = await r.next_streamed()
        assert first.position == [0.0, 0.0, 0.0]


async def test_a_refused_take_streams_nothing_and_the_hand_says_who_holds_the_robot():
    async with rig("pose_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        await r.answer_take(
            refusal="robot `backbone_inst` is leased by `director_inst`"
        )
        await eventually(lambda: r.driver.note(Hand.RIGHT) != "")
        assert (
            r.driver.note(Hand.RIGHT)
            == "squeeze refused: robot `backbone_inst` is leased by `director_inst`"
        )
        # The held grip asks nothing again until it is released.
        await r.tick(HELD_TICKS)
        assert r.must_release()
        assert len(r.daemon.take.captured()) == 1
        await r.release_grip()
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        assert position_of(await r.next_streamed()) == pytest.approx(0.4)


async def test_a_release_no_tick_read_before_the_take_answers_still_gets_its_stop():
    async with rig("pose_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        r.hold(squeeze=False)
        # No tick read the release: the take goes on to its stop, and the
        # grip engages at the stop's answer.
        await r.answer_take()
        await r.answer_stop()
        await eventually(r.engaged)
        # The next tick reads the release. The grip never drove, so no burst
        # runs, and it drops at that tick: the lease is released.
        await r.ticks_until(lambda: isinstance(r.phase(), Idle))
        await r.answer_release()
        assert not r.holds()
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        assert position_of(await r.next_streamed()) == pytest.approx(0.4)


async def test_each_setpoint_names_the_frame_the_arm_is_measured_in_at_the_time_of_its_tick():
    """The hand's target and the release burst each name the frame of the
    measured pose, at the time of its tick on the instance's clock, whatever
    the time of the measurement: a setpoint a stall holds back carries the
    time it was sent, by which the follower drops it."""
    async with rig("pose_stream") as r:
        before_s = peppygen.clock.now()
        await r.squeeze_and_take()
        r.hold(squeeze=True, hand=HAND_AWAY)
        driving = [await r.next_streamed() for _ in range(HELD_TICKS)]
        r.hold(squeeze=False)
        burst = [await r.next_streamed() for _ in range(publish.RELEASE_HOLD_MESSAGES)]
        after_s = peppygen.clock.now()
        assert position_of(driving[-1]) == pytest.approx(0.1)
        assert position_of(burst[-1]) == pytest.approx(0.0)
        assert {m.frame for m in driving + burst} == {ROBOT_FRAME}
        stamps = [m.timestamp for m in driving + burst]
        assert stamps == sorted(stamps)
        assert before_s <= stamps[0] and stamps[-1] <= after_s


async def test_a_change_of_the_measured_frame_re_anchors_the_hand_where_the_arm_is():
    """The follower reports in another frame mid-squeeze: the hand's target in
    the old frame stops, and the hand drives on from the arm's measured pose,
    in the new frame, keeping the robot."""
    async with rig("pose_stream") as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, hand=HAND_AWAY)
        await r.streamed_until(0.1)
        r.arm_frame = OTHER_FRAME
        streamed = [await r.next_streamed() for _ in range(HELD_TICKS)]
        frames = [m.frame for m in streamed]
        assert OTHER_FRAME in frames
        changed = frames.index(OTHER_FRAME)
        assert set(frames[changed:]) == {OTHER_FRAME}
        assert all(position_of(m) == pytest.approx(0.0) for m in streamed[changed:])
        assert r.engaged() and r.holds()


async def test_the_lease_is_released_only_after_the_release_burst():
    async with rig("pose_stream") as r:
        await r.squeeze_and_take()
        await r.next_streamed()
        r.hold(squeeze=False)
        released_at = r.clock.monotonic()
        # The burst runs a quarter second: the headset holds the robot
        # through it.
        await r.tick()
        assert r.holds()
        await r.ticks_until(lambda: not r.holds())
        assert r.clock.monotonic() - released_at >= publish.RELEASE_HOLD_S
        await r.answer_release()


async def test_a_squeeze_in_the_release_burst_drives_on_and_keeps_the_lease():
    async with rig("pose_stream") as r:
        await r.squeeze_and_take()
        await r.next_streamed()
        r.hold(squeeze=False)
        await r.tick()
        assert r.grip_holds() and not r.engaged()
        r.hold(squeeze=True)
        await r.ticks_until(r.engaged)
        # The burst stops: no take, no stop, and the lease stays past the
        # end the burst had.
        await r.tick(int(publish.RELEASE_HOLD_S / TICK_S) + 1)
        assert r.holds()
        assert len(r.daemon.take.captured()) == 1 and len(r.stops.captured()) == 1


async def test_a_press_in_the_release_burst_does_nothing_and_says_why():
    async with rig("pose_stream", "posture_button") as r:
        await r.squeeze_and_take()
        await r.next_streamed()
        r.hold(squeeze=False)
        await r.tick()
        assert r.grip_holds()
        r.hold(a=True)
        await r.tick()
        assert r.driver.posture_line() == (
            "move to home ignored: the grip was just released"
        )


async def test_a_posture_press_takes_the_robot_asks_the_daemon_and_holds_it_for_the_move():
    async with rig("posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move()
        goal = await (await r.postures.next_goal(CALL_S)).accept()
        assert r.holds()
        await goal.complete(posture_done(move_to_home))
        await r.answer_release()
        await eventually(lambda: r.driver.posture_line() == HOME_REACHED)


async def test_a_posture_press_the_daemon_refuses_releases_the_lease():
    async with rig("posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move(refusal=f"the stack is halted (by {HALTER})")
        await r.answer_release()
        await eventually(
            lambda: (
                r.driver.posture_line()
                == f"move to home refused: the stack is halted (by {HALTER})"
            )
        )


async def test_a_posture_goal_the_robot_refuses_releases_the_lease():
    async with rig("posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move()
        pending = await r.postures.next_goal(CALL_S)
        await pending.refuse(
            move_to_home.FailureKind.LEADER_STREAMING,
            "a leader is streaming arm commands; release the headset's grip",
        )
        await r.answer_release()
        await eventually(
            lambda: (
                r.driver.posture_line()
                == "move to home refused: a leader is streaming arm commands"
            )
        )


async def test_a_squeeze_during_a_posture_move_stops_it_and_keeps_the_lease_for_the_hand():
    async with rig("pose_stream", "posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move()
        goal = await (await r.postures.next_goal(CALL_S)).accept()
        # The squeeze stops the move in flight, and takes nothing.
        r.hold(squeeze=True)
        await r.tick()
        await r.answer_stop()
        await goal.complete_cancelled("stopped: driven from the headset", NO_RESULT)
        await eventually(lambda: r.driver.posture_line() == "move to home cancelled")
        await eventually(r.engaged)
        first = await r.next_streamed()
        assert first.position == [0.0, 0.0, 0.0]
        # The end of the stopped move released nothing: the hand holds the
        # robot until its burst ends.
        assert r.holds()
        r.hold(squeeze=False)
        await r.ticks_until(lambda: not r.holds())
        await r.answer_release()


async def test_a_grip_held_through_a_halt_streams_nothing_until_a_new_squeeze():
    async with rig("pose_stream") as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, hand=HAND_AWAY)
        await r.streamed_until(0.1)
        halt(r)
        # The let-go is a release: the hand disengages and waits for its grip
        # to be released, and the burst holds the arm where it is measured.
        await r.ticks_until(lambda: isinstance(r.phase(), Idle))
        assert r.must_release()
        clear_halt(r)
        await r.tick(HELD_TICKS)
        # A new squeeze asks again.
        await r.release_grip()
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        # The hand's target streamed until the halt, then the burst at the
        # measured pose, and nothing between the burst and the new squeeze.
        (target, _), (burst, burst_length) = runs(await r.streamed_until(0.4))
        assert (target, burst) == (0.1, 0.0)
        assert burst_length >= publish.RELEASE_HOLD_MESSAGES


async def test_a_squeeze_or_a_press_during_a_halt_takes_nothing_and_says_so():
    async with rig("pose_stream", "posture_button") as r:
        halt(r)
        r.hold(squeeze=True)
        await r.ticks_until(lambda: r.driver.note(Hand.RIGHT) != "")
        assert r.driver.note(Hand.RIGHT) == f"squeeze refused: {HALTED}"
        await r.release_grip()
        await r.press_a()
        await r.ticks_until(lambda: r.driver.posture_line() is not None)
        assert r.driver.posture_line() == f"move to home refused: {HALTED}"
        assert r.daemon.take.captured() == [] and r.stops.captured() == []
        # Nothing streamed: after the halt, the first pose is the new one.
        clear_halt(r)
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        assert position_of(await r.next_streamed()) == pytest.approx(0.4)


async def test_a_halt_during_a_posture_move_cancels_it():
    async with rig("posture_button") as r:
        goal = await start_home(r)
        halt(r)
        await asyncio.wait_for(goal.cancel_signal(), CALL_S)
        assert not r.holds()
        await goal.complete_cancelled("cancelled by its caller", NO_RESULT)


async def test_a_posture_goal_accepted_after_a_let_go_is_cancelled():
    async with rig("posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move()
        pending = await r.postures.next_goal(CALL_S)
        # The halt lands while the goal is on its way.
        halt(r)
        goal = await pending.accept()
        await asyncio.wait_for(goal.cancel_signal(), CALL_S)
        await goal.complete_cancelled("cancelled by its caller", NO_RESULT)
        # The halt still stands at the accept: its cause is the refusal's.
        await eventually(
            lambda: r.driver.posture_line() == f"move to home refused: {HALTED}"
        )


async def test_a_posture_goal_whose_send_is_lost_is_stopped_before_the_release():
    async with rig("posture_button") as r:
        await r.press_a()
        await r.answer_take()
        await r.answer_stop()
        await r.answer_check_move()
        # The robot gets the goal and drops it unanswered: the send fails.
        await r.postures.next_goal(CALL_S)
        await r.answer_stop()
        await r.answer_release()
        await eventually(
            lambda: (
                r.driver.posture_line()
                == "move to home refused: the goal could not be sent (see log)"
            )
        )


async def test_a_press_landing_with_a_squeeze_takes_nothing_and_says_to_let_go():
    async with rig("posture_button") as r:
        r.hold()
        await r.tick()
        r.hold(squeeze=True, a=True)
        await r.ticks_until(lambda: r.driver.posture_line() is not None)
        assert r.driver.posture_line() == "move to home ignored: release the grip first"
        assert r.daemon.take.captured() == []


async def test_a_press_during_a_posture_move_does_nothing_and_says_why():
    async with rig("posture_button") as r:
        goal = await start_home(r)
        await r.ticks_until(lambda: r.driver.posture_line() == "moving to home...")
        r.hold()
        await r.tick()
        r.hold(a=True)
        await r.ticks_until(lambda: r.driver.posture_line() != "moving to home...")
        assert r.driver.posture_line() == "move to home ignored: still moving to home"
        assert len(r.daemon.take.captured()) == 1
        await goal.complete(posture_done(move_to_home))
        await r.answer_release()


async def test_a_lease_end_that_a_listing_settles_against_the_headset_lets_go():
    async with rig("pose_stream", follows_fleet=True) as r, running(r.follow):
        follow, hold = await accept_both(r.daemon)
        await follow.publish_feedback(fleet_feedback(ROBOT))
        # The rig's driver follows the fleet from its start: wait for the
        # listing of the goals just started.
        await eventually(
            lambda: (
                r.driver.world.fleet.generation == 1 and r.driver.world.fleet.goals_run
            )
        )
        await r.squeeze_and_take()
        await hold.publish_feedback(
            lease_feedback(
                peppygen, LeaseEventKind.LEASE_END, ROBOT, "the stack was reset"
            )
        )
        # The daemon allows the move, at the revision where the director took
        # the robot and opened its lease.
        request, responder = await r.daemon.check_move.next_request(CALL_S)
        assert (request.instance, request.robot) == (None, ROBOT)
        await responder.respond(check_move.ResponseData(refusal=None, revision=3))
        assert r.holds()
        director_open = ScriptedLease(
            ROBOT, DIRECTOR.instance, DIRECTOR_LEASE, open=True
        )
        await follow.publish_feedback(
            fleet_feedback(
                ROBOT,
                change=ChangeKind.LEASE_OPEN,
                robot=ROBOT,
                revision=3,
                leases=(director_open,),
            )
        )
        await eventually(lambda: not r.holds())
        assert r.driver.note(ROBOT_NOTE) == f"let go of {ROBOT}: the stack was reset"
