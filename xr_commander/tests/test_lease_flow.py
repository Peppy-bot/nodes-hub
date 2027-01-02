"""The lease and the write access follow the grip on the wire: the streams of
both hands and the posture button against the generated mocks of the daemon
target `fleet`, of the robot's `robot_stop`, of its postures, and of its arms
and grippers, whose write access the mocks give to one writer at a time as
their daemon does, on an injected clock.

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
from functools import partial
from itertools import groupby

import peppygen.clock
import peppylib
import pytest
from control_core_py.robot_leases import ChangeKind, LeaseEventKind
from control_core_py_testing.clock import ManualClock
from control_core_py_testing.fleet import ScriptedLease, lease_feedback
from peppygen.consumed_actions.fleet import changes, lease
from peppygen.consumed_actions.postures import move_to_home
from peppygen.consumed_services.fleet import check_move
from peppygen.consumed_services.robot_stop import stop
from peppygen.emitted_topics.left_arm import pose_setpoints as left_arm_setpoints
from peppygen.emitted_topics.left_gripper import (
    gripper_setpoints as left_gripper_setpoints,
)
from peppygen.emitted_topics.right_arm import pose_setpoints as right_arm_setpoints
from peppygen.emitted_topics.right_gripper import (
    gripper_setpoints as right_gripper_setpoints,
)
from peppylib import WriteAccess

from tests.helpers import (
    CALL_S,
    DIRECTOR,
    DIRECTOR_LEASE,
    ELSEWHERE,
    HALTED,
    HALTER,
    HELD_TICKS,
    HOME_REACHED,
    OTHER_DRIVER,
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
    daemon_answers_end_take_over,
    daemon_answers_take_over,
    daemon_answers_release,
    daemon_answers_take,
    driven_by_other,
    driver_on_the_wire,
    eventually,
    fleet_feedback,
    fleet_view,
    listed,
    pose_at,
    posture_done,
    received,
    reported,
    robots_of,
    running,
    settle,
    wire_stops,
)
from xr_commander import fleet, panel, postures, publish
from xr_commander.alerts import ActiveAlerts
from xr_commander.clutch import HandClutch
from xr_commander.devices import Hand, HandSample, primary_pressed
from xr_commander.fleet import LEASE_NAME, Lease, Timing
from xr_commander.grip_world import (
    ROBOT_NOTE,
    Engaged,
    Idle,
    Requesting,
    Slot,
    must_release,
    write_ended,
)
from xr_commander.motor_health import MotorHealthReports

# Where the hand drives the arm in the halt test: neither the arm's pose nor
# the pose it moves to later.
HAND_AWAY = pose_at((0.1, 0.0, 0.0))
# How far a driving hand moves along x at each tick (m).
STEP_M = 0.01

SETPOINTS = {
    (Hand.LEFT, Slot.ARM): left_arm_setpoints,
    (Hand.LEFT, Slot.GRIPPER): left_gripper_setpoints,
    (Hand.RIGHT, Slot.ARM): right_arm_setpoints,
    (Hand.RIGHT, Slot.GRIPPER): right_gripper_setpoints,
}
HAND_SLOTS = (Slot.ARM, Slot.GRIPPER)
# The slot of the headset for each arm and gripper of the robot, each a slot
# of its own on the robot's one backbone.
ROBOT_TARGETS = {
    f"{hand}_{slot}_targets": [f"{ROBOT}/{hand}_{slot}"] for hand, slot in SETPOINTS
}


class Rig(TickedRig):
    """The headset's hands on one robot of the fleet listing, with the
    daemon, the robot's robot_stop, its postures, its arms and its grippers
    played by the mocks. The driver is listed with the robot unless the rig
    `follows_fleet`: the goals of the fleet then give it its listing."""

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
        self.hands = {
            hand: panel.HandSource(
                handedness=hand,
                clutch=HandClutch(1.0),
                grip=partial(self.driver.grip_status, hand),
                measured=publish.MeasuredPoses(clock),
                arm_device=lambda arms=robots.arms(hand): arms.of(ROBOT),
                gripper_device=lambda grippers=robots.grippers(hand): grippers.of(
                    ROBOT
                ),
            )
            for hand in Hand
        }
        # Where the followers measure both arms, and the frame they report
        # them in; they report at every tick while they are `reporting`.
        self.arm_at = POSE
        self.arm_frame = ROBOT_FRAME
        self.reporting = True
        # How many ticks `drive_left` ran.
        self.left_ticks = 0
        self.daemon = h.mocks.deps.fleet
        self.stops = h.mocks.deps.robot_stop[0].robot_stop_stop
        self.postures = h.mocks.deps.postures[0].move_to_home
        self.wire = self.commands(Hand.RIGHT, Slot.ARM)

    def linked(self, hand: Hand, slot: Slot):
        """The mock of the arm or the gripper that `hand` drives."""
        (mock,) = getattr(self.h.mocks.deps, f"{hand}_{slot}")
        return mock

    def commands(self, hand: Hand, slot: Slot):
        """What the arm or the gripper that `hand` drives receives."""
        mock = self.linked(hand, slot)
        return mock.pose_setpoints if slot is Slot.ARM else mock.gripper_setpoints

    def writer_of(self, hand: Hand, slot: Slot) -> str | None:
        """The instance that has the write access of the arm or the gripper
        that `hand` drives, by the daemon of the robot."""
        writer = self.linked(hand, slot).device.writer()
        return writer.instance.instance_id if writer is not None else None

    def driven(self, hand: Hand) -> list[Slot]:
        """The slots of `hand` whose write access the headset has."""
        me = self.h.instance_id
        return [slot for slot in HAND_SLOTS if self.writer_of(hand, slot) == me]

    async def other_on(self, hand: Hand, slot: Slot, name=OTHER_DRIVER):
        """Another on-demand writer of the arm or the gripper that `hand`
        drives."""
        device = self.linked(hand, slot).device
        return await device.writer_as(name, WriteAccess.OnDemand)

    def row(self, hand: Hand) -> str:
        """What the panel says of `hand` now."""
        state = panel.snapshot(
            self.session,
            [self.hands[hand]],
            SETTINGS.stale_timeout_s,
            ActiveAlerts(bound_now=lambda: []),
            MotorHealthReports(),
            clock=self.clock,
        )
        (line,) = state.hands
        return line.state

    async def refused(self, why: str, hand=Hand.RIGHT) -> None:
        """Wait until the panel says that the squeeze of `hand` is refused
        for `why`."""
        await eventually(
            lambda: self.row(hand) == f"squeeze refused: {why}", message=why
        )

    def phase(self, hand=Hand.RIGHT):
        """The grip phase of `hand`."""
        return self.driver.world.grips.of(hand).phase

    def engaged(self, hand=Hand.RIGHT) -> bool:
        return isinstance(self.phase(hand), Engaged)

    def must_release(self) -> bool:
        """Whether the right hand must let go before a squeeze counts."""
        return bool(must_release(self.driver.world, Hand.RIGHT))

    def holds(self) -> bool:
        """Whether the headset holds the robot."""
        return self.driver.world.robot(ROBOT).hold is not None

    def grip_holds(self) -> bool:
        """Whether the right hand's grip is a reason of the robot's hold."""
        hold = self.driver.world.robot(ROBOT).hold
        return hold is not None and hold.has(Hand.RIGHT)

    def pose_stream(self, token, hand=Hand.RIGHT):
        return publish.stream_pose(
            self.h.node_runner,
            topic_module=SETPOINTS[hand, Slot.ARM],
            handedness=hand,
            driver=self.driver,
            clutch=self.hands[hand].clutch,
            session=self.session,
            measured=self.hands[hand].measured,
            robots=self.robots,
            settings=SETTINGS,
            token=token,
            clock=self.clock,
        )

    def gripper_stream(self, token, hand=Hand.RIGHT):
        return publish.stream_gripper(
            self.h.node_runner,
            topic_module=SETPOINTS[hand, Slot.GRIPPER],
            handedness=hand,
            driver=self.driver,
            clutch=self.hands[hand].clutch,
            session=self.session,
            robots=self.robots,
            settings=SETTINGS,
            token=token,
            clock=self.clock,
        )

    def left_pose_stream(self, token):
        return self.pose_stream(token, Hand.LEFT)

    def left_gripper_stream(self, token):
        return self.gripper_stream(token, Hand.LEFT)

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

    def hold(self, *, squeeze=False, a=False, hand=POSE, trigger=0.0, side=Hand.RIGHT):
        """The hand `side` at `hand`, its grip, its lower button and its
        trigger. The other hand stays as it is."""
        sample = HandSample(
            pose=hand, squeezing=squeeze, trigger=trigger, primary_button=a
        )
        self.session.hands = {**self.session.hands, side: sample}

    async def tick(self, count=1):
        """The followers report the arms' pose at every tick."""
        for _ in range(count):
            if self.reporting:
                for hand in self.hands.values():
                    pose = reported(self.arm_at, self.arm_frame)
                    hand.measured.set(hand.arm_device(), pose)
            await super().tick()

    async def drive_left(self, count: int) -> None:
        """`count` ticks of the left hand, which moves by `STEP_M` and turns
        its trigger at each: its arm and its gripper receive one setpoint per
        tick, each at the hand of that tick."""
        for _ in range(count):
            self.left_ticks += 1
            away_m = self.left_ticks * STEP_M
            trigger = 0.25 if self.left_ticks % 2 else 0.75
            self.hold(
                side=Hand.LEFT,
                squeeze=True,
                hand=pose_at((away_m, 0.0, 0.0)),
                trigger=trigger,
            )
            await self.tick()
            pose = await received(self.commands(Hand.LEFT, Slot.ARM))
            assert position_of(pose) == pytest.approx(away_m)
            opening = await received(self.commands(Hand.LEFT, Slot.GRIPPER))
            assert opening.opening == pytest.approx(1.0 - trigger)

    async def left_drives(self) -> None:
        """The left hand takes the robot and drives its arm and its gripper,
        whose setpoints are read up to this tick's."""
        await self.squeeze_and_take(Hand.LEFT)
        await received(self.commands(Hand.LEFT, Slot.ARM))
        self.hold(side=Hand.LEFT, squeeze=True, trigger=1.0)
        await self.tick()
        await received(self.commands(Hand.LEFT, Slot.ARM))
        # The gripper opens from the tick on that reads that the arm follows,
        # which is the first or the second one.
        while (await received(self.commands(Hand.LEFT, Slot.GRIPPER))).opening > 0.0:
            pass

    async def answer_take(self, refusal=None):
        await daemon_answers_take(self.daemon, ROBOT, refusal)

    async def answer_lease(self):
        """The daemon's yes to the lease of the robot, or to its take-over
        while another client has it open."""
        if self.driver.world.fleet.view.leases:
            number = self.driver.world.robot(ROBOT).take_overs
            await daemon_answers_take_over(self.daemon, ROBOT, number)
        else:
            await self.answer_take()

    async def answer_stop(self):
        await backbone_answers_stop(self.stops, ["right_arm"])

    async def answer_release(self):
        """The daemon's yes to the release of the lease, which comes once
        every write access went back."""
        request, responder = await self.daemon.release.next_request(CALL_S)
        assert request.robot == ROBOT
        assert self.driven(Hand.LEFT) == self.driven(Hand.RIGHT) == []
        await responder.respond()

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

    async def squeeze_and_take(self, side=Hand.RIGHT, hand=POSE):
        """A squeeze of `side` at `hand` that takes the robot: the lease,
        then the write access, then the stop, then the grip engages, and its
        next tick streams from the measured pose."""
        self.hold(side=side, squeeze=True, hand=hand)
        await self.tick()
        await self.answer_lease()
        await self.answer_stop()
        await eventually(partial(self.engaged, side))
        await self.tick()

    async def next_streamed(self):
        """One tick, then the next pose on the wire: for a hand that streams
        at every tick."""
        await self.tick()
        return await received(self.wire)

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
        robot_stop_targets=[ROBOT],
        postures_targets=[ROBOT],
        **ROBOT_TARGETS,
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


async def test_a_squeeze_takes_the_lease_then_the_arm_and_its_gripper_then_stops_then_streams():
    async with rig("pose_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        request, responder = await r.daemon.take.next_request(CALL_S)
        assert (request.robot, request.name) == (ROBOT, LEASE_NAME)
        await settle()
        assert r.driven(Hand.RIGHT) == []
        await responder.respond()
        # The stop is asked and not answered yet: the stream waits on it, so
        # the hand does not engage.
        request, responder = await r.stops.next_request(CALL_S)
        assert request.reason == LEASE_NAME
        assert r.driven(Hand.RIGHT) == [Slot.ARM, Slot.GRIPPER]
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


# The write access of an arm and its gripper

BOTH_HANDS = (
    "pose_stream",
    "gripper_stream",
    "left_pose_stream",
    "left_gripper_stream",
)
EACH_SLOT = pytest.mark.parametrize("slot", HAND_SLOTS)
LEASES = pytest.mark.parametrize(
    "lent", [False, True], ids=["its own lease", "an open lease"]
)


def lend(r: Rig) -> None:
    """The director has the robot, with its lease open to every client."""
    lease = Lease(DIRECTOR, DIRECTOR_LEASE, open=True)
    r.driver.fleet_changed(fleet_view([ROBOT], leases={ROBOT: lease}))


def assert_one_admission(r: Rig, lent: bool) -> None:
    """The headset asked once for the robot, stopped its moves once, and
    keeps it."""
    asked = r.daemon.take_over if lent else r.daemon.take
    given_back = r.daemon.end_take_over if lent else r.daemon.release
    assert len(asked.captured()) == 1
    assert len(r.stops.captured()) == 1
    assert given_back.captured() == []
    assert r.holds()


async def test_a_robot_that_another_commander_has_taken_over_is_left_as_it_is_until_it_lets_go():
    taken_over = (
        f"robot `{ROBOT}` is taken over by `waldo_commander_inst` on `core` under the"
        " name `driven by hand from Waldo`"
    )
    async with rig("pose_stream", "gripper_stream") as r:
        lend(r)
        r.hold(squeeze=True)
        await r.tick()
        await daemon_answers_take_over(r.daemon, ROBOT, 1, taken_over)
        await r.refused(taken_over)
        await r.tick(HELD_TICKS)
        assert len(r.daemon.take_over.captured()) == 1
        assert r.stops.captured() == []
        assert r.driven(Hand.RIGHT) == []
        # Once the other commander let go, a new squeeze drives from where the
        # arm is now.
        await r.release_grip()
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        assert position_of(await received(r.wire)) == pytest.approx(0.4)
        r.hold(squeeze=False)
        await r.ticks_until(lambda: not r.holds())
        await daemon_answers_end_take_over(r.daemon, ROBOT, 2)
        assert r.driven(Hand.RIGHT) == []
        assert r.daemon.take.captured() == r.daemon.release.captured() == []


@EACH_SLOT
async def test_what_another_node_drives_refuses_the_squeeze_by_its_name_and_frees_the_other(
    slot,
):
    (other_slot,) = set(HAND_SLOTS) - {slot}
    async with rig("pose_stream", "gripper_stream") as r:
        other = await r.other_on(Hand.RIGHT, slot)
        others_grant = await other.acquire()
        r.hold(squeeze=True)
        await r.tick()
        await r.answer_take()
        await r.refused(driven_by_other(slot))
        await r.answer_release()
        # The held grip asks nothing again until it is released.
        await r.tick(HELD_TICKS)
        assert len(r.daemon.take.captured()) == 1
        assert r.stops.captured() == []
        assert r.writer_of(Hand.RIGHT, slot) == OTHER_DRIVER
        third = await r.other_on(Hand.RIGHT, other_slot, "third_inst")
        async with await third.acquire():
            assert r.writer_of(Hand.RIGHT, other_slot) == "third_inst"
        # Once the other node lets go, a new squeeze drives both, from the
        # arm's pose: nothing was streamed before.
        await others_grant.release()
        await r.release_grip()
        r.arm_at = ELSEWHERE
        await r.squeeze_and_take()
        assert position_of(await received(r.wire)) == pytest.approx(0.4)


async def test_the_headset_and_another_controller_drive_an_arm_and_its_gripper_in_turn():
    async with rig("pose_stream", "gripper_stream") as r:
        others = [await r.other_on(Hand.RIGHT, slot) for slot in HAND_SLOTS]
        for _ in range(3):
            await r.squeeze_and_take()
            for other in others:
                with pytest.raises(peppylib.WriteAccessHeld) as held:
                    await other.acquire()
                assert held.value.holder.instance.instance_id == r.h.instance_id
            await r.release_grip()
            await r.answer_release()
            grants = [await other.acquire() for other in others]
            r.hold(squeeze=True)
            await r.tick()
            await r.answer_take()
            # The first of the two refusals to come is the one shown.
            refusals = {
                f"squeeze refused: {driven_by_other(slot)}" for slot in HAND_SLOTS
            }
            await eventually(lambda: r.row(Hand.RIGHT) in refusals)
            await r.answer_release()
            for grant in grants:
                await grant.release()
            await r.release_grip()


@LEASES
async def test_a_refused_right_arm_leaves_the_left_hand_driving_with_no_gap(lent):
    async with rig(*BOTH_HANDS) as r:
        if lent:
            lend(r)
        others_grant = await (await r.other_on(Hand.RIGHT, Slot.ARM)).acquire()
        await r.left_drives()
        await r.drive_left(HELD_TICKS)
        r.hold(squeeze=True)
        # The left hand drives while the right one asks, at its refusal and
        # after it.
        await r.drive_left(HELD_TICKS)
        await r.refused(driven_by_other(Slot.ARM))
        await r.drive_left(HELD_TICKS)
        await eventually(lambda: r.writer_of(Hand.RIGHT, Slot.GRIPPER) is None)
        await r.drive_left(HELD_TICKS)
        assert r.driven(Hand.LEFT) == [Slot.ARM, Slot.GRIPPER]
        assert r.driver.note(Hand.LEFT) == ""
        assert others_grant.is_active()
        assert_one_admission(r, lent)


async def join_right(r: Rig) -> None:
    """The right hand joins the robot that the left one drives."""
    r.hold(squeeze=True)
    await r.drive_left(1)
    await eventually(r.engaged)
    await r.drive_left(HELD_TICKS)


@LEASES
@EACH_SLOT
async def test_an_operator_who_frees_an_arm_or_a_gripper_ends_the_drive_of_its_hand_alone(
    slot, lent
):
    async with rig(*BOTH_HANDS) as r:
        if lent:
            lend(r)
        await r.left_drives()
        await join_right(r)
        await r.linked(Hand.RIGHT, slot).device.free()
        await r.drive_left(HELD_TICKS)
        why = f"let go: {write_ended(slot)}"
        await eventually(lambda: r.row(Hand.RIGHT) == why, message=why)
        assert not r.engaged()
        # The right hand drives neither of its two until a new squeeze, once
        # its release burst ended.
        await r.drive_left(int(publish.RELEASE_HOLD_S / TICK_S) + HELD_TICKS)
        assert isinstance(r.phase(), Idle)
        await eventually(lambda: r.driven(Hand.RIGHT) == [])
        assert r.driven(Hand.LEFT) == [Slot.ARM, Slot.GRIPPER]
        assert_one_admission(r, lent)
        r.hold()
        await r.drive_left(1)
        await join_right(r)
        assert r.driven(Hand.RIGHT) == [Slot.ARM, Slot.GRIPPER]


async def test_a_robot_whose_backbone_stops_ends_the_drive():
    async with rig("pose_stream", "gripper_stream") as r:
        await r.squeeze_and_take()
        r.linked(Hand.RIGHT, Slot.ARM).device.stop()
        await eventually(lambda: r.row(Hand.RIGHT).startswith("let go: "))
        await r.ticks_until(lambda: isinstance(r.phase(), Idle))
        await daemon_answers_release(r.daemon, ROBOT)
        assert not r.holds()


async def test_an_arm_that_another_client_moved_stays_there_at_the_next_squeeze():
    """The hand stays where it let go, away from where it began."""
    async with rig("pose_stream") as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, hand=HAND_AWAY)
        await r.streamed_until(0.1)
        r.hold(hand=HAND_AWAY)
        await r.ticks_until(lambda: isinstance(r.phase(), Idle))
        await r.answer_release()
        # Another client moves the arm.
        async with await (await r.other_on(Hand.RIGHT, Slot.ARM)).acquire():
            r.arm_at = ELSEWHERE
            await r.tick(HELD_TICKS)
        await r.squeeze_and_take(hand=HAND_AWAY)
        (target, _), (burst, _), (stays, _) = runs(
            [*await r.streamed_until(0.4), 0.4]
            + [position_of(await r.next_streamed()) for _ in range(HELD_TICKS)]
        )
        assert (target, burst, stays) == (0.1, 0.0, 0.4)


async def test_the_hand_starts_from_the_pose_measured_after_the_stop():
    """The arm moves on until the stop: the hand starts where it came to
    rest, and not where it was at the squeeze."""
    async with rig("pose_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        await r.answer_take()
        r.arm_at = ELSEWHERE
        await r.answer_stop()
        await eventually(r.engaged)
        assert position_of(await r.next_streamed()) == pytest.approx(0.4)


async def test_a_hand_with_no_fresh_pose_after_the_stop_sends_nothing_until_one_comes():
    async with rig("pose_stream", "gripper_stream") as r:
        r.hold(squeeze=True)
        await r.tick()
        # The arm goes silent while the headset takes the robot.
        r.reporting = False
        past_the_window = int(SETTINGS.stale_timeout_s / TICK_S) + 1
        await r.tick(past_the_window)
        await r.answer_take()
        await r.answer_stop()
        await eventually(r.engaged)
        r.hold(squeeze=True, trigger=1.0)
        await r.tick(HELD_TICKS)
        # The arm reports again, elsewhere, and the trigger is let go: the
        # first setpoints are of now.
        r.reporting = True
        r.arm_at = ELSEWHERE
        r.hold(squeeze=True, trigger=0.0)
        assert position_of(await r.next_streamed()) == pytest.approx(0.4)
        await r.tick()
        gripper = await received(r.commands(Hand.RIGHT, Slot.GRIPPER))
        assert gripper.opening == 1.0


async def test_a_headset_that_disconnects_gives_back_everything_it_drove():
    async with rig(*BOTH_HANDS) as r:
        await r.left_drives()
        await join_right(r)
        r.session.age_s = SETTINGS.stale_timeout_s + 1.0
        await r.ticks_until(
            lambda: isinstance(r.phase(Hand.LEFT), Idle) and isinstance(r.phase(), Idle)
        )
        await r.answer_release()
        assert not r.holds()
