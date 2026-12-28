"""The thumbsticks drive the base on the wire: the base stream against the
generated mocks of the daemon target `fleet`, of the robot's `robot_stop`,
and of the base behind `drive_link`, whose write access the mock gives to one
writer at a time as the daemon of a base does, with the controllers simulated
as the page sends them, on an injected clock.

The stream ticks on a manual clock and the instance's clock is the harness's
simulated domain, so nothing depends on the host's speed. The clock moves
only once the stream waits on it, so one tick is one step of the stream, and
a driving stream sends one setpoint per tick, which each test reads in turn.
Where a test proves that nothing was streamed, it streams a distinct setpoint
next: the stream sends in order on one wire, so the first setpoint read
being that one proves that nothing went out before it.
"""

import asyncio
import contextlib
from functools import partial

import peppygen.clock
import peppylib
import pytest
from control_core_py_testing.clock import ManualClock
from peppygen.consumed_services.robot_stop import stop
from peppygen.consumed_actions.postures import move_to_home
from peppygen.consumed_topics.base import drive_states
from peppygen.emitted_topics.base import drive_setpoints
from peppygen.write_access import base as base_write_access
from peppylib import WriteAccess
from peppylib.encoding import convert_time, convert_time_from_capnp

from tests.helpers import (
    CALL_S,
    DIFFERENTIAL,
    HALTED,
    HALTER,
    HELD_TICKS,
    OTHER_DRIVER,
    HOLONOMIC,
    HOME_REACHED,
    ROBOT,
    SETTINGS,
    START_NS,
    TICK_S,
    WIRE_TICKS,
    WIRE_TIMING,
    FakeStops,
    NoWireBases,
    OnCue,
    Peer,
    ScriptedHeadset,
    StopsOnCue,
    TickedRig,
    backbone_answers_stop,
    boot_clocked,
    controller,
    daemon_answers_check_move,
    daemon_answers_release,
    daemon_answers_take,
    driver_on_the_wire,
    eventually,
    fleet_view,
    limits_given,
    listed,
    posture_done,
    robots_of,
    running,
    scripted_driver,
    setpoint_sent,
    settle,
    states,
    stick_axes,
    wire_stops,
)
from xr_commander import base, panel, postures, publish
from xr_commander.alerts import ActiveAlerts
from xr_commander.base import (
    AxisLimits,
    BaseLimits,
    BaseReport,
    BaseReports,
    FollowState,
    Twist,
    twist_of,
)
from xr_commander.bus import FLASH_S, Answered, Failed, Unanswered
from xr_commander.devices import Thumbstick, parse_hands, primary_pressed
from xr_commander.drive import Goals
from xr_commander.fleet import LEASE_NAME, Timing
from xr_commander.grip_world import (
    BASE,
    ROBOT_NOTE,
    WRITE_ENDED,
    Engaged,
    NotReady,
    Phase,
    Ready,
    Requesting,
    robot_of_phase,
)
from xr_commander.motor_health import MotorHealthReports
from xr_commander.robots import PairedRobots

# When the base's odometry started, on the wall clock of its machine (s).
ODOMETRY_START_S = 500.0
# drive_link's half second in the ns the harness's domain ticks in, and one
# ns in seconds.
HALF_SECOND_NS = 500_000_000
NS = 1e-9
# A full deflection, and half a deflection past joy's 0.05 rest band:
# 0.05 + 0.5 * 0.95.
FULL = 1.0
HALF = 0.525


async def instance_clock_at(h, time_ns: int) -> None:
    """Move the harness's simulated domain to `time_ns` and wait until the
    node's clock reads it."""
    await h.clock.tick(time_ns)

    def reads() -> bool:
        try:
            return peppygen.clock.now_ns() == time_ns
        except RuntimeError:
            return False

    await eventually(reads, message=f"the instance's clock at {time_ns}")


def setpoint_of(message) -> tuple[float, float, float]:
    """A setpoint's x, y and turn."""
    return (
        message.linear_velocity[0],
        message.linear_velocity[1],
        message.angular_velocity[2],
    )


class Rig(TickedRig):
    """The headset's base stream toward the bases of the fleet listing, with
    the daemon, each robot's robot_stop and each base played by the mocks,
    and the bases' reports timed on `instance`, the node's
    clock."""

    def __init__(
        self,
        h,
        instance: peppygen.clock.PeppyClock,
        clock: ManualClock,
        robots: list[str],
        goals: Goals | None = None,
    ) -> None:
        super().__init__(clock)
        self.h = h
        self.robots = robots_of(h)
        self.reports = BaseReports(instance.monotonic)
        self.noted = base.NotedStops(wire_stops(h, self.robots), self.reports)
        self.driver = listed(driver_on_the_wire(h, self.noted, clock, goals), *robots)
        self.session = ScriptedHeadset(clock)
        self.daemon = h.mocks.deps.fleet
        # The harness starts the mocks of each slot in the order it is given.
        self.bases = dict(zip(robots, h.mocks.deps.base, strict=True))
        self.stops = dict(zip(robots, h.mocks.deps.robot_stop, strict=True))
        # How far off the instance's clock the test stamps each report (s),
        # and the limits the reports give.
        self.stamp_offset_s = 0.0
        self.limits = DIFFERENTIAL

    def base_stream(self, token):
        return base.stream_base(
            self.h.node_runner,
            topic_module=drive_setpoints,
            driver=self.driver,
            stops=self.noted,
            reports=self.reports,
            session=self.session,
            robots=self.robots,
            settings=SETTINGS,
            token=token,
            clock=self.clock,
        )

    def drain(self, token):
        return publish.drain(
            self.h.node_runner,
            drive_states,
            "base drive_states",
            self.reports.record,
            token,
        )

    async def received(self, robot=ROBOT):
        """The next setpoint `robot`'s base receives, sent in the turn of the
        headset's newest write access."""
        next_command = self.bases[robot].drive_setpoints.next()
        turn, message = await asyncio.wait_for(next_command, CALL_S)
        assert turn == self.driver.world.base_write().grant.turn
        return message

    def hold(self, *, squeeze=False, forward=0.0, sideways=0.0, turn=0.0, a=False):
        """The controllers as the page sends them: the left grip, the left
        thumbstick deflected `forward` and `sideways` (leftward), the right
        thumbstick deflected `turn` (leftward), and the right A button."""
        self.session.hands = parse_hands(
            [
                controller(
                    "left", squeezing=squeeze, axes=stick_axes(forward, sideways)
                ),
                controller("right", primary=a, axes=stick_axes(left=turn)),
            ]
        )

    async def send_report(
        self, follow_state="following", *, robot=ROBOT, mode="standing", limits=None,
        motion_epoch=1,
    ):
        """`robot`'s base sends one drive_states, stamped `stamp_offset_s` off
        the instance's clock, giving `limits`, else the rig's."""
        given = self.limits if limits is None else limits
        stamp_s = peppygen.clock.now() + self.stamp_offset_s
        await self.bases[robot].drive_states.publish(
            drive_states.Message(
                timestamp=stamp_s,
                odometry_start_timestamp=ODOMETRY_START_S,
                frame="odom",
                child_frame="base_footprint",
                pose=drive_states.MessagePose(
                    position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0, 1.0]
                ),
                twist=drive_states.MessageTwist(
                    linear_velocity=[0.0, 0.0, 0.0], angular_velocity=[0.0, 0.0, 0.0]
                ),
                mode=mode,
                parts_within_footprint=True,
                linear_limits=given.linear_limits,
                angular_limits=given.angular_limits,
                follow_state=follow_state,
                motion_epoch=motion_epoch,
            )
        )

    async def report(
        self, follow_state="following", *, robot=ROBOT, mode="standing", limits=None,
        motion_epoch=1,
    ):
        """`robot`'s base reports once; wait until the headset keeps the
        report."""
        peer = self.peer(robot)
        before = self.reports.newest(peer)
        await self.send_report(
            follow_state, robot=robot, mode=mode, limits=limits, motion_epoch=motion_epoch
        )
        await eventually(
            lambda: self.reports.newest(peer) is not before,
            message=f"a report of {robot}",
        )

    def peer(self, robot=ROBOT):
        return next(
            base
            for base in drive_states.bound_producers(self.h.node_runner)
            if base.instance_id == robot
        )

    def phase(self) -> Phase:
        """The base grip's phase now."""
        return self.driver.world.grips.base.phase

    def follows(self, robot=ROBOT) -> bool:
        """Whether the engaged base of `robot` follows now, as its stream
        reads it."""
        return isinstance(self.phase(), Engaged) and base.follows_now(
            self.reports.newest(self.peer(robot)),
            stops_in_flight=self.noted.in_flight(robot),
            stop_ended_s=self.noted.ended_at(robot),
        )

    async def until_engaged(self) -> None:
        """Wait until the answer of the base's acquisition engages it."""
        await eventually(
            lambda: isinstance(self.phase(), Engaged), message="the base engaged"
        )

    async def answer_take(self, refusal=None, robot=ROBOT):
        await daemon_answers_take(self.daemon, robot, refusal)

    def writes_to(self, robot=ROBOT) -> bool:
        """Whether the headset has the write access of `robot`'s base, by the
        daemon of the base."""
        writer = self.bases[robot].device.writer()
        return writer is not None and writer.instance.instance_id == self.h.instance_id

    async def answer_stop(self, robot=ROBOT):
        await backbone_answers_stop(self.stops[robot].robot_stop_stop, ["base"])

    async def answer_release(self, robot=ROBOT):
        """The daemon's yes to the release of `robot`'s lease, which comes
        once the write access of its base went back."""
        request, responder = await self.daemon.release.next_request(CALL_S)
        assert request.robot == robot
        assert not self.writes_to(robot)
        await responder.respond()

    async def refused(self, why: str) -> None:
        """Wait until the base's row says that the squeeze is refused for
        `why`."""
        await eventually(
            lambda: self.row() == f"squeeze refused: {why}", message=why
        )

    async def clock_by(self, span_ns: int) -> None:
        """Move the instance's clock on by `span_ns`."""
        await instance_clock_at(self.h, peppygen.clock.now_ns() + span_ns)

    async def squeeze_and_take(self, robot=ROBOT):
        """A squeeze with the sticks at rest that takes `robot` and engages
        the base: the take, the stop, a report of the stop's hold, and a
        report of following more than 0.5 s after the stop's answer."""
        self.hold(squeeze=True)
        await self.report(robot=robot)
        await self.tick()
        await self.answer_take(robot=robot)
        await self.answer_stop(robot)
        await self.until_engaged()
        await self.report("robot_stop", robot=robot)
        await self.clock_by(HALF_SECOND_NS + 1)
        await self.report(robot=robot)
        await self.ticks_until(lambda: self.follows(robot))

    async def burst(self, robot=ROBOT) -> list[tuple[float, float, float]]:
        """Each setpoint of the release burst toward `robot`, one per tick,
        until the first tick after which the base grip's phase is off
        `robot`."""
        streamed = []
        for _ in range(WIRE_TICKS):
            await self.tick()
            if robot_of_phase(self.phase()) != robot:
                return streamed
            streamed.append(setpoint_of(await self.received(robot)))
        raise AssertionError("the burst never ended")

    async def next_setpoint(self, robot=ROBOT):
        """One tick, then the next setpoint on `robot`'s wire: for a stream
        that sends at every tick."""
        await self.tick()
        return await self.received(robot)

    def row(self) -> str:
        """What the panel's base row says now."""
        source = panel.BaseSource(
            grip=partial(self.driver.grip_status, BASE),
            reports=self.reports,
            stops=self.noted,
            chosen=lambda: self.robots.bases().pin_of(self.robots.chosen()),
        )
        state = panel.snapshot(
            self.session,
            [],
            SETTINGS.stale_timeout_s,
            ActiveAlerts(bound_now=lambda: []),
            MotorHealthReports(),
            base=source,
            clock=self.clock,
        )
        return state.base.state


@contextlib.asynccontextmanager
async def rig(*robots: str):
    """The rig on `robots`, each a base outside any copy with its own
    robot_stop, with the drive_states drain and the base stream running."""
    robots = list(robots or (ROBOT,))
    async with boot_clocked(
        clock="consumer",
        robot_stop_instance_ids=robots,
        base_instance_ids=robots,
    ) as h:
        await instance_clock_at(h, START_NS)
        the_rig = Rig(
            h, await peppygen.clock.init(h.node_runner), ManualClock(), robots
        )
        async with running(the_rig.drain), running(the_rig.base_stream) as tasks:
            the_rig.loops = tasks
            for linked in the_rig.bases.values():
                assert await linked.drive_states.wait_for_subscriber(CALL_S)
            yield the_rig


async def test_a_stop_before_the_instance_clock_ticks_takes_holds_and_releases():
    """A posture press before the instance's clock gives its first reading
    takes the robot, stops it, holds it for the move and releases its lease,
    as it does with no base slot. A base take once the clock runs follows
    by the take rule."""
    async with boot_clocked(
        clock="consumer",
        robot_stop_instance_ids=[ROBOT],
        postures_instance_ids=[ROBOT],
        base_instance_ids=[ROBOT],
    ) as h:
        instance_clock = await peppygen.clock.init(h.node_runner)
        goals = postures.PostureGoals(
            h.node_runner,
            {"home": move_to_home},
            SETTINGS.posture_move_duration_s,
            instance_clock,
        )
        r = Rig(h, instance_clock, ManualClock(), [ROBOT], goals)

        def posture_button(token):
            return postures.run_posture_button(
                action_module=move_to_home,
                pressed=primary_pressed,
                session=r.session,
                robots=r.robots,
                driver=r.driver,
                settings=SETTINGS,
                token=token,
                clock=r.clock,
            )

        async with running(r.drain), running(r.base_stream, posture_button) as tasks:
            r.loops = tasks
            with pytest.raises(RuntimeError):
                peppygen.clock.now_ns()
            r.hold()
            await r.tick()
            r.hold(a=True)
            await r.tick()
            await r.answer_take()
            await r.answer_stop()
            await daemon_answers_check_move(r.daemon, ROBOT)
            pending = await h.mocks.deps.postures[0].move_to_home.next_goal(CALL_S)
            goal = await pending.accept()
            assert r.driver.world.robot(ROBOT).hold is not None
            await goal.complete(posture_done(move_to_home))
            await r.answer_release()
            await eventually(
                lambda: r.driver.posture_line() == HOME_REACHED
            )
            assert r.driver.world.robot(ROBOT).hold is None
            # The clock runs: a base take waits for the stop's hold, then
            # drives.
            await instance_clock_at(h, START_NS)
            assert await r.bases[ROBOT].drive_states.wait_for_subscriber(CALL_S)
            r.hold(a=False)
            await r.squeeze_and_take()
            r.hold(squeeze=True, forward=HALF)
            assert setpoint_of(await r.next_setpoint()) == pytest.approx(
                (0.4, 0.0, 0.0)
            )


# The limits and the sticks, without a wire.


def limits_of(given=DIFFERENTIAL) -> BaseLimits:
    return BaseLimits.parse(given)


def test_each_direction_of_an_axis_scales_by_its_own_limit():
    axis = AxisLimits(-0.4, 0.8)
    assert axis.scaled(1.0) == 0.8
    assert axis.scaled(0.5) == pytest.approx(0.4)
    assert axis.scaled(-1.0) == -0.4
    assert axis.scaled(-0.5) == pytest.approx(-0.2)
    assert axis.scaled(0.0) == 0.0


def test_the_left_stick_gives_x_and_y_and_the_right_stick_gives_the_turn():
    left = Thumbstick(forward=0.5, left=-0.5)
    right = Thumbstick(forward=1.0, left=0.5)
    assert twist_of(left, right, limits_of(HOLONOMIC)) == Twist(
        x=pytest.approx(0.4), y=pytest.approx(-0.15), turn=pytest.approx(0.5)
    )
    # A differential base takes 0 along y, and the right stick's forward
    # deflection drives nothing.
    assert twist_of(Thumbstick(left=1.0), right, limits_of()) == Twist(
        turn=pytest.approx(0.5)
    )
    assert twist_of(Thumbstick(left=-1.0), Thumbstick(forward=1.0), limits_of()).is_zero


# Limits outside base_state's, and how a dropped drive_states names each.
OUTSIDE_THE_CONTRACT = [
    (limits_given(x=(0.2, 0.8)), "min_velocity along x 0.2 is not 0 or below"),
    (limits_given(x=(-0.8, -0.2)), "max_velocity along x -0.2 is not 0 or above"),
    (limits_given(y=(0.0, -0.1)), "max_velocity along y -0.1 is not 0 or above"),
    (limits_given(turn=(float("-inf"), 1.0)), "min_rate -inf is not 0 or below"),
    (limits_given(turn=(-1.0, float("nan"))), "max_rate nan is not 0 or above"),
]


@pytest.mark.parametrize(("limits", "message"), OUTSIDE_THE_CONTRACT)
def test_limits_that_base_state_does_not_allow_are_refused_by_name(limits, message):
    with pytest.raises(ValueError) as refused:
        BaseLimits.parse(limits)
    assert str(refused.value) == message


def test_a_base_reports_by_arrival_on_the_instances_clock_and_its_newest_goes_stale():
    now = {"s": 7.0}
    reports = BaseReports(lambda: now["s"])
    assert reports.newest("peer") is None
    assert reports.newest(None) is None
    reports.record("peer", states("robot_stop"))
    now["s"] += 0.25
    reports.record("peer", states("robot_stop", HOLONOMIC))
    newest = reports.newest("peer")
    assert newest.follow_state is FollowState.ROBOT_STOP
    assert (newest.arrived_s, newest.limits) == (7.25, limits_of(HOLONOMIC))
    now["s"] += base.REPORT_SILENCE_S
    assert reports.newest("peer") is newest
    now["s"] += NS
    assert reports.newest("peer") is None


@pytest.mark.parametrize(
    "dropped",
    [states("resting"), states(limits=OUTSIDE_THE_CONTRACT[0][0])],
)
def test_a_drive_states_that_drive_link_does_not_allow_is_dropped_and_named(dropped):
    reports = BaseReports(lambda: 0.0)
    reports.record("peer", states())
    kept = reports.newest("peer")
    with pytest.raises(ValueError) as refused:
        reports.record("peer", dropped)
    assert reports.newest("peer") is kept
    assert reports.dropped("peer") == str(refused.value)
    reports.record("peer", states())
    assert reports.dropped("peer") is None


async def test_a_stop_is_noted_in_flight_and_at_its_answer_or_its_refusal():
    now = {"s": 0.0}
    reports = BaseReports(lambda: now["s"])
    stops = StopsOnCue()
    noted = base.NotedStops(stops, reports)
    first = asyncio.create_task(noted.stop("alpha"))
    second = asyncio.create_task(noted.stop("alpha"))
    await settle()
    assert noted.in_flight("alpha") == 2
    assert noted.in_flight("bravo") == 0
    assert noted.ended_at("alpha") is None
    now["s"] = 0.3
    stops.answer(0)
    stops.answer(1)
    assert await first is None
    assert await second is None
    assert noted.in_flight("alpha") == 0
    assert noted.ended_at("alpha") == 0.3
    # A refused stop counts too: the backbone runs a stop it took.
    now["s"] = 0.7
    refused = asyncio.create_task(noted.stop("alpha"))
    await settle()
    assert noted.in_flight("alpha") == 1
    stops.answer(2, "alpha did not answer")
    assert await refused == "alpha did not answer"
    assert noted.in_flight("alpha") == 0
    assert noted.ended_at("alpha") == 0.7
    assert noted.ended_at("bravo") is None


async def test_a_stop_cut_short_is_noted_at_its_end():
    now = {"s": 0.0}
    reports = BaseReports(lambda: now["s"])
    noted = base.NotedStops(StopsOnCue(), reports)
    stopping = asyncio.create_task(noted.stop("alpha"))
    await settle()
    now["s"] = 0.4
    stopping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopping
    assert noted.in_flight("alpha") == 0
    assert noted.ended_at("alpha") == 0.4


def test_a_following_more_than_half_a_second_after_the_answer_follows():
    reported = BaseReport(FollowState.FOLLOWING, "standing", limits_of(), 0.0, 1, 0.0)
    assert not reported.follows_after(-base.STOP_HOLD_S)
    assert reported.follows_after(-base.STOP_HOLD_S - NS)
    held = BaseReport(FollowState.ROBOT_STOP, "standing", limits_of(), 0.0, 1, 0.0)
    assert not held.follows_after(-base.STOP_HOLD_S - NS)


def test_a_follow_state_outside_drive_link_is_named():
    with pytest.raises(ValueError) as refused:
        BaseReports(lambda: 0.0).record("peer", states("resting"))
    assert str(refused.value) == "follow_state 'resting' is none of drive_link's"


def test_the_limits_the_follower_owns_are_not_judged():
    # Only each axis's most negative and most positive velocity is read.
    owned = limits_given()
    owned.linear_limits.max_acceleration = [-1.0, float("nan")]
    owned.angular_limits.deadband = -1.0
    reports = BaseReports(lambda: 0.0)
    reports.record("peer", states(limits=owned))
    assert reports.newest("peer").limits == limits_of()
    assert reports.dropped("peer") is None


# When the robot's stop of `test_follows_now_...` ends, on the instance's
# monotonic reading (s).
STOP_ENDED_S = 1.0


def follow_case(
    case_id: str,
    follows: bool,
    *,
    state: FollowState | None = FollowState.FOLLOWING,
    after_s: float = base.STOP_HOLD_S + NS,
    refused: bool = False,
    in_flight: int = 0,
):
    """A case of `test_follows_now_...`: a report of `state`, None for none,
    arriving `after_s` after the robot's stop ended, answered or refused,
    with `in_flight` more stops of the robot sent and not answered."""
    return pytest.param(state, after_s, refused, in_flight, follows, id=case_id)


@pytest.mark.parametrize(
    ("state", "after_s", "refused", "in_flight", "follows"),
    [
        follow_case("following", True),
        *(
            follow_case(state.value, False, state=state)
            for state in FollowState
            if state is not FollowState.FOLLOWING
        ),
        follow_case("no report", False, state=None),
        follow_case("in flight", False, in_flight=1),
        follow_case("0.25 s", False, after_s=base.STOP_HOLD_S / 2),
        follow_case("exactly 0.5 s", False, after_s=base.STOP_HOLD_S),
        follow_case("refused", False, after_s=base.STOP_HOLD_S, refused=True),
        follow_case("refused, then 0.5 s and 1 ns", True, refused=True),
    ],
)
async def test_follows_now_by_its_report_its_stops_and_half_a_second(
    state, after_s, refused, in_flight, follows
):
    now = {"s": 0.0}
    reports = BaseReports(lambda: now["s"])
    stops = StopsOnCue()
    noted = base.NotedStops(stops, reports)
    stopping = asyncio.create_task(noted.stop(ROBOT))
    await settle()
    now["s"] = STOP_ENDED_S
    stops.answer(0, f"{ROBOT} did not answer" if refused else None)
    await stopping
    pending = [asyncio.create_task(noted.stop(ROBOT)) for _ in range(in_flight)]
    await settle()
    report = (
        None
        if state is None
        else BaseReport(state, "standing", limits_of(), STOP_ENDED_S + after_s, 1, 0.0)
    )
    following = base.follows_now(
        report,
        stops_in_flight=noted.in_flight(ROBOT),
        stop_ended_s=noted.ended_at(ROBOT),
    )
    assert following is follows
    for index, task in enumerate(pending, start=1):
        stops.answer(index)
        await task


def test_base_ready_needs_a_pin_and_a_report():
    following = BaseReport(FollowState.FOLLOWING, "standing", limits_of(), 0.0, 1, 0.0)
    held = BaseReport(FollowState.ROBOT_STOP, "standing", limits_of(), 0.0, 1, 0.0)
    assert base.base_ready(None, following) == NotReady("no base linked")
    assert base.base_ready("peer", None) == NotReady("the base does not report")
    assert base.base_ready("peer", following) == Ready()
    # A hold the report gives asks for no other readiness: the take stops the
    # robot, and the base streams once it follows.
    assert base.base_ready("peer", held) == Ready()


ALPHA_BASE = Peer("alpha base")
BRAVO_BASE = Peer("bravo base")


class TickRig:
    """`base_tick` with no wire: a scripted daemon and backbones, the
    bases of alpha and bravo on a slot whose setpoints are their fields, the
    instance's clock the test sets, and a manual clock for the ticks."""

    def __init__(self) -> None:
        self.log: list = []
        self.clock = ManualClock()
        self.now = {"s": 0.0}
        self.reports = BaseReports(lambda: self.now["s"])
        self.noted = base.NotedStops(FakeStops(self.log), self.reports)
        self.driver = scripted_driver(
            "alpha", "bravo", clock=self.clock, log=self.log, stops=self.noted
        )
        slot = NoWireBases(("alpha", ALPHA_BASE), ("bravo", BRAVO_BASE))
        self.robots = PairedRobots(None, arms={}, grippers={}, base=slot)
        self.session = ScriptedHeadset(self.clock)
        self._tick = base.base_tick(
            topic_module=slot,
            driver=self.driver,
            stops=self.noted,
            reports=self.reports,
            session=self.session,
            robots=self.robots,
            settings=SETTINGS,
            clock=self.clock,
        )

    def hold(self, *, squeeze=False, forward=0.0):
        """The left grip and the left thumbstick deflected `forward`; the
        right hand tracked, its grip released."""
        self.session.hands = parse_hands(
            [
                controller("left", squeezing=squeeze, axes=stick_axes(forward)),
                controller("right"),
            ]
        )

    def report(self, follow_state="following", linked=ALPHA_BASE):
        self.reports.record(linked, states(follow_state))

    async def tick(self):
        """One tick of the base stream, as `setpoint_sent` gives its send,
        then the clock moves on by a tick period."""
        sent = setpoint_sent(self._tick())
        await self.clock.advance(TICK_S)
        return sent

    async def engage(self) -> None:
        """A squeeze takes alpha and engages the base, and alpha's base then
        reports following more than 0.5 s after the stop."""
        self.hold(squeeze=True)
        self.report()
        assert await self.tick() is None
        await settle()
        assert isinstance(self.driver.world.grips.base.phase, Engaged)
        assert self.log == [
            ("take", "alpha"),
            ("acquire", "alpha base"),
            ("stop", "alpha"),
        ]
        self.now["s"] += base.STOP_HOLD_S + NS
        self.report()


def drive_half(r: TickRig) -> None:
    r.hold(squeeze=True, forward=HALF)


def rest(r: TickRig) -> None:
    r.hold(squeeze=True)


def release(r: TickRig) -> None:
    r.hold(forward=HALF)


def go_stale(r: TickRig) -> None:
    r.session.age_s = SETTINGS.stale_timeout_s + 1.0


def choose_bravo(r: TickRig) -> None:
    assert r.robots.choose("bravo")


def keep(r: TickRig) -> None:
    """Nothing changes."""


def held_by(follow_state: str):
    """A change that has alpha's base report `follow_state`, the stick held
    at half a deflection forward."""

    def change(r: TickRig) -> None:
        r.report(follow_state)
        drive_half(r)

    return change


# Half a deflection forward on the differential base, and the burst's zero,
# each sent to alpha's base.
DRIVEN = (ALPHA_BASE, pytest.approx((0.4, 0.0, 0.0)))
ZERO = (ALPHA_BASE, (0.0, 0.0, 0.0))
HOLDS = ("base_mode", "base_silence", "robot_stop", "follower_goal")


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([(drive_half, DRIVEN)], id="twist"),
        pytest.param([(rest, None)], id="zero twist"),
        *(pytest.param([(held_by(state), None)], id=state) for state in HOLDS),
        pytest.param([(release, None)], id="released"),
        pytest.param([(drive_half, DRIVEN), (rest, ZERO)], id="sticks rest"),
        pytest.param(
            [(drive_half, DRIVEN), (release, ZERO)], id="released after a drive"
        ),
        pytest.param([(drive_half, DRIVEN), (go_stale, ZERO)], id="stale frames"),
        pytest.param(
            [(drive_half, DRIVEN), (choose_bravo, ZERO)], id="another robot chosen"
        ),
        pytest.param(
            [(drive_half, DRIVEN), (held_by("robot_stop"), ZERO), (keep, ZERO)],
            id="a burst through a hold",
        ),
    ],
)
async def test_the_base_tick_streams_by_the_rule(steps):
    """After the base is engaged and follows, each step changes what the
    tick reads and gives its send: the twist while engaged, following and
    not zero; nothing else but the burst's zeros, to the base last driven,
    once the base drove."""
    r = TickRig()
    await r.engage()
    for change, sent in steps:
        change(r)
        assert await r.tick() == sent
    # A release the last step started ends before the loop does.
    await settle()


# The stream on the wire.


async def test_the_first_setpoint_comes_after_the_lease_the_write_access_the_stop_and_a_late_following():
    async with rig() as r:
        r.hold(squeeze=True, forward=FULL)
        # The base follows before the squeeze; that report does not count.
        await r.report()
        await r.tick()
        request, responder = await r.daemon.take.next_request(CALL_S)
        assert request.robot == ROBOT
        assert not r.writes_to()
        await responder.respond()
        request, responder = await r.stops[ROBOT].robot_stop_stop.next_request(CALL_S)
        assert request.reason == LEASE_NAME
        assert r.writes_to()
        # The stream waits on the stop's answer.
        await settle()
        assert isinstance(r.phase(), Requesting)
        await responder.respond(stop.ResponseData(stopped=["base"]))
        await r.until_engaged()
        assert r.row() == "waiting for the base"
        # The stop holds the base: nothing streams, the stick held or not,
        # and a report of the hold past 0.5 s starts nothing either.
        await r.tick(HELD_TICKS)
        await r.report("robot_stop")
        await r.clock_by(HALF_SECOND_NS + 1)
        await r.report("robot_stop")
        await r.tick(HELD_TICKS)
        assert r.row() == "a robot stop holds the base"
        # A following more than 0.5 s after the answer starts the stream, at
        # the stick held now.
        r.hold(squeeze=True, forward=HALF)
        await r.report()
        first = await r.next_setpoint()
        assert setpoint_of(first) == pytest.approx((0.4, 0.0, 0.0))
        assert r.row() == "driving"


@pytest.mark.parametrize(
    ("answered_ns", "arrives_ns", "drives"),
    [
        (0, HALF_SECOND_NS, False),
        (0, HALF_SECOND_NS + 1, True),
        # A following the base published before the stop, arriving 0.2 s
        # after the answer.
        (400_000_000, 600_000_000, False),
        (400_000_000, 400_000_000 + HALF_SECOND_NS, False),
        (400_000_000, 400_000_001 + HALF_SECOND_NS, True),
    ],
)
async def test_a_following_more_than_half_a_second_after_the_answer_starts_the_grip(
    answered_ns, arrives_ns, drives
):
    """The base's last report arrives at the start, the stop is answered
    `answered_ns` later, and a following arrives `arrives_ns` after the
    start: it starts the stream at the held stick only when it arrives more
    than 0.5 s of the instance's clock after the answer."""
    async with rig() as r:
        r.hold(squeeze=True, forward=HALF)
        await r.report()
        await r.tick()
        await r.answer_take()
        await instance_clock_at(r.h, START_NS + answered_ns)
        await r.answer_stop()
        await r.until_engaged()
        await instance_clock_at(r.h, START_NS + arrives_ns)
        await r.report()
        await r.tick()
        assert r.follows() is drives
        if drives:
            setpoint = await r.received()
            assert setpoint_of(setpoint) == pytest.approx((0.4, 0.0, 0.0))
            return
        await r.tick(HELD_TICKS)
        # Nothing went out: the first setpoint is the stick held at the next
        # following past 0.5 s.
        await r.clock_by(HALF_SECOND_NS + 1)
        r.hold(squeeze=True, forward=FULL)
        await r.report()
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_hold_reports_before_the_answer_then_a_late_following_starts_the_grip():
    """Every report of the stop's hold arrives before its answer, and then
    the base reports following alone: the held grip drives at the first
    following that arrives more than 0.5 s after the answer."""
    async with rig() as r:
        r.hold(squeeze=True, forward=HALF)
        await r.report()
        await r.tick()
        await r.answer_take()
        await r.report("robot_stop")
        await r.answer_stop()
        await r.until_engaged()
        await r.report()
        await r.tick(HELD_TICKS)
        await r.clock_by(HALF_SECOND_NS)
        await r.report()
        await r.tick(HELD_TICKS)
        assert not r.follows()
        await r.clock_by(1)
        await r.report()
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))


async def test_each_take_waits_past_the_answer_of_its_own_stop():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        r.hold(forward=HALF)
        await r.burst()
        await r.answer_release()
        # A new squeeze, the stick held: a following just after the new
        # stop's answer starts nothing.
        r.hold(squeeze=True, forward=HALF)
        await r.tick()
        await r.answer_take()
        await r.answer_stop()
        await r.until_engaged()
        await r.report()
        await r.tick(HELD_TICKS)
        await r.clock_by(HALF_SECOND_NS + 1)
        r.hold(squeeze=True, forward=FULL)
        await r.report()
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_half_a_deflection_gives_half_the_limit_forward_and_back_each_by_its_own():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF, turn=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.5))
        r.hold(squeeze=True, forward=-HALF, turn=-HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx(
            (-0.2, 0.0, -0.75)
        )
        r.hold(squeeze=True, forward=FULL, turn=-FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, -1.5))


async def test_sideways_gives_a_y_of_0_on_a_base_whose_y_range_is_0_to_0():
    async with rig() as r:
        await r.squeeze_and_take()
        # Sideways alone commands nothing there: it streams nothing.
        r.hold(squeeze=True, sideways=FULL)
        await r.tick(HELD_TICKS)
        r.hold(squeeze=True, forward=HALF, sideways=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))
        r.hold(squeeze=True, forward=FULL, sideways=-FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_sideways_gives_its_fraction_of_each_limit_on_a_base_that_drives_sideways():
    async with rig() as r:
        r.limits = HOLONOMIC
        await r.squeeze_and_take()
        r.hold(squeeze=True, sideways=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.0, 0.3, 0.0))
        r.hold(squeeze=True, sideways=-HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx(
            (0.0, -0.15, 0.0)
        )


async def test_a_deflection_within_the_rest_band_streams_nothing():
    async with rig() as r:
        r.limits = HOLONOMIC
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=0.05, sideways=-0.05, turn=0.04)
        await r.tick(HELD_TICKS)
        assert r.row() == "driving"
        r.hold(squeeze=True, forward=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))


async def test_a_release_streams_zero_velocity_for_the_burst_then_nothing():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        r.hold(forward=HALF)
        released_at = r.clock.monotonic()
        burst = await r.burst()
        # The grip held the robot through the burst, and releases it after.
        assert len(burst) >= publish.RELEASE_HOLD_MESSAGES
        assert set(burst) == {(0.0, 0.0, 0.0)}
        assert r.clock.monotonic() - released_at >= publish.RELEASE_HOLD_S
        assert r.driver.world.robot(ROBOT).hold is None
        await r.answer_release()
        await r.tick(HELD_TICKS)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_a_refused_take_streams_nothing_and_the_row_says_why():
    async with rig() as r:
        r.hold(squeeze=True, forward=HALF)
        await r.report()
        await r.tick()
        await r.answer_take(
            refusal="robot `backbone_inst` is leased by `director_inst`"
        )
        await eventually(
            lambda: r.driver.note(BASE) != "", message="the refusal's note"
        )
        assert r.row() == (
            "squeeze refused: robot `backbone_inst` is leased by `director_inst`"
        )
        # The held grip asks nothing again until it is released.
        await r.tick(HELD_TICKS)
        assert r.driver.world.hands.left.must_release
        assert len(r.daemon.take.captured()) == 1
        assert r.stops[ROBOT].robot_stop_stop.captured() == []
        r.hold()
        await r.ticks_until(lambda: not r.driver.world.hands.left.must_release)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_a_base_that_another_node_drives_is_refused_by_its_name_with_no_stop():
    async with rig() as r:
        device = r.bases[ROBOT].device
        other = await device.writer_as(OTHER_DRIVER, WriteAccess.OnDemand)
        others_grant = await other.acquire()
        r.hold(squeeze=True, forward=HALF)
        await r.report()
        await r.tick()
        await r.answer_take()
        await r.refused(f"{OTHER_DRIVER} drives the base")
        await r.answer_release()
        # The held grip asks nothing again until it is released.
        await r.tick(HELD_TICKS)
        assert len(r.daemon.take.captured()) == 1
        assert r.stops[ROBOT].robot_stop_stop.captured() == []
        assert device.turn() == others_grant.turn
        # Once the other node lets go, a new squeeze drives the base.
        await others_grant.release()
        r.hold()
        await r.tick(HELD_TICKS)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_the_headset_and_another_controller_drive_one_base_in_turn():
    async with rig() as r:
        device = r.bases[ROBOT].device
        other = await device.writer_as(OTHER_DRIVER, WriteAccess.OnDemand)
        turns = []
        for _ in range(3):
            await r.squeeze_and_take()
            turns.append(device.turn())
            with pytest.raises(peppylib.WriteAccessHeld) as held:
                await other.acquire()
            assert held.value.holder.instance.instance_id == r.h.instance_id
            r.hold(squeeze=True, forward=HALF)
            assert setpoint_of(await r.next_setpoint()) == pytest.approx(
                (0.4, 0.0, 0.0)
            )
            r.hold()
            await r.burst()
            await r.answer_release()
            async with await other.acquire() as grant:
                turns.append(grant.turn)
                assert device.turn() == grant.turn
        assert turns == sorted(set(turns)), "each turn is new"


async def test_an_operator_who_frees_the_base_ends_the_drive_until_a_new_squeeze():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        await r.bases[ROBOT].device.free()
        await eventually(
            lambda: r.driver.note(BASE) == f"let go of the base: {WRITE_ENDED}",
            message="the end's note",
        )
        assert r.driver.world.base_write() is None
        # No burst goes out with no write access, and the held grip drives
        # nothing.
        await r.tick(HELD_TICKS)
        await r.answer_release()
        await r.tick(HELD_TICKS)
        assert not r.writes_to()
        assert len(r.daemon.take.captured()) == 1
        r.hold()
        await r.tick(HELD_TICKS)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_a_base_whose_node_stops_ends_the_drive():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        r.bases[ROBOT].device.stop()
        await eventually(
            lambda: r.driver.note(BASE) == f"let go of the base: {WRITE_ENDED}",
            message="the end's note",
        )
        await r.tick(HELD_TICKS)
        await daemon_answers_release(r.daemon, ROBOT)


class AccessModule:
    """The generated module of the base's write access as a test answers it:
    each acquire waits until the test answers it."""

    def __init__(self) -> None:
        self.asked = OnCue()

    async def acquire(self, _node_runner, base):
        return await self.asked.wait_for_answer(base)


class ModuleGrant:
    """A grant of `AccessModule`, whose return the test answers."""

    def __init__(self, device) -> None:
        self.device = device
        self.returned = asyncio.Event()

    async def release(self) -> None:
        await self.returned.wait()


# A bound that a call with no answer runs out of.
SHORT = Timing(call_timeout_s=0.05)


async def test_a_return_with_no_answer_holds_up_no_new_acquire():
    module = AccessModule()
    access = base.BaseAccess(None, module, SHORT)
    assert await access.give_back(ModuleGrant("base")) == Unanswered()
    again = asyncio.create_task(access.acquire("base"))
    await settle()
    module.asked.answer(0, "the new grant")
    assert await again == Answered("the new grant")


async def test_a_new_grant_outlives_the_late_return_of_the_last_one():
    async with rig() as r:
        (linked,) = base_write_access.bound_producers(r.h.node_runner)
        access = base.BaseAccess(r.h.node_runner, base_write_access, WIRE_TIMING)
        first = (await access.acquire(linked)).response
        second = (await access.acquire(linked)).response
        assert await access.give_back(first) == Answered(None)
        assert r.bases[ROBOT].device.turn() == second.turn
        assert second.is_active() and not first.is_active()


async def test_an_acquire_with_no_answer_is_cancelled():
    """A cancelled acquire gives back whatever the daemon granted it."""
    module = AccessModule()
    access = base.BaseAccess(None, module, SHORT)
    assert await access.acquire("base") == Unanswered()
    ((_named, asked),) = module.asked.calls
    assert asked.cancelled()


async def test_a_refused_acquire_gives_the_reason():
    module = AccessModule()
    access = base.BaseAccess(None, module, Timing())
    asked = asyncio.create_task(access.acquire("base"))
    await settle()
    module.asked.throw(0, peppylib.WriteAccessRefused("the base charges"))
    assert await asked == Failed("the base charges")


@pytest.mark.parametrize(
    ("follow_state", "mode"),
    [
        ("fleet_hold", "standing"),
        ("base_mode", "damped"),
        ("base_silence", "standing"),
        ("robot_stop", "standing"),
        ("follower_goal", "moving"),
    ],
)
async def test_each_hold_the_base_reports_streams_the_burst_and_a_stick_held_through_it_drives_once_it_follows(
    follow_state, mode
):
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))
        # The hold ends the drive: the burst's zeros go out through it, one
        # at each tick.
        await r.report(follow_state, mode=mode)
        held = [setpoint_of(await r.next_setpoint()) for _ in range(HELD_TICKS)]
        assert held == [(0.0, 0.0, 0.0)] * HELD_TICKS
        assert r.row() == panel._HOLD_TEXTS[FollowState(follow_state)].format(
            mode=mode
        )
        # The base follows again more than 0.5 s after the newest stop: the
        # stick held through the hold drives at once.
        await r.report()
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))
        assert r.row() == "driving"


async def test_a_hold_reported_in_the_release_burst_does_not_end_it():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        r.hold(squeeze=True)
        assert setpoint_of(await r.next_setpoint()) == (0.0, 0.0, 0.0)
        # The burst runs on through the hold, a zero at each tick.
        await r.report("robot_stop")
        held = [setpoint_of(await r.next_setpoint()) for _ in range(HELD_TICKS)]
        assert held == [(0.0, 0.0, 0.0)] * HELD_TICKS
        await r.report()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def a_drive_stamped(stamp_offset_s: float) -> list:
    """A take, a drive through a hold, the instance's clock past the bound
    of silence, and a release, with each report stamped `stamp_offset_s`
    off the instance's clock: every setpoint, one per tick, and every row,
    in order."""
    seen = []
    async with rig() as r:
        r.stamp_offset_s = stamp_offset_s
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        seen += [setpoint_of(await r.next_setpoint()) for _ in range(HELD_TICKS)]
        # A robot stop holds the base: the burst's zeros go out through it.
        await r.report("robot_stop")
        seen.append(setpoint_of(await r.next_setpoint()))
        seen.append(r.row())
        # The base follows again more than 0.5 s after the newest stop: the
        # stick held drives at once.
        await r.report()
        r.hold(squeeze=True, turn=HALF)
        seen.append(setpoint_of(await r.next_setpoint()))
        # 1 ns short of 0.5 s of the instance's clock since the last report:
        # it reports.
        await r.clock_by(HALF_SECOND_NS - 1)
        seen.append(r.row())
        seen.append(setpoint_of(await r.next_setpoint()))
        # 1 ns past 0.5 s: it does not report, and the burst's zeros go out.
        await r.clock_by(2)
        seen.append(r.row())
        seen.append(setpoint_of(await r.next_setpoint()))
        r.hold()
        seen.append(await r.burst())
        await r.answer_release()
    return seen


@pytest.mark.parametrize("stamp_offset_s", [-3600.0, 3600.0])
async def test_report_clock_offsets_preserve_grip_timing_and_velocity(
    stamp_offset_s,
):
    on_time = await a_drive_stamped(0.0)
    driving = [pytest.approx((0.4, 0.0, 0.0))] * HELD_TICKS
    assert on_time[: HELD_TICKS + 7] == [
        *driving,
        (0.0, 0.0, 0.0),
        "a robot stop holds the base",
        pytest.approx((0.0, 0.0, 0.5)),
        "driving",
        pytest.approx((0.0, 0.0, 0.5)),
        "the base does not report: check its base node",
        (0.0, 0.0, 0.0),
    ]
    # The burst that the silence started runs on through the release.
    rest_of_burst = on_time[HELD_TICKS + 7]
    assert len(rest_of_burst) + 1 >= publish.RELEASE_HOLD_MESSAGES
    assert set(rest_of_burst) == {(0.0, 0.0, 0.0)}
    assert await a_drive_stamped(stamp_offset_s) == on_time


@pytest.mark.parametrize(
    ("elapsed_ns", "second_zero"),
    [(HALF_SECOND_NS, 72), (HALF_SECOND_NS + 1, 70)],
)
async def test_release_brakes_recent_commands_despite_late_reports(
    elapsed_ns, second_zero
):
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        await r.report(motion_epoch=72)
        assert (await r.next_setpoint()).motion_epoch == 72
        await r.clock_by(elapsed_ns)
        # A late report drives two ticks. Another arrives just before release.
        r.stamp_offset_s = -1.0
        await r.report(motion_epoch=70)
        for _ in range(2):
            assert (await r.next_setpoint()).motion_epoch == 70
        r.stamp_offset_s = -2.0
        await r.report(motion_epoch=68)

        r.hold()
        for expected in (70, second_zero, 68, 70, second_zero, 68):
            zero = await r.next_setpoint()
            assert setpoint_of(zero) == (0.0, 0.0, 0.0)
            assert zero.motion_epoch == expected


async def test_the_stick_resumes_only_with_the_new_motion_epoch():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        assert (await r.next_setpoint()).motion_epoch == 1
        await r.report(motion_epoch=0)
        assert setpoint_of(await r.next_setpoint()) == (0.0, 0.0, 0.0)
        await r.report(motion_epoch=2**63 + 7)
        resumed = await r.next_setpoint()
        assert resumed.motion_epoch == 2**63 + 7
        assert setpoint_of(resumed) == pytest.approx((0.4, 0.0, 0.0))


async def test_new_limits_in_a_drive_states_change_the_scale_of_the_next_setpoint():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF, sideways=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))
        # The base gives other limits, now with a y range: the next setpoint
        # scales to them, sideways included.
        await r.report(limits=limits_given(x=(-0.8, 1.6), y=(-0.3, 0.6)))
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.3, 0.0))


async def test_a_drive_states_outside_the_contract_is_dropped_logged_once_and_shown(
    capsys,
):
    async with rig() as r:
        outside, why = OUTSIDE_THE_CONTRACT[0]
        r.hold(squeeze=True, forward=FULL)
        await r.send_report(limits=outside)
        await eventually(lambda: r.reports.dropped(r.peer()) == why)
        await r.tick(HELD_TICKS)
        # Dropped, the base has not reported: the squeeze takes nothing, and
        # the row says why for three seconds, then names the dropped value.
        assert r.row() == "squeeze refused: the base does not report"
        assert r.daemon.take.captured() == []
        await r.clock.advance(FLASH_S, parked=r.loops)
        assert r.row() == f"drive_states unreadable ({why}): check its base node"
        await r.send_report("resting")
        await eventually(
            lambda: r.reports.dropped(r.peer())
            == "follow_state 'resting' is none of drive_link's"
        )
        assert capsys.readouterr().out.count("base drive_states unusable") == 1
        # The base's next drive_states is kept, and the held grip takes it.
        await r.report()
        assert r.reports.dropped(r.peer()) is None
        await r.tick()
        await r.answer_take()
        await r.answer_stop()
        await r.until_engaged()


async def test_frames_that_go_stale_mid_drive_stream_the_burst_then_nothing():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        # The headset's frames stop: the grip says nothing, and the base lets
        # go as at a release.
        r.session.age_s = SETTINGS.stale_timeout_s + 1.0
        burst = await r.burst()
        assert len(burst) >= publish.RELEASE_HOLD_MESSAGES
        assert set(burst) == {(0.0, 0.0, 0.0)}
        await r.answer_release()
        await r.tick(HELD_TICKS)
        # Frames again, the grip held: the base is taken anew, and its first
        # setpoint is the first on the wire since the burst.
        r.session.age_s = 0.0
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))


async def test_a_base_grip_released_before_the_take_answers_still_gets_its_stop():
    async with rig() as r:
        r.hold(squeeze=True, forward=FULL)
        await r.report()
        await r.tick()
        request, responder = await r.daemon.take.next_request(CALL_S)
        assert request.robot == ROBOT
        # The grip is released while the daemon answers the take: no tick
        # read the release by the answer, so the take stops the robot and
        # engages the base.
        r.hold(forward=FULL)
        await responder.respond()
        await r.answer_stop()
        await r.until_engaged()
        # The next tick reads the release. The base drove nothing, so no
        # burst runs, and the robot is released.
        assert await r.burst() == []
        await r.answer_release()
        assert r.driver.world.robot(ROBOT).hold is None
        # Nothing went out: the first setpoint is the next squeeze's.
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))


@pytest.mark.parametrize(
    ("seconds", "nanoseconds", "sent_ns"),
    [
        (0, 0, 0),
        (2**22, 1, 1),
        (1_700_000_000, 120, 0),
        (1_700_000_000, 999_999_999, 999_999_762),
    ],
)
async def test_motion_timestamp_round_trips_without_advancing_base_time(
    seconds, nanoseconds, sent_ns
):
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, turn=HALF)
        report = states()
        report.timestamp = convert_time_from_capnp(seconds, nanoseconds)
        r.reports.record(r.peer(), report)
        sent = convert_time((await r.next_setpoint()).timestamp)
        assert (sent.sec, sent.nsec) == (seconds, sent_ns)


async def test_only_motion_echoes_the_latest_base_report_timestamp():
    async with rig() as r:
        r.limits = HOLONOMIC
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL, sideways=HALF, turn=-HALF)
        first = await r.next_setpoint()
        assert first.timestamp == peppygen.clock.now()
        r.stamp_offset_s = -0.125
        await r.report(motion_epoch=9)
        report_time = peppygen.clock.now() + r.stamp_offset_s
        await r.clock_by(1)
        driving = await r.next_setpoint()
        assert (driving.motion_epoch, driving.timestamp) == (9, report_time)
        r.hold()
        burst = [await r.next_setpoint() for _ in range(publish.RELEASE_HOLD_MESSAGES)]
        assert setpoint_of(driving) == pytest.approx((0.8, 0.3, -0.75))
        assert all(message.timestamp is None for message in burst)
        for message in (first, driving, *burst):
            assert message.frame is None
            assert message.linear_velocity[2] == 0.0
            assert message.angular_velocity[:2] == [0.0, 0.0]


async def test_a_grip_released_before_the_base_follows_releases_the_robot():
    async with rig() as r:
        r.hold(squeeze=True, forward=FULL)
        await r.report()
        await r.tick()
        await r.answer_take()
        await r.answer_stop()
        await r.until_engaged()
        r.hold(forward=FULL)
        await r.ticks_until(lambda: r.driver.world.robot(ROBOT).hold is None)
        await r.answer_release()
        await r.report()
        await r.tick(HELD_TICKS)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.4, 0.0, 0.0))


async def test_a_squeeze_on_a_base_that_has_not_reported_takes_nothing_until_it_does():
    async with rig() as r:
        r.hold(squeeze=True)
        await r.tick(HELD_TICKS)
        # The squeeze says why on the base's row for three seconds, and the
        # row then says that the base does not report.
        assert r.row() == "squeeze refused: the base does not report"
        assert r.daemon.take.captured() == []
        await r.clock.advance(FLASH_S, parked=r.loops)
        assert r.row() == "the base does not report: check its base node"
        # The held grip takes the robot once the base reports.
        await r.report()
        await r.tick()
        await r.answer_take()
        await r.answer_stop()
        await r.until_engaged()


async def test_choosing_another_robot_sends_the_burst_to_the_first_base_alone():
    async with rig("alpha", "bravo") as r:
        await r.squeeze_and_take(robot="alpha")
        r.hold(squeeze=True, forward=HALF)
        assert setpoint_of(await r.next_setpoint("alpha")) == pytest.approx(
            (0.4, 0.0, 0.0)
        )
        await r.report(robot="bravo")
        assert r.robots.choose("bravo")
        burst = await r.burst("alpha")
        assert len(burst) >= publish.RELEASE_HOLD_MESSAGES
        assert set(burst) == {(0.0, 0.0, 0.0)}
        await r.answer_release("alpha")
        # The grip held across the change drives nothing until it is
        # released; the next squeeze drives bravo.
        assert r.row() == "release the grip, then squeeze again"
        r.hold(forward=HALF)
        await r.ticks_until(lambda: not r.driver.world.hands.left.must_release)
        await r.squeeze_and_take(robot="bravo")
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint("bravo")) == pytest.approx(
            (0.8, 0.0, 0.0)
        )


async def test_a_halt_lets_go_of_the_base_with_the_burst_and_a_held_grip_drives_nothing():
    async with rig() as r:
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=HALF)
        await r.next_setpoint()
        r.driver.fleet_changed(fleet_view([ROBOT], halted_by=HALTER))
        assert r.driver.note(ROBOT_NOTE) == f"let go of {ROBOT}: {HALTED}"
        burst = await r.burst()
        assert len(burst) >= publish.RELEASE_HOLD_MESSAGES
        assert set(burst) == {(0.0, 0.0, 0.0)}
        assert r.row() == "release the grip, then squeeze again"
        await r.tick(HELD_TICKS)
        r.driver.fleet_changed(fleet_view([ROBOT]))
        r.hold()
        await r.ticks_until(lambda: not r.driver.world.hands.left.must_release)
        await r.squeeze_and_take()
        r.hold(squeeze=True, forward=FULL)
        assert setpoint_of(await r.next_setpoint()) == pytest.approx((0.8, 0.0, 0.0))
