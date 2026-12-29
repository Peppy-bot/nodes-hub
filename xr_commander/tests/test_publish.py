"""The hands' command streams: the pure ticks and the release burst, and the
streams on the wire against the harness's mocks, each stream ticking on a
manual clock so one step is one tick of each stream.

Where a test proves that nothing was streamed, it streams a distinct message
next: the wire delivers in order, so the first message read being that one
proves that nothing went out before it.
"""

import asyncio
import math
from dataclasses import dataclass
from types import SimpleNamespace

import peppygen.clock
import pytest
from control_core_py.geometry import Stamped
from control_core_py_testing.clock import ManualClock
from peppygen.consumed_topics.right_arm import pose_states as right_arm_pose_states
from peppygen.emitted_topics.left_arm import pose_setpoints as left_arm_setpoints
from peppygen.emitted_topics.right_arm import pose_setpoints as right_arm_setpoints
from peppygen.emitted_topics.right_gripper import (
    gripper_setpoints as right_gripper_setpoints,
)

from tests.helpers import (
    AGREED,
    ELSEWHERE,
    HALTER,
    HELD_TICKS,
    POSE,
    ROBOT_FRAME,
    SETTINGS,
    START_NS,
    TICK_S,
    WIRE_TICKS,
    WIRE_TIMING,
    WRITE_ACCESS,
    Device,
    FakeCalls,
    FakeToken,
    NoWireSlot,
    ScriptedHeadset,
    StubTopic,
    boot,
    boot_clocked,
    device_on,
    eventually,
    fleet_view,
    parked,
    pose_at,
    received,
    reported,
    robots_of,
    running,
    running_drain,
    scripted_driver,
    settle,
    ticks_until,
)
from xr_commander import publish
from xr_commander.bus import MACHINE_CLOCK
from xr_commander.clutch import HandClutch, Setpoint
from xr_commander.devices import Hand, HandSample
from xr_commander.drive import Driver, SlotWriteAccess
from xr_commander.grip_world import Engaged, Idle, Lingering, Pin, Requesting, Slot
from xr_commander.robots import LinkedRobots


async def test_a_measured_pose_is_kept_per_arm_and_goes_stale_rather_than_lying():
    clock = ManualClock()
    holder = publish.MeasuredPoses(clock)
    measured = reported(POSE)
    assert holder.fresh("alpha", 10.0) is None
    assert holder.fresh(None, 10.0) is None
    holder.set("alpha", measured)
    assert holder.fresh("alpha", 10.0) is measured
    assert holder.fresh("bravo", 10.0) is None
    await clock.advance(60.0)
    assert holder.fresh("alpha", 10.0) is None


# One robot, named after its backbone, which has a slot for its right arm and
# one for its right gripper.
ONE_ROBOT = {
    "right_arm_targets": ["backbone_inst/right_arm"],
    "right_gripper_targets": ["backbone_inst/right_gripper"],
}
RIGHT_ARM = WRITE_ACCESS[Hand.RIGHT, Slot.ARM]


def test_a_failed_publisher_declaration_ends_the_stream_loudly(capsys):
    # A broken transport cannot be scripted onto the real wire; the stub
    # stands in for the runner refusing the declaration.
    class NoPublisherTopic:
        async def declare_publisher(self, _runner):
            raise RuntimeError("no transport")

    async def run():
        await asyncio.wait_for(
            publish.run_stream(
                None,
                NoPublisherTopic(),
                0.001,
                "left arm",
                FakeToken(),
                lambda: None,
                MACHINE_CLOCK,
            ),
            1.0,
        )

    asyncio.run(run())
    assert "failed to declare" in capsys.readouterr().out


# The opening of the gripper at one tick, pure.


ALPHA_ARM = Device("alpha arm")
ALPHA_GRIPPER = Device("alpha gripper")
GRIPPING = Engaged("alpha", frozenset({Pin(Slot.GRIPPER, ALPHA_GRIPPER)}), 1)
HOLDING_BOTH = Engaged("alpha", GRIPPING.pins | {Pin(Slot.ARM, ALPHA_ARM)}, 1)


def trigger_at(trigger: float, *, squeezing: bool = True) -> HandSample:
    """A fresh sample of the hand with its trigger at `trigger`."""
    return HandSample(pose=POSE, squeezing=squeezing, trigger=trigger)


def opening(
    sample=trigger_at(0.5),
    *,
    chosen="alpha",
    must_release=False,
    phase=GRIPPING,
    arm_follows=False,
    open_fraction=1.0,
) -> float | None:
    """The opening of a hand that drives alpha's gripper, unless given."""
    return publish.gripper_opening_now(
        sample, chosen, must_release, phase, arm_follows, open_fraction
    )


@pytest.mark.parametrize(
    "given",
    [
        {"sample": None},
        # The phase is still engaged: the pose stream has not read the release.
        {"sample": trigger_at(0.5, squeezing=False)},
        {"must_release": True},
        {"phase": Idle()},
        {"phase": Requesting("alpha", 3, GRIPPING.pins)},
        {"phase": Lingering("alpha", GRIPPING.pins, 1)},
        # The choice changed at the gripper's own read.
        {"chosen": "bravo"},
        {
            "phase": Engaged("alpha", frozenset({Pin(Slot.ARM, ALPHA_ARM)}), 1),
            "arm_follows": True,
        },
        {"phase": HOLDING_BOTH},
    ],
    ids=[
        "no fresh sample",
        "a release read",
        "a release owed",
        "an idle hand",
        "a squeeze with no answer",
        "a release burst",
        "another robot chosen",
        "no gripper",
        "an arm that does not follow the hand yet",
    ],
)
def test_the_gripper_is_silent_with(given):
    assert opening() == pytest.approx(0.5)
    assert opening(**given) is None


@pytest.mark.parametrize(
    "given",
    [{}, {"phase": HOLDING_BOTH, "arm_follows": True}],
    ids=["a gripper alone", "an arm that follows the hand"],
)
def test_the_gripper_opens_with_the_trigger_up_to_the_open_fraction(given):
    assert opening(trigger_at(0.25), open_fraction=0.8, **given) == pytest.approx(0.6)


# The streams on the wire


TWO_ROBOTS = {
    "right_arm_targets": ["alpha/right_arm", "bravo/right_arm"],
    "right_gripper_targets": ["alpha/right_gripper", "bravo/right_gripper"],
}


def wire_driver(h, *robots, **fakes) -> Driver:
    """`scripted_driver` whose daemon gives the write access of the harness's
    mocked arms and grippers."""
    access = SlotWriteAccess(h.node_runner, WRITE_ACCESS, WIRE_TIMING)
    return scripted_driver(*robots, access=access, **fakes)


def engaged_on(driver, robot, hand=Hand.RIGHT) -> bool:
    phase = driver.world.grips.of(hand).phase
    return isinstance(phase, Engaged) and phase.robot == robot


async def take(tick, driver, robot="backbone_inst") -> None:
    """The first tick of a squeeze of the right hand, which takes `robot` and
    is engaged before the next tick."""
    await tick()
    await eventually(lambda: engaged_on(driver, robot), message=f"{robot} taken")


async def released(log, robot="backbone_inst") -> None:
    """Wait until the release of `robot`'s lease is in `log`, the calls to
    the daemon: it comes once the write accesses went back on the wire."""
    await eventually(lambda: ("release", robot) in log, message=f"{robot} released")


def pose_stream(
    h, clock, driver, session, measured, robots, handedness=Hand.RIGHT, clutch=None
):
    """The pose stream of one hand on the wire, ticking on `clock` every
    `TICK_S`."""
    setpoints = {Hand.LEFT: left_arm_setpoints, Hand.RIGHT: right_arm_setpoints}
    return lambda token: publish.stream_pose(
        h.node_runner,
        topic_module=setpoints[handedness],
        handedness=handedness,
        driver=driver,
        clutch=clutch if clutch is not None else HandClutch(1.0),
        session=session,
        measured=measured,
        robots=robots,
        settings=SETTINGS,
        token=token,
        clock=clock,
    )


def gripper_stream(h, clock, driver, session, robots, clutch):
    """The right hand's gripper stream on the wire, ticking on `clock` every
    `TICK_S` and stamping each setpoint with `clock`'s time."""
    return lambda token: publish.stream_gripper(
        h.node_runner,
        topic_module=right_gripper_setpoints,
        handedness=Hand.RIGHT,
        driver=driver,
        clutch=clutch,
        session=session,
        robots=robots,
        settings=SETTINGS,
        token=token,
        clock=clock,
        timestamp_s=clock.monotonic,
    )


def reporting(step, measured, poses):
    """`step` with every measured pose of `poses` reported again first, so
    each stays fresh however many ticks a test runs."""

    async def reported_step(count=1):
        for _ in range(count):
            for arm, pose in poses.items():
                measured.set(arm, reported(pose))
            await step()

    return reported_step


def ends_the_burst(times: list[float]) -> bool:
    """Whether a release burst whose ticks came at `times` ends after the
    send of the last of them: it has sent `RELEASE_HOLD_MESSAGES` values and
    `RELEASE_HOLD_S` passed since its first."""
    return (
        len(times) >= publish.RELEASE_HOLD_MESSAGES
        and times[-1] - times[0] >= publish.RELEASE_HOLD_S
    )


def burst_length(times: list[float]) -> int:
    """How many values a release burst whose ticks come at `times` sends;
    AssertionError when the burst does not end within them."""
    ends = (
        count for count in range(1, len(times) + 1) if ends_the_burst(times[:count])
    )
    length = next(ends, None)
    assert length is not None, f"a burst at {times} does not end"
    return length


async def sends_until_idle(tick, clock, driver, wire, hand="right") -> list:
    """Tick until `hand`'s grip is idle, reading the message of each tick
    before: each message with the time of its tick."""
    sent = []
    for _ in range(WIRE_TICKS):
        await tick()
        if isinstance(driver.world.grips.of(hand).phase, Idle):
            return sent
        sent.append((clock.monotonic(), await received(wire)))
    raise AssertionError("the grip never went idle")


class MovableSession(ScriptedHeadset):
    """A session whose hand pose can be moved, so a driven target is
    distinguishable on the wire from the measured pose."""

    def __init__(self, clock: ManualClock) -> None:
        super().__init__(clock)
        self.hand_pose = POSE

    def press(self, **hands):
        super().press(pose=self.hand_pose, **hands)


async def test_the_gripper_stream_publishes_openings_while_the_hand_is_engaged():
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        driver = wire_driver(h, "backbone_inst", clock=clock)
        session = ScriptedHeadset(clock)
        clutch = HandClutch(1.0)
        session.press(right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        measured.set(device_on(h, RIGHT_ARM), reported(POSE))
        robots = robots_of(h)
        gripper = h.mocks.deps.right_gripper[0].gripper_setpoints
        async with parked(
            clock,
            pose_stream(
                h, clock, driver, session, measured, robots, clutch=clutch
            ),
            gripper_stream(h, clock, driver, session, robots, clutch),
            period=TICK_S,
        ) as step:
            await take(step, driver)
            taken_s = clock.monotonic()
            # The arm follows the hand at the next tick, and the gripper once
            # it reads that.
            await step(2)
            message = await received(gripper)
        assert message.opening == 1.0  # released trigger rests at open_fraction
        assert message.max_effort == 0.0
        assert taken_s < message.timestamp <= clock.monotonic()


async def test_the_pose_stream_refuses_to_engage_without_a_fresh_measured_pose():
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        log = []
        driver = wire_driver(h, "backbone_inst", clock=clock, log=log)
        session = ScriptedHeadset(clock)
        session.press(right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        wire = h.mocks.deps.right_arm[0].pose_setpoints
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            await step(5)
            assert log == []
            assert driver.note(Hand.RIGHT) == "squeeze refused: no measured pose"
            measured.set(device_on(h, RIGHT_ARM), reported(ELSEWHERE))
            await take(step, driver)
            await step()
            first = await received(wire)
        assert first.position[0] == pytest.approx(0.4)


async def test_a_follower_pose_ages_on_the_instance_clock_not_the_headset_clock():
    """The headset's clock runs the stream and dates its frames; a
    follower's measured pose ages on the instance's clock alone."""
    async with boot_clocked(clock="consumer", **ONE_ROBOT) as h:
        await h.clock.tick(START_NS)
        instance = await peppygen.clock.init(h.node_runner)
        headset = ManualClock()
        driver = wire_driver(h, "backbone_inst", clock=headset)
        session = ScriptedHeadset(headset)
        measured = publish.MeasuredPoses(instance)
        arm = device_on(h, RIGHT_ARM)
        wire = h.mocks.deps.right_arm[0].pose_setpoints
        past_the_window = math.ceil(SETTINGS.stale_timeout_s / TICK_S) + 1
        async with parked(
            headset,
            pose_stream(h, headset, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            # The headset's clock runs past the window and the instance's
            # stands: the pose stays fresh, and a squeeze engages on it.
            measured.set(arm, reported(ELSEWHERE))
            await step(past_the_window)
            session.press(right=(False, False, True))
            await take(step, driver)
            await step()
            assert isinstance(driver.world.grips.right.phase, Engaged)
            first = await received(wire)
            assert first.position[0] == pytest.approx(0.4)
            session.press(right=(False, False, False))
            await sends_until_idle(step, headset, driver, wire)
            # The instance's clock runs 1 ns past the window while the
            # headset's runs a few ticks: a squeeze is refused for the pose.
            measured.set(arm, reported(ELSEWHERE))
            await h.clock.tick(START_NS + round(SETTINGS.stale_timeout_s * 1e9) + 1)
            session.press(right=(False, False, True))
            await step(HELD_TICKS)
            assert driver.note(Hand.RIGHT) == "squeeze refused: no measured pose"


async def test_a_pose_from_before_the_simulation_went_back_engages_nothing():
    async with boot_clocked(clock="consumer", **ONE_ROBOT) as h:
        await h.clock.tick(START_NS)
        instance = await peppygen.clock.init(h.node_runner)
        headset = ManualClock()
        driver = wire_driver(h, "backbone_inst", clock=headset)
        session = ScriptedHeadset(headset)
        measured = publish.MeasuredPoses(instance)
        arm = device_on(h, RIGHT_ARM)
        async with parked(
            headset,
            pose_stream(h, headset, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            measured.set(arm, reported(ELSEWHERE))
            await h.clock.tick(START_NS - 1)
            session.press(right=(False, False, True))
            await step(HELD_TICKS)
            assert driver.note(Hand.RIGHT) == "squeeze refused: no measured pose"
            session.press(right=(False, False, False))
            await step(2)
            measured.set(arm, reported(ELSEWHERE))
            session.press(right=(False, False, True))
            await take(step, driver)


async def test_the_pose_stream_engages_once_the_follower_reports():
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        driver = wire_driver(h, "backbone_inst", clock=clock)
        session = ScriptedHeadset(clock)
        session.press(right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        measured.set(device_on(h, RIGHT_ARM), reported(POSE))
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            before_s = peppygen.clock.now()
            await take(step, driver)
            await step()
            after_s = peppygen.clock.now()
            message = await received(h.mocks.deps.right_arm[0].pose_setpoints)
        # The engage tick commands the measured pose: a no-op that starts the
        # stream. It names the frame the follower measures in, at the time of
        # its tick on the instance's clock.
        assert message.frame == ROBOT_FRAME
        assert before_s <= message.timestamp <= after_s
        assert message.position == [0.0, 0.0, 0.0]
        assert message.orientation == [0.0, 0.0, 0.0, 1.0]


async def test_a_robot_change_mid_squeeze_releases_the_robot_left_behind_alone():
    async with boot_clocked(**TWO_ROBOTS) as h:
        clock = ManualClock()
        log = []
        driver = wire_driver(h, "alpha", "bravo", clock=clock, log=log)
        robots = robots_of(h)
        arms = robots.arms(Hand.RIGHT)
        alpha_wire, bravo_wire = (
            mock.pose_setpoints for mock in h.mocks.deps.right_arm
        )
        measured = publish.MeasuredPoses(clock)
        poses = {arms.of("alpha"): POSE, arms.of("bravo"): pose_at((0.5, 0.0, 0.0))}
        session = MovableSession(clock)
        session.press(right=(False, False, True))
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots),
            period=TICK_S,
        ) as step:
            tick = reporting(step, measured, poses)
            # Alpha, linked first, is driven: hand moved 0.3 away.
            await take(tick, driver, "alpha")
            await tick()
            await received(alpha_wire)
            session.hand_pose = pose_at((0.3, 0.0, 0.0))
            session.press(right=(False, False, True))
            await tick()
            driven = await received(alpha_wire)
            assert driven.position[0] == pytest.approx(0.3)
            assert robots.choose("bravo")
            # Alpha gets the whole release burst at its own measured pose.
            tail = await sends_until_idle(tick, clock, driver, alpha_wire)
            assert all(message.position[0] == 0.0 for _, message in tail)
            assert len(tail) == burst_length([at for at, _ in tail])
            await released(log, "alpha")
            # Let go and squeeze again: bravo engages at its own pose.
            session.press(right=(False, False, False))
            await tick()
            session.press(right=(False, False, True))
            await take(tick, driver, "bravo")
            await tick()
            first = await received(bravo_wire)
            assert first.position[0] == pytest.approx(0.5)


async def test_a_grip_held_across_a_robot_change_leaves_the_new_gripper_alone():
    async with boot_clocked(**TWO_ROBOTS) as h:
        clock = ManualClock()
        driver = wire_driver(h, "alpha", "bravo", clock=clock)
        robots = robots_of(h)
        alpha_wire, bravo_wire = (
            mock.gripper_setpoints for mock in h.mocks.deps.right_gripper
        )
        measured = publish.MeasuredPoses(clock)
        poses = dict.fromkeys(robots.arms(Hand.RIGHT).devices, POSE)
        session = ScriptedHeadset(clock)
        clutch = HandClutch(1.0)
        session.press(right=(False, False, True))
        async with parked(
            clock,
            pose_stream(
                h, clock, driver, session, measured, robots, clutch=clutch
            ),
            gripper_stream(h, clock, driver, session, robots, clutch),
            period=TICK_S,
        ) as step:
            tick = reporting(step, measured, poses)
            await take(tick, driver, "alpha")
            await tick(2)
            assert (await received(alpha_wire)).opening == 1.0
            assert robots.choose("bravo")
            # The squeeze held over the change, with the trigger open, sends
            # nothing to bravo's gripper.
            await tick(HELD_TICKS)
            # The trigger pulled at the release and the new squeeze: bravo's
            # first opening is the closed one, so nothing reached it while
            # the squeeze was held over.
            session.trigger = 1.0
            session.press(right=(False, False, False))
            await tick()
            session.press(right=(False, False, True))
            # It takes bravo once alpha's burst ended.
            await ticks_until(tick, lambda: driver.world.grips.right.phase == Idle())
            await take(tick, driver, "bravo")
            await tick(2)
            assert (await received(bravo_wire)).opening == 0.0


async def test_the_pose_stream_goes_silent_when_frames_stop_mid_squeeze():
    """The composed deadman: an engaged hand whose headset frames age past
    the staleness window stops commanding. Losing the frames disengages the
    hand, so the release burst fires first and the stream then falls
    silent."""
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        log = []
        driver = wire_driver(h, "backbone_inst", clock=clock, log=log)
        session = ScriptedHeadset(clock)
        session.press(right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        arm = device_on(h, RIGHT_ARM)
        poses = {arm: POSE}
        wire = h.mocks.deps.right_arm[0].pose_setpoints
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            tick = reporting(step, measured, poses)
            await take(tick, driver)
            await tick()
            await received(wire)
            # The frames age past the staleness window; the measured pose
            # stays fresh: only the headset link dies.
            session.age_s = SETTINGS.stale_timeout_s + 1
            burst = await sends_until_idle(tick, clock, driver, wire)
            assert len(burst) == burst_length([at for at, _ in burst])
            assert all(
                message.position[0] == pytest.approx(0.0) for _, message in burst
            )
            await released(log)
            # Fresh frames of the squeeze held through: it takes the robot
            # again, and the first message is the measured pose elsewhere.
            poses[arm] = ELSEWHERE
            session.age_s = 0.0
            await take(tick, driver)
            await tick()
            first = await received(wire)
            assert first.position[0] == pytest.approx(0.4)


async def test_releasing_the_clutch_streams_the_measured_pose_not_the_last_hand_pose():
    """The release freeze, end to end on the wire: a hand that drives the arm
    away and then lets go streams the pose the robot reports, so the
    follower stops where it is, for the burst's whole length."""
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        driver = wire_driver(h, "backbone_inst", clock=clock)
        session = MovableSession(clock)
        session.press(right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        arm = device_on(h, RIGHT_ARM)
        poses = {arm: POSE}
        wire = h.mocks.deps.right_arm[0].pose_setpoints
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots_of(h)),
            period=TICK_S,
        ) as step:
            tick = reporting(step, measured, poses)
            await take(tick, driver)
            await tick()
            await received(wire)
            # Drive the hand well away from the measured pose.
            session.hand_pose = pose_at((0.3, 0.0, 0.0))
            session.press(right=(False, False, True))
            await tick()
            driven = await received(wire)
            assert driven.position[0] == pytest.approx(0.3)
            # Let go: the burst carries the measured pose.
            session.press(right=(False, False, False))
            burst = await sends_until_idle(tick, clock, driver, wire)
            assert len(burst) == burst_length([at for at, _ in burst])
            assert all(
                message.position[0] == pytest.approx(0.0) for _, message in burst
            )
            # A new squeeze at a measured pose elsewhere gives the next
            # message: the stream was silent after the burst.
            poses[arm] = ELSEWHERE
            session.press(right=(False, False, True))
            await take(tick, driver)
            await tick()
            following = await received(wire)
            assert following.position[0] == pytest.approx(0.4)


def test_a_failed_pose_states_subscribe_is_loud_and_fatal_to_the_drain(capsys):
    # Same seam as the failed declaration above: a refusing runner cannot be
    # scripted over the real wire.
    class ExplodingTopic:
        async def subscribe(self, _runner):
            raise RuntimeError("no transport")

    async def run():
        await asyncio.wait_for(
            publish.drain_pose_states(
                None,
                ExplodingTopic(),
                publish.MeasuredPoses(ManualClock()),
                "right",
                FakeToken(),
            ),
            1.0,
        )

    asyncio.run(run())
    assert "pose_states subscribe failed" in capsys.readouterr().out


async def test_drain_pose_states_keeps_the_holder_at_the_newest_measured_pose():
    async with boot(right_arm_instances=1) as h:
        holder = publish.MeasuredPoses(ManualClock())
        arm = device_on(h, RIGHT_ARM)
        async with running_drain(
            lambda token: publish.drain_pose_states(
                h.node_runner, right_arm_pose_states, holder, "right", token
            )
        ):
            await h.mocks.deps.right_arm[0].pose_states.publish(
                right_arm_pose_states.Message(
                    timestamp=1.0,
                    frame=ROBOT_FRAME,
                    position=[0.1, 0.2, 0.3],
                    orientation=[0.0, 0.0, 0.0, 1.0],
                )
            )
            await eventually(
                lambda: holder.fresh(arm, 10.0) is not None, message="the first pose"
            )
            await h.mocks.deps.right_arm[0].pose_states.publish(
                right_arm_pose_states.Message(
                    timestamp=2.0,
                    frame=ROBOT_FRAME,
                    position=[0.4, 0.5, 0.6],
                    orientation=[0.0, 0.0, 0.0, 1.0],
                )
            )
            await eventually(
                lambda: (
                    (pose := holder.fresh(arm, 10.0)) is not None
                    and pose.value.position.position[0] == 0.4
                ),
                message="the newest pose",
            )
            # The measured pose keeps the frame and the time of its report.
            assert holder.fresh(arm, 10.0) == Stamped(
                ROBOT_FRAME, 2.0, pose_at((0.4, 0.5, 0.6))
            )


def test_drain_pose_states_survives_garbage():
    # Kept on a stub: every decodable wire message builds a Pose (the schema
    # carries float lists), so the unusable-pose latch is reachable only
    # through a hand-built message the generated modules cannot produce.
    good = SimpleNamespace(
        timestamp=1.0,
        frame=ROBOT_FRAME,
        position=[0.1, 0.2, 0.3],
        orientation=[0, 0, 0, 1],
    )
    bad = SimpleNamespace(
        timestamp=1.0, frame=ROBOT_FRAME, position=None, orientation=None
    )
    # A pose that names no frame places nowhere.
    frameless = SimpleNamespace(
        timestamp=1.0, frame="", position=[0.9, 0.0, 0.0], orientation=[0, 0, 0, 1]
    )
    # The arm is the key the holder files the pose under.
    producer = "backbone_inst"
    holder = publish.MeasuredPoses(ManualClock())
    token = FakeToken()

    async def run():
        drain = asyncio.create_task(
            publish.drain_pose_states(
                None,
                StubTopic([(producer, bad), (producer, good), (producer, frameless)]),
                holder,
                "right",
                token,
            )
        )
        await asyncio.sleep(0.05)
        token.cancel()
        await asyncio.wait_for(drain, 1.0)

    asyncio.run(run())
    pose = holder.fresh(producer, 10.0)
    assert pose is not None
    assert pose.frame == ROBOT_FRAME
    assert pose.value.position.position[0] == 0.1


# The release burst and the grip stream, pure


class TestReleaseHold:
    # Where the clutch drives the arm, and the measured pose the burst holds.
    TARGET = Setpoint(ROBOT_FRAME, pose_at((0.1, 0.2, 0.3)))
    HELD = Setpoint(ROBOT_FRAME, pose_at((0.4, 0.5, 0.6)))

    def drive(self, hold, now_s):
        return hold.step(target=self.TARGET, held=None, now_s=now_s, writable=True)

    def release(self, hold, held, now_s, *, writable=True):
        return hold.step(target=None, held=held, now_s=now_s, writable=writable)

    def burst(self, hold, times):
        """The values the hold streams at each of `times` with nothing
        driving it."""
        return [self.release(hold, self.HELD, now) for now in times]

    def by_the_rule(self, times):
        """The values a burst whose ticks come at `times` sends: the held
        value for its length, then silence."""
        sent = burst_length(times)
        return [self.HELD] * sent + [None] * (len(times) - sent)

    def test_a_driving_tick_streams_the_target_itself(self):
        hold = publish.ReleaseHold()
        assert self.drive(hold, 10.0) is self.TARGET
        assert not hold.running

    def test_the_burst_sends_until_three_sends_and_a_quarter_second(self):
        times = [k * TICK_S for k in range(40)]
        hold = publish.ReleaseHold()
        self.drive(hold, -TICK_S)
        assert self.burst(hold, times) == self.by_the_rule(times)
        assert not hold.running

    def test_the_burst_at_a_slow_rate_ends_after_three_sends(self):
        period_s = 1 / 3
        times = [k * period_s for k in range(6)]
        hold = publish.ReleaseHold()
        self.drive(hold, -period_s)
        assert burst_length(times) == publish.RELEASE_HOLD_MESSAGES
        assert self.burst(hold, times) == self.by_the_rule(times)

    def test_the_send_at_a_quarter_second_is_the_bursts_last(self):
        times = [0.0, 0.1, 0.2, publish.RELEASE_HOLD_S, 0.3]
        hold = publish.ReleaseHold()
        self.drive(hold, -0.1)
        assert self.burst(hold, times) == self.by_the_rule(times)
        assert self.by_the_rule(times)[3] == self.HELD

    def test_release_without_prior_driving_stays_silent(self):
        hold = publish.ReleaseHold()
        assert self.release(hold, self.HELD, 10.0) is None
        assert not hold.running

    def test_with_nothing_to_hold_no_burst_starts(self):
        # Nothing truthful to freeze on: the follower's pose is unknown.
        hold = publish.ReleaseHold()
        self.drive(hold, 9.9)
        assert self.release(hold, None, 10.0) is None
        assert not hold.running
        # And the edge is consumed: a pose arriving later does not revive it.
        assert self.release(hold, self.HELD, 10.1) is None

    def test_redriving_voids_the_pending_burst(self):
        hold = publish.ReleaseHold()
        self.drive(hold, 0.0)
        assert self.release(hold, self.HELD, TICK_S) == self.HELD
        assert self.drive(hold, 2 * TICK_S) is self.TARGET
        assert not hold.running
        # A fresh burst, counted from the release after the driving.
        times = [(3 + k) * TICK_S for k in range(40)]
        assert self.burst(hold, times) == self.by_the_rule(times)

    def test_a_voided_burst_cannot_resume_from_the_stale_pose(self):
        # Driving again voids the pending burst. With no fresh measured pose
        # at the next release there is nothing to freeze on, so the stream
        # is silent and the earlier burst's pose does not come back.
        hold = publish.ReleaseHold()
        self.drive(hold, 9.9)
        assert self.release(hold, self.HELD, 10.0) == self.HELD
        self.drive(hold, 10.05)
        assert self.release(hold, None, 10.1) is None, (
            "the voided burst resumed streaming a pose the robot may have left"
        )
        assert self.release(hold, self.HELD, 10.15) is None

    def test_the_burst_ends_at_the_tick_that_may_not_send(self):
        hold = publish.ReleaseHold()
        self.drive(hold, 9.9)
        assert self.release(hold, self.HELD, 10.0) == self.HELD
        assert self.release(hold, self.HELD, 10.01, writable=False) is None
        assert not hold.running
        assert self.release(hold, self.HELD, 10.02) is None


BRAVO_ARM = Device("bravo arm")
ALPHA_ARM_PINS = frozenset({Pin(Slot.ARM, ALPHA_ARM)})
BOTH_ARMS = frozenset({ALPHA_ARM, BRAVO_ARM})


class TestGripStream:
    ENGAGED = Engaged("alpha", ALPHA_ARM_PINS, 1)
    LINGERING = Lingering("alpha", ALPHA_ARM_PINS, 1)

    def step(self, stream, phase, now_s, *, target=None, writable=BOTH_ARMS):
        return stream.step(
            phase, target=target, held="held", writable=writable, now_s=now_s
        )

    def test_a_target_goes_to_the_engaged_phases_pin(self):
        stream = publish.GripStream[str](Slot.ARM)
        step = self.step(stream, self.ENGAGED, 0.0, target="target")
        assert step == publish.StreamStep((ALPHA_ARM, "target"), False)

    def test_a_target_with_no_write_access_fails_loudly(self):
        stream = publish.GripStream[str](Slot.ARM)
        with pytest.raises(AssertionError, match="under a write access"):
            self.step(
                stream, self.ENGAGED, 0.0, target="target", writable=frozenset()
            )

    def test_a_target_for_a_phase_not_engaged_fails_loudly(self):
        for phase in (self.LINGERING, Idle()):
            stream = publish.GripStream[str](Slot.ARM)
            with pytest.raises(AssertionError, match="a target drives an engaged"):
                self.step(stream, phase, 0.0, target="target")

    def test_the_burst_goes_to_the_pin_last_driven_and_reports_running(self):
        stream = publish.GripStream[str](Slot.ARM)
        self.step(stream, self.ENGAGED, 0.0, target="target")
        step = self.step(stream, self.LINGERING, TICK_S)
        assert step == publish.StreamStep((ALPHA_ARM, "held"), True)
        # The arm left the slot, or its write access ended: the burst ends at
        # this tick.
        step = self.step(stream, self.LINGERING, 2 * TICK_S, writable={BRAVO_ARM})
        assert step == publish.StreamStep(None, False)

    def test_the_burst_reports_running_through_its_last_value(self):
        stream = publish.GripStream[str](Slot.ARM)
        self.step(stream, self.ENGAGED, -TICK_S, target="target")
        times = [k * TICK_S for k in range(40)]
        steps = [self.step(stream, self.LINGERING, now) for now in times]
        sent = burst_length(times)
        assert steps[:sent] == [publish.StreamStep((ALPHA_ARM, "held"), True)] * sent
        assert steps[sent] == publish.StreamStep(None, False)

    def test_a_target_to_another_pin_while_the_burst_runs_fails_loudly(self):
        stream = publish.GripStream[str](Slot.ARM)
        self.step(stream, self.ENGAGED, 0.0, target="target")
        self.step(stream, self.LINGERING, TICK_S)
        on_bravo = Engaged("bravo", frozenset({Pin(Slot.ARM, BRAVO_ARM)}), 2)
        with pytest.raises(AssertionError, match="the burst goes to the pin last"):
            self.step(stream, on_bravo, 2 * TICK_S, target="target")

    def test_a_phase_with_no_pin_on_the_slot_sends_nothing(self):
        gripper_only = Engaged("alpha", frozenset({Pin(Slot.GRIPPER, Device("g"))}), 1)
        for phase in (gripper_only, Idle()):
            stream = publish.GripStream[str](Slot.ARM)
            assert self.step(stream, phase, 0.0) == publish.StreamStep(None, False)


# Takes, interruptions and bursts, on the wire


async def test_a_squeeze_with_nothing_linked_or_no_fresh_pose_takes_nothing():
    async with boot_clocked(**ONE_ROBOT) as h:
        clock = ManualClock()
        log = []
        driver = wire_driver(h, "backbone_inst", clock=clock, log=log)
        session = ScriptedHeadset(clock)
        # The left hand has nothing linked; the right hand has an arm with no
        # measured pose.
        session.press(left=(False, False, True), right=(False, False, True))
        measured = publish.MeasuredPoses(clock)
        robots = robots_of(h)
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots, Hand.LEFT),
            pose_stream(h, clock, driver, session, measured, robots, Hand.RIGHT),
            period=TICK_S,
        ) as step:
            await step(5)
            assert log == []
            # The arm reports: the right hand's squeeze takes the robot.
            measured.set(device_on(h, RIGHT_ARM), reported(POSE))
            await take(step, driver)
            assert log == [("take", "backbone_inst"), ("stop", "backbone_inst")]


async def test_a_squeeze_on_another_robot_in_the_burst_takes_it_once_the_burst_ends():
    async with boot_clocked(**TWO_ROBOTS) as h:
        clock = ManualClock()
        log = []
        driver = wire_driver(h, "alpha", "bravo", clock=clock, log=log)
        robots = robots_of(h)
        measured = publish.MeasuredPoses(clock)
        poses = dict.fromkeys(robots.arms(Hand.RIGHT).devices, POSE)
        session = ScriptedHeadset(clock)
        session.press(right=(False, False, True))
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots),
            period=TICK_S,
        ) as step:
            tick = reporting(step, measured, poses)
            await take(tick, driver, "alpha")
            await tick()
            # Release, choose bravo and squeeze again inside alpha's burst.
            session.press(right=(False, False, False))
            await tick()
            assert robots.choose("bravo")
            await tick()
            session.press(right=(False, False, True))
            # Alpha keeps its hold until its burst ends.
            for _ in range(WIRE_TICKS):
                if not isinstance(driver.world.grips.right.phase, Lingering):
                    break
                assert driver.world.robot("alpha").hold is not None
                assert log == [("take", "alpha"), ("stop", "alpha")]
                await tick()
            await take(tick, driver, "bravo")
        assert driver.world.robot("alpha").hold is None
        await released(log, "alpha")


async def a_take_interrupted_by(change) -> tuple[list, Driver]:
    """A squeeze on alpha whose take answers only once `change(robots,
    session)` ran and a tick read it: the calls the driver made, and the
    driver."""
    async with boot_clocked(**TWO_ROBOTS) as h:
        clock = ManualClock()
        log = []
        calls = FakeCalls(log)
        driver = wire_driver(h, "alpha", "bravo", clock=clock, log=log, calls=calls)
        takes = calls.takes_on_cue()
        robots = robots_of(h)
        assert robots.choose("alpha")
        measured = publish.MeasuredPoses(clock)
        for arm in robots.arms(Hand.RIGHT).devices:
            measured.set(arm, reported(POSE))
        session = ScriptedHeadset(clock)
        session.press(right=(False, False, True))
        async with parked(
            clock,
            pose_stream(h, clock, driver, session, measured, robots),
            period=TICK_S,
        ) as step:
            await step()
            assert takes.unanswered() == [0]
            change(robots, session)
            # A tick reads the change before the take answers.
            await step()
            takes.answer(0, AGREED)
            await settle()
        return log, driver


async def test_a_robot_chosen_during_the_take_stops_nothing_and_releases_the_lease():
    log, driver = await a_take_interrupted_by(
        lambda robots, _session: robots.choose("bravo")
    )
    assert log == [("take", "alpha"), ("release", "alpha")]
    assert driver.world.robot("alpha").hold is None


async def test_a_frame_lost_during_the_take_stops_nothing_and_releases_the_lease():
    log, driver = await a_take_interrupted_by(lambda _robots, session: session.press())
    assert log == [("take", "alpha"), ("release", "alpha")]
    assert driver.world.robot("alpha").hold is None


# The order of a stream's step and its send, with no wire


@dataclass
class Unwired:
    """The right hand's pose stream on a slot with no wire, ticked by the
    test: the driver, its calls in one log, the slots, the robots on them and
    the session."""

    driver: Driver
    log: list
    arm: NoWireSlot
    gripper: NoWireSlot
    robots: LinkedRobots
    session: ScriptedHeadset
    clock: ManualClock
    measured: publish.MeasuredPoses

    def stream(self):
        """The stream, as a function of a cancellation token."""
        tick = publish.pose_tick(
            topic_module=self.arm,
            handedness=Hand.RIGHT,
            driver=self.driver,
            clutch=HandClutch(1.0),
            session=self.session,
            measured=self.measured,
            robots=self.robots,
            settings=SETTINGS,
            clock=self.clock,
            timestamp_s=lambda: 0.0,
        )
        return lambda token: publish.run_stream(
            None, self.arm, TICK_S, "right arm", token, tick, self.clock
        )

    async def tick(self):
        """One tick of the stream, with the arm's pose reported first."""
        self.measured.set(ALPHA_ARM, reported(POSE))
        await self.clock.advance(TICK_S)

    def positions(self) -> list:
        """The position of each setpoint sent, in order."""
        return [fields[2] for _device, fields in self.arm.publisher.sent]


def unwired() -> Unwired:
    clock = ManualClock()
    log = []
    session = ScriptedHeadset(clock)
    session.press(right=(False, False, True))
    arm, gripper = NoWireSlot(("alpha", ALPHA_ARM)), NoWireSlot()
    robots = LinkedRobots(
        None,
        arms={Hand.RIGHT: arm},
        grippers={Hand.RIGHT: gripper},
        base=NoWireSlot(),
    )
    return Unwired(
        scripted_driver("alpha", clock=clock, log=log),
        log,
        arm,
        gripper,
        robots,
        session,
        clock,
        publish.MeasuredPoses(clock),
    )


async def test_a_robot_that_joins_and_is_rolled_back_costs_the_driven_one_no_setpoint():
    """The gripper of bravo is linked to the running headset, the link of its
    arm is refused, and the gripper goes again."""
    r = unwired()
    async with running(r.stream()):
        await r.tick()
        await r.tick()
        engaged = r.driver.world.grips.right.phase
        asked = list(r.log)
        bravo = ("bravo", Device("bravo gripper"))
        for joined, names in (((bravo,), ["alpha", "bravo"]), ((), ["alpha"])):
            r.gripper.set_devices(*joined)
            assert r.robots.names() == names
            for _ in range(HELD_TICKS):
                before = len(r.arm.publisher.sent)
                await r.tick()
                assert len(r.arm.publisher.sent) == before + 1
            assert r.driver.world.grips.right.phase == engaged
        assert r.log == asked
        assert {device for device, _fields in r.arm.publisher.sent} == {ALPHA_ARM}


async def test_the_write_access_goes_back_after_the_last_burst_values_send_returned():
    r = unwired()
    async with running(r.stream()):
        # The squeeze takes the robot, and the next tick drives it.
        await r.tick()
        await r.tick()
        assert len(r.arm.publisher.sent) == 1
        asked = list(r.log)
        r.session.press(right=(False, False, False))
        # Tick the burst up to its last value.
        burst_times = []
        for _ in range(WIRE_TICKS):
            burst_times.append(r.clock.monotonic() + TICK_S)
            if ends_the_burst(burst_times):
                break
            await r.tick()
        # The burst's last value goes out, and its send waits.
        r.arm.publisher.gate.clear()
        await r.tick()
        assert len(r.arm.publisher.sent) == 1 + len(burst_times)
        assert r.log == asked
        r.arm.publisher.gate.set()
        await settle()
        assert r.log == asked
        # The next tick drops the grip: its write access goes back, and then
        # the lease.
        await r.tick()
        await settle()
        assert r.log == [*asked, ("give_back", ALPHA_ARM.name), ("release", "alpha")]


async def test_a_let_go_inside_a_send_still_gets_its_burst():
    r = unwired()
    async with running(r.stream()):
        await r.tick()
        await r.tick()
        # The hand moves away, and that tick's send waits.
        r.session.press(pose=pose_at((0.3, 0.0, 0.0)), right=(False, False, True))
        r.arm.publisher.gate.clear()
        await r.tick()
        r.driver.fleet_changed(fleet_view(["alpha"], halted_by=HALTER))
        r.arm.publisher.gate.set()
        await settle()
        await r.tick()
    # The tick after the let-go sends the measured pose to the pin.
    assert r.positions()[-2:] == [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert r.arm.publisher.sent[-1][0] == ALPHA_ARM


async def test_a_squeeze_held_as_the_simulation_goes_back_anchors_on_the_next_pose(
    monkeypatch,
):
    r = unwired()
    async with running(r.stream()):
        await r.tick()
        await r.tick()
        r.session.press(pose=pose_at((0.3, 0.0, 0.0)), right=(False, False, True))
        await r.tick()
        monkeypatch.setattr(r.clock, "steps_back", lambda: 1)
        await r.tick()
    assert r.positions() == [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]


async def test_a_burst_ends_as_the_simulation_goes_back(monkeypatch):
    r = unwired()
    async with running(r.stream()):
        await r.tick()
        await r.tick()
        r.session.press(right=(False, False, False))
        await r.tick()
        assert isinstance(r.driver.world.grips.right.phase, Lingering)
        sent = len(r.arm.publisher.sent)
        monkeypatch.setattr(r.clock, "steps_back", lambda: 1)
        await r.tick()
        await r.tick()
        assert len(r.arm.publisher.sent) == sent
        assert r.driver.world.robot("alpha").hold is None
