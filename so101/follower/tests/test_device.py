import asyncio
import itertools
import threading
import time

import pytest
from conftest import FakeHardware, wait_for
from so101.staleness import COMMAND_SILENCE_LIMIT_S
from so101.units import GRIPPER_NAME, JOINT_NAMES, MOTOR_NAMES

from so101_follower import __main__ as main_mod
from so101_follower.device import DeviceLoop
from so101_follower.health import HEALTH_RATE_HZ


def make_loop(hardware):
    loop = DeviceLoop(hardware, control_rate_hz=200, on_capture=lambda sample: None)
    # The production cadence is a constant; tests exercise the loop logic at
    # a fast equivalent so misses resolve in milliseconds.
    loop._health_period_s = 0.02
    return loop


# The launchers' control rate.
CONTROL_RATE_HZ = 60
PERIOD_S = 1.0 / CONTROL_RATE_HZ
# How much later than its step each target of a stream arrives, over and over.
JITTER_S = (0.0, 0.003, 0.001, 0.004, 0.0, 0.004, 0.002)


class TimedHardware(FakeHardware):
    """A bus on virtual time: a position read takes `read_s`, and each write
    and read keeps when it came."""

    def __init__(self, virtual_time, read_s=0.004):
        super().__init__()
        self._time = virtual_time
        self.read_s = read_s
        self.writes = []
        self.read_times = []
        self.health_times = []

    def write_goals(self, goals_by_motor):
        self.writes.append((self._time.now_s, dict(goals_by_motor)))

    def read_positions(self):
        self.read_times.append(self._time.now_s)
        self._time.pass_until(self._time.now_s + self.read_s)
        return super().read_positions()

    def read_health(self):
        self.health_times.append(self._time.now_s)
        return super().read_health()


def arm_goals(value):
    return dict.fromkeys(JOINT_NAMES, float(value))


def stream(virtual_time, count, offset_s, send, period_s=PERIOD_S):
    """Schedule `send(k)` for each of `count` steps of a leader that beats on
    its own, the first `offset_s` after a second, and give when each
    comes."""
    start_s = virtual_time.now_s + 1.0 + offset_s
    arrivals = [start_s + k * period_s + JITTER_S[k % len(JITTER_S)] for k in range(count)]
    for k, at_s in enumerate(arrivals):
        virtual_time.at(at_s, lambda k=k: send(k))
    return arrivals


def gaps(times):
    return [later - earlier for earlier, later in itertools.pairwise(times)]


@pytest.mark.parametrize("offset_ms", range(17))
def test_each_step_of_the_leader_reaches_the_bus_once_as_it_arrives(virtual_time, offset_ms):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)

    def send(k):
        loop.submit_gripper_target(float(k))
        loop.submit_arm_target((float(k),) * len(JOINT_NAMES))

    arrivals = stream(virtual_time, 60, offset_ms / 1000, send)
    virtual_time.run(loop, until_s=arrivals[-1] + PERIOD_S)
    written_s, written = zip(*hardware.writes, strict=True)
    assert list(written) == [{**arm_goals(k), GRIPPER_NAME: float(k)} for k in range(60)]
    # The first target may arrive while a tick of the idle loop reads, and it
    # waits for that read to end.
    assert arrivals[0] <= written_s[0] <= arrivals[0] + hardware.read_s
    assert list(written_s[1:]) == arrivals[1:]


def test_a_gripper_that_streams_alone_reaches_the_bus_once_as_it_arrives(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    arrivals = stream(virtual_time, 60, 0.0, lambda k: loop.submit_gripper_target(float(k)))
    virtual_time.run(loop, until_s=arrivals[-1] + PERIOD_S)
    assert hardware.writes == [(at_s, {GRIPPER_NAME: float(k)}) for k, at_s in enumerate(arrivals)]


def test_a_gripper_takes_over_the_ticks_once_the_arms_target_is_overdue(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    arm_s = virtual_time.now_s + 1.0
    virtual_time.at(arm_s, lambda: loop.submit_arm_target((1.0,) * len(JOINT_NAMES)))
    # One inside the two periods in which the arm's next target may come, and
    # one after them.
    virtual_time.at(arm_s + 0.010, lambda: loop.submit_gripper_target(10.0))
    virtual_time.at(arm_s + 0.040, lambda: loop.submit_gripper_target(20.0))
    virtual_time.run(loop, until_s=arm_s + 0.045)
    assert hardware.writes == [
        (arm_s, arm_goals(1.0)),
        (pytest.approx(arm_s + 2 * PERIOD_S), {**arm_goals(1.0), GRIPPER_NAME: 10.0}),
        (arm_s + 0.040, {**arm_goals(1.0), GRIPPER_NAME: 20.0}),
    ]


def land_inside_the_tick(loop, virtual_time, at_s, value):
    """Submit `value` for the arm in the loop's first tick from `at_s` on,
    once its wait is over and before it takes the targets."""
    tick_of_the_rate = loop._rate.tick
    waiting = [value]

    def landing():
        tick_of_the_rate()
        if waiting and virtual_time.now_s >= at_s:
            loop.submit_arm_target((waiting.pop(),) * len(JOINT_NAMES))

    loop._rate.tick = landing


def test_a_target_that_lands_in_an_unprompted_tick_is_written_once_until_overdue(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    landing_s = virtual_time.now_s + 1.0
    land_inside_the_tick(loop, virtual_time, landing_s, 1.0)
    virtual_time.run(loop, until_s=landing_s + 4 * PERIOD_S)
    written_s, written = zip(*hardware.writes, strict=True)
    assert written[0] == arm_goals(1.0)
    assert gaps(written_s)[0] == pytest.approx(2 * PERIOD_S)


def test_a_target_that_lands_between_the_wake_and_the_take_is_written_once(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    arrival_s = virtual_time.now_s + 1.0
    virtual_time.at(arrival_s, lambda: loop.submit_arm_target((1.0,) * len(JOINT_NAMES)))
    land_inside_the_tick(loop, virtual_time, arrival_s, 2.0)
    virtual_time.run(loop, until_s=arrival_s + 1.5 * PERIOD_S)
    # Both arrived in one tick: the newest goes out.
    assert hardware.writes == [(arrival_s, arm_goals(2.0))]


def test_a_tick_takes_a_target_with_its_arrival_and_never_between_them(fake_hardware):
    loop = make_loop(fake_hardware)
    # Set once the other thread's tick waits for the lock, or has ended.
    settled = threading.Event()

    class WatchedLock:
        def __init__(self):
            self._lock = threading.Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                settled.set()
                self._lock.acquire()

        def __exit__(self, *_error):
            self._lock.release()

    def write():
        loop._write_fresh_targets()
        settled.set()

    tick = threading.Thread(target=write)
    put = loop._arm_target.put

    def put_as_a_tick_comes(value):
        put(value)
        tick.start()
        assert settled.wait(2.0)

    loop._targets_lock = WatchedLock()
    loop._arm_target.put = put_as_a_tick_comes
    loop.submit_arm_target((1.0,) * len(JOINT_NAMES))
    tick.join(2.0)
    assert fake_hardware.written_goals == [arm_goals(1.0)]
    assert not loop._target_arrived.is_set(), "the arrival went with its target"


def test_the_last_target_is_written_every_period_from_overdue_until_stale(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)

    def send():
        loop.submit_gripper_target(1.0)
        loop.submit_arm_target((1.0,) * len(JOINT_NAMES))

    arrival_s = virtual_time.now_s + 1.0
    virtual_time.at(arrival_s, send)
    virtual_time.run(loop, until_s=arrival_s + 1.0)
    written_s = [at_s for at_s, _ in hardware.writes]
    assert written_s[0] == arrival_s
    assert gaps(written_s) == pytest.approx([2 * PERIOD_S] + [PERIOD_S] * (len(written_s) - 2))
    # Silence is the hold: the writes stop at the silence limit, and the reads
    # go on.
    last_write_s = written_s[-1] - arrival_s
    assert COMMAND_SILENCE_LIMIT_S - 1.5 * PERIOD_S < last_write_s <= COMMAND_SILENCE_LIMIT_S
    assert hardware.read_times[-1] > arrival_s + 1.0 - 1.5 * PERIOD_S


def test_with_no_target_the_loop_ticks_every_period_and_a_late_tick_moves_the_rest(virtual_time):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    slow_read_s = virtual_time.now_s + 10.5 * PERIOD_S
    virtual_time.at(slow_read_s, lambda: setattr(hardware, "read_s", 5 * PERIOD_S))
    virtual_time.at(slow_read_s + PERIOD_S, lambda: setattr(hardware, "read_s", 0.004))
    virtual_time.run(loop, until_s=virtual_time.now_s + 1.0)
    # The read of the bringup and the first tick's come first.
    ticks = gaps(hardware.read_times[2:])
    late = ticks.index(pytest.approx(5 * PERIOD_S))
    assert ticks[:late] + ticks[late + 1 :] == pytest.approx([PERIOD_S] * (len(ticks) - 1))


@pytest.mark.parametrize("leader_hz", [32, 60, 125])
def test_health_is_read_at_its_rate_whatever_rate_the_leader_streams_at(virtual_time, leader_hz):
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=lambda sample: None)
    arrivals = stream(
        virtual_time,
        10 * leader_hz,
        0.0,
        lambda k: loop.submit_arm_target((float(k),) * len(JOINT_NAMES)),
        period_s=1.0 / leader_hz,
    )
    virtual_time.run(loop, until_s=arrivals[-1])
    reads_s = [at_s for at_s in hardware.health_times if at_s >= arrivals[0]]
    assert len(reads_s) == pytest.approx(10 * HEALTH_RATE_HZ, abs=1)
    assert max(gaps(reads_s)) < 1.0 / HEALTH_RATE_HZ + 2.5 * PERIOD_S


def test_a_target_wakes_the_waiting_loop(fake_hardware):
    class TargetsAlone(threading.Event):
        """The wait of a loop whose next tick is never due."""

        def wait(self, timeout=None):
            return super().wait()

    loop = make_loop(fake_hardware)
    loop._target_arrived = TargetsAlone()
    loop.start()
    try:
        loop.submit_arm_target((10.0,) * len(JOINT_NAMES))
        wait_for(lambda: fake_hardware.written_goals == [arm_goals(10.0)])
    finally:
        loop._stop.set()
        loop._target_arrived.set()
        loop.stop()


def test_each_capture_goes_to_the_node_once_in_order_and_a_failed_read_gives_none(virtual_time):
    captures = []
    hardware = TimedHardware(virtual_time)
    loop = DeviceLoop(hardware, CONTROL_RATE_HZ, on_capture=captures.append)
    start_s = virtual_time.now_s
    virtual_time.at(start_s + 0.5, lambda: setattr(hardware, "fail_position_reads", 2))
    virtual_time.run(loop, until_s=start_s + 1.0)
    # Every read but the two that failed captured one sample.
    assert len(captures) == hardware.position_reads - 2
    stamps = [sample.captured_monotonic for sample in captures]
    assert stamps == sorted(set(stamps))


def test_bringup_failure_raises_and_never_reports_ready(fake_hardware):
    fake_hardware.fail_connect = RuntimeError("arm calibration is missing")
    loop = make_loop(fake_hardware)
    with pytest.raises(RuntimeError, match="calibration"):
        loop.start()
    assert not loop.ready()


def test_failed_first_read_fails_bringup_and_releases_the_hardware(fake_hardware):
    fake_hardware.fail_position_reads = 1
    loop = make_loop(fake_hardware)
    with pytest.raises(IOError, match="scripted read failure"):
        loop.start()
    assert not loop.ready()
    # Connect may have enabled torque; a failed launch must release it.
    assert fake_hardware.disconnected


def test_disabled_torque_at_bringup_fails_the_launch(fake_hardware):
    fake_hardware.torque = (True, True, False, True, True, True)
    loop = make_loop(fake_hardware)
    with pytest.raises(RuntimeError, match="torque did not enable at bringup: elbow_flex"):
        loop.start()
    # The port (and whatever torque did enable) is released.
    assert fake_hardware.disconnected


def test_latched_servo_fault_at_bringup_fails_the_launch(fake_hardware):
    fake_hardware.faults = (0, 32, 0, 0, 0, 0)
    loop = make_loop(fake_hardware)
    faulted = r"faults latched at bringup: shoulder_lift \(overload\)"
    with pytest.raises(RuntimeError, match=faulted):
        loop.start()
    assert fake_hardware.disconnected


def test_nonfinite_first_read_fails_bringup(fake_hardware):
    fake_hardware.positions["shoulder_pan"] = float("nan")
    loop = make_loop(fake_hardware)
    with pytest.raises(ValueError, match="non-finite"):
        loop.start()
    # Connect may already have enabled torque, so a refused bringup must
    # still release the arm rather than leave it energised and undriven.
    assert fake_hardware.disconnected


def test_nonfinite_health_at_bringup_fails_the_launch(fake_hardware):
    # The bringup read runs the same finite guard as the loop: a corrupt
    # temperature must not seed the readings that later compare as nominal.
    fake_hardware.temps = (25.0, float("nan"), 25.0, 25.0, 25.0, 25.0)
    loop = make_loop(fake_hardware)
    with pytest.raises(ValueError, match="non-finite"):
        loop.start()
    assert fake_hardware.disconnected


def test_health_only_failure_counts_misses_and_keeps_readings(fake_hardware):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        wait_for(
            lambda: (h := loop.latest_health()) is not None and len(h.temps_c) == 6
        )
        stamp = loop.latest_health().readings_captured_monotonic
        # Only health reads fail; state reads keep succeeding.
        fake_hardware.fail_health_reads = 10_000
        good_temps = fake_hardware.temps
        # Move the hardware's readings somewhere new. Nothing can read them
        # while the tap holds, so a snapshot showing them would mean the node
        # fabricated a read it never made.
        fake_hardware.temps = tuple(t + 11.0 for t in good_temps)
        wait_for(lambda: loop.latest_health().consecutive_missed_reads >= 3)
        held = loop.latest_health()
        # The last good readings stand under their original capture stamp.
        assert held.temps_c == good_temps
        assert held.readings_captured_monotonic == stamp
    finally:
        loop.stop()


def test_nonfinite_health_read_counts_as_missed_not_poison(fake_hardware):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        wait_for(
            lambda: (h := loop.latest_health()) is not None and len(h.temps_c) == 6
        )
        good_loads = fake_hardware.loads
        fake_hardware.loads = (float("nan"), *good_loads[1:])
        # A corrupt reading is a missed read: the last good readings stand
        # and nothing non-finite ever enters a snapshot.
        wait_for(lambda: loop.latest_health().consecutive_missed_reads >= 1)
        held = loop.latest_health()
        assert held.load_fractions == good_loads
    finally:
        loop.stop()


def test_state_only_failure_never_flags_health_silent(fake_hardware):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        wait_for(lambda: loop.latest_health() is not None)
        fake_hardware.fail_position_reads = 10_000
        time.sleep(0.1)
        # State reads failing is state staleness, never health silence.
        assert loop.latest_health().consecutive_missed_reads == 0
    finally:
        loop.stop()


def test_fresh_targets_reach_the_bus(fake_hardware):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        loop.submit_arm_target((10.0, 0.0, -5.0, 0.0, 2.0))
        loop.submit_gripper_target(40.0)
        wait_for(lambda: any(GRIPPER_NAME in g for g in fake_hardware.written_goals))
        merged = fake_hardware.written_goals[-1]
        assert merged[JOINT_NAMES[0]] == 10.0
        assert merged[GRIPPER_NAME] == 40.0
    finally:
        loop.stop()
    assert fake_hardware.disconnected


def test_failed_state_reads_never_fabricate_samples(fake_hardware):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        wait_for(lambda: loop.latest_sample() is not None)
        fake_hardware.fail_position_reads = 10_000_000
        time.sleep(0.02)  # let any in-flight good read land
        before = loop.latest_sample()
        time.sleep(0.1)
        # The last sample stands untouched: no new capture stamp appears
        # while every read fails, so its age is the evidence downstream.
        assert loop.latest_sample().captured_monotonic == before.captured_monotonic
    finally:
        loop.stop()


async def test_bus_watchdog_terminates_after_the_exit_horizon(fake_hardware, monkeypatch):
    loop = make_loop(fake_hardware)
    loop.start()
    try:
        wait_for(lambda: loop.latest_sample() is not None)
        monkeypatch.setattr(main_mod, "_BUS_DEAD_EXIT_S", 0.05)
        monkeypatch.setattr(main_mod, "_BUS_WATCH_PERIOD_S", 0.01)
        fake_hardware.fail_position_reads = 10_000_000
        shutdown_requests = []

        class Token:
            """The real token wakes its waiters; an Event does the same here
            without a poll that could outlast the watchdog it is watching."""

            def __init__(self):
                self.stopped = asyncio.Event()

            def is_cancelled(self):
                return self.stopped.is_set()

            async def cancelled(self):
                await self.stopped.wait()

            def cancel(self):
                shutdown_requests.append(True)
                self.stopped.set()

        token = Token()
        await asyncio.wait_for(
            main_mod._watch_bus(loop, token, token.cancel), 5.0
        )
        # Shutdown is requested, never taken: a hard exit here would skip the
        # hook that releases the arm.
        assert shutdown_requests == [True]
        # The watchdog released the hardware before dying.
        assert fake_hardware.disconnected
    finally:
        loop.stop()


class ScriptedRobot:
    """The lerobot robot surface the follower's reads call, answering one
    fixed observation."""

    def __init__(self, observation):
        self._observation = observation
        self.is_connected = False
        self.is_calibrated = True

    def connect(self, calibrate):
        self.is_connected = True

    def get_observation(self):
        return dict(self._observation)

    def disconnect(self):
        self.is_connected = False


def test_two_channels_naming_one_motor_fail_the_launch(tmp_path):
    from so101_follower.device import LerobotFollower

    follower = LerobotFollower("/dev/null", str(tmp_path), "follower")
    robot = ScriptedRobot(
        {**{f"{motor}.pos": 0.0 for motor in MOTOR_NAMES}, "wrist_flex": 1.0}
    )
    follower._robot = robot
    loop = make_loop(follower)
    with pytest.raises(ValueError, match="two channels name motor wrist_flex"):
        loop.start()
    assert not loop.ready()
    # The refused bringup releases the arm.
    assert not robot.is_connected


def test_lerobot_follower_constructs(tmp_path):
    """The real hardware seam must at least construct: this is the layer no
    fake covers, and a str/Path mismatch here once broke every launch."""
    from so101_follower.device import LerobotFollower

    follower = LerobotFollower(
        device_path="/dev/null",
        calibration_dir=str(tmp_path),
        robot_id="smoke",
    )
    assert set(follower._robot.bus.motors) == {
        "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"
    }
