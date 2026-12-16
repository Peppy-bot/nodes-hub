import pytest
from conftest import wait_for
from so101.units import MOTOR_NAMES

from so101_leader.device import DeviceLoop


def test_the_loop_ticks_once_per_step_of_the_machines_clock_at_the_read_rate(
    fake_hardware, held_wall_clock
):
    loop = DeviceLoop(fake_hardware, read_rate_hz=200, on_capture=lambda sample: None)
    loop.start()
    try:
        assert held_wall_clock.period_s == pytest.approx(1.0 / 200)
        wait_for(lambda: held_wall_clock.waits == 1)
        reads = fake_hardware.position_reads
        held_wall_clock.release(3)
        wait_for(lambda: held_wall_clock.waits == 4)
        assert fake_hardware.position_reads == reads + 3
    finally:
        held_wall_clock.let_go()
        loop.stop()


def test_bringup_failure_raises(fake_hardware):
    fake_hardware.fail_connect = RuntimeError("leader arm is not calibrated")
    loop = DeviceLoop(fake_hardware, read_rate_hz=200, on_capture=lambda sample: None)
    with pytest.raises(RuntimeError, match="not calibrated"):
        loop.start()


def test_each_capture_goes_to_the_node_once_in_order_and_a_failed_read_gives_none(
    fake_hardware, held_wall_clock
):
    captures = []
    loop = DeviceLoop(fake_hardware, read_rate_hz=200, on_capture=captures.append)
    loop.start()
    try:
        wait_for(lambda: held_wall_clock.waits == 1)
        held_wall_clock.release(2)
        wait_for(lambda: held_wall_clock.waits == 3)
        fake_hardware.fail_reads = 2
        held_wall_clock.release(2)
        wait_for(lambda: held_wall_clock.waits == 5)
        # Every read but the two that failed captured one sample.
        assert len(captures) == fake_hardware.position_reads - 2
        stamps = [sample.captured_monotonic for sample in captures]
        assert stamps == sorted(set(stamps))
    finally:
        held_wall_clock.let_go()
        loop.stop()
    assert fake_hardware.disconnected


def test_sample_carries_device_units(fake_hardware):
    fake_hardware.positions = {
        "shoulder_pan": 10.0,
        "shoulder_lift": -20.0,
        "elbow_flex": 30.0,
        "wrist_flex": 0.0,
        "wrist_roll": 5.0,
        "gripper": 42.0,
    }
    captures = []
    loop = DeviceLoop(fake_hardware, read_rate_hz=200, on_capture=captures.append)
    loop.start()
    try:
        wait_for(lambda: captures)
        sample = captures[0]
        assert sample.positions_deg == (10.0, -20.0, 30.0, 0.0, 5.0)
        assert sample.gripper_percent == 42.0
    finally:
        loop.stop()


def test_unplugged_leader_reconnects_and_streams_again(fake_hardware, monkeypatch):
    from so101_leader import device as device_mod

    # Reconnect waits out a short window, so the test sees the recovery.
    monkeypatch.setattr(device_mod, "RECONNECT_AFTER_S", 0.15)
    monkeypatch.setattr(device_mod, "RECONNECT_BACKOFF_S", 0.02)
    captures = []
    loop = DeviceLoop(fake_hardware, read_rate_hz=200, on_capture=captures.append)
    loop.start()
    try:
        wait_for(lambda: captures)
        fake_hardware.dead_until_reconnect = True
        # The device thread reconnects on its own; samples flow again.
        wait_for(lambda: fake_hardware.connect_count >= 2)
        reconnected_at = len(captures)
        wait_for(lambda: len(captures) > reconnected_at)
    finally:
        loop.stop()


def test_lerobot_leader_rebuilds_a_stale_teleop_before_reconnecting(tmp_path):
    from so101_leader.device import LerobotLeader

    leader = LerobotLeader("/dev/null", str(tmp_path), "leader")
    # A dead fd leaves lerobot's connected flag standing; the wrapper must
    # hand connect a fresh instance instead of tripping the guard.
    leader._teleop.bus.port_handler.is_open = True
    assert leader._fresh_teleop() is not leader._teleop
    leader._teleop.bus.port_handler.is_open = False
    assert leader._fresh_teleop() is leader._teleop


class ScriptedTeleop:
    """The lerobot teleop surface the leader calls, answering one fixed
    action."""

    def __init__(self, action):
        self._action = action
        self.is_connected = False
        self.is_calibrated = True

    def connect(self, calibrate):
        self.is_connected = True

    def get_action(self):
        return dict(self._action)

    def disconnect(self):
        self.is_connected = False


def test_two_channels_naming_one_motor_fail_the_launch(tmp_path):
    from so101_leader.device import LerobotLeader

    leader = LerobotLeader("/dev/null", str(tmp_path), "leader")
    teleop = ScriptedTeleop(
        {**{f"{motor}.pos": 0.0 for motor in MOTOR_NAMES}, "wrist_flex": 1.0}
    )
    leader._teleop = teleop
    loop = DeviceLoop(leader, read_rate_hz=200, on_capture=lambda sample: None)
    with pytest.raises(ValueError, match="two channels name motor wrist_flex"):
        loop.start()
    assert not loop.ready()
    # The refused bringup releases the bus.
    assert not teleop.is_connected


def test_lerobot_leader_constructs(tmp_path):
    """The real hardware seam must at least construct: this is the layer no
    fake covers, and a str/Path mismatch here once broke every launch."""
    from so101_leader.device import LerobotLeader

    leader = LerobotLeader(
        device_path="/dev/null", calibration_dir=str(tmp_path), teleop_id="smoke"
    )
    assert "gripper" in leader._teleop.bus.motors
