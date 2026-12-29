import struct
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot_recorder.plan import LinkKind
from lerobot_recorder.recording import (
    GRIPPER_LAYOUT,
    MAX_EPISODE_S,
    MIN_EPISODE_FRAMES,
    Cache,
    CameraFrame,
    GripperSample,
    JointSample,
    LinkLayout,
    NotReady,
    SampleGap,
    SourceSchema,
    capture_schema,
    command_sample,
    decode_color,
    decode_depth,
    decode_images,
    efforts_dim_names,
    position_dim_names,
    sample,
    schema_mismatch,
    state_sample,
    timestamp_to_ns,
    validate_depth_units,
    velocities_dim_names,
)
from tests.support import (
    ARM0,
    GRIP0,
    NOW_NS,
    STALENESS_S,
    arm,
    empty_cache,
    gripper,
    make_plan,
)


def joints(n, timestamp_ns=NOW_NS, velocities=True, efforts=False) -> JointSample:
    return JointSample(
        positions=(0.1,) * n,
        velocities=(0.0,) * n if velocities else (),
        efforts=(0.2,) * n if efforts else (),
        timestamp_ns=timestamp_ns,
    )


def grip(opening=0.5, effort=0.1, timestamp_ns=NOW_NS) -> GripperSample:
    return GripperSample(opening=opening, effort=effort, timestamp_ns=timestamp_ns)


def rgb_frame(w=4, h=2, timestamp_ns=NOW_NS) -> CameraFrame:
    return CameraFrame(
        encoding="rgb8", width=w, height=h, data=bytes(w * h * 3), timestamp_ns=timestamp_ns
    )


def capture(cache, plan, depth_units=()):
    units = None if depth_units is None else list(depth_units)
    return capture_schema(cache, plan, units, NOW_NS, STALENESS_S)


def test_timestamp_to_ns_rejects_pre_epoch_and_non_finite():
    assert timestamp_to_ns(0.0) is None
    assert timestamp_to_ns(-1.0) is None
    # int() raises on these, which would escape as a per-message route error.
    assert timestamp_to_ns(float("nan")) is None
    assert timestamp_to_ns(float("inf")) is None
    assert timestamp_to_ns(float("-inf")) is None
    assert timestamp_to_ns(1.5) == 1_500_000_000


def joint_message(positions, velocities=(), efforts=(), timestamp=1.5):
    return SimpleNamespace(
        timestamp=timestamp, positions=list(positions), velocities=list(velocities), efforts=list(efforts)
    )


def gripper_message(opening=0.5, effort=0.1, timestamp=1.5):
    return SimpleNamespace(timestamp=timestamp, opening=opening, effort=effort)


def test_state_sample_parses_joint_message():
    parsed = state_sample(LinkKind.JOINT, joint_message([1.0, 2.0], velocities=[0.1, 0.2]))
    assert parsed == JointSample(
        positions=(1.0, 2.0), velocities=(0.1, 0.2), efforts=(), timestamp_ns=1_500_000_000
    )
    assert state_sample(LinkKind.JOINT, joint_message([1.0], timestamp=0.0)) is None
    assert state_sample(LinkKind.JOINT, joint_message([float("nan")])) is None
    assert state_sample(LinkKind.JOINT, joint_message([1.0], efforts=[float("inf")])) is None


def test_state_sample_parses_gripper_message():
    parsed = state_sample(LinkKind.GRIPPER, gripper_message(opening=0.7, effort=0.3))
    assert parsed == GripperSample(opening=0.7, effort=0.3, timestamp_ns=1_500_000_000)
    assert state_sample(LinkKind.GRIPPER, gripper_message(opening=float("nan"))) is None
    assert state_sample(LinkKind.GRIPPER, gripper_message(timestamp=-1.0)) is None


def test_schema_locks_layouts_and_derives_names():
    plan = make_plan(arm(), gripper())
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7, efforts=True)
    cache.limbs[GRIP0].measured = grip()
    schema = capture(cache, plan)
    assert schema.layouts == (
        LinkLayout(dims=7, has_velocities=True, has_efforts=True),
        GRIPPER_LAYOUT,
    )
    names = position_dim_names(plan, schema)
    assert names[:2] == ("arm0_j0", "arm0_j1")
    assert names[-1] == "grip0_opening"
    assert len(names) == 8
    assert velocities_dim_names(plan, schema) == names[:7]
    # The gripper's effort dimension carries force, so it is not the
    # opening its state dimension carries.
    assert efforts_dim_names(plan, schema) == (*names[:7], "grip0_effort")


def test_schema_then_sample_roundtrip():
    plan = make_plan(arm(), gripper(), color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7, efforts=True)
    cache.limbs[GRIP0].measured = grip(opening=0.5, effort=0.3)
    cache.color = [rgb_frame()]
    schema = capture(cache, plan)

    row = decode_images(*sample(cache, schema, plan, NOW_NS, STALENESS_S))
    assert row.state.shape == (8,)
    assert row.state.dtype == np.float32
    assert row.state[7] == pytest.approx(0.5)
    # Velocity covers the sources that deliver it; effort adds grip effort.
    assert row.velocities.shape == (7,)
    assert row.efforts.shape == (8,)
    assert row.efforts[7] == pytest.approx(0.3)
    assert row.images["cam0"].shape == (2, 4, 3)


def test_vectors_absent_when_wire_omits_them():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(2, velocities=False)
    schema = capture(cache, plan)
    assert schema.layouts == (LinkLayout(dims=2, has_velocities=False, has_efforts=False),)
    row, _pending = sample(cache, schema, plan, NOW_NS, STALENESS_S)
    assert row.velocities is None
    assert row.efforts is None


def test_gripper_effort_recorded_even_without_arm_efforts():
    plan = make_plan(arm(), gripper())
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    cache.limbs[GRIP0].measured = grip(effort=0.3)
    schema = capture(cache, plan)
    assert efforts_dim_names(plan, schema) == ("grip0_effort",)
    row, _pending = sample(cache, schema, plan, NOW_NS, STALENESS_S)
    assert row.efforts.shape == (1,)
    assert row.efforts[0] == pytest.approx(0.3)


def test_schema_requires_every_link():
    plan = make_plan(arm(), gripper())
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    with pytest.raises(NotReady, match="grip0"):
        capture(cache, plan)


def test_schema_requires_fresh_links():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7, timestamp_ns=NOW_NS - 10_000_000_000)
    with pytest.raises(NotReady, match="stale"):
        capture(cache, plan)


def test_layout_rejects_empty_joints():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = JointSample(positions=(), velocities=(), efforts=(), timestamp_ns=NOW_NS)
    with pytest.raises(NotReady, match="no joints"):
        capture(cache, plan)


def test_layout_rejects_mismatched_vector_lengths():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = JointSample(
        positions=(0.1,) * 7, velocities=(0.0,) * 3, efforts=(), timestamp_ns=NOW_NS
    )
    with pytest.raises(NotReady, match="3 velocities for 7 joints"):
        capture(cache, plan)


def test_schema_requires_fresh_camera():
    plan = make_plan(color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    cache.color = [rgb_frame(timestamp_ns=NOW_NS - 10_000_000_000)]
    with pytest.raises(NotReady, match="no fresh frame"):
        capture(cache, plan)


def test_schema_mismatch_flags_layout_drift():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    locked = capture(cache, plan)
    cache.limbs[ARM0].measured = joints(8)
    assert "changed shape" in schema_mismatch(locked, capture(cache, plan))
    cache.limbs[ARM0].measured = joints(7, velocities=False)
    assert "changed shape" in schema_mismatch(locked, capture(cache, plan))
    cache.limbs[ARM0].measured = joints(7)
    assert schema_mismatch(locked, capture(cache, plan)) is None


def test_sample_tolerates_future_timestamps():
    """Producer/recorder clock skew within the gate must not read as stale:
    a future timestamp ages as zero rather than negative."""
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    schema = capture(cache, plan)
    cache.limbs[ARM0].measured = joints(7, timestamp_ns=NOW_NS + 10_000_000_000)
    row, _pending = sample(cache, schema, plan, NOW_NS, STALENESS_S)
    assert row.state.shape == (7,)


def test_a_sample_from_before_the_clock_stepped_back_is_not_fresh():
    """After the clock steps back, by however little, a source is fresh once
    it samples again: here the link has, and the camera has not."""
    clock = SimpleNamespace(steps_back=0)
    plan = make_plan(color=1)
    cache = Cache.for_plan(plan, lambda: clock.steps_back)
    cache.limbs[ARM0].measured = joints(7)
    cache.color = [rgb_frame()]
    schema = capture(cache, plan)

    clock.steps_back = 1
    cache.limbs[ARM0].measured = replace(joints(7), steps_back=1)
    silent = r"camera cam0 silent \(last sampled before the clock stepped back\)"
    with pytest.raises(SampleGap, match=silent):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)
    with pytest.raises(NotReady, match="camera cam0 has no fresh frame"):
        capture(cache, plan)

    cache.color = [replace(rgb_frame(), steps_back=1)]
    row, _pending = sample(cache, schema, plan, NOW_NS, STALENESS_S)
    assert row.state.shape == (7,)


def test_command_sample_reads_gripper_setpoints_without_effort():
    # Gripper setpoints carry no effort field; the sample must not touch one.
    message = SimpleNamespace(timestamp=NOW_NS / 1e9, opening=0.4)
    s = command_sample(LinkKind.GRIPPER, message)
    assert s.opening == 0.4
    assert s.effort == 0.0


def test_sample_flags_stale_link_by_producer_timestamp():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    schema = capture(cache, plan)
    cache.limbs[ARM0].measured = joints(7, timestamp_ns=NOW_NS - 300_000_000)
    with pytest.raises(SampleGap, match=r"stale \(0\.30s behind\)"):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)


def test_sample_flags_shape_change():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    schema = capture(cache, plan)
    cache.limbs[ARM0].measured = joints(8)
    with pytest.raises(SampleGap, match="carries 8 joints"):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)


def test_sample_flags_dropped_velocities():
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    schema = capture(cache, plan)
    cache.limbs[ARM0].measured = joints(7, velocities=False)
    with pytest.raises(SampleGap, match="dropped velocities"):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)


def test_sample_flags_resolution_change():
    plan = make_plan(color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    cache.color = [rgb_frame(w=4, h=2)]
    schema = capture(cache, plan)
    cache.color = [rgb_frame(w=8, h=2)]
    with pytest.raises(SampleGap, match="resolution"):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)


def test_sample_flags_mjpeg_payload_header_mismatch():
    pytest.importorskip("PIL")
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, format="JPEG")
    plan = make_plan(color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    # Header claims 4x4; the embedded JPEG is 2x2.
    cache.color = [
        CameraFrame(encoding="mjpeg", width=4, height=4, data=buffer.getvalue(), timestamp_ns=NOW_NS)
    ]
    schema = capture(cache, plan)
    with pytest.raises(SampleGap, match="does not match header"):
        decode_images(*sample(cache, schema, plan, NOW_NS, STALENESS_S))


def test_sample_flags_truncated_payload():
    plan = make_plan(color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    cache.color = [rgb_frame()]
    schema = capture(cache, plan)
    cache.color = [
        CameraFrame(encoding="rgb8", width=4, height=2, data=bytes(5), timestamp_ns=NOW_NS)
    ]
    with pytest.raises(SampleGap, match="cam0"):
        decode_images(*sample(cache, schema, plan, NOW_NS, STALENESS_S))


def test_sample_defers_decode_to_decode_images():
    """Camera payloads leave `sample` undecoded (the decode runs off the
    event loop) and `decode_images` fills every image key, depth included."""
    plan = make_plan(rgbd=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(2)
    cache.rgbd_video = [rgb_frame()]
    z16 = np.zeros((2, 4), dtype="<u2")
    cache.rgbd_depth = [
        CameraFrame(encoding="z16", width=4, height=2, data=z16.tobytes(), timestamp_ns=NOW_NS)
    ]
    schema = capture(cache, plan, depth_units=(0.001,))
    row, pending = sample(cache, schema, plan, NOW_NS, STALENESS_S)
    assert row.images == {}
    assert [p.name for p in pending] == ["rgbd0", "rgbd0_depth"]
    decode_images(row, pending)
    assert row.images["rgbd0"].shape == (2, 4, 3)
    assert row.images["rgbd0_depth"].shape == (2, 4, 1)


def make_schema(color=()) -> SourceSchema:
    return SourceSchema(
        layouts=(),
        color_geometry=tuple(color),
        rgbd_geometry=(),
        depth_geometry=(),
        depth_units=(),
    )


def test_schema_mismatch_reports_camera_drift():
    base = make_schema(color=((4, 2),))
    assert schema_mismatch(base, base) is None
    assert "resolution" in schema_mismatch(base, make_schema(color=((8, 2),)))


def test_decode_bgr8_swaps_channels():
    data = bytes([10, 20, 30] * 2)
    frame = CameraFrame(encoding="bgr8", width=2, height=1, data=data, timestamp_ns=NOW_NS)
    rgb = decode_color(frame)
    assert rgb[0, 0].tolist() == [30, 20, 10]


@pytest.mark.parametrize("encoding", ["z16", "nv12"])
def test_decode_color_names_an_unsupported_encoding(encoding):
    frame = CameraFrame(encoding=encoding, width=1, height=1, data=bytes(3), timestamp_ns=NOW_NS)
    with pytest.raises(ValueError, match=f"^unsupported color encoding '{encoding}'$"):
        decode_color(frame)


@pytest.mark.parametrize("encoding", ["rgb8", "nv12"])
def test_decode_depth_names_an_unsupported_encoding(encoding):
    frame = CameraFrame(encoding=encoding, width=1, height=1, data=bytes(2), timestamp_ns=NOW_NS)
    with pytest.raises(ValueError, match=f"^unsupported depth encoding '{encoding}'$"):
        decode_depth(frame, 0.001)


def test_decode_depth_scales_to_meters():
    z16 = np.array([[1000, 2000]], dtype="<u2").tobytes()
    frame = CameraFrame(encoding="z16", width=2, height=1, data=z16, timestamp_ns=NOW_NS)
    meters = decode_depth(frame, 0.001)
    assert meters.shape == (1, 2, 1)
    assert meters.dtype == np.float32
    assert meters[0, 0, 0] == pytest.approx(1.0)
    assert meters[0, 1, 0] == pytest.approx(2.0)


def test_yuyv_decodes_grey():
    # Limited-range mid grey: Y=128, U=V=128 -> 1.164384*(128-16) = 130.4.
    frame = CameraFrame(
        encoding="yuyv", width=2, height=1, data=bytes([128, 128, 128, 128]), timestamp_ns=NOW_NS
    )
    rgb = decode_color(frame)
    assert rgb.shape == (1, 2, 3)
    assert np.allclose(rgb, 130, atol=1)


def test_yuyv_range_endpoints():
    # Limited-range black (Y=16) is RGB 0 and reference white (Y=235) is RGB
    # 255; footroom and headroom codes clamp instead of wrapping.
    def decode(y):
        frame = CameraFrame(
            encoding="yuyv", width=2, height=1, data=bytes([y, 128, y, 128]), timestamp_ns=NOW_NS
        )
        return decode_color(frame)

    assert np.array_equal(decode(16), np.zeros((1, 2, 3), dtype=np.uint8))
    assert np.array_equal(decode(235), np.full((1, 2, 3), 255, dtype=np.uint8))
    assert np.array_equal(decode(0), np.zeros((1, 2, 3), dtype=np.uint8))
    assert np.array_equal(decode(255), np.full((1, 2, 3), 255, dtype=np.uint8))


def test_max_episode_cap_stays_within_float32_timestamp_tolerance():
    """The dataset library stores frame timestamps as float32 k/fps and reads
    them back against a 1e-4 s tolerance; rounding first exceeds it past
    2048 s. Every frame up to the cap must stay loadable."""

    def rounding_error(t: float) -> float:
        return abs(struct.unpack("f", struct.pack("f", t))[0] - t)

    for fps in (15, 30, 60):
        assert max(rounding_error(k / fps) for k in range(MAX_EPISODE_S * fps)) < 1e-4
    # 2048.03 s, the first failing 30 fps timestamp the cap stays under.
    assert rounding_error(61441 / 30) > 1e-4


CLOSED = 0.0
PARTLY_OPEN = 0.3


class RecordedGripper:
    """A gripper that a recording samples, on a clock in seconds from the
    start. It measures `PARTLY_OPEN` in every message, whatever it is told."""

    def __init__(self) -> None:
        self.steps_back = 0
        self._plan = make_plan(gripper())
        self._cache = Cache.for_plan(self._plan, lambda: self.steps_back)

    def _sample(self, opening: float, at_s: float) -> GripperSample:
        stamp = NOW_NS + round(at_s * 1e9)
        return replace(grip(opening=opening, timestamp_ns=stamp), steps_back=self.steps_back)

    def measures(self, *at_s: float) -> None:
        for at in at_s:
            self._cache.limbs[GRIP0].measure(self._sample(PARTLY_OPEN, at), STALENESS_S)

    def is_commanded(self, opening: float, at_s: float) -> None:
        self._cache.limbs[GRIP0].command(self._sample(opening, at_s))

    def action(self, at_s: float) -> float:
        """The action of a frame at `at_s`, whose state is the measured
        opening."""
        now_ns = NOW_NS + round(at_s * 1e9)
        schema = capture_schema(self._cache, self._plan, None, now_ns, STALENESS_S)
        row, _pending = sample(self._cache, schema, self._plan, now_ns, STALENESS_S)
        assert row.state.tolist() == pytest.approx([PARTLY_OPEN])
        return pytest.approx(row.action.item())


def every(period_s: float, start_s: float, end_s: float) -> list[float]:
    """The times from `start_s` to `end_s`, both included, `period_s` apart."""
    return [start_s + i * period_s for i in range(round((end_s - start_s) / period_s) + 1)]


def test_the_action_is_the_measured_position_until_the_first_command():
    recorded = RecordedGripper()
    recorded.measures(0.0)
    assert recorded.action(0.0) == PARTLY_OPEN
    recorded.is_commanded(CLOSED, 0.1)
    assert recorded.action(0.1) == CLOSED


def test_the_last_command_stays_the_action_however_old_it_is():
    """A gripper closed around an object measures a partly open position and
    keeps its force, because it still follows its last command. So the action
    says closed for as long as the gripper measures, with no command for ten
    minutes, and until the next command, whoever gives it."""
    recorded = RecordedGripper()
    recorded.measures(0.0)
    recorded.is_commanded(CLOSED, 0.0)
    recorded.measures(*every(0.2, 0.2, 600.0))
    assert recorded.action(600.0) == CLOSED
    recorded.is_commanded(0.8, 600.1)
    assert recorded.action(600.1) == 0.8


def test_a_silence_of_the_measurements_within_the_limit_keeps_the_command():
    recorded = RecordedGripper()
    recorded.measures(0.0)
    recorded.is_commanded(CLOSED, 0.0)
    recorded.measures(STALENESS_S)
    assert recorded.action(STALENESS_S) == CLOSED


def test_a_device_that_was_away_has_forgotten_its_command():
    """The measurements stopped for longer than the staleness limit: a driver
    that restarted holds no command, so its measured position is the action
    until the next one."""
    recorded = RecordedGripper()
    recorded.measures(0.0)
    recorded.is_commanded(CLOSED, 0.0)
    recorded.measures(STALENESS_S + 0.01)
    assert recorded.action(0.3) == PARTLY_OPEN
    recorded.is_commanded(CLOSED, 0.3)
    assert recorded.action(0.3) == CLOSED


def test_a_device_can_forget_a_command_more_than_once():
    recorded = RecordedGripper()
    for start in (0.0, 1.0, 2.0):
        recorded.measures(start)
        assert recorded.action(start) == PARTLY_OPEN
        recorded.is_commanded(CLOSED, start)
        assert recorded.action(start) == CLOSED


def test_a_command_that_the_returned_device_took_stays_the_action():
    """The device came back, took a command at 0.9 s, and its first new
    measurement reached the recorder after that command."""
    recorded = RecordedGripper()
    recorded.measures(0.0)
    recorded.is_commanded(0.8, 0.0)
    recorded.is_commanded(CLOSED, 0.9)
    recorded.measures(1.0)
    assert recorded.action(1.0) == CLOSED


def test_a_command_from_before_the_lapse_that_arrives_late_is_not_the_action():
    """The device lost this command too, although it reached the recorder
    after the first measurement of the returned device."""
    recorded = RecordedGripper()
    recorded.measures(0.0)
    recorded.measures(1.0)
    recorded.is_commanded(CLOSED, 0.1)
    assert recorded.action(1.0) == PARTLY_OPEN


def test_a_step_back_of_the_clock_forgets_the_command_from_before_it():
    """A simulation that starts again steps its clock back, by however little,
    and its robot holds no command. The stamps on both sides of the step do not
    compare, so a command from after it counts whatever its stamp says."""
    recorded = RecordedGripper()
    recorded.measures(1.0)
    recorded.is_commanded(CLOSED, 1.0)
    recorded.steps_back = 1
    recorded.measures(0.99)
    assert recorded.action(1.0) == PARTLY_OPEN
    recorded.is_commanded(CLOSED, 0.99)
    assert recorded.action(1.0) == CLOSED


def test_a_command_forgotten_at_a_step_back_stays_forgotten():
    """A later lapse is on the other side of the step than the command."""
    recorded = RecordedGripper()
    recorded.measures(1.0)
    recorded.is_commanded(CLOSED, 1.0)
    recorded.steps_back = 1
    recorded.measures(0.0, 5.0)
    assert recorded.action(5.0) == PARTLY_OPEN


def test_a_command_never_changes_what_the_dataset_holds():
    """The optional vectors of a setpoint, which its state may lack, are not
    recorded: the first command of a session is no change of shape."""
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7, velocities=False)
    without_command = capture(cache, plan)
    cache.limbs[ARM0].command(
        replace(joints(7, velocities=True, efforts=True), positions=(0.9,) * 7)
    )
    assert capture(cache, plan) == without_command
    row, _pending = sample(cache, without_command, plan, NOW_NS, STALENESS_S)
    assert row.state.tolist() == pytest.approx([0.1] * 7)
    assert row.action.tolist() == pytest.approx([0.9] * 7)


def test_a_command_of_another_joint_count_than_the_measurement_is_refused():
    """The state and the action share the dataset's columns."""
    plan = make_plan()
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(7)
    schema = capture(cache, plan)
    cache.limbs[ARM0].command(joints(6))
    refusal = r"link arm0 \(arm0_inst/arm\) is commanded 6 joints and measures 7"
    with pytest.raises(NotReady, match=refusal):
        capture(cache, plan)
    with pytest.raises(SampleGap, match=refusal):
        sample(cache, schema, plan, NOW_NS, STALENESS_S)


def test_unusable_depth_units_are_rejected_where_they_enter():
    """Every depth sample is scaled by its unit, so an unusable one would
    encode a whole dataset of meaningless metres."""
    plan = make_plan(rgbd=1)
    for unit in (0.0, -0.001, float("nan"), float("inf")):
        with pytest.raises(NotReady, match="depth_unit"):
            validate_depth_units(plan, [unit])
    validate_depth_units(plan, [0.001])


def test_a_probe_before_creation_needs_no_depth_units():
    """A pre-creation liveness probe has no polled units; fabricating some
    would refuse the goal blaming a camera for a number it never sent."""
    plan = make_plan(rgbd=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(2)
    cache.rgbd_video = [rgb_frame()]
    cache.rgbd_depth = [rgb_frame()]
    assert capture(cache, plan, depth_units=None).depth_units == ()
    assert capture(cache, plan, depth_units=(0.001,)).depth_units == (0.001,)


def test_schema_rejects_degenerate_camera_geometry():
    plan = make_plan(color=1)
    cache = empty_cache(plan)
    cache.limbs[ARM0].measured = joints(2)
    cache.color = [CameraFrame(encoding="rgb8", width=0, height=0, data=b"", timestamp_ns=NOW_NS)]
    with pytest.raises(NotReady, match="0x0"):
        capture(cache, plan)


def test_the_minimum_frame_count_clears_the_librarys_stats_fork():
    # MIN_EPISODE_FRAMES keeps every saved episode on one side of the
    # library's two-sample stats fork, which otherwise writes integer columns
    # as int64 below it and float64 at or above it, and a dataset cannot hold
    # both. Pinned against the library so this fails if it moves the fork.
    # The depth encoder sets the floor above the fork; test_sink_integration
    # pins that reason.
    from lerobot.datasets.compute_stats import get_feature_stats

    def min_dtype(rows: int):
        column = np.arange(rows, dtype=np.int64).reshape(rows, 1)
        return get_feature_stats(column, axis=0, keepdims=True)["min"].dtype

    assert min_dtype(1) != min_dtype(2)
    # Every length the guard admits agrees with every other one.
    assert min_dtype(MIN_EPISODE_FRAMES) == min_dtype(2)
    assert min_dtype(MIN_EPISODE_FRAMES) == min_dtype(MIN_EPISODE_FRAMES + 8)
