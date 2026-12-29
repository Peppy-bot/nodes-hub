import math
import random

import pytest
from conftest import (
    FOLLOWER_STALE_TIMEOUT_S,
    HALTED,
    LEADING,
    MEASURED,
    WIDE_LIMITS,
    WIDE_REACH,
    FakeKinematics,
    RestartingClock,
    gripper_step,
    make_config,
    make_coordinator,
)
from control_core_py_testing.clock import ManualClock
from path_timing_py import JointTrajectory
from peppylib.testing import MockTurns
from so101.staleness import COMMAND_SILENCE_LIMIT_S

from so101_backbone import limits as limits_mod
from so101_backbone.coordinator import (
    CLOCK_WENT_BACK,
    FOLLOWER_SILENT,
    GRIPPER_STILL_BAND,
    GRIPPER_STILL_WINDOW_S,
    NO_CONTACT_CHECK_M,
    PUBLISH_FAILED,
    PlanFailure,
    StillRun,
    JointSettle,
    PoseSettle,
    Coordinator,
    UnstartedGoal,
)
from so101_backbone.failures import FailureKind
from so101_backbone.kinematics import Kinematics
from so101_backbone.model import DESCRIPTION, urdf_path
from so101_backbone.params import MAX_FOLLOWER_STALE_TIMEOUT_S, UpstreamMode

# A settle that every measured arm meets: the plan ends at the planned end of
# its trajectory, for the tests of the coordinator that judge nothing else.
ANYWHERE = JointSettle(tolerances_rad=(math.inf,) * 5, timeout_s=0.0)


def plan(start, end, duration_s, velocity_caps):
    """The trajectory of a joint move, its acceleration out of the way."""
    return JointTrajectory.through((start, end), velocity_caps, (1e6,) * 5, duration_s)


FAR_TARGET = (1.0, 1.1, 1.2, 1.3, 1.4)

# The control period (s) of the tests' 100 Hz.
PERIOD_S = 0.01


async def tick_until_done(c, clock, adopted) -> None:
    """Tick `c` once a control period on `clock`, the follower reporting
    MEASURED and receiving each setpoint, until the plan `adopted` is done,
    within 2 s of the clock."""
    while not adopted.done.is_set():
        c.measured_joints.set(MEASURED)  # the live follower keeps streaming
        sample = c.arm_tick(clock.monotonic())
        if sample is not None:
            c.arm_published(True, sample)
        assert await clock.advance(PERIOD_S) < 2.0


def adopt_gripper(c, target, settle_timeout_s=5.0):
    """Adopt a gripper plan to `target` on `c` which waits up to
    `settle_timeout_s` past the planned end of its ramp for the jaws to stand
    still. Under the transparent rate the tests run at the first sample lands
    the command on the target, and the next tick is the planned end."""
    return c.adopt_gripper_plan(target, settle_timeout_s, c.gripper_anchor())


def test_silence_publishes_nothing(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    assert c.arm_tick(0.0) is None
    assert c.gripper_tick(0.0) is None


def test_stream_passes_the_leader_target_through_unmodified(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    # Under the limits the governed step IS the leader's tuple, the same
    # object: no walk, no arithmetic residue.
    assert c.arm_tick(0.0) is FAR_TARGET


def test_stream_without_measured_state_stays_silent(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(0.0) is None


async def test_leader_silence_goes_quiet_then_resumes_pass_through(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(clock.monotonic()) is not None
    # The leader's input ages past the deadman gate while the follower keeps
    # reporting.
    await clock.advance(COMMAND_SILENCE_LIMIT_S + PERIOD_S)
    c.measured_joints.set(MEASURED)
    assert c.arm_tick(clock.monotonic()) is None
    # Resume is the reference behavior: the fresh leader value goes through
    # (the governor alone may slow a large re-engage step).
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(clock.monotonic()) is FAR_TARGET


A_POSE = ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("mode", "leader", "target"),
    [(UpstreamMode.JOINTS, "leader_joints", FAR_TARGET), (UpstreamMode.POSE, "leader_pose", A_POSE)],
    ids=["joints", "pose"],
)
async def test_a_limb_drops_its_target_at_the_end_of_its_own_leaders_turn(
    fake_kinematics, mode, leader, target
):
    c = make_coordinator(fake_kinematics, upstream_mode=mode)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.2)
    arm_turns, gripper_turns = MockTurns(), MockTurns()
    leader_arm = getattr(c, leader)
    leader_arm.take(await arm_turns.start("arm_leader"), target)
    c.leader_gripper.take(await gripper_turns.start("gripper_leader"), 0.6)
    led = c.arm_tick(0.0)
    c.arm_published(True, led)
    c.gripper_published(True, c.gripper_tick(0.0))
    assert c.arm_anchor() == led != MEASURED
    assert c.leader_streams_arm() and c.leader_streams_gripper()

    # The follower holds the command it got last, and the next leader leads
    # the arm from where it measures.
    await arm_turns.end()
    assert c.arm_tick(0.01) is None
    assert not c.leader_streams_arm()
    assert c.arm_anchor() == MEASURED
    assert c.gripper_tick(0.01) == 0.6

    leader_arm.take(await arm_turns.start("next_arm_leader"), target)
    await gripper_turns.end()
    assert c.gripper_tick(0.02) is None
    assert not c.leader_streams_gripper()
    assert c.gripper_anchor() == 0.2
    assert c.arm_tick(0.02) == led


@pytest.mark.parametrize("leader", ["leader_joints", "leader_pose", "leader_gripper"])
async def test_a_setpoint_that_comes_after_the_end_of_its_turn_replaces_nothing(leader):
    leader_input = getattr(make_coordinator(), leader)
    turns = MockTurns()
    ended = await turns.start("first")
    leader_input.take(await turns.start("second"), "the second's", wire_timestamp_s=2.0)

    leader_input.take(ended, "the first's", wire_timestamp_s=1.0)

    assert leader_input.fresh(COMMAND_SILENCE_LIMIT_S) == "the second's"
    assert leader_input.wire_timestamp_s == 2.0


async def test_plan_owns_the_arm_and_drops_mid_plan_stream_input(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 0.05, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)

    c.leader_joints.take(LEADING, (9.0,) * 5)  # streamed input during the plan
    await tick_until_done(c, clock, adopted)
    # The plan landed on its end target.
    assert c.arm_anchor() == FAR_TARGET
    # While the goal is still claimed, stream input stays ignored.
    c.leader_joints.take(LEADING, (9.0,) * 5)
    assert c.arm_tick(clock.monotonic()) is None
    c.release_arm()
    # After release the drained mid-plan input is gone; silence until fresh.
    assert c.arm_tick(clock.monotonic()) is None


async def test_abort_freezes_where_the_trajectory_stands(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 10.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    # Run the trajectory five ticks past its start before cutting it, so
    # freezing where it stands is distinguishable from reporting where it
    # began.
    for _ in range(5):
        c.measured_joints.set(MEASURED)
        sample = c.arm_tick(clock.monotonic())
        assert sample is not None
        c.arm_published(True, sample)
        await clock.advance(PERIOD_S)
    c.abort_arm_plan(adopted)
    assert adopted.done.is_set()
    assert adopted.aborted
    # The cut freezes on the sample the trajectory stood at: strictly between
    # where it began and where it was going, not either end.
    assert adopted.frozen is not None
    for stood, began, going in zip(adopted.frozen, MEASURED, FAR_TARGET, strict=True):
        assert began < stood < going


def test_busy_slots_are_single_flight_and_independent(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    assert c.try_claim_arm()
    assert not c.try_claim_arm()
    # The gripper claims independently of the arm.
    assert c.try_claim_gripper()
    assert not c.try_claim_gripper()
    c.release_arm()
    assert c.try_claim_arm()
    c.release_gripper()
    assert c.try_claim_gripper()


def test_gripper_plan_ramps_then_completes_once_the_jaws_stand_still(fake_kinematics):
    c = make_coordinator(fake_kinematics, max_gripper_rate_frac_s=2.0)
    c.measured_gripper.set(0.0)
    assert c.try_claim_gripper()
    # The ramp from 0 to 1 at 2.0/s lands at 0.5 s; the tick after is the
    # planned end.
    adopted = adopt_gripper(c, 1.0)
    # A follower that tracks every command a tick late: 2.0/s at 100 Hz is
    # 0.02 per tick, so the ramp to 1.0 takes 50 ticks, and the plan runs
    # through the 49 before the planned end.
    last = 0.0
    for tick in range(49):
        value = gripper_step(c, last, tick * 0.01)
        assert 0.0 < value - last <= 0.02 + 1e-12
        last = value
        assert not adopted.done.is_set()
    # The command lands with the jaws at 0.98; the next tick finds it on the
    # target, the planned end, with the jaws at 1.0, and they stand still
    # there a window later.
    assert gripper_step(c, last, 0.5) == 1.0
    assert gripper_step(c, 1.0, 0.625) == 1.0
    assert not adopted.done.is_set()
    assert gripper_step(c, 1.0, 0.875) == 1.0
    assert adopted.done.is_set()
    assert adopted.failed is None
    assert adopted.completed_on == 1.0
    assert adopted.still_moving_after_s is None
    c.release_gripper()


def test_a_gripper_plan_owns_the_gripper_through_its_travel(fake_kinematics):
    # Transparent rate: the first sample out is the target itself, while the
    # jaws have not moved yet; the next tick is the planned end.
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    assert gripper_step(c, 1.0, 0.0) == 0.5
    assert not adopted.done.is_set(), "a delivered target sample does not end the plan"
    # The jaws lag: they close 0.05 every 50 ms. All the way the plan keeps
    # the gripper: it commands the target, ignores the leader stream, and
    # holds the busy slot against a second goal.
    for tick in range(1, 10):
        c.leader_gripper.take(LEADING, 1.0)
        assert gripper_step(c, 1.0 - 0.05 * tick, 0.05 * tick) == 0.5
        assert not adopted.done.is_set()
        assert not c.try_claim_gripper()
    # The jaws stand at 0.52 from 0.5 s on: a still window later the plan
    # completes on the delivery of that tick's target.
    assert gripper_step(c, 0.52, 0.5) == 0.5
    assert not adopted.done.is_set()
    assert gripper_step(c, 0.52, 0.75) == 0.5
    assert adopted.done.is_set()
    assert adopted.failed is None
    assert adopted.completed_on == 0.52
    # Until the action layer releases the slot the wire stays silent.
    assert gripper_step(c, 0.5, 1.0) is None
    assert not c.try_claim_gripper()
    c.release_gripper()


def test_a_delivery_farther_than_the_still_band_restarts_the_window(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    # The command lands on the first tick; the jaws stand at 0.6.
    assert gripper_step(c, 0.6, 0.0) == 0.5
    # The next tick is the planned end, where the run starts with the jaws
    # 0.015 closer, farther than the band from where they stood: a delivery
    # a window after the start does not complete the plan.
    moved = 0.6 - GRIPPER_STILL_BAND * 1.5
    assert gripper_step(c, moved, 0.125) == 0.5
    assert gripper_step(c, moved, 0.25) == 0.5
    assert not adopted.done.is_set()
    # A window after the planned end they still stand there: the plan completes.
    assert gripper_step(c, moved, 0.375) == 0.5
    assert adopted.done.is_set()
    assert adopted.completed_on == moved
    c.release_gripper()


def test_a_cached_opening_never_counts_as_still(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    assert gripper_step(c, 0.6, 0.0) == 0.5
    # The planned end, where the run starts on the delivered 0.6.
    assert gripper_step(c, 0.6, 0.25) == 0.5
    # No delivery since: the cached 0.6 stands on the holder, fresh enough
    # to drive the gripper, and is no evidence that the jaws stopped,
    # however long past the window.
    for now in (0.5, 0.75, 1.0):
        assert c.gripper_tick(now) == 0.5
        c.gripper_published(True, 0.5)
        assert not adopted.done.is_set()
    # A fresh delivery within the band completes the plan.
    assert gripper_step(c, 0.6, 1.25) == 0.5
    assert adopted.done.is_set()
    c.release_gripper()


def test_the_settle_timeout_completes_a_plan_whose_jaws_keep_moving(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5, settle_timeout_s=1.0)
    for now, opening in ((0.0, 1.0), (0.5, 0.9), (0.75, 0.8), (1.0, 0.7), (1.25, 0.6)):
        assert gripper_step(c, opening, now) == 0.5
        assert not adopted.done.is_set()
    assert gripper_step(c, 0.55, 1.5) == 0.5
    assert adopted.done.is_set()
    assert adopted.failed is None
    assert adopted.completed_on == 0.55
    assert adopted.still_moving_after_s == 1.0
    c.release_gripper()


def test_a_gripper_an_item_holds_short_of_the_target_completes_where_the_jaws_stopped(
    fake_kinematics
):
    # An item stops the jaws at 0.8 on the way to 0.5: they stand still
    # there, the plan completes, and the opening the item holds them at is
    # what the result reads.
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    assert gripper_step(c, 1.0, 0.0) == 0.5
    assert gripper_step(c, 0.8, 0.25) == 0.5
    assert not adopted.done.is_set()
    assert gripper_step(c, 0.8, 0.5) == 0.5
    assert adopted.done.is_set()
    assert adopted.failed is None
    assert adopted.completed_on == 0.8
    c.release_gripper()


def test_gripper_plan_with_no_travel_completes_once_the_jaws_stand_still(fake_kinematics):
    # The goal names the opening the gripper already holds.
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(0.5)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    # The first tick is the planned end and takes the reference; a delivery
    # a window later completes the plan once that tick's sample is
    # delivered.
    assert gripper_step(c, 0.5, 0.0) == 0.5
    c.measured_gripper.set(0.5)
    assert c.gripper_tick(GRIPPER_STILL_WINDOW_S) == 0.5
    assert not adopted.done.is_set(), "completion waits for delivery"
    c.gripper_published(True, 0.5)
    assert adopted.done.is_set()
    assert adopted.completed_on == 0.5
    c.release_gripper()


def test_a_run_holds_openings_within_the_band_of_one_another():
    run = StillRun.starting(0.8, 0.0)
    jittered = run.extended(0.8 - GRIPPER_STILL_BAND * 0.5, 0.1)
    assert (jittered.low, jittered.high, jittered.since) == (0.8 - GRIPPER_STILL_BAND * 0.5, 0.8, 0.0)
    # An opening within the band of the first but not of the lowest starts
    # a new run: the jaws moved more than the band in all.
    spread = jittered.extended(0.8 + GRIPPER_STILL_BAND * 0.6, 0.2)
    assert (spread.low, spread.high, spread.since) == (0.8 + GRIPPER_STILL_BAND * 0.6,) * 2 + (0.2,)


def test_follower_silence_fails_a_gripper_plan_in_flight(fake_kinematics):
    # A frozen last opening must not pass for a measured one.
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    assert gripper_step(c, 1.0, 0.0) == 0.5
    assert gripper_step(c, 0.6, 0.5) == 0.5
    c.measured_gripper.clear()  # no measured opening left to report
    assert c.gripper_tick(1.0) is None
    assert adopted.done.is_set()
    assert adopted.failed == FOLLOWER_SILENT
    assert adopted.failed.kind is FailureKind.RESOURCE_UNAVAILABLE
    assert adopted.completed_on is None
    c.release_gripper()


def test_publish_failure_fails_a_gripper_plan_in_flight(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_gripper.set(1.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 0.5)
    assert gripper_step(c, 1.0, 0.0) == 0.5
    assert gripper_step(c, 0.6, 0.5) == 0.5
    c.measured_gripper.set(0.6)
    assert c.gripper_tick(0.6) == 0.5
    c.gripper_published(False, None)
    assert adopted.done.is_set()
    assert adopted.failed == PUBLISH_FAILED
    assert adopted.completed_on is None
    c.release_gripper()


def test_pose_mode_streams_through_ik(fake_kinematics):
    c = make_coordinator(fake_kinematics, upstream_mode=UpstreamMode.POSE)
    c.measured_joints.set(MEASURED)
    c.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)))
    stepped = c.arm_tick(0.0)
    assert stepped is not None
    assert fake_kinematics.solve_calls[0][0] == "stream", (
        "the bounded streaming solver serves teleop"
    )
    # A corrupted solver output holds instead of moving somewhere undefined.
    fake_kinematics.corrupted = True
    c.leader_pose.take(LEADING, ((5.0, 5.0, 5.0), (0.0, 0.0, 0.0, 1.0)))
    assert c.arm_tick(0.0) is None


def test_streamed_setpoints_carry_the_leader_capture_stamp_in_both_modes(fake_kinematics):
    # The downstream stamp must name when the leader captured the sample, not
    # when this node relayed it, or the wire hides this hop's latency from the
    # follower. Pose mode reads a different upstream slot than joints mode and
    # must forward the stamp from the one it actually read.
    joints = make_coordinator(fake_kinematics)
    joints.measured_joints.set(MEASURED)
    joints.leader_joints.take(LEADING, FAR_TARGET, wire_timestamp_s=1234.5)
    assert joints.arm_tick(0.0) is not None
    assert joints.arm_tick_stamp_s == 1234.5

    pose = make_coordinator(fake_kinematics, upstream_mode=UpstreamMode.POSE)
    pose.measured_joints.set(MEASURED)
    pose.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)), wire_timestamp_s=99.5)
    assert pose.arm_tick(0.0) is not None
    assert pose.arm_tick_stamp_s == 99.5


def test_pose_mode_ik_output_is_rate_stepped_per_joint(fake_kinematics):
    # Near the workspace boundary the streaming solver can flip
    # configurations tick to tick; the stream advances at most one tick's
    # per-joint velocity budget from the anchor toward each solution, and a
    # solution within one step lands exactly.
    c = make_coordinator(
        fake_kinematics, upstream_mode=UpstreamMode.POSE, max_joint_velocity_rad_s=(2.0,) * 5
    )
    c.measured_joints.set(MEASURED)
    c.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)))
    # The scripted solution sits 0.1 above MEASURED per joint; 2.0 rad/s at
    # 100 Hz allows 0.02 per tick.
    stepped = c.arm_tick(0.0)
    assert stepped == pytest.approx(tuple(m + 0.02 for m in MEASURED))
    c.arm_published(True, stepped)
    value = stepped
    for _ in range(10):
        if value == fake_kinematics.solution:
            break
        c.measured_joints.set(MEASURED)
        c.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)))
        value = c.arm_tick(0.0)
        c.arm_published(True, value)
    assert value == fake_kinematics.solution


def test_a_joint_stream_is_clamped_into_the_joint_limits(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set((3.0,) * 5)
    c.leader_joints.take(LEADING, (9.0,) * 5)  # far beyond the 3.1 rad model limit
    assert c.arm_tick(0.0) == (3.1,) * 5


def test_a_joint_stream_steps_at_the_joint_velocity_limits(fake_kinematics):
    # 1 rad/s at the 100 Hz of these tests is 0.01 rad a tick.
    c = make_coordinator(fake_kinematics, max_joint_velocity_rad_s=(1.0,) * 5)
    c.measured_joints.set((0.0,) * 5)
    c.leader_joints.take(LEADING, (0.5, -0.5, 0.0, 0.5, -0.5))
    assert c.arm_tick(0.0) == pytest.approx((0.01, -0.01, 0.0, 0.01, -0.01))


def test_a_joint_stream_within_the_limits_goes_downstream_as_the_same_object(fake_kinematics):
    c = make_coordinator(fake_kinematics, max_joint_velocity_rad_s=(1.0,) * 5)
    c.measured_joints.set((0.0,) * 5)
    within = (0.005, -0.005, 0.0, 0.005, -0.005)
    c.leader_joints.take(LEADING, within)
    assert c.arm_tick(0.0) is within


def test_a_pose_stream_steps_at_the_same_joint_velocity_limits():
    kinematics = FakeKinematics()
    c = make_coordinator(
        kinematics,
        upstream_mode=UpstreamMode.POSE,
        max_joint_velocity_rad_s=(1.0,) * 5,
    )
    c.measured_joints.set((0.0,) * 5)
    kinematics.solution = (0.5,) * 5
    c.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)))
    assert c.arm_tick(0.0) == pytest.approx((0.01,) * 5)


def test_a_pose_stream_is_clamped_into_the_joint_limits():
    kinematics = FakeKinematics()
    c = make_coordinator(kinematics, upstream_mode=UpstreamMode.POSE)
    c.measured_joints.set((3.0,) * 5)
    kinematics.solution = (9.0,) * 5
    c.leader_pose.take(LEADING, ((0.1, 0.0, 0.2), (0.0, 0.0, 0.0, 1.0)))
    assert c.arm_tick(0.0) == (3.1,) * 5


async def test_release_resets_anchors_to_measured(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 0.01, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    await tick_until_done(c, clock, adopted)
    c.release_arm()
    # The goal window may have displaced the arm; the next stream re-engages
    # from measured under the governor, and with transparent caps that is
    # the leader's value straight through.
    displaced = (0.5, 0.5, 0.5, 0.5, 0.5)
    c.measured_joints.set(displaced)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(0.0) is FAR_TARGET


def test_a_held_arm_is_commanded_at_its_hold_until_its_plan_or_release(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    # Claimed and not held, the arm is silent.
    assert c.arm_tick(0.0) is None
    held = (0.1, 0.2, 0.3, 0.4, 0.5)
    c.hold_arm(held)
    # Each tick commands the hold while the follower reports, and none while
    # it is silent.
    assert c.arm_tick(0.01) == held
    c.arm_published(True, held)
    c.measured_joints.clear()
    assert c.arm_tick(0.02) is None
    c.measured_joints.set(MEASURED)
    assert c.arm_tick(0.03) == held
    # The plan installed after it owns the arm.
    adopted = c.adopt_arm_plan(plan(held, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    assert c.arm_tick(0.04) == adopted.profile.start
    c.abort_arm_plan(adopted)
    # The cut plan had started: one tick commands the arm where it stands,
    # and the wire is silent after it.
    assert c.arm_tick(0.05) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(0.06) is None
    c.release_arm()
    # A release ends the hold too.
    assert c.try_claim_arm()
    c.hold_arm(held)
    c.release_arm()
    assert c.try_claim_arm()
    assert c.arm_tick(0.07) is None


@pytest.mark.parametrize("window_s", [FOLLOWER_STALE_TIMEOUT_S, MAX_FOLLOWER_STALE_TIMEOUT_S])
async def test_follower_state_is_fresh_through_the_configured_window_and_stale_past_it(
    fake_kinematics, window_s
):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock, follower_stale_timeout_s=window_s)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.5)
    await clock.advance(window_s)
    assert c.fresh_measured_joints() == MEASURED
    assert c.fresh_measured_gripper() == 0.5
    await clock.advance(1e-9)
    assert c.fresh_measured_joints() is None
    assert c.fresh_measured_gripper() is None


async def test_follower_staleness_silences_the_stream_until_it_returns(fake_kinematics):
    # The liveness window is the config's follower_stale_timeout_s,
    # independent of the control rate.
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(clock.monotonic()) is not None
    await clock.advance(FOLLOWER_STALE_TIMEOUT_S * 1.5)  # the follower goes dark
    c.leader_joints.take(LEADING, FAR_TARGET)
    # No fresh measured state: nothing may be commanded, however live the
    # leader looks.
    assert c.arm_tick(clock.monotonic()) is None
    # The follower returns: the stream resumes as pass-through.
    c.measured_joints.set((0.5,) * 5)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(clock.monotonic()) is FAR_TARGET


async def test_follower_staleness_fails_an_active_arm_plan(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 10.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    assert c.arm_tick(clock.monotonic()) is not None
    await clock.advance(FOLLOWER_STALE_TIMEOUT_S * 1.5)
    assert c.arm_tick(clock.monotonic()) is None
    assert adopted.done.is_set()
    assert adopted.failed == FOLLOWER_SILENT
    c.release_arm()


async def test_follower_staleness_fails_an_active_gripper_plan(fake_kinematics):
    # A binding rate cap keeps the ramp mid-flight while the follower is dark.
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock, max_gripper_rate_frac_s=2.0)
    c.measured_gripper.set(0.0)
    assert c.try_claim_gripper()
    adopted = adopt_gripper(c, 1.0)
    assert c.gripper_tick(clock.monotonic()) is not None
    await clock.advance(FOLLOWER_STALE_TIMEOUT_S * 1.5)
    assert c.gripper_tick(clock.monotonic()) is None
    assert adopted.done.is_set()
    assert adopted.failed == FOLLOWER_SILENT
    c.release_gripper()


def test_publish_failure_fails_the_plan_the_setpoint_came_from(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 10.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    assert c.arm_tick(0.0) is not None
    c.arm_published(False, None)
    assert adopted.done.is_set()
    assert adopted.failed == PUBLISH_FAILED
    c.release_arm()


def test_publish_failure_with_no_plan_touches_nothing(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(0.0) is not None
    # A failed streamed publish has no goal to fail; the plan installed
    # between the tick and the outcome must be untouched.
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 10.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    c.arm_published(False, None)
    assert not adopted.done.is_set()
    assert adopted.failed is None
    c.release_arm()


async def test_final_sample_publish_failure_fails_the_goal(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 0.001, (1000.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    assert c.arm_tick(clock.monotonic()) is not None
    # Past the duration: the endpoint sample.
    final = c.arm_tick(await clock.advance(0.005))
    assert final is not None
    assert not adopted.done.is_set(), "completion must wait for delivery"
    c.arm_published(False, None)
    assert adopted.done.is_set()
    assert adopted.failed == PUBLISH_FAILED
    c.release_arm()


def test_gripper_streams_while_an_arm_plan_runs(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.0)
    assert c.try_claim_arm()
    c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 10.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    c.arm_tick(0.0)
    # The operator can still work the gripper during a long arm move.
    c.leader_gripper.take(LEADING, 1.0)
    assert c.gripper_tick(0.0) is not None


def test_streamed_publish_failure_resets_the_anchor(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(0.0) is not None
    # The step never reached the follower: the governor must measure its
    # next step from delivered state (here: none), and the retry is still
    # the leader's value under transparent caps.
    c.arm_published(False, None)
    c.leader_joints.take(LEADING, FAR_TARGET)
    assert c.arm_tick(0.0) is FAR_TARGET


def test_streamed_gripper_publish_failure_resets_the_anchor(fake_kinematics):
    c = make_coordinator(fake_kinematics, max_gripper_rate_frac_s=2.0)
    c.measured_gripper.set(0.0)
    c.leader_gripper.take(LEADING, 1.0)
    assert c.gripper_tick(0.0) is not None
    c.gripper_published(False, None)
    c.leader_gripper.take(LEADING, 1.0)
    # Undelivered: the rate cap re-steps from measured, not from the step
    # nobody received.
    retried = c.gripper_tick(0.0)
    assert retried <= 0.02 + 1e-12


def test_admission_during_a_doomed_publish_anchors_on_delivered_state(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.leader_joints.take(LEADING, FAR_TARGET)
    stepped = c.arm_tick(0.0)
    assert stepped is not None
    # The publish is in flight when a goal is admitted: the anchor must be
    # what the follower last received (here: nothing delivered yet, so the
    # measured position), never the undelivered step.
    anchor = c.arm_anchor()
    assert anchor == MEASURED
    profile = plan(anchor, FAR_TARGET, 1.0, (100.0,) * 5)
    assert profile.start == MEASURED
    c.arm_published(False, None)


async def test_a_stop_cuts_every_installed_plan_with_its_message_and_names_the_limbs(fake_kinematics):
    clock = ManualClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.0)
    assert c.stop_all("stopped: nothing yet") == []

    assert c.try_claim_arm() and c.try_claim_gripper()
    arm_plan = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    gripper_plan = adopt_gripper(c, 1.0)
    now = clock.monotonic()
    c.arm_published(True, c.arm_tick(now))
    opening = c.gripper_tick(now)
    c.gripper_published(True, opening)

    # The stop comes half a window later, the follower's state still fresh.
    stopped_at = await clock.advance(FOLLOWER_STALE_TIMEOUT_S / 2)
    assert c.stop_all("stopped: the operator asked") == ["arm", "gripper"]

    # Each plan is cut as a cancel cuts it, and carries the stop's message.
    # The arm's cut is sampled at the stop's instant. The arm, whose plan had
    # started, is commanded where it stands once; the gripper's wire goes
    # silent.
    assert arm_plan.stopped == "stopped: the operator asked"
    assert arm_plan.aborted and arm_plan.done.is_set()
    assert arm_plan.frozen == arm_plan.profile.sample(stopped_at - now)
    assert arm_plan.frozen != arm_plan.profile.start
    assert gripper_plan.stopped == "stopped: the operator asked"
    assert gripper_plan.aborted and gripper_plan.done.is_set()
    assert gripper_plan.frozen == opening
    assert c.arm_tick(stopped_at + PERIOD_S) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(stopped_at + 2 * PERIOD_S) is None
    assert c.gripper_tick(stopped_at + PERIOD_S) is None
    # The goals release the slots, as after a cancel; the stop does not.
    assert c.arm_busy


def test_a_clock_that_went_back_fails_every_move_and_holds_the_arm_where_it_stands(
    fake_kinematics,
):
    clock = RestartingClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(1.0)
    assert c.try_claim_arm() and c.try_claim_gripper()
    arm_plan = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    gripper_plan = adopt_gripper(c, 0.5)
    c.arm_published(True, c.arm_tick(0.0))
    gripper_step(c, 1.0, 0.0)

    clock.restart()
    c.start_over()

    assert CLOCK_WENT_BACK.kind is FailureKind.RESOURCE_UNAVAILABLE
    for failed in (arm_plan, gripper_plan):
        assert failed.done.is_set() and failed.failed == CLOCK_WENT_BACK
    # The arm, whose plan had started, is commanded the first joints it
    # measures since, once; the gripper's wire goes silent.
    assert c.arm_tick(PERIOD_S) is None
    c.measured_joints.set(FAR_TARGET)
    assert c.arm_tick(2 * PERIOD_S) == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    assert c.arm_tick(3 * PERIOD_S) is None
    assert c.gripper_tick(PERIOD_S) is None


def test_a_clock_that_went_back_fails_a_move_whose_last_command_has_no_reported_fate(
    fake_kinematics,
):
    clock = RestartingClock()
    c = make_coordinator(fake_kinematics, clock=clock)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.5)
    assert c.try_claim_arm() and c.try_claim_gripper()
    arm_plan = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    gripper_plan = c.adopt_gripper_plan(0.5, settle_timeout_s=0.0, chase_base=0.5)
    c.arm_published(True, c.arm_tick(0.0))
    assert c.arm_tick(1.0) == FAR_TARGET
    assert c.gripper_tick(1.0) == 0.5

    clock.restart()
    assert c.clock_went_back()
    c.start_over()

    assert not c.clock_went_back()
    for failed in (arm_plan, gripper_plan):
        assert failed.done.is_set() and failed.failed == CLOCK_WENT_BACK


def test_a_clock_that_went_back_owes_no_hold_for_a_plan_that_had_not_started(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M)
    c.start_over()
    assert adopted.failed == CLOCK_WENT_BACK
    assert c.arm_tick(0.0) is None


def test_a_streamed_gripper_starts_over_where_it_measures_once_the_clock_went_back(
    fake_kinematics,
):
    c = make_coordinator(fake_kinematics, max_gripper_rate_frac_s=2.0)
    c.leader_gripper.take(LEADING, 0.0)
    assert gripper_step(c, 0.5, 0.0) == pytest.approx(0.48)
    c.start_over()
    assert gripper_step(c, 1.0, PERIOD_S) == pytest.approx(0.98)


def test_a_clock_that_went_back_ends_the_unstarted_arm_goal_and_its_hold(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    goal = UnstartedGoal()
    c.track_unstarted_arm_goal(goal)
    c.hold_arm(MEASURED)
    assert c.arm_tick(0.0) == MEASURED

    c.start_over()

    assert goal.failed == CLOCK_WENT_BACK
    assert c.arm_tick(PERIOD_S) is None
    # The goal has ended: a stop finds nothing to end.
    assert c.stop_all("stopped") == []


def test_a_stop_ends_the_unstarted_arm_goal_once_and_names_the_arm(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    goal = UnstartedGoal()
    c.track_unstarted_arm_goal(goal)

    assert c.stop_all("stopped: first") == ["arm"]
    assert goal.stopped == "stopped: first"
    # A second stop finds the goal ended: it keeps the first stop's message.
    assert c.stop_all("stopped: second") == []
    assert goal.stopped == "stopped: first"


@pytest.mark.parametrize("let_go", ["install", "end", "release"])
def test_an_arm_goal_unstarted_no_more_is_not_stopped(let_go, fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    goal = UnstartedGoal()
    c.track_unstarted_arm_goal(goal)
    if let_go == "install":
        # The installed plan is the goal from here on: the stop cuts it.
        plan_of_it = c.adopt_arm_plan(
            plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M
        )
        assert c.stop_all("stopped") == ["arm"]
        assert plan_of_it.stopped == "stopped"
    elif let_go == "end":
        c.end_unstarted_arm_goal(goal)
        assert c.stop_all("stopped") == []
    else:
        c.release_arm()
        assert c.stop_all("stopped") == []
    assert goal.stopped is None


def arm_settle(tolerances_rad=(0.1,) * 5, timeout_s=2.0) -> JointSettle:
    return JointSettle(tolerances_rad=tolerances_rad, timeout_s=timeout_s)


def test_an_arm_plan_keeps_commanding_its_end_sample_until_the_joints_settle(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M)
    c.arm_published(True, c.arm_tick(0.0))
    # At the planned end the follower still measures the start: the end
    # sample goes out and the plan stays installed.
    c.measured_joints.set(MEASURED)
    assert c.arm_tick(1.0) == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    assert not adopted.done.is_set()
    # Every joint within 0.1 rad: the plan completes on the delivery of this
    # tick's end sample.
    c.measured_joints.set(tuple(t - 0.05 for t in FAR_TARGET))
    assert c.arm_tick(1.5) == FAR_TARGET
    assert not adopted.done.is_set(), "completion waits for delivery"
    c.arm_published(True, FAR_TARGET)
    assert adopted.done.is_set()
    assert adopted.failed is None
    c.release_arm()


def test_an_arm_plan_outside_its_tolerances_at_the_timeout_fails_naming_the_worst_joint(
    fake_kinematics,
):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    # Joint 3 ends 0.7 rad out against its 0.1 rad; joint 1 ends 0.15 rad
    # out, within its 0.2 rad.
    target = (0.15, 0.15, 0.9, 0.35, 0.45)
    settle = arm_settle(tolerances_rad=(0.2, 0.1, 0.1, 0.1, 0.1), timeout_s=2.0)
    adopted = c.adopt_arm_plan(plan(MEASURED, target, 1.0, (100.0,) * 5), settle, NO_CONTACT_CHECK_M)
    c.arm_published(True, c.arm_tick(0.0))
    for now in (1.0, 2.0, 2.9):
        c.measured_joints.set(MEASURED)
        assert c.arm_tick(now) == target
        c.arm_published(True, target)
        assert not adopted.done.is_set()
    c.measured_joints.set(MEASURED)
    # The tick of the timeout fails the plan and commands the arm where it
    # stands; the wire is silent after it.
    assert c.arm_tick(3.0) == MEASURED
    assert adopted.done.is_set()
    assert adopted.failed == PlanFailure(
        FailureKind.TIMEOUT, "still 0.700 rad from the target at joint 3, 2.0 s after the planned end"
    )
    assert not adopted.ended_on_contact
    c.arm_published(True, MEASURED)
    assert c.arm_tick(3.01) is None
    c.release_arm()


def grasp_points_apart(kinematics, joints, other) -> float:
    """How far apart (m) the grasp points of two joint vectors stand."""
    return math.dist(
        kinematics.forward_kinematics(joints)[0], kinematics.forward_kinematics(other)[0]
    )


def test_a_cut_plan_that_had_started_commands_the_arm_where_it_stands_once(fake_kinematics):
    # The second joint's lower limit lies above where the follower measures
    # it, so the stand is the measured joints clamped into the limits.
    limits = limits_mod.JointLimits(lower=(-3.1, 0.15, -3.1, -3.1, -3.1), upper=(3.1,) * 5)
    c = make_coordinator(fake_kinematics, limits=limits)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    ahead = c.arm_tick(0.5)
    c.arm_published(True, ahead)
    assert ahead != MEASURED, "the command ran ahead of the arm"

    c.abort_arm_plan(adopted)
    stood = (MEASURED[0], 0.15, *MEASURED[2:])
    assert c.arm_tick(0.51) == stood
    c.arm_published(True, stood)
    assert c.arm_tick(0.52) is None
    # The hold the arm is owed outlives the release of the goal that the cut
    # ended.
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(1.0))
    c.abort_arm_plan(adopted)
    c.release_arm()
    assert c.arm_tick(1.01) == stood


def test_a_plan_cut_before_it_starts_owes_the_arm_no_hold(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    # Cut before its first tick: the arm never moved, and the wire is silent.
    unstarted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.abort_arm_plan(unstarted)
    assert c.arm_tick(0.0) is None


def test_a_hold_owed_to_an_arm_that_goes_silent_waits_for_the_follower(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    cut = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    c.abort_arm_plan(cut)
    # The follower goes silent before the next tick: nothing says where the
    # arm stands, so the tick stays silent and the hold stays owed.
    c.measured_joints.clear()
    assert c.arm_tick(0.01) is None
    # The follower reports again: the arm gets its hold, where it measures
    # then.
    returned = tuple(m + 0.02 for m in MEASURED)
    c.measured_joints.set(returned)
    assert c.arm_tick(0.02) == returned
    c.arm_published(True, returned)
    assert c.arm_tick(0.03) is None


def test_a_plan_cut_in_the_dark_owes_no_hold(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    unseen = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    # The follower goes silent and the plan is cut: nothing says where the
    # arm stands, so the arm keeps its last command.
    c.measured_joints.clear()
    c.abort_arm_plan(unseen)
    assert c.arm_tick(0.01) is None
    # The follower reports again, and the wire stays silent: the cut left
    # no hold owed.
    c.measured_joints.set(tuple(m + 0.02 for m in MEASURED))
    assert c.arm_tick(0.02) is None
    assert c.arm_tick(0.03) is None


def test_a_plan_adopted_after_a_cut_takes_the_place_of_the_hold_the_arm_is_owed(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    cut = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    c.abort_arm_plan(cut)
    # The next plan is installed before a tick commands the hold. It owns the
    # arm to its end, and no hold follows it.
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M
    )
    assert c.arm_tick(1.0) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(2.0) == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    assert adopted.done.is_set()
    assert c.arm_tick(2.01) is None


def test_a_cut_during_the_publish_of_a_plan_sample_still_owes_the_hold(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    # The cut lands between the tick that sampled the plan and the delivery
    # of that sample: the delivered sample is no hold, and the next tick
    # commands the arm where it stands.
    sample = c.arm_tick(0.5)
    c.abort_arm_plan(adopted)
    c.arm_published(True, sample)
    assert c.arm_tick(0.51) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(0.52) is None


def test_an_undelivered_hold_after_a_cut_goes_out_again_from_where_the_arm_then_stands(
    fake_kinematics
):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    c.arm_published(True, c.arm_tick(0.5))
    c.abort_arm_plan(adopted)
    assert c.arm_tick(0.51) == MEASURED
    c.arm_published(False, None)
    # The follower never got the hold, and the arm has sunk a little since:
    # the next tick commands the joints measured then, and its delivery ends
    # the hold.
    sunk = tuple(m - 0.01 for m in MEASURED)
    c.measured_joints.set(sunk)
    assert c.arm_tick(0.52) == sunk
    c.arm_published(True, sunk)
    assert c.arm_tick(0.53) is None


def test_an_undelivered_hold_at_the_settle_timeout_goes_out_again(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    adopted = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(), NO_CONTACT_CHECK_M
    )
    c.arm_published(True, c.arm_tick(0.0))
    assert c.arm_tick(1.0) == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    # The tick of the timeout fails the plan with `timeout` and commands the
    # hold; the follower does not get it.
    assert c.arm_tick(3.0) == MEASURED
    c.arm_published(False, None)
    assert adopted.failed is not None and adopted.failed.kind is FailureKind.TIMEOUT
    assert c.arm_tick(3.01) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(3.02) is None


def test_an_undelivered_hold_on_contact_fails_the_plan_and_goes_out_again(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    profile = plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5)
    apart_m = grasp_points_apart(fake_kinematics, profile.sample(0.5), MEASURED)
    adopted = c.adopt_arm_plan(profile, arm_settle(), contact_gap_m=0.5 * apart_m)
    c.arm_published(True, c.arm_tick(0.0))
    c.arm_published(True, c.arm_tick(0.5))
    # The tick of the contact commands the hold; the follower does not get
    # it, so the plan fails as a plan whose sample was not delivered.
    assert c.arm_tick(0.51) == MEASURED
    c.arm_published(False, None)
    assert adopted.done.is_set()
    assert adopted.failed == PUBLISH_FAILED
    assert c.arm_tick(0.52) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.arm_tick(0.53) is None


def test_an_arm_that_an_object_holds_completes_its_plan_on_contact_where_it_stands(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    profile = plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5)
    apart_m = grasp_points_apart(fake_kinematics, profile.sample(0.5), MEASURED)
    assert apart_m > 0.0
    adopted = c.adopt_arm_plan(profile, arm_settle(), contact_gap_m=0.5 * apart_m)
    # The follower never leaves MEASURED. The first tick has no command to
    # compare; the tick at 0.5 s finds the arm on the command of the first.
    c.arm_published(True, c.arm_tick(0.0))
    assert c.arm_tick(0.5) == profile.sample(0.5)
    c.arm_published(True, profile.sample(0.5))
    assert not adopted.done.is_set()
    # The next tick finds the grasp point farther than the gap from that of
    # the joints commanded last: the plan completes on the delivery of the
    # command that holds the arm where it stands.
    assert c.arm_tick(0.51) == MEASURED
    assert adopted.ended_on_contact
    assert not adopted.done.is_set(), "completion waits for delivery"
    c.arm_published(True, MEASURED)
    assert adopted.done.is_set()
    assert adopted.failed is None
    assert c.arm_tick(0.52) is None
    c.release_arm()


def test_a_gap_the_arm_stays_within_never_ends_its_plan_on_contact(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.try_claim_arm()
    profile = plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5)
    apart_m = grasp_points_apart(fake_kinematics, profile.sample(0.5), MEASURED)
    adopted = c.adopt_arm_plan(profile, arm_settle(), contact_gap_m=2.0 * apart_m)
    c.arm_published(True, c.arm_tick(0.0))
    c.arm_published(True, c.arm_tick(0.5))
    # The arm stands the whole of `apart_m` behind its last command, inside
    # the gap: the plan plays on.
    assert c.arm_tick(0.51) == profile.sample(0.51)
    c.arm_published(True, profile.sample(0.51))
    # The arm follows to its target, and the plan completes by its settle.
    c.measured_joints.set(FAR_TARGET)
    assert c.arm_tick(1.0) == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    assert adopted.done.is_set()
    assert not adopted.ended_on_contact
    c.release_arm()


def test_past_the_planned_end_a_settle_comes_before_a_contact_and_a_contact_before_the_timeout(
    fake_kinematics
):
    tight_gap_m = 1e-6

    def at_the_settle_timeout(measured_then):
        """A plan whose first tick after its start is its planned end, the
        follower at MEASURED until then, and the plan's next tick, on the
        instant its settle timeout runs out, with the follower at
        `measured_then`: the plan, and what that tick commands."""
        c = make_coordinator(fake_kinematics)
        c.measured_joints.set(MEASURED)
        assert c.try_claim_arm()
        adopted = c.adopt_arm_plan(
            plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), arm_settle(timeout_s=2.0), tight_gap_m
        )
        c.arm_published(True, c.arm_tick(0.0))
        # The arm stands on the command of the first tick: no contact.
        assert c.arm_tick(1.0) == FAR_TARGET
        c.arm_published(True, FAR_TARGET)
        assert not adopted.done.is_set()
        c.measured_joints.set(measured_then)
        return c, adopted, c.arm_tick(3.0)

    # Within the settle tolerances of the target, and past the gap from the
    # command: the plan settles.
    near = tuple(t - 0.05 for t in FAR_TARGET)
    assert grasp_points_apart(fake_kinematics, FAR_TARGET, near) > tight_gap_m
    c, settled, commanded = at_the_settle_timeout(near)
    assert commanded == FAR_TARGET
    c.arm_published(True, FAR_TARGET)
    assert settled.done.is_set() and not settled.ended_on_contact
    assert settled.failed is None

    # Outside the settle tolerances, with the settle timeout run out: the
    # plan completes on contact.
    c, blocked, commanded = at_the_settle_timeout(MEASURED)
    assert commanded == MEASURED
    c.arm_published(True, MEASURED)
    assert blocked.done.is_set() and blocked.ended_on_contact
    assert blocked.failed is None


def test_a_joint_settle_names_the_joint_farthest_outside_its_own_tolerance():
    settle = arm_settle(tolerances_rad=(0.5, 0.01, 0.1, 0.1, 0.1))
    measured = (0.0,) * 5
    # Joint 1 is 0.4 rad out, inside its 0.5 rad. Joint 2 is 0.05 rad out,
    # 0.04 rad past its bar; joint 3 is 0.12 rad out, 0.02 rad past its bar.
    target = (0.4, 0.05, 0.12, 0.0, 0.0)
    assert settle.shortfall(measured, target, None) == (
        "still 0.050 rad from the target at joint 2"
    )
    assert settle.shortfall(target, target, None) is None


def test_a_pose_settle_judges_the_measured_grasp_point_against_the_commanded_pose(
    fake_kinematics,
):
    goal_position, _orientation = fake_kinematics.forward_kinematics(fake_kinematics.solution)
    settle = PoseSettle(
        position=goal_position,
        orientation=(0.0, 0.0, 0.0, 1.0),
        position_tolerance_m=0.01,
        orientation_tolerance_rad=0.2,
        timeout_s=2.0,
    )
    assert settle.shortfall(fake_kinematics.solution, None, fake_kinematics) is None
    assert settle.shortfall((0.0,) * 5, None, fake_kinematics) == (
        "still 16.3 mm / 0.00 rad from the target"
    )
    # The arm stands on the position, turned 44 degrees from the commanded
    # orientation.
    half = math.radians(44.0) / 2.0
    turned = PoseSettle(
        position=goal_position,
        orientation=(math.sin(half), 0.0, 0.0, math.cos(half)),
        position_tolerance_m=0.01,
        orientation_tolerance_rad=0.2,
        timeout_s=2.0,
    )
    assert turned.shortfall(fake_kinematics.solution, None, fake_kinematics) == (
        "still 0.0 mm / 0.77 rad from the target"
    )
    # A goal that names no orientation is judged against where its plan ends.
    alone = PoseSettle(
        position=goal_position,
        orientation=None,
        position_tolerance_m=0.01,
        orientation_tolerance_rad=0.2,
        timeout_s=2.0,
    )
    assert alone.shortfall(fake_kinematics.solution, fake_kinematics.solution, fake_kinematics) is None
    assert alone.shortfall((0.0,) * 5, fake_kinematics.solution, fake_kinematics) == (
        "still 16.3 mm / 0.00 rad from the target"
    )


@pytest.mark.parametrize("mode", [UpstreamMode.JOINTS, UpstreamMode.POSE])
@pytest.mark.parametrize("seed", range(8))
def test_a_stream_holds_the_linear_cap_and_the_velocity_limit_on_the_real_arm(mode, seed):
    # Both kinds of stream, engaged far from the arm: the grasp point, read by forward
    # kinematics of what each tick commands, holds the stream cap, and every joint its
    # velocity limit. The margin covers one tick's curvature, the arc the tip travels off
    # the chord the cap sized.
    rng = random.Random(seed)
    kinematics = Kinematics(urdf_path())
    limits = limits_mod.from_description(DESCRIPTION)
    velocity, cap, dt = (10.0,) * 5, 0.25, 0.01
    c = make_coordinator(
        kinematics,
        limits,
        upstream_mode=mode,
        max_joint_velocity_rad_s=velocity,
        max_stream_ee_velocity_m_s=cap,
    )
    q = tuple(lo + (hi - lo) * rng.uniform(0.3, 0.7) for lo, hi in zip(limits.lower, limits.upper))
    far = tuple(lo + (hi - lo) * rng.uniform(0.05, 0.95) for lo, hi in zip(limits.lower, limits.upper))
    far_pose = kinematics.forward_kinematics(far)
    fastest = 0.0
    for _ in range(300):
        if mode is UpstreamMode.JOINTS:
            c.leader_joints.take(LEADING, far)
        else:
            c.leader_pose.take(LEADING, far_pose)
        c.measured_joints.set(q)
        commanded = c.arm_tick(0.0)
        for joint, (a, b) in enumerate(zip(q, commanded, strict=True)):
            assert abs(b - a) <= velocity[joint] * dt * (1.0 + 1e-9), f"joint {joint}"
            assert limits.lower[joint] - 1e-9 <= b <= limits.upper[joint] + 1e-9, f"joint {joint}"
        speed = math.dist(kinematics.forward_kinematics(q)[0], kinematics.forward_kinematics(commanded)[0]) / dt
        fastest = max(fastest, speed)
        q = commanded
    assert fastest <= cap * 1.05, f"the grasp point reached {fastest} m/s"
    assert fastest >= cap * 0.5, f"the stream never pressed against the cap: {fastest} m/s"


# A target of the leader's stream, away from MEASURED.
STREAMED = (0.5, 0.6, 0.7, 0.8, 0.9)


def test_a_new_coordinator_holds_every_stream_until_its_fleet_hold_ends(fake_kinematics):
    transparent = {"max_joint_velocity_rad_s": (1e9,) * 5}
    c = Coordinator(
        make_config(**transparent), fake_kinematics, WIDE_LIMITS, WIDE_REACH, ManualClock()
    )
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.2)
    c.leader_joints.take(LEADING, STREAMED)
    c.leader_gripper.take(LEADING, 0.6)
    assert c.arm_tick(0.0) is None
    assert c.gripper_tick(0.0) is None

    # The end of the hold drops the inputs that came during it: each leader
    # leads again from its next sample.
    c.leave_fleet_hold()
    assert c.arm_tick(0.01) is None
    assert c.gripper_tick(0.01) is None
    c.leader_joints.take(LEADING, STREAMED)
    c.leader_gripper.take(LEADING, 0.6)
    assert c.arm_tick(0.02) is STREAMED
    assert c.gripper_tick(0.02) == 0.6


def test_the_fleet_hold_stops_a_streamed_arm_where_it_stands_and_the_gripper_where_it_is_commanded(
    fake_kinematics
):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.2)
    c.leader_joints.take(LEADING, STREAMED)
    c.leader_gripper.take(LEADING, 0.6)
    c.arm_published(True, c.arm_tick(0.0))
    c.gripper_published(True, c.gripper_tick(0.0))

    assert c.enter_fleet_hold(HALTED) == []

    # The arm is commanded where it stands once; the gripper keeps the
    # opening it was commanded, whatever the jaws measure. The leaders
    # stream on and lead nothing.
    c.leader_joints.take(LEADING, STREAMED)
    c.leader_gripper.take(LEADING, 0.9)
    assert c.arm_tick(0.01) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.gripper_tick(0.01) is None
    c.leader_joints.take(LEADING, STREAMED)
    c.leader_gripper.take(LEADING, 0.9)
    assert c.arm_tick(0.02) is None
    assert c.gripper_tick(0.02) is None


def test_the_fleet_hold_owes_a_silent_arm_no_hold(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    assert c.arm_tick(0.0) is None
    c.enter_fleet_hold(HALTED)
    assert c.arm_tick(0.01) is None


def test_the_fleet_hold_ends_every_goal_with_its_reason(fake_kinematics):
    c = make_coordinator(fake_kinematics)
    c.measured_joints.set(MEASURED)
    c.measured_gripper.set(0.0)
    assert c.try_claim_arm() and c.try_claim_gripper()
    arm_plan = c.adopt_arm_plan(
        plan(MEASURED, FAR_TARGET, 1.0, (100.0,) * 5), ANYWHERE, NO_CONTACT_CHECK_M
    )
    gripper_plan = adopt_gripper(c, 1.0)
    c.arm_published(True, c.arm_tick(0.0))
    c.gripper_published(True, c.gripper_tick(0.0))

    assert c.enter_fleet_hold(HALTED) == ["arm", "gripper"]

    assert (arm_plan.stopped, gripper_plan.stopped) == (HALTED, HALTED)
    assert arm_plan.done.is_set() and gripper_plan.done.is_set()
    # The arm, whose plan had started, is commanded where it stands once,
    # and the gripper's wire goes silent.
    assert c.arm_tick(0.01) == MEASURED
    c.arm_published(True, MEASURED)
    assert c.gripper_tick(0.01) is None
    c.release_arm()
    c.release_gripper()
    c.leader_joints.take(LEADING, STREAMED)
    assert c.arm_tick(0.02) is None
