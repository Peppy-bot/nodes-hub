"""The per-tick motion authority: one loop resolves what the follower is told.

Precedence per limb per tick: an admitted action plan owns the limb (streamed
input is ignored while one runs), and a goal is admitted only while no leader
target arrived within the deadman, so a streaming leader keeps the limb;
otherwise a fresh streamed leader target, or the pose-mode stream's IK
output, goes downstream within the joint limits, rate-stepped per joint, under
the end-effector-speed governor; otherwise silence, and the follower holds. The
arm and the gripper claim independently, so a long arm move never freezes
gripper teleop and vice versa. Each has a leader of its own, whose target
counts as none from the end of the leader's turn on. An arm plan owns the arm
past the planned end of its trajectory: it keeps commanding its end sample
until the measured joints, or the measured grasp point, stand within the goal's
settle tolerance of the target, or the goal's settle timeout fails it. An arm plan
whose goal names a contact gap also completes on contact: on the tick the
measured grasp point stands farther than the gap from the grasp point of the
joints commanded last, as an arm that an object holds on its way does. A
gripper plan keeps commanding its target past the planned end of its travel
until the jaws stand still, wherever they stand, or until the goal's settle
timeout, and completes either way.

An arm plan that settled leaves the follower on its end sample. An arm plan
that ended on contact, failed its settle, or was cut by a cancel or the stop
once it had started leaves the arm owed a hold where it stands: a command of
the joints the follower measures, clamped into the joint limits. A contact
and a settle timeout command it on their own tick, and a cut on the next
tick. Each tick with fresh follower state and no plan commands it again,
from the joints measured then, until one such command is delivered; the
follower then holds the arm there.

Fresh follower state gates everything: with the measured stream stale no limb
gets a setpoint, an active plan fails, and the standing command resets. The
first tick after any silence re-engages from the measured position, governed
by the same caps, exactly like every other tick.

The robot stop ends every plan installed, whoever admitted it: each plan
is cut as a cancel cuts it, and carries the stop's message for its goal to
end with. It also ends the arm goal admitted with its plan not installed
yet (an UnstartedGoal), which carries the message of the first robot stop
that ended it and ends with it before any plan of it is installed. A plan
the coordinator fails carries the failure kind and the message its goal
fails with.

robot_stop's fleet hold holds the robot from the start until the first fleet
listing of a stack that is not halted, and from each start of the hold until
its end: every leader stream stays ignored, and each limb's follower holds
the command it got last. The start of the hold ends every goal as the robot
stop does, with the hold's reason, and owes the arm a hold where it stands
when a leader's stream commanded it, so the arm stops where it stands; the
gripper keeps the opening it is commanded, so jaws that closed on an object
keep their grip. The end of the hold drops the leader inputs that came
during it, and each leader leads again from its next sample.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Generic, TypeVar

import peppygen.clock
from control_core_py.geometry import angle_shortest_path
from control_core_py.runtime import Latch
from path_timing_py import JointTrajectory
from peppylib import Turn
from so101.staleness import COMMAND_SILENCE_LIMIT_S

from so101_backbone.failures import FailureKind
from so101_backbone.governor import EEGovernor, rate_step
from so101_backbone.limits import JointLimits
from so101_backbone.model import ARM
from so101_backbone.params import Config, UpstreamMode
from so101_backbone.reach import ReachBall

# The jaws stand still once every opening the follower delivered over
# GRIPPER_STILL_WINDOW_S lies within GRIPPER_STILL_BAND of full jaw travel of
# the others: the band and window the limb_motion contract states.
GRIPPER_STILL_BAND = 0.01
GRIPPER_STILL_WINDOW_S = 0.25


@dataclass(frozen=True)
class PlanFailure:
    """Why the coordinator cut a plan short: the failure kind its goal fails
    with, and the message."""

    kind: FailureKind
    message: str


# The failure of a move in flight once the follower's measured state is stale.
FOLLOWER_SILENT = PlanFailure(FailureKind.RESOURCE_UNAVAILABLE, "the follower stopped reporting")
# The failure of a move whose setpoint did not reach the follower.
PUBLISH_FAILED = PlanFailure(
    FailureKind.ATTEMPT_FAILED, "downstream setpoint publish failed mid-goal"
)
# The failure of a move in flight when the backbone's clock goes back, as
# the simulation clock does when its simulator starts over.
CLOCK_WENT_BACK = PlanFailure(
    FailureKind.RESOURCE_UNAVAILABLE,
    "the backbone's clock went back, as when its simulation starts over; send the goal again",
)


def joint_past_tolerance(
    measured: tuple[float, ...], target: tuple[float, ...], tolerances_rad: tuple[float, ...]
) -> tuple[int, float] | None:
    """The joint (from 0) that stands farthest past its tolerance from its
    target, and how far it stands from the target, or None while every joint
    stands within its tolerance."""
    errors = [abs(m - t) for m, t in zip(measured, target, strict=True)]
    excesses = [e - bar for e, bar in zip(errors, tolerances_rad, strict=True)]
    worst = max(range(len(excesses)), key=excesses.__getitem__)
    if excesses[worst] <= 0.0:
        return None
    return worst, errors[worst]


class _LatestValue:
    """Latest-wins holder with an arrival stamp on the clock's monotonic
    reading, plus the producer's capture stamp and a clear(). A value is
    fresh until the clock goes back.

    control_core_py's LatestSlot is the cross-thread form, lock-guarded for
    a device thread handing values to an event loop. Every holder here lives
    on the one event loop, so the lock would buy nothing, and the stamp this
    node must forward downstream rides with the value rather than in a
    holder beside it."""

    def __init__(self, clock: peppygen.clock.PeppyClock) -> None:
        self._clock = clock
        self._value = None
        # How many times the clock had gone back when the value arrived.
        self._steps_back = 0
        # When the value last arrived; None until one has.
        self._stamp: float | None = None
        # How many values have arrived: a reader that saw this count tells a
        # value delivered since from the one it already read.
        self.deliveries = 0
        # The producer's capture timestamp (wire seconds), forwarded so the
        # downstream stamp names when the leader read the sample, not when
        # this node relayed it.
        self.wire_timestamp_s: float | None = None

    def set(self, value, wire_timestamp_s: float | None = None) -> None:
        self._value = value
        self._stamp = self._clock.monotonic()
        self._steps_back = self._clock.steps_back()
        self.deliveries += 1
        self.wire_timestamp_s = wire_timestamp_s

    def fresh(self, timeout_s: float):
        return self._value if self.set_within(timeout_s) else None

    def set_within(self, timeout_s: float) -> bool:
        """Whether a value arrived within `timeout_s` and since the clock
        last went back, cleared since or not."""
        return (
            self._stamp is not None
            and self._steps_back == self._clock.steps_back()
            and self._clock.monotonic() - self._stamp <= timeout_s
        )

    def clear(self) -> None:
        self._value = None


class _LeaderInput(_LatestValue):
    """The latest setpoint of a leader stream, with the turn of the leader
    that sent it. From the end of that turn on it counts as no setpoint."""

    def __init__(self, clock: peppygen.clock.PeppyClock) -> None:
        super().__init__(clock)
        self._turn: Turn | None = None

    def take(self, turn: Turn, value, wire_timestamp_s: float | None = None) -> None:
        """Take `value`, sent under `turn`. It changes nothing once `turn`
        ended."""
        permit = turn.try_apply()
        if permit is None:
            return
        with permit:
            self._turn = turn
            self.set(value, wire_timestamp_s)

    def set_within(self, timeout_s: float) -> bool:
        return (
            self._turn is not None and self._turn.is_active() and super().set_within(timeout_s)
        )


@dataclass(frozen=True)
class JointSettle:
    """How a joint move or a joint path ends past the planned end of its
    trajectory: each measured joint within its own tolerance (rad, one per
    joint in the arm's joint order) of the move's target or the path's last
    waypoint, within timeout_s."""

    tolerances_rad: tuple[float, ...]
    timeout_s: float

    def shortfall(self, measured, target, _kinematics) -> str | None:
        """How far the joint farthest outside its tolerance still stands
        from `target`, or None once every joint is within its tolerance."""
        past = joint_past_tolerance(measured, target, self.tolerances_rad)
        if past is None:
            return None
        joint, error = past
        return f"still {error:.3f} rad from the target at joint {joint + 1}"


@dataclass(frozen=True)
class PoseSettle:
    """How a pose move ends past the planned end of its trajectory: the
    measured grasp point within the tolerances of the commanded pose, within
    timeout_s. The position is judged as the Euclidean distance, the
    orientation as the geodesic angle, from where the plan ends when the goal
    names none."""

    position: tuple[float, ...]
    orientation: tuple[float, ...] | None
    position_tolerance_m: float
    orientation_tolerance_rad: float
    timeout_s: float

    def shortfall(self, measured, target, kinematics) -> str | None:
        """How far the grasp point of the `measured` joints still stands from
        the commanded pose, or None once it is within both tolerances."""
        position, orientation = kinematics.forward_kinematics(measured)
        commanded = (
            kinematics.forward_kinematics(target)[1]
            if self.orientation is None
            else self.orientation
        )
        distance_m = math.dist(position, self.position)
        angle_rad = angle_shortest_path(orientation, commanded)
        if (
            distance_m <= self.position_tolerance_m
            and angle_rad <= self.orientation_tolerance_rad
        ):
            return None
        return f"still {distance_m * 1000:.1f} mm / {angle_rad:.2f} rad from the target"


# How a posture move (move_to_ready or move_to_home) ends past the planned
# end of its trajectory: each measured joint within 0.1 rad of the posture, the
# tolerance the robots' endpoint calls usual for a joint move, within 2 s. An
# arm that an object holds short of the posture fails with `timeout`.
POSTURE_SETTLE = JointSettle(tolerances_rad=(0.1,) * len(ARM.joints), timeout_s=2.0)

# The contact gap (m) of a plan with no contact check, the plan of a goal
# that leaves contact_gap_m out: the plan ends by its settle alone.
NO_CONTACT_CHECK_M = 0.0


@dataclass
class UnstartedGoal:
    """An admitted arm goal whose plan is not installed yet, from the claim
    of the arm until its plan is installed or the goal ends: the message of
    the robot stop that ended it and the failure the coordinator ended it
    with, each None until then."""

    stopped: str | None = None
    failed: PlanFailure | None = None


@dataclass
class ArmPlan:
    profile: JointTrajectory
    # How the plan ends past the planned end of its profile, judged on the
    # measured joints each tick.
    settle: JointSettle | PoseSettle
    # The farthest (m) the measured grasp point may stand from the grasp
    # point of the joints commanded last before the plan completes on
    # contact, or NO_CONTACT_CHECK_M.
    contact_gap_m: float
    done: asyncio.Event = field(default_factory=asyncio.Event)
    started_monotonic: float | None = None
    aborted: bool = False
    # Set when the coordinator cut the plan short for a cause the goal fails
    # with: follower staleness, a dead downstream wire, a settle timeout.
    failed: PlanFailure | None = None
    # The sample the stream stood at when the plan was cut; last_sample
    # reports it instead of re-evaluating the profile at a later clock.
    frozen: tuple[float, ...] | None = None
    # The robot stop's message when it cut the plan: the goal ends as
    # cancelled with it.
    stopped: str | None = None
    # Whether the plan completed on contact, the arm short of its target.
    ended_on_contact: bool = False

    def last_sample(self, now: float) -> tuple[float, ...]:
        if self.frozen is not None:
            return self.frozen
        if self.started_monotonic is None:
            return self.profile.start
        return self.profile.sample(now - self.started_monotonic)


@dataclass(frozen=True)
class StillRun:
    """A run of openings the follower delivered that all lie within
    GRIPPER_STILL_BAND of one another: the lowest and the highest of them,
    and when the first was measured."""

    low: float
    high: float
    since: float

    @classmethod
    def starting(cls, opening: float, now: float) -> StillRun:
        return cls(low=opening, high=opening, since=now)

    def extended(self, opening: float, now: float) -> StillRun:
        """This run with `opening` measured at `now` added, or a new run from
        it when it lies farther than the band from an opening of this one."""
        low, high = min(self.low, opening), max(self.high, opening)
        if high - low > GRIPPER_STILL_BAND:
            return StillRun.starting(opening, now)
        return StillRun(low=low, high=high, since=self.since)


@dataclass
class GripperPlan:
    target: float
    # How long past the planned end the plan waits for the jaws to stand
    # still before it completes wherever they stand.
    settle_timeout_s: float
    # The opening the ramp starts from: the gripper anchor at admission.
    chase_base: float
    done: asyncio.Event = field(default_factory=asyncio.Event)
    # The planned end: the first tick that found the commanded opening on
    # the target. None while the ramp travels.
    planned_end: float | None = None
    # The follower's delivery count the last tick read, which tells a fresh
    # opening from a cached one.
    read_delivery: int | None = None
    # The run of openings delivered since the planned end that lie within
    # the still band of one another; None before the first.
    still: StillRun | None = None
    aborted: bool = False
    # Set when the coordinator cut the plan short for a cause the goal fails
    # with: follower staleness, a dead downstream wire.
    failed: PlanFailure | None = None
    # The opening the ramp stood at when the plan was cut, for reporting.
    frozen: float | None = None
    # The opening measured when the plan completed, which it reports.
    completed_on: float | None = None
    # How long past the planned end the settle timeout completed the plan,
    # before the jaws stood still; None when they stood still.
    still_moving_after_s: float | None = None
    # The robot stop's message when it cut the plan: the goal ends as
    # cancelled with it.
    stopped: str | None = None

    def settles(self, measured: float, fresh: bool, since_end_s: float, now: float) -> bool:
        """Whether a tick `since_end_s` past the planned end, reading
        `measured`, completes the plan: once the jaws stand still, judged on
        `fresh` deliveries alone, the openings delivered over a still window
        lying within the still band of one another, or once the settle
        timeout runs out, which records how long past the planned end that
        was."""
        if fresh:
            self.still = (
                StillRun.starting(measured, now)
                if self.still is None
                else self.still.extended(measured, now)
            )
            if now - self.still.since >= GRIPPER_STILL_WINDOW_S:
                return True
        if since_end_s < self.settle_timeout_s:
            return False
        self.still_moving_after_s = since_end_s
        return True


Command = TypeVar("Command")
Plan = TypeVar("Plan")


@dataclass
class _LimbChannel(Generic[Command, Plan]):
    """What the coordinator holds for one limb between ticks: the command
    the stream stands at, its plan, and its single-flight slot."""

    # The command produced last, or None while the wire is silent.
    commanded: Command | None = None
    # The last command the follower actually received; anchors bind to
    # delivered state, never to a step nobody executed.
    delivered: Command | None = None
    # The admitted plan that owns the limb.
    plan: Plan | None = None
    # Captured per tick so completion and publish failure bind to the plan
    # the sample came from, not whatever is installed later.
    tick_plan: Plan | None = None
    completing: Plan | None = None
    # Whether a goal holds the limb, from admission to release.
    busy: bool = False
    # Where the goal that holds the limb keeps it until its plan is
    # installed, or None.
    held: Command | None = None
    # Whether the limb is owed a hold where it stands: a command of the
    # position the follower measures. A plan that ended on contact, failed
    # its settle or was cut once it had started leaves the debt, and the
    # delivery of such a command pays it.
    owes_hold: bool = False
    # Whether this tick's command is that hold.
    tick_hold: bool = False
    # The wire stamp to publish with this tick's setpoint: the leader's
    # capture time for streamed samples, None (meaning now) for plans.
    tick_stamp_s: float | None = None

    def try_claim(self) -> bool:
        """Claim the single-flight slot; False while a goal holds it."""
        if self.busy:
            return False
        self.busy = True
        return True

    def reset_command(self) -> None:
        """Forget the command and the delivered command: the next command
        anchors on the measured position."""
        self.commanded = None
        self.delivered = None

    def take_tick_hold(self) -> bool:
        """Whether this tick's command is the hold the limb is owed,
        cleared, for reporting the command's fate."""
        taken, self.tick_hold = self.tick_hold, False
        return taken

    def take_tick(self) -> tuple[Plan | None, Plan | None]:
        """The plan this tick's command came from and the plan it completes,
        both cleared, for reporting the command's fate."""
        taken = (self.tick_plan, self.completing)
        self.tick_plan = None
        self.completing = None
        return taken

    def begin_tick(self) -> None:
        """Clear what the last tick captured, before this tick computes."""
        self.tick_plan = None
        self.completing = None
        self.tick_hold = False
        self.tick_stamp_s = None


class Coordinator:
    def __init__(
        self,
        config: Config,
        kinematics,
        limits: JointLimits,
        reach: ReachBall,
        clock: peppygen.clock.PeppyClock,
    ):
        self._config = config
        self._kinematics = kinematics
        self._limits = limits
        self._reach = reach
        # The clock every behavior is timed on: the arrival of each input and
        # where a trajectory stands when it is cut.
        self._clock = clock
        # How many times the clock had gone back when the limbs last started
        # over.
        self._steps_back = clock.steps_back()
        self.leader_joints = _LeaderInput(clock)
        self.leader_pose = _LeaderInput(clock)
        self.leader_gripper = _LeaderInput(clock)
        self.measured_joints = _LatestValue(clock)
        self.measured_gripper = _LatestValue(clock)

        period_s = 1.0 / config.control_rate_hz
        self._governor = EEGovernor(
            kinematics,
            config.max_stream_ee_velocity_m_s,
            period_s,
        )
        self._gripper_tick_cap = config.max_gripper_rate_frac_s * period_s
        # Every stream's per-tick joint steps, under the joint velocity limits.
        self._joint_tick_caps = tuple(v * period_s for v in config.max_joint_velocity_rad_s)
        self._arm = _LimbChannel[tuple[float, ...], ArmPlan]()
        self._gripper = _LimbChannel[float, GripperPlan]()
        self._ik_failing = Latch()
        self._out_of_reach = Latch()
        # The arm goal admitted with its plan not installed yet, or None.
        self._unstarted_arm_goal: UnstartedGoal | None = None
        # Whether robot_stop's fleet hold holds the robot.
        self._fleet_held = True

    # -------------------------------------------------------------- busy slots

    def try_claim_arm(self) -> bool:
        """Single-flight admission for the arm: a second arm goal is refused
        rather than queued, and streamed arm input is ignored while one runs.
        The gripper claims independently."""
        return self._arm.try_claim()

    def try_claim_gripper(self) -> bool:
        return self._gripper.try_claim()

    @property
    def arm_busy(self) -> bool:
        """Whether an arm goal holds the arm, from admission to release."""
        return self._arm.busy

    @property
    def arm_tick_stamp_s(self) -> float | None:
        """The wire stamp to publish with this tick's arm setpoint."""
        return self._arm.tick_stamp_s

    @property
    def gripper_tick_stamp_s(self) -> float | None:
        """The wire stamp to publish with this tick's gripper setpoint."""
        return self._gripper.tick_stamp_s

    def leader_streams_arm(self) -> bool:
        """True while a leader's arm command arrived within the deadman and
        its turn runs. Reads the arrival time, which goal boundaries do not
        clear, so a leader keeps the arm across them."""
        return self._leader_arm.set_within(COMMAND_SILENCE_LIMIT_S)

    def leader_streams_gripper(self) -> bool:
        """Whether a leader's gripper command arrived within the deadman and
        its turn runs."""
        return self.leader_gripper.set_within(COMMAND_SILENCE_LIMIT_S)

    # ------------------------------------------------------------------ anchors

    def fresh_measured_joints(self) -> tuple[float, ...] | None:
        """The joints the follower measured, or None once its state is older
        than the config's follower_stale_timeout_s."""
        return self.measured_joints.fresh(self._config.follower_stale_timeout_s)

    def fresh_measured_gripper(self) -> float | None:
        """The opening the follower measured, or None once its state is older
        than the config's follower_stale_timeout_s."""
        return self.measured_gripper.fresh(self._config.follower_stale_timeout_s)

    @property
    def _leader_arm(self) -> _LeaderInput:
        """The holder the configured mode drives the arm from: it owns both
        the streamed target and the capture stamp that rides downstream with
        it."""
        if self._config.upstream_mode is UpstreamMode.JOINTS:
            return self.leader_joints
        return self.leader_pose

    def arm_anchor(self) -> tuple[float, ...] | None:
        """Where arm motion continues from: the last delivered command for
        continuity, else the measured position. None without fresh follower
        state, whatever stands: a limb nobody can see must not be driven."""
        measured = self.fresh_measured_joints()
        if measured is None:
            return None
        return self._arm.delivered if self._arm.delivered is not None else measured

    def gripper_anchor(self) -> float | None:
        measured = self.fresh_measured_gripper()
        if measured is None:
            return None
        return self._gripper.delivered if self._gripper.delivered is not None else measured

    @property
    def commanded_arm(self) -> tuple[float, ...] | None:
        """The joints commanded last, or None while the wire is silent."""
        return self._arm.commanded

    def trajectory_stands(self, plan: ArmPlan) -> tuple[float, ...]:
        """Where the trajectory of `plan` stands on the monotonic reading now:
        the sample it was cut on, its start before its first tick, else its
        sample that long after its first tick."""
        return plan.last_sample(self._clock.monotonic())

    # ------------------------------------------------------------------- plans

    def adopt_arm_plan(
        self, profile: JointTrajectory, settle: JointSettle | PoseSettle, contact_gap_m: float
    ) -> ArmPlan:
        """Install an admitted action's trajectory, its settle and its
        contact gap. Streamed input already in flight must not re-target the
        arm when the plan ends, so the arm's leader holders are dropped here
        and again at release. The plan commands the arm from its first tick,
        so it takes the place of the goal's hold and of a hold the arm is
        still owed. The goal is unstarted no more."""
        self._drop_arm_leader_input()
        self._arm.held = None
        self._arm.owes_hold = False
        self._unstarted_arm_goal = None
        self._arm.plan = ArmPlan(profile=profile, settle=settle, contact_gap_m=contact_gap_m)
        return self._arm.plan

    def track_unstarted_arm_goal(self, goal: UnstartedGoal) -> None:
        """Hold `goal`, the goal that claimed the arm and whose plan its
        drive installs, until adopt_arm_plan installs the plan, the drive
        ends it (end_unstarted_arm_goal) or the arm is released: a robot stop
        meanwhile ends it (see stop_all)."""
        assert self._arm.busy and self._arm.plan is None, (
            "only the goal that claimed the arm, with no plan installed, is unstarted"
        )
        self._unstarted_arm_goal = goal

    def end_unstarted_arm_goal(self, goal: UnstartedGoal) -> None:
        """Let go of `goal`, which ends before its plan is installed: a robot
        stop from here on ends it no more and names no limb for it."""
        if self._unstarted_arm_goal is goal:
            self._unstarted_arm_goal = None

    def hold_arm(self, joints: tuple[float, ...]) -> None:
        """Command the arm to hold at `joints` each tick, for the goal that
        claimed it, until its plan is installed or the arm is released."""
        assert self._arm.busy, "only the goal that claimed the arm holds it"
        self._arm.held = joints

    def adopt_gripper_plan(
        self, target: float, settle_timeout_s: float, chase_base: float
    ) -> GripperPlan:
        self.leader_gripper.clear()
        self._gripper.plan = GripperPlan(
            target=target, settle_timeout_s=settle_timeout_s, chase_base=chase_base
        )
        return self._gripper.plan

    def abort_arm_plan(self, plan: ArmPlan) -> None:
        """Cut the trajectory. A plan that had started, cut while the
        follower reports, leaves the arm owed a hold where it stands, which
        the ticks from the next one on command (see arm_tick). A plan cut
        before its first tick, or with no fresh follower state, owes nothing:
        the stream goes silent, and the follower keeps holding its last
        received setpoint. A cut plan did not end on contact: a cut that
        lands between the tick of a contact and the delivery of its command
        ends the goal cancelled, with no contact."""
        if self._arm.plan is plan:
            plan.frozen = self.trajectory_stands(plan)
            self._arm.commanded = plan.frozen
            self._arm.plan = None
            seen = self.fresh_measured_joints() is not None
            if plan.started_monotonic is not None and seen:
                self._arm.owes_hold = True
        plan.ended_on_contact = False
        plan.aborted = True
        plan.done.set()

    def abort_gripper_plan(self, plan: GripperPlan) -> None:
        if self._gripper.plan is plan:
            plan.frozen = self._ramp_stands(plan)
            self._gripper.plan = None
        plan.aborted = True
        plan.done.set()

    def stop_all(self, message: str) -> list[str]:
        """End every goal for the robot stop, whoever admitted it, each
        carrying `message` to end with: every installed plan, cut as a cancel
        cuts it, and the unstarted arm goal that no robot stop ended yet. The
        names of the limbs whose goal it ended, sorted by name; the busy
        slots release with the goals, as after a cancel."""
        stopped = []
        arm_plan = self._arm.plan
        if arm_plan is not None:
            arm_plan.stopped = message
            self.abort_arm_plan(arm_plan)
            stopped.append(ARM.name)
        unstarted = self._unstarted_arm_goal
        if unstarted is not None and unstarted.stopped is None:
            unstarted.stopped = message
            stopped.append(ARM.name)
        gripper_plan = self._gripper.plan
        if gripper_plan is not None:
            gripper_plan.stopped = message
            self.abort_gripper_plan(gripper_plan)
            stopped.append(ARM.gripper.name)
        return sorted(stopped)

    def clock_went_back(self) -> bool:
        """Whether the clock went back since the limbs last started over."""
        return self._clock.steps_back() != self._steps_back

    def start_over(self) -> None:
        """The clock went back. Every goal in flight fails with
        CLOCK_WENT_BACK, among them the unstarted arm goal and a plan whose
        last command has no reported fate, and each limb forgets where it was
        commanded, so a leader's stream starts from the state the follower
        reports since. An arm whose plan had started is owed a hold where it
        stands then."""
        self._steps_back = self._clock.steps_back()
        arm_plan = self._arm.plan or self._arm.completing
        if arm_plan is not None:
            self._fail_arm_plan(arm_plan, CLOCK_WENT_BACK)
            self._arm.owes_hold = arm_plan.started_monotonic is not None
        if self._unstarted_arm_goal is not None:
            self._unstarted_arm_goal.failed = CLOCK_WENT_BACK
            self._unstarted_arm_goal = None
        gripper_plan = self._gripper.plan or self._gripper.completing
        if gripper_plan is not None:
            self._fail_gripper_plan(gripper_plan, CLOCK_WENT_BACK)
        self._arm.held = None
        self._arm.reset_command()
        self._gripper.reset_command()

    def enter_fleet_hold(self, message: str) -> list[str]:
        """Start robot_stop's fleet hold: end every goal as stop_all does,
        each carrying `message`, and owe the arm a hold where it stands when
        its last command came from a leader's stream. The names of the limbs
        whose goal it ended, sorted by name."""
        assert not self._fleet_held, "the fleet hold starts on a robot it does not hold"
        streamed = (
            self._arm.plan is None and not self._arm.busy and self._arm.commanded is not None
        )
        self._fleet_held = True
        stopped = self.stop_all(message)
        if streamed:
            self._arm.owes_hold = True
        return stopped

    def leave_fleet_hold(self) -> None:
        """End robot_stop's fleet hold: the leader inputs that came during it
        are dropped, so each leader leads again from its next sample."""
        assert self._fleet_held, "the fleet hold ends on a robot it holds"
        self._fleet_held = False
        self._drop_arm_leader_input()
        self.leader_gripper.clear()

    def arm_published(self, delivered: bool, command: tuple[float, ...] | None) -> None:
        """The outcome of publishing this tick's arm setpoint, and the value
        that went out. A plan completes only once its final sample is
        delivered, and an undelivered sample fails the plan it belonged to:
        wall clock alone never declares a goal done. The delivered value is
        passed rather than re-read, so an abort landing during the publish
        cannot make the next step anchor on a sample nobody received. A
        delivered hold pays the hold the arm is owed, and an undelivered one
        leaves it owed, for the next tick to command."""
        plan, completing = self._arm.take_tick()
        hold = self._arm.take_tick_hold()
        if not delivered:
            # Plan or stream alike: an undelivered command must not stand as
            # the next anchor; the governor must measure its step from what
            # the follower actually received.
            self._arm.reset_command()
            if plan is None:
                return
            if self._arm.plan is plan:
                self._arm.plan = None
            plan.frozen = self.trajectory_stands(plan)
            plan.failed = PUBLISH_FAILED
            plan.done.set()
            return
        assert command is not None, "a delivered setpoint must name the value that went out"
        self._arm.delivered = command
        if hold:
            self._arm.owes_hold = False
        if plan is not None and completing is not None:
            completing.done.set()

    def gripper_published(self, delivered: bool, command: float | None) -> None:
        """The outcome of publishing this tick's gripper setpoint, and the
        value that went out. An undelivered sample fails the plan it belonged
        to. A plan at its planned end completes on the delivery of that
        tick's target."""
        plan, completing = self._gripper.take_tick()
        if not delivered:
            frozen = self._gripper.commanded
            self._gripper.reset_command()
            if plan is None:
                return
            if self._gripper.plan is plan:
                self._gripper.plan = None
            plan.frozen = frozen
            plan.failed = PUBLISH_FAILED
            plan.done.set()
            return
        assert command is not None, "a delivered setpoint must name the value that went out"
        self._gripper.delivered = command
        if completing is not None:
            completing.done.set()

    def release_arm(self) -> None:
        """Called by the action layer once an arm goal reaches a terminal
        state. The standing command resets too: the arm may have been
        displaced during the goal window, so the next stream must re-anchor
        on the measured position exactly like the silence path."""
        self._arm.busy = False
        self._arm.held = None
        self._unstarted_arm_goal = None
        self._arm.reset_command()
        self._drop_arm_leader_input()

    def release_gripper(self) -> None:
        self._gripper.busy = False
        self._gripper.reset_command()
        self.leader_gripper.clear()

    def _drop_arm_leader_input(self) -> None:
        self.leader_joints.clear()
        self.leader_pose.clear()

    def _fail_arm_plan(self, plan: ArmPlan, failure: PlanFailure) -> None:
        plan.frozen = self.trajectory_stands(plan)
        self._arm.plan = None
        self._arm.reset_command()
        plan.failed = failure
        plan.done.set()

    def _ramp_stands(self, plan: GripperPlan) -> float:
        """Where the ramp of `plan` stands: the opening commanded last, or
        the chase base before its first tick."""
        return self._gripper.commanded if self._gripper.commanded is not None else plan.chase_base

    def _fail_gripper_plan(self, plan: GripperPlan, failure: PlanFailure) -> None:
        self._gripper.plan = None
        plan.frozen = self._ramp_stands(plan)
        self._gripper.reset_command()
        plan.failed = failure
        plan.done.set()

    # -------------------------------------------------------------------- tick

    def arm_tick(self, now: float) -> tuple[float, ...] | None:
        """The joint setpoint to publish this tick, or None for silence. The
        caller reports each returned setpoint's fate through arm_published.
        With no plan installed, an arm that is owed a hold gets it on each
        tick with fresh follower state, ahead of a goal's hold and of a
        stream, until one is delivered."""
        self._arm.begin_tick()
        measured = self.fresh_measured_joints()
        plan = self._arm.plan
        if plan is not None:
            if measured is None:
                # A move in the dark can neither progress nor be verified.
                self._fail_arm_plan(plan, FOLLOWER_SILENT)
                return None
            if plan.started_monotonic is None:
                plan.started_monotonic = now
            t = now - plan.started_monotonic
            on_contact = self._stands_on_contact(plan, measured)
            self._arm.commanded = plan.profile.sample(t)
            self._arm.tick_plan = plan
            if plan.profile.done(t):
                return self._end_arm_plan(plan, t, measured, on_contact)
            if on_contact:
                return self._complete_on_contact(plan, measured)
            return self._arm.commanded

        if self._arm.owes_hold and measured is not None:
            return self._command_where_it_stands(measured)
        if self._arm.busy:
            # A goal is in flight (or just ended, until release runs):
            # streamed input stays ignored so an action never fights a live
            # teleop stream. Release resets the anchors. A goal that holds
            # the arm while it plans commands the hold while the follower
            # reports.
            if self._arm.held is None or measured is None:
                return None
            self._arm.commanded = self._arm.held
            return self._arm.commanded
        if self._fleet_held:
            # Every leader stream stays ignored, and the follower holds the
            # command it got last; the next stream anchors on the measured
            # joints.
            self._arm.reset_command()
            return None
        anchor = self.arm_anchor()
        desired = self._streamed_arm_target(anchor)
        if desired is None or anchor is None:
            # Silence (leader or follower) resets the standing command; the
            # next input re-engages from measured under the governor.
            self._arm.reset_command()
            return None
        # Within the EE cap the leader's value goes downstream as-is.
        self._arm.commanded = self._governor.govern(anchor, desired)
        self._arm.tick_stamp_s = self._leader_arm.wire_timestamp_s
        return self._arm.commanded

    def _stands_on_contact(self, plan: ArmPlan, measured: tuple[float, ...]) -> bool:
        """Whether the arm stands on contact for `plan`: the grasp point of
        the `measured` joints farther than the plan's contact gap from the
        grasp point of the joints commanded last. Never for a plan with no
        contact check, nor while no command stands."""
        commanded = self._arm.commanded
        if plan.contact_gap_m == NO_CONTACT_CHECK_M or commanded is None:
            return False
        commanded_point, _ = self._kinematics.forward_kinematics(commanded)
        measured_point, _ = self._kinematics.forward_kinematics(measured)
        return math.dist(commanded_point, measured_point) > plan.contact_gap_m

    def _command_where_it_stands(self, measured: tuple[float, ...]) -> tuple[float, ...]:
        """Command the `measured` joints, clamped into the joint limits: the
        setpoint that holds the arm where it stands. The arm is owed this
        hold until arm_published reports one delivered."""
        self._arm.owes_hold = True
        self._arm.tick_hold = True
        self._arm.commanded = self._limits.clamp(measured)
        return self._arm.commanded

    def _complete_arm_plan(self, plan: ArmPlan) -> None:
        """Complete `plan` on the delivery of this tick's command."""
        self._arm.plan = None
        # Streamed input that arrived mid-plan must not re-target the arm on
        # the very next tick; the leader re-engages fresh.
        self._drop_arm_leader_input()
        self._arm.completing = plan

    def _complete_on_contact(self, plan: ArmPlan, measured) -> tuple[float, ...]:
        """Complete `plan` on contact: this tick commands the arm where it
        stands, and the plan completes on the delivery of that command. An
        undelivered command fails the plan, as any undelivered sample of a
        plan does, and the hold stays owed."""
        plan.ended_on_contact = True
        self._complete_arm_plan(plan)
        return self._command_where_it_stands(measured)

    def _end_arm_plan(
        self, plan: ArmPlan, t_s: float, measured, on_contact: bool
    ) -> tuple[float, ...]:
        """A tick at or after the planned end of `plan`, its end sample
        commanded, in the order limb_motion gives the ends of a move. The
        plan completes on the delivery of that sample when its settle is met
        on the `measured` joints. Else it completes on contact when
        `on_contact` says the arm stands on one. Else it fails with `timeout`
        once the settle has timed out, with the shortfall measured then, and
        that tick commands the arm where it stands. Otherwise it keeps
        commanding the end sample."""
        settle = plan.settle
        shortfall = settle.shortfall(measured, plan.profile.end, self._kinematics)
        if shortfall is None:
            self._complete_arm_plan(plan)
            return self._arm.commanded
        if on_contact:
            return self._complete_on_contact(plan, measured)
        since_end_s = t_s - plan.profile.duration_s
        if since_end_s < settle.timeout_s:
            return self._arm.commanded
        self._arm.tick_plan = None
        self._fail_arm_plan(
            plan,
            PlanFailure(
                FailureKind.TIMEOUT, f"{shortfall}, {since_end_s:.1f} s after the planned end"
            ),
        )
        return self._command_where_it_stands(measured)

    def gripper_tick(self, now: float) -> float | None:
        """The opening to publish this tick, or None for silence. The caller
        reports each returned opening's fate through gripper_published.

        A plan ramps the commanded opening to the target at the gripper rate
        cap, to its planned end, the first tick that finds the command on the
        target, and keeps commanding the target past it; it completes on the
        delivery of the tick that finds the jaws standing still, or of the
        tick its settle timeout runs out on."""
        self._gripper.begin_tick()
        plan = self._gripper.plan
        if plan is not None:
            anchor = self.gripper_anchor()
            measured = self.fresh_measured_gripper()
            if anchor is None or measured is None:
                self._fail_gripper_plan(plan, FOLLOWER_SILENT)
                return None
            delivery = self.measured_gripper.deliveries
            fresh = delivery != plan.read_delivery
            plan.read_delivery = delivery
            # The planned end is the first tick that finds the opening
            # commanded last on the target: the ramp lands by exact equality.
            if plan.planned_end is None and anchor == plan.target:
                plan.planned_end = now
            if plan.planned_end is not None and plan.settles(
                measured, fresh, now - plan.planned_end, now
            ):
                self._gripper.plan = None
                # Streamed input that arrived mid-plan must not re-target the
                # gripper once the goal releases it.
                self.leader_gripper.clear()
                plan.completed_on = measured
                self._gripper.completing = plan
            # rate_step returns the target itself once within one tick's
            # cap, so the ramp lands by exact equality, never a snap past it.
            self._gripper.commanded = rate_step(anchor, plan.target, self._gripper_tick_cap)
            self._gripper.tick_plan = plan
            return self._gripper.commanded

        if self._gripper.busy:
            # See arm_tick: goals own the wire until release resets anchors.
            return None
        if self._fleet_held:
            # As in arm_tick: the gripper holds the opening it got last.
            self._gripper.reset_command()
            return None
        desired = self.leader_gripper.fresh(COMMAND_SILENCE_LIMIT_S)
        anchor = self.gripper_anchor()
        if desired is None or anchor is None:
            # Silence (leader or follower) resets the standing command, as in
            # arm_tick.
            self._gripper.reset_command()
            return None
        # Within one tick's cap the leader's opening passes through exactly.
        self._gripper.commanded = rate_step(anchor, desired, self._gripper_tick_cap)
        self._gripper.tick_stamp_s = self.leader_gripper.wire_timestamp_s
        return self._gripper.commanded

    def _streamed_arm_target(self, seed: tuple[float, ...] | None) -> tuple[float, ...] | None:
        """The streamed target, or None for silence, clamped into the joint
        limits and rate-stepped per joint from the anchor the caller already
        resolved; a sample that needs neither goes downstream as the same
        object. The pose path is best effort: an out-of-reach pose tracks the
        workspace boundary through the bounded streaming solver, seeded on that
        anchor."""
        streamed = self._leader_arm.fresh(COMMAND_SILENCE_LIMIT_S)
        if self._config.upstream_mode is UpstreamMode.JOINTS:
            if streamed is None or seed is None:
                return streamed
            return self._stream_step(seed, streamed)
        if streamed is None or seed is None:
            return None
        position, orientation = streamed
        # Targets are clipped into the reachable ball before the solver sees
        # them, so it is never asked to chase an out-of-reach pose.
        clamped_position = self._reach.clamp(position)
        if clamped_position is position:
            self._out_of_reach.clear()
        else:
            self._out_of_reach.trip("pose target outside reach; tracking the workspace boundary")
        solution = self._kinematics.inverse_kinematics_streaming(
            seed, clamped_position, orientation
        )
        if solution is None:
            self._ik_failing.trip("streamed pose corrupted the solver output; holding")
            return None
        self._ik_failing.clear()
        return self._stream_step(seed, solution)

    def _stream_step(
        self, anchor: tuple[float, ...], sample: tuple[float, ...]
    ) -> tuple[float, ...]:
        """`sample` itself when it lies inside the joint limits and within one
        tick of `anchor` at the joint velocity limits; otherwise clamped into the
        limits and rate-stepped from `anchor`."""
        clamped = self._limits.clamp(sample)
        stepped = tuple(
            rate_step(joint, target, cap)
            for joint, target, cap in zip(anchor, clamped, self._joint_tick_caps, strict=True)
        )
        return sample if stepped == sample else stepped
