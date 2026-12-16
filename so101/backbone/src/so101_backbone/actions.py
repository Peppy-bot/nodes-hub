"""Action admission and execution over the coordinator, and the two
limb_motion services that read or end what it runs.

Admission (the goal decide callback) validates the request, its settle
fields included, and claims the limb's single-flight busy slot, or refuses
the goal with a failure kind; execution installs a plan and waits for the
coordinator to stream it out: an arm move completes once the measured
joints, or the measured grasp point, stand within the settle tolerance of
the target, and fails with `timeout` when its settle timeout runs out past
the planned end; a gripper move completes, past the planned end of its
travel, once the jaws stand still or its settle timeout runs out, and
reports the opening measured then, where an object may hold the jaws.
Cancelling freezes the limb where the trajectory stands, and so does the
robot stop, whoever started the move: the goal then ends cancelled, with
the reason of the cancel or of the stop, and its result. A failed goal
gives no result. A move_to_home goal claims the gripper and the arm, closes
the gripper, a gripper plan that ends as every gripper move ends, and plans
its arm move once the close completed: a close that a cancel or a stop cuts,
or that fails, ends the goal before the arm moves. A gripper with no fresh
state gets no close, and the goal moves the arm. The plan check runs a
move_arm goal's solve from the same anchor and installs nothing. Every
terminal path releases the claimed slot, and no exception may ever kill an
action server: an unforeseen failure refuses or fails the goal and abandons
anything admission installed.
A joint path or a pose move is planned in its drive, from where the arm
stands, and the planning may fail the goal: a joint path then runs none of
its path, its arm held, once its expected start is met, at its measured
joints, moved inside its joint limits where it stood past one.
A move_arm goal and a check_arm_move request name their target in a frame at
a time: once every value is parsed, the target is placed in the robot frame
by the robot's tree (placement.py), and one the tree cannot place is refused
with the failure kind of the lookup before the arm is claimed. A result
gives each grasp-point pose in the robot frame, at the capture time of the
measured joints it is the pose of.
robot_stop's fleet hold refuses every goal and every plan check, ahead of
every other refusal of the state of a limb: with `halted` while the stack is
halted, and with `resource_unavailable` while the backbone has no fleet
listing. Before it refuses one with `halted`, the layer asks the daemon
(check_move), and an answer that reads the stack clear later than the halt
ends the hold and admits it. The halt gate, which the follow of the fleet and
those answers feed, starts and ends the coordinator's hold at each edge it
crosses, at once, as a cancel of a goal lands.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from control_core_py.geometry import GeometryError, PoseTarget, Stamped
from control_core_py.halt import (
    Cleared,
    Entered,
    HaltGate,
    HaltState,
    HoldEdge,
    hold_reason,
    refusal,
)
from control_core_py.params import require_positive_if_given
from control_core_py.runtime import Latch, log
from control_core_py.stop_reason import stop_reason
from path_timing_py import JointTrajectory, distinct_joint_waypoints
from peppygen.exposed_actions.limb_motion import execute_joint_path, move_arm

from so101_backbone.coordinator import (
    FOLLOWER_SILENT,
    NO_CONTACT_CHECK_M,
    ArmPlan,
    Coordinator,
    GripperPlan,
    JointSettle,
    PlanFailure,
    POSTURE_SETTLE,
    PoseSettle,
    UnstartedGoal,
    joint_past_tolerance,
)
from so101_backbone.failures import FailureKind, Refusal
from so101_backbone.limits import JointLimits
from so101_backbone.model import ARM, ROBOT_FRAME, frame_of
from so101_backbone.params import Config
from so101_backbone.placement import Placer

# Backoff after a failed goal delivery, so a persistently broken action
# transport logs once and retries at a human pace instead of spinning the
# event loop.
_GOAL_RETRY_S = 1.0

# The contract's bound on every duration and timeout a goal carries, a
# number of seconds from 0 to 60, and on the time a joint path or a pose move
# takes. The posture moves share it.
MAX_REQUESTED_DURATION_S = 60.0

# The opening of a closed gripper.
_CLOSED_OPENING = 0.0

# How long past the planned end of its travel the close of a move_to_home
# goal waits for the jaws to stand still: the settle timeout of the arm's
# move to a posture.
_CLOSE_SETTLE_TIMEOUT_S = POSTURE_SETTLE.timeout_s

# The longest the travel of the close of a move_to_home goal may take. With
# _CLOSE_SETTLE_TIMEOUT_S it bounds the close at 10 s, the time the postures
# contract gives it, so a caller that waits for the longest arm move and the
# close waits long enough.
_CLOSE_TRAVEL_TIMEOUT_S = 8.0

# The refusals of a goal naming no limb of this robot.
_UNKNOWN_ARM_NAME = f'unknown arm_name: this robot\'s arm is "{ARM.name}"'
_UNKNOWN_GRIPPER_NAME = f'unknown gripper_name: this robot\'s gripper is "{ARM.gripper.name}"'


@dataclass(frozen=True)
class _LimbWords:
    """The words of the refusals of a move on one kind of limb."""

    # The follower of the limb delivers no fresh state to anchor the move
    # from.
    no_fresh_state: str
    # A leader streams the limb: the leader has it until its stream stops.
    leader_streaming: str
    # The limb executes another move.
    busy: str


# The refusals of an arm goal, and of a plan check.
ARM_WORDS = _LimbWords(
    no_fresh_state="no fresh follower state to anchor the move from",
    leader_streaming=(
        "a leader is streaming arm commands; release the headset's grip, switch off"
        " the browser panel's stream, or stop the leader node, then retry"
    ),
    busy="arm is already executing a motion",
)
# The refusals of a gripper goal.
GRIPPER_WORDS = _LimbWords(
    no_fresh_state="no fresh gripper state to anchor the move from",
    leader_streaming=(
        "a leader is streaming gripper commands; release the headset's grip, switch"
        " off the browser panel's stream, or stop the leader node, then retry"
    ),
    busy="gripper is already executing a move",
)
# The failure of a goal whose admission a failed delivery walked back.
WALKED_BACK = "goal admission was walked back"


@dataclass(frozen=True)
class _MoveWords:
    """The words of a drive of an arm move that breaks."""

    # Leads the failure and the log line of a planning that raises.
    planning: str
    # Leads the log line of a goal whose ending raises.
    goal: str


# The words of a joint path's drive, and of a pose move's.
_PATH_MOVE_WORDS = _MoveWords(planning="path planning", goal="path goal")
# What a caller does about a move the joint limits cannot run within the ceiling.
_SPLIT_INTO_SHORTER_MOVES = "split it into shorter moves"
# The same of a posture move, which a caller cannot split.
_RAISE_THE_JOINT_LIMITS = "raise max_joint_velocity_rad_s_N or max_joint_acceleration_rad_s2_N"

# Why a pose goal has no plan: the message of its `unreachable` failure and the
# reason check_arm_move answers.
NOT_PLANNED = (
    "goal pose not planned: no straight line to it tracks inside the joint limits from "
    "where the arm is now; the search is a local descent, so the same pose may solve from "
    "a different posture; where the robot runs a motion planner, plan a path with "
    "plan_joint_path and run it with execute_joint_path"
)
# The refusal of a goal that names an orientation, which has one more way on.
NOT_PLANNED_NAMING_ORIENTATION = (
    f"{NOT_PLANNED}, its orientation constraint naming the slack with tolerance_rad or "
    "free_axis; five joints end on few orientations, so leave orientation out to reach the "
    "position alone"
)

_POSE_MOVE_WORDS = _MoveWords(planning="pose solve", goal="pose goal")
# The words of the drive of the arm move of a move_to_home goal.
_HOME_MOVE_WORDS = _MoveWords(planning="home move planning", goal="move_to_home goal")

# Where a drive plans an arm move from: the _PathStart of a joint path, the
# anchor joints of a pose move.
_Start = TypeVar("_Start")
# What a step of admission gives: the plan of a goal, the anchor of a plan
# check.
_Admitted = TypeVar("_Admitted")


class _PlanRefused(Refusal):
    """A pose move that has no plan from where the arm is, with the reason a
    move_arm goal fails with, as `unreachable`, and check_arm_move answers."""

    def __init__(self, reason: str):
        super().__init__(FailureKind.UNREACHABLE, reason)


@dataclass(frozen=True)
class PlanCheck:
    """The answer of check_arm_move: whether a plan reaches the pose, why
    not, and the time the move would take (s)."""

    reachable: bool
    reason: str
    duration_s: float


@dataclass(frozen=True)
class _JointPathGoal:
    """A path to plan, of execute_joint_path on this robot's one arm: the
    waypoints to pass, each inside the joint limits; the joints the caller
    expects the arm to stand at, when it names them; and the requested
    duration."""

    waypoints: tuple[tuple[float, ...], ...]
    expected_start: tuple[float, ...] | None
    duration_s: float


@dataclass(frozen=True)
class _PathStart:
    """Where a joint path starts, from one measurement of the arm: the
    joints the follower measured, which the goal's expected start is
    checked against, and those joints clamped into the joint limits, where
    the arm holds while the path is planned and where the path begins."""

    measured: tuple[float, ...]
    held: tuple[float, ...]


@dataclass(frozen=True)
class PoseGoal:
    """A goal to plan: the fields move_arm and check_arm_move share, the target
    placed in the robot frame. An orientation of None asks for the position
    alone."""

    position: tuple[float, ...]
    orientation: tuple[float, ...] | None
    duration_s: float


@dataclass(frozen=True)
class _PoseFields:
    """The fields of a move_arm goal parsed off the wire, its target in its
    frame at its time, before the tree places it."""

    target: Stamped[PoseTarget]
    duration_s: float
    position_tolerance_m: float
    orientation_tolerance_rad: float
    settle_timeout_s: float
    contact_gap_m: float


@dataclass(frozen=True)
class JointPathMove:
    """An admitted execute_joint_path goal whose path is planned in the drive
    task: the arm slot is already claimed, so no other move or stream
    commands the arm under the planning."""

    goal: _JointPathGoal
    # How the move ends past the planned end of its trajectory.
    settle: JointSettle
    # The contact gap of the goal (m), or NO_CONTACT_CHECK_M for no contact
    # check.
    contact_gap_m: float
    # The goal until its plan is installed: a robot stop since admission
    # ends it before it moves, the planning included.
    unstarted: UnstartedGoal = field(default_factory=UnstartedGoal)


@dataclass(frozen=True)
class PoseMove:
    """An admitted move_arm goal whose IK solve runs in the drive task: the
    arm slot is already claimed, so the anchor cannot move under the solve."""

    goal: PoseGoal
    # How the move ends past the planned end of its trajectory.
    settle: PoseSettle
    # The contact gap of the goal (m), or NO_CONTACT_CHECK_M for no contact
    # check.
    contact_gap_m: float
    # The goal until its plan is installed: a robot stop since admission
    # ends it before it moves, the solve included.
    unstarted: UnstartedGoal = field(default_factory=UnstartedGoal)


@dataclass(frozen=True)
class HomeMove:
    """An admitted move_to_home goal: the close of the gripper, installed at
    admission, and the arm move to home, which the drive plans once the close
    completed. The arm slot is claimed, and the gripper slot with the close,
    so no other move or stream commands the arm during the close."""

    # The close, or None for a gripper with no fresh state at admission: the
    # goal then claims the arm alone and sends the gripper no command.
    close: GripperPlan | None
    # The joints of home, and the requested duration of the arm move.
    target: tuple[float, ...]
    duration_s: float
    # How the arm move ends past the planned end of its trajectory.
    settle: JointSettle
    # The goal until the plan of its arm move is installed: a robot stop
    # since admission ends it before its arm moves, the close included.
    unstarted: UnstartedGoal = field(default_factory=UnstartedGoal)


@dataclass(frozen=True)
class _Completed:
    """An installed plan that ran to its end."""


@dataclass(frozen=True)
class _Cancelled:
    """A plan, installed or not yet, that the goal's caller or the stop cut,
    for `reason`."""

    reason: str


@dataclass(frozen=True)
class _Failed:
    """A plan, installed or not yet, that failed, with the failure of its
    goal."""

    failure: PlanFailure


# How a plan ended for its goal.
_PlanEnd = _Completed | _Cancelled | _Failed

# The failure of a goal whose wait ended with its plan still running and no
# cancel of the goal: its cancel signal broke.
_CANCEL_SIGNAL_BROKE = PlanFailure(
    FailureKind.ATTEMPT_FAILED, "the cancel signal of the goal ended with no cancel"
)


class PendingSlot:
    """One server's admitted-but-not-yet-driven goal. Per server, so a failed
    delivery on one action can only ever walk back its own admission."""

    def __init__(self) -> None:
        self.plan: ArmPlan | GripperPlan | JointPathMove | PoseMove | HomeMove | None = None

    def take(self) -> ArmPlan | GripperPlan | JointPathMove | PoseMove | HomeMove | None:
        plan = self.plan
        self.plan = None
        return plan


def note_ignored_max_effort(latch: Latch, asks_for_effort: bool, source: str) -> None:
    """Log once, on `latch`, while `source` asks for a max_effort: legal
    contract intent this hardware cannot honor, since the gripper's ceiling
    is fixed in firmware. Re-armed once `source` asks for none."""
    if asks_for_effort:
        latch.trip(f"{source} max_effort ignored: gripper ceiling is fixed in firmware")
    else:
        latch.clear()


def drive_taking(pending: PendingSlot, drive):
    """The drive of one server's accepted goals: `drive(ctx, plan)` with the
    plan the goal's admission left in `pending`, taken as the goal is
    accepted. A goal whose admission a failed delivery walked back fails with
    `attempt_failed`."""

    def spawn(ctx):
        plan = pending.take()
        if plan is None:
            return _end_guarded(ctx.fail, FailureKind.ATTEMPT_FAILED, WALKED_BACK)
        return drive(ctx, plan)

    return spawn


async def serve_action(
    node_runner, module, token, decide, drive, layer: ActionLayer, pending: PendingSlot, label: str
) -> None:
    """Expose one action and run accepted goals until shutdown. Nothing that
    happens per goal may end this loop; a raising admission or accept leaves
    the busy slot released and the server alive."""
    action = await module.ActionHandle.expose(node_runner)
    # create_task holds only a weak reference; dropping a drive task mid-await
    # would evict the goal from the registry without completing it.
    drive_tasks: set[asyncio.Task] = set()
    delivery_failing = Latch()
    cancelled = asyncio.ensure_future(token.cancelled())
    try:
        while not token.is_cancelled():
            next_goal = asyncio.ensure_future(action.handle_goal_next_request(decide))
            await asyncio.wait([cancelled, next_goal], return_when=asyncio.FIRST_COMPLETED)
            if not next_goal.done():
                next_goal.cancel()
                return
            try:
                ctx = next_goal.result()
            except asyncio.CancelledError:
                # Cancellation raised inside the accept path, not ours: ours
                # only happens on the shutdown branch above.
                log(f"{label} goal delivery cancelled mid-accept")
                layer.abandon(pending)
                continue
            except Exception as e:
                # The accept round-trip failed after decide may have claimed
                # the slot and installed a plan; both must be walked back or
                # teleop stays ignored forever.
                delivery_failing.trip(f"{label} goal delivery failing: {e!r}")
                layer.abandon(pending)
                await asyncio.sleep(_GOAL_RETRY_S)
                continue
            delivery_failing.clear()
            if ctx is None:
                log(f"{label} action handler closed")
                return
            task = asyncio.create_task(drive(ctx))
            drive_tasks.add(task)
            task.add_done_callback(drive_tasks.discard)
    finally:
        cancelled.cancel()
        # Every exit from the loop above can leave an admission claimed: a
        # decide that landed just before shutdown, or a closed handler
        # returning mid-round-trip. Unwalked, the limb stays claimed and
        # teleop is ignored for good. Idempotent, so the paths that walk it
        # back and carry on stay correct.
        layer.abandon(pending)
        # A goal in flight at shutdown waits on a plan the stopped control
        # loop will never finish; its finally releases the claimed slot.
        for task in drive_tasks:
            task.cancel()
        await asyncio.gather(*drive_tasks, return_exceptions=True)


class ActionLayer:
    def __init__(
        self,
        coordinator: Coordinator,
        config: Config,
        limits: JointLimits,
        placer: Placer,
        now_s: Callable[[], float],
        gate: HaltGate,
        confirm: Callable[[], Awaitable[HoldEdge | None]],
    ):
        self._coordinator = coordinator
        self._config = config
        self._limits = limits
        self._placer = placer
        # The node's clock, which stamps a reported pose that no measurement
        # gives a capture time.
        self._now_s = now_s
        self._effort_unsupported = Latch()
        # The robot stops handed to the control loop that it has not taken
        # yet, in the order they came: each one's reason and its answer; and
        # whether one is handed.
        self._stops: list[tuple[str, asyncio.Future[list[str]]]] = []
        self._stop_handed = asyncio.Event()
        # The halt gate, and the confirm of its halt with the daemon's
        # check_move, which counts the answer in the gate and gives the edge
        # of the hold it crosses.
        self._gate = gate
        self._confirm = confirm

    # ------------------------------------------------------------ fleet hold

    def act_on(self, edge: HoldEdge | None) -> None:
        """Start or end the coordinator's fleet hold at `edge`, an edge of the
        gate's hold that a write of the gate crossed: a start ends every goal
        with the reason of the state it holds in."""
        match edge:
            case None:
                return
            case Entered(state=state):
                reason = hold_reason(state)
                assert reason is not None, "the gate holds the robot from the start of its hold"
                stopped = self._coordinator.enter_fleet_hold(reason)
                log(f"the fleet hold ended these goals: {', '.join(stopped) or 'none'}")
            case Cleared():
                self._coordinator.leave_fleet_hold()

    async def _confirmed(self, step: Callable[[], _Admitted]) -> _Admitted:
        """`step()`, a step of admission that reads the fleet hold, taken
        after the confirm of the halt (control_core_py's confirm_fleet_halt),
        which asks the daemon's check_move while the gate reads the stack
        halted: an answer that reads the stack clear later than the halt ends
        the hold, so a goal sent after a clear that the follow of the fleet
        has not given yet goes through; an answer refused with `halted`, or
        none, keeps the refusal."""
        self.act_on(await self._confirm())
        return step()

    # -------------------------------------------------------------- admission

    def _admit_arm_move(
        self,
        target: tuple[float, ...],
        duration_s: float,
        settle_tolerances_rad: tuple[float, ...],
        settle_timeout_s: float,
        contact_gap_m: float | None,
    ) -> ArmPlan:
        """Claim the arm's busy slot and install a move_arm_joints goal's
        trajectory, settle and contact gap, or raise Refusal."""
        assert len(target) == len(ARM.joints)
        if not all(math.isfinite(p) for p in target):
            raise Refusal(FailureKind.REJECTED, "non-finite joint target")
        _require_duration(duration_s, "duration_s")
        outside = self._limits.first_outside(target)
        if outside is not None:
            raise Refusal(FailureKind.REJECTED, f"the target puts {outside}")
        target = self._limits.clamp(target)
        settle = _joint_settle(settle_tolerances_rad, settle_timeout_s)
        contact_gap_m = _require_contact_gap(contact_gap_m)
        return self._admit_trajectory(target, duration_s, settle, contact_gap_m)

    def _admit_trajectory(
        self,
        target: tuple[float, ...],
        duration_s: float,
        settle: JointSettle,
        contact_gap_m: float,
    ) -> ArmPlan:
        """Claim the arm's busy slot and install the trajectory to `target`
        with `settle` and `contact_gap_m`, or raise Refusal. The claim
        happens last so a refused goal never leaves the slot held."""
        anchor = self._claim_free_arm()
        try:
            profile = self._move_within_ceiling(anchor, target, duration_s, settle)
            return self._coordinator.adopt_arm_plan(profile, settle, contact_gap_m)
        except BaseException:
            # A failure between claim and adopt must not hold the slot.
            self._coordinator.release_arm()
            raise

    def _move_within_ceiling(
        self,
        start: tuple[float, ...],
        end: tuple[float, ...],
        duration_s: float,
        settle: JointSettle,
    ) -> JointTrajectory:
        """The joint move from `start` to `end` that settles by `settle`, or
        Refusal with `rejected` when the joint velocity and acceleration caps
        need longer than MAX_REQUESTED_DURATION_S for it."""
        profile = self._joint_move(start, end, duration_s)
        _require_within_move_ceiling(profile, *_ceiling_words(settle))
        return profile

    def _admit_joint_path(
        self,
        arms: Sequence[execute_joint_path.GoalRequestDataArmsItem],
        duration_s: float,
        settle_timeout_s: float,
        contact_gap_m: float | None,
    ) -> JointPathMove:
        """Claim the arm's busy slot for an execute_joint_path goal of
        `arms`, whose drive plans its path, or raise Refusal: the fields'
        refusals first, then the claim's, so a refused goal leaves the arm
        unclaimed."""
        arm = _the_arm_entry(arms)
        move = JointPathMove(
            goal=_joint_path_goal(arm, duration_s, self._limits),
            settle=_joint_settle(tuple(arm.settle_tolerances_rad), settle_timeout_s),
            contact_gap_m=_require_contact_gap(contact_gap_m),
        )
        self._claim_arm_for(move)
        return move

    def _joint_move(
        self, start: tuple[float, ...], end: tuple[float, ...], duration_s: float
    ) -> JointTrajectory:
        """The straight joint move from `start` to `end`, timed as `_timed_through`
        times it."""
        return self._timed_through((start, end), duration_s)

    def _timed_through(self, waypoints, duration_s: float) -> JointTrajectory:
        """The move through `waypoints`, over the longer of `duration_s` and the
        time the joint velocity and acceleration caps allow."""
        return JointTrajectory.through(
            waypoints,
            self._config.max_joint_velocity_rad_s,
            self._config.max_joint_acceleration_rad_s2,
            duration_s,
        )

    def _measured_start(self) -> _PathStart | None:
        """Where a joint path starts: the measured joints, and those joints
        clamped into the joint limits. None without fresh follower state."""
        measured = self._coordinator.fresh_measured_joints()
        if measured is None:
            return None
        return _PathStart(measured=measured, held=self._limits.clamp(measured))

    async def _plan_joint_path(
        self, start: _PathStart, goal: _JointPathGoal
    ) -> JointTrajectory:
        """The trajectory of `goal` from where `start` holds the arm through
        its waypoints, or Refusal with the kind the goal fails with, running
        none of the path: `precondition_failed` when the measured joints of
        `start` lie away from the goal's expected start, when it names one,
        or the arm moves away from where it holds while the path is planned;
        `rejected` when the joint velocity and acceleration caps need longer
        than MAX_REQUESTED_DURATION_S for the path; `resource_unavailable`
        when the follower stops reporting. Once the expected start is met,
        the arm is commanded to hold where `start` holds it, its measured
        joints moved inside the joint limits where it stood past one, until
        the plan is installed. The path is planned off the event loop, so a long path
        never stalls the control tick."""
        if goal.expected_start is not None:
            self._require_start_at_expected(start.measured, goal.expected_start)
        self._coordinator.hold_arm(start.held)
        profile = await asyncio.to_thread(
            JointTrajectory.through,
            (start.held, *goal.waypoints),
            self._config.max_joint_velocity_rad_s,
            self._config.max_joint_acceleration_rad_s2,
            goal.duration_s,
        )
        _require_within_move_ceiling(profile, "path", "split it into paths of fewer waypoints")
        self._require_still_at(start.held)
        return profile

    def _past_start_tolerance(
        self, joints: tuple[float, ...], reference: tuple[float, ...]
    ) -> tuple[int, float] | None:
        """The joint of `joints` (from 0) farthest past the start tolerance
        from `reference`, and how far it stands, or None while every joint
        is within it."""
        tolerance_rad = self._config.start_tolerance_rad
        return joint_past_tolerance(joints, reference, (tolerance_rad,) * len(ARM.joints))

    def _require_start_at_expected(
        self, measured: tuple[float, ...], expected: tuple[float, ...]
    ) -> None:
        """Raise Refusal with `precondition_failed`, naming the joint from 1
        in the arm's joint order, unless every joint of `measured`, the
        joints the follower measured as the path starts, stands within the
        start tolerance of `expected`."""
        past = self._past_start_tolerance(measured, expected)
        if past is None:
            return
        joint, error = past
        raise Refusal(
            FailureKind.PRECONDITION_FAILED,
            f"{ARM.name} stands {error:.3f} rad from expected_start_joint_positions at joint "
            f"{joint + 1}, past the {self._config.start_tolerance_rad:.3f} rad start "
            "tolerance; plan the path from where the arm stands",
        )

    def _require_still_at(self, held: tuple[float, ...]) -> None:
        """Raise Refusal unless the measured joints, clamped into the joint
        limits as `held` is, stand within the start tolerance of `held`, the
        joints the path was planned from and the arm held at: with
        `precondition_failed`, naming the joint from 1 in the arm's joint
        order, when the arm moved away from `held` while the path was
        planned, and with `resource_unavailable` when the follower stopped
        reporting."""
        measured = self._coordinator.fresh_measured_joints()
        if measured is None:
            raise Refusal(FOLLOWER_SILENT.kind, FOLLOWER_SILENT.message)
        past = self._past_start_tolerance(self._limits.clamp(measured), held)
        if past is None:
            return
        joint, error = past
        raise Refusal(
            FailureKind.PRECONDITION_FAILED,
            f"{ARM.name} stands {error:.3f} rad at joint {joint + 1} from where it stood when "
            f"the path was taken, past the {self._config.start_tolerance_rad:.3f} rad start "
            "tolerance; send the path again",
        )

    def _admit_gripper_move(
        self, opening: float, max_effort: float | None, settle_timeout_s: float
    ) -> GripperPlan:
        if not math.isfinite(opening):
            raise Refusal(FailureKind.REJECTED, "non-finite gripper opening")
        if not 0.0 <= opening <= 1.0:
            raise Refusal(FailureKind.REJECTED, f"opening {opening} outside [0, 1]")
        max_effort = _require_positive_if_given(
            "max_effort", max_effort, "the configured ceiling"
        )
        settle_timeout_s = _require_duration(settle_timeout_s, "settle_timeout_s")
        # Same disposition as the streamed path: the opening runs and the
        # effort preference is dropped, not refused.
        note_ignored_max_effort(self._effort_unsupported, max_effort is not None, "move_gripper")
        return self._claim_gripper_for(opening, settle_timeout_s)

    def _claim_gripper_for(self, opening: float, settle_timeout_s: float) -> GripperPlan:
        """Claim the gripper's busy slot and install its ramp to `opening`,
        which settles within `settle_timeout_s`, or raise Refusal, in the
        order every gripper goal is refused: no fresh gripper state, a leader
        streaming the gripper, a gripper goal in flight. A refused goal
        leaves the slot unclaimed."""
        anchor = _admit_limb(
            self._gate.state(),
            self._coordinator.gripper_anchor(),
            self._coordinator.leader_streams_gripper,
            self._coordinator.try_claim_gripper,
            GRIPPER_WORDS,
        )
        try:
            return self._coordinator.adopt_gripper_plan(opening, settle_timeout_s, anchor)
        except BaseException:
            self._coordinator.release_gripper()
            raise

    def _admit_pose_move(self, fields: _PoseFields, goal: PoseGoal) -> PoseMove:
        """Claim the arm for the goal of `fields`, its target placed as `goal`;
        the verified IK solve runs in the drive task so a hard pose never
        stalls the event loop inside the goal decide callback, failing the
        accepted goal when no solution exists."""
        move = _pose_move(goal, fields)
        self._claim_arm_for(move)
        return move

    async def _placed_goal(self, target: Stamped[PoseTarget], duration_s: float) -> PoseGoal:
        """The goal of `target`, placed in the robot frame by the robot's tree,
        or Refusal with the failure kind of the lookup."""
        placed = await self._placer.place(target, "the target")
        return _goal_of(placed.value, duration_s)

    def _free_arm_anchor(self) -> tuple[float, ...]:
        """Where a move of the arm starts from. Raises Refusal, in the order
        every arm goal and check is refused: the fleet hold, no fresh
        follower state, a leader streaming the arm, an arm goal in flight.
        Claims nothing."""
        anchor = _check_limb_free(
            self._gate.state(),
            self._coordinator.arm_anchor(),
            self._coordinator.leader_streams_arm,
            ARM_WORDS,
        )
        if self._coordinator.arm_busy:
            raise Refusal(FailureKind.PRECONDITION_FAILED, ARM_WORDS.busy)
        return anchor

    def _claim_free_arm(self) -> tuple[float, ...]:
        """Claim the arm's busy slot: the anchor its move starts from. Raises
        Refusal, and claims nothing, as _free_arm_anchor does."""
        return _admit_limb(
            self._gate.state(),
            self._coordinator.arm_anchor(),
            self._coordinator.leader_streams_arm,
            self._coordinator.try_claim_arm,
            ARM_WORDS,
        )

    def _claim_arm_for(self, move: JointPathMove | PoseMove | HomeMove) -> None:
        """Claim the arm's busy slot for `move`, whose drive installs its
        plan: `move` is an unstarted goal from here on, which a robot stop
        ends (see Coordinator.track_unstarted_arm_goal). Raises Refusal, and
        claims nothing, as _free_arm_anchor does."""
        self._claim_free_arm()
        self._coordinator.track_unstarted_arm_goal(move.unstarted)

    def _admit_posture(self, target: tuple[float, ...], duration_s: float) -> ArmPlan:
        """A posture move completes once the arm settles at the posture
        (POSTURE_SETTLE), and reports the measured grasp point. It claims the
        arm alone, and sends the gripper no command."""
        _require_duration(duration_s, "duration_s")
        return self._admit_trajectory(target, duration_s, POSTURE_SETTLE, NO_CONTACT_CHECK_M)

    def _admit_home(self, target: tuple[float, ...], duration_s: float) -> HomeMove:
        """Claim the gripper and the arm for a move_to_home goal to `target`
        and install the close of the gripper, or raise Refusal, in this
        order: a duration out of its bound; the refusals of an arm goal; an
        arm move that the joint limits cannot run within the ceiling from
        where the arm stands; the refusals of the close (see _claim_close).
        A refused goal leaves no limb claimed."""
        _require_duration(duration_s, "duration_s")
        self._move_within_ceiling(self._free_arm_anchor(), target, duration_s, POSTURE_SETTLE)
        close = self._claim_close()
        move = HomeMove(close=close, target=target, duration_s=duration_s, settle=POSTURE_SETTLE)
        try:
            self._claim_arm_for(move)
        except BaseException:
            # A failure between the two claims must not hold the gripper.
            self._walk_back_close(close)
            raise
        return move

    def _claim_close(self) -> GripperPlan | None:
        """The close of the gripper for a move_to_home goal, installed with
        the gripper claimed. None, with nothing claimed, for a gripper with no
        fresh state: the goal leaves a gripper it cannot see as it stands, so
        a robot with a silent gripper still parks its arm. Raises Refusal, and
        claims nothing: a leader streaming the gripper, a gripper goal in
        flight, then, with `rejected`, a close whose travel at the gripper
        rate takes longer than _CLOSE_TRAVEL_TIMEOUT_S."""
        if self._coordinator.gripper_anchor() is None:
            log("move_to_home: the gripper reports no state and gets no close")
            return None
        close = self._claim_gripper_for(_CLOSED_OPENING, _CLOSE_SETTLE_TIMEOUT_S)
        rate = self._config.max_gripper_rate_frac_s
        travel_s = abs(close.chase_base - close.target) / rate
        if travel_s <= _CLOSE_TRAVEL_TIMEOUT_S:
            return close
        self._walk_back_close(close)
        raise Refusal(
            FailureKind.REJECTED,
            f"the gripper takes {travel_s:.1f} s to close at {rate} of its travel per second, "
            f"past the {_CLOSE_TRAVEL_TIMEOUT_S:.0f} s the close of move_to_home may travel; "
            "raise max_gripper_rate_frac_s",
        )

    def _walk_back_close(self, close: GripperPlan | None) -> None:
        """Abort the close of a move_to_home goal and free its gripper.
        Nothing for a goal with no close, which claimed no gripper."""
        if close is None:
            return
        self._coordinator.abort_gripper_plan(close)
        self._coordinator.release_gripper()

    # ----------------------------------------------------- decide constructors

    def decide_arm_joints(self, module, pending: PendingSlot):
        def decide(request):
            def admit():
                d = request.data
                _require_arm_name(d.arm_name)
                return self._admit_arm_move(
                    tuple(d.joint_positions),
                    d.duration_s,
                    tuple(d.settle_tolerances_rad),
                    d.settle_timeout_s,
                    d.contact_gap_m,
                )

            return self._decide(module, admit, pending)

        return decide

    def decide_joint_path(self, pending: PendingSlot):
        def decide(request):
            def admit():
                d = request.data
                return self._admit_joint_path(
                    d.arms, d.duration_s, d.settle_timeout_s, d.contact_gap_m
                )

            return self._decide(execute_joint_path, admit, pending)

        return decide

    def decide_posture(self, module, target: tuple[float, ...], pending: PendingSlot):
        def decide(request):
            return self._decide(
                module,
                lambda: self._admit_posture(target, request.data.duration_s),
                pending,
            )

        return decide

    def decide_home(self, module, target: tuple[float, ...], pending: PendingSlot):
        def decide(request):
            return self._decide(
                module,
                lambda: self._admit_home(target, request.data.duration_s),
                pending,
            )

        return decide

    def decide_pose(self, module, pending: PendingSlot):
        """The decide of move_arm: every value parsed, then the target placed
        by the robot's tree, then the arm claimed; a refusal of any step
        refuses the goal, and a placement that fails claims nothing."""

        async def decide(request):
            d = request.data
            try:
                _require_arm_name(d.arm_name)
                fields = _pose_fields(d)
                goal = await self._placed_goal(fields.target, fields.duration_s)
            except Exception as e:
                return _refused(module, e)
            return await self._decide(
                module, lambda: self._admit_pose_move(fields, goal), pending
            )

        return decide

    def decide_gripper(self, module, pending: PendingSlot):
        def decide(request):
            def admit():
                d = request.data
                _require_gripper_name(d.gripper_name)
                return self._admit_gripper_move(d.opening, d.max_effort, d.settle_timeout_s)

            return self._decide(module, admit, pending)

        return decide

    async def _decide(self, module, admit, pending: PendingSlot):
        """The decision on a goal of `module` that `admit()` admits, confirmed
        as _confirmed confirms a halt; an accepted goal leaves its plan in
        `pending`."""
        try:
            plan = await self._confirmed(admit)
        except Exception as e:
            return _refused(module, e)
        pending.plan = plan
        return module.GoalDecision.accept()

    def abandon(self, pending: PendingSlot) -> None:
        """Walk back an admission whose goal never materialized: abort any
        installed plan and release the limb it claimed."""
        plan = pending.take()
        if plan is None:
            return
        if isinstance(plan, ArmPlan):
            self._coordinator.abort_arm_plan(plan)
            self._coordinator.release_arm()
        elif isinstance(plan, HomeMove):
            # The close is installed, and the arm move is not planned yet.
            self._walk_back_close(plan.close)
            self._coordinator.release_arm()
        elif isinstance(plan, (JointPathMove, PoseMove)):
            # Nothing installed yet: the planning had not run. Only the
            # claim is walked back.
            self._coordinator.release_arm()
        else:
            self._coordinator.abort_gripper_plan(plan)
            self._coordinator.release_gripper()

    # -------------------------------------------------------------- execution

    async def _wait_out(self, ctx, plan, abort) -> _PlanEnd:
        """Wait out the plan, a cancel or a stop, and give how the plan ended
        for its goal. A stop has already cut the plan, and the plan ends
        cancelled with the stop's reason; a plan the coordinator failed ends
        failed with its kind; a cancel of the goal cuts the plan with
        `abort`, and the plan ends cancelled with the reason of the cancel.
        A wait that ends with the plan still running and no cancel of the
        goal cuts the plan too, and the plan ends failed."""
        cancel_task = asyncio.ensure_future(ctx.cancel_signal())
        done_task = asyncio.ensure_future(plan.done.wait())
        try:
            await asyncio.wait([cancel_task, done_task], return_when=asyncio.FIRST_COMPLETED)
            if plan.stopped is not None:
                return _Cancelled(plan.stopped)
            if plan.failed is not None:
                return _Failed(plan.failed)
            if plan.done.is_set():
                return _Completed()
            abort(plan)
            reason = ctx.cancel_reason()
            if reason is None:
                return _Failed(_CANCEL_SIGNAL_BROKE)
            return _Cancelled(reason)
        finally:
            cancel_task.cancel()
            done_task.cancel()

    async def _finish_plan(self, ctx, plan, abort, results, started: float) -> None:
        """Wait out the plan as _wait_out does, and end the goal.
        results(action_time) builds the result fields and runs after any
        abort, so it reads the plan where it stopped."""
        try:
            end = await self._wait_out(ctx, plan, abort)
            action_time = time.monotonic() - started
            await _end_goal(ctx, end, lambda: results(action_time))
        except Exception as e:
            log(f"goal completion failed: {e!r}")

    async def drive_arm(self, ctx, plan: ArmPlan) -> None:
        """Wait out the plan or a cancel, then end the goal with the measured
        landing point and whether the plan ended on contact."""

        def results(action_time):
            return list(self._final_arm_positions(plan)), plan.ended_on_contact, action_time

        await self._drive_arm_plan(ctx, plan, results)

    async def drive_joint_path(self, ctx, move: JointPathMove) -> None:
        """Plan the path of `move` and run it, as _drive_arm_move does. The
        path runs from the joints the follower measures as the drive starts,
        clamped into the joint limits, whatever setpoint the arm was sent
        last, and the arm holds there while the path is planned (see
        _plan_joint_path). The goal ends with the arm's entry, its joints
        where it stands (see _standing_joints for a goal that a stop ends
        before its plan) and whether the path ended on contact, and fails,
        running none of the path, as _plan_joint_path says."""

        async def plan_from(start):
            return await self._plan_joint_path(start, move.goal)

        def results(joints, ended_on_contact, action_time):
            arm = execute_joint_path.ResultArmsItem(
                arm_name=ARM.name,
                final_joint_positions=list(joints),
                ended_on_contact=ended_on_contact,
            )
            return [arm], action_time

        await self._drive_arm_move(
            ctx,
            move,
            move.contact_gap_m,
            _PATH_MOVE_WORDS,
            self._measured_start,
            plan_from,
            results,
            lambda start: results(self._standing_joints(start.held), False, 0.0),
        )

    async def drive_posture(self, ctx, plan: ArmPlan, kinematics, grasp_point) -> None:
        """Wait until the plan ends, a cancel comes or a stop comes. Then end
        the goal; a completed or cancelled goal gives the grasp pose of the
        arm, from the joints that the follower measures at that time, as a
        `grasp_point`, the item type of the posture's result (see
        _measured_grasp_pose)."""

        def results(_action_time):
            return self._measured_grasp_pose(kinematics, grasp_point)

        await self._drive_arm_plan(ctx, plan, results)

    async def drive_home(self, ctx, move: HomeMove, kinematics, grasp_point) -> None:
        """Close the gripper of `move` (see _close_for_home), then plan the
        arm move to home and run it, as _drive_arm_move does. The arm moves
        only once the close completed, where the jaws stand, closed or on an
        item, and a goal with no close moves the arm at once. The arm move is
        planned from where the arm stands then, has no contact check, and
        takes the requested duration of `move`: the close adds its own time. The goal ends as
        drive_posture ends it: a completed or cancelled goal gives the grasp
        pose of the arm, from the joints that the follower measures at that
        time. Every end releases the arm."""

        def grasp_pose(*_unused):
            return self._measured_grasp_pose(kinematics, grasp_point)

        async def plan_from(anchor):
            return self._move_within_ceiling(anchor, move.target, move.duration_s, move.settle)

        try:
            closed = await self._close_for_home(ctx, move, grasp_pose)
        except BaseException:
            self._coordinator.release_arm()
            raise
        if not closed:
            self._coordinator.release_arm()
            return
        await self._drive_arm_move(
            ctx,
            move,
            NO_CONTACT_CHECK_M,
            _HOME_MOVE_WORDS,
            self._coordinator.arm_anchor,
            plan_from,
            grasp_pose,
            grasp_pose,
        )

    async def _close_for_home(self, ctx, move: HomeMove, results: Callable[[], tuple]) -> bool:
        """Wait out the close of `move` and release the gripper: whether the
        arm may move. True for a close that completed and for a goal with no
        close. A close that a cancel or a stop cut, or that failed, ends the
        goal as the close ended, with `results()` for a cancelled goal, and a
        wait that raises fails the goal with `attempt_failed`: False."""
        if move.close is None:
            return True
        try:
            closed = await self._wait_out(ctx, move.close, self._coordinator.abort_gripper_plan)
        except Exception as e:
            log(f"move_to_home close failed: {e!r}")
            await self._end_unstarted(
                move,
                ctx.fail,
                FailureKind.ATTEMPT_FAILED,
                f"the close of the gripper failed: {e!r}",
            )
            return False
        finally:
            self._coordinator.release_gripper()
        if isinstance(closed, _Completed):
            return True
        await self._end_unstarted(move, _end_goal, ctx, closed, results)
        return False

    async def _end_unstarted(
        self, move: JointPathMove | PoseMove | HomeMove, end, *args
    ) -> None:
        """End the goal of `move` before its plan is installed, with
        `end(*args)` as _end_guarded runs it: a robot stop from here on ends
        the goal no more and names no limb for it."""
        self._coordinator.end_unstarted_arm_goal(move.unstarted)
        await _end_guarded(end, *args)

    async def _drive_arm_plan(self, ctx, plan: ArmPlan, results) -> None:
        """Finish the goal of an installed arm `plan` with `results`, then
        release the arm."""
        try:
            await self._finish_plan(
                ctx, plan, self._coordinator.abort_arm_plan, results, time.monotonic()
            )
        finally:
            self._coordinator.release_arm()

    async def _drive_arm_move(
        self,
        ctx,
        move: JointPathMove | PoseMove | HomeMove,
        contact_gap_m: float,
        words: _MoveWords,
        find_start: Callable[[], _Start | None],
        plan_from: Callable[[_Start], Awaitable[JointTrajectory]],
        results: Callable[[tuple[float, ...], bool, float], tuple],
        unmoved_results: Callable[[_Start], tuple],
    ) -> None:
        """Plan `move` from `find_start()`, where it starts, or None without
        fresh follower state, install the trajectory with the move's settle
        and `contact_gap_m`, wait it out as _finish_plan does, and release
        the arm. A move with no start fails with `resource_unavailable`.
        `plan_from(start)` plans the trajectory, or raises Refusal with the
        kind and the message the goal fails with, nothing installed; any
        other exception fails the goal with `attempt_failed`, its message led
        by the planning of `words`, the caller's name for it. A robot stop
        since admission ends the goal cancelled with the message of the first
        such stop and `unmoved_results(start)`, and the clock going back
        since then fails it with CLOCK_WENT_BACK, nothing installed: either
        one before the planning, and either one during it whose planning
        gives a trajectory. A planning that raises fails the goal as above,
        whether or not one came during it. Otherwise the goal ends
        with `results(joints, ended_on_contact, action_time)`: `joints` where
        the arm stands as the goal ends (see _final_arm_positions),
        `ended_on_contact` whether the plan completed on contact,
        `action_time` the wall-clock time of the action. Any other exception
        ahead of the wait for the plan fails the goal with `attempt_failed`,
        its message led by the goal of `words`."""
        try:
            start = find_start()
            if start is None:
                await self._end_unstarted(
                    move, ctx.fail, FOLLOWER_SILENT.kind, FOLLOWER_SILENT.message
                )
                return

            async def cut() -> bool:
                """Whether a robot stop or the clock going back cut the goal
                since its admission, ending it when one did."""
                if move.unstarted.stopped is not None:
                    end = _Cancelled(move.unstarted.stopped)
                elif move.unstarted.failed is not None:
                    end = _Failed(move.unstarted.failed)
                else:
                    return False
                await self._end_unstarted(
                    move, _end_goal, ctx, end, lambda: unmoved_results(start)
                )
                return True

            if await cut():
                return
            started = time.monotonic()
            try:
                profile = await plan_from(start)
            except Refusal as e:
                await self._end_unstarted(move, ctx.fail, e.kind, str(e))
                return
            except Exception as e:
                # A planning surprise ends the accepted goal too, so its
                # caller gets an answer.
                log(f"{words.planning} failed: {e!r}")
                await self._end_unstarted(
                    move, ctx.fail, FailureKind.ATTEMPT_FAILED, f"{words.planning} failed: {e!r}"
                )
                return
            if await cut():
                return
            plan = self._coordinator.adopt_arm_plan(profile, move.settle, contact_gap_m)
            await self._finish_plan(
                ctx,
                plan,
                self._coordinator.abort_arm_plan,
                lambda action_time: results(
                    self._final_arm_positions(plan), plan.ended_on_contact, action_time
                ),
                started,
            )
        except Exception as e:
            # Past the planning, a surprise ahead of the wait for the plan:
            # the goal has no end yet, and its caller gets one.
            log(f"{words.goal} failed: {e!r}")
            await self._end_unstarted(
                move, ctx.fail, FailureKind.ATTEMPT_FAILED, f"{words.goal} failed: {e!r}"
            )
        finally:
            self._coordinator.release_arm()

    async def _plan_pose(self, solver, seed, goal: PoseGoal) -> JointTrajectory:
        """The trajectory of `goal` from `seed`: through the walk of the straight
        line to the goal, resting at no sample before the end, in the requested
        duration, floored by the joint velocity and acceleration caps. _PlanRefused
        with the reason when no line reaches the goal inside the joint limits, and
        Refusal when the caps push the duration past the ceiling. The walk runs off
        the event loop."""
        walk = await asyncio.to_thread(
            solver.walk_line, seed, goal.position, goal.orientation, self._limits
        )
        if walk is None:
            raise _PlanRefused(
                NOT_PLANNED if goal.orientation is None else NOT_PLANNED_NAMING_ORIENTATION
            )
        profile = self._timed_through(distinct_joint_waypoints(walk), goal.duration_s)
        _require_within_move_ceiling(profile, "move", _SPLIT_INTO_SHORTER_MOVES)
        return profile

    async def check_arm_move(
        self,
        arm_name: str,
        target,
        duration_s: float,
        solver,
    ) -> PlanCheck:
        """Whether a move_arm goal with these fields has a plan from
        where the arm is, without moving, the reason being the words of the
        goal's failure, its target placed as the goal's is placed. Raises
        Refusal with the kind and the message of the goal's refusal, in the
        same order as a goal: a field that move_arm does not take, a target
        the tree cannot place, the fleet hold, confirmed as a goal's is, no
        fresh follower state, a leader streaming the arm, an arm goal in
        flight; and with `attempt_failed` when the solve raises."""
        _require_arm_name(arm_name)
        stamped = _stamped_target(target)
        goal = await self._placed_goal(stamped, _require_duration(duration_s, "duration_s"))
        seed = await self._confirmed(self._free_arm_anchor)
        try:
            profile = await self._plan_pose(solver, seed, goal)
        except Refusal as e:
            return PlanCheck(reachable=False, reason=str(e), duration_s=0.0)
        except Exception as e:
            log(f"pose solve failed: {e!r}")
            raise Refusal(FailureKind.ATTEMPT_FAILED, f"pose solve failed: {e!r}") from e
        return PlanCheck(reachable=True, reason="", duration_s=profile.duration_s)

    def stop_moves(self, reason: str) -> list[str]:
        """End every goal for the robot stop, as Coordinator.stop_all ends
        them: the names of the limbs whose goal it ended, sorted by name."""
        message = stop_reason(reason)
        log(f"stop requested: {message}")
        return self._coordinator.stop_all(message)

    async def request_stop(self, reason: str) -> list[str]:
        """Hand the robot stop to the control loop, which runs it as
        stop_moves does once it wakes for it (see take_stops), and give its
        answer. Raises Refusal with `attempt_failed` when the loop
        does not take and answer it within the stop_answer_timeout_s of the
        config; the loop runs it once it takes it."""
        answer = asyncio.get_running_loop().create_future()
        self._stops.append((reason, answer))
        self._stop_handed.set()
        timeout_s = self._config.stop_answer_timeout_s
        try:
            return await asyncio.wait_for(answer, timeout_s)
        except TimeoutError:
            message = (
                f"the control loop did not answer within {timeout_s:g}s: call again, and check "
                "the node's log for what holds up the control loop"
            )
            log(f"stop: {message}")
            raise Refusal(FailureKind.ATTEMPT_FAILED, message) from None

    async def stops_handed(self) -> None:
        """Return once a robot stop is handed to the control loop and not
        taken yet."""
        await self._stop_handed.wait()

    def take_stops(self) -> None:
        """Run each robot stop handed to the control loop since it last took
        them, in the order they came, as stop_moves does, and answer each one
        whose caller still waits: with the limbs it stopped, or with Refusal
        `attempt_failed` naming the error of a stop that raised, the stops
        after it running on. The control loop calls it at each of its
        wakes."""
        self._stop_handed.clear()
        stops, self._stops = self._stops, []
        for reason, answer in stops:
            try:
                stopped = self.stop_moves(reason)
            except Exception as e:  # pylint: disable=W0718
                log(f"robot stop failed: {e!r}")
                if not answer.done():
                    answer.set_exception(
                        Refusal(
                            FailureKind.ATTEMPT_FAILED,
                            f"the control loop failed the robot stop: {e!r}: call again, and check "
                            "the node's log for the failure",
                        )
                    )
                continue
            if not answer.done():
                answer.set_result(stopped)

    async def drive_pose(self, ctx, move: PoseMove, solver, kinematics) -> None:
        """Solve the pose of `move` and run the move, as _drive_arm_move does;
        the goal ends with the grasp pose of the joints where the arm stands
        (see _standing_pose for a goal that a stop ends before its plan) and
        whether the move ended on contact.
        The solve runs off the event loop on a solver dedicated to
        point-to-point goals (the control tick's streaming solver is a
        separate instance). A pose with no plan fails the goal with
        `unreachable`."""

        async def plan_from(anchor):
            return await self._plan_pose(solver, anchor, move.goal)

        def results(joints, ended_on_contact, action_time):
            return self._final_pose(kinematics, joints), ended_on_contact, action_time

        await self._drive_arm_move(
            ctx,
            move,
            move.contact_gap_m,
            _POSE_MOVE_WORDS,
            self._coordinator.arm_anchor,
            plan_from,
            results,
            lambda _anchor: (self._standing_pose(kinematics), False, 0.0),
        )

    async def drive_gripper(self, ctx, plan: GripperPlan) -> None:
        def results(action_time):
            return _settled(plan), self._final_opening(plan), action_time

        try:
            await self._finish_plan(
                ctx, plan, self._coordinator.abort_gripper_plan, results, time.monotonic()
            )
        finally:
            self._coordinator.release_gripper()

    # ---------------------------------------------------------------- results

    def _final_arm_positions(self, plan: ArmPlan) -> tuple[float, ...]:
        """Prefer the measured landing point; fall back to where the
        trajectory stopped."""
        measured = self._coordinator.fresh_measured_joints()
        if measured is not None:
            return measured
        return self._coordinator.trajectory_stands(plan)

    def _measured_grasp_pose(self, kinematics, grasp_point) -> tuple[str, float, list[str], list]:
        """The pose fields of a posture result: (frame, timestamp, arm_names,
        grasp_points), each grasp point a `grasp_point`, the item type of the
        posture's result. The pose is the forward kinematics of the measured
        joints, in the robot frame at their capture time. A posture result
        gives only a measured pose. Thus, when the follower state is stale,
        arm_names and grasp_points are empty and the timestamp is the node's
        clock now, the time of the check that found no fresh pose."""
        measured = self._coordinator.fresh_measured_joints()
        if measured is None:
            return ROBOT_FRAME, self._now_s(), [], []
        position, orientation = kinematics.forward_kinematics(measured)
        timestamp = self._coordinator.measured_joints.wire_timestamp_s
        point = grasp_point(position=list(position), orientation=list(orientation))
        return ROBOT_FRAME, timestamp, [ARM.name], [point]

    def _final_pose(self, kinematics, joints: tuple[float, ...]) -> move_arm.ResultFinalPose:
        """The grasp-point pose of `joints`, the joints a move_arm result
        reports (see _final_arm_positions and _standing_pose), in the robot
        frame: at the capture time of the fresh measured joints when they are
        `joints`, else at the node's clock now, the time the backbone holds the
        arm commanded at them."""
        position, orientation = kinematics.forward_kinematics(joints)
        measured = self._coordinator.fresh_measured_joints()
        timestamp = (
            self._coordinator.measured_joints.wire_timestamp_s
            if measured is not None and tuple(measured) == tuple(joints)
            else self._now_s()
        )
        return move_arm.ResultFinalPose(
            frame=ROBOT_FRAME,
            timestamp=timestamp,
            position=list(position),
            orientation=list(orientation),
        )

    def _standing_pose(self, kinematics) -> move_arm.ResultFinalPose:
        """Where the grasp point stands with no plan installed, as a move
        that never ran reports it: the pose of the fresh measured joints,
        else of the joints commanded last, else no pose (_no_pose)."""
        joints = self._coordinator.fresh_measured_joints()
        if joints is None:
            joints = self._coordinator.commanded_arm
        if joints is None:
            return _no_pose(self._now_s())
        return self._final_pose(kinematics, joints)

    def _standing_joints(self, anchor: tuple[float, ...]) -> tuple[float, ...]:
        """Where the arm stands with no plan installed, as a move that never
        ran reports it: the fresh measured joints, else `anchor`, the joints
        its drive planned from."""
        measured = self._coordinator.fresh_measured_joints()
        return anchor if measured is None else measured

    def _final_opening(self, plan: GripperPlan) -> float:
        """The opening measured when the plan completed. Otherwise prefer the
        measured opening; fall back to where the ramp stood when the plan was
        cut."""
        if plan.completed_on is not None:
            return plan.completed_on
        measured = self._coordinator.fresh_measured_gripper()
        if measured is not None:
            return measured
        assert plan.frozen is not None, "a plan that did not complete was cut"
        return plan.frozen


def _stamped_target(target) -> Stamped[PoseTarget]:
    """The target of a move_arm goal or a check_arm_move request, in its frame
    or, with none, in the robot frame, at its time, its orientation
    normalized, or Refusal with `rejected` saying what to send: a value that
    is not finite, an orientation of other than four entries or whose squared
    norm lies 0.01 or more from 1, or an empty frame."""
    try:
        value = PoseTarget.parse(target.position, target.orientation)
        return Stamped.parse(frame_of(target.frame), target.timestamp, value)
    except GeometryError as e:
        raise Refusal(FailureKind.REJECTED, f"the target: {e}") from None


def _goal_of(target: PoseTarget, duration_s: float) -> PoseGoal:
    """The goal of `target`, placed in the robot frame, taking `duration_s`."""
    return PoseGoal(
        position=target.position.position,
        orientation=None if target.orientation is None else target.orientation.xyzw,
        duration_s=duration_s,
    )


def _pose_fields(d) -> _PoseFields:
    """The fields of the move_arm goal `d`, or Refusal with `rejected`: a
    target no contract takes, a duration or a timeout out of its bound, a
    tolerance that is no bar, or a contact gap that is no gap."""
    return _PoseFields(
        target=_stamped_target(d.target),
        duration_s=_require_duration(d.duration_s, "duration_s"),
        position_tolerance_m=_require_tolerance(
            d.settle_position_tolerance_m, "settle_position_tolerance_m"
        ),
        orientation_tolerance_rad=_require_tolerance(
            d.settle_orientation_tolerance_rad, "settle_orientation_tolerance_rad"
        ),
        settle_timeout_s=_require_duration(d.settle_timeout_s, "settle_timeout_s"),
        contact_gap_m=_require_contact_gap(d.contact_gap_m),
    )


def _pose_move(goal: PoseGoal, fields: _PoseFields) -> PoseMove:
    """The move_arm goal `goal`, its target placed, settling as `fields`
    asks."""
    settle = PoseSettle(
        position=goal.position,
        orientation=goal.orientation,
        position_tolerance_m=fields.position_tolerance_m,
        orientation_tolerance_rad=fields.orientation_tolerance_rad,
        timeout_s=fields.settle_timeout_s,
    )
    return PoseMove(
        goal=goal,
        settle=settle,
        contact_gap_m=fields.contact_gap_m,
    )


def _refused(module, error: Exception):
    """The refusal of a goal of `module` for `error`: a Refusal with its kind
    and reason, and any other error with `attempt_failed`, since no admission
    failure may escape into the generated server loop."""
    if isinstance(error, Refusal):
        return module.GoalDecision.refuse(error.kind, str(error))
    log(f"goal admission failed unexpectedly: {error!r}")
    return module.GoalDecision.refuse(FailureKind.ATTEMPT_FAILED, f"admission failed: {error!r}")


def _the_arm_entry(
    arms: Sequence[execute_joint_path.GoalRequestDataArmsItem],
) -> execute_joint_path.GoalRequestDataArmsItem:
    """The entry of this robot's arm in an execute_joint_path goal's `arms`,
    or Refusal with `rejected`: an entry naming another arm, or arms that do
    not name the arm once."""
    for entry in arms:
        _require_arm_name(entry.arm_name)
    if len(arms) != 1:
        raise Refusal(
            FailureKind.REJECTED, f'arms must name this robot\'s arm, "{ARM.name}", once'
        )
    return arms[0]


def _joint_path_goal(
    arm: execute_joint_path.GoalRequestDataArmsItem, duration_s: float, limits: JointLimits
) -> _JointPathGoal:
    """The joint path of the goal entry `arm`, each waypoint inside `limits`
    (a joint at most LIMIT_SLACK_RAD outside its limits runs at the limit), or
    Refusal with `rejected`: no waypoint, a non-finite joint position, a
    waypoint joint farther outside `limits`, an expected start that
    _expected_start refuses, or a duration out of its bound."""
    sent = tuple(tuple(w.joint_positions) for w in arm.waypoints)
    if not sent:
        raise Refusal(FailureKind.REJECTED, "waypoints is empty: give at least one waypoint")
    waypoints = []
    for number, waypoint in enumerate(sent, start=1):
        assert len(waypoint) == len(ARM.joints)
        if not all(math.isfinite(p) for p in waypoint):
            raise Refusal(
                FailureKind.REJECTED, f"waypoint {number} has a non-finite joint position"
            )
        outside = limits.first_outside(waypoint)
        if outside is not None:
            raise Refusal(FailureKind.REJECTED, f"waypoint {number} puts {outside}")
        waypoints.append(limits.clamp(waypoint))
    return _JointPathGoal(
        waypoints=tuple(waypoints),
        expected_start=_expected_start(arm.expected_start_joint_positions),
        duration_s=_require_duration(duration_s, "duration_s"),
    )


def _expected_start(positions: Sequence[float] | None) -> tuple[float, ...] | None:
    """The joints a joint path expects the arm to stand at: None for a goal
    that leaves expected_start_joint_positions out, which is not checked, or
    Refusal with `rejected` for another length than the arm's joints, an
    empty one included, or a non-finite position."""
    if positions is None:
        return None
    if len(positions) != len(ARM.joints):
        raise Refusal(
            FailureKind.REJECTED,
            f"expected_start_joint_positions has {len(positions)} joint positions: give one "
            f"per joint of the arm, {len(ARM.joints)}, or leave it out for no start check",
        )
    if not all(math.isfinite(p) for p in positions):
        raise Refusal(
            FailureKind.REJECTED, "expected_start_joint_positions has a non-finite joint position"
        )
    return tuple(positions)


def _joint_settle(tolerances_rad: tuple[float, ...], timeout_s: float) -> JointSettle:
    """The settle of a move_arm_joints or execute_joint_path goal, or
    Refusal: a positive finite tolerance per joint of the arm, and a
    timeout."""
    assert len(tolerances_rad) == len(ARM.joints)
    if not all(math.isfinite(v) and v > 0.0 for v in tolerances_rad):
        raise Refusal(
            FailureKind.REJECTED, "each settle_tolerances_rad entry must be a positive number"
        )
    return JointSettle(
        tolerances_rad=tuple(tolerances_rad),
        timeout_s=_require_duration(timeout_s, "settle_timeout_s"),
    )


def _require_duration(value: float, field: str) -> float:
    """`value`, the seconds the wire field `field` carries, or Refusal
    unless it is within the contract's bound."""
    if not (math.isfinite(value) and 0.0 <= value <= MAX_REQUESTED_DURATION_S):
        raise Refusal(
            FailureKind.REJECTED,
            f"{field} must be a number of seconds from 0 to {MAX_REQUESTED_DURATION_S:.0f}",
        )
    return value


def _require_tolerance(value: float, field: str) -> float:
    """`value`, the bar the wire field `field` carries, or Refusal unless
    it is positive and finite."""
    if not (math.isfinite(value) and value > 0.0):
        raise Refusal(FailureKind.REJECTED, f"{field} must be a positive number")
    return value


def _require_positive_if_given(
    field: str, value: float | None, when_absent: str
) -> float | None:
    """`value`, what the wire field `field` carries: None for a goal that
    leaves it out, which gives `when_absent`, or Refusal unless it is
    positive and finite."""
    try:
        return require_positive_if_given(field, value, when_absent)
    except ValueError as e:
        raise Refusal(FailureKind.REJECTED, str(e)) from None


def _require_contact_gap(value: float | None) -> float:
    """The contact gap (m) of a goal whose wire field contact_gap_m carries
    `value`: NO_CONTACT_CHECK_M for a goal that leaves it out, else `value`,
    or Refusal unless it is positive and finite."""
    gap_m = _require_positive_if_given("contact_gap_m", value, "no contact check")
    return NO_CONTACT_CHECK_M if gap_m is None else gap_m


def _require_within_move_ceiling(profile: JointTrajectory, what: str, remedy: str) -> None:
    """Refuse with `rejected` a trajectory past MAX_REQUESTED_DURATION_S. The
    requested duration is at most that ceiling, so such a trajectory runs at
    the floor that the joint velocity and acceleration caps set for it."""
    if profile.duration_s <= MAX_REQUESTED_DURATION_S:
        return
    raise Refusal(
        FailureKind.REJECTED,
        f"the joint velocity and acceleration caps take {profile.duration_s:.1f} s to run "
        f"this {what}, past the {MAX_REQUESTED_DURATION_S:.0f} s a move may take; {remedy}",
    )


def _ceiling_words(settle) -> tuple[str, str]:
    """What a move of `settle` is called and what a caller does about it past the
    ceiling; a caller cannot split a posture, the move that settles by
    POSTURE_SETTLE."""
    if settle is POSTURE_SETTLE:
        return "posture move", _RAISE_THE_JOINT_LIMITS
    return "move", _SPLIT_INTO_SHORTER_MOVES


def _require_unheld(hold: HaltState) -> None:
    """Refusal while robot_stop's fleet hold holds the robot in `hold`: with
    `halted` while the stack is halted, and with `resource_unavailable` while
    the backbone has no fleet listing."""
    held = refusal(hold)
    if held is not None:
        raise Refusal(FailureKind(held.kind.value), held.message)


def _check_limb_free(
    hold: HaltState, anchor, leader_streams: Callable[[], bool], words: _LimbWords
):
    """`anchor`, where a move of one limb starts from, or Refusal in this
    order: the fleet hold in `hold` (_require_unheld); no fresh follower
    state of the limb (`anchor` is None), `resource_unavailable`; a leader
    streaming the limb, `leader_streaming`."""
    _require_unheld(hold)
    if anchor is None:
        raise Refusal(FailureKind.RESOURCE_UNAVAILABLE, words.no_fresh_state)
    if leader_streams():
        raise Refusal(FailureKind.LEADER_STREAMING, words.leader_streaming)
    return anchor


def _admit_limb(
    hold: HaltState,
    anchor,
    leader_streams: Callable[[], bool],
    try_claim: Callable[[], bool],
    words: _LimbWords,
):
    """`anchor` once the limb's single-flight slot is claimed for a move:
    _check_limb_free, then the claim, or `precondition_failed` while the limb
    executes another move. The matching release rides the goal's drive."""
    anchor = _check_limb_free(hold, anchor, leader_streams, words)
    if not try_claim():
        raise Refusal(FailureKind.PRECONDITION_FAILED, words.busy)
    return anchor


def _require_arm_name(arm_name: str) -> None:
    if arm_name != ARM.name:
        raise Refusal(FailureKind.REJECTED, _UNKNOWN_ARM_NAME)


def _require_gripper_name(gripper_name: str) -> None:
    if gripper_name != ARM.gripper.name:
        raise Refusal(FailureKind.REJECTED, _UNKNOWN_GRIPPER_NAME)


def _settled(plan: GripperPlan) -> bool:
    """Whether the jaws of `plan` stood still before its settle timeout: a
    plan that completed at the timeout, or that a cancel or a stop cut, did
    not settle."""
    return plan.completed_on is not None and plan.still_moving_after_s is None


def _no_pose(now_s: float) -> move_arm.ResultFinalPose:
    """The final pose of a move that never ran with neither fresh measured
    joints nor a commanded setpoint to place the arm: the origin of the robot
    frame, at `now_s`, the time of the check that found no pose."""
    return move_arm.ResultFinalPose(
        frame=ROBOT_FRAME, timestamp=now_s, position=[0.0] * 3, orientation=[0.0, 0.0, 0.0, 1.0]
    )


async def _end_goal(ctx, end: _PlanEnd, results: Callable[[], tuple]) -> None:
    """End the goal of `ctx` as its plan ended: failed with the kind and the
    message of the failure and no result, or cancelled for its reason or
    completed, each with `results()`, the result fields."""
    if isinstance(end, _Failed):
        await ctx.fail(end.failure.kind, end.failure.message)
        return
    if isinstance(end, _Cancelled):
        await ctx.complete_cancelled(end.reason, *results())
        return
    await ctx.complete(*results())


async def _end_guarded(end, *args) -> None:
    """Ends the goal through `end`, the context's complete, fail or
    complete_cancelled, and logs an end the runtime refused."""
    try:
        await end(*args)
    except Exception as e:
        log(f"goal completion failed: {e!r}")
