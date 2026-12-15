"""Shared fixtures:

- a config, and a coordinator and an action layer built on one, out of the
  fleet hold, as after the first listing of a stack that is not halted, on a
  clock that moves only when a test moves it;
- the daemon's answers to the backbone's check_move, a feedback of its
  follow of the fleet, who halts the stack, and the reasons of the fleet
  hold;
- wide limits;
- the measured joints;
- a fake kinematics;
- one gripper control tick;
- an execute_joint_path goal, and the joints of its result;
- the targets and checks of the workspace tests;
- a link's pose in the robot frame, composed from the robot's transforms;
- a placer whose tree holds the robot frame alone.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from weakref import WeakKeyDictionary

import pytest
from control_core_py.geometry import product, rotate
from control_core_py.halt import (
    NO_LISTING_REASON,
    FeedEvent,
    HaltGate,
    HaltReading,
    HoldEdge,
    Listing,
    MoveCheck,
    confirm_fleet_halt,
    halt_reason,
)
from peppygen.exposed_actions.limb_motion import execute_joint_path
from peppylib.clock import PeppyClock

from so101_backbone.actions import ActionLayer
from so101_backbone.coordinator import Coordinator
from so101_backbone.failures import FailureKind, Refusal
from so101_backbone.limits import JointLimits
from so101_backbone.model import ROBOT_FRAME
from so101_backbone.params import Config, UpstreamMode
from so101_backbone.placement import Placed
from so101_backbone.reach import ReachBall

WIDE_LIMITS = JointLimits(lower=(-3.1,) * 5, upper=(3.1,) * 5)
WIDE_REACH = ReachBall(center=(0.0, 0.0, 0.0), radius=1e9)

# The joints the follower measures in the tests. They are not equal to a
# target of the tests. Thus the grasp point of the measurement is different
# from the grasp point of each target.
MEASURED = (0.0, 0.1, 0.2, 0.3, 0.4)

# Targets of the robot frame (m). The arm reaches NEAR pointing down. Its grasp
# point gets to CLOSE, but in no grasp direction: forward points 0.27 rad away
# from the plane of the arm there, and down is more than 0.1 m out of reach.
# FAR is out of the reach of the arm: farther than the arm is long (about
# 0.5 m from the pan axis), so it is short by more than FAR_SHORT_BY_MORE_THAN.
NEAR = (0.2, 0.0, 0.04)
CLOSE = (0.4, 0.1, 0.1)
FAR = (1.0, 0.0, 0.2)
FAR_SHORT_BY_MORE_THAN = 0.4

# How far (rad) each measured joint may stand from a joint path's expected
# start in the tests.
START_TOLERANCE_RAD = 0.05

# The peak acceleration (rad/s²) of each joint that joint paths are timed
# within in the tests, near the ramp of the SO-101's servos.
MAX_JOINT_ACCELERATION_RAD_S2 = 40.0

# How long (s) a robot stop waits for the control loop in the tests: a hang
# guard, which only the test of a stop that no tick takes runs out.
STOP_ANSWER_TIMEOUT_S = 10.0

# How long (s) the coordinator drives a limb on its follower's last state in
# the tests: the launchers' value.
FOLLOWER_STALE_TIMEOUT_S = 0.1

# The sentence each workspace answer of this robot, which has no perception
# camera, ends with.
NOT_CHECKED = "The view is not checked: the robot has no perception camera."


class FakeKinematics:
    """Records solve calls; scripted to succeed (echoing a fixed solution) or
    fail like a corrupted solver output."""

    def __init__(self):
        self.solution = (0.1, 0.2, 0.3, 0.4, 0.5)
        self.corrupted = False
        self.solve_calls: list[tuple] = []

    def inverse_kinematics(
        self,
        seed,
        position,
        orientation,
        *,
        position_tolerance_m=None,
        orientation_tolerance_rad=None,
    ):
        self.solve_calls.append(("solve", seed, position, orientation))
        return None if self.corrupted else self.solution

    def walk_line(self, seed, position, orientation, limits):
        """The walk of a line: the seed and the one solve this fake scripts."""
        solution = self.inverse_kinematics(seed, position, orientation)
        return None if solution is None or not limits.contains(solution) else (tuple(seed), solution)

    def inverse_kinematics_streaming(self, seed, position, orientation):
        self.solve_calls.append(("stream", seed, position, orientation))
        return None if self.corrupted else self.solution

    def jacobian(self, positions_rad):
        """The exact derivative of this fake's own forward kinematics, so the
        governor's speed measure and the pose it reports agree."""
        import numpy as np

        jacobian = np.zeros((6, 5))
        jacobian[0, :] = 0.01
        jacobian[1, 0] = 0.02
        jacobian[2, 1] = 0.03
        return jacobian

    def forward_kinematics(self, positions_rad):
        """Deterministic, and dependent on every joint. A fake that answered
        a constant would let a readout publishing a stale pose pass."""
        return (
            (
                0.1 + sum(positions_rad) * 0.01,
                positions_rad[0] * 0.02,
                0.2 + positions_rad[1] * 0.03,
            ),
            (0.0, 0.0, 0.0, 1.0),
        )


class ManualClock:
    """The instance's clock in the tests, as the coordinator and the placer
    read it: its monotonic reading stands at `now_s` until a test moves it."""

    def __init__(self, now_s: float = 0.0) -> None:
        self.now_s = now_s
        # Set at each move of the reading, then replaced.
        self._moved = asyncio.Event()

    def monotonic(self) -> float:
        return self.now_s

    async def sleep_until(self, deadline_s: float) -> None:
        """Return once a test moves the reading to `deadline_s` or past it."""
        while self.now_s < deadline_s:
            await self._moved.wait()

    def advance(self, by_s: float) -> float:
        """Move the reading on by `by_s`, and give the new reading."""
        self.now_s += by_s
        self._moved.set()
        self._moved = asyncio.Event()
        return self.now_s

    # PeppyClock's bound of an awaitable, on this clock's sleep_until.
    timeout_at = PeppyClock.timeout_at


class RobotFramePlacer:
    """A placer whose tree holds the robot frame alone: a value in the robot
    frame stands where it is given, at the time it gives, and one in any
    other frame is refused with unknown_frame, as transform_lookup refuses a
    frame no transform names."""

    robot_frame = ROBOT_FRAME

    async def place(self, stamped, what: str) -> Placed:
        if stamped.frame != ROBOT_FRAME:
            raise Refusal(
                FailureKind.UNKNOWN_FRAME,
                f"{what}: no transform of the tree names the frame {stamped.frame}",
            )
        return Placed(stamped.value, stamped.timestamp)


def make_config(**overrides) -> Config:
    base = {
        "lookup_timeout_s": 0.1,
        "upstream_mode": UpstreamMode.JOINTS,
        "control_rate_hz": 100,
        "max_joint_velocity_rad_s": (2.0,) * 5,
        "max_joint_acceleration_rad_s2": (MAX_JOINT_ACCELERATION_RAD_S2,) * 5,
        # Transparent by default: parity tests must see pure pass-through.
        # Governor- and rate-specific tests override these downward.
        "max_stream_ee_velocity_m_s": 1e9,
        "max_gripper_rate_frac_s": 1e9,
        "start_tolerance_rad": START_TOLERANCE_RAD,
        "stop_answer_timeout_s": STOP_ANSWER_TIMEOUT_S,
        "follower_stale_timeout_s": FOLLOWER_STALE_TIMEOUT_S,
    }
    return Config(**{**base, **overrides})


def _coordinator_on(config, kinematics, limits, reach, clock) -> Coordinator:
    """A coordinator on `config`, a FakeKinematics unless `kinematics` is
    given, and `clock`, a ManualClock standing at 0 unless given, in the
    fleet hold it starts in."""
    return Coordinator(
        config,
        kinematics or FakeKinematics(),
        limits,
        reach,
        (clock or ManualClock()).monotonic,
    )


def make_coordinator(
    kinematics=None, limits=WIDE_LIMITS, reach=WIDE_REACH, clock=None, **config_overrides
):
    """A coordinator on make_config(**config_overrides), a FakeKinematics
    unless `kinematics` is given, wide limits, an unbounded reach, `clock`, a
    ManualClock standing at 0 unless given, and joint velocity limits a
    stream's jump does not reach, unless overridden, out of the fleet hold."""
    transparent = {"max_joint_velocity_rad_s": (1e9,) * 5}
    config = make_config(**{**transparent, **config_overrides})
    coordinator = _coordinator_on(config, kinematics, limits, reach, clock)
    coordinator.leave_fleet_hold()
    return coordinator


class Daemon:
    """The daemon's answers to the backbone's check_move, scripted: each ask
    takes the next of `answers`, a MoveCheck, or None for an ask the daemon
    does not answer. The backbone's confirm is control_core_py's
    confirm_fleet_halt on this daemon, which asks while `gate` reads the
    stack halted. An ask past the script fails the test."""

    def __init__(self, *answers: MoveCheck | None):
        self.answers = list(answers)
        self.asks = 0
        self.gate = HaltGate()
        check_move = SimpleNamespace(
            Request=lambda instance, robot: (instance, robot),
            bound_producer=lambda node_runner: "fleet",
            poll=self._answer,
        )
        self._package = SimpleNamespace(
            consumed_services=SimpleNamespace(fleet=SimpleNamespace(check_move=check_move))
        )
        self._node_runner = SimpleNamespace(bound_instance_id=lambda: "so101_backbone")

    async def _answer(self, node_runner, daemon, request, timeout_s: float) -> SimpleNamespace:
        self.asks += 1
        assert self.answers, "the backbone asked check_move past the daemon's script"
        check = self.answers.pop(0)
        if check is None:
            raise TimeoutError("the daemon does not answer")
        refusal = None if check.refusal is None else SimpleNamespace(failure_kind=check.refusal.value)
        return SimpleNamespace(data=SimpleNamespace(revision=check.revision, refusal=refusal))

    async def confirm(self) -> HoldEdge | None:
        return await confirm_fleet_halt(self._package, self._node_runner, self.gate)


# The revision of the first fleet listing in the tests.
FIRST_REVISION = 1

# Who halts the stack in the tests, and the reason of the fleet hold while
# the stack is halted and while the backbone has no fleet listing.
HALTER = "peppy-cli"
HALTED = halt_reason(HALTER)
NO_LISTING = NO_LISTING_REASON

# The halt gate of each layer that make_layer makes, kept as long as the layer lives.
_GATES: WeakKeyDictionary = WeakKeyDictionary()


def follow(layer: ActionLayer, event: FeedEvent) -> None:
    """Count `event` of the follow of the fleet in the halt gate of `layer`, and
    let the layer act on the edge of the hold it crosses, as the follow of the
    node does."""
    layer.act_on(_GATES[layer].follow(event))


def make_layer(
    kinematics=None,
    limits=WIDE_LIMITS,
    now_s=time.time,
    daemon=None,
    clock=None,
    **config_overrides,
):
    """A coordinator and the action layer over it, both on one
    make_config(**config_overrides) config, with a FakeKinematics unless
    `kinematics` is given, wide limits, an unbounded reach, `now_s` the
    instance's clock, `daemon` the daemon's answers to check_move, a Daemon
    with no answer unless given, and `clock` the coordinator's, a ManualClock
    standing at 0 unless given. The layer heard the first listing of a
    follow of the fleet, at FIRST_REVISION, of a stack that is not halted."""
    config = make_config(**config_overrides)
    coordinator = _coordinator_on(config, kinematics, limits, WIDE_REACH, clock)
    daemon = daemon if daemon is not None else Daemon()
    layer = ActionLayer(
        coordinator, config, limits, RobotFramePlacer(), now_s, daemon.gate, daemon.confirm
    )
    _GATES[layer] = daemon.gate
    follow(layer, Listing(HaltReading(FIRST_REVISION, None)))
    return coordinator, layer


def assert_rectangle_inside_reach(answer) -> None:
    """The workable rectangle of a describe_workspace answer has an area and
    lies inside the answer's reach bounds, both (x_min, x_max, y_min, y_max)."""
    x_min, x_max, y_min, y_max = answer.reach
    r_x_min, r_x_max, r_y_min, r_y_max = answer.rectangle
    assert x_min <= r_x_min < r_x_max <= x_max
    assert y_min <= r_y_min < r_y_max <= y_max


def gripper_step(coordinator, measured: float, now: float) -> float | None:
    """One control tick of the gripper at the instant `now`, with the follower
    reporting `measured`: the opening that went out, or None for silence."""
    coordinator.measured_gripper.set(measured)
    opening = coordinator.gripper_tick(now)
    if opening is not None:
        coordinator.gripper_published(True, opening)
    return opening


def joint_path_goal(
    *waypoints,
    duration_s=0.0,
    settle_timeout_s=2.0,
    contact_gap_m=0.0,
    tolerances=(0.1,) * 5,
    expected_start=(),
    arm_names=("arm",),
) -> execute_joint_path.GoalRequestData:
    """An execute_joint_path goal with an entry per name in `arm_names`, each
    through `waypoints`, settling within `tolerances` of the last and
    expecting the arm at `expected_start`, with no contact check unless
    `contact_gap_m` names a gap."""
    return execute_joint_path.GoalRequestData(
        arms=[
            execute_joint_path.GoalRequestDataArmsItem(
                arm_name=name,
                waypoints=[
                    execute_joint_path.GoalRequestDataArmsItemWaypointsItem(
                        joint_positions=list(w)
                    )
                    for w in waypoints
                ],
                expected_start_joint_positions=list(expected_start),
                settle_tolerances_rad=list(tolerances),
            )
            for name in arm_names
        ],
        duration_s=duration_s,
        settle_timeout_s=settle_timeout_s,
        contact_gap_m=contact_gap_m,
    )


def path_result_joints(arms) -> list[float]:
    """The joints of the `arms` of an execute_joint_path result: those of its
    one entry, the arm's."""
    [arm] = arms
    assert arm.arm_name == "arm"
    return arm.final_joint_positions


@pytest.fixture
def fake_kinematics():
    return FakeKinematics()


# The tolerance, in meters and radians, within which limb_state holds a
# grasp pose equal to the place of the arm's grasp link in the tree.
TREE_TOLERANCE = 1e-9


def place_in_robot_frame(transforms, link: str):
    """The pose (position, quaternion [x, y, z, w]) of `link` in the root of
    `transforms`, each a (parent, child, position, orientation) of one joint,
    composed from the root down the chain of parents to the link."""
    by_child = {child: (parent, position, orientation) for parent, child, position, orientation in transforms}
    chain = []
    while link in by_child:
        parent, position, orientation = by_child[link]
        chain.append((position, orientation))
        link = parent
    position, orientation = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    for step_position, step_orientation in reversed(chain):
        moved = rotate(orientation, step_position)
        position = tuple(p + m for p, m in zip(position, moved))
        orientation = product(orientation, step_orientation)
    return position, orientation

