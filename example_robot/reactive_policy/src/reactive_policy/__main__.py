"""The fast half of a split-compute manipulation stack.

Closes a servo loop against hardware it can reach in microseconds, and
escalates anything it cannot resolve within its own horizon to a planner that
may be a continent away. The uplink is an enhancement path, never a
dependency: when subgoals stop arriving, this node keeps running on its own
local behavior.

A mock in the shape of a small onboard model. It runs no inference; it reports
which subgoal it is currently servoing on, which is what a reader (or a test)
needs in order to tell whether the subgoals of the planner actually arrive across the
machines. The behaviors here that are not scaffolding are the staleness
watchdog and the frame check below.

The policy holds no tree of the robot's frames. It adopts a subgoal whose
target gives no frame, which lies in the robot frame, or names the frame of
its camera's latest picture, the frame deliberative_planner plans in, since
both read the same camera. It drops a subgoal whose target lies in any other
frame, as deliberation drops a subgoal the executor cannot place, and logs
unknown_frame for the first drop of the run.
"""

import asyncio

import peppygen.clock
from peppygen import NodeBuilder, NodeRunner
from peppygen.consumed_topics.arm import joint_states
from peppygen.consumed_topics.camera import video_stream
from peppygen.consumed_topics.deliberation import subgoal
from peppygen.emitted_topics.deliberation import situation
from peppygen.parameters import Parameters
from peppylib import CancellationToken, Turn

# How often the current situation is pushed up to the planner. Deliberately
# decoupled from `control_rate_hz`: the servo loop is local and runs hot, while
# this direction may cross a WAN and only has to keep a ~1 Hz planner supplied
# with recent state.
SITUATION_RATE_HZ = 10

# The local fallback the policy servos toward when no subgoal is authoritative.
# A real policy would compute this; a mock only has to be honest about the fact
# that losing the uplink degrades behavior instead of stopping it.
HOME_POSITION = [0.0, 0.0, 0.0]

# What `situation.active_subgoal_id` carries when nothing is authoritative. The
# planner numbers its subgoals from 1, so 0 can never collide with a real one.
NO_SUBGOAL = 0

# How the log names the frame of a target that gives none: the deliberation
# contract places such a target in the executor's robot frame.
ROBOT_FRAME = "the robot frame"


def frame_of(target: subgoal.MessageTarget) -> str:
    """The frame `target` lies in, as the log names it: its own frame, or the
    robot frame when it gives none."""
    return ROBOT_FRAME if target.frame is None else target.frame


class Situation:
    """Everything the control loop knows, shared across this node's tasks.

    Plain state rather than a queue: every consumer here wants the *latest*
    value, and none of them wants a backlog. A subgoal that has expired is
    exactly as useful as one that never arrived.
    """

    def __init__(
        self, subgoal_ttl_ms: int, instance_clock: peppygen.clock.PeppyClock
    ) -> None:
        self._subgoal_ttl_s = subgoal_ttl_ms / 1000.0
        self._instance_clock = instance_clock
        self.joint_positions = list(HOME_POSITION)
        self.frames_seen = 0
        # The frame the camera's latest picture names, None before the first.
        self.camera_frame: str | None = None
        self._subgoal_id = NO_SUBGOAL
        self._target = None
        self._turn: Turn | None = None
        self._adopted_at = None
        self._unknown_frame_logged = False

    def offer(self, turn: Turn, subgoal_id: int, target: subgoal.MessageTarget) -> bool:
        """Adopts the subgoal of `turn` when the policy can place its target, and says
        whether it did: a target with no frame lies in the robot frame, and
        one in `camera_frame` where the camera's picture shows it. A subgoal
        whose target lies in another frame is dropped, the subgoal in force
        stays, and the first drop of the run logs unknown_frame. A subgoal
        of a turn that ended is dropped too."""
        if target.frame is None or target.frame == self.camera_frame:
            return self._adopt(turn, subgoal_id, target)
        if not self._unknown_frame_logged:
            self._unknown_frame_logged = True
            camera = (
                "which no picture has named yet"
                if self.camera_frame is None
                else f"'{self.camera_frame}'"
            )
            print(
                f"[reactive_policy] dropped subgoal {subgoal_id}: unknown_frame: "
                f"its target lies in '{target.frame}', which this policy cannot "
                f"place; give a target no frame, for the robot frame, or the frame "
                f"of the camera's pictures, {camera}. Later drops are not logged.",
                flush=True,
            )
        return False

    def _adopt(
        self, turn: Turn, subgoal_id: int, target: subgoal.MessageTarget
    ) -> bool:
        """Takes a subgoal as authoritative, starting its lifetime now, unless
        its turn ended.

        The lifetime counts from this moment on this instance's own clock,
        whatever the planner's `timestamp` says: the two nodes can run on
        machines whose clocks differ.
        """
        permit = turn.try_apply()
        if permit is None:
            return False
        with permit:
            self._turn = turn
            self._subgoal_id = subgoal_id
            self._target = target
            self._adopted_at = self._instance_clock.monotonic()
        return True

    def authoritative_subgoal(self) -> tuple[int, subgoal.MessageTarget] | None:
        """The `(subgoal_id, target)` in force right now, or None if stale.

        A subgoal ends with the turn of its planner, which Peppy ends when the
        planner stops or crashes. The daemon of an unreachable planner cannot
        say that it ended, so a node whose correctness depends on freshness
        owns a staleness watchdog too.
        """
        if self._turn is None or not self._turn.is_active():
            return None
        age_s = self._instance_clock.monotonic() - self._adopted_at
        if age_s > self._subgoal_ttl_s:
            return None
        return self._subgoal_id, self._target


async def track_arm(node_runner: NodeRunner, state: Situation) -> None:
    subscription = await joint_states.subscribe(node_runner)
    while True:
        received = await subscription.next()
        if received is None:
            break
        _producer, message = received
        state.joint_positions = list(message.positions)


async def track_camera(node_runner: NodeRunner, state: Situation) -> None:
    subscription = await video_stream.subscribe(node_runner)
    while True:
        received = await subscription.next()
        if received is None:
            break
        _producer, message = received
        state.frames_seen += 1
        state.camera_frame = message.header.frame
        if state.frames_seen == 1:
            print(
                f"[reactive_policy] first frame from the local camera: "
                f"{message.width}x{message.height} {message.encoding}",
                flush=True,
            )


async def adopt_subgoals(node_runner: NodeRunner, state: Situation) -> None:
    """Takes the subgoals of the one planner that has the write access."""
    subscription = await subgoal.subscribe(node_runner)
    planner_turn: Turn | None = None
    while True:
        received = await subscription.next()
        if received is None:
            break
        turn, message = received
        if turn != planner_turn:
            planner_turn = turn
            planner = turn.writer.instance
            print(
                f"[reactive_policy] taking the subgoals of planner "
                f"{planner.core_node}/{planner.instance_id}",
                flush=True,
            )
        target = message.target
        if not state.offer(turn, message.subgoal_id, target):
            continue
        print(
            f"[reactive_policy] adopted subgoal {message.subgoal_id} "
            f"target={[round(p, 3) for p in target.position]} in {frame_of(target)} "
            f"horizon={message.horizon_s}s",
            flush=True,
        )


async def report_situation(
    node_runner: NodeRunner, instance_clock: peppygen.clock.PeppyClock, state: Situation
) -> None:
    """Publishes what this node is facing, to every consumer, at each step of
    the instance's clock.

    Runs with no planner and whether or not anything is escalated, so a planner
    always has recent state to plan against rather than only hearing from the
    robot when it is already stuck.
    """
    publisher = await situation.declare_publisher(node_runner)
    steps = instance_clock.steps(1.0 / SITUATION_RATE_HZ)

    while True:
        await steps.next_step()
        authoritative = state.authoritative_subgoal()
        # Echoing the adopted subgoal back is what makes adoption observable
        # rather than assumed: the planner learns that the subgoal it sent is
        # the one being acted on, and so does every reader.
        active_subgoal_id = authoritative[0] if authoritative else NO_SUBGOAL
        await publisher.publish(
            situation.build_message(
                instance_clock.now(),
                list(state.joint_positions),
                active_subgoal_id,
                authoritative is None,
            )
        )


async def control_loop(
    params: Parameters,
    instance_clock: peppygen.clock.PeppyClock,
    state: Situation,
    token: CancellationToken,
) -> None:
    """The servo loop, a step per period of the instance's clock.

    Every input it reads is on this machine by construction: the launcher
    places the camera, the arm, and this node on one core node, so nothing here
    can be made slower by a bad link.
    """
    steps = instance_clock.steps(1.0 / params.control_rate_hz)
    print(f"[reactive_policy] servo loop at {params.control_rate_hz} Hz", flush=True)

    running_on_fallback = None
    while not token.is_cancelled():
        authoritative = state.authoritative_subgoal()
        on_fallback = authoritative is None

        # Log only on transitions. At 200 Hz, logging per tick would bury the
        # one line that matters in tens of thousands that do not.
        if on_fallback != running_on_fallback:
            running_on_fallback = on_fallback
            if on_fallback:
                print(
                    "[reactive_policy] no authoritative subgoal; "
                    "falling back to local behavior",
                    flush=True,
                )
            else:
                print(
                    "[reactive_policy] servoing to the planner's subgoal",
                    flush=True,
                )

        # Where a real policy would drive the arm toward the target. A mock only
        # has to be honest about which of the two it is servoing on.
        _ = authoritative[1].position if authoritative else HOME_POSITION
        await steps.next_step()


async def setup(params: Parameters, node_runner: NodeRunner) -> list[asyncio.Task]:
    token = node_runner.cancellation_token()
    # The instance's clock, which the servo loop and the situation reports
    # step on and a subgoal's lifetime counts on.
    instance_clock = await peppygen.clock.init(node_runner)
    state = Situation(params.subgoal_ttl_ms, instance_clock)

    async def announce_shutdown():
        print("[reactive_policy] Shutdown signal received", flush=True)

    node_runner.on_shutdown(announce_shutdown)

    return [
        asyncio.create_task(track_arm(node_runner, state)),
        asyncio.create_task(track_camera(node_runner, state)),
        asyncio.create_task(adopt_subgoals(node_runner, state)),
        asyncio.create_task(report_situation(node_runner, instance_clock, state)),
        asyncio.create_task(control_loop(params, instance_clock, state, token)),
    ]


def main():
    NodeBuilder().run(setup)


if __name__ == "__main__":
    main()
