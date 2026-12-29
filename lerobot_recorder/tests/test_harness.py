"""Wire-level boundary coverage through the generated fixtures and mocks:
the node's real `setup` boots in-process against an ephemeral router, mock
devices and mock cameras play the slots over the real wire, mocked writers
send the devices their commands, and the node's exposed action and services
are driven from a fixture session, the same path a real consumer takes.

Two shapes are under test: one arm and one color camera with every other
zero_or_more slot deliberately empty, for the lifecycle of an episode, and the
robots that the hub's launchers record, for the limbs and their commands.
Synchronization is wire-observable (goal admission, feedback, results, service
responses, the frames the recorder writes) under bounded timeouts; the only
polling is retrying goal admission while the mocks' first samples or a ticked
instant are still in flight, itself bounded."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from functools import partial
from itertools import groupby

import pytest

from lerobot_recorder import storage
from lerobot_recorder.__main__ import setup
from lerobot_recorder.plan import BoundSources, LinkKind
from lerobot_recorder.recording import MIN_EPISODE_FRAMES
from lerobot_recorder.sink import Sink
from peppygen.consumed_topics.color_cameras import video_stream
from peppygen.consumed_topics.grippers import gripper_setpoints, gripper_states
from peppygen.consumed_topics.joints import joint_setpoints, joint_states
from peppygen.fixtures import harness
from peppygen.fixtures.exposed_actions.recording import record_episode
from peppygen.fixtures.exposed_services.recording import finish_session
from peppygen.mock.deps.grippers import GripperSetpointsPublisher
from peppygen.mock.deps.grippers import producer_ref_for as gripper_ref
from peppygen.mock.deps.joints import JointSetpointsPublisher
from peppygen.mock.deps.joints import producer_ref_for as joint_ref
from peppygen.parameters import Parameters
from peppylib import WriteAccess
from tests.shapes import LAUNCH_SHAPES, LaunchShape
from tests.support import make_params

FPS = 10
NANOS_PER_SECOND = 1_000_000_000
FRAME_NS = NANOS_PER_SECOND // FPS
# The geometry the sink integration suite proves out: smaller frames stall
# lerobot's SVT-AV1 encode (it pads toward 64x64 and hangs on 8x6 input).
W, H = 32, 16
PICTURE = bytes([64, 96, 128]) * (W * H)  # bgr8: raw on the wire, no encoder needed
# The mock identities that the generated harness seeds when a test names no
# target: instance ids are suffixed per instance.
ARM = "mock-core/mock-joints-0/mock_slot"
CAMERA = "mock-core/mock-color_cameras-0/mock_slot"
# What the node's refusal says while its clock has read no instant.
CLOCK_NOT_READY = "clock not ready"


def params(tmp_path) -> Parameters:
    # Staged-PNG encoding: its writer queue is unbounded, so a saved
    # episode's video deterministically covers every row (no dropped video
    # frames to race the result assertions against). Staleness is
    # generous: a loaded host importing torch mid-test must not read as a
    # dead source.
    return make_params(
        fps=FPS,
        storage_root=str(tmp_path),
        streaming_encoding=False,
        max_staleness_s=5.0,
    )


def boot(tmp_path, clock="wall"):
    return harness.start(
        setup,
        parameters=params(tmp_path),
        clock=clock,
        joints_instances=1,
        color_cameras_instances=1,
    )


async def publish_sources(h, timestamp: float, capture_index: int) -> None:
    """One sample of each bound source at `timestamp`: measured joints and a
    camera frame."""
    await h.mocks.deps.joints[0].joint_states.publish(
        joint_states.Message(
            timestamp=timestamp, positions=[0.1, 0.2], velocities=[0.0, 0.0], efforts=[]
        )
    )
    await h.mocks.deps.color_cameras[0].video_stream.publish(
        video_stream.Message(
            header=video_stream.MessageHeader(
                frame="wrist_color_optical_frame",
                timestamp=timestamp,
                capture_index=capture_index,
            ),
            encoding="bgr8",
            width=W,
            height=H,
            data=PICTURE,
        )
    )


async def stream(h, stop: asyncio.Event) -> None:
    """Play the bound sources at ~20 Hz, stamped from the wall clock the
    standalone node measures staleness against."""
    capture_index = 0
    while not stop.is_set():
        await publish_sources(h, time.time(), capture_index)
        capture_index += 1
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.05)
        except TimeoutError:
            pass


async def first_goal_answer(h, settled, failure: str, deadline_s: float):
    """Send record_episode goals until the node's answer is `settled`, and
    return that answer. The refusals before it are the node's own admission
    answers while what it waits for is still in flight to it, so the retry is
    driving the real wire protocol, bounded by deadline_s. `failure` opens
    the message of a retry that runs out."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + deadline_s
    reason = None
    while loop.time() < deadline:
        goal = await record_episode.send_goal(
            h,
            record_episode.GoalRequestData(task="harness"),
            30.0,
        )
        if settled(goal):
            return goal
        assert goal.refusal.kind is record_episode.FailureKind.PRECONDITION_FAILED
        reason = goal.refusal.message
        assert reason, "a refusal must carry the node's reason"
        await asyncio.sleep(0.2)
    pytest.fail(f"{failure} within {deadline_s}s; last reason: {reason!r}")


async def goal_accepted(h, deadline_s: float = 240.0):
    """Send record_episode goals until the node admits one, retrying the
    refusals while the mocks' first samples are in flight ('... has not
    produced yet' / 'no fresh frame')."""
    return await first_goal_answer(
        h, lambda goal: goal.accepted, "goal never accepted", deadline_s
    )


async def goal_past_the_clock(h, deadline_s: float = 60.0):
    """Send record_episode goals until the node answers with something other
    than its clock refusal, retrying that refusal while the instant the test
    ticked is in flight to the node's clock."""
    return await first_goal_answer(
        h,
        lambda goal: goal.accepted or CLOCK_NOT_READY not in goal.refusal.message,
        "the node never read the ticked instant",
        deadline_s,
    )


async def finish_rolled(h, deadline_s: float = 60.0):
    """Poll finish_session until the roll lands. The one error reply retried
    is 'an episode is recording': the recorder clears that flag a beat after
    the goal's result is delivered, so a poll can race it."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + deadline_s
    while True:
        try:
            return await finish_session.poll(h, 30.0)
        except finish_session.Failure as failure:
            if failure.message != "an episode is recording":
                raise
            if loop.time() > deadline:
                pytest.fail(f"finish_session kept refusing: {failure}")
        await asyncio.sleep(0.2)


def session_dirs(tmp_path):
    return sorted(p for p in tmp_path.iterdir() if p.is_dir())


async def test_boot_names_one_limb_and_refuses_goals_while_sources_are_silent(tmp_path):
    """Boot with one arm, one color camera and every other zero_or_more slot
    empty: discovery names the arm and records the wire identities, and a goal
    sent before any mock has published is refused over the wire with
    `precondition_failed` and the node's own reason."""
    async with boot(tmp_path) as h:
        # Empty zero_or_more slots start no mocks.
        assert h.mocks.deps.grippers == []
        assert h.mocks.deps.rgbd_cameras == []

        goal = await record_episode.send_goal(
            h,
            record_episode.GoalRequestData(task="too-early"),
            30.0,
        )
        assert goal.refusal.kind is record_episode.FailureKind.PRECONDITION_FAILED
        assert "has not produced yet" in goal.refusal.message

        # The session opened during setup, from the seeded membership.
        (session_dir,) = session_dirs(tmp_path)
        provenance = json.loads((session_dir / "session.json").read_text())
        assert provenance["limbs"] == {"arm": ARM}
        assert provenance["color_cameras"] == [CAMERA]
        assert provenance["rgbd_cameras"] == []


async def test_a_driven_clock_gates_admission_until_the_test_ticks_it(tmp_path):
    """Bound to the harness's clock domain the recorder reads it through
    `peppygen.clock`, so the clock-not-ready admission gate is exercised over
    the real wire: before the test publishes any instant a goal is refused
    with the node's own clock reason, and the first driven tick moves the
    refusal on to the next unmet precondition (the still-silent sources)."""
    async with boot(tmp_path, clock="consumer") as h:
        goal = await record_episode.send_goal(
            h,
            record_episode.GoalRequestData(task="no-time-yet"),
            30.0,
        )
        assert goal.refusal.kind is record_episode.FailureKind.PRECONDITION_FAILED
        assert CLOCK_NOT_READY in goal.refusal.message

        # The test is the simulator: tick() waits for the node's clock
        # subscription (opened by the setup's clock init) and publishes the
        # instant. The node's subscription takes the instant in on a task of
        # its own, so a goal sent right after tick() can still meet the clock
        # refusal.
        await h.clock.tick(1_000_000_000)
        goal = await goal_past_the_clock(h)
        assert not goal.accepted
        assert "has not produced yet" in goal.refusal.message


async def test_record_episode_feedback_flows_and_cancel_saves(tmp_path):
    """The full record_episode lifecycle over the real action engine: the
    goal is admitted once every source has produced, per-frame feedback flows
    while the mocks stream, a goal sent mid-episode is refused busy, and
    cancel (the operator stop) ends the episode with a save: a CANCELLED
    result for the reason of the caller's cancel, carrying episode_index 0,
    the frame count and no missing video frame."""
    async with boot(tmp_path) as h:
        stop = asyncio.Event()
        streamer = asyncio.create_task(stream(h, stop))
        try:
            goal = await goal_accepted(h)

            busy = await record_episode.send_goal(
                h,
                record_episode.GoalRequestData(task="second"),
                30.0,
            )
            assert busy.refusal == record_episode.Failure(
                record_episode.FailureKind.PRECONDITION_FAILED, "an episode is already recording"
            )

            # One feedback message per recorded frame; disk_free rides it.
            first = await asyncio.wait_for(goal.on_next_feedback(), 240.0)
            second = await asyncio.wait_for(goal.on_next_feedback(), 60.0)
            assert first.frames_recorded >= 1
            assert second.frames_recorded > first.frames_recorded
            assert first.disk_free_bytes > 0
            # Cancelled once the episode holds enough frames to be saved.
            latest = second
            while latest.frames_recorded < MIN_EPISODE_FRAMES:
                latest = await asyncio.wait_for(goal.on_next_feedback(), 60.0)

            cancel = await goal.cancel_goal(30.0)
            assert cancel.state == record_episode.CancelState.SIGNALLED

            result = await goal.get_result(180.0)
            assert result.status == record_episode.ResultStatus.CANCELLED
            assert result.cancel_reason == "cancelled by its caller"
            assert result.data is not None
            assert result.data.episode_index == 0
            assert result.data.frames_recorded >= latest.frames_recorded
            assert result.data.video_frames_missing == 0

            # d) finish_session rolls the saved session over to a fresh one.
            (recorded_dir,) = session_dirs(tmp_path)
            finished = await finish_rolled(h)
            assert finished.session == recorded_dir.name
            assert (recorded_dir / "dataset" / "meta" / "info.json").is_file()
            # The roll opened a successor session directory in place.
            assert len(session_dirs(tmp_path)) == 2

            # The rolled-to session holds no episodes yet: the node gives an
            # error reply that says so.
            with pytest.raises(finish_session.Failure) as raised:
                await finish_session.poll(h, 30.0)
            assert raised.value == finish_session.Failure(
                finish_session.FailureKind.PRECONDITION_FAILED, "nothing recorded this session"
            )
        finally:
            stop.set()
            await streamer


@pytest.mark.parametrize("reset_by_s", [1, 10])
async def test_sources_silent_since_the_clock_stepped_back_end_the_episode(tmp_path, reset_by_s):
    """The test is the simulator: each source samples once at 1000 s, the
    recorder takes a frame per period of simulated time, and the simulation
    resets, by less than `max_staleness_s` and by more. The next frame's time
    ends the episode, and a goal is admitted once the sources sample again."""
    started_s = 1_000
    reset_s = started_s - reset_by_s
    async with boot(tmp_path, clock="consumer") as h:
        await h.clock.tick(started_s * NANOS_PER_SECOND)
        await publish_sources(h, float(started_s), capture_index=0)
        goal = await goal_accepted(h)
        for recorded in range(1, MIN_EPISODE_FRAMES + 1):
            feedback = await asyncio.wait_for(goal.on_next_feedback(), 60.0)
            assert feedback.frames_recorded == recorded
            if recorded < MIN_EPISODE_FRAMES:
                await h.clock.tick(started_s * NANOS_PER_SECOND + recorded * FRAME_NS)

        await h.clock.tick(reset_s * NANOS_PER_SECOND)
        await h.clock.tick(reset_s * NANOS_PER_SECOND + FRAME_NS)
        result = await goal.get_result(60.0)
        assert result.status == record_episode.ResultStatus.CANCELLED
        assert result.cancel_reason.endswith(
            "stale (last sampled before the clock stepped back)"
        )
        assert result.data.frames_recorded == MIN_EPISODE_FRAMES

        await publish_sources(h, float(reset_s), capture_index=1)
        await goal_accepted(h, deadline_s=60.0)


START_NS = 1_000 * NANOS_PER_SECOND
# Simulated time, far beyond the frames that a slow host takes while a message
# is in flight, so only a test that ticks past it makes a device stale.
LIMIT_S = 600
# What a test publishes, as a value per kind of limb. Each limb adds a step of
# its own (see `RobotRecording.vector`), so no two limbs ever carry the same
# number, and every number is exact in the dataset's float32.
MEASURED = {LinkKind.JOINT: 0.125, LinkKind.GRIPPER: 0.25}
MEASURED_LATER = {LinkKind.JOINT: 1.125, LinkKind.GRIPPER: 0.375}
MEASURED_LAST = {LinkKind.JOINT: 2.125, LinkKind.GRIPPER: 0.5}
# The grippers are told to close, and an object keeps them partly open.
CLOSE = {LinkKind.JOINT: 3.125, LinkKind.GRIPPER: 0.0}
OPEN = {LinkKind.JOINT: 4.125, LinkKind.GRIPPER: 0.75}
LIMB_STEP = 1 / 64


@pytest.fixture
def rows(monkeypatch) -> list:
    """The frames that the recorder adds to its datasets, as they are added."""
    added = []
    add_frame = Sink.add_frame

    def add(sink, row, task):
        add_frame(sink, row, task)
        added.append(row)

    monkeypatch.setattr(Sink, "add_frame", add)
    return added


class Controller:
    """A backbone that commands every limb of the robot."""

    def __init__(self, robot, writers, publishers) -> None:
        self._robot = robot
        self._writers = writers
        self._publishers = publishers

    @classmethod
    async def link(cls, robot, instance_id: str):
        writers, publishers = [], []
        for kind, mock in robot.limbs:
            writer = await mock.device.writer_as(instance_id, WriteAccess.WhileLinked)
            assert mock.device.writer() == writer.identity(), "the device takes its commands"
            publisher = (
                JointSetpointsPublisher if kind is LinkKind.JOINT else GripperSetpointsPublisher
            )
            writers.append(writer)
            publishers.append(await publisher.declare(writer))
        return cls(robot, writers, publishers)

    async def command(self, values) -> None:
        robot = self._robot
        for (kind, _), publisher, value in zip(
            robot.limbs, self._publishers, robot.limb_values(values), strict=True
        ):
            if kind is LinkKind.JOINT:
                message = joint_setpoints.Message(
                    timestamp=robot.now_s,
                    positions=[value] * robot.shape.joints_per_arm,
                    velocities=[],
                    efforts=[],
                )
            else:
                message = gripper_setpoints.Message(
                    timestamp=robot.now_s, opening=value, max_effort=0.0
                )
            await publisher.publish(message)

    async def stop(self) -> None:
        for (_, mock), writer in zip(self._robot.limbs, self._writers, strict=True):
            await writer.stop()
            assert mock.device.writer() is None, "the device takes no commands"


class RobotRecording:
    """A robot of mock devices and the episode that records it. The test is
    the simulator: the recorder takes one frame per tick."""

    def __init__(self, h, shape: LaunchShape, limbs, rows) -> None:
        self.shape = shape
        # The kind and the mock device of each limb, in the order of its name.
        self.limbs = limbs
        self.rows = rows
        self._h = h
        self._now_ns = START_NS
        self._goal = None
        self._first_row = 0

    @property
    def now_s(self) -> float:
        return self._now_ns / NANOS_PER_SECOND

    @property
    def episode(self) -> list:
        """The frames of the last episode."""
        return self.rows[self._first_row :]

    def limb_values(self, values) -> list[float]:
        return [values[kind] + i * LIMB_STEP for i, (kind, _) in enumerate(self.limbs)]

    def vector(self, values) -> list[float]:
        """`values` as the state or the action of a frame holds them."""
        return [
            value
            for (kind, _), value in zip(self.limbs, self.limb_values(values), strict=True)
            for _ in range(self.shape.joints_per_arm if kind is LinkKind.JOINT else 1)
        ]

    async def advance(self, span_ns: int) -> None:
        self._now_ns += span_ns
        await self._h.clock.tick(self._now_ns)

    async def measure(self, values) -> None:
        zeros = [0.0] * self.shape.joints_per_arm
        for (kind, mock), value in zip(self.limbs, self.limb_values(values), strict=True):
            if kind is LinkKind.JOINT:
                await mock.joint_states.publish(
                    joint_states.Message(
                        timestamp=self.now_s,
                        positions=[value] * self.shape.joints_per_arm,
                        velocities=zeros if self.shape.arm_velocities else [],
                        efforts=zeros if self.shape.arm_efforts else [],
                    )
                )
            else:
                await mock.gripper_states.publish(
                    gripper_states.Message(
                        timestamp=self.now_s, opening=value, effort=0.5, max_effort=1.0
                    )
                )

    async def start_episode(self) -> None:
        """Start an episode, up to its first frame."""
        self._first_row = len(self.rows)
        self._goal = await goal_accepted(self._h, deadline_s=60.0)
        await self._frame_taken()

    async def _frame_taken(self) -> None:
        await asyncio.wait_for(self._goal.on_next_feedback(), 60.0)

    async def frame(self) -> None:
        await self.advance(FRAME_NS)
        await self._frame_taken()

    async def frames_until(self, reached, publish=None) -> None:
        """Take frames until `reached` answers true, with a message of
        `publish` before each one, as the device or the controller streams."""
        async with asyncio.timeout(60.0):
            while not reached():
                if publish is not None:
                    await publish()
                await self.frame()

    async def record_measurement(self, values) -> None:
        """Measure `values` and take frames until one holds them."""
        await self.frames_until(
            lambda: self.rows[-1].state.tolist() == self.vector(values),
            partial(self.measure, values),
        )

    async def record_command(self, controller: Controller, values) -> None:
        """Command `values` and take frames until one holds them."""
        await self.frames_until(
            lambda: self.rows[-1].action.tolist() == self.vector(values),
            partial(controller.command, values),
        )

    async def end_episode(self) -> None:
        while len(self.episode) < MIN_EPISODE_FRAMES:
            await self.frame()
        await self._goal.cancel_goal(30.0)
        result = await self._goal.get_result(60.0)
        assert result.cancel_reason == "cancelled by its caller"
        assert result.data.frames_recorded == len(self.episode)

    def assert_actions(self, *expected) -> None:
        """The action of every limb took `expected`, one value after another,
        over the frames of the episode, and no other value in between."""
        per_dimension = zip(*(row.action.tolist() for row in self.episode), strict=True)
        assert [[value for value, _ in groupby(column)] for column in per_dimension] == [
            list(values) for values in zip(*map(self.vector, expected), strict=True)
        ]


@asynccontextmanager
async def recorded_robot(tmp_path, rows, shape: LaunchShape):
    """The recorder of a launch of `shape`, whose devices have measured
    `MEASURED` and which no controller commands."""
    async with harness.start(
        setup,
        parameters=robot_params(tmp_path, shape),
        clock="consumer",
        joints_targets=list(shape.targets[LinkKind.JOINT]),
        grippers_targets=list(shape.targets[LinkKind.GRIPPER]),
    ) as h:
        limbs = [(LinkKind.JOINT, mock) for mock in h.mocks.deps.joints]
        limbs += [(LinkKind.GRIPPER, mock) for mock in h.mocks.deps.grippers]
        robot = RobotRecording(h, shape, limbs, rows)
        await robot.advance(0)
        await robot.measure(MEASURED)
        yield h, robot


def robot_params(tmp_path, shape: LaunchShape) -> Parameters:
    return make_params(
        joint_names=shape.names[LinkKind.JOINT],
        gripper_names=shape.names[LinkKind.GRIPPER],
        fps=FPS,
        storage_root=str(tmp_path),
        max_staleness_s=float(LIMIT_S),
    )


def columns(session_dir) -> dict[str, str]:
    """The columns of each vector of a session's dataset, in order."""
    info = json.loads((session_dir / "dataset" / "meta" / "info.json").read_text())
    return {
        key: " ".join(feature["names"])
        for key, feature in info["features"].items()
        if key.startswith("observation.") or key == "action"
    }


@pytest.mark.parametrize("shape", LAUNCH_SHAPES.values(), ids=LAUNCH_SHAPES)
async def test_a_robot_is_recorded_before_between_and_under_its_controllers(
    tmp_path, rows, shape, monkeypatch
):
    """One run of the recorder. It records before any controller exists, with
    the measured position as the action. A first backbone tells the grippers to
    close and the arms to move, and goes away. A second one takes its place and
    sends nothing at first. The device still follows the last command it took,
    so that command is the action, and not the measured position, until the
    second backbone sends its first."""
    # The names of two sessions opened within one second would be the same.
    monkeypatch.setattr(storage, "SESSION_NAME_FORMAT", "%Y-%m-%d_%H-%M-%S-%f")
    async with recorded_robot(tmp_path, rows, shape) as (h, robot):
        await robot.start_episode()
        assert robot.episode[0].state.tolist() == robot.vector(MEASURED)
        assert robot.episode[0].action.tolist() == robot.vector(MEASURED)

        first = await Controller.link(robot, "backbone_inst")
        await robot.record_command(first, CLOSE)
        await robot.record_measurement(MEASURED_LATER)

        await first.stop()
        await robot.record_measurement(MEASURED)

        second = await Controller.link(robot, "second_backbone_inst")
        await robot.record_measurement(MEASURED_LAST)

        await robot.record_command(second, OPEN)
        await robot.end_episode()
        robot.assert_actions(MEASURED, CLOSE, OPEN)

        # A session that opens under a held command records the same columns.
        finished = await finish_rolled(h)
        await robot.start_episode()
        await robot.end_episode()
        robot.assert_actions(OPEN)
        recorded, successor = session_dirs(tmp_path)
        assert finished.session == recorded.name
        assert columns(recorded) == columns(successor) == shape.columns


async def test_a_device_that_restarts_has_forgotten_its_command(tmp_path, rows):
    """The gripper closed on command, its driver was away for longer than the
    staleness limit, and it is back with no command: its measured position is
    the action until the next command."""
    async with recorded_robot(tmp_path, rows, LAUNCH_SHAPES["so101"]) as (_, robot):
        controller = await Controller.link(robot, "backbone_inst")
        await robot.start_episode()
        await robot.record_command(controller, CLOSE)
        await robot.end_episode()

        await robot.advance((LIMIT_S + 1) * NANOS_PER_SECOND)
        await robot.measure(MEASURED_LATER)
        await robot.start_episode()
        assert robot.episode[0].action.tolist() == robot.vector(MEASURED_LATER)
        await robot.record_command(controller, OPEN)
        await robot.end_episode()
        robot.assert_actions(MEASURED_LATER, OPEN)


async def test_the_columns_keep_their_limbs_when_the_links_change(tmp_path, rows, capsys):
    """A copy of the simulation joined after the start and leads the bound set,
    and the two arms trade their places in it. The recorder read the set
    before, so each arm keeps its columns, and the copy gets none."""
    shape = LAUNCH_SHAPES["openarm_simulation"]
    grippers = shape.targets[LinkKind.GRIPPER]
    left_arm, right_arm = shape.targets[LinkKind.JOINT]
    copy = "simulation_2_inst/arms/left_arm"

    def set_at_the_start(_node_runner):
        return BoundSources(
            limbs={
                LinkKind.JOINT: (joint_ref(left_arm), joint_ref(right_arm)),
                LinkKind.GRIPPER: tuple(gripper_ref(target) for target in grippers),
            },
            color_producers=(),
            rgbd_producers=(),
        )

    async with harness.start(
        partial(setup, read_sources=set_at_the_start),
        parameters=robot_params(tmp_path, shape),
        clock="consumer",
        joints_targets=[copy, right_arm, left_arm],
        grippers_targets=list(grippers),
    ) as h:
        joined, right, left = h.mocks.deps.joints
        limbs = [(LinkKind.JOINT, left), (LinkKind.JOINT, right)]
        limbs += [(LinkKind.GRIPPER, mock) for mock in h.mocks.deps.grippers]
        robot = RobotRecording(h, shape, limbs, rows)
        await robot.advance(0)
        await robot.measure(MEASURED)
        await robot.start_episode()

        copied = RobotRecording(h, shape, [(LinkKind.JOINT, joined)], rows)
        output = []

        def copy_was_heard() -> bool:
            output.append(capsys.readouterr().out)
            return f"mock-core/{copy} was linked after the start" in "".join(output)

        await robot.frames_until(copy_was_heard, partial(copied.measure, OPEN))
        controller = await Controller.link(robot, "backbone_inst")
        await robot.record_command(controller, CLOSE)
        await robot.record_measurement(MEASURED_LATER)
        await robot.end_episode()

        robot.assert_actions(MEASURED, CLOSE)
        states = [row.state.tolist() for row in robot.episode]
        assert states[0] == robot.vector(MEASURED)
        assert states[-1] == robot.vector(MEASURED_LATER)
        (session_dir,) = session_dirs(tmp_path)
        assert columns(session_dir) == shape.columns
