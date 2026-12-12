"""How a TaskRun starts and ends, offline: the real confined worker, a
scripted model and the fake robot. A task without Landlock (where the node
requires it) is refused before the robot; a stop, an internal error or
motion still locked at the end stop the robot before the task ends; every
end writes its record."""

import asyncio
import json

import pytest
from brainlib.errors import BLOCKED, FAILED, REFUSED, RobotError
from fakes import FakeGateway, FakeProvider, Scripted, opener
from task_director.runner import NO_LANDLOCK, TaskOptions, TaskRun, TaskSpec
from task_director.sandbox.host import CellResult, RequestRecord
from task_director.sandbox import confine

FINISH = [("finish", {"outcome": "success", "summary": "done", "evidence": "chest capture"})]


def make_run(tmp_path, rounds, *, gateway=None, provider=None, require_landlock=True):
    model = Scripted(rounds)
    gateway = gateway or FakeGateway()
    run = TaskRun(
        TaskSpec(task="count the objects", robot="alpha", options=TaskOptions(final_capture=False)),
        runs_root=tmp_path,
        provider=provider or FakeProvider(model),
        open_gateway=opener(gateway),
        require_landlock=require_landlock,
    )
    return run, model, gateway


def kinds_of(run: TaskRun) -> list[str]:
    return [json.loads(line)["kind"] for line in (run.run_dir / "events.jsonl").read_text().splitlines()]


def event(run: TaskRun, kind: str) -> dict:
    found = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines() if json.loads(line)["kind"] == kind]
    assert len(found) == 1, (kind, found)
    return found[0]


async def wait_for_event(run: TaskRun, kind: str) -> None:
    seen = asyncio.Event()
    unsubscribe = run.events.subscribe(lambda event: seen.set() if event["kind"] == kind else None)
    try:
        await asyncio.wait_for(seen.wait(), 60)
    finally:
        unsubscribe()


async def test_a_task_gives_one_cell_start_per_cell(tmp_path):
    run, _, gateway = make_run(tmp_path, [[("python", {"code": "print(1)"}), ("python", {"code": "print(2)"})], FINISH])
    result = await run.run()
    assert result["outcome"] == "success" and result["cells"] == 3
    kinds = kinds_of(run)
    assert kinds.count("cell_start") == kinds.count("cell_end") == 3
    assert "lease" not in result and gateway.calls[0] == "robot.info"


async def test_without_landlock_a_required_landlock_refuses_the_task_before_the_robot(tmp_path, monkeypatch):
    monkeypatch.setattr(confine, "landlock_abi", lambda: None)
    run, model, gateway = make_run(tmp_path, [FINISH])
    result = await run.run()
    assert (result["outcome"], result["reason"]) == ("refused", NO_LANDLOCK)
    assert "require_landlock" in result["reason"] and "Landlock" in result["reason"]
    assert gateway.calls == [] and model.seen == [] and not gateway.stopped


async def test_without_landlock_the_node_may_run_the_worker_on_seccomp_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(confine, "landlock_abi", lambda: None)
    run, _, _ = make_run(tmp_path, [FINISH], require_landlock=False)
    result = await run.run()
    assert result["outcome"] == "success"
    assert result["sandbox"]["landlock_abi"] is None and result["sandbox"]["seccomp"] is True


async def test_a_stop_mid_task_stops_the_robot(tmp_path):
    run, _, gateway = make_run(tmp_path, ["wait"])
    task = asyncio.create_task(run.run())
    await wait_for_event(run, "cell_end")
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 60)
    assert result["outcome"] == "cancelled" and result["stopped_by_caller"] is True
    assert gateway.stopped and gateway.closed
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("task_end")


class FullDisk:
    """A record file on a full disk."""

    def write(self, text=""):
        raise OSError(28, "No space left on device")

    flush = close = write


async def test_a_record_that_cannot_be_written_does_not_hold_up_the_stop(tmp_path):
    run, _, gateway = make_run(tmp_path, ["wait"])
    task = asyncio.create_task(run.run())
    await wait_for_event(run, "cell_end")
    run.events._file = FullDisk()
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 60)
    assert result["outcome"] == "cancelled" and gateway.stopped and gateway.closed


async def test_an_internal_error_stops_the_robot(tmp_path):
    run, _, gateway = make_run(tmp_path, [], provider=FakeProvider(error=RuntimeError("no model")))
    result = await run.run()
    assert result["outcome"] == "error" and "no model" in result["reason"]
    assert gateway.stopped and gateway.cancelled
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("task_end")


async def test_a_refusal_before_the_run_writes_a_refused_record(tmp_path):
    run, _, gateway = make_run(tmp_path, [FINISH])
    result = await run.refuse("task X runs on robot alpha")
    assert result["outcome"] == "refused" and result["reason"] == "task X runs on robot alpha"
    assert json.loads((run.run_dir / "result.json").read_text())["outcome"] == "refused"
    assert gateway.calls == []
    assert kinds_of(run) == ["task_start", "task_end"]


async def test_a_record_that_cannot_be_written_keeps_the_verdict(tmp_path):
    run, _, _ = make_run(tmp_path, [FINISH])
    (run.run_dir / "result.json").mkdir()
    waiter = asyncio.create_task(run.wait())
    result = await run.refuse("task X runs on robot alpha")
    for _ in range(3):
        await asyncio.sleep(0)
    assert waiter.done() and waiter.result() is result
    assert result["outcome"] == "refused" and result["record_error"].startswith("IsADirectoryError")
    assert kinds_of(run) == ["task_start", "record_failed", "task_end"]


class HeldCaptureGateway(FakeGateway):
    """A gateway whose captures wait for `gate` (or a cancel) once `hold` is set."""

    def __init__(self):
        super().__init__()
        self.hold = False
        self.held = asyncio.Event()
        self.gate = asyncio.Event()

    async def execute(self, op, args):
        if op == "robot.capture" and self.hold:
            self.held.set()
            gate, cancel = asyncio.create_task(self.gate.wait()), asyncio.create_task(self._cancel.wait())
            await asyncio.wait([gate, cancel], return_when=asyncio.FIRST_COMPLETED)
            gate.cancel(), cancel.cancel()
        return await super().execute(op, args)


async def test_a_stop_during_the_final_capture_keeps_the_verdict(tmp_path):
    gateway = HeldCaptureGateway()
    run = TaskRun(
        TaskSpec(task="count the objects", robot="alpha", options=TaskOptions(final_capture=True)),
        runs_root=tmp_path,
        provider=FakeProvider(Scripted([FINISH])),
        open_gateway=opener(gateway),
    )
    run.events.subscribe(lambda event: setattr(gateway, "hold", True) if event.get("label") == "final record capture" else None)
    task = asyncio.create_task(run.run())
    await asyncio.wait_for(gateway.held.wait(), 60)
    stopper = asyncio.create_task(run.stop("test stop"))
    await asyncio.sleep(0.05)
    assert not stopper.done()
    gateway.gate.set()
    result = await asyncio.wait_for(task, 60)
    await asyncio.wait_for(stopper, 10)
    assert result["outcome"] == "success" and run.stop_reason is None


class SlowCloseGateway(FakeGateway):
    """A gateway whose close waits for `gate`; `closing` tells that it waits."""

    def __init__(self):
        super().__init__()
        self.closing = asyncio.Event()
        self.gate = asyncio.Event()

    async def close(self):
        self.closing.set()
        await self.gate.wait()
        await super().close()


async def test_a_stop_while_the_task_ends_waits_and_keeps_the_verdict(tmp_path):
    gateway = SlowCloseGateway()
    run, _, _ = make_run(tmp_path, [FINISH], gateway=gateway)
    job = asyncio.create_task(run.run())
    await gateway.closing.wait()
    stopper = asyncio.create_task(run.stop("user stop"))
    for _ in range(5):
        await asyncio.sleep(0)
    run.stop_later("the task's wall time ran out")
    assert not stopper.done() and run.stop_reason is None and run._stop_task is None
    gateway.gate.set()
    result = await job
    await stopper
    assert result["outcome"] == "success" and result["stopped_by_caller"] is None
    assert not gateway.stopped and "stop_requested" not in kinds_of(run)


class UnsettledGateway(FakeGateway):
    """A robot whose arms never settle once robot.move_to_ready ran: its
    motion stays locked."""

    def __init__(self):
        super().__init__()
        self.motion_locked = False
        self.stops = 0

    async def execute(self, op, args):
        answer = await super().execute(op, args)
        if op == "robot.move_to_ready":
            self.motion_locked = True
        return answer

    async def stop_robot(self, reason=""):
        self.stops += 1
        return await super().stop_robot(reason)

    async def reconcile(self):
        raise RobotError("reconcile", FAILED, "not_still", "the arms kept moving")


async def test_motion_locked_at_the_end_stops_the_robot_before_the_task_ends(tmp_path):
    gateway = UnsettledGateway()
    run, _, _ = make_run(tmp_path, [FINISH], gateway=gateway)
    result = await run.run()
    assert result["outcome"] == "success"
    # Once after the first cell (its abandoned motion), once at the end.
    assert gateway.stops == 2
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("task_end")
    assert event(run, "stopped")["arms_still"] is False


def cell_with(*requests) -> CellResult:
    return CellResult(cell_id=1, ok=False, stdout="", stderr="", error=None, value=None, duration_s=0.1, worker_duration_s=0.1, requests=list(requests))


def request(op: str, outcome: str, kind: str = "") -> RequestRecord:
    return RequestRecord(id=1, op=op, ok=outcome == "ok", outcome=outcome, failure_kind=kind, message="", elapsed_s=0.0)


def test_a_motion_the_robot_never_received_is_no_motion(tmp_path):
    run, _, _ = make_run(tmp_path, [FINISH])
    assert not run._view(cell_with(request("robot.move_arm", REFUSED, "rejected"), request("brain.grab_item", REFUSED, "rejected"), request("robot.move_gripper", BLOCKED, "motion_locked"))).moved_robot
    assert run._view(cell_with(request("robot.move_arm", FAILED, "unreachable"))).moved_robot


class RestlessGateway(FakeGateway):
    """A robot whose stop goes unanswered and whose arms do not settle."""

    async def stop_robot(self, reason=""):
        raise RobotError("robot.stop", "unavailable", "unreachable", "the backbone does not answer")

    async def reconcile(self):
        raise RobotError("reconcile", FAILED, "not_still", "the arms did not hold still")


async def test_a_stop_that_does_not_bring_the_robot_to_rest_says_what_failed(tmp_path):
    run, _, _ = make_run(tmp_path, ["wait"], gateway=RestlessGateway())
    task = asyncio.create_task(run.run())
    while not run.cells:
        await asyncio.sleep(0.01)
    await run.stop("aborted")
    result = await task
    assert run.rest_failure == "robot.stop was not answered (the backbone does not answer); the arms were not seen still (the arms did not hold still)"
    assert result["rest_failure"] == run.rest_failure


class TakenOverGateway(FakeGateway):
    """A robot that another party stops while the task moves its gripper:
    the move ends cancelled, and the next move would run."""

    async def execute(self, op, args):
        if op == "robot.move_gripper" and not self.cancelled:
            self.calls.append(op)
            raise RobotError(op, "cancelled", "cancelled", "robot stop: the headset took the robot over")
        return await super().execute(op, args)


async def test_a_stop_that_the_task_did_not_send_ends_the_task(tmp_path):
    # The cell would move the arms again after the cancelled move.
    cell = "try:\n    robot.move_gripper('left_gripper', 0.5)\nexcept RobotError as error:\n    print(error)\nrobot.move_to_ready()\n"
    run, _, gateway = make_run(tmp_path, [[("python", {"code": cell})], FINISH], gateway=TakenOverGateway())
    result = await run.run()
    assert result["outcome"] == "cancelled"
    assert "a stop that the task did not send cancelled robot.move_gripper: robot stop: the headset took the robot over" in result["reason"]
    assert gateway.stopped
    # The first look moved the arms to ready once; the cell's later move never went out.
    assert gateway.calls.count("robot.move_to_ready") == 1
    assert event(run, "stop_requested")["by_caller"] is False

