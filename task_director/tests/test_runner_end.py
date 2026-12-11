"""TaskRun with the robot's lease, offline: the real confined worker, a
scripted model, the fake robot and a fake fleet. The lease is taken after
robot.info and before any motion, a refusal ends the task refused, the end
of the lease stops the task, and the lease is released on every terminal
path, after the robot stopped."""

import asyncio
import json

import pytest
from brainlib.errors import FAILED, UNAVAILABLE, RobotError
from fakes import FakeFleet, FakeGateway, FakeProvider, Scripted, opener
from task_director.fleet import Refused
from task_director.runner import TaskOptions, TaskRun, TaskSpec

FINISH = [("finish", {"outcome": "success", "summary": "done", "evidence": "chest capture"})]


def make_run(tmp_path, rounds, *, fleet=None, gateway=None, provider=None, open_gateway=None):
    model = Scripted(rounds)
    gateway = gateway or FakeGateway()
    fleet = fleet or FakeFleet()
    run = TaskRun(
        TaskSpec(task="count the objects", robot="alpha", options=TaskOptions(final_capture=False)),
        runs_root=tmp_path,
        fleet=fleet,
        provider=provider or FakeProvider(model),
        open_gateway=open_gateway or opener(gateway),
    )
    return run, model, gateway, fleet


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


async def test_the_lease_is_taken_before_the_first_motion_and_released_at_success(tmp_path):
    run, _, gateway, fleet = make_run(tmp_path, [FINISH])
    result = await run.run()
    assert result["outcome"] == "success"
    kinds = kinds_of(run)
    assert kinds.index("lease_acquired") < kinds.index("cell_start")
    assert kinds.index("lease_released") < kinds.index("task_end")
    assert event(run, "lease_acquired")["name"] == f"task {run.task_id}"
    assert event(run, "lease_released")["released"] is True
    assert gateway.calls[0] == "robot.info" and "robot.move_to_ready" in gateway.calls
    assert fleet.calls == [("take", "alpha", f"task {run.task_id}"), ("release", "alpha")]
    assert fleet.held == {} and fleet.watches == []
    assert result["lease"] == {"name": f"task {run.task_id}", "acquired": True, "released": True, "lost": None, "refusal": None}


async def test_a_lease_of_another_client_ends_the_task_refused_before_any_motion(tmp_path):
    fleet = FakeFleet()
    fleet.refusals["alpha"] = ("leased", "robot alpha is leased by workflow_director_inst (run 3)")
    run, model, gateway, _ = make_run(tmp_path, [FINISH], fleet=fleet)
    result = await run.run()
    assert result["outcome"] == "refused"
    assert "workflow_director_inst" in result["reason"] and "run 3" in result["reason"]
    assert gateway.calls == ["robot.info"] and model.seen == []
    kinds = kinds_of(run)
    assert "lease_refused" in kinds and "lease_acquired" not in kinds and "cell_start" not in kinds
    assert event(run, "lease_refused")["failure_kind"] == "leased"
    assert result["lease"]["refusal"]["kind"] == "leased"
    assert ("release", "alpha") not in fleet.calls


async def test_a_robot_the_fleet_does_not_list_ends_the_task_refused(tmp_path):
    async def unknown(run):
        raise RobotError("robot.info", UNAVAILABLE, "unknown_robot", "the fleet lists no robot `alpha` (it lists beta)")

    run, _, _, fleet = make_run(tmp_path, [FINISH], open_gateway=unknown)
    result = await run.run()
    assert result["outcome"] == "refused" and "lists no robot `alpha`" in result["reason"]
    assert fleet.calls == []


async def test_a_stop_mid_task_stops_the_robot_then_releases_the_lease(tmp_path):
    run, _, gateway, fleet = make_run(tmp_path, ["wait"])
    task = asyncio.create_task(run.run())
    await wait_for_event(run, "cell_end")
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 60)
    assert result["outcome"] == "cancelled" and result["stopped_by_caller"] is True
    assert gateway.stopped
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("lease_released")
    assert fleet.held == {} and event(run, "lease_released")["released"] is True


async def test_a_lease_lost_mid_task_stops_the_task(tmp_path):
    run, _, gateway, fleet = make_run(tmp_path, ["wait"])
    task = asyncio.create_task(run.run())
    await wait_for_event(run, "cell_end")
    fleet.end("alpha", "the lease of robot alpha ended: the stack is halted (by `cli`)")
    result = await asyncio.wait_for(task, 60)
    assert result["outcome"] == "cancelled" and result["stopped_by_caller"] is False
    assert "the robot lease was lost" in result["reason"] and "halted" in result["reason"]
    assert gateway.stopped
    assert event(run, "lease_lost")["reason"].endswith("the stack is halted (by `cli`)")
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("lease_released")
    assert event(run, "lease_released")["released"] is False


async def test_an_internal_error_stops_the_robot_and_releases_the_lease(tmp_path):
    run, _, gateway, fleet = make_run(tmp_path, [], provider=FakeProvider(error=RuntimeError("no model")))
    result = await run.run()
    assert result["outcome"] == "error" and "no model" in result["reason"]
    assert gateway.stopped and gateway.cancelled
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("lease_released")
    assert fleet.held == {} and event(run, "lease_released")["released"] is True


async def test_a_refusal_before_the_run_writes_a_refused_record(tmp_path):
    run, _, gateway, fleet = make_run(tmp_path, [FINISH])
    result = await run.refuse("task X of the director runs on robot alpha")
    assert result["outcome"] == "refused" and result["reason"] == "task X of the director runs on robot alpha"
    assert json.loads((run.run_dir / "result.json").read_text())["outcome"] == "refused"
    assert gateway.calls == [] and fleet.calls == []
    assert kinds_of(run) == ["task_start", "task_end"]


async def test_a_record_that_cannot_be_written_still_ends_the_waiters(tmp_path):
    run, _, _, _ = make_run(tmp_path, [FINISH])
    (run.run_dir / "result.json").mkdir()
    waiter = asyncio.create_task(run.wait())
    with pytest.raises(IsADirectoryError):
        await run.refuse("task X of the director runs on robot alpha")
    for _ in range(3):
        await asyncio.sleep(0)
    assert waiter.done() and waiter.result()["outcome"] == "refused"


class SlowTakeFleet(FakeFleet):
    """A fleet whose take waits for `gate`; `entered` tells that it waits."""

    def __init__(self):
        super().__init__()
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()

    async def take(self, robot, name):
        self.entered.set()
        await self.gate.wait()
        return await super().take(robot, name)


@pytest.mark.parametrize("refused", [False, True])
async def test_a_stop_before_the_take_succeeds_sends_nothing_to_the_robot(tmp_path, refused):
    fleet = SlowTakeFleet()
    if refused:
        fleet.refusals["alpha"] = ("leased", "robot alpha is leased by workflow_director_inst (run 3)")
    run, _, gateway, _ = make_run(tmp_path, [FINISH], fleet=fleet)
    job = asyncio.create_task(run.run())
    await fleet.entered.wait()
    await run.stop("user stop")
    fleet.gate.set()
    result = await job
    assert result["outcome"] == ("refused" if refused else "cancelled")
    assert not gateway.stopped and gateway.calls == ["robot.info"]
    assert "stopped" not in kinds_of(run)
    assert fleet.held == {}


class SlowReleaseFleet(FakeFleet):
    """A fleet whose release waits for `gate` once the lease is given back."""

    def __init__(self):
        super().__init__()
        self.releasing = asyncio.Event()
        self.gate = asyncio.Event()

    async def release(self, robot):
        answer = await super().release(robot)
        self.releasing.set()
        await self.gate.wait()
        return answer


async def test_a_stop_while_the_task_ends_waits_and_keeps_the_verdict(tmp_path):
    fleet = SlowReleaseFleet()
    run, _, gateway, _ = make_run(tmp_path, [FINISH], fleet=fleet)
    job = asyncio.create_task(run.run())
    await fleet.releasing.wait()
    stopper = asyncio.create_task(run.stop("user stop"))
    for _ in range(5):
        await asyncio.sleep(0)
    run.stop_later("the task's wall time ran out")
    assert not stopper.done() and run.stop_reason is None and run._stop_task is None
    fleet.gate.set()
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


async def test_motion_locked_at_the_end_stops_the_robot_before_the_release(tmp_path):
    gateway = UnsettledGateway()
    run, _, _, fleet = make_run(tmp_path, [FINISH], gateway=gateway)
    result = await run.run()
    assert result["outcome"] == "success"
    # Once after the first cell (its abandoned motion), once before the release.
    assert gateway.stops == 2
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("lease_released")
    assert event(run, "stopped")["arms_still"] is False
    assert fleet.held == {}


class UnansweredTakeFleet(FakeFleet):
    """A daemon that records the take but whose answer is lost
    (`recorded`), or that never saw it."""

    def __init__(self, recorded: bool):
        super().__init__()
        self.recorded = recorded

    async def take(self, robot, name):
        self.calls.append(("take", robot, name))
        if self.recorded:
            self.held[robot] = name
        raise Refused("unanswered", f"the daemon did not answer the take of robot {robot}: TimeoutError()")


@pytest.mark.parametrize("recorded", [True, False])
async def test_an_unanswered_take_releases_the_lease_best_effort(tmp_path, recorded):
    fleet = UnansweredTakeFleet(recorded)
    run, model, gateway, _ = make_run(tmp_path, [FINISH], fleet=fleet)
    result = await run.run()
    assert result["outcome"] == "refused" and "unanswered" in result["reason"]
    assert fleet.calls == [("take", "alpha", f"task {run.task_id}"), ("release", "alpha")]
    assert fleet.held == {} and model.seen == [] and not gateway.stopped
    released = event(run, "lease_released")
    assert released["released"] is recorded
    assert recorded or released["reason"].startswith("not_leased")
    assert result["lease"]["acquired"] is False and result["lease"]["released"] is recorded
