"""TaskRun with the robot's lease, offline: the real Apptainer worker, a
scripted model, the fake robot of test_runner and a fake brain_lease node on
loopback. The lease is taken after robot.info and before any motion, a lease
of another client ends the task refused, and the lease is released on every
terminal path."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from task_director.runner import TaskOptions, TaskRun, TaskSpec

sys.path.insert(0, str(Path(__file__).parent))
from fake_lease import FakeLeaseNode  # noqa: E402
from test_runner import FakeGateway, Scripted, _have_apptainer  # noqa: E402

pytestmark = pytest.mark.skipif(not _have_apptainer(), reason="no apptainer")

FINISH = [("finish", {"outcome": "success", "summary": "done", "evidence": "chest capture"})]


@pytest.fixture
async def node():
    fake = await FakeLeaseNode().start()
    yield fake
    await fake.close()


def make_run(tmp_path, node, rounds, *, gateway=None, model_factory=None, renew_period_s=2.0):
    model = Scripted(rounds)
    gateway = gateway or FakeGateway()
    run = TaskRun(
        TaskSpec(task="count the objects", options=TaskOptions(final_capture=False)),
        runs_root=tmp_path,
        model_factory=model_factory or (lambda provider, name, effort: model),
        gateway_factory=lambda run: gateway,
        lease_url=None if node is None else node.url,
        lease_renew_period_s=renew_period_s,
    )
    return run, model, gateway


def kinds_of(run: TaskRun) -> list[str]:
    return [json.loads(line)["kind"] for line in (run.run_dir / "events.jsonl").read_text().splitlines()]


def event(run: TaskRun, kind: str) -> dict:
    found = [json.loads(line) for line in (run.run_dir / "events.jsonl").read_text().splitlines() if json.loads(line)["kind"] == kind]
    assert len(found) == 1, (kind, found)
    return found[0]


async def test_the_lease_is_taken_before_the_first_motion_and_released_at_success(tmp_path, node):
    run, _, gateway = make_run(tmp_path, node, [FINISH])
    result = await run.run()
    assert result["outcome"] == "success"
    kinds = kinds_of(run)
    assert kinds.index("lease_acquired") < kinds.index("cell_start")
    assert kinds.index("lease_released") < kinds.index("task_end")
    acquired = event(run, "lease_acquired")
    assert acquired["name"] == f"intelligence brain task {run.task_id}" and acquired["open"] is True
    assert event(run, "lease_released")["released"] is True
    assert gateway.calls[0] == "robot.info" and "robot.move_to_ready" in gateway.calls
    assert [route for route, _ in node.calls][0] == "hold" and [route for route, _ in node.calls][-1] == "release"
    assert node.held == {}
    assert result["lease"]["acquired"] is True and result["lease"]["released"] is True


async def test_a_lease_of_another_client_ends_the_task_refused_before_any_motion(tmp_path, node):
    node.other["alpha"] = ("workflow_director_inst", "run 3")
    run, model, gateway = make_run(tmp_path, node, [FINISH])
    result = await run.run()
    assert result["outcome"] == "refused"
    assert "workflow_director_inst" in result["reason"] and "run 3" in result["reason"]
    assert gateway.calls == ["robot.info"]
    assert model.seen == []
    kinds = kinds_of(run)
    assert "lease_refused" in kinds and "lease_acquired" not in kinds and "cell_start" not in kinds
    assert event(run, "lease_refused")["failure_kind"] == "leased"
    assert result["lease"]["refusal"]["kind"] == "leased"


async def test_a_halt_ends_the_task_refused(tmp_path, node):
    node.halted = True
    run, _, gateway = make_run(tmp_path, node, [FINISH])
    result = await run.run()
    assert result["outcome"] == "refused" and "halted" in result["reason"]
    assert gateway.calls == ["robot.info"]


async def test_a_lease_node_that_does_not_answer_refuses_the_task(tmp_path):
    run = TaskRun(
        TaskSpec(task="count the objects", options=TaskOptions(final_capture=False)),
        runs_root=tmp_path,
        model_factory=lambda provider, name, effort: Scripted([FINISH]),
        gateway_factory=lambda run: FakeGateway(),
        lease_url="http://127.0.0.1:9",
    )
    result = await run.run()
    assert result["outcome"] == "refused" and "does not answer" in result["reason"]


async def test_a_stop_mid_task_stops_the_robot_then_releases_the_lease(tmp_path, node):
    run, _, gateway = make_run(tmp_path, node, ["wait"])
    task = asyncio.create_task(run.run())
    while not node.held or not run.events.recent("cell_end"):
        await asyncio.sleep(0.05)
    await run.stop("test stop")
    result = await asyncio.wait_for(task, 30)
    assert result["outcome"] == "cancelled"
    assert gateway.stopped
    kinds = kinds_of(run)
    assert kinds.index("stopped") < kinds.index("lease_released")
    assert node.held == {} and event(run, "lease_released")["released"] is True


async def test_a_lease_lost_mid_task_stops_the_task(tmp_path, node):
    run, _, gateway = make_run(tmp_path, node, ["wait"], renew_period_s=0.05)
    task = asyncio.create_task(run.run())
    while not run.events.recent("cell_end"):
        await asyncio.sleep(0.05)
    node.end("alpha", "the stack is halted (by `cli`)")
    result = await asyncio.wait_for(task, 30)
    assert result["outcome"] == "cancelled"
    assert "the robot lease was lost" in result["reason"] and "halted" in result["reason"]
    assert gateway.stopped
    assert event(run, "lease_lost")["reason"].endswith("the stack is halted (by `cli`)")
    released = event(run, "lease_released")
    assert released["released"] is False and "halted" in released["reason"]
    assert [route for route, _ in node.calls].count("release") == 0


async def test_an_internal_error_releases_the_lease(tmp_path, node):
    def broken_model(provider, name, effort):
        raise RuntimeError("no model")

    run, _, _ = make_run(tmp_path, node, [], model_factory=broken_model)
    result = await run.run()
    assert result["outcome"] == "error" and "no model" in result["reason"]
    assert node.held == {} and event(run, "lease_released")["released"] is True


async def test_without_a_lease_url_the_task_holds_no_lease(tmp_path):
    run, _, _ = make_run(tmp_path, None, [FINISH])
    result = await run.run()
    assert result["outcome"] == "success"
    assert "lease_acquired" not in kinds_of(run)
    assert result["lease"] == {"url": None, "name": None, "acquired": False, "released": None, "lost": None, "refusal": None}
