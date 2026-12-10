"""TaskService: the admission of a goal of `run`, its feedback and its end,
the services tasks, status and stop, and the shutdown. Goals are fakes of the
generated GoalContext; the tasks run the real worker on the fake robot."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from peppygen.exposed_actions.director import run as run_action
from peppygen.exposed_services.director import status as status_service
from peppygen.exposed_services.director import stop as stop_service

from fakes import FakeFleet, FakeGateway, FakeProvider, Scripted, opener
from task_director.model import NO_PROVIDER
from task_director import serve as serve_module
from task_director.serve import TaskService, goal_spec

FINISH = [("finish", {"outcome": "success", "summary": "four objects", "evidence": "chest capture"})]
DEFAULTS = {"model": "node-model", "vlm_model": "node-vlm"}


def goal(task="count the objects", robot="alpha", context=None, options=None, started_by=None) -> SimpleNamespace:
    return SimpleNamespace(task=task, robot=robot, context=context, options=options, started_by=started_by)


class Ctx:
    """A goal of `run` as the generated GoalContext gives it."""

    def __init__(self, data: SimpleNamespace):
        self._request = SimpleNamespace(data=data, instance_id="studio_chat_inst", core_node="cn-local")
        self._cancel = asyncio.Event()
        self.feedback: list[dict] = []
        self.ended: tuple | None = None

    def request(self):
        return self._request

    def goal_id(self) -> str:
        return "goal-1"

    async def cancel_signal(self) -> None:
        await self._cancel.wait()

    def cancel_reason(self) -> str:
        return "cancelled by its caller"

    def cancel(self) -> None:
        self._cancel.set()

    async def publish_feedback(self, **fields) -> None:
        self.feedback.append(fields)

    async def complete(self, **fields) -> None:
        self.ended = ("completed", fields)

    async def complete_cancelled(self, reason, **fields) -> None:
        self.ended = ("cancelled", reason, fields)

    async def fail(self, kind, message) -> None:
        self.ended = ("failed", kind.value, message)

    def events(self) -> list[str]:
        return [item["event"] for item in self.feedback]


def service(tmp_path, rounds=None, *, provider="scripted", fleet=None, gateway=None, progress_s=60.0) -> tuple[TaskService, SimpleNamespace]:
    parts = SimpleNamespace(model=Scripted(rounds or [FINISH]), fleet=fleet or FakeFleet(), gateway=gateway or FakeGateway())
    parts.provider = FakeProvider(parts.model) if provider == "scripted" else provider
    built = TaskService(runs_root=tmp_path, fleet=parts.fleet, provider=parts.provider, open_gateway=opener(parts.gateway), defaults=DEFAULTS, progress_s=progress_s)
    return built, parts


async def until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.01)


# --- Admission ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data, needle",
    [
        (goal(task="  "), "empty"),
        (goal(task="x" * 2001), "at most 2000"),
        (goal(robot="alpha; rm"), "robot name"),
        (goal(robot=""), "robot name"),
        (goal(options="{not json"), "not JSON"),
        (goal(options="[1, 2]"), "JSON object"),
        (goal(options='{"nonsense": 1}'), "unknown task option"),
        (goal(options='{"final_capture": "no"}'), "true or false"),
        (goal(options='{"max_wall_s": -5}'), "above 0"),
        (goal(options='{"max_rounds": 1e400}'), "finite"),
        (goal(options='{"memory_limit_mb": 1e300}'), "from 1024 to 16384"),
    ],
)
def test_an_invalid_goal_is_refused_rejected(tmp_path, data, needle) -> None:
    built, _ = service(tmp_path)
    decision = built.decide(SimpleNamespace(data=data))
    assert decision.refusal is not None and decision.refusal.kind == run_action.FailureKind.REJECTED
    assert needle in decision.refusal.message


def test_a_valid_goal_is_accepted_with_the_node_defaults(tmp_path) -> None:
    built, _ = service(tmp_path)
    assert built.decide(SimpleNamespace(data=goal(options='{"vlm_model": "task-vlm"}'))).refusal is None
    spec = goal_spec(goal(context=[f"turn {index} " + "x" * 2000 for index in range(30)], options='{"vlm_model": "task-vlm"}', started_by="s" * 60), DEFAULTS)
    assert (spec.options.model, spec.options.vlm_model) == ("node-model", "task-vlm")
    assert len(spec.context) == 20 and spec.context[0].startswith("turn 10 ") and len(spec.context[0]) == 1000
    assert spec.started_by == "s" * 40
    assert goal_spec(goal(options=" "), DEFAULTS).options.model == "node-model"


# --- A goal ---------------------------------------------------------------------------


async def test_a_task_ends_with_its_verdict_and_the_record(tmp_path) -> None:
    built, parts = service(tmp_path)
    ctx = Ctx(goal(started_by="studio-chat"))
    await built.serve_goal(ctx)
    events = ctx.events()
    assert events[0] == "task_starts" and events[-1] == "task_ends"
    assert "cell_starts" in events and "cell_ends" in events
    task_id = ctx.feedback[0]["task"]
    assert json.loads(ctx.feedback[0]["details"])["robot"] == "alpha"
    result = json.loads(ctx.feedback[-1]["details"])
    assert result["outcome"] == "success" and result["task_id"] == task_id
    kind, fields = ctx.ended
    assert kind == "completed" and (fields["task"], fields["outcome"], fields["summary"]) == (task_id, "success", "four objects")
    assert json.loads(fields["result"]) == result
    assert parts.provider.made[0] == ("node-model", "high")
    (item,) = built.tasks(None).tasks
    assert (item.task, item.robot, item.state, item.outcome, item.started_by) == (task_id, "alpha", "ended", "success", "studio-chat")
    status = built.status(SimpleNamespace(data=SimpleNamespace(task=task_id)))
    assert status.state == "ended" and json.loads(status.details)["outcome"] == "success"
    # The ended task keeps what the services read, and none of the robot, the worker or the events.
    run = built.runs[task_id]
    assert (run._gateway, run._worker, run._vlm, run._cell_images, run.cells, run.events.recent()) == (None, None, None, [], [], [])


async def test_without_a_provider_each_task_is_refused(tmp_path) -> None:
    built, parts = service(tmp_path, provider=None)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    assert ctx.ended == ("failed", "task_refused", NO_PROVIDER)
    assert ctx.events()[-1] == "task_ends" and json.loads(ctx.feedback[-1]["details"])["outcome"] == "refused"
    assert parts.gateway.calls == []


async def test_an_internal_error_fails_task_error(tmp_path) -> None:
    built, parts = service(tmp_path, provider=FakeProvider(error=RuntimeError("the model client broke")))
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_error") and "the model client broke" in message
    assert parts.gateway.stopped and parts.fleet.held == {}


async def test_one_task_at_a_time_on_a_robot(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"])
    first = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(first))
    await until(lambda: "cell_ends" in first.events())
    second = Ctx(goal(task="wave"))
    await built.serve_goal(second)
    kind, failure, message = second.ended
    first_id = first.feedback[0]["task"]
    assert (kind, failure) == ("failed", "task_refused") and message == f"task {first_id} of the director runs on robot alpha"
    first.cancel()
    await running
    assert first.ended[0] == "cancelled"


async def test_a_cancel_of_the_goal_stops_the_task(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "cell_ends" in ctx.events())
    ctx.cancel()
    await running
    kind, reason, fields = ctx.ended
    assert (kind, reason, fields["outcome"]) == ("cancelled", "cancelled by its caller", "cancelled")
    assert json.loads(fields["result"])["stopped_by_caller"] is True
    assert "stopping" in ctx.events() and ctx.events()[-1] == "task_ends"
    assert parts.gateway.stopped and parts.fleet.held == {}


async def test_the_stop_service_stops_a_task_and_answers_once_it_ended(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"])
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "cell_ends" in ctx.events())
    task_id = ctx.feedback[0]["task"]
    answer = await built.stop(SimpleNamespace(data=SimpleNamespace(task=task_id, reason="the user changed their mind")))
    assert (answer.stopped, answer.state) == (True, "ended")
    await running
    assert ctx.ended[:2] == ("cancelled", "the user changed their mind")
    again = await built.stop(SimpleNamespace(data=SimpleNamespace(task=task_id, reason=None)))
    assert (again.stopped, again.state) == (False, "ended")


@pytest.mark.parametrize("module, call", [(status_service, "status"), (stop_service, "stop")])
async def test_an_unknown_task_is_rejected(tmp_path, module, call) -> None:
    built, _ = service(tmp_path)
    with pytest.raises(module.Failure) as raised:
        answer = getattr(built, call)(SimpleNamespace(data=SimpleNamespace(task="nope", reason=None)))
        if asyncio.iscoroutine(answer):
            await answer
    assert raised.value.kind == module.FailureKind.REJECTED


async def test_the_end_of_the_lease_fails_task_stopped(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "cell_ends" in ctx.events())
    parts.fleet.end("alpha", "the lease of robot alpha ended: the stack is halted (by cli)")
    await running
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_stopped") and "the stack is halted" in message
    assert json.loads(ctx.feedback[-1]["details"])["stopped_by_caller"] is False


async def test_progress_carries_the_session_between_events(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"], progress_s=0.01)
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "progress" in ctx.events())
    progress = next(item for item in ctx.feedback if item["event"] == "progress")
    session = json.loads(progress["details"])
    assert session["robot"] == "alpha" and progress["message"] in ("the task is running", "the task is stopping")
    status = built.status(SimpleNamespace(data=SimpleNamespace(task=progress["task"])))
    assert status.state == "running" and json.loads(status.details)["task_id"] == progress["task"]
    ctx.cancel()
    await running


async def test_a_report_of_a_cell_is_feedback(tmp_path) -> None:
    built, _ = service(tmp_path, [[("python", {"code": "progress('the left arm moves to the cup')"})], FINISH])
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    reports = [item for item in ctx.feedback if item["event"] == "report"]
    assert [item["message"] for item in reports] == ["the left arm moves to the cup"]


async def test_events_that_are_no_feedback_do_not_hold_back_the_progress(tmp_path, monkeypatch) -> None:
    # A clock of serve alone that moves 1 s at each read: twelve robot calls
    # span more than the 5 s window, so a progress goes out among them.
    ticks = iter(range(10_000))
    monkeypatch.setattr(serve_module, "time", SimpleNamespace(monotonic=lambda: float(next(ticks))))
    built, _ = service(tmp_path, progress_s=5.0)
    ctx = Ctx(goal())
    run = SimpleNamespace(task_id="t-1", result=None, stop_reason=None, session={"robot": "alpha"}, spec=SimpleNamespace(robot="alpha"))
    events: asyncio.Queue = asyncio.Queue()
    for _ in range(12):
        events.put_nowait({"kind": "robot_call"})
    job = asyncio.get_running_loop().create_future()
    follow = asyncio.create_task(built._follow(ctx, run, job, events))
    await until(events.empty)
    job.set_result(None)
    await follow
    assert "progress" in ctx.events()


class BrokenFeedbackCtx(Ctx):
    """A goal whose feedback never goes out."""

    async def publish_feedback(self, **fields) -> None:
        raise RuntimeError("the sender is gone")


async def test_feedback_that_does_not_go_out_leaves_the_goal_to_end(tmp_path) -> None:
    built, _ = service(tmp_path, progress_s=0.0)
    ctx = BrokenFeedbackCtx(goal())
    await built.serve_goal(ctx)
    kind, fields = ctx.ended
    assert kind == "completed" and fields["outcome"] == "success"


async def test_an_error_in_the_goal_stops_its_task_and_fails_task_error(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])

    async def broken_follow(ctx, run, job, events):
        while (await events.get())["kind"] != "cell_end":
            pass
        raise RuntimeError("the follower broke")

    built._follow = broken_follow
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, message = ctx.ended
    assert (kind, failure, message) == ("failed", "task_error", "RuntimeError: the follower broke")
    (run,) = built.runs.values()
    assert run.result["outcome"] == "cancelled" and "the goal failed: RuntimeError: the follower broke" in run.result["reason"]
    assert parts.gateway.stopped and parts.fleet.held == {}


async def test_an_error_before_the_task_starts_fails_task_error(tmp_path) -> None:
    root = tmp_path / "not_a_directory"
    root.write_text("")
    built, parts = service(root)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, _ = ctx.ended
    assert (kind, failure) == ("failed", "task_error")
    assert built.runs == {} and parts.gateway.calls == []


async def test_the_shutdown_stops_running_tasks(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    built._goals.add(running)
    await until(lambda: "cell_ends" in ctx.events())
    await built.shutdown(60.0)
    assert running.done()
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_stopped") and "the director shuts down" in message
    assert parts.gateway.stopped and parts.fleet.held == {}
