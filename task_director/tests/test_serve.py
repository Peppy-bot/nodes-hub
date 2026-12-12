"""TaskService: the admission of a goal of `run`, its feedback and its end,
the action `abort`, the service `get_state`, and the shutdown. Goals are
fakes of the generated GoalContext; the tasks run the real worker on the
fake robot."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from peppygen.exposed_actions.task_director import run as run_action

from brainlib.errors import FAILED, RobotError
from fakes import FakeGateway, FakeProvider, Scripted, opener
from task_director import serve as serve_module
from task_director.model import NO_PROVIDER
from task_director.runner import NO_LANDLOCK, TaskRun
from task_director.sandbox import confine
from task_director.serve import FIRST_ACTIVITY, REFUSED_ACTIVITY, TaskService, goal_spec

FINISH = [("finish", {"outcome": "success", "summary": "four objects", "evidence": "chest capture"})]
DEFAULTS = {"model": "node-model", "vlm_model": "node-vlm"}


def finish(outcome: str) -> list:
    return [("finish", {"outcome": outcome, "summary": f"the task ended {outcome}", "evidence": "chest capture"})]


def goal(task="count the objects", context=None, options=None, started_by=None) -> SimpleNamespace:
    return SimpleNamespace(task=task, context=context, options=options, started_by=started_by)


class Ctx:
    """A goal of `run` or `abort` as the generated GoalContext gives it."""

    def __init__(self, data: SimpleNamespace):
        self._request = SimpleNamespace(data=data, instance_id="workflow_director_inst", core_node="cn-local")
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


def service(tmp_path, rounds=None, *, provider="scripted", gateway=None, progress_s=60.0) -> tuple[TaskService, SimpleNamespace]:
    parts = SimpleNamespace(model=Scripted(rounds or [FINISH]), gateway=gateway or FakeGateway())
    parts.provider = FakeProvider(parts.model) if provider == "scripted" else provider
    built = TaskService(runs_root=tmp_path, robot="alpha", provider=parts.provider, open_gateway=opener(parts.gateway), defaults=DEFAULTS, progress_s=progress_s)
    return built, parts


async def until(condition) -> None:
    while not condition():
        await asyncio.sleep(0.01)


async def running_goal(built: TaskService) -> tuple[Ctx, asyncio.Task]:
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "cell_ends" in ctx.events())
    return ctx, running


# --- Admission ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data, needle",
    [
        (goal(task="  "), "empty"),
        (goal(task="x" * 2001), "at most 2000"),
        (goal(options="{not json"), "not JSON"),
        (goal(options="[" * 100000), "not JSON"),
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
    spec = goal_spec(goal(context=[f"turn {index} " + "x" * 2000 for index in range(30)], options='{"vlm_model": "task-vlm"}', started_by="s" * 60), "alpha", DEFAULTS)
    assert (spec.robot, spec.options.model, spec.options.vlm_model) == ("alpha", "node-model", "task-vlm")
    assert len(spec.context) == 12 and spec.context[0].startswith("turn 18 ") and len(spec.context[0]) == 1000
    assert spec.started_by == "s" * 40
    assert goal_spec(goal(options=" "), "alpha", DEFAULTS).options.model == "node-model"


# --- The end of a goal ------------------------------------------------------------------


async def test_a_success_completes_the_goal_with_the_record(tmp_path) -> None:
    built, parts = service(tmp_path)
    ctx = Ctx(goal(started_by="studio-chat"))
    await built.serve_goal(ctx)
    events = ctx.events()
    assert events[0] == "task_starts" and events[-1] == "task_ends"
    task_id = ctx.feedback[0]["task"]
    assert json.loads(ctx.feedback[0]["details"])["robot"] == "alpha"
    result = json.loads(ctx.feedback[-1]["details"])
    assert result["outcome"] == "success" and result["task_id"] == task_id and result["started_by"] == "studio-chat"
    kind, fields = ctx.ended
    assert kind == "completed" and (fields["task"], fields["outcome"], fields["summary"]) == (task_id, "success", "four objects")
    assert json.loads(fields["result"]) == result
    assert parts.provider.made[0] == ("node-model", "high")
    # The ended task keeps none of the robot, the worker or the events.
    run = built.current
    assert (run._gateway, run._worker, run._vlm, run._cell_images, run.cells, run.events.recent()) == (None, None, None, [], [], [])
    assert built.running() is None


@pytest.mark.parametrize("outcome", ["partial", "failed", "infeasible", "uncertain"])
async def test_each_other_verdict_fails_the_goal_with_its_kind_after_the_record(tmp_path, outcome) -> None:
    built, _ = service(tmp_path, [finish(outcome)])
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", f"task_{outcome}")
    assert message.startswith(f"the task ended {outcome}") and f"verdict {outcome}" in message
    assert ctx.events()[-1] == "task_ends" and json.loads(ctx.feedback[-1]["details"])["outcome"] == outcome


async def test_one_cell_starts_per_cell(tmp_path) -> None:
    built, _ = service(tmp_path, [[("python", {"code": "print(1)"})], FINISH])
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    starts = [json.loads(item["details"]) for item in ctx.feedback if item["event"] == "cell_starts"]
    assert [item["label"] for item in starts] == ["first observation", "director", "final record capture"]
    assert ctx.events().count("cell_ends") == 3


async def test_without_a_provider_each_task_is_refused(tmp_path) -> None:
    built, parts = service(tmp_path, provider=None)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    assert ctx.ended == ("failed", "task_refused", NO_PROVIDER)
    assert ctx.events()[-1] == "task_ends" and json.loads(ctx.feedback[-1]["details"])["outcome"] == "refused"
    assert {item["activity"] for item in ctx.feedback} == {REFUSED_ACTIVITY}
    assert parts.gateway.calls == []


async def test_without_landlock_each_task_is_refused_naming_the_parameter(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(confine, "landlock_abi", lambda: None)
    built, parts = service(tmp_path)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    assert ctx.ended == ("failed", "task_refused", NO_LANDLOCK)
    assert parts.gateway.calls == [] and parts.model.seen == []


async def test_an_internal_error_fails_task_error(tmp_path) -> None:
    built, parts = service(tmp_path, provider=FakeProvider(error=RuntimeError("the model client broke")))
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_error") and "the model client broke" in message
    assert parts.gateway.stopped
    assert ctx.events()[-1] == "task_ends" and json.loads(ctx.feedback[-1]["details"])["outcome"] == "error"


async def test_one_task_at_a_time(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    first, running = await running_goal(built)
    second = Ctx(goal(task="wave"))
    await built.serve_goal(second)
    kind, failure, message = second.ended
    first_id = first.feedback[0]["task"]
    assert (kind, failure) == ("failed", "task_refused") and message == f"task {first_id} runs on robot alpha; abort it first"
    assert second.events() == ["task_starts", "task_ends"]
    assert built.running() is not None and built.running().task_id == first_id
    first.cancel()
    await running
    assert first.ended[0] == "cancelled"


async def test_a_cancel_of_the_goal_stops_the_task_and_ends_it_cancelled(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx, running = await running_goal(built)
    ctx.cancel()
    await running
    kind, reason, fields = ctx.ended
    assert (kind, reason, fields["outcome"]) == ("cancelled", "cancelled by its caller", "cancelled")
    assert json.loads(fields["result"])["stopped_by_caller"] is True
    assert "stopping" in ctx.events() and ctx.events()[-1] == "task_ends"
    assert parts.gateway.stopped


async def test_the_first_task_and_the_tasks_after_a_stopped_one_are_told_until_one_succeeds(tmp_path) -> None:
    built, parts = service(tmp_path, [FINISH, "wait", finish("failed"), FINISH, FINISH])
    first = Ctx(goal())
    await built.serve_goal(first)
    assert first.ended[0] == "completed" and built.current.after_stop is True
    ctx, running = await running_goal(built)
    assert built.current.after_stop is False
    ctx.cancel()
    await running
    parts.gateway.cancelled = False
    for after_stop, ended in ((True, "failed"), (True, "completed"), (False, "completed")):
        moves = parts.gateway.calls.count("robot.move_to_ready")
        nxt = Ctx(goal())
        await built.serve_goal(nxt)
        assert (nxt.ended[0] == "completed") is (ended == "completed") and built.current.after_stop is after_stop
        assert json.loads(nxt.feedback[-1]["details"])["after_stop"] is after_stop
        assert parts.gateway.calls.count("robot.move_to_ready") == moves + (0 if after_stop else 1)


async def test_the_task_after_an_internal_error_is_told(tmp_path) -> None:
    built, parts = service(tmp_path, [FINISH, FINISH])
    await built.serve_goal(Ctx(goal()))
    working = built.provider
    built.provider = FakeProvider(error=RuntimeError("the model client broke"))
    broken = Ctx(goal())
    await built.serve_goal(broken)
    assert broken.ended[1] == "task_error" and built.current.after_stop is False
    built.provider, parts.gateway.cancelled = working, False
    nxt = Ctx(goal())
    await built.serve_goal(nxt)
    assert nxt.ended[0] == "completed" and built.current.after_stop is True


async def test_an_abort_fails_the_run_task_stopped_and_completes_once_it_ended(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx, running = await running_goal(built)
    task_id = ctx.feedback[0]["task"]
    abort = Ctx(SimpleNamespace(reason="the operator pressed stop"))
    await built.abort(abort)
    assert abort.ended == ("completed", {"success": True, "message": f"task {task_id} stopped; the robot is at rest", "aborted_task": task_id})
    await running
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_stopped") and "aborted: the operator pressed stop" in message
    assert json.loads(ctx.feedback[-1]["details"])["stopped_by_caller"] is False
    assert parts.gateway.stopped
    idle = Ctx(SimpleNamespace(reason=""))
    await built.abort(idle)
    assert idle.ended == ("completed", {"success": True, "message": "no task was running", "aborted_task": ""})


class RestlessGateway(FakeGateway):
    """A robot whose stop goes unanswered and whose arms do not settle."""

    async def stop_robot(self, reason=""):
        raise RobotError("robot.stop", "unavailable", "unreachable", "the backbone does not answer")

    async def reconcile(self):
        raise RobotError("reconcile", FAILED, "not_still", "the arms did not hold still")


async def test_an_abort_that_does_not_bring_the_robot_to_rest_fails_naming_why(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"], gateway=RestlessGateway())
    ctx, running = await running_goal(built)
    task_id = ctx.feedback[0]["task"]
    abort = Ctx(SimpleNamespace(reason="the operator pressed stop"))
    await built.abort(abort)
    await running
    kind, fields = abort.ended
    assert (kind, fields["success"], fields["aborted_task"]) == ("completed", False, task_id)
    assert fields["message"] == (
        f"task {task_id} stopped, but the robot was not brought to rest: "
        "robot.stop was not answered (the backbone does not answer); the arms were not seen still (the arms did not hold still)"
    )
    assert ctx.ended[:2] == ("failed", "task_stopped")


class SlowCloseGateway(FakeGateway):
    """A gateway whose close waits for `gate`: the task is ending meanwhile."""

    def __init__(self):
        super().__init__()
        self.closing = asyncio.Event()
        self.gate = asyncio.Event()

    async def close(self):
        self.closing.set()
        await self.gate.wait()
        await super().close()


async def test_an_abort_while_the_task_ends_on_its_own_names_no_task(tmp_path) -> None:
    gateway = SlowCloseGateway()
    built, _ = service(tmp_path, gateway=gateway)
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await gateway.closing.wait()
    abort = Ctx(SimpleNamespace(reason="late"))
    aborting = asyncio.create_task(built.abort(abort))
    for _ in range(5):
        await asyncio.sleep(0)
    assert not aborting.done()
    gateway.gate.set()
    await aborting
    await running
    task_id = ctx.feedback[0]["task"]
    assert abort.ended == ("completed", {"success": True, "message": f"task {task_id} ended on its own (success) before the abort could stop it", "aborted_task": ""})
    assert ctx.ended[0] == "completed" and ctx.ended[1]["outcome"] == "success"


async def test_get_state_gives_the_running_task_and_the_provider(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"])
    idle = built.get_state(None)
    assert (idle.current_task, idle.instruction, idle.elapsed_s, idle.model_provider) == ("", "", 0.0, "fake")
    ctx, running = await running_goal(built)
    state = built.get_state(None)
    assert (state.current_task, state.instruction) == (ctx.feedback[0]["task"], "count the objects") and state.elapsed_s > 0
    ctx.cancel()
    await running
    assert built.get_state(None).current_task == ""
    none, _ = service(tmp_path, provider=None)
    assert none.get_state(None).model_provider == ""


# --- Feedback --------------------------------------------------------------------------


async def test_the_activity_is_the_last_reported_sentence_until_another(tmp_path) -> None:
    code = "progress('The left arm reaches for the cup.')\nprint('no sentence')"
    built, _ = service(tmp_path, [[("python", {"code": code})], [("python", {"code": "print(2)"})], FINISH], progress_s=60.0)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    pairs = [(item["event"], item["activity"]) for item in ctx.feedback]
    assert pairs[0] == ("task_starts", FIRST_ACTIVITY)
    reported = pairs.index(("report", "The left arm reaches for the cup."))
    assert all(activity == FIRST_ACTIVITY for _, activity in pairs[:reported])
    assert all(activity == "The left arm reaches for the cup." for _, activity in pairs[reported:])
    assert [item["details"] for item in ctx.feedback if item["event"] == "report"] == [""]


async def test_from_stopping_on_the_activity_is_the_reason_of_the_stop(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"])
    ctx, running = await running_goal(built)
    ctx.cancel()
    await running
    stopping = ctx.events().index("stopping")
    assert {item["activity"] for item in ctx.feedback[stopping:]} == {"The robot stops: cancelled by its caller."}


async def test_progress_carries_the_session_between_events(tmp_path) -> None:
    built, _ = service(tmp_path, ["wait"], progress_s=0.01)
    ctx = Ctx(goal())
    running = asyncio.create_task(built.serve_goal(ctx))
    await until(lambda: "progress" in ctx.events())
    progress = next(item for item in ctx.feedback if item["event"] == "progress")
    session = json.loads(progress["details"])
    assert session["robot"] == "alpha" and session["task_id"] == progress["task"] and progress["activity"] == FIRST_ACTIVITY
    ctx.cancel()
    await running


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
    follow = asyncio.create_task(built._follow(ctx, run, job, events, [FIRST_ACTIVITY]))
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

    async def broken_follow(ctx, run, job, events, activity):
        while (await events.get())["kind"] != "cell_end":
            pass
        raise RuntimeError("the follower broke")

    built._follow = broken_follow
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, message = ctx.ended
    assert (kind, failure, message) == ("failed", "task_error", "RuntimeError: the follower broke")
    run = built.current
    assert run.result["outcome"] == "cancelled" and "the goal failed: RuntimeError: the follower broke" in run.result["reason"]
    assert parts.gateway.stopped
    assert ctx.events()[-1] == "task_ends"
    record = json.loads(ctx.feedback[-1]["details"])
    assert (record["task_id"], record["outcome"], record["reason"]) == (run.task_id, "error", "RuntimeError: the follower broke")


async def test_an_error_before_the_task_starts_fails_task_error(tmp_path) -> None:
    root = tmp_path / "not_a_directory"
    root.write_text("")
    built, parts = service(root)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, failure, reason = ctx.ended
    assert (kind, failure) == ("failed", "task_error")
    assert built.current is None and parts.gateway.calls == []
    assert ctx.events() == ["task_ends"] and ctx.feedback[0]["task"] == ""
    assert json.loads(ctx.feedback[0]["details"]) == {"task_id": "", "task": "", "outcome": "error", "reason": reason, "summary": f"The director could not run the task: {reason}"}


async def test_a_task_that_ends_with_an_error_gives_task_ends_with_the_reason(tmp_path, monkeypatch) -> None:
    def broken(self, *args):
        raise RuntimeError("no result")

    monkeypatch.setattr(TaskRun, "_result", broken)
    built, _ = service(tmp_path)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    assert ctx.ended == ("failed", "task_error", "RuntimeError: no result")
    assert ctx.events()[-1] == "task_ends" and ctx.events().count("task_ends") == 1
    record = json.loads(ctx.feedback[-1]["details"])
    assert (record["task_id"], record["outcome"], record["reason"]) == (ctx.feedback[0]["task"], "error", "RuntimeError: no result")


async def test_a_record_that_cannot_be_written_keeps_the_verdict_of_the_goal(tmp_path, monkeypatch) -> None:
    def full(self):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(TaskRun, "_write_record", full)
    built, _ = service(tmp_path)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    kind, fields = ctx.ended
    assert (kind, fields["outcome"]) == ("completed", "success")
    assert "No space left on device" in json.loads(fields["result"])["record_error"]
    assert json.loads(ctx.feedback[-1]["details"])["record_error"] == json.loads(fields["result"])["record_error"]


async def test_the_shutdown_stops_the_running_task(tmp_path) -> None:
    built, parts = service(tmp_path, ["wait"])
    ctx, running = await running_goal(built)
    built._goals.add(running)
    await built.shutdown(60.0)
    assert running.done()
    kind, failure, message = ctx.ended
    assert (kind, failure) == ("failed", "task_stopped") and "the director shuts down" in message
    assert parts.gateway.stopped


async def test_once_the_shutdown_starts_a_new_goal_is_refused(tmp_path) -> None:
    built, parts = service(tmp_path)
    await built.shutdown(1.0)
    ctx = Ctx(goal())
    await built.serve_goal(ctx)
    assert ctx.ended == ("failed", "task_refused", "the task director is stopping")
    assert ctx.events() == ["task_starts", "task_ends"] and parts.gateway.calls == [] and built.running() is None
