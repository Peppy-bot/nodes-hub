"""The members of task_director:v1: the actions `run` and `abort` and the
service `get_state`.

`TaskService` admits each goal of `run` (an invalid request is refused
`rejected`), runs one `TaskRun` for it, one task at a time (a goal that
arrives while a task runs fails `task_refused`), gives the events of the task
as feedback (and a `progress` at least every `PROGRESS_S` of wall time), and
ends the goal with the record of the result: completed for the verdict
success, failed with the kind of any other verdict (`task_partial`,
`task_failed`, `task_infeasible`, `task_uncertain`), cancelled when its
caller cancelled it or its sender went away, and failed `task_refused`,
`task_stopped` (an abort, the wall-time watchdog, the shutdown) or
`task_error` otherwise. Each goal ends with the feedback `task_ends`, whose
details hold the record (for an internal error, the best record there is,
with the outcome error and its reason). Once the shutdown starts, each new
goal is refused `task_refused`.

The feedback's `activity` is one sentence for the person who looks at the
robot: a first one at `task_starts`, then the last sentence the task
reported (a cell's `progress(...)`), and the reason of the stop from
`stopping` on, repeated in each message until it changes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from peppygen.exposed_actions.task_director import abort as abort_action
from peppygen.exposed_actions.task_director import run as run_action
from peppygen.exposed_services.task_director import get_state as get_state_service

from .model import Provider
from .runner import TaskOptions, TaskRun, TaskSpec
from .sandbox import confine

log = logging.getLogger(__name__)

MAX_TASK_CHARS = 2000
# The earlier turns of a conversation that a task keeps, and their length.
CONTEXT_LINES = 12
CONTEXT_LINE_CHARS = 1000
STARTED_BY_CHARS = 40
PROGRESS_S = 5.0
SERVICE_RETRY_S = 1.0
# The feedback event of each event of the run record that the caller sees.
FEEDBACK_EVENTS = {
    "task_start": "task_starts",
    "cell_start": "cell_starts",
    "cell_end": "cell_ends",
    "progress": "report",
    "stop_requested": "stopping",
}
# The first activity of a task, while its first cell observes the table, and
# that of a task refused before it ran.
FIRST_ACTIVITY = "The robot looks at the table."
REFUSED_ACTIVITY = "The robot stays still: the task director does not run this task."
SHUTDOWN_REASON = "the director shuts down"
STOPPING_REFUSAL = "the task director is stopping"
# The kind of the failure of each verdict other than success.
VERDICT_KINDS = {
    "partial": run_action.FailureKind.TASK_PARTIAL,
    "failed": run_action.FailureKind.TASK_FAILED,
    "infeasible": run_action.FailureKind.TASK_INFEASIBLE,
    "uncertain": run_action.FailureKind.TASK_UNCERTAIN,
}


def goal_spec(data: Any, robot: str, defaults: dict) -> TaskSpec:
    """The task of a goal of `run` on `robot`; raises ValueError for an
    invalid one. `defaults` are the node's task options (its models)."""
    task = (data.task or "").strip()
    if not task:
        raise ValueError("the task is empty")
    if len(task) > MAX_TASK_CHARS:
        raise ValueError(f"the task has {len(task)} characters; at most {MAX_TASK_CHARS}")
    context = list(data.context or [])
    if not all(isinstance(line, str) for line in context):
        raise ValueError("each line of the context must be text")
    options: Any = {}
    if data.options is not None and data.options.strip():
        try:
            options = json.loads(data.options)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"options is not JSON: {error}") from None
        if not isinstance(options, dict):
            raise ValueError("options must be a JSON object")
    return TaskSpec(
        task=task,
        robot=robot,
        context=[line[:CONTEXT_LINE_CHARS] for line in context[-CONTEXT_LINES:]],
        options=TaskOptions.from_dict(options, defaults),
        started_by=(data.started_by or "")[:STARTED_BY_CHARS],
    )


def to_json(value: Any) -> str:
    return json.dumps(value, default=str)


def stop_activity(reason: str) -> str:
    return f"The robot stops: {reason.rstrip('.')}."


def error_record(run: TaskRun | None, reason: str) -> dict:
    """The record of a goal that an internal error ended: the task's own
    record where it has one, else what is known of the task, with the
    outcome error and the reason."""
    if run is not None and run.result is not None:
        return {**run.result, "outcome": "error", "reason": reason}
    return {
        "task_id": "" if run is None else run.task_id,
        "task": "" if run is None else run.spec.task,
        "outcome": "error",
        "reason": reason,
        "summary": f"The director could not run the task: {reason}",
    }


class TaskService:
    """The tasks of the director in this process, one at a time."""

    def __init__(
        self,
        *,
        runs_root: str | Path,
        robot: str,
        provider: Provider | None,
        open_gateway: Callable[[TaskRun], Awaitable[Any]],
        defaults: dict,
        require_landlock: bool = True,
        progress_s: float = PROGRESS_S,
    ):
        self.runs_root = Path(runs_root)
        self.robot = robot
        self.provider = provider
        self.open_gateway = open_gateway
        self.defaults = dict(defaults)
        self.require_landlock = require_landlock
        self.progress_s = progress_s
        # The task that runs now, if any.
        self.current: TaskRun | None = None
        # Set when the shutdown starts: each new goal is refused.
        self.stopping = False
        self._goals: set[asyncio.Task] = set()

    # --- run ---------------------------------------------------------------

    def decide(self, request: Any) -> run_action.GoalDecision:
        try:
            goal_spec(request.data, self.robot, self.defaults)
        except ValueError as error:
            return run_action.GoalDecision.refuse(run_action.FailureKind.REJECTED, str(error))
        return run_action.GoalDecision.accept()

    async def serve_run(self, node_runner: Any) -> None:
        """Answer the goals of `run` until the goal stream closes."""
        action = await run_action.ActionHandle.expose(node_runner)
        while True:
            ctx = await action.handle_goal_next_request(self.decide)
            if ctx is None:
                return
            goal = asyncio.create_task(self.serve_goal(ctx), name=f"goal {ctx.goal_id()}")
            self._goals.add(goal)
            goal.add_done_callback(self._goals.discard)

    def running(self) -> TaskRun | None:
        run = self.current
        return run if run is not None and run.result is None else None

    async def serve_goal(self, ctx: Any) -> None:
        """Run the task of an accepted goal and end the goal. An unexpected
        error stops the task, gives `task_ends` with the best record there
        is (unless it went out already) and fails the goal `task_error`: it
        never leaves this goal's asyncio task, whose exception no one reads."""
        goal: dict[str, Any] = {"run": None, "task_ends": False}
        try:
            await self._serve_goal(ctx, goal)
        except Exception as error:
            log.exception("the goal %s failed", ctx.goal_id())
            reason = f"{type(error).__name__}: {error}"
            run: TaskRun | None = goal["run"]
            try:
                if run is not None:
                    run.stop_later(f"the goal failed: {reason}")
                    try:
                        await run.wait()
                    except Exception:
                        log.exception("task %s has no result", run.task_id)
                if not goal["task_ends"]:
                    activity = stop_activity(f"an internal error ended the task ({reason})")
                    await self._feedback(ctx, "" if run is None else run.task_id, event="task_ends", activity=activity, details=to_json(error_record(run, reason)))
                await ctx.fail(run_action.FailureKind.TASK_ERROR, reason)
            except Exception:
                log.exception("the goal %s could not end", ctx.goal_id())

    async def _serve_goal(self, ctx: Any, goal: dict[str, Any]) -> None:
        try:
            spec = goal_spec(ctx.request().data, self.robot, self.defaults)
        except ValueError as error:
            await ctx.fail(run_action.FailureKind.REJECTED, str(error))
            return
        busy = self.running()
        # A stopped task may leave an object in a hand: the tasks after it are
        # told, until one of them ends in success. So is the task after an
        # internal error, which stops the robot as a stop does, and the first
        # task since the node started, as no one knows how the one before ended.
        last = self.current
        outcome = None if last is None else (last.result or {}).get("outcome")
        after_stop = last is None or last.stop_reason is not None or outcome == "error" or (last.after_stop and outcome != "success")
        run = TaskRun(
            spec, runs_root=self.runs_root, provider=self.provider, open_gateway=self.open_gateway, require_landlock=self.require_landlock, after_stop=after_stop
        )
        log.info("task %s, started by %s", run.task_id, spec.started_by or "-")
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[dict] = asyncio.Queue()
        unsubscribe = run.events.subscribe(lambda event: loop.call_soon_threadsafe(events.put_nowait, event))
        refusal = STOPPING_REFUSAL if self.stopping else None
        if refusal is None and busy is not None:
            refusal = f"task {busy.task_id} runs on robot {self.robot}; abort it first"
        if refusal is not None:
            job = asyncio.create_task(run.refuse(refusal))
            watcher = None
            activity = [REFUSED_ACTIVITY]
        else:
            self.current = run
            job = asyncio.create_task(run.run())
            watcher = asyncio.create_task(self._watch_cancel(ctx, run))
            refused = self.provider is None or (self.require_landlock and confine.landlock_abi() is None)
            activity = [REFUSED_ACTIVITY if refused else FIRST_ACTIVITY]
        goal["run"] = run
        try:
            await self._follow(ctx, run, job, events, activity)
        finally:
            unsubscribe()
            if watcher is not None:
                watcher.cancel()
        # A task that ended with an error leaves it to serve_goal.
        result = job.result()
        await self._feedback(ctx, run.task_id, event="task_ends", activity=activity[0], details=to_json(result))
        goal["task_ends"] = True
        await self._end_goal(ctx, run, result)
        log.info("task %s ended: %s", run.task_id, result["outcome"])

    async def _follow(self, ctx: Any, run: TaskRun, job: asyncio.Task, events: asyncio.Queue, activity: list[str]) -> None:
        """Give each event of the task as feedback until the task ends, and a
        progress when no feedback went out for `progress_s`. Most events of a
        task (its robot calls, for one) are no feedback: they do not count as
        feedback that went out, or a cell that keeps calling the robot would
        leave the goal silent past the progress window of its MCP caller.
        `activity` holds the sentence of the feedback, which the events
        `report` and `stopping` change."""
        last = time.monotonic()
        while True:
            getter = asyncio.ensure_future(events.get())
            left = max(0.0, self.progress_s - (time.monotonic() - last))
            done, _ = await asyncio.wait({getter, job}, timeout=left, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                if await self._publish_event(ctx, run, getter.result(), activity):
                    last = time.monotonic()
                if time.monotonic() - last < self.progress_s:
                    continue
            else:
                getter.cancel()
                if job in done:
                    break
            await self._feedback(ctx, run.task_id, event="progress", activity=activity[0], details=to_json(run.session))
            last = time.monotonic()
        while not events.empty():
            await self._publish_event(ctx, run, events.get_nowait(), activity)

    async def _feedback(self, ctx: Any, task_id: str, **fields: Any) -> None:
        """One feedback of the goal; one that does not go out is logged, and
        the task and its goal go on."""
        try:
            await ctx.publish_feedback(task=task_id, **fields)
        except Exception as error:
            log.warning("task %s: the feedback %s did not go out: %r", task_id or "-", fields.get("event"), error)

    async def _publish_event(self, ctx: Any, run: TaskRun, event: dict, activity: list[str]) -> bool:
        """Give the event as feedback when it is one; True when it is."""
        name = FEEDBACK_EVENTS.get(event["kind"])
        if name is None:
            return False
        if name == "report":
            sentence = str(event.get("message", "")).strip()
            if sentence:
                activity[0] = sentence
        elif name == "stopping":
            activity[0] = stop_activity(str(event.get("reason", "")))
        details = "" if name in ("report", "stopping") else to_json(event)
        await self._feedback(ctx, run.task_id, event=name, activity=activity[0], details=details)
        return True

    async def _watch_cancel(self, ctx: Any, run: TaskRun) -> None:
        await ctx.cancel_signal()
        await run.stop(ctx.cancel_reason() or "cancelled by its caller", by_caller=True)

    async def _end_goal(self, ctx: Any, run: TaskRun, result: dict) -> None:
        outcome, reason, summary, text = result["outcome"], result["reason"], result["summary"], to_json(result)
        kinds = run_action.FailureKind
        if outcome == "success":
            await ctx.complete(task=run.task_id, outcome=outcome, summary=summary, result=text)
        elif outcome in VERDICT_KINDS:
            await ctx.fail(VERDICT_KINDS[outcome], f"{summary} (verdict {outcome}: {reason})")
        elif outcome == "cancelled" and run.stopped_by_caller:
            await ctx.complete_cancelled(run.stop_reason or reason, task=run.task_id, outcome="cancelled", summary=summary, result=text)
        elif outcome == "cancelled":
            await ctx.fail(kinds.TASK_STOPPED, reason)
        elif outcome == "refused":
            await ctx.fail(kinds.TASK_REFUSED, reason)
        else:
            await ctx.fail(kinds.TASK_ERROR, reason)

    # --- abort ---------------------------------------------------------------

    async def serve_abort(self, node_runner: Any) -> None:
        """Answer the goals of `abort` until the goal stream closes."""
        action = await abort_action.ActionHandle.expose(node_runner)
        while True:
            ctx = await action.handle_goal_next_request(lambda _request: abort_action.GoalDecision.accept())
            if ctx is None:
                return
            goal = asyncio.create_task(self.abort(ctx), name=f"abort {ctx.goal_id()}")
            self._goals.add(goal)
            goal.add_done_callback(self._goals.discard)

    async def abort(self, ctx: Any) -> None:
        """Stop the running task (its run fails task_stopped) and complete
        once it ended: success false when the stop did not bring the robot
        to rest. A task that was already ending with its own verdict keeps
        it, and the abort names no task."""
        run = self.running()
        if run is None:
            await ctx.complete(success=True, message="no task was running", aborted_task="")
            return
        reason = (ctx.request().data.reason or "").strip()
        try:
            await run.stop(f"aborted: {reason}" if reason else "aborted", by_caller=False)
            result = await run.wait()
        except Exception as error:
            log.exception("the abort of task %s failed", run.task_id)
            await ctx.complete(success=False, message=f"the abort failed: {type(error).__name__}: {error}", aborted_task=run.task_id)
            return
        if run.stop_reason is None:
            message = f"task {run.task_id} ended on its own ({result['outcome']}) before the abort could stop it"
            await ctx.complete(success=True, message=message, aborted_task="")
        elif run.rest_failure is not None:
            message = f"task {run.task_id} stopped, but the robot was not brought to rest: {run.rest_failure}"
            await ctx.complete(success=False, message=message, aborted_task=run.task_id)
        else:
            await ctx.complete(success=True, message=f"task {run.task_id} stopped; the robot is at rest", aborted_task=run.task_id)

    # --- get_state -------------------------------------------------------------

    def get_state(self, _request: Any) -> get_state_service.Response:
        run = self.running()
        elapsed = 0.0
        if run is not None and run.started_monotonic is not None:
            elapsed = round(time.monotonic() - run.started_monotonic, 3)
        return get_state_service.Response(
            current_task="" if run is None else run.task_id,
            instruction="" if run is None else run.spec.task,
            elapsed_s=elapsed,
            model_provider="" if self.provider is None else self.provider.name,
        )

    def serve_services(self, node_runner: Any) -> list[asyncio.Task]:
        return [
            asyncio.create_task(self.serve_abort(node_runner), name="abort"),
            asyncio.create_task(_serve(get_state_service, node_runner, self.get_state), name="service get_state"),
        ]

    # --- shutdown ------------------------------------------------------------

    async def shutdown(self, wait_s: float) -> None:
        """Refuse each new goal, stop the running task (task_stopped) and
        wait up to `wait_s` for the goals to end."""
        self.stopping = True
        run = self.running()
        if run is not None:
            run.stop_later(SHUTDOWN_REASON)
        goals = list(self._goals)
        if goals:
            _, pending = await asyncio.wait(goals, timeout=wait_s)
            if pending:
                log.warning("%d goal(s) did not end in %.0f s of the shutdown", len(pending), wait_s)


async def _serve(module: Any, node_runner: Any, handler: Callable) -> None:
    """Serve one service for the node's life; listen again after an error."""
    while True:
        try:
            await module.handle_requests(node_runner, handler)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.error("the service %s failed: %r", module.__name__, error)
        await asyncio.sleep(SERVICE_RETRY_S)
