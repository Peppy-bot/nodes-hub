"""The members of task_director:v1: the action `run` and the services
`tasks`, `status` and `stop`.

`TaskService` admits each goal of `run` (an invalid request is refused
`rejected`), runs one `TaskRun` for it, one task at a time on a robot, gives
the events of the task as feedback (and a `progress` at least every
`PROGRESS_S` of wall time), and ends the goal with the record of the result:
completed for a verdict, cancelled when its caller stopped it, failed
`task_refused`, `task_stopped` or `task_error` otherwise. Each goal ends with
the feedback `task_ends`. A cancel of the goal, or the loss of its sender,
stops the task as the `stop` service does.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Awaitable, Callable

from peppygen.exposed_actions.director import run as run_action
from peppygen.exposed_services.director import status as status_service
from peppygen.exposed_services.director import stop as stop_service
from peppygen.exposed_services.director import tasks as tasks_service

from .director import FINISH_OUTCOMES
from .fleet import Fleet
from .model import Provider
from .runner import TaskOptions, TaskRun, TaskSpec

log = logging.getLogger(__name__)

MAX_TASK_CHARS = 2000
# The earlier turns of a conversation that a task keeps, and their length.
CONTEXT_LINES = 20
CONTEXT_LINE_CHARS = 1000
STARTED_BY_CHARS = 40
ROBOT_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
# The ended tasks that `tasks` and `status` keep.
KEEP_ENDED = 50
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
SHUTDOWN_REASON = "the director shuts down"


def goal_spec(data: Any, defaults: dict) -> TaskSpec:
    """The task of a goal of `run`; raises ValueError for an invalid one.
    `defaults` are the node's task options (its models)."""
    task = (data.task or "").strip()
    if not task:
        raise ValueError("the task is empty")
    if len(task) > MAX_TASK_CHARS:
        raise ValueError(f"the task has {len(task)} characters; at most {MAX_TASK_CHARS}")
    robot = data.robot or ""
    if not ROBOT_NAME.fullmatch(robot):
        raise ValueError(f"robot {robot!r} is not a robot name (letters, digits, _ and -)")
    context = list(data.context or [])
    if not all(isinstance(line, str) for line in context):
        raise ValueError("each line of the context must be text")
    options: Any = {}
    if data.options is not None and data.options.strip():
        try:
            options = json.loads(data.options)
        except ValueError as error:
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


def state_of(run: TaskRun) -> str:
    if run.result is not None:
        return "ended"
    return "stopping" if run.stop_reason is not None else "running"


def to_json(value: Any) -> str:
    return json.dumps(value, default=str)


class TaskService:
    """The tasks of the director in this process."""

    def __init__(
        self,
        *,
        runs_root: str | Path,
        fleet: Fleet,
        provider: Provider | None,
        open_gateway: Callable[[TaskRun], Awaitable[Any]],
        defaults: dict,
        progress_s: float = PROGRESS_S,
    ):
        self.runs_root = Path(runs_root)
        self.fleet = fleet
        self.provider = provider
        self.open_gateway = open_gateway
        self.defaults = dict(defaults)
        self.progress_s = progress_s
        # Every task kept, oldest first: the running ones and the last ended ones.
        self.runs: OrderedDict[str, TaskRun] = OrderedDict()
        self._goals: set[asyncio.Task] = set()

    # --- run ---------------------------------------------------------------

    def decide(self, request: Any) -> run_action.GoalDecision:
        try:
            goal_spec(request.data, self.defaults)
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

    def running_on(self, robot: str) -> TaskRun | None:
        return next((run for run in self.runs.values() if run.spec.robot == robot and run.result is None), None)

    async def serve_goal(self, ctx: Any) -> None:
        """Run the task of an accepted goal and end the goal. An unexpected
        error stops the task and fails the goal `task_error`: it never
        leaves this goal's asyncio task, whose exception no one reads."""
        started: list[TaskRun] = []
        try:
            await self._serve_goal(ctx, started)
        except Exception as error:
            log.exception("the goal %s failed", ctx.goal_id())
            reason = f"{type(error).__name__}: {error}"
            try:
                for run in started:
                    run.stop_later(f"the goal failed: {reason}")
                    await run.wait()
                await ctx.fail(run_action.FailureKind.TASK_ERROR, reason)
            except Exception:
                log.exception("the goal %s could not end", ctx.goal_id())

    async def _serve_goal(self, ctx: Any, started: list[TaskRun]) -> None:
        try:
            spec = goal_spec(ctx.request().data, self.defaults)
        except ValueError as error:
            await ctx.fail(run_action.FailureKind.REJECTED, str(error))
            return
        busy = self.running_on(spec.robot)
        run = TaskRun(spec, runs_root=self.runs_root, fleet=self.fleet, provider=self.provider, open_gateway=self.open_gateway)
        self.runs[run.task_id] = run
        log.info("task %s on robot %s, started by %s", run.task_id, spec.robot, spec.started_by or "-")
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[dict] = asyncio.Queue()
        unsubscribe = run.events.subscribe(lambda event: loop.call_soon_threadsafe(events.put_nowait, event))
        if busy is not None:
            job = asyncio.create_task(run.refuse(f"task {busy.task_id} of the director runs on robot {spec.robot}"))
            watcher = None
        else:
            job = asyncio.create_task(run.run())
            watcher = asyncio.create_task(self._watch_cancel(ctx, run))
        started.append(run)
        try:
            await self._follow(ctx, run, job, events)
        finally:
            unsubscribe()
            if watcher is not None:
                watcher.cancel()
            self._forget_ended()
        try:
            result = job.result()
        except Exception as error:
            log.exception("task %s ended with an error", run.task_id)
            await ctx.fail(run_action.FailureKind.TASK_ERROR, f"{type(error).__name__}: {error}")
            return
        await self._feedback(ctx, run, event="task_ends", message=result["summary"], details=to_json(result))
        await self._end_goal(ctx, run, result)
        log.info("task %s ended: %s", run.task_id, result["outcome"])

    async def _follow(self, ctx: Any, run: TaskRun, job: asyncio.Task, events: asyncio.Queue) -> None:
        """Give each event of the task as feedback until the task ends, and a
        progress when no feedback went out for `progress_s`. Most events of a
        task (its robot calls, for one) are no feedback: they do not count as
        feedback that went out, or a cell that keeps calling the robot would
        leave the goal silent past the progress window of its MCP caller."""
        last = time.monotonic()
        while True:
            getter = asyncio.ensure_future(events.get())
            left = max(0.0, self.progress_s - (time.monotonic() - last))
            done, _ = await asyncio.wait({getter, job}, timeout=left, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                if await self._publish_event(ctx, run, getter.result()):
                    last = time.monotonic()
                if time.monotonic() - last < self.progress_s:
                    continue
            else:
                getter.cancel()
                if job in done:
                    break
            await self._feedback(ctx, run, event="progress", message=f"the task is {state_of(run)}", details=to_json(run.session))
            last = time.monotonic()
        while not events.empty():
            await self._publish_event(ctx, run, events.get_nowait())

    async def _feedback(self, ctx: Any, run: TaskRun, **fields: Any) -> None:
        """One feedback of the goal; one that does not go out is logged, and
        the task and its goal go on."""
        try:
            await ctx.publish_feedback(task=run.task_id, **fields)
        except Exception as error:
            log.warning("task %s: the feedback %s did not go out: %r", run.task_id, fields.get("event"), error)

    async def _publish_event(self, ctx: Any, run: TaskRun, event: dict) -> bool:
        """Give the event as feedback when it is one; True when it is."""
        name = FEEDBACK_EVENTS.get(event["kind"])
        if name is None:
            return False
        if name == "task_starts":
            message = f"task {run.task_id} starts on robot {run.spec.robot}"
        elif name in ("cell_starts", "cell_ends"):
            message = str(event.get("label", "cell"))
        elif name == "report":
            message = str(event.get("message", ""))
        else:
            message = str(event.get("reason", ""))
        details = "" if name in ("report", "stopping") else to_json(event)
        await self._feedback(ctx, run, event=name, message=message, details=details)
        return True

    async def _watch_cancel(self, ctx: Any, run: TaskRun) -> None:
        await ctx.cancel_signal()
        await run.stop(ctx.cancel_reason() or "cancelled by its caller", by_caller=True)

    async def _end_goal(self, ctx: Any, run: TaskRun, result: dict) -> None:
        outcome, reason, summary, text = result["outcome"], result["reason"], result["summary"], to_json(result)
        kinds = run_action.FailureKind
        if outcome in FINISH_OUTCOMES:
            await ctx.complete(task=run.task_id, outcome=outcome, summary=summary, result=text)
        elif outcome == "cancelled" and run.stopped_by_caller:
            await ctx.complete_cancelled(run.stop_reason or reason, task=run.task_id, outcome="cancelled", summary=summary, result=text)
        elif outcome == "cancelled":
            await ctx.fail(kinds.TASK_STOPPED, reason)
        elif outcome == "refused":
            await ctx.fail(kinds.TASK_REFUSED, reason)
        else:
            await ctx.fail(kinds.TASK_ERROR, reason)

    def _forget_ended(self) -> None:
        ended = [task_id for task_id, run in self.runs.items() if run.result is not None]
        for task_id in ended[: max(0, len(ended) - KEEP_ENDED)]:
            del self.runs[task_id]

    # --- the services --------------------------------------------------------

    def _known(self, task_id: str, module: Any) -> TaskRun:
        run = self.runs.get(task_id)
        if run is None:
            raise module.Failure(module.FailureKind.REJECTED, f"the director knows no task {task_id!r}")
        return run

    def tasks(self, _request: Any) -> tasks_service.Response:
        items = [
            tasks_service.ResponseTasksItem(
                task=run.task_id,
                robot=run.spec.robot,
                instruction=run.spec.task,
                state=state_of(run),
                outcome="" if run.result is None else run.result["outcome"],
                started_by=run.spec.started_by,
                started_at=run.started_at,
            )
            for run in reversed(self.runs.values())
        ]
        return tasks_service.Response(tasks=items)

    def status(self, request: Any) -> status_service.Response:
        run = self._known(request.data.task, status_service)
        details = run.session if run.result is None else run.result
        return status_service.Response(state=state_of(run), details=to_json(details))

    async def stop(self, request: Any) -> stop_service.Response:
        run = self._known(request.data.task, stop_service)
        if run.result is not None:
            return stop_service.Response(stopped=False, state="ended")
        await run.stop((request.data.reason or "").strip() or "stopped by the user", by_caller=True)
        await run.wait()
        return stop_service.Response(stopped=True, state=state_of(run))

    def serve_services(self, node_runner: Any) -> list[asyncio.Task]:
        return [
            asyncio.create_task(_serve(module, node_runner, handler), name=f"service {module.__name__}")
            for module, handler in ((tasks_service, self.tasks), (status_service, self.status), (stop_service, self.stop))
        ]

    # --- shutdown ------------------------------------------------------------

    async def shutdown(self, wait_s: float) -> None:
        """Stop every running task (task_stopped) and wait up to `wait_s`
        for their goals to end."""
        for run in list(self.runs.values()):
            if run.result is None:
                run.stop_later(SHUTDOWN_REASON)
        goals = list(self._goals)
        if goals:
            _, pending = await asyncio.wait(goals, timeout=wait_s)
            if pending:
                log.warning("%d task(s) did not end in %.0f s of the shutdown", len(pending), wait_s)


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
