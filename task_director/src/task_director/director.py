"""The Director: one model in a bounded observe, act, verify loop.

Each round the model answers with one tool call: `python` runs a cell of
code-as-policy in the isolated worker, `finish` ends the task with an outcome
and the evidence for it. The conversation is append-only (the provider keeps
earlier rounds cached and validates its own reasoning blocks against them),
so images are bounded per round instead of pruned afterwards.

The Director does not move the robot itself: every action is an operation that
a cell asks the gateway for. It decides, the cells act, the observations come
back as cell results.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

import numpy as np
from PIL import Image

from .model import ModelClient, ModelError, ModelTurn, Usage

OUTCOMES = ("success", "partial", "failed", "infeasible", "uncertain", "cancelled")
FINISH_OUTCOMES = ("success", "partial", "failed", "infeasible", "uncertain")

PYTHON_TOOL = {
    "name": "python",
    "description": (
        "Run one cell of Python in the robot's code worker and get its result: stdout, the error "
        "with its traceback, the value of the last expression, the robot operations the cell made "
        "(each with its outcome) and the images it showed with show(). Variables persist between "
        "cells of this task. The cell blocks while the robot moves. Keep a cell to one coherent "
        "step (observe, or pick, or place, or verify) so you can look at its result before the next."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "Python source of the cell."}},
        "required": ["code"],
        "additionalProperties": False,
    },
    "strict": True,
}

FINISH_TOOL = {
    "name": "finish",
    "description": (
        "End the task and tell the user the outcome. outcome is success (the task is done and a "
        "fresh observation after your last motion shows it), partial (some of it is done; say "
        "what), failed (you tried and could not do it), infeasible (it cannot be done here: the "
        "object is missing, out of reach, or the request is impossible; say why) or uncertain "
        "(you cannot tell from your observations). summary is two or three plain sentences for "
        "the user. evidence names the observations that show the outcome (what you measured, "
        "from which capture)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "outcome": {"type": "string", "enum": list(FINISH_OUTCOMES)},
            "summary": {"type": "string"},
            "evidence": {"type": "string"},
        },
        "required": ["outcome", "summary", "evidence"],
        "additionalProperties": False,
    },
    "strict": True,
}


@dataclass
class CellView:
    """What the Director sees of one executed cell."""

    text: str
    images: list[tuple[np.ndarray, str]] = field(default_factory=list)
    # The cell sent a motion to the robot.
    moved_robot: bool = False
    # The cell captured a camera frame after its last motion (or captured one
    # and did not move).
    observed_after_motion: bool = False
    ok: bool = True


class CellRunner(Protocol):
    async def __call__(self, code: str) -> CellView: ...


@dataclass
class DirectorConfig:
    max_rounds: int = 60
    # From this many rounds left, every round's results say how many are left.
    rounds_notice_from: int = 5
    max_images_per_round: int = 4
    image_max_side: int = 1024
    max_tokens: int = 16000
    # The longest a final report after a round limit or a spent budget may take,
    # and the least time left that is worth one.
    final_report_timeout_s: float = 90.0
    final_report_min_s: float = 15.0
    # Reject a first `success` that no observation after the last motion supports.
    require_post_motion_observation: bool = True


@dataclass
class DirectorResult:
    outcome: str
    summary: str
    evidence: str
    rounds: int
    usage: Usage
    model: str
    reason: str = ""
    round_seconds: list[float] = field(default_factory=list)


def image_block(image: np.ndarray, max_side: int) -> dict:
    """An RGB uint8 array as a base64 JPEG image block, longest side at most `max_side`."""
    picture = Image.fromarray(np.asarray(image, dtype=np.uint8))
    scale = max_side / max(picture.size)
    if scale < 1.0:
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.LANCZOS)
    buffer = io.BytesIO()
    picture.convert("RGB").save(buffer, format="JPEG", quality=85)
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(buffer.getvalue()).decode("ascii")},
    }


def view_blocks(view: CellView, config: DirectorConfig) -> list[dict]:
    blocks: list[dict] = [{"type": "text", "text": view.text or "(no output)"}]
    images = view.images[-config.max_images_per_round :]
    if len(view.images) > len(images):
        blocks.append({"type": "text", "text": f"({len(view.images) - len(images)} earlier images of this cell not shown)"})
    for image, caption in images:
        if caption:
            blocks.append({"type": "text", "text": f"Image: {caption}"})
        blocks.append(image_block(image, config.image_max_side))
    return blocks


class Director:
    def __init__(
        self,
        model: ModelClient,
        config: DirectorConfig,
        *,
        on_event: Callable[[str, dict], None] | None = None,
        tools: list[dict] | None = None,
        translate: Callable[[str, dict], str] | None = None,
    ):
        """`tools` replaces the `python` tool (`finish` is always offered);
        `translate(name, input)` turns a call of one of them into the code of
        a cell, or raises ValueError with what is wrong with the call."""
        self.model = model
        self.config = config
        self.on_event = on_event or (lambda kind, fields: None)
        self.action_tools = tools
        self.translate = translate

    async def run(
        self,
        *,
        system: str,
        first_message: list[dict],
        run_cell: Callable[[str], Awaitable[CellView]],
        cancel: asyncio.Event,
        budget_left: Callable[[], str | None],
        report_time_left: Callable[[], float] | None = None,
    ) -> DirectorResult:
        """Drive the loop until `finish`, a spent budget, a cancel or a model failure.

        `budget_left` returns None while the task may go on, else the reason it
        must stop (wall time, robot actions, model calls). `report_time_left`
        returns the seconds a final report may take after a round limit or a
        spent budget (0 or less: no final report, e.g. the model-call budget
        is spent); without it the report may take `final_report_timeout_s`.
        """
        self._report_time_left = report_time_left
        usage = Usage()
        messages: list[dict] = [{"role": "user", "content": first_message}]
        tools = [*(self.action_tools or [PYTHON_TOOL]), FINISH_TOOL]
        action_names = {tool["name"] for tool in tools} - {"finish"}
        moved_since_observation = False
        rejected_success = False
        round_seconds: list[float] = []
        for round_index in range(1, self.config.max_rounds + 1):
            if cancel.is_set():
                return DirectorResult("cancelled", "The task was stopped.", "", round_index - 1, usage, self.model.model, "cancelled", round_seconds)
            stop_reason = budget_left()
            if stop_reason:
                ended = DirectorResult(
                    "failed", f"The task ran out of its budget ({stop_reason}) before it finished.", "", round_index - 1, usage, self.model.model, f"budget: {stop_reason}", round_seconds
                )
                if stop_reason == "model calls":
                    return ended
                return await self._final_report(system, messages, tools, cancel, ended, moved_since_observation, f"the task's {stop_reason} budget is spent")
            started = time.monotonic()
            try:
                turn = await self._complete(system, messages, tools, cancel)
            except ModelError as error:
                return DirectorResult("failed", "The model behind the task director could not answer.", "", round_index - 1, usage, self.model.model, f"model: {error}", round_seconds)
            if turn is None:
                return DirectorResult("cancelled", "The task was stopped.", "", round_index - 1, usage, self.model.model, "cancelled", round_seconds)
            usage.add(turn.usage)
            self.on_event("model_round", {"round": round_index, "usage": turn.usage.to_dict(), "stop_reason": turn.stop_reason, "text": turn.text[:2000], "tool_calls": [{"name": call.name, "input": call.input} for call in turn.tool_calls]})
            if turn.refusal is not None:
                return DirectorResult("failed", "The model declined to continue this task.", "", round_index, usage, turn.model, f"refusal: {turn.refusal}", round_seconds)
            messages.append({"role": "assistant", "content": turn.content})
            if not turn.tool_calls:
                if turn.stop_reason == "max_tokens":
                    messages.append({"role": "user", "content": [{"type": "text", "text": "Your answer was cut off. Continue with one tool call."}]})
                else:
                    messages.append({"role": "user", "content": [{"type": "text", "text": "Act with one tool call: python to continue, or finish to end the task."}]})
                round_seconds.append(time.monotonic() - started)
                continue
            results: list[dict] = []
            finished: DirectorResult | None = None
            for call in turn.tool_calls:
                if finished is not None or cancel.is_set():
                    results.append({"type": "tool_result", "tool_use_id": call.id, "content": "Not run: the task ended.", "is_error": True})
                    continue
                if call.name == "finish":
                    outcome = call.input.get("outcome", "")
                    if outcome not in FINISH_OUTCOMES:
                        results.append({"type": "tool_result", "tool_use_id": call.id, "content": f"outcome must be one of {', '.join(FINISH_OUTCOMES)}.", "is_error": True})
                        continue
                    if (
                        outcome == "success"
                        and moved_since_observation
                        and self.config.require_post_motion_observation
                        and not rejected_success
                    ):
                        rejected_success = True
                        self.on_event("finish_rejected", {"round": round_index, "reason": "no observation after the last motion"})
                        results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": call.id,
                                "content": "Not accepted yet: the robot moved after your last observation. Capture a fresh observation, check the goal holds, then finish.",
                                "is_error": True,
                            }
                        )
                        continue
                    finished = DirectorResult(
                        outcome=outcome,
                        summary=str(call.input.get("summary", "")),
                        evidence=str(call.input.get("evidence", "")),
                        rounds=round_index,
                        usage=usage,
                        model=turn.model,
                        reason="finish",
                        round_seconds=round_seconds,
                    )
                    if outcome == "success" and moved_since_observation and self.config.require_post_motion_observation:
                        # A second success with no observation after the last motion: not verified.
                        finished.outcome = "uncertain"
                        finished.reason = "success claimed without an observation after the last motion"
                    results.append({"type": "tool_result", "tool_use_id": call.id, "content": "Finished."})
                    continue
                if call.name in action_names:
                    if self.translate is not None:
                        try:
                            code = self.translate(call.name, call.input)
                        except ValueError as problem:
                            results.append({"type": "tool_result", "tool_use_id": call.id, "content": f"Not run: {problem}", "is_error": True})
                            continue
                    else:
                        code = call.input.get("code", "")
                    self.on_event("cell_start", {"round": round_index, "code": code})
                    view = await run_cell(code)
                    if view.observed_after_motion:
                        moved_since_observation = False
                    elif view.moved_robot:
                        moved_since_observation = True
                    results.append({"type": "tool_result", "tool_use_id": call.id, "content": view_blocks(view, self.config), "is_error": not view.ok})
                    continue
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": f"Unknown tool {call.name}.", "is_error": True})
            left = self.config.max_rounds - round_index
            if finished is None and 0 < left <= self.config.rounds_notice_from:
                results.append({"type": "text", "text": f"{left} round{'s' if left != 1 else ''} left. Make sure your last observation shows the state you will report, then finish."})
            messages.append({"role": "user", "content": results})
            round_seconds.append(time.monotonic() - started)
            if finished is not None:
                return finished
        ended = DirectorResult("failed", "The task reached its round limit before it finished.", "", self.config.max_rounds, usage, self.model.model, "round limit", round_seconds)
        return await self._final_report(system, messages, tools, cancel, ended, moved_since_observation, "the task reached its round limit")

    async def _final_report(
        self, system: str, messages: list[dict], tools: list[dict], cancel: asyncio.Event, ended: DirectorResult, moved_since_observation: bool, why: str
    ) -> DirectorResult:
        """One more model call, after a round limit or a spent budget, in which
        the Director may only report: its `finish` keeps the outcome, summary
        and evidence, no other tool runs. A `success` that no observation after
        the last motion supports becomes `uncertain`. Without a usable `finish`
        the task ends as `ended`."""
        if cancel.is_set():
            return ended
        allowed = self.config.final_report_timeout_s
        report_time_left = getattr(self, "_report_time_left", None)
        if report_time_left is not None:
            allowed = min(allowed, report_time_left())
        if allowed < self.config.final_report_min_s:
            self.on_event("final_report", {"ok": False, "reason": f"no time or model calls left for a report ({allowed:.0f} s)"})
            return ended
        note = {"type": "text", "text": f"Stop: {why}. No more actions run. Call finish now with the outcome, summary and evidence that your observations so far support."}
        if messages and messages[-1]["role"] == "user":
            messages[-1] = {"role": "user", "content": [*messages[-1]["content"], note]}
        else:
            messages.append({"role": "user", "content": [note]})
        try:
            turn = await asyncio.wait_for(self._complete(system, messages, tools, cancel), timeout=allowed)
        except ModelError as error:
            self.on_event("final_report", {"ok": False, "reason": f"model: {error}"})
            return ended
        except asyncio.TimeoutError:
            self.on_event("final_report", {"ok": False, "reason": f"no answer within {allowed:.0f} s"})
            return ended
        if turn is None:
            return ended
        ended.usage.add(turn.usage)
        self.on_event("model_round", {"round": ended.rounds + 1, "final_report": True, "usage": turn.usage.to_dict(), "stop_reason": turn.stop_reason, "text": turn.text[:2000], "tool_calls": [{"name": call.name, "input": call.input} for call in turn.tool_calls]})
        report = next((call for call in turn.tool_calls if call.name == "finish" and call.input.get("outcome") in FINISH_OUTCOMES), None)
        if turn.refusal is not None or report is None:
            self.on_event("final_report", {"ok": False, "reason": "no finish call"})
            return ended
        outcome = report.input["outcome"]
        reason = f"{ended.reason} (final report)"
        if outcome == "success" and moved_since_observation:
            outcome = "uncertain"
            reason = f"{ended.reason} (final report: success without an observation after the last motion)"
        self.on_event("final_report", {"ok": True, "outcome": outcome, "reported": report.input["outcome"]})
        return DirectorResult(
            outcome=outcome,
            summary=str(report.input.get("summary", "")),
            evidence=str(report.input.get("evidence", "")),
            rounds=ended.rounds,
            usage=ended.usage,
            model=turn.model,
            reason=reason,
            round_seconds=ended.round_seconds,
        )

    async def _complete(self, system: str, messages: list[dict], tools: list[dict], cancel: asyncio.Event) -> ModelTurn | None:
        """One model call that a cancel interrupts (None when cancelled)."""
        request = asyncio.ensure_future(self.model.complete(system=system, messages=messages, tools=tools, max_tokens=self.config.max_tokens))
        waiter = asyncio.ensure_future(cancel.wait())
        try:
            done, _ = await asyncio.wait({request, waiter}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:  # a timeout or the task's end: no request left behind
            request.cancel()
            waiter.cancel()
            raise
        if request in done:
            waiter.cancel()
            return request.result()
        request.cancel()
        return None


def json_compact(value: Any, limit: int = 4000) -> str:
    text = json.dumps(value, default=str, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 20] + "...(truncated)"
