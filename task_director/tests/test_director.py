"""The Director loop against a scripted model: no provider, no robot."""

import asyncio

import numpy as np

from task_director.director import CellView, Director, DirectorConfig
from task_director.model import ModelError, ModelTurn, ToolCall, Usage


class ScriptedModel:
    """Answers each round with the next scripted list of tool calls."""

    model = "scripted"

    def __init__(self, rounds, refusal_at=None):
        self.rounds = list(rounds)
        self.refusal_at = refusal_at
        self.seen = []

    async def complete(self, *, system, messages, tools, max_tokens):
        self.seen.append(messages[-1])
        index = len(self.seen)
        if self.refusal_at == index:
            return ModelTurn(content=[], text="", tool_calls=[], stop_reason="refusal", usage=Usage(calls=1), model="scripted", refusal="declined")
        calls = self.rounds.pop(0)
        content = [{"type": "tool_use", "id": f"t{index}_{n}", "name": name, "input": args} for n, (name, args) in enumerate(calls)]
        return ModelTurn(
            content=content,
            text="",
            tool_calls=[ToolCall(id=f"t{index}_{n}", name=name, input=args) for n, (name, args) in enumerate(calls)],
            stop_reason="tool_use",
            usage=Usage(calls=1, input_tokens=10, output_tokens=5),
            model="scripted",
        )


def finish(outcome="success"):
    return ("finish", {"outcome": outcome, "summary": "done", "evidence": "measured"})


def cell(code):
    return ("python", {"code": code})


async def run(model, views, *, budget=lambda: None, cancel=None, config=None):
    queue = list(views)

    async def run_cell(code):
        return queue.pop(0)

    director = Director(model, config or DirectorConfig(max_rounds=6))
    return await director.run(
        system="system",
        first_message=[{"type": "text", "text": "task"}],
        run_cell=run_cell,
        cancel=cancel or asyncio.Event(),
        budget_left=budget,
    )


async def test_success_after_observation_is_accepted():
    model = ScriptedModel([[cell("move")], [cell("look")], [finish()]])
    views = [CellView("moved", moved_robot=True), CellView("looked", observed_after_motion=True)]
    result = await run(model, views)
    assert result.outcome == "success"
    assert result.rounds == 3
    assert result.reason == "finish"
    assert result.usage.calls == 3


async def test_success_right_after_motion_is_rejected_once():
    model = ScriptedModel([[cell("move")], [finish()], [cell("look")], [finish()]])
    views = [CellView("moved", moved_robot=True), CellView("looked", observed_after_motion=True)]
    result = await run(model, views)
    assert result.outcome == "success"
    rejection = model.seen[2]["content"][0]
    assert rejection["is_error"] is True
    assert "fresh observation" in rejection["content"]


async def test_second_unverified_success_is_recorded_as_uncertain():
    model = ScriptedModel([[cell("move")], [finish()], [finish()]])
    result = await run(model, [CellView("moved", moved_robot=True)])
    assert result.outcome == "uncertain"
    assert result.reason == "success claimed without an observation after the last motion"


async def test_infeasible_needs_no_observation():
    model = ScriptedModel([[cell("move")], [finish("infeasible")]])
    result = await run(model, [CellView("moved", moved_robot=True)])
    assert result.outcome == "infeasible"


async def test_cell_images_reach_the_model_as_image_blocks():
    model = ScriptedModel([[cell("show")], [finish("uncertain")]])
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    await run(model, [CellView("shown", images=[(image, "chest")], observed_after_motion=True)])
    blocks = model.seen[1]["content"][0]["content"]
    kinds = [block["type"] for block in blocks]
    assert kinds == ["text", "text", "image"]
    assert blocks[2]["source"]["media_type"] == "image/jpeg"


async def test_spent_budget_stops_the_loop():
    model = ScriptedModel([[cell("a")], [cell("b")]])
    calls = {"n": 0}

    def budget():
        calls["n"] += 1
        return "robot actions" if calls["n"] > 1 else None

    result = await run(model, [CellView("a")], budget=budget)
    assert result.outcome == "failed"
    assert result.reason == "budget: robot actions"


async def test_cancel_before_a_round_ends_the_task_cancelled():
    cancel = asyncio.Event()
    cancel.set()
    result = await run(ScriptedModel([]), [], cancel=cancel)
    assert result.outcome == "cancelled"


async def test_refusal_ends_the_task_failed():
    result = await run(ScriptedModel([], refusal_at=1), [])
    assert result.outcome == "failed"
    assert result.reason.startswith("refusal")


async def test_round_limit():
    # The final report turn answers with another cell, which does not run.
    model = ScriptedModel([[cell("a")]] * 4)
    result = await run(model, [CellView("a")] * 3, config=DirectorConfig(max_rounds=3))
    assert result.outcome == "failed"
    assert result.reason == "round limit"
    assert result.rounds == 3
    assert result.usage.calls == 4


def texts(message):
    return [block["text"] for block in message["content"] if block.get("type") == "text"]


async def test_the_last_rounds_say_how_many_are_left():
    model = ScriptedModel([[cell("a")]] * 4 + [[finish("failed")]])
    await run(model, [CellView("a")] * 4, config=DirectorConfig(max_rounds=4, rounds_notice_from=2))
    # seen[i] is the last message before call i+1: the results of round i.
    assert texts(model.seen[1]) == []
    assert texts(model.seen[2]) == ["2 rounds left. Make sure your last observation shows the state you will report, then finish."]
    assert texts(model.seen[3])[0].startswith("1 round left.")
    assert texts(model.seen[4])[-1].startswith("Stop: the task reached its round limit.")


async def test_round_limit_final_report_keeps_an_observed_outcome():
    model = ScriptedModel([[cell("move")], [cell("look")], [finish("partial")]])
    views = [CellView("moved", moved_robot=True), CellView("looked", observed_after_motion=True)]
    result = await run(model, views, config=DirectorConfig(max_rounds=2))
    assert result.outcome == "partial"
    assert result.reason == "round limit (final report)"
    assert (result.summary, result.evidence) == ("done", "measured")
    assert result.rounds == 2 and result.usage.calls == 3


async def test_round_limit_final_report_success_needs_an_observation_after_motion():
    model = ScriptedModel([[cell("look")], [cell("move")], [finish("success")]])
    views = [CellView("looked", observed_after_motion=True), CellView("moved", moved_robot=True)]
    result = await run(model, views, config=DirectorConfig(max_rounds=2))
    assert result.outcome == "uncertain"
    assert result.reason == "round limit (final report: success without an observation after the last motion)"


async def test_round_limit_final_report_runs_no_action():
    ran = []
    model = ScriptedModel([[cell("a")], [cell("b"), finish("failed")]])

    async def run_cell(code):
        ran.append(code)
        return CellView(code)

    director = Director(model, DirectorConfig(max_rounds=1))
    result = await director.run(system="s", first_message=[{"type": "text", "text": "t"}], run_cell=run_cell, cancel=asyncio.Event(), budget_left=lambda: None)
    assert ran == ["a"]
    assert result.outcome == "failed" and result.reason == "round limit (final report)"


async def test_a_spent_budget_gets_a_final_report_but_not_a_spent_model_call_budget():
    spent = {"value": None}

    def budget():
        return spent["value"]

    async def go(reason):
        spent["value"] = None
        model = ScriptedModel([[cell("a")], [finish("partial")]])
        queue = [CellView("a", observed_after_motion=True)]

        async def run_cell(code):
            spent["value"] = reason
            return queue.pop(0)

        director = Director(model, DirectorConfig(max_rounds=6))
        result = await director.run(system="s", first_message=[{"type": "text", "text": "t"}], run_cell=run_cell, cancel=asyncio.Event(), budget_left=budget)
        return result, model

    result, model = await go("wall time")
    assert result.outcome == "partial" and result.reason == "budget: wall time (final report)"
    assert texts(model.seen[-1])[-1].startswith("Stop: the task's wall time budget is spent.")
    result, model = await go("model calls")
    assert result.outcome == "failed" and result.reason == "budget: model calls"
    assert len(model.seen) == 1


async def run_with_report_time(model, views, seconds, config):
    queue = list(views)

    async def run_cell(code):
        return queue.pop(0)

    director = Director(model, config)
    return await director.run(
        system="s", first_message=[{"type": "text", "text": "t"}], run_cell=run_cell, cancel=asyncio.Event(), budget_left=lambda: None, report_time_left=lambda: seconds
    )


async def test_no_final_report_without_time_or_model_calls_left():
    model = ScriptedModel([[cell("a")], [finish("partial")]])
    result = await run_with_report_time(model, [CellView("a")], 0.0, DirectorConfig(max_rounds=1))
    assert result.outcome == "failed" and result.reason == "round limit"
    assert len(model.seen) == 1


class SlowModel(ScriptedModel):
    async def complete(self, *, system, messages, tools, max_tokens):
        if len(self.seen) >= 1:
            self.seen.append(messages[-1])
            await asyncio.sleep(10)
        return await super().complete(system=system, messages=messages, tools=tools, max_tokens=max_tokens)


async def test_a_final_report_that_takes_too_long_is_given_up():
    model = SlowModel([[cell("a")], [finish("partial")]])
    config = DirectorConfig(max_rounds=1, final_report_min_s=0.0)
    result = await run_with_report_time(model, [CellView("a")], 0.05, config)
    assert result.outcome == "failed" and result.reason == "round limit"


class FailingModel(ScriptedModel):
    """A model whose provider refuses every call."""

    async def complete(self, *, system, messages, tools, max_tokens):
        raise ModelError("no such model")


async def test_a_model_error_fails_the_task_and_names_the_task_director():
    result = await run(FailingModel([]), [])
    assert result.outcome == "failed" and result.reason.startswith("model: ")
    assert result.summary == "The model behind the task director could not answer."
