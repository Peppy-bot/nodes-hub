"""The model providers: which one the environment names, and the
OpenAI-compatible client against a scripted server (httpx.MockTransport)."""

import asyncio
import json

import httpx
import numpy as np
import pytest

from task_director.director import CellView, Director, DirectorConfig, image_block
from task_director.model import AnthropicModel, ModelError, Provider, resolve_provider
from task_director.openai_compatible import OpenAICompatibleModel

KEY = "sk-test-0123456789abcdef"
BASE = "http://127.0.0.1:9/v1"
# A base address can carry a user and a password.
SECRET_BASE = "https://user:pass@models.internal/v1"
JPEG = image_block(np.zeros((4, 4, 3), dtype=np.uint8), 64)


# --- resolve_provider -----------------------------------------------------------


def test_both_openai_compatible_variables_name_that_api():
    provider = resolve_provider({"OPENAI_COMPATIBLE_API_BASE": f" {BASE} ", "OPENAI_COMPATIBLE_API_KEY": KEY})
    assert (provider.name, provider.base, provider.key) == ("openai_compatible", BASE, KEY)


def test_an_anthropic_key_wins_over_the_openai_compatible_pair():
    # A launch can hold the pair for the router brain's models and an
    # Anthropic key for this node, whose default model names are Anthropic's.
    provider = resolve_provider({"OPENAI_COMPATIBLE_API_BASE": BASE, "OPENAI_COMPATIBLE_API_KEY": KEY, "ANTHROPIC_API_KEY": "other"})
    assert (provider.name, provider.key) == ("anthropic", "other")


@pytest.mark.parametrize("environ", [{"OPENAI_COMPATIBLE_API_BASE": BASE}, {"OPENAI_COMPATIBLE_API_KEY": KEY, "ANTHROPIC_API_KEY": KEY}])
def test_one_openai_compatible_variable_alone_is_an_error_naming_both(environ):
    with pytest.raises(ModelError) as raised:
        resolve_provider({key: value.replace(BASE, SECRET_BASE) for key, value in environ.items()})
    message = str(raised.value)
    assert "OPENAI_COMPATIBLE_API_BASE" in message and "OPENAI_COMPATIBLE_API_KEY" in message
    assert KEY not in message and "user:pass" not in message


@pytest.mark.parametrize("base", ["127.0.0.1:8912/v1", "ftp://host/v1", "http://", "http://[::1/v1"])
def test_a_base_that_is_not_an_http_address_is_an_error(base):
    with pytest.raises(ModelError, match="OPENAI_COMPATIBLE_API_BASE must be an http"):
        resolve_provider({"OPENAI_COMPATIBLE_API_BASE": base, "OPENAI_COMPATIBLE_API_KEY": KEY})


def test_an_anthropic_key_alone_names_anthropic():
    provider = resolve_provider({"ANTHROPIC_API_KEY": KEY, "OPENAI_COMPATIBLE_API_BASE": "  "})
    assert (provider.name, provider.key) == ("anthropic", KEY)


def test_no_variable_names_no_provider():
    assert resolve_provider({}) is None
    assert resolve_provider({"ANTHROPIC_API_KEY": " ", "STUDIO_CHAT_ANTHROPIC_API_KEY": KEY}) is None


def test_no_key_or_base_in_a_repr():
    for provider in (Provider("openai_compatible", KEY, SECRET_BASE), Provider("anthropic", KEY)):
        assert KEY not in repr(provider) and "user:pass" not in repr(provider) and KEY not in str(provider)
        client = provider.make("some-model", "high")
        assert KEY not in repr(client) and "user:pass" not in repr(client)


def test_a_provider_makes_its_clients():
    anthropic = Provider("anthropic", KEY).make("claude-sonnet-5-5", "low")
    assert isinstance(anthropic, AnthropicModel) and (anthropic.model, anthropic.effort) == ("claude-sonnet-5-5", "low")
    compatible = Provider("openai_compatible", KEY, BASE).make("local-vlm", "low")
    assert isinstance(compatible, OpenAICompatibleModel) and compatible.model == "local-vlm"


# --- the OpenAI-compatible client --------------------------------------------------


class Server:
    """Answers each request with the next scripted answer: a dict (200 JSON),
    an (status, body, headers) tuple, or an exception to raise."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, tuple):
            status, body, headers = answer
            return httpx.Response(status, json=body, headers=headers)
        return httpx.Response(200, json=answer)

    def body(self, index=-1):
        return json.loads(self.requests[index].content)


def client(server, **kwargs):
    return OpenAICompatibleModel(BASE + "/", KEY, "local-model", retry_delay_s=0.0, transport=httpx.MockTransport(server), **kwargs)


def answer(content=None, tool_calls=None, finish_reason="stop", **message):
    return {
        "model": "local-model-0425",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "tool_calls": tool_calls, **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 100}},
    }


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


TOOL = {"name": "python", "description": "Run a cell.", "input_schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}, "strict": True}


async def test_aclose_closes_the_connections():
    model = client(Server([]))
    await model.aclose()
    assert model._client.is_closed


async def test_the_conversation_becomes_chat_messages():
    server = Server([answer("ok")])
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Put the cube in the bowl."}, JPEG]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "Looking."}, {"type": "tool_use", "id": "t1", "name": "python", "input": {"code": "look()"}}, {"type": "tool_use", "id": "t2", "name": "python", "input": {"code": "bad"}}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "stdout"}, {"type": "text", "text": "Image: chest"}, JPEG], "is_error": False},
                {"type": "tool_result", "tool_use_id": "t2", "content": "Not run: the task ended.", "is_error": True},
                {"type": "text", "text": "2 rounds left."},
            ],
        },
        {"role": "assistant", "content": []},
        {"role": "user", "content": "Go on."},
    ]
    await client(server).complete(system="You direct a robot.", messages=messages, tools=[TOOL], max_tokens=500)

    request = server.requests[0]
    assert str(request.url) == BASE + "/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = server.body()
    data_url = "data:image/jpeg;base64," + JPEG["source"]["data"]
    image = {"type": "image_url", "image_url": {"url": data_url}}
    assert body["model"] == "local-model" and body["max_tokens"] == 500
    assert "reasoning_effort" not in body
    assert body["tools"] == [{"type": "function", "function": {"name": "python", "parameters": TOOL["input_schema"], "description": "Run a cell."}}]
    assert body["messages"] == [
        {"role": "system", "content": "You direct a robot."},
        {"role": "user", "content": [{"type": "text", "text": "Put the cube in the bowl."}, image]},
        {
            "role": "assistant",
            "content": "Looking.",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "python", "arguments": '{"code": "look()"}'}},
                {"id": "t2", "type": "function", "function": {"name": "python", "arguments": '{"code": "bad"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "stdout\nImage: chest"},
        {"role": "tool", "tool_call_id": "t2", "content": "Error: Not run: the task ended."},
        {"role": "user", "content": [{"type": "text", "text": "The result of tool call t1 continues:"}, image, {"type": "text", "text": "2 rounds left."}]},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": "Go on."}]},
    ]


async def test_a_call_without_tools_sends_none():
    server = Server([answer("A red cube.")])
    turn = await client(server).complete(system="Look.", messages=[{"role": "user", "content": [JPEG, {"type": "text", "text": "What is it?"}]}], tools=[], max_tokens=2000)
    assert "tools" not in server.body()
    assert (turn.text, turn.tool_calls, turn.stop_reason) == ("A red cube.", [], "end_turn")


async def test_a_block_the_api_cannot_carry_is_a_model_error():
    server = Server([])
    with pytest.raises(ModelError, match="'document' block"):
        await client(server).complete(system="s", messages=[{"role": "user", "content": [{"type": "document", "source": {}}]}], tools=[], max_tokens=10)
    assert server.requests == []


async def test_tool_calls_come_back_as_tool_use_blocks():
    server = Server([answer("I look first.", [call("c1", "python", '{"code": "look()"}')], "tool_calls")])
    turn = await client(server).complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[TOOL], max_tokens=10)
    assert turn.content == [{"type": "text", "text": "I look first."}, {"type": "tool_use", "id": "c1", "name": "python", "input": {"code": "look()"}}]
    assert [(c.id, c.name, c.input) for c in turn.tool_calls] == [("c1", "python", {"code": "look()"})]
    assert turn.stop_reason == "tool_use" and turn.refusal is None and turn.model == "local-model-0425"
    usage = turn.usage.to_dict()
    assert (usage["calls"], usage["input_tokens"], usage["cache_read_input_tokens"], usage["output_tokens"]) == (1, 20, 100, 30)
    assert turn.usage.cost_usd(turn.model) is None


@pytest.mark.parametrize(("finish_reason", "stop_reason"), [("stop", "end_turn"), ("length", "max_tokens"), ("tool_calls", "tool_use"), ("other", "other")])
async def test_finish_reasons_map_to_stop_reasons(finish_reason, stop_reason):
    turn = await client(Server([answer("x", finish_reason=finish_reason)])).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert turn.stop_reason == stop_reason and turn.refusal is None


async def test_a_filtered_or_refused_answer_is_a_refusal():
    filtered = await client(Server([answer(None, finish_reason="content_filter")])).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert (filtered.stop_reason, filtered.refusal) == ("refusal", "the provider filtered the answer (content_filter)")
    refused = await client(Server([answer(None, refusal="I cannot help with that.")])).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert (refused.stop_reason, refused.refusal) == ("refusal", "I cannot help with that.")


async def test_a_tool_call_whose_arguments_are_not_a_json_object_is_left_out():
    calls = [call("c1", "python", '{"code": "pri'), call("c2", "finish", "[1]"), call("c3", "python", "")]
    turn = await client(Server([answer(None, calls, "length")])).complete(system="s", messages=[], tools=[TOOL], max_tokens=10)
    assert turn.stop_reason == "max_tokens"
    assert [(c.id, c.input) for c in turn.tool_calls] == [("c3", {})]
    assert [d["id"] for d in turn.extra["dropped_tool_calls"]] == ["c1", "c2"]


async def test_a_429_and_a_5xx_are_asked_again():
    server = Server([(429, {"error": {"message": "slow down"}}, {"retry-after": "0"}), (503, {"error": "busy"}, {}), answer("fine")])
    turn = await client(server).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert turn.text == "fine" and len(server.requests) == 3


async def test_a_lasting_rate_limit_fails_after_the_retries():
    server = Server([(429, {"error": {"message": "slow down"}}, {})] * 3)
    with pytest.raises(ModelError, match="^model provider rate limit: slow down$"):
        await client(server).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert len(server.requests) == 3


async def test_a_client_error_fails_at_once_without_the_key():
    server = Server([(400, {"error": {"message": f"bad request with Bearer {KEY} from {BASE}"}}, {})])
    with pytest.raises(ModelError) as raised:
        await client(server).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert str(raised.value) == "model provider error 400: bad request with Bearer *** from ***"
    assert len(server.requests) == 1


async def test_an_unreachable_server_fails_after_the_retries_without_the_key():
    server = Server([httpx.ConnectError(f"refused by {BASE} for {KEY}")] * 3)
    with pytest.raises(ModelError) as raised:
        await client(server).complete(system="s", messages=[], tools=[], max_tokens=10)
    assert str(raised.value) == "model provider unreachable: ConnectError: refused by *** for ***"
    assert len(server.requests) == 3


@pytest.mark.parametrize(
    ("body", "message"),
    [({"error": {"message": "upstream failed"}}, "model provider error: {'message': 'upstream failed'}"), ({"choices": []}, "model provider answered without a choice"), ([1], "not a JSON object")],
)
async def test_an_answer_without_a_choice_is_a_model_error(body, message):
    server = Server([(200, body, {})])
    with pytest.raises(ModelError, match=message.replace("[", r"\[").replace("{", r"\{")):
        await client(server).complete(system="s", messages=[], tools=[], max_tokens=10)


async def test_the_director_runs_a_task_through_the_api():
    """A cell with an image, then finish: the second request carries the
    cell's result as a tool message and its image in a user message."""
    server = Server(
        [
            answer(None, [call("c1", "python", '{"code": "show(look())"}')], "tool_calls"),
            answer("Done.", [call("c2", "finish", '{"outcome": "success", "summary": "Seen.", "evidence": "the picture"}')], "tool_calls"),
        ]
    )
    views = [CellView("looked", images=[(np.zeros((8, 8, 3), dtype=np.uint8), "chest")], observed_after_motion=True)]
    ran = []

    async def run_cell(code):
        ran.append(code)
        return views.pop(0)

    director = Director(client(server), DirectorConfig(max_rounds=4))
    result = await director.run(system="s", first_message=[{"type": "text", "text": "Look."}], run_cell=run_cell, cancel=asyncio.Event(), budget_left=lambda: None)
    assert (result.outcome, result.summary, result.rounds, result.model) == ("success", "Seen.", 2, "local-model-0425")
    assert ran == ["show(look())"]
    second = server.body(1)["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "user"]
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": "looked\nImage: chest"}
    assert [part["type"] for part in second[4]["content"]] == ["text", "image_url", "text"]  # the image, then "3 rounds left."
    assert result.usage.calls == 2
