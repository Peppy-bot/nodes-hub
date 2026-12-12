"""A model behind an OpenAI-compatible API (the Chat Completions form of
OpenAI's), reached at POST {base}/chat/completions with a bearer key, the model
asked for under its own name.

The Director keeps its conversation in the Anthropic Messages shape. Each call
translates it: the system text becomes a system message; text and image blocks
become content parts (an image as a data URL); an assistant's text and
tool_use blocks become its content and tool_calls; each tool_result becomes a
"tool" message, which carries text only, so the blocks of a result from its
first image on go into one user message right after the tool messages, after
a line that names the call. Tool definitions become function tools.

The answer comes back in the same shape: text and tool_use blocks (the call's
id, its name and its parsed JSON arguments), the finish reason as a stop
reason (tool_calls: tool_use, stop: end_turn, length: max_tokens,
content_filter: refusal), and the usage from prompt_tokens and
completion_tokens (the cached part of the prompt as cache reads). A tool call
whose arguments are not a JSON object, as a cut-off answer leaves it, is left
out of the turn and listed in `extra["dropped_tool_calls"]`: the Director
then asks again for one tool call, or for the rest of a cut-off answer.

The request carries no effort and no `strict` flag on a tool: neither is taken
by every OpenAI-compatible server, and a server refuses a request with a
parameter it does not know. `max_tokens` bounds the answer.

A 408, 409, 429 or 5xx answer, a timeout or a lost connection is asked again
up to `max_retries` times, after the server's Retry-After (up to
RETRY_AFTER_LIMIT_S) or an exponential delay; then the call fails with a
ModelError. Neither the key nor the base address is in a message or a repr.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

import httpx

from .model import ModelError, ModelTurn, ToolCall, Usage

STOP_REASONS = {"tool_calls": "tool_use", "function_call": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}
RETRY_STATUSES = frozenset({408, 409, 429})
RETRY_AFTER_LIMIT_S = 30.0
# The longest part of a server's error message a ModelError carries.
DETAIL_CHARS = 300


class OpenAICompatibleModel:
    def __init__(
        self,
        base: str,
        api_key: str,
        model: str,
        *,
        timeout_s: float = 300.0,
        max_retries: int = 2,
        retry_delay_s: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.model = model
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        base = base.rstrip("/")
        self._url = base + "/chat/completions"
        self._secrets = (api_key, base)
        self._client = httpx.AsyncClient(headers={"Authorization": f"Bearer {api_key}"}, timeout=timeout_s, transport=transport)

    def __repr__(self) -> str:
        return f"OpenAICompatibleModel(model={self.model!r})"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def complete(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 16000) -> ModelTurn:
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": to_chat_messages(system, messages)}
        if tools:
            body["tools"] = [to_function_tool(tool) for tool in tools]
        started = time.monotonic()
        answer = await self._post(body)
        return to_turn(answer, self.model, time.monotonic() - started)

    async def _post(self, body: dict) -> dict:
        """The server's JSON answer to `body`, after the bounded retries."""
        for attempt in range(self.max_retries + 1):
            last = attempt == self.max_retries
            try:
                response = await self._client.post(self._url, json=body)
            except httpx.TransportError as error:
                if last:
                    raise ModelError(f"model provider unreachable: {self._scrub(f'{type(error).__name__}: {error}')}") from error
                await asyncio.sleep(self._delay(attempt, None))
                continue
            if response.status_code < 400:
                try:
                    answer = response.json()
                except ValueError as error:
                    raise ModelError(f"model provider answered {response.status_code} with a body that is not JSON") from error
                if not isinstance(answer, dict):
                    raise ModelError("model provider answered with a body that is not a JSON object")
                if "choices" not in answer and answer.get("error"):
                    # Some servers answer an upstream failure with a 200 and an error.
                    raise ModelError(f"model provider error: {self._scrub(str(answer['error']))}")
                return answer
            if not last and (response.status_code in RETRY_STATUSES or response.status_code >= 500):
                await asyncio.sleep(self._delay(attempt, response.headers.get("retry-after")))
                continue
            detail = self._scrub(_error_message(response))
            if response.status_code == 429:
                raise ModelError(f"model provider rate limit: {detail}")
            raise ModelError(f"model provider error {response.status_code}: {detail}")
        raise AssertionError("unreachable: the last attempt returns or raises")

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        try:
            seconds = float(retry_after) if retry_after is not None else -1.0
        except ValueError:
            seconds = -1.0
        if 0.0 <= seconds <= RETRY_AFTER_LIMIT_S:
            return seconds
        return self.retry_delay_s * 2**attempt

    def _scrub(self, text: str) -> str:
        for secret in self._secrets:
            if secret:
                text = text.replace(secret, "***")
        return text[:DETAIL_CHARS]


def _error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return response.text
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error if error is not None else response.text)


# --- the Director's conversation to Chat Completions --------------------------


def to_chat_messages(system: str, messages: list[dict]) -> list[dict]:
    chat: list[dict] = [{"role": "system", "content": system}]
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant":
            chat.append(_assistant_message(content))
        elif isinstance(content, str):
            chat.append({"role": "user", "content": [{"type": "text", "text": content}]})
        else:
            chat.extend(_user_messages(content))
    return chat


def _assistant_message(content: str | list[dict]) -> dict:
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    text = "\n".join(block["text"] for block in content if block.get("type") == "text")
    calls = [
        {"id": block["id"], "type": "function", "function": {"name": block["name"], "arguments": json.dumps(block.get("input") or {})}}
        for block in content
        if block.get("type") == "tool_use"
    ]
    message: dict[str, Any] = {"role": "assistant", "content": text or (None if calls else "")}
    if calls:
        message["tool_calls"] = calls
    return message


def _user_messages(blocks: list[dict]) -> list[dict]:
    """A user turn: a tool message per tool_result, then one user message
    with the parts a tool message cannot carry and the other blocks."""
    tool_messages: list[dict] = []
    parts: list[dict] = []
    for block in blocks:
        if block.get("type") != "tool_result":
            parts.append(_content_part(block))
            continue
        result = block.get("content", "")
        result_blocks = [{"type": "text", "text": result}] if isinstance(result, str) else list(result)
        first_image = next((index for index, item in enumerate(result_blocks) if item.get("type") != "text"), len(result_blocks))
        text = "\n".join(item["text"] for item in result_blocks[:first_image])
        if block.get("is_error"):
            text = f"Error: {text}"
        tool_messages.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": text})
        if first_image < len(result_blocks):
            parts.append({"type": "text", "text": f"The result of tool call {block['tool_use_id']} continues:"})
            parts.extend(_content_part(item) for item in result_blocks[first_image:])
    if parts:
        tool_messages.append({"role": "user", "content": parts})
    return tool_messages


def _content_part(block: dict) -> dict:
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": block["text"]}
    if kind == "image":
        source = block["source"]
        if source.get("type") == "base64":
            return {"type": "image_url", "image_url": {"url": f"data:{source['media_type']};base64,{source['data']}"}}
        if source.get("type") == "url":
            return {"type": "image_url", "image_url": {"url": source["url"]}}
        raise ModelError(f"an image of source type {source.get('type')!r} cannot go through the OpenAI-compatible API")
    raise ModelError(f"a {kind!r} block cannot go through the OpenAI-compatible API")


def to_function_tool(tool: dict) -> dict:
    function = {"name": tool["name"], "parameters": tool["input_schema"]}
    if tool.get("description"):
        function["description"] = tool["description"]
    return {"type": "function", "function": function}


# --- the answer to a model turn -------------------------------------------------


def to_turn(answer: dict, model: str, seconds: float) -> ModelTurn:
    choices = answer.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError("model provider answered without a choice")
    choice = choices[0]
    message = choice.get("message") or {}
    text = _text_of(message.get("content"))
    content: list[dict] = [{"type": "text", "text": text}] if text else []
    tool_calls: list[ToolCall] = []
    dropped: list[dict] = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = str(function.get("name", ""))
        call_id = str(call.get("id") or f"call_{uuid.uuid4().hex[:24]}")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except (TypeError, ValueError):
            arguments = None
        if not isinstance(arguments, dict):
            dropped.append({"id": call_id, "name": name, "error": "the arguments are not a JSON object"})
            continue
        content.append({"type": "tool_use", "id": call_id, "name": name, "input": arguments})
        tool_calls.append(ToolCall(id=call_id, name=name, input=arguments))
    finish_reason = str(choice.get("finish_reason") or "")
    stop_reason = STOP_REASONS.get(finish_reason, finish_reason)
    refusal = message.get("refusal") or None
    if refusal is not None or stop_reason == "refusal":
        stop_reason = "refusal"
        refusal = str(refusal or f"the provider filtered the answer ({finish_reason})")
    usage = answer.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return ModelTurn(
        content=content,
        text=text.strip(),
        tool_calls=tool_calls,
        stop_reason=stop_reason,
        usage=Usage(
            calls=1,
            input_tokens=prompt_tokens - cached,
            output_tokens=int(usage.get("completion_tokens") or 0),
            cache_read_input_tokens=cached,
            seconds=seconds,
        ),
        model=str(answer.get("model") or model),
        refusal=refusal,
        extra={"dropped_tool_calls": dropped} if dropped else {},
    )


def _text_of(content: Any) -> str:
    """The text of an answer's content: a string, or a list of text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text")
    return ""
