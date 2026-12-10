"""The Director's model provider.

The Director speaks to one model through `ModelClient`. A provider turns the
Director's conversation (system text, messages in the Anthropic Messages shape,
tool definitions) into one model turn and reports what it cost. Only the
Anthropic provider exists; another provider implements the same `complete`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

# USD per million tokens, for the cost estimate of a run record. Cache writes
# cost 1.25 times the input rate and cache reads the rate below.
PRICES_PER_MTOK = {
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01},
}
CACHE_WRITE_FACTOR = 1.25


@dataclass
class Usage:
    """Token counts of one or more model calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    seconds: float = 0.0

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_input_tokens += other.cache_read_input_tokens
        self.cache_creation_input_tokens += other.cache_creation_input_tokens
        self.seconds += other.seconds

    def cost_usd(self, model: str) -> float | None:
        """The list-price estimate of these tokens, or None for a model without a price here."""
        price = PRICES_PER_MTOK.get(model)
        if price is None:
            return None
        return (
            self.input_tokens * price["input"]
            + self.cache_creation_input_tokens * price["input"] * CACHE_WRITE_FACTOR
            + self.cache_read_input_tokens * price["cache_read"]
            + self.output_tokens * price["output"]
        ) / 1_000_000

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "seconds": round(self.seconds, 3),
        }


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ModelTurn:
    """One answer of the model: its content blocks as the conversation keeps them,
    the visible text, the tool calls, why it stopped and what it cost."""

    content: list[Any]
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    model: str
    refusal: str | None = None
    extra: dict = field(default_factory=dict)


class ModelError(Exception):
    """The provider could not produce a turn (after its own retries)."""


class ModelClient(Protocol):
    model: str

    async def complete(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int) -> ModelTurn: ...


class AnthropicModel:
    """Claude through the Anthropic Messages API.

    The key is read from `api_key_env` in the trusted process only. The system
    text is cached; the conversation is append-only, so each round reads the
    previous rounds from the cache.
    """

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        effort: str = "high",
        api_key_env: str = "STUDIO_CHAT_ANTHROPIC_API_KEY",
        timeout_s: float = 300.0,
        fallback: bool = True,
    ):
        import anthropic

        api_key = os.environ.get(api_key_env) or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ModelError(f"no model API key: set {api_key_env} or ANTHROPIC_API_KEY in the Brain's environment")
        self.model = model
        self.effort = effort
        self.fallback = fallback
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=2)

    async def complete(self, *, system: str, messages: list[dict], tools: list[dict], max_tokens: int = 16000) -> ModelTurn:
        anthropic = self._anthropic
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "tools": tools,
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if self.fallback:
            kwargs["betas"] = ["server-side-fallback-2026-07-01"]
            kwargs["fallbacks"] = "default"
        started = time.monotonic()
        try:
            response = await self._client.beta.messages.create(**kwargs)
        except anthropic.APIConnectionError as error:
            raise ModelError(f"model provider unreachable: {error}") from error
        except anthropic.RateLimitError as error:
            raise ModelError(f"model provider rate limit: {error.message}") from error
        except anthropic.APIStatusError as error:
            raise ModelError(f"model provider error {error.status_code}: {error.message}") from error
        elapsed = time.monotonic() - started
        usage = response.usage
        turn_usage = Usage(
            calls=1,
            input_tokens=usage.input_tokens or 0,
            output_tokens=usage.output_tokens or 0,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            seconds=elapsed,
        )
        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input or {})))
        refusal = None
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            refusal = getattr(details, "explanation", None) or "the model declined the request"
        return ModelTurn(
            content=[block.model_dump(exclude_none=True) for block in response.content],
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "",
            usage=turn_usage,
            model=response.model,
            refusal=refusal,
        )


def make_model(provider: str, model: str, effort: str) -> ModelClient:
    """The configured provider. Only `anthropic` is implemented."""
    if provider == "anthropic":
        return AnthropicModel(model=model, effort=effort)
    raise ModelError(f"unknown model provider {provider!r}; available: anthropic")
