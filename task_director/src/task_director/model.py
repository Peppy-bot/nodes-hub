"""The Director's model provider.

The Director speaks to one model through `ModelClient`. A client turns the
Director's conversation (system text, messages in the Anthropic Messages shape,
tool definitions) into one model turn and reports what it cost.

`resolve_provider` reads the node's own environment, and nothing else, once:
with ANTHROPIC_API_KEY set, every model runs on the Anthropic Messages API
(`AnthropicModel`), the API that the default model names belong to; else,
with OPENAI_COMPATIBLE_API_BASE and OPENAI_COMPATIBLE_API_KEY set, every model
runs through that OpenAI-compatible API under its own name
(`openai_compatible.OpenAICompatibleModel`); else there is no provider. One of
the two OpenAI-compatible variables alone is an error that names both, with
or without an Anthropic key, so a half-set pair never goes unnoticed. The
`Provider` holds the key: no key or base address is logged, in a message or in
a repr.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol
from urllib.parse import urlsplit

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

    async def aclose(self) -> None:
        """Close the client's connections; a task closes its clients when it ends."""
        ...


class AnthropicModel:
    """Claude through the Anthropic Messages API, with the key `api_key`.

    The system text is cached; the conversation is append-only, so each round
    reads the previous rounds from the cache.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-opus-5-5",
        *,
        effort: str = "high",
        timeout_s: float = 300.0,
        fallback: bool = True,
    ):
        import anthropic

        self.model = model
        self.effort = effort
        self.fallback = fallback
        self._anthropic = anthropic
        self._client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout_s, max_retries=2)

    async def aclose(self) -> None:
        await self._client.close()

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


ANTHROPIC = "anthropic"
OPENAI_COMPATIBLE = "openai_compatible"
ANTHROPIC_KEY_VARIABLE = "ANTHROPIC_API_KEY"
API_BASE_VARIABLE = "OPENAI_COMPATIBLE_API_BASE"
API_KEY_VARIABLE = "OPENAI_COMPATIBLE_API_KEY"
NO_PROVIDER = f"no model provider: set {ANTHROPIC_KEY_VARIABLE}, or {API_BASE_VARIABLE} and {API_KEY_VARIABLE}"


@dataclass(frozen=True)
class Provider:
    """Where every model of the node runs: `name` is "anthropic" or
    "openai_compatible", `base` the OpenAI-compatible API's base address
    (empty for Anthropic). Neither the key nor the base, which can carry a
    user and a password, is in the repr."""

    name: str
    key: str = field(repr=False)
    base: str = field(default="", repr=False)

    def make(self, model: str, effort: str) -> ModelClient:
        """A client of `model`. `effort` applies to Anthropic; the
        OpenAI-compatible API gets no effort (see OpenAICompatibleModel)."""
        if self.name == ANTHROPIC:
            return AnthropicModel(self.key, model, effort=effort)
        # Imported here: openai_compatible imports this module's types.
        from .openai_compatible import OpenAICompatibleModel

        return OpenAICompatibleModel(self.base, self.key, model)


def resolve_provider(environ: Mapping[str, str]) -> Provider | None:
    """The provider `environ` names, or None when it names none. A value of
    spaces counts as not set. A ModelError names what is wrong: one of the
    OpenAI-compatible variables alone, or a base that is not an http:// or
    https:// address with a host."""
    base = environ.get(API_BASE_VARIABLE, "").strip()
    key = environ.get(API_KEY_VARIABLE, "").strip()
    if (base or key) and not (base and key):
        raise ModelError(f"{API_BASE_VARIABLE} and {API_KEY_VARIABLE} go together: set both, or neither")
    if base and not _is_http_address(base):
        raise ModelError(f"{API_BASE_VARIABLE} must be an http:// or https:// address with a host, such as http://localhost:11434/v1")
    anthropic_key = environ.get(ANTHROPIC_KEY_VARIABLE, "").strip()
    if anthropic_key:
        return Provider(ANTHROPIC, anthropic_key)
    if base:
        return Provider(OPENAI_COMPATIBLE, key, base)
    return None


def _is_http_address(base: str) -> bool:
    try:
        parts = urlsplit(base)
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        # urlsplit refuses a malformed address, such as an IPv6 host with no closing bracket.
        return False
