"""Small helper for asking Claude for a typed (Pydantic) answer."""

from typing import NamedTuple

import anthropic
import pydantic
from pydantic import BaseModel

from listing_doctor.config import model

# Models that accept server-side refusal fallbacks ("fallbacks": "default").
FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client: anthropic.AsyncAnthropic | None = None


class LLMError(RuntimeError):
    """Claude gave no usable answer (refusal, cut off, or wrong shape)."""


class Answer(NamedTuple):
    value: BaseModel
    tokens: int


def client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN
    return _client


async def ask[T: BaseModel](system: str, prompt: str, schema: type[T], effort: str = "low") -> Answer:
    """Ask Claude and get back a validated `schema` object plus the tokens used.

    Structured outputs make Claude answer in the schema's JSON shape. On models that
    support it, a declined request is retried on a fallback model inside the same call.
    """
    name = model()
    extra = {"betas": [FALLBACK_BETA], "fallbacks": "default"} if name in FALLBACK_MODELS else {}
    try:
        response = await client().beta.messages.parse(
            model=name,
            max_tokens=16000,
            output_config={"effort": effort},
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            **extra,
        )
    except pydantic.ValidationError as exc:
        # parse() validates the text itself, so a cut-off or malformed answer lands here.
        raise LLMError(f"Claude's answer did not match {schema.__name__}") from exc

    if response.stop_reason == "refusal":
        raise LLMError("Claude declined this request.")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise LLMError(f"No usable answer (stop_reason={response.stop_reason}).")
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return Answer(response.parsed_output, tokens)
