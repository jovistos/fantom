"""Pydantic structured-output validation and self-correcting retry helpers.

Separates schema/semantic validation retries from transport retries:

1. Requests provider-level structured output (``json_schema`` where supported,
   with automatic downgrade to ``json_object`` / prompt-only in
   ``OpenAICompatAgent``).
2. Extracts JSON cleanly even when wrapped in Markdown fences or prose.
3. Validates both structure and domain invariants via Pydantic v2.
4. On failure, feeds the exact parse/validation error back to the model so it
   can repair its output (and doubles ``max_tokens`` on ``finish_reason="length"``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator, model_validator

T = TypeVar("T", bound=BaseModel)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", flags=re.IGNORECASE)


def extract_json_text(raw: str) -> str:
    """Extract the first valid JSON object/array from raw LLM output.

    Handles Markdown code fences and leading/trailing prose without relying on
    a greedy regex that breaks when trailing text contains braces.
    """
    text = (raw or "").strip()
    if not text:
        return ""

    # 1. Prefer content inside a fenced ```json ... ``` block if present.
    for match in _FENCED_JSON_RE.finditer(text):
        candidate = match.group(1).strip()
        if candidate.startswith(("{", "[")):
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

    # 2. Fast path: raw string is already valid JSON.
    if text.startswith(("{", "[")):
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

    # 3. Scan for the first decodable JSON object or array using raw_decode.
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch in "{[":
            try:
                _, end = decoder.raw_decode(text, idx)
                return text[idx:end]
            except json.JSONDecodeError:
                continue

    # 4. Return the candidate substring from the first brace so json.loads raises
    #    a helpful JSONDecodeError pointing at the actual syntax mistake.
    first_brace = min((i for i in (text.find("{"), text.find("[")) if i != -1), default=-1)
    return text[first_brace:] if first_brace != -1 else text


def _enforce_strict_json_schema(node: Any) -> Any:
    """Recursively set additionalProperties=False and require all properties for strict json_schema."""
    if isinstance(node, dict):
        out = {k: _enforce_strict_json_schema(v) for k, v in node.items()}
        if out.get("type") == "object" and "properties" in out:
            out.setdefault("additionalProperties", False)
            out["required"] = list(out["properties"].keys())
        return out
    if isinstance(node, list):
        return [_enforce_strict_json_schema(item) for item in node]
    return node


def build_response_format(schema: type[BaseModel], *, strict: bool = True) -> dict[str, Any]:
    """Build an OpenAI-compatible ``response_format`` dict from a Pydantic model."""
    json_schema = schema.model_json_schema()
    if strict:
        json_schema = _enforce_strict_json_schema(json_schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": strict,
            "schema": json_schema,
        },
    }


def format_validation_error(exc: ValidationError) -> str:
    """Format a Pydantic ValidationError concisely for LLM repair feedback."""
    lines: list[str] = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "invalid value")
        lines.append(f"- {loc}: {msg}")
    return "\n".join(lines) if lines else str(exc)


@dataclass
class StructuredResult(Generic[T]):
    """Outcome of a structured LLM generation + validation loop."""

    parsed: T | None
    raw_content: str
    usage: dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.parsed is not None


def generate_structured(
    agent: Any,
    prompt: str,
    schema: type[T],
    *,
    max_retries: int = 3,
    max_tokens: int = 4096,
    base_temperature: float = 0.0,
    retry_temperature_step: float = 0.15,
    max_retry_temperature: float = 0.4,
    validation_context: dict[str, Any] | None = None,
    use_json_schema: bool = True,
) -> StructuredResult[T]:
    """Call ``agent`` and validate its JSON output into ``schema`` with self-correcting retries.

    * On ``finish_reason == "length"``, doubles ``max_tokens`` (up to 8192) and retries.
    * On ``JSONDecodeError`` or ``ValidationError``, feeds the previous invalid output
      and concise error details back to the model, nudging temperature slightly.
    * Supports both multi-turn message-capable agents (``supports_messages = True``)
      and legacy/fake string-only agents.
    """
    supports_messages = bool(getattr(agent, "supports_messages", False))
    response_format: dict[str, Any] = (
        build_response_format(schema, strict=True) if use_json_schema else {"type": "json_object"}
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    string_prompt = prompt
    current_max_tokens = max_tokens
    last_raw = ""
    validation_errors: list[str] = []

    usage_meta: dict[str, Any] = {
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "finish_reason": None,
        "reasoning_content": "",
        "latency_s": 0.0,
        "validation_attempts": 0,
        "validation_errors": validation_errors,
    }

    for attempt in range(max(1, max_retries)):
        usage_meta["validation_attempts"] = attempt + 1
        temp = (
            base_temperature
            if attempt == 0
            else min(base_temperature + retry_temperature_step * attempt, max_retry_temperature)
        )
        call_input: str | list[dict[str, str]] = list(messages) if supports_messages else string_prompt

        if hasattr(agent, "interact_detailed"):
            detail = agent.interact_detailed(
                call_input,
                temperature=temp,
                max_tokens=current_max_tokens,
                response_format=response_format,
            )
            raw = detail.get("content", "") or ""
            usage_meta["llm_calls"] += int(detail.get("attempts", 1) or 1)
            usage_meta["prompt_tokens"] += int(detail.get("prompt_tokens", 0) or 0)
            usage_meta["completion_tokens"] += int(detail.get("completion_tokens", 0) or 0)
            usage_meta["reasoning_tokens"] += int(detail.get("reasoning_tokens", 0) or 0)
            usage_meta["total_tokens"] += int(detail.get("total_tokens", 0) or 0)
            usage_meta["finish_reason"] = detail.get("finish_reason")
            usage_meta["reasoning_content"] = detail.get("reasoning_content", "")
            usage_meta["latency_s"] = round(
                usage_meta["latency_s"] + float(detail.get("latency_s", 0.0) or 0.0),
                3,
            )
        else:
            raw = agent.interact(
                call_input,
                temperature=temp,
                max_tokens=current_max_tokens,
                response_format=response_format,
            )
            usage_meta["llm_calls"] += 1

        last_raw = raw

        if usage_meta["finish_reason"] == "length" and attempt + 1 < max_retries:
            validation_errors.append(f"attempt {attempt + 1}: truncated (finish_reason=length, max_tokens={current_max_tokens})")
            current_max_tokens = min(current_max_tokens * 2, 8192)
            continue

        try:
            json_text = extract_json_text(raw)
            payload = json.loads(json_text)
            parsed = schema.model_validate(payload, context=validation_context)
            return StructuredResult(parsed=parsed, raw_content=raw, usage=usage_meta)
        except json.JSONDecodeError as exc:
            err_msg = f"Invalid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})"
        except ValidationError as exc:
            err_msg = format_validation_error(exc)

        validation_errors.append(f"attempt {attempt + 1}: {err_msg}")
        repair_instruction = (
            "Your previous response did not match the required JSON schema or constraints.\n"
            f"Errors:\n{err_msg}\n\n"
            "Fix these issues and return ONLY valid JSON matching the schema."
        )
        if supports_messages:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": repair_instruction})
        else:
            string_prompt = (
                f"{prompt}\n\n"
                f"Previous invalid response:\n{raw}\n\n"
                f"{repair_instruction}"
            )

    return StructuredResult(parsed=None, raw_content=last_raw, usage=usage_meta)


class PresenceSegment(BaseModel):
    """A contiguous turn range with a constant set of physically present characters."""

    start_turn: int = Field(ge=1)
    end_turn: int = Field(ge=1)
    present: list[str] = Field(min_length=1)

    @field_validator("present", mode="after")
    @classmethod
    def _clean_present(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value if isinstance(name, str) and name.strip()]
        if not cleaned:
            raise ValueError("present must contain at least one non-empty character name")
        return cleaned

    @model_validator(mode="after")
    def _validate_bounds(self, info: ValidationInfo) -> PresenceSegment:
        if self.end_turn < self.start_turn:
            raise ValueError(f"end_turn ({self.end_turn}) must be >= start_turn ({self.start_turn})")
        max_turn = info.context.get("max_turn") if isinstance(info.context, dict) else None
        if (
            isinstance(max_turn, int)
            and max_turn >= 1
            and (self.start_turn > max_turn or self.end_turn > max_turn)
        ):
            raise ValueError(
                f"segment [{self.start_turn}, {self.end_turn}] exceeds conversation length {max_turn}"
            )
        return self


class PresenceExtraction(BaseModel):
    """Structured output schema for conversation presence segmentation."""

    characters: list[str] = Field(min_length=1)
    segments: list[PresenceSegment] = Field(min_length=1)

    @field_validator("characters", mode="after")
    @classmethod
    def _clean_characters(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value if isinstance(name, str) and name.strip()]
        if not cleaned:
            raise ValueError("characters must contain at least one non-empty name")
        return cleaned

    @model_validator(mode="after")
    def _validate_coverage(self, info: ValidationInfo) -> PresenceExtraction:
        max_turn = info.context.get("max_turn") if isinstance(info.context, dict) else None
        if not isinstance(max_turn, int) or max_turn < 1:
            return self

        covered: set[int] = set()
        overlaps: list[int] = []
        for seg in self.segments:
            for t in range(seg.start_turn, seg.end_turn + 1):
                if t in covered:
                    overlaps.append(t)
                covered.add(t)

        missing = [t for t in range(1, max_turn + 1) if t not in covered]
        errors: list[str] = []
        if overlaps:
            errors.append(f"overlapping turns across segments: {sorted(set(overlaps))}")
        if missing:
            errors.append(f"turns missing from segments (must cover 1..{max_turn}): {missing}")
        if errors:
            raise ValueError("; ".join(errors))
        return self
