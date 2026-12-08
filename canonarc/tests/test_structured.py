"""Unit tests for Pydantic structured-output validation and self-correcting retries."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from fantom_canonarc.ingestion import _extract_presence_segments_with_status
from fantom_canonarc.model_openai_compat import OpenAICompatAgent
from fantom_canonarc.structured import (
    PresenceExtraction,
    build_response_format,
    extract_json_text,
    generate_structured,
)


def test_extract_json_text_handles_fences_and_trailing_braces():
    raw = 'Here is the result:\n```json\n{"a": 1, "b": [2, 3]}\n```\nNote: {not json}'
    assert json.loads(extract_json_text(raw)) == {"a": 1, "b": [2, 3]}

    raw_prose = 'Sure! {"x": "ok"} and some trailing {braces}'
    assert json.loads(extract_json_text(raw_prose)) == {"x": "ok"}


def test_build_response_format_enforces_strict_schema():
    fmt = build_response_format(PresenceExtraction, strict=True)
    assert fmt["type"] == "json_schema"
    js = fmt["json_schema"]
    assert js["name"] == "PresenceExtraction"
    assert js["strict"] is True
    assert js["schema"]["additionalProperties"] is False
    seg_def = js["schema"]["$defs"]["PresenceSegment"]
    assert seg_def["additionalProperties"] is False
    assert set(seg_def["required"]) == {"start_turn", "end_turn", "present"}


def test_presence_extraction_domain_validation():
    valid = PresenceExtraction.model_validate(
        {
            "characters": ["Alice", "Bob"],
            "segments": [
                {"start_turn": 1, "end_turn": 2, "present": ["Alice", "Bob"]},
                {"start_turn": 3, "end_turn": 4, "present": ["Alice"]},
            ],
        },
        context={"max_turn": 4},
    )
    assert len(valid.segments) == 2

    # Missing turn 3
    with pytest.raises(ValidationError, match="missing"):
        PresenceExtraction.model_validate(
            {
                "characters": ["Alice", "Bob"],
                "segments": [
                    {"start_turn": 1, "end_turn": 2, "present": ["Alice", "Bob"]},
                    {"start_turn": 4, "end_turn": 4, "present": ["Alice"]},
                ],
            },
            context={"max_turn": 4},
        )

    # Overlapping turn 2
    with pytest.raises(ValidationError, match="overlapping"):
        PresenceExtraction.model_validate(
            {
                "characters": ["Alice", "Bob"],
                "segments": [
                    {"start_turn": 1, "end_turn": 2, "present": ["Alice", "Bob"]},
                    {"start_turn": 2, "end_turn": 4, "present": ["Alice"]},
                ],
            },
            context={"max_turn": 4},
        )

    # Reversed bounds
    with pytest.raises(ValidationError, match="end_turn"):
        PresenceExtraction.model_validate(
            {
                "characters": ["Alice"],
                "segments": [{"start_turn": 3, "end_turn": 1, "present": ["Alice"]}],
            },
            context={"max_turn": 4},
        )


class _ScriptedAgent:
    def __init__(self, responses: list[dict], *, supports_messages: bool = True) -> None:
        self.supports_messages = supports_messages
        self.responses = list(responses)
        self.calls: list[dict] = []

    def interact_detailed(self, prompt, temperature=None, max_tokens=None, response_format=None):
        self.calls.append(
            {
                "prompt": prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": response_format,
            }
        )
        resp = self.responses.pop(0)
        return {
            "content": resp.get("content", ""),
            "reasoning_content": "",
            "finish_reason": resp.get("finish_reason", "stop"),
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "reasoning_tokens": 0,
            "total_tokens": 70,
            "attempts": 1,
            "latency_s": 0.05,
        }


def test_generate_structured_repairs_via_error_feedback():
    good_json = json.dumps(
        {
            "characters": ["Alice", "Bob"],
            "segments": [{"start_turn": 1, "end_turn": 3, "present": ["Alice", "Bob"]}],
        }
    )
    bad_coverage = json.dumps(
        {
            "characters": ["Alice", "Bob"],
            "segments": [{"start_turn": 1, "end_turn": 2, "present": ["Alice", "Bob"]}],
        }
    )
    agent = _ScriptedAgent(
        [
            {"content": "{broken json"},
            {"content": bad_coverage},
            {"content": good_json},
        ],
        supports_messages=True,
    )

    result = generate_structured(
        agent,
        "Extract presence",
        PresenceExtraction,
        max_retries=3,
        validation_context={"max_turn": 3},
    )

    assert result.ok
    assert result.parsed is not None
    assert result.parsed.characters == ["Alice", "Bob"]
    assert result.usage["validation_attempts"] == 3
    assert result.usage["llm_calls"] == 3
    assert result.usage["total_tokens"] == 210
    assert len(result.usage["validation_errors"]) == 2

    # Multi-turn repair messages were passed on retries and temperature nudged up
    assert len(agent.calls[0]["prompt"]) == 1
    assert len(agent.calls[1]["prompt"]) == 3
    assert "Invalid JSON" in agent.calls[1]["prompt"][-1]["content"]
    assert len(agent.calls[2]["prompt"]) == 5
    assert "missing" in agent.calls[2]["prompt"][-1]["content"]
    assert agent.calls[0]["temperature"] == 0.0
    assert agent.calls[1]["temperature"] > 0.0


def test_generate_structured_doubles_max_tokens_on_length():
    good_json = json.dumps(
        {
            "characters": ["Alice"],
            "segments": [{"start_turn": 1, "end_turn": 1, "present": ["Alice"]}],
        }
    )
    agent = _ScriptedAgent(
        [
            {"content": '{"characters": ["Ali', "finish_reason": "length"},
            {"content": good_json, "finish_reason": "stop"},
        ]
    )

    result = generate_structured(
        agent,
        "Extract presence",
        PresenceExtraction,
        max_retries=3,
        max_tokens=1024,
        validation_context={"max_turn": 1},
    )

    assert result.ok
    assert agent.calls[0]["max_tokens"] == 1024
    assert agent.calls[1]["max_tokens"] == 2048
    # Truncation retry does not append assistant/user error messages
    assert len(agent.calls[1]["prompt"]) == 1


def test_generate_structured_string_only_agent_and_fallback():
    turns = [(1, "Alice", "Hello"), (2, "Bob", "Hi")]
    agent = _ScriptedAgent(
        [
            {"content": "not json"},
            {"content": "still not json"},
            {"content": "nope"},
        ],
        supports_messages=False,
    )

    chars, turn_present, used_fallback, usage = _extract_presence_segments_with_status(
        agent, turns, ["Alice", "Bob"]
    )
    assert used_fallback is True
    assert chars == ["Alice", "Bob"]
    assert turn_present == {1: ["Alice", "Bob"], 2: ["Alice", "Bob"]}
    assert usage["validation_attempts"] == 3
    assert len(usage["validation_errors"]) == 3
    assert isinstance(agent.calls[1]["prompt"], str)
    assert "Previous invalid response:" in agent.calls[1]["prompt"]


def test_openai_compat_message_and_response_format_helpers():
    agent = OpenAICompatAgent.__new__(OpenAICompatAgent)
    agent.args = SimpleNamespace(model="qwen3-8b", no_think=True)

    msgs = agent._build_messages(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "bad"},
            {"role": "user", "content": "fix it"},
        ]
    )
    assert msgs[0]["content"] == "first"
    assert msgs[-1]["content"].endswith("/no_think")

    schema_fmt = build_response_format(PresenceExtraction)
    # Local allows json_schema, skips json_object
    assert agent._effective_response_format(schema_fmt, is_local=True) == schema_fmt
    assert agent._effective_response_format({"type": "json_object"}, is_local=True) is None

    # DeepSeek downgrades json_schema -> json_object
    agent.args = SimpleNamespace(model="deepseek-chat", no_think=False)
    assert agent._effective_response_format(schema_fmt, is_local=False) == {"type": "json_object"}
