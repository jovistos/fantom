"""Offline smoke tests for the FANToM + CanonArc integration.

These avoid any network/LLM calls: they exercise dialogue parsing, in-memory
CanonArc ingestion, prompt construction, list-answer resolution, and the copied
dataset.  Run with ``pytest -q``.
"""

from __future__ import annotations

import pytest

from fantom_canonarc.compat import _binary_prf, compute_token_stats
from fantom_canonarc.config import DATA_DIR_PATH, PROJECT_ROOT
from fantom_canonarc.dialogue import _parse_turns_and_speakers, parse_dialogue_turns
from fantom_canonarc.ingestion import build_ingested_conversation
from fantom_canonarc.list_resolution import resolve_list_response_via_canonarc
from fantom_canonarc.prompts import (
    build_canonarc_prompt,
    extract_pov_chain_from_question,
    extract_target_character_from_binary_question,
)

TRANSCRIPT = """Alice: The vault code is 4815.
Bob: Got it. I need to step away for a minute.
Alice: The launch is Friday.
Carol: Hello everyone, sorry I am late.
Bob: What did I miss?
Alice: We decided the launch is Friday.
"""


def _ingested():
    turns, _speakers = _parse_turns_and_speakers(TRANSCRIPT)
    characters = ["Alice", "Bob", "Carol"]
    # Bob is away for turn 3; Carol joins at turn 4.
    turn_present = {
        1: ["Alice", "Bob"],
        2: ["Alice", "Bob"],
        3: ["Alice"],
        4: ["Alice", "Bob", "Carol"],
        5: ["Alice", "Bob", "Carol"],
        6: ["Alice", "Bob", "Carol"],
    }
    return build_ingested_conversation(turns, characters, turn_present)


def test_parse_dialogue_turns():
    turns = parse_dialogue_turns(TRANSCRIPT)
    assert turns[0] == (1, "Alice", "The vault code is 4815.")
    assert turns[3][1] == "Carol"
    assert len(turns) == 6


def test_ingest_and_pov_prompts():
    ingested = _ingested()
    base_qa = {
        "set_id": "conv-1",
        "question": "What is the vault code?",
        "context": TRANSCRIPT,
        "fact_question": "What is the vault code?",
        "fact_answer": "4815",
    }

    # Fact questions keep upstream 1:1 parity.
    fact_prompt = build_canonarc_prompt(ingested, {**base_qa, "question_type": "fact"})
    assert "Answer:" in fact_prompt and "4815" not in fact_prompt.split("Question:")[1]

    # Belief prompt is POV-filtered and carries the extracted POV chain.
    belief_qa = {
        **base_qa,
        "question_type": "tom:belief:inaccessible",
        "question": "What does Alice think Bob believes the vault code is?",
    }
    chain = extract_pov_chain_from_question(belief_qa["question"], ingested.characters)
    assert chain[:2] == ["Alice", "Bob"]
    belief_prompt = build_canonarc_prompt(ingested, belief_qa)
    assert "Alice" in belief_prompt and "Bob" in belief_prompt
    assert "unobserved gaps" in belief_prompt

    # Binary prompt targets the asked character.
    binary_qa = {
        **base_qa,
        "question_type": "tom:answerability:binary",
        "question": "Does Carol know what the vault code is?",
    }
    assert extract_target_character_from_binary_question(binary_qa["question"], ingested.characters) == "Carol"
    binary_prompt = build_canonarc_prompt(ingested, binary_qa)
    assert "Carol" in binary_prompt

    # List prompt asks for numbered turns.
    list_qa = {**base_qa, "question_type": "tom:answerability:list"}
    list_prompt = build_canonarc_prompt(ingested, list_qa)
    assert "Turn number(s):" in list_prompt


def test_list_resolution_uses_awareness():
    ingested = _ingested()
    qa = {"fact_question": "What is the vault code?", "fact_answer": "4815"}
    resolved = resolve_list_response_via_canonarc(ingested, "1", qa=qa)
    assert "Alice" in resolved
    assert "Bob" in resolved
    assert "Carol" not in resolved


def test_compat_metrics():
    stats = compute_token_stats(
        [
            {"question_type": "fact", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            {"question_type": "fact", "prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        ]
    )
    assert stats["overall"]["samples"] == 2
    assert stats["overall"]["total_tokens"]["sum"] == 45
    prf = _binary_prf([1, 0, -1], [1, 0, 1])
    assert prf["accuracy"] == pytest.approx(2 / 3)


def test_dataset_is_present_and_built():
    dataset = DATA_DIR_PATH / "fantom" / "fantom_v1.json"
    built = DATA_DIR_PATH / "fantom" / ".built"
    assert dataset.exists(), f"missing copied dataset: {dataset}"
    assert built.exists(), "missing dataset .built marker"
    assert dataset.stat().st_size > 10_000_000
    assert str(PROJECT_ROOT) in str(dataset)


def test_dataset_loader_finds_copy(capsys):
    import task.dataset_loader as loader

    df = loader.load()
    assert len(df) == 870
    assert "set_id" in df.columns
