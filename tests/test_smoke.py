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


def test_extract_pov_chain_tom_type_gating_and_possessives():
    chars = ["Alice", "Bob", "Carol"]

    # First-order gating: do not extract an inner observer even if another character's
    # possessive mental-state noun appears in the question.
    assert (
        extract_pov_chain_from_question(
            "What does Alice believe about Bob's understanding of the launch plan?",
            chars,
            tom_type="first-order",
        )
        == ["Alice"]
    )
    assert (
        extract_pov_chain_from_question(
            "What does Alice believe about Bob's perspective on the vault code?",
            chars,
            tom_type="first-order",
        )
        == ["Alice"]
    )

    # Second-order broadened possessives and fallback to known character possessives.
    for q in [
        "What does Alice believe are Bob's favorite books?",
        "What does Alice believe about Bob's views on the plan?",
        "What does Alice believe about Bob's opinion on the launch?",
        "What does Alice believe are Bob's main points?",
        "What does Alice believe about Bob's interpretation of the message?",
        "What does Alice believe about Bob's prior knowledge of the code?",
        "What does Alice believe about Bob's proposal for the launch?",
    ]:
        assert (
            extract_pov_chain_from_question(q, chars, tom_type="second-order:cyclic")
            == ["Alice", "Bob"]
        )

    # Second-order verbs with past tense / modifiers and repeated outer observer.
    assert (
        extract_pov_chain_from_question(
            "What does Alice believe about how Bob thought about the plan?",
            chars,
            tom_type="second-order:accessible",
        )
        == ["Alice", "Bob"]
    )
    assert (
        extract_pov_chain_from_question(
            "Does Alice believe that Bob also understands the launch schedule?",
            chars,
            tom_type="second-order:cyclic",
        )
        == ["Alice", "Bob"]
    )
    assert (
        extract_pov_chain_from_question(
            "What does Alice think, and how does Alice perceive Bob's view on the code?",
            chars,
            tom_type="second-order:accessible",
        )
        == ["Alice", "Bob"]
    )


def test_list_resolution_uses_awareness():
    ingested = _ingested()
    qa = {"fact_question": "What is the vault code?", "fact_answer": "4815"}
    resolved = resolve_list_response_via_canonarc(ingested, "1", qa=qa)
    assert "Alice" in resolved
    assert "Bob" in resolved
    assert "Carol" not in resolved


def test_list_resolution_excludes_testimony_indirect_awareness():
    turns, _speakers = _parse_turns_and_speakers(TRANSCRIPT)
    characters = ["Alice", "Bob", "Carol"]
    turn_present = {
        1: ["Alice", "Bob"],
        2: ["Alice", "Bob"],
        3: ["Alice"],
        4: ["Alice", "Bob", "Carol"],
        5: ["Alice", "Bob", "Carol"],
        6: ["Alice", "Bob", "Carol"],
    }
    recap_updates = [
        {
            "step": 6,
            "update": {
                "scope": "chain",
                "observer_chain": ["char_bob"],
                "target_type": "episode",
                "target_key": "turn_3",
                "status": "active",
                "source": "testimony",
                "believed_payload": {"summary": "Alice: The launch is Friday."},
                "metadata": {"recap_completeness": "full"},
            },
        }
    ]
    ingested = build_ingested_conversation(turns, characters, turn_present, recap_updates=recap_updates)
    awareness = ingested.timeline.epistemics.query_awareness(
        "episode", "turn_3", at_step=7, epistemic_default="closed"
    )
    assert "char_alice" in awareness.direct_aware
    assert "char_bob" in awareness.indirect_aware
    assert "char_bob" not in awareness.direct_aware

    # Turn-level list resolution must return only direct witnesses, not testimony-briefed characters.
    qa = {"fact_question": "When is the launch?", "fact_answer": "Friday"}
    assert resolve_list_response_via_canonarc(ingested, "3", qa=qa, list_mode="turn") == "Alice"


def test_belief_prompt_surfaces_gap_recap_refs_and_completeness():
    turns, _speakers = _parse_turns_and_speakers(TRANSCRIPT)
    characters = ["Alice", "Bob", "Carol"]
    turn_present = {
        1: ["Alice", "Bob"],
        2: ["Alice", "Bob"],
        3: ["Alice"],
        4: ["Alice", "Bob", "Carol"],
        5: ["Alice", "Bob", "Carol"],
        6: ["Alice", "Bob", "Carol"],
    }
    for completeness, gap_phrase, line_prefix in (
        ("full", "; fully reported at Turn 6]", "[Fully reported at Turn 6 (secondhand)]:"),
        ("partial", "; partially reported at Turn 6]", "[Partially reported at Turn 6 (secondhand)]:"),
    ):
        recap_updates = [
            {
                "step": 6,
                "update": {
                    "scope": "chain",
                    "observer_chain": ["char_bob"],
                    "target_type": "episode",
                    "target_key": "turn_3",
                    "status": "active",
                    "source": "testimony",
                    "believed_payload": {"summary": "The launch is Friday."},
                    "metadata": {"recap_completeness": completeness},
                },
            }
        ]
        ingested = build_ingested_conversation(turns, characters, turn_present, recap_updates=recap_updates)
        qa = {
            "set_id": "conv-1",
            "question_type": "tom:belief:inaccessible",
            "tom_type": "first-order",
            "question": "What does Bob believe the launch day is?",
            "context": TRANSCRIPT,
            "fact_question": "When is the launch?",
            "fact_answer": "Friday",
        }
        prompt = build_canonarc_prompt(ingested, qa)
        assert f"[Turn 3: 1 turn occurred while Bob was absent/unobserved{gap_phrase}" in prompt
        assert f"{line_prefix} The launch is Friday." in prompt


def test_turn_list_prompt_allows_distributed_answers():
    ingested = _ingested()
    base_qa = {
        "set_id": "conv-1",
        "question": "Who knows the vault code?",
        "context": TRANSCRIPT,
        "fact_question": "What is the vault code?",
        "fact_answer": "4815",
    }
    for qtype in ("tom:answerability:list", "tom:info_accessibility:list"):
        prompt = build_canonarc_prompt(ingested, {**base_qa, "question_type": qtype}, list_mode="turn")
        assert "Return the minimal set of turn number(s) that together state" in prompt
        assert "if no single turn states all details, include each turn that contributes a required part." in prompt
        assert "COMPLETE concrete answer on its own" not in prompt
        assert "partial detail/fragment" not in prompt


def test_belief_prompt_paired_recap_and_partial_mention_rule():
    ingested = _ingested()
    base_qa = {
        "set_id": "conv-1",
        "question": "What does Bob believe the launch day is?",
        "context": TRANSCRIPT,
        "fact_question": "When is the launch?",
        "fact_answer": "Friday",
    }
    for qtype in ("tom:belief:inaccessible", "tom:belief:inaccessible:multiple-choice"):
        prompt = build_canonarc_prompt(ingested, {**base_qa, "question_type": qtype})
        assert "later recap or report in the visible turns counts as awareness" in prompt
        assert "bare topic reference or partial detail" in prompt
        assert "does NOT count as awareness" in prompt


def test_list_resolution_cohort_and_cohort_oracle():
    transcript = (
        "Emanuel: Our potluck tradition is every Sunday.\n"
        "Kali: And Emanuel holds the best-dish title.\n"
        "Jerry: Hey folks, glad to join!\n"
        "Tristen: Hi everyone, sorry I am late!\n"
    )
    turns, _ = _parse_turns_and_speakers(transcript)
    characters = ["Emanuel", "Kali", "Jerry", "Tristen"]
    turn_present = {
        1: ["Emanuel", "Kali"],
        2: ["Emanuel", "Kali"],
        3: ["Emanuel", "Kali", "Jerry"],
        4: ["Emanuel", "Kali", "Jerry", "Tristen"],
    }
    ingested = build_ingested_conversation(turns, characters, turn_present)
    qa = {
        "fact_question": "Who holds the best-dish title?",
        "fact_answer": "Emanuel",
        "joining_speaker": "Tristen",
        "missed_info_accessibility": "inaccessible",
    }

    # Turn mode returns only direct witnesses of turns 1, 2.
    turn_res = resolve_list_response_via_canonarc(ingested, "1, 2", qa=qa, list_mode="turn")
    assert turn_res == "Emanuel, Kali"

    # Generalizable cohort mode derives Tristen's absence interval (turns 1-3) without using joining_speaker.
    qa_no_meta = {"fact_question": qa["fact_question"], "fact_answer": qa["fact_answer"]}
    cohort_res = resolve_list_response_via_canonarc(ingested, "1, 2", qa=qa_no_meta, list_mode="cohort")
    assert cohort_res == "Emanuel, Kali, Jerry"

    # Selecting turn 4 (everyone present) includes everyone in cohort mode.
    assert resolve_list_response_via_canonarc(ingested, "4", qa=qa_no_meta, list_mode="cohort") == (
        "Emanuel, Kali, Jerry, Tristen"
    )
    # Unparseable output returns empty string in generalizable cohort mode.
    assert resolve_list_response_via_canonarc(ingested, "None", qa=qa_no_meta, list_mode="cohort") == ""

    # Explicit cohort-oracle uses joining_speaker (even if model selected turn 4 or None).
    assert resolve_list_response_via_canonarc(ingested, "4", qa=qa, list_mode="cohort-oracle") == (
        "Emanuel, Kali, Jerry"
    )
    assert resolve_list_response_via_canonarc(ingested, "None", qa=qa, list_mode="cohort-oracle") == (
        "Emanuel, Kali, Jerry"
    )
    # Accessible sets in cohort-oracle resolve to all ever-present participants.
    qa_acc = {**qa, "missed_info_accessibility": "accessible"}
    assert resolve_list_response_via_canonarc(ingested, "1", qa=qa_acc, list_mode="cohort-oracle") == (
        "Emanuel, Kali, Jerry, Tristen"
    )


def test_cli_accepts_list_mode_alias():
    from fantom_canonarc import benchmark, cli

    for parser, base in (
        (cli.build_arg_parser(), []),
        (benchmark.build_arg_parser(), ["--model", "test-model"]),
    ):
        assert parser.parse_args(base).canonarc_list_mode == "turn"
        assert parser.parse_args(base + ["--list-mode", "cohort"]).canonarc_list_mode == "cohort"
        assert parser.parse_args(base + ["--list-mode", "cohort-oracle"]).canonarc_list_mode == "cohort-oracle"
        assert parser.parse_args(base + ["--canonarc-list-mode", "span"]).canonarc_list_mode == "span"


def test_evaluate_list_q_word_boundaries():
    from fantom_canonarc.eval_base import FantomEvalAgent

    agent = FantomEvalAgent.__new__(FantomEvalAgent)

    # Prefix collision: "Erik" must not match "Erika" as an unaware character.
    qa = {"correct_answer": ["Erika", "Bob"], "wrong_answer": ["Erik"]}
    assert agent.evaluate_list_q(qa, "Erika and Bob") == (True, False, False)

    # Reverse prefix collision: "Erika" must not satisfy "Erik" as an aware character.
    qa_rev = {"correct_answer": ["Erik", "Bob"], "wrong_answer": ["Erika"]}
    assert agent.evaluate_list_q(qa_rev, "Erika and Bob") == (False, True, True)

    # Non-letter boundaries (punctuation, markdown, possessives) still match.
    assert agent.evaluate_list_q(
        {"correct_answer": ["Erik", "Bob"], "wrong_answer": ["Erika"]},
        "**Erik**, _Bob_'s friend.",
    ) == (True, False, False)

    # Explicit mention of both triggers included_unaware_character.
    assert agent.evaluate_list_q(qa, "Erika, Bob, and Erik") == (False, False, True)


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


def test_binding_top_k_limits_projected_episodes():
    """A small --canonarc-top-k-episodes makes the episode ranker select a subset."""
    ingested = _ingested()
    qa = {
        "set_id": "conv-1",
        "question_type": "tom:belief:inaccessible",
        "tom_type": "first-order",
        "question": "What does Alice think Bob believes the vault code is?",
        "context": TRANSCRIPT,
        "fact_question": "What is the vault code?",
        "fact_answer": "4815",
    }
    full = build_canonarc_prompt(ingested, qa)
    capped = build_canonarc_prompt(ingested, qa, top_k_episodes=2)

    def turn_lines(prompt: str) -> int:
        return sum(prompt.count(f"\n{speaker}:") for speaker in ("Alice", "Bob", "Carol"))

    assert capped != full
    assert turn_lines(capped) < turn_lines(full)
    # The capped prompt still carries the same POV framing and question.
    assert "witnessed by Alice" in capped
    assert "What does Alice think Bob believes the vault code is?" in capped
