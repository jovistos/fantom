"""Deterministic resolution of list-question turn answers through CanonArc.

The model is only asked for turn numbers.  CanonArc then answers "who was aware
of that episode?" via ``query_awareness``, which removes the absent-character
leakage that a free-form name list would reintroduce.
"""

from __future__ import annotations

import re
from typing import Any

from fantom_canonarc.ingestion import IngestedConversation
from fantom_canonarc.presence import NON_CHARACTER_LABELS

_LIST_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "but",
        "not",
        "no",
        "nor",
        "so",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "there",
        "here",
        "he",
        "she",
        "his",
        "her",
        "him",
        "we",
        "you",
        "i",
        "me",
        "my",
        "your",
        "our",
        "us",
        "do",
        "does",
        "did",
        "done",
        "have",
        "has",
        "had",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "about",
        "into",
        "over",
        "under",
        "again",
        "just",
        "only",
        "very",
        "more",
        "most",
        "some",
        "any",
        "all",
        "each",
        "both",
        "few",
        "other",
        "such",
        "own",
        "same",
        "too",
        "don",
        "now",
    ]
)

MAX_SPAN_TURNS = 12  # tune on n=100; longer spans usually mean the model picked a topic
MAX_SPAN_FRACTION = 0.5  # never accept a span covering more than half the conversation


def _content_words(text: str) -> set[str]:
    return {
        word for word in re.findall(r"[a-z']+", (text or "").lower()) if len(word) > 2 and word not in _LIST_STOPWORDS
    }


def _top_overlap_turns(
    turn_nums: list[int],
    turns: list[tuple[int, str, str]],
    fact_text: str,
    k: int = 3,
) -> list[int]:
    """Keep the k selected turns whose utterances share the most content with the fact."""
    by_num = {t: utt for t, _, utt in turns}
    fact = _content_words(fact_text)
    ranked = sorted(
        turn_nums,
        key=lambda t: len(_content_words(by_num.get(t, "")) & fact),
        reverse=True,
    )
    return sorted(ranked[:k])


def _expand_seed_turns(
    seed: list[int],
    turns: list[tuple[int, str, str]],
    fact_text: str,
    radius: int = 2,
    min_shared: int = 2,
) -> list[int]:
    """Deterministically widen a single guessed turn while neighbouring turns stay on topic."""
    by_num = {t: utt for t, _, utt in turns}
    fact = _content_words(fact_text)
    out = set(seed)
    for start in seed:
        for step in (-1, 1):
            t = start + step
            while t in by_num and abs(t - start) <= radius:
                if len(_content_words(by_num[t]) & fact) >= min_shared:
                    out.add(t)
                else:
                    break
                t += step
    return sorted(out)


def resolve_list_response_via_canonarc(
    ingested: IngestedConversation,
    raw_turn_response: str,
    qa: dict[str, Any] | None = None,
    list_mode: str = "turn",
) -> str:
    """Resolve LLM-identified turn number(s) into aware character names via CanonArc query_awareness().

    ``span`` mode additionally guards against a model returning an unusably wide range:
    a span longer than ``MAX_SPAN_TURNS`` (or half the conversation) is reduced to the
    turns with the highest content overlap with the fact text, which keeps resolution
    from degenerating into "everyone who was ever present".
    """
    max_turn = len(ingested.turns)
    step_query = max_turn + 1
    turn_nums: list[int] = []

    # Expand explicit ranges like "4-6" or "4–6" first
    cleaned = raw_turn_response or ""
    for m in re.finditer(r"\b(\d+)\s*[-–]\s*(\d+)\b", cleaned):
        start_t, end_t = int(m.group(1)), int(m.group(2))
        if 1 <= start_t <= end_t <= max_turn:
            for t in range(start_t, end_t + 1):
                if t not in turn_nums:
                    turn_nums.append(t)
    cleaned = re.sub(r"\b\d+\s*[-–]\s*\d+\b", " ", cleaned)

    for m in re.finditer(r"\b(\d+)\b", cleaned):
        t = int(m.group(1))
        if 1 <= t <= max_turn and t not in turn_nums:
            turn_nums.append(t)

    if not turn_nums:
        # "None" / "N/A" / unparsable turn output: return no characters rather than
        # the raw text, so it cannot accidentally satisfy a name substring check.
        return ""

    fact_text = ""
    if qa:
        fact_text = f"{qa.get('fact_question', '')} {qa.get('fact_answer', '')}".strip()

    if list_mode == "span":
        if len(turn_nums) == 1 and fact_text:
            turn_nums = _expand_seed_turns(turn_nums, ingested.turns, fact_text)
        if fact_text and (
            len(turn_nums) > MAX_SPAN_TURNS
            or (max_turn > 0 and (max(turn_nums) - min(turn_nums) + 1) > MAX_SPAN_FRACTION * max_turn)
        ):
            turn_nums = _top_overlap_turns(turn_nums, ingested.turns, fact_text, k=3)

    aware_names: list[str] = []
    for t in turn_nums:
        awareness = ingested.engine.query_awareness(
            "episode",
            f"turn_{t}",
            at_step=step_query,
            epistemic_default="closed",
        )
        for eid in awareness.aware:
            name = ingested.id_to_name.get(eid)
            if name and name.strip().lower() not in NON_CHARACTER_LABELS and name not in aware_names:
                aware_names.append(name)

    return ", ".join(aware_names)
