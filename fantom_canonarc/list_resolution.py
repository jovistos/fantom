"""Deterministic resolution of list-question turn answers through CanonArc.

The model is only asked for turn numbers.  CanonArc then answers "who was aware
of that episode?" via ``query_awareness``, which removes the absent-character
leakage that a free-form name list would reintroduce.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from fantom_canonarc.ingestion import IngestedConversation
from fantom_canonarc.presence import NON_CHARACTER_LABELS

COHORT_LIST_MODES = frozenset({"cohort", "cohort-oracle"})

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


def _parse_turn_numbers(raw_turn_response: str, max_turn: int) -> list[int]:
    """Extract 1-indexed turn numbers (expanding ranges like ``4-6``) from raw LLM output."""
    turn_nums: list[int] = []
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
    return turn_nums


def _filter_character_names(names: Iterable[str], ordered_characters: list[str]) -> list[str]:
    """Filter out non-character labels and return unique names in canonical character order."""
    valid = {
        n for n in names if n and n.strip().lower() not in NON_CHARACTER_LABELS
    }
    ordered = [c for c in ordered_characters if c in valid]
    seen = set(ordered)
    for n in sorted(valid):
        if n not in seen:
            ordered.append(n)
            seen.add(n)
    return ordered


def _absence_intervals_for_character(
    turn_present: dict[int, list[str]],
    character: str,
) -> list[tuple[int, int]]:
    """Return maximal contiguous ``(start_turn, end_turn)`` intervals where ``character`` is absent."""
    intervals: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    for t in sorted(turn_present):
        if character not in turn_present[t]:
            if cur_start is None:
                cur_start = t
            cur_end = t
        else:
            if cur_start is not None and cur_end is not None:
                intervals.append((cur_start, cur_end))
                cur_start = None
                cur_end = None
    if cur_start is not None and cur_end is not None:
        intervals.append((cur_start, cur_end))
    return intervals


def resolve_cohort_from_presence_intervals(
    ingested: IngestedConversation,
    turn_nums: list[int],
) -> list[str]:
    """Derive a discussion cohort from CanonArc presence-change intervals anchored on ``turn_nums``.

    Does NOT use benchmark metadata (such as FANToM's ``joining_speaker``).
    For characters who are ever present in the conversation but absent across all
    model-selected turns, selects the maximal contiguous absence interval covering
    the most selected turns (widest interval breaks ties) and returns the union of
    direct witnesses of ``turn_nums`` with everyone present during that interval.
    """
    turn_present = ingested.turn_present
    if not turn_present or not turn_nums:
        return []
    valid_sel = [t for t in turn_nums if t in turn_present]
    if not valid_sel:
        return []

    ever_present = {
        name
        for names in turn_present.values()
        for name in names
        if name and name.strip().lower() not in NON_CHARACTER_LABELS
    }
    direct = {name for t in valid_sel for name in turn_present[t]}
    absent_at_all_sel = sorted(ever_present - direct)
    if not absent_at_all_sel:
        return _filter_character_names(direct, ingested.characters)

    candidates: list[tuple[int, int, int, int, int]] = []
    for char in absent_at_all_sel:
        for start_t, end_t in _absence_intervals_for_character(turn_present, char):
            n_hits = sum(1 for t in valid_sel if start_t <= t <= end_t)
            if n_hits > 0:
                candidates.append((n_hits, end_t - start_t + 1, -start_t, start_t, end_t))

    if not candidates:
        return _filter_character_names(direct, ingested.characters)

    candidates.sort(reverse=True)
    _, _, _, best_start, best_end = candidates[0]
    interval_cohort = {
        name
        for t in range(best_start, best_end + 1)
        if t in turn_present
        for name in turn_present[t]
    }
    return _filter_character_names(direct | interval_cohort, ingested.characters)


def resolve_cohort_oracle(
    ingested: IngestedConversation,
    turn_nums: list[int],
    qa: dict[str, Any] | None = None,
) -> list[str]:
    """Explicit oracle diagnostic: derive the cohort using FANToM's ``joining_speaker`` metadata.

    Only for diagnostic ceiling comparison (``--list-mode cohort-oracle``); never
    used as the primary ToM metric.
    """
    turn_present = ingested.turn_present
    if not turn_present:
        return []

    ever_present = {
        name
        for names in turn_present.values()
        for name in names
        if name and name.strip().lower() not in NON_CHARACTER_LABELS
    }
    if qa and qa.get("missed_info_accessibility") == "accessible":
        return _filter_character_names(ever_present, ingested.characters)

    raw_joiner = (qa or {}).get("joining_speaker")
    if isinstance(raw_joiner, str) and raw_joiner.strip():
        joiner_lower = raw_joiner.strip().lower()
        joiner = next((c for c in ingested.characters if c.lower() == joiner_lower), None)
        if joiner is None:
            joiner = next((c for c in ever_present if c.lower() == joiner_lower), raw_joiner.strip())
        intervals = _absence_intervals_for_character(turn_present, joiner)
        if intervals:
            valid_sel = [t for t in turn_nums if t in turn_present]
            containing = [iv for iv in intervals if valid_sel and any(iv[0] <= t <= iv[1] for t in valid_sel)]
            if containing:
                best_iv = max(
                    containing,
                    key=lambda iv: (sum(1 for t in valid_sel if iv[0] <= t <= iv[1]), iv[1] - iv[0]),
                )
            elif valid_sel:
                before = [iv for iv in intervals if iv[1] < min(valid_sel)]
                best_iv = before[-1] if before else intervals[0]
            else:
                best_iv = intervals[0]
            cohort = {
                name
                for t in range(best_iv[0], best_iv[1] + 1)
                if t in turn_present
                for name in turn_present[t]
            }
            return _filter_character_names(cohort, ingested.characters)

    return resolve_cohort_from_presence_intervals(ingested, turn_nums)


def resolve_list_response_via_canonarc(
    ingested: IngestedConversation,
    raw_turn_response: str,
    qa: dict[str, Any] | None = None,
    list_mode: str = "turn",
) -> str:
    """Resolve LLM-identified turn number(s) into aware character names via CanonArc.

    Modes:
    - ``turn`` (default): CanonArc ``query_awareness()`` over the model's selected turns.
    - ``span``: guards against overly wide ranges before ``query_awareness()``.
    - ``cohort``: diagnostic mode deriving the cohort from CanonArc's presence-change
      intervals anchored by the model's selected turns (no benchmark metadata used).
    - ``cohort-oracle``: explicit oracle diagnostic using FANToM's ``joining_speaker``
      metadata to select the absence-gap cohort.
    """
    max_turn = len(ingested.turns)
    step_query = max_turn + 1
    turn_nums = _parse_turn_numbers(raw_turn_response, max_turn)

    if list_mode == "cohort-oracle":
        return ", ".join(resolve_cohort_oracle(ingested, turn_nums, qa=qa))

    if not turn_nums:
        # "None" / "N/A" / unparsable turn output: return no characters rather than
        # the raw text, so it cannot accidentally satisfy a name substring check.
        return ""

    if list_mode == "cohort":
        return ", ".join(resolve_cohort_from_presence_intervals(ingested, turn_nums))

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
