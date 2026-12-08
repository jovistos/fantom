"""Deterministic resolution of list-question turn answers through CanonArc.

The model is only asked for turn numbers.  CanonArc then answers "who was aware
of that episode?" via ``query_awareness``, which removes the absent-character
leakage that a free-form name list would reintroduce.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from canonarc.analysis import get_absence_intervals, get_segment_cohort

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


def _cohort_names_from_ids(
    entity_ids: Iterable[str],
    ingested: IngestedConversation,
) -> list[str]:
    names = [ingested.id_to_name[eid] for eid in entity_ids if eid in ingested.id_to_name]
    return _filter_character_names(names, ingested.characters)


def resolve_cohort_from_presence_intervals(
    ingested: IngestedConversation,
    turn_nums: list[int],
) -> list[str]:
    """Derive a discussion cohort from CanonArc presence-change intervals anchored on ``turn_nums``.

    Does NOT use benchmark metadata (such as FANToM's ``joining_speaker``).
    Uses CanonArc's ``get_absence_intervals`` and ``get_segment_cohort`` over committed
    episode witnesses: for characters who are ever present in the conversation but absent
    across all model-selected turns, selects the maximal contiguous absence interval
    covering the most selected turns (widest interval breaks ties) and returns the union
    of direct witnesses of ``turn_nums`` with everyone present during that interval.
    """
    all_steps = [t for t, _, _ in ingested.turns]
    if not all_steps or not turn_nums:
        return []
    step_set = set(all_steps)
    valid_sel = [t for t in turn_nums if t in step_set]
    if not valid_sel:
        return []

    min_step, max_step = min(all_steps), max(all_steps)
    all_cohort = get_segment_cohort(ingested.timeline, all_steps, source="witnesses")
    ever_present_ids = {
        eid
        for eid in (*all_cohort.always_present, *all_cohort.partially_present)
        if (name := ingested.id_to_name.get(eid)) and name.strip().lower() not in NON_CHARACTER_LABELS
    }
    sel_cohort = get_segment_cohort(ingested.timeline, valid_sel, source="witnesses")
    direct_ids = set(sel_cohort.always_present) | set(sel_cohort.partially_present)
    absent_at_all_sel = sorted(ever_present_ids - direct_ids)
    if not absent_at_all_sel:
        return _cohort_names_from_ids(direct_ids, ingested)

    best_key: tuple[int, int, int, int, int] | None = None
    best_interval = None
    for eid in absent_at_all_sel:
        intervals = get_absence_intervals(
            ingested.timeline,
            eid,
            start_step=min_step,
            end_step=max_step,
            source="witnesses",
            include_leading=True,
            include_trailing=True,
        )
        for iv in intervals:
            n_hits = sum(1 for t in valid_sel if iv.start_step <= t <= iv.end_step)
            if n_hits > 0:
                key = (n_hits, iv.end_step - iv.start_step + 1, -iv.start_step, iv.start_step, iv.end_step)
                if best_key is None or key > best_key:
                    best_key = key
                    best_interval = iv

    if best_interval is None:
        return _cohort_names_from_ids(direct_ids, ingested)

    interval_cohort = get_segment_cohort(ingested.timeline, best_interval, source="witnesses")
    interval_ids = set(interval_cohort.always_present) | set(interval_cohort.partially_present)
    return _cohort_names_from_ids(direct_ids | interval_ids, ingested)


def resolve_cohort_oracle(
    ingested: IngestedConversation,
    turn_nums: list[int],
    qa: dict[str, Any] | None = None,
) -> list[str]:
    """Explicit oracle diagnostic: derive the cohort using FANToM's ``joining_speaker`` metadata.

    Only for diagnostic ceiling comparison (``--list-mode cohort-oracle``); never
    used as the primary ToM metric.
    """
    all_steps = [t for t, _, _ in ingested.turns]
    if not all_steps:
        return []

    step_set = set(all_steps)
    min_step, max_step = min(all_steps), max(all_steps)
    all_cohort = get_segment_cohort(ingested.timeline, all_steps, source="witnesses")
    ever_present_ids = {
        eid
        for eid in (*all_cohort.always_present, *all_cohort.partially_present)
        if (name := ingested.id_to_name.get(eid)) and name.strip().lower() not in NON_CHARACTER_LABELS
    }
    if qa and qa.get("missed_info_accessibility") == "accessible":
        return _cohort_names_from_ids(ever_present_ids, ingested)

    raw_joiner = (qa or {}).get("joining_speaker")
    if isinstance(raw_joiner, str) and raw_joiner.strip():
        joiner_lower = raw_joiner.strip().lower()
        joiner_id = next(
            (eid for name, eid in ingested.name_to_id.items() if name.lower() == joiner_lower),
            None,
        )
        if joiner_id is not None:
            intervals = get_absence_intervals(
                ingested.timeline,
                joiner_id,
                start_step=min_step,
                end_step=max_step,
                source="witnesses",
                include_leading=True,
                include_trailing=True,
            )
            if intervals:
                valid_sel = [t for t in turn_nums if t in step_set]
                containing = [
                    iv for iv in intervals if valid_sel and any(iv.start_step <= t <= iv.end_step for t in valid_sel)
                ]
                if containing:
                    best_iv = max(
                        containing,
                        key=lambda iv: (
                            sum(1 for t in valid_sel if iv.start_step <= t <= iv.end_step),
                            iv.end_step - iv.start_step,
                        ),
                    )
                elif valid_sel:
                    before = [iv for iv in intervals if iv.end_step < min(valid_sel)]
                    best_iv = before[-1] if before else intervals[0]
                else:
                    best_iv = intervals[0]
                cohort = get_segment_cohort(ingested.timeline, best_iv, source="witnesses")
                cohort_ids = set(cohort.always_present) | set(cohort.partially_present)
                return _cohort_names_from_ids(cohort_ids, ingested)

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
        awareness = ingested.timeline.epistemics.query_awareness(
            "episode",
            f"turn_{t}",
            at_step=step_query,
            epistemic_default="closed",
        )
        for eid in awareness.direct_aware:
            name = ingested.id_to_name.get(eid)
            if name and name.strip().lower() not in NON_CHARACTER_LABELS and name not in aware_names:
                aware_names.append(name)

    return ", ".join(aware_names)
