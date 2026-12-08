"""Unit tests for presence canonicalization (typo folding) and join-cue validation."""

from __future__ import annotations

import json

from fantom_canonarc.ingestion import (
    _canonicalize_presence_segments,
    _levenshtein_le_1,
)
from fantom_canonarc.presence import (
    PRESENCE_SCHEMA_VERSION,
    PresenceSegmentCache,
    validate_presence_segments,
)


def test_levenshtein_le_1():
    assert _levenshtein_le_1("mackenzie", "mackenzie")
    assert _levenshtein_le_1("mackenzie", "makenzie")
    assert _levenshtein_le_1("scarlett", "scarlet")
    assert _levenshtein_le_1("everett", "everevt")
    assert _levenshtein_le_1("erik", "erika")
    assert not _levenshtein_le_1("alice", "alicia")
    assert not _levenshtein_le_1("mackenzie", "mkenze")
    assert not _levenshtein_le_1("bob", "bobby")


def test_typo_folding_merges_speaker_variants():
    turns = [
        (1, "Mackenzie", "Hi everyone."),
        (2, "Scarlett", "Hello!"),
        (3, "Everett", "Good to see you."),
    ]
    speakers = ["Mackenzie", "Scarlett", "Everett"]
    raw_characters = ["Mackenzie", "Makenzie", "Scarlett", "Scarlet", "Everett", "Everevt", "Evreett", "Everyone"]
    raw_segments = [
        {"start_turn": 1, "end_turn": 1, "present": ["Makenzie", "Scarlet", "Everevt", "Evreett", "Everyone"]},
        {"start_turn": 2, "end_turn": 3, "present": ["Mackenzie", "Makenzie", "Scarlett", "Everett"]},
    ]

    all_chars, turn_present = _canonicalize_presence_segments(raw_characters, raw_segments, turns, speakers)
    assert all_chars == ["Mackenzie", "Scarlett", "Everett"]
    assert turn_present[1] == ["Mackenzie", "Scarlett", "Everett"]
    assert turn_present[2] == ["Mackenzie", "Scarlett", "Everett"]
    assert turn_present[3] == ["Mackenzie", "Scarlett", "Everett"]


def test_typo_folding_only_in_segment_present():
    turns = [(1, "Everett", "Hello."), (2, "Alice", "Hi.")]
    speakers = ["Everett", "Alice"]
    raw_characters = ["Everett", "Alice"]
    raw_segments = [{"start_turn": 1, "end_turn": 2, "present": ["Everevt", "Alice"]}]

    all_chars, turn_present = _canonicalize_presence_segments(raw_characters, raw_segments, turns, speakers)
    assert all_chars == ["Everett", "Alice"]
    assert turn_present[1] == ["Everett", "Alice"]
    assert turn_present[2] == ["Everett", "Alice"]


def test_typo_folding_guards_distinct_speakers_initials_and_ambiguity():
    # Two real speakers at edit distance 1 must remain distinct.
    turns = [(1, "Erik", "Hi."), (2, "Erika", "Hello.")]
    speakers = ["Erik", "Erika"]
    all_chars, turn_present = _canonicalize_presence_segments(
        ["Erik", "Erika"],
        [{"start_turn": 1, "end_turn": 2, "present": ["Erik", "Erika"]}],
        turns,
        speakers,
    )
    assert all_chars == ["Erik", "Erika"]
    assert turn_present[1] == ["Erik", "Erika"]

    # Different initial letter at distance 1 (Bob vs Rob) must NOT fold.
    turns2 = [(1, "Bob", "Hi Rob.")]
    all_chars2, _ = _canonicalize_presence_segments(
        ["Bob", "Rob"],
        [{"start_turn": 1, "end_turn": 1, "present": ["Bob", "Rob"]}],
        turns2,
        ["Bob"],
    )
    assert all_chars2 == ["Bob", "Rob"]

    # Ambiguous match (Eris matches both Erik and Erin at distance 1) must NOT fold.
    turns3 = [(1, "Erik", "Hi."), (2, "Erin", "Hey.")]
    all_chars3, _ = _canonicalize_presence_segments(
        ["Erik", "Erin", "Eris"],
        [{"start_turn": 1, "end_turn": 2, "present": ["Erik", "Erin", "Eris"]}],
        turns3,
        ["Erik", "Erin"],
    )
    assert all_chars3 == ["Erik", "Erin", "Eris"]


def test_join_cue_validation_flags_missing_absence():
    turns = [
        (1, "Stephen", "Hi Gabriela, I couldn't help overhearing your conversation about budgeting."),
        (2, "Gabriela", "Hello Stephen, nice to meet you."),
        (3, "Hunter", "Hi Gabriela, Stephen. I couldn't help but eavesdrop on your conversation."),
        (4, "Stephen", "Hello Hunter, nice of you to join us."),
    ]
    characters = ["Stephen", "Gabriela", "Hunter"]

    # Bad mask: Hunter marked present from turn 1.
    bad_present = {t: ["Stephen", "Gabriela", "Hunter"] for t in (1, 2, 3, 4)}
    bad_report = validate_presence_segments(turns, characters, bad_present)
    kinds_by_turn = {(f["turn"], f["kind"], f["severity"]) for f in bad_report["flags"]}
    # Turn 1 must NOT trigger join_cue_without_absence (no previous turn).
    assert (1, "join_cue_without_absence", "warning") not in kinds_by_turn
    assert (3, "join_cue_without_absence", "warning") in kinds_by_turn
    assert (4, "join_welcome_without_joiner", "info") in kinds_by_turn

    # Good mask: Hunter absent turns 1-2, joins at turn 3.
    good_present = {
        1: ["Stephen", "Gabriela"],
        2: ["Stephen", "Gabriela"],
        3: ["Stephen", "Gabriela", "Hunter"],
        4: ["Stephen", "Gabriela", "Hunter"],
    }
    good_report = validate_presence_segments(turns, characters, good_present)
    good_kinds = {f["kind"] for f in good_report["flags"]}
    assert "join_cue_without_absence" not in good_kinds
    assert "join_welcome_without_joiner" not in good_kinds


def test_presence_cache_rejects_stale_schema_version(tmp_path):
    assert PRESENCE_SCHEMA_VERSION == 3
    cache = PresenceSegmentCache(cache_dir=str(tmp_path))
    path = cache.path_for("test-model", "abc123")
    cache.set("test-model", "abc123", ["Alice"], {1: ["Alice"]})
    assert cache.get_full("test-model", "abc123") is not None

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    payload["schema_version"] = 2
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    assert cache.get_full("test-model", "abc123") is None
