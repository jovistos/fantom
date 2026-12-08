"""Physical-presence extraction cache and deterministic validation.

Who was physically present for each turn is the foundation of CanonArc's
POV-filtered prompts: it decides which turns a character could witness.  The
LLM extraction is cached on disk per conversation and checked by deterministic
cue-based validation so a bad mask is visible instead of silently changing every
prompt for that conversation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from typing import Any

from fantom_canonarc.config import DEFAULT_PRESENCE_CACHE_DIR
from fantom_canonarc.dialogue import split_speaker_label

# Presence/recap cache format. Bump this whenever the presence prompt, the recap
# linker window/prompt, or anything else that changes ``turn_present`` or
# ``recap_updates`` changes. ``PresenceSegmentCache.get_full`` rejects entries with
# a different version so old masks can never be silently reused.
PRESENCE_SCHEMA_VERSION = 3

NON_CHARACTER_LABELS = {
    "everyone",
    "all",
    "both",
    "group",
    "everybody",
    "guys",
    "folks",
    "everyone else",
}
_LEAVE_CUE_RE = re.compile(
    r"\b(excuse me|i have to go|i need to go|gotta go|i['’]ll be back|i will be back|"
    r"be right back|brb|step away|stepping away|restroom|bathroom|technical difficulties|afk)\b",
    re.IGNORECASE,
)
_RETURN_CUE_RE = re.compile(r"\b(i['’]?m back|i am back)\b", re.IGNORECASE)
_WELCOME_BACK_RE = re.compile(r"\b(welcome back|good to see you again|glad you['’]?re back)\b", re.IGNORECASE)
_JOIN_CUE_RE = re.compile(
    r"\b(sorry i['’]?m late|sorry i am late|"
    r"couldn['’]t help(?: but)? (?:overhear(?:ing)?|eavesdrop(?:ping)?)|"
    r"(?:can|may) i join|mind if i join)\b",
    re.IGNORECASE,
)
_JOIN_WELCOME_RE = re.compile(
    r"\b((?:nice|good|great|glad|happy|lovely) (?:of you to |to have you |to see you |you could )?join(?:ing)? us|"
    r"thanks for joining|welcome to (?:the|our) (?:conversation|discussion|chat|group))\b",
    re.IGNORECASE,
)


def _add_validation_flag(
    flags: list[dict[str, Any]],
    severity: str,
    kind: str,
    turn: int | None,
    detail: str,
) -> None:
    flags.append({"severity": severity, "kind": kind, "turn": turn, "detail": detail})


def validate_presence_segments(
    turns: list[tuple[int, str, str]],
    characters: list[str],
    turn_present: dict[int, list[str]],
    *,
    silent_run_threshold: int = 8,
) -> dict[str, Any]:
    """Run deterministic sanity checks over an ingested presence map.

    This is a diagnostic, not a repair: ``turn_present`` is never modified. It catches
    the failure mode where a wrong segmentation silently changes every POV-filtered
    prompt for a conversation. Checks:

    1. Every turn has a presence list and every speaker is present in their own turn.
    2. Presence lists only reference known characters and cover only real turns.
    3. Leave/return cues in the dialogue are consistent with the presence map
       (e.g. "I'll be back" followed by continuous presence is flagged).
    4. A character stays present for a long run of turns without speaking
       (informational: silent listeners are legitimate).
    """
    flags: list[dict[str, Any]] = []
    present_by_turn = {int(t): [str(name) for name in names] for t, names in turn_present.items()}
    turn_numbers = [t for t, _, _ in turns]
    known_lower = {c.lower() for c in characters}

    for t in turn_numbers:
        if not present_by_turn.get(t):
            _add_validation_flag(flags, "error", "missing_presence", t, "turn has no presence list")
    for t in sorted(present_by_turn):
        if t not in turn_numbers:
            _add_validation_flag(
                flags,
                "error",
                "presence_for_unknown_turn",
                t,
                "presence entry for a turn that is not in the transcript",
            )

    for t, spk, _ in turns:
        present = present_by_turn.get(t, [])
        for speaker in split_speaker_label(spk):
            if speaker not in present:
                _add_validation_flag(
                    flags,
                    "error",
                    "speaker_not_present",
                    t,
                    f"{speaker} speaks but is not in turn_present",
                )

    for t in sorted(present_by_turn):
        for name in present_by_turn[t]:
            if name.lower() not in known_lower:
                _add_validation_flag(
                    flags,
                    "error",
                    "unknown_participant",
                    t,
                    f"{name} is not in the conversation's character list",
                )

    for idx, (t, spk, utt) in enumerate(turns):
        text = utt or ""
        prev_t = turns[idx - 1][0] if idx > 0 else None
        prev_t2 = turns[idx - 2][0] if idx > 1 else None
        next_t = turns[idx + 1][0] if idx + 1 < len(turns) else None
        next_t2 = turns[idx + 2][0] if idx + 2 < len(turns) else None
        present_now = set(present_by_turn.get(t, []))
        present_next = set(present_by_turn.get(next_t, [])) if next_t is not None else set()
        present_next2 = set(present_by_turn.get(next_t2, [])) if next_t2 is not None else set()
        present_prev = set(present_by_turn.get(prev_t, [])) if prev_t is not None else set()
        present_prev2 = set(present_by_turn.get(prev_t2, [])) if prev_t2 is not None else set()

        for speaker in split_speaker_label(spk):
            if _LEAVE_CUE_RE.search(text) and speaker in present_next and speaker in present_next2:
                _add_validation_flag(
                    flags,
                    "warning",
                    "leave_cue_but_present",
                    t,
                    f"{speaker} says a leave cue but is marked present for the next two turns",
                )
            if _RETURN_CUE_RE.search(text) and speaker in present_prev:
                _add_validation_flag(
                    flags,
                    "warning",
                    "return_cue_without_absence",
                    t,
                    f"{speaker} says a return cue but was already present at the previous turn",
                )
            elif _JOIN_CUE_RE.search(text) and speaker in present_prev:
                _add_validation_flag(
                    flags,
                    "warning",
                    "join_cue_without_absence",
                    t,
                    f"{speaker} says a join cue but was already present at the previous turn",
                )

        if _WELCOME_BACK_RE.search(text) and prev_t is not None:
            returning = present_now - present_prev
            if not returning:
                _add_validation_flag(
                    flags,
                    "info",
                    "welcome_back_without_joiner",
                    t,
                    "welcome-back cue but no character newly appears in turn_present",
                )
        elif _JOIN_WELCOME_RE.search(text) and prev_t is not None:
            joined_now = present_now - present_prev
            joined_prev = (present_prev - present_prev2) if prev_t2 is not None else set()
            if not joined_now and not joined_prev:
                _add_validation_flag(
                    flags,
                    "info",
                    "join_welcome_without_joiner",
                    t,
                    "join-welcome cue but no character newly appears in turn_present",
                )

    # Silent-presence runs (informational): present, but no line of their own.
    for character in characters:
        run_start: int | None = None
        run_len = 0
        for t, spk, _ in turns:
            speakers = set(split_speaker_label(spk))
            if character in present_by_turn.get(t, []) and character not in speakers:
                if run_start is None:
                    run_start = t
                run_len += 1
            else:
                if run_len >= silent_run_threshold and run_start is not None:
                    _add_validation_flag(
                        flags,
                        "info",
                        "silent_presence_run",
                        run_start,
                        f"{character} is present for {run_len} consecutive turns without speaking",
                    )
                run_start = None
                run_len = 0
        if run_len >= silent_run_threshold and run_start is not None:
            _add_validation_flag(
                flags,
                "info",
                "silent_presence_run",
                run_start,
                f"{character} is present for {run_len} consecutive turns without speaking",
            )

    counts = {"error": 0, "warning": 0, "info": 0}
    for flag in flags:
        counts[flag["severity"]] = counts.get(flag["severity"], 0) + 1
    return {
        "conversation_turns": len(turns),
        "characters": len(characters),
        "counts": counts,
        "flags": flags,
    }


class PresenceSegmentCache:
    """Disk-backed cache of extracted presence segments keyed by (model, sha256(context))."""

    def __init__(self, cache_dir: str = DEFAULT_PRESENCE_CACHE_DIR):
        self.cache_dir = cache_dir

    def path_for(self, model: str, context_hash: str) -> str:
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip()).strip("._-") or "model"
        model_hash = hashlib.sha256(model.encode("utf-8")).hexdigest()[:12]
        return os.path.join(self.cache_dir, f"{safe_model}_{model_hash}", f"{context_hash}.json")

    def get_full(
        self,
        model: str,
        context_hash: str,
        turns: list[tuple[int, str, str]] | None = None,
    ) -> (
        tuple[
            list[str],
            dict[int, list[str]],
            dict[str, Any],
            list[dict[str, Any]] | None,
            dict[str, Any],
        ]
        | None
    ):
        cache_path = self.path_for(model, context_hash)
        if not os.path.exists(cache_path):
            return None
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if (
                not isinstance(payload, dict)
                or payload.get("schema_version") != PRESENCE_SCHEMA_VERSION
                or payload.get("model") != model
                or payload.get("context_sha256") != context_hash
                or not isinstance(payload.get("characters"), list)
                or not isinstance(payload.get("turn_present"), dict)
            ):
                return None
            characters = [str(c) for c in payload["characters"]]
            turn_present = {
                int(k): [str(name) for name in v] for k, v in payload["turn_present"].items() if isinstance(v, list)
            }
            if turns is not None:
                for t, spk, _ in turns:
                    present = turn_present.get(t)
                    if not present or any(s not in present for s in split_speaker_label(spk)):
                        return None
            meta = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
            raw_recap = payload.get("recap_updates")
            recap_updates = raw_recap if isinstance(raw_recap, list) else None
            recap_usage = payload.get("recap_usage") if isinstance(payload.get("recap_usage"), dict) else {}
            return characters, turn_present, meta, recap_updates, recap_usage
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def get_with_meta(
        self,
        model: str,
        context_hash: str,
        turns: list[tuple[int, str, str]] | None = None,
    ) -> tuple[list[str], dict[int, list[str]], dict[str, Any]] | None:
        res = self.get_full(model, context_hash, turns=turns)
        if res is None:
            return None
        return res[0], res[1], res[2]

    def get(
        self,
        model: str,
        context_hash: str,
        turns: list[tuple[int, str, str]] | None = None,
    ) -> tuple[list[str], dict[int, list[str]]] | None:
        res = self.get_full(model, context_hash, turns=turns)
        if res is None:
            return None
        return res[0], res[1]

    def set(
        self,
        model: str,
        context_hash: str,
        characters: list[str],
        turn_present: dict[int, list[str]],
        usage: dict[str, Any] | None = None,
        recap_updates: list[dict[str, Any]] | None = None,
        recap_usage: dict[str, Any] | None = None,
        validation: dict[str, Any] | None = None,
    ) -> str:
        cache_path = self.path_for(model, context_hash)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": PRESENCE_SCHEMA_VERSION,
            "model": model,
            "context_sha256": context_hash,
            "characters": list(characters),
            "turn_present": {str(t): list(present) for t, present in sorted(turn_present.items())},
        }
        if usage is not None:
            payload["usage"] = usage
        if recap_updates is not None:
            payload["recap_updates"] = list(recap_updates)
        if recap_usage is not None:
            payload["recap_usage"] = recap_usage
        if validation is not None:
            payload["validation"] = validation
        tmp_path = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            os.replace(tmp_path, cache_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        return cache_path
