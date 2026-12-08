"""Turn FANToM conversations into in-memory CanonArc worlds.

Pipeline per conversation:

1. parse turns/speakers (no LLM),
2. extract who is physically present at each turn (LLM, disk-cached),
3. link join/re-entry recaps and overhearing via CanonArc's helper (LLM),
4. commit each turn as an episode so CanonArc can answer POV queries.

The ``World``/``Timeline`` pair is intentionally in-memory and per-conversation;
the FANToM benchmark is read-only and we only need the epistemic state while
building prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from canonarc import (
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    StepDelta,
    Timeline,
    World,
    WorldPlugins,
)
from canonarc.analysis import link_recap_or_overhearing
from canonarc.engine import FuzzyEntityGuardConfig, find_fuzzy_entity_match
from canonarc.models import EntityInput
from canonarc.presets import conversational_config

from fantom_canonarc.dialogue import (
    _char_id,
    _parse_turns_and_speakers,
    context_sha256,
    split_speaker_label,
)
from fantom_canonarc.presence import (
    NON_CHARACTER_LABELS,
    PresenceSegmentCache,
    validate_presence_segments,
)
from fantom_canonarc.structured import (
    PresenceExtraction,
    generate_structured,
)


@dataclass
class IngestedConversation:
    world: World
    timeline: Timeline
    turns: list[tuple[int, str, str]]
    characters: list[str]
    name_to_id: dict[str, str]
    id_to_name: dict[str, str]
    turn_present: dict[int, list[str]]


def _levenshtein_le_1(a: str, b: str) -> bool:
    """Return True iff the Levenshtein edit distance between ``a`` and ``b`` is <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long = (a, b) if la < lb else (b, a)
    for i, ch in enumerate(short):
        if ch != long[i]:
            return short[i:] == long[i + 1 :]
    return True


_SPEAKER_FUZZY_GUARD = FuzzyEntityGuardConfig(
    max_edit_distance=1,
    mode="canonicalize",
    min_length=4,
    same_initial=True,
    same_kind=True,
    record_alias=False,
)


def _canonicalize_presence_name(
    raw_name: str,
    speakers: list[str],
    canonical_by_lower: dict[str, str],
    speaker_entities: list[EntityRecord] | None = None,
) -> str:
    """Resolve a raw presence name to a canonical character spelling.

    Exact case-insensitive matches win first. Otherwise, delegates to CanonArc's
    ``find_fuzzy_entity_match`` (Damerau-Levenshtein distance <= 1, same initial
    letter, unique match) against canonical speaker entities so non-speaker typos
    fold cleanly (e.g. Makenzie -> Mackenzie, Scarlet -> Scarlett, Everevt -> Everett)
    while distinct real speakers (e.g. Erik and Erika) remain separate.
    """
    cleaned = raw_name.strip()
    lower = cleaned.lower()
    if lower in canonical_by_lower:
        return canonical_by_lower[lower]
    entities = (
        speaker_entities
        if speaker_entities is not None
        else [EntityRecord(entity_id=_char_id(s), canonical_name=s, kind="character") for s in speakers if s]
    )
    match = find_fuzzy_entity_match(
        _char_id(cleaned),
        cleaned,
        "character",
        entities,
        (),
        _SPEAKER_FUZZY_GUARD,
    )
    if match is not None and match.action == "canonicalized":
        canonical_by_lower[lower] = match.matched_name
        return match.matched_name
    canonical_by_lower[lower] = cleaned
    return cleaned


def _canonicalize_presence_segments(
    raw_characters: list[Any],
    raw_segments: list[dict[str, Any]],
    turns: list[tuple[int, str, str]],
    speakers: list[str],
) -> tuple[list[str], dict[int, list[str]]]:
    """Canonicalize extracted character names and build ``(all_chars, turn_present)``."""
    # Build canonical character list (preserve case from speakers where possible;
    # filter out collective non-character labels like "Everyone" unless actually a speaker;
    # fold non-speaker typos via CanonArc's fuzzy entity guard against speakers).
    speaker_lowers = {s.lower() for s in speakers}
    canonical_by_lower: dict[str, str] = {s.lower(): s for s in speakers}
    speaker_entities = [
        EntityRecord(entity_id=_char_id(s), canonical_name=s, kind="character") for s in speakers if s
    ]
    for c in raw_characters:
        if isinstance(c, str) and c.strip():
            cl = c.strip().lower()
            if cl in NON_CHARACTER_LABELS and cl not in speaker_lowers:
                continue
            _canonicalize_presence_name(c, speakers, canonical_by_lower, speaker_entities)

    all_chars = list(dict.fromkeys(canonical_by_lower.values()))
    turn_present: dict[int, list[str]] = {}

    for seg in raw_segments:
        start_t = max(1, int(seg.get("start_turn", 1)))
        end_t = min(len(turns), int(seg.get("end_turn", len(turns))))
        present_clean: list[str] = []
        for p in seg.get("present", []):
            if isinstance(p, str) and p.strip():
                pl = p.strip().lower()
                if pl in NON_CHARACTER_LABELS and pl not in speaker_lowers:
                    continue
                canon = _canonicalize_presence_name(p, speakers, canonical_by_lower, speaker_entities)
                if canon not in all_chars:
                    all_chars.append(canon)
                if canon not in present_clean:
                    present_clean.append(canon)
        for t in range(start_t, end_t + 1):
            turn_present[t] = list(present_clean)

    # Safety invariants: every turn has a presence list, and the speaker of turn t is always present at turn t
    for t, spk, _ in turns:
        present = turn_present.get(t)
        if not present:
            present = list(all_chars)
        for s in split_speaker_label(spk):
            if s not in present:
                present.append(s)
            if s not in all_chars:
                all_chars.append(s)
        turn_present[t] = present

    return all_chars, turn_present


def _extract_presence_segments_with_status(
    agent,
    turns: list[tuple[int, str, str]],
    speakers: list[str],
) -> tuple[list[str], dict[int, list[str]], bool]:
    """Use the LLM once per unique conversation to identify who is present at each turn.

    Returns (characters, turn_present, used_fallback).
    """
    numbered = "\n".join(f"[{t}] {spk}: {utt}" for t, spk, utt in turns)
    prompt = f"""You are analyzing an in-person multi-party conversation to track physical presence (who can hear each turn).

Characters who speak in this transcript: {", ".join(speakers)}
(Also include any other character explicitly addressed as present in the room even if they don't speak.)

Conversation:
{numbered}

Instructions:
1. Identify EVERY character participating in the conversation.
2. Track carefully when any character leaves/excuses themselves (after their farewell and any immediate goodbye directed at them, they are ABSENT and CANNOT hear subsequent turns until they explicitly return/rejoin).
3. Track carefully when a character joins mid-conversation (e.g., greeted upon arrival or introduced partway through): they are ABSENT in all turns BEFORE they arrive, and PRESENT from the turn they arrive/speak onward.
4. Partition turns 1..{len(turns)} into contiguous, non-overlapping segments covering every turn from 1 to {len(turns)}.

Return ONLY valid JSON with this exact schema:
{{
  "characters": ["Name1", "Name2", ...],
  "segments": [
    {{"start_turn": 1, "end_turn": 3, "present": ["Name1", "Name2", "Name3"]}},
    ...
  ]
}}"""

    result = generate_structured(
        agent,
        prompt,
        PresenceExtraction,
        max_retries=3,
        max_tokens=4096,
        base_temperature=0.0,
        validation_context={"max_turn": len(turns)},
    )
    usage_meta = result.usage
    used_fallback = not result.ok
    if result.parsed is not None:
        raw_characters = result.parsed.characters
        raw_segments = [seg.model_dump() for seg in result.parsed.segments]
    else:
        print(
            f"[CanonArc] WARNING: Presence schema validation failed after "
            f"{usage_meta.get('validation_attempts', 3)} attempts; "
            f"falling back to all speakers present. "
            f"Errors: {usage_meta.get('validation_errors', [])[-1:]!r} Raw: {result.raw_content[:160]!r}"
        )
        raw_characters = list(speakers)
        raw_segments = [{"start_turn": 1, "end_turn": len(turns), "present": list(speakers)}]

    all_chars, turn_present = _canonicalize_presence_segments(
        raw_characters, raw_segments, turns, speakers
    )

    return all_chars, turn_present, used_fallback, usage_meta


def _extract_presence_segments(
    agent,
    turns: list[tuple[int, str, str]],
    speakers: list[str],
) -> tuple[list[str], dict[int, list[str]]]:
    """Use the LLM once per unique conversation to identify who is present at each turn."""
    all_chars, turn_present, _, _ = _extract_presence_segments_with_status(agent, turns, speakers)
    return all_chars, turn_present


def _extract_recap_updates_for_conversation(
    agent,
    turns: list[tuple[int, str, str]],
    characters: list[str],
    turn_present: dict[int, list[str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run CanonArc's targeted join/re-entry recap & overhearing linker on join turns.

    Runs only on turns where a previously absent participant joins or re-enters,
    using a 2-turn window [t, t+1] so both overhearing on turn t and immediate
    group recaps on turn t+1 are captured in a single lightweight LLM call.
    Builds a thread-local in-memory CanonArc world so it is safe inside ThreadPoolExecutor.
    """
    recap_usage: dict[str, Any] = {
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "finish_reason": None,
        "latency_s": 0.0,
    }
    if len(turns) < 2:
        return [], recap_usage

    # Identify join/re-entry turns where someone becomes present who was absent at t-1.
    join_turns: list[tuple[int, list[str]]] = []
    for idx in range(1, len(turns)):
        t_prev = turns[idx - 1][0]
        t_curr = turns[idx][0]
        prev_set = set(turn_present.get(t_prev, ()))
        curr_list = turn_present.get(t_curr, [])
        joining = [name for name in curr_list if name not in prev_set]
        if joining:
            join_turns.append((t_curr, joining))

    if not join_turns:
        return [], recap_usage

    def _linker_client(prompt: str, max_tokens: int = 4096, temperature: float = 0.0) -> str:
        # Use a generous token budget so thinking models do not truncate before emitting JSON.
        effective_max = max(int(max_tokens or 4096), 4096)
        if hasattr(agent, "interact_detailed"):
            detail = agent.interact_detailed(
                prompt,
                temperature=temperature,
                max_tokens=effective_max,
                response_format={"type": "json_object"},
            )
            recap_usage["llm_calls"] += int(detail.get("attempts", 1) or 1)
            recap_usage["prompt_tokens"] += int(detail.get("prompt_tokens", 0) or 0)
            recap_usage["completion_tokens"] += int(detail.get("completion_tokens", 0) or 0)
            recap_usage["reasoning_tokens"] += int(detail.get("reasoning_tokens", 0) or 0)
            recap_usage["total_tokens"] += int(detail.get("total_tokens", 0) or 0)
            recap_usage["finish_reason"] = detail.get("finish_reason")
            recap_usage["latency_s"] = round(recap_usage["latency_s"] + float(detail.get("latency_s", 0.0) or 0.0), 3)
            return detail.get("content", "")
        recap_usage["llm_calls"] += 1
        return agent.interact(
            prompt,
            temperature=temperature,
            max_tokens=effective_max,
            response_format={"type": "json_object"},
        )

    ingested = build_ingested_conversation(turns, characters, turn_present)
    turns_by_num = {t: (spk, utt) for t, spk, utt in turns}
    max_t = turns[-1][0]
    serialized_updates: list[dict[str, Any]] = []

    for t_join, joining_names in join_turns:
        joining_ids = [ingested.name_to_id[n] for n in joining_names if n in ingested.name_to_id]
        present_ids = [ingested.name_to_id[n] for n in turn_present.get(t_join, []) if n in ingested.name_to_id]
        if not joining_ids:
            continue

        prior_turns: list[str] = []
        if t_join - 1 in turns_by_num:
            spk_p, utt_p = turns_by_num[t_join - 1]
            prior_turns.append(f"[Turn {t_join - 1}] {spk_p}: {utt_p}")

        spk_j, utt_j = turns_by_num[t_join]
        window_lines = [f"[Turn {t_join}] {spk_j}: {utt_j}"]
        # Include the immediate reply turn (t+1) when available so briefings/recaps
        # given in response to the joiner's arrival are linked in the same call.
        if t_join + 1 in turns_by_num:
            spk_n, utt_n = turns_by_num[t_join + 1]
            window_lines.append(f"[Turn {t_join + 1}] {spk_n}: {utt_n}")
        window_text = "\n".join(window_lines)

        updates = link_recap_or_overhearing(
            ingested.timeline,
            step=t_join,
            turn_text=window_text,
            client=_linker_client,
            joining_participants=joining_ids,
            present_participants=present_ids,
            max_candidate_episodes=max_t,
            prior_turns=prior_turns,
            apply=True,
            max_tokens=4096,
            temperature=0.0,
        )
        for upd in updates:
            serialized_updates.append({"step": t_join, "update": upd.model_dump(mode="json")})

    return serialized_updates, recap_usage


def _merge_usage_dicts(primary: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(primary)
    for key in ("llm_calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        merged[key] = int(merged.get(key, 0) or 0) + int(extra.get(key, 0) or 0)
    merged["latency_s"] = round(
        float(merged.get("latency_s", 0.0) or 0.0) + float(extra.get("latency_s", 0.0) or 0.0),
        3,
    )
    if extra.get("finish_reason") == "length":
        merged["finish_reason"] = "length"
    return merged


def build_ingested_conversation(
    turns: list[tuple[int, str, str]],
    characters: list[str],
    turn_present: dict[int, list[str]],
    recap_updates: list[dict[str, Any]] | None = None,
    embedder: Any | None = None,
) -> IngestedConversation:
    """Populate an in-memory CanonArc ``World``/``Timeline`` from parsed turns.

    Presence segments and optional recap links are committed as Tier 6 episodes;
    ``ExplicitWitnessPolicy`` compiles each episode's witnesses into common
    knowledge so first-, second-, and Nth-order POV queries resolve directly.

    ``embedder`` selects CanonArc's internal retrieval embedder (default:
    ``OfflineNgramEmbedder``); see :mod:`fantom_canonarc.embeddings`.
    """
    world = World(
        ":memory:",
        policy=conversational_config(epistemic_default="closed"),
        plugins=WorldPlugins(embedder=embedder),
    )
    timeline = world.timeline("main")
    name_to_id: dict[str, str] = {}
    id_to_name: dict[str, str] = {}

    for name in characters:
        cid = _char_id(name)
        name_to_id[name] = cid
        id_to_name[cid] = name
        timeline.entities.register(
            EntityInput(entity_id=cid, canonical_name=name, kind="character"),
            step=0,
        )

    # Commit each turn as a Tier 6 episode whose witnesses compile into CanonArc
    # common knowledge (scope="group") for automatic 1st-, 2nd-, and Nth-order POV resolution.
    for t, spk, utt in turns:
        present_names = turn_present[t]
        witness_ids = [name_to_id[p] for p in present_names if p in name_to_id]
        spk_ids = [name_to_id[s] for s in split_speaker_label(spk) if s in name_to_id]
        timeline.commit_step(
            step=t,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id=f"turn_{t}",
                        predicate="utterance",
                        summary=f"{spk}: {utt}",
                        participants={sid: "actor" for sid in spk_ids},
                        witnesses=witness_ids,
                        salience=5.0,
                    )
                ]
            ),
        )

    # Replay any cached/extracted testimony & overhearing updates at their join steps.
    if recap_updates:
        by_step: dict[int, list[EpistemicUpdate]] = {}
        for item in recap_updates:
            if not isinstance(item, dict):
                continue
            step = item.get("step")
            raw_upd = item.get("update")
            if isinstance(step, int) and isinstance(raw_upd, dict):
                try:
                    by_step.setdefault(step, []).append(EpistemicUpdate.model_validate(raw_upd))
                except Exception:  # noqa: BLE001,S112 - skip malformed cache rows
                    continue
        for step in sorted(by_step):
            timeline.epistemics.record(step, by_step[step])

    return IngestedConversation(
        world=world,
        timeline=timeline,
        turns=turns,
        characters=characters,
        name_to_id=name_to_id,
        id_to_name=id_to_name,
        turn_present=turn_present,
    )


def _extract_full_ingestion_for_conversation(
    agent,
    turns: list[tuple[int, str, str]],
    speakers: list[str],
    *,
    cached_presence: tuple[list[str], dict[int, list[str]], dict[str, Any]] | None = None,
) -> tuple[
    list[str],
    dict[int, list[str]],
    bool,
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, Any],
]:
    """Run presence extraction (if not cached) + join/re-entry recap & overhearing linking."""
    if cached_presence is not None:
        characters, turn_present, usage_meta = cached_presence
        used_fallback = False
    else:
        characters, turn_present, used_fallback, usage_meta = _extract_presence_segments_with_status(
            agent, turns, speakers
        )

    recap_updates, recap_usage = _extract_recap_updates_for_conversation(agent, turns, characters, turn_present)
    return characters, turn_present, used_fallback, usage_meta, recap_updates, recap_usage


def ingest_conversation_into_canonarc(
    agent,
    context: str,
    *,
    model_name: str | None = None,
    presence_cache: PresenceSegmentCache | None = None,
    embedder: Any | None = None,
) -> IngestedConversation:
    """Ingest a FANToM conversation into an in-memory CanonArc world with strict closed-world epistemics."""
    turns, speakers = _parse_turns_and_speakers(context)
    ctx_hash = context_sha256(context)
    cached = (
        presence_cache.get_full(model_name, ctx_hash, turns=turns)
        if presence_cache is not None and model_name
        else None
    )
    if cached is not None and cached[3] is not None:
        characters, turn_present, _, recap_updates, _ = cached
    else:
        cached_presence = (cached[0], cached[1], cached[2]) if cached is not None else None
        characters, turn_present, used_fallback, usage_meta, recap_updates, recap_usage = (
            _extract_full_ingestion_for_conversation(agent, turns, speakers, cached_presence=cached_presence)
        )
        if presence_cache is not None and model_name and not used_fallback:
            presence_cache.set(
                model_name,
                ctx_hash,
                characters,
                turn_present,
                usage=usage_meta,
                recap_updates=recap_updates,
                recap_usage=recap_usage,
                validation=validate_presence_segments(turns, characters, turn_present),
            )

    return build_ingested_conversation(
        turns, characters, turn_present, recap_updates=recap_updates, embedder=embedder
    )
