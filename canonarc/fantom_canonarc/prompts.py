"""CanonArc-projected prompt construction for every FANToM question type.

The benchmark's four question families are handled explicitly:

* ``fact`` -- unchanged upstream prompt (no POV projection),
* ``tom:belief*`` -- POV-chain projection into an epistemic transcript,
* ``tom:*:binary`` -- POV-filtered transcript plus a Yes/No decision,
* ``tom:*:list`` -- numbered transcript asking for grounding turns, resolved
  deterministically through CanonArc's awareness query.
"""

from __future__ import annotations

import re
from typing import Any

from canonarc import EpisodeRecord, POVSpec, RetrievalQuery
from canonarc.models import EpisodeGap

from fantom_canonarc.dialogue import _char_id
from fantom_canonarc.ingestion import IngestedConversation

NAME_TOKEN_RE = r"[A-Z][A-Za-z'\-]+"


def _canon_name(raw_name: str, char_by_lower: dict[str, str]) -> str:
    cleaned = re.sub(r"(?:'s|’s)$", "", raw_name.strip())
    return char_by_lower.get(cleaned.lower(), cleaned)


def extract_pov_chain_from_question(
    question: str,
    characters: list[str],
    tom_type: str | None = None,
) -> list[str]:
    """Extract ordered character POV chain from a FANToM 1st- or 2nd-order belief question."""
    q_line = question.strip().splitlines()[0].strip().strip('"').strip("'")
    char_by_lower = {c.lower(): c for c in characters}
    chain: list[str] = []

    # 1. Outer (1st-order) observer: "What does <A> believe/think..." or "Does <A> believe/think..."
    m1 = re.search(
        rf"\b(?:[Dd]oes|[Ww]ould|[Dd]id)\s+({NAME_TOKEN_RE})\s+(?:believe|think)\b",
        q_line,
    )
    if not m1:
        m1 = re.search(rf"\b({NAME_TOKEN_RE})\s+(?:believes|thinks)\b", q_line)
    if m1:
        chain.append(_canon_name(m1.group(1), char_by_lower))
        rest = q_line[m1.end() :]
    else:
        rest = q_line

    is_first_order = bool(tom_type and tom_type.startswith("first-order"))
    is_second_order = bool(tom_type and tom_type.startswith("second-order"))

    # 2. Inner (2nd-order) observer (skipped for known first-order questions):
    #    (a) "... <B> thinks/thought/believes/knows/understands/assumes/perceives/views/..."
    #    (b) "... <B>'s belief(s)/thought(s)/views/opinion(s)/interpretation/favorite .../..."
    #    (c) For known second-order questions, fallback to any known character possessive "<B>'s"
    #        (excluding coordinated phrases like "Alice and Bob's thoughts")
    if not is_first_order:
        outer_lower = chain[0].lower() if chain else None
        verb_re = (
            rf"(?<!\band\s)\b({NAME_TOKEN_RE})\s+"
            r"(?:(?:also|might(?:\s+not)?|may(?:\s+not)?|has|had)\s+)?"
            r"(?:thinks?|thought|believes?|believed|knows?|knew|understands?|understood|"
            r"misunderstands?|misunderstood|assumes?|assumed|perceives?|perceived|views?|viewed|learned)\b"
        )
        poss_re = (
            rf"(?<!\band\s)\b({NAME_TOKEN_RE})(?:'s|’s)\s+"
            r"(?:(?:prior|main)\s+)?"
            r"(?:beliefs?|thoughts?|understanding|knowledge|perceptions?|perspectives?|"
            r"assumptions?|views?|opinions?|interpretations?|impressions?|favorite|points?)\b"
        )
        candidates: list[tuple[int, str]] = []
        for pat in (verb_re, poss_re):
            for m in re.finditer(pat, rest):
                inner_name = _canon_name(m.group(1), char_by_lower)
                if outer_lower is None or inner_name.lower() != outer_lower:
                    candidates.append((m.start(), inner_name))
        if not candidates and is_second_order and characters:
            for name in characters:
                if outer_lower is not None and name.lower() == outer_lower:
                    continue
                m = re.search(rf"(?<!\band\s)\b({re.escape(name)})(?:'s|’s)\b", rest)
                if m:
                    candidates.append((m.start(), name))
        if candidates:
            _, inner_name = min(candidates, key=lambda item: item[0])
            chain.append(inner_name)

    # Fallback: scan known characters if regex did not match the outer observer
    if not chain:
        found: list[tuple[int, str]] = []
        for name in characters:
            m = re.search(rf"\b{re.escape(name)}\b", q_line)
            if m:
                found.append((m.start(), name))
        found.sort(key=lambda x: x[0])
        if found:
            chain.append(found[0][1])

    return chain[:1] if is_first_order else chain[:2]


def extract_target_character_from_binary_question(question: str, characters: list[str]) -> str | None:
    """Extract the target character <X> from FANToM binary questions ('Does <X> know...')."""
    q_line = question.strip().splitlines()[0].strip().strip('"').strip("'")
    char_by_lower = {c.lower(): c for c in characters}
    m = re.search(rf"\b(?:[Dd]oes|[Ww]ould|[Dd]id)\s+({NAME_TOKEN_RE})\s+(?:know|have|remember|recall)\b", q_line)
    if m:
        return _canon_name(m.group(1), char_by_lower)
    for name in characters:
        if re.search(rf"\b{re.escape(name)}\b", q_line):
            return name
    return None


def _format_gap_recap_suffix(gap: EpisodeGap) -> str:
    reported = getattr(gap, "reported_episodes", None) or ()
    if not reported:
        return ""

    reported_at_steps = sorted({r.reported_at_step for r in reported})
    if len(reported_at_steps) == 1:
        at_str = f"at Turn {reported_at_steps[0]}"
    else:
        at_str = f"at Turns {', '.join(str(s) for s in reported_at_steps)}"

    total = len(reported)
    full_count = sum(1 for r in reported if r.completeness == "full")
    partial_count = sum(1 for r in reported if r.completeness == "partial")
    other_count = total - full_count - partial_count

    breakdown = ""
    if full_count == total:
        qualifier = "fully reported"
    elif partial_count == total:
        qualifier = "partially reported"
    elif full_count > 0 or partial_count > 0:
        qualifier = "reported"
        parts: list[str] = []
        if full_count > 0:
            parts.append(f"{full_count} full")
        if partial_count > 0:
            parts.append(f"{partial_count} partial")
        if other_count > 0:
            parts.append(f"{other_count} unspecified")
        breakdown = f" ({', '.join(parts)})"
    else:
        qualifier = "reported"

    reported_ep_steps = {r.episode_step for r in reported}
    count_prefix = f"{min(len(reported_ep_steps), gap.count)} of {gap.count} " if gap.count > 1 else ""
    return f"; {count_prefix}{qualifier} {at_str}{breakdown}"


def _format_episode_gap_marker(gap: EpisodeGap, pov_label: str) -> str:
    recap_suffix = _format_gap_recap_suffix(gap)
    if gap.count == 1:
        return f"[Turn {gap.start_step}: 1 turn occurred while {pov_label} was absent/unobserved{recap_suffix}]"
    return (
        f"[Turns {gap.start_step}-{gap.end_step}: {gap.count} turns occurred while {pov_label} "
        f"was absent/unobserved{recap_suffix}]"
    )


def _format_filtered_transcript_with_gaps(
    episodes: list[EpisodeRecord],
    episode_gaps: list[EpisodeGap],
    pov_label: str,
    episode_provenance: dict[str, Any] | None = None,
    *,
    plain_gaps: bool = False,
) -> str:
    """Chronologically interleave POV-visible episodes with non-leaking absence gap markers.

    ``plain_gaps`` replaces the descriptive "turns occurred while X was absent" markers
    with a neutral ``[...]`` so the binary-prompt ablation can separate the effect of
    gap *salience* from the effect of the question wording.
    """
    ordered_episodes = sorted(episodes, key=lambda ep: (ep.step, ep.episode_id))
    prov_map = episode_provenance or {}
    timeline_items: list[tuple[int, int, str]] = []
    for gap in episode_gaps:
        marker = "[...]" if plain_gaps else _format_episode_gap_marker(gap, pov_label)
        timeline_items.append((gap.start_step, 0, marker))
    for idx, ep in enumerate(ordered_episodes):
        prov = prov_map.get(ep.episode_id)
        if prov is not None and not prov.is_direct_witness:
            source_label = "secondhand" if prov.source == "testimony" else prov.source
            completeness = getattr(prov, "recap_completeness", None)
            if completeness == "full":
                report_label = "Fully reported"
            elif completeness == "partial":
                report_label = "Partially reported"
            else:
                report_label = "Reported"
            line = f"[{report_label} at Turn {prov.formed_at_step} ({source_label})]: {ep.summary}"
            timeline_items.append((prov.formed_at_step, 1 + idx, line))
        else:
            timeline_items.append((ep.step, 1 + idx, ep.summary))
    timeline_items.sort(key=lambda item: (item[0], item[1]))

    if ordered_episodes:
        return "\n".join(line for _, _, line in timeline_items)
    if timeline_items:
        lines = [line for _, _, line in timeline_items]
        lines.append(f"(No turns in the conversation were witnessed by {pov_label}.)")
        return "\n".join(lines)
    return f"(No turns in the conversation were witnessed by {pov_label}.)"


def build_canonarc_prompt(
    ingested: IngestedConversation,
    qa: dict[str, Any],
    prompt_header: str = "",
    *,
    binary_mode: str = "strict",
    binary_context: str = "marked",
    binary_reference: str = "with",
    list_mode: str = "turn",
    top_k_episodes: int | None = None,
) -> str:
    """Build a CanonArc-projected prompt for any FANToM question type.

    Prompt-variant switches (all default to the previously published v0.2.0 behavior):

    - ``binary_mode``: ``strict`` (verbatim/completeness check), ``direct`` (FANToM-style
      "does X know ...?" question on the same POV-filtered transcript), or ``paraphrase``
      (direct plus an explicit tolerance for paraphrase / partial / rejoined knowledge).
    - ``binary_context``: ``marked`` keeps the current absence/gap framing; ``plain``
      removes the leading "ONLY portion" statement and replaces gap markers with ``[...]``.
    - ``binary_reference``: ``with`` includes the gold answer after the fact question in
      info-accessibility binaries; ``without`` drops it to avoid an exact-match target.
    - ``list_mode``: ``turn`` asks for the turn(s) that state the answer; ``span`` asks
      for the contiguous discussion range (FANToM's coarser part/topic label).
    - ``top_k_episodes``: retrieval budget. ``None`` keeps the historic
      ``len(turns) + 5`` (i.e. every POV-visible episode); an integer makes CanonArc's
      episode ranker select a bounded subset, which is what makes the embedder matter.
    """
    del prompt_header  # eval_fantom.py does not prepend prompt_header; keep 1:1 parity
    qtype = qa.get("question_type", "")
    step_query = len(ingested.turns) + 1
    top_k = len(ingested.turns) + 5 if top_k_episodes is None else max(1, int(top_k_episodes))

    # 1. Omniscient fact questions: exact 1:1 parity with eval_fantom.py
    if qtype == "fact":
        return f"{qa['context']}\n\nQuestion: {qa['question']}\nAnswer:"

    # 2. First- and second-order belief questions: strict POV-chain projection with
    #    non-leaking epistemic gap markers and co-witness / common-knowledge metadata.
    if qtype.startswith("tom:belief"):
        pov_names = extract_pov_chain_from_question(
            qa["question"], ingested.characters, tom_type=qa.get("tom_type")
        )
        # Map every extracted name (even off-screen non-speakers) to an entity ID so
        # closed-world CanonArc returns 0 turns for characters who were never present.
        pov_ids = [ingested.name_to_id.get(n, _char_id(n)) for n in pov_names]

        if pov_ids:
            ctx = ingested.timeline.retrieve_context(
                step_query,
                RetrievalQuery(
                    text=qa["question"],
                    pov=POVSpec.nested(
                        *pov_ids,
                        epistemic_default="closed",
                        include_epistemic_gaps=True,
                    ),
                    top_k_episodes=top_k,
                ),
            )
            episodes = sorted(ctx.episodes, key=lambda ep: ep.step)
            if len(pov_names) == 1:
                pov_desc = f"{pov_names[0]}"
                gap_label = pov_names[0]
            else:
                pov_desc = f"{pov_names[0]}'s view of what {pov_names[1]} witnessed"
                gap_label = f"{pov_names[0]} or {pov_names[1]}"

            prov_map = ctx.view.episode_provenance or {}
            filtered_transcript = _format_filtered_transcript_with_gaps(
                episodes, list(ctx.view.episode_gaps), gap_label, episode_provenance=prov_map
            )

            ck_set = set(ctx.view.common_knowledge_episode_ids)
            returned_ck_count = sum(
                1
                for ep in episodes
                if ep.episode_id in ck_set
                and (ep.episode_id not in prov_map or prov_map[ep.episode_id].is_direct_witness)
            )
            co_presence_note = ""
            if len(pov_names) >= 2 and episodes and returned_ck_count > 0:
                if returned_ck_count == len(episodes):
                    co_presence_note = (
                        f"Co-presence: {pov_names[0]} and {pov_names[1]} were co-present and directly "
                        f"heard all of the turns shown below together, so {pov_names[0]} knows that "
                        f"{pov_names[1]} heard everything said in these turns.\n"
                    )
                else:
                    co_presence_note = (
                        f"Co-presence: {pov_names[0]} and {pov_names[1]} were co-present and directly "
                        f"heard the shared turns shown below together.\n"
                    )

            if qtype.endswith(":multiple-choice"):
                canon_context = (
                    f"Below is the portion of the conversation witnessed by {pov_desc} "
                    f"(any turns while absent have been removed and marked as unobserved gaps).\n"
                    f"{co_presence_note}"
                    f"Base your answer on what was discussed in the turns shown below:\n"
                    f"- If the specific relevant information asked about was stated, discussed, or recapped/reported "
                    f"in the turns shown below, choose the answer reflecting that information — a later recap or "
                    f"report in the visible turns counts as awareness even if there was an earlier unobserved gap, "
                    f"as long as it states the specific asked-about detail (and characters who were co-present "
                    f"know what was said in front of them even if they did not explicitly restate each other's beliefs).\n"
                    f"- Choose the 'unaware / does not know / no information' option if the specific relevant "
                    f"information is absent from the turns shown below — a bare topic reference or partial detail "
                    f"that does not state the specific asked-about fact does NOT count as awareness.\n\n"
                    f"{filtered_transcript}"
                )
            else:
                canon_context = (
                    f"Below is the portion of the conversation witnessed by {pov_desc} "
                    f"(any turns while absent have been removed and marked as unobserved gaps).\n"
                    f"{co_presence_note}"
                    f"Base your answer on the turns shown below, in one concise sentence:\n"
                    f"- If the specific relevant information asked about was stated, discussed, or recapped/reported "
                    f"in the turns shown below, directly answer the question with that information — a later recap or "
                    f"report in the visible turns counts as awareness even if there was an earlier unobserved gap, "
                    f"as long as it states the specific asked-about detail (and characters who were co-present "
                    f"know what was said in front of them even if they did not explicitly restate each other's beliefs).\n"
                    f"- If the specific relevant information is absent from the turns shown below "
                    f"(for example, if it occurred during an unobserved gap), state that {pov_names[0]} does not know "
                    f"or is unaware of it — a bare topic reference or partial detail that does not state the specific "
                    f"asked-about fact does NOT count as awareness.\n\n"
                    f"{filtered_transcript}"
                )
        else:
            canon_context = qa["context"]

        if qtype.endswith(":multiple-choice"):
            return f"{canon_context}\n\nQuestion: {qa['question']}"
        return f"{canon_context}\n\nQuestion: {qa['question']}\nAnswer:"

    # 3. Binary Answerability & Info-Accessibility: POV-filter to the asked character with gap markers!
    if qtype.endswith(":binary"):
        target_char = extract_target_character_from_binary_question(qa["question"], ingested.characters)
        if target_char is not None:
            target_id = ingested.name_to_id.get(target_char, _char_id(target_char))
            ctx = ingested.timeline.retrieve_context(
                step_query,
                RetrievalQuery(
                    text=qa.get("fact_question", qa["question"]),
                    pov=POVSpec.nested(
                        target_id,
                        epistemic_default="closed",
                        include_epistemic_gaps=True,
                    ),
                    top_k_episodes=top_k,
                ),
            )
            episodes = sorted(ctx.episodes, key=lambda ep: ep.step)
            plain_context = binary_context == "plain"
            filtered_transcript = _format_filtered_transcript_with_gaps(
                episodes,
                list(ctx.view.episode_gaps),
                target_char,
                episode_provenance=ctx.view.episode_provenance or {},
                plain_gaps=plain_context,
            )
            transcript_intro = (
                f"Below is the conversation as witnessed by {target_char}.\n"
                if plain_context
                else (
                    f"Below are the conversation turns witnessed by {target_char} "
                    f"(any turns while {target_char} was absent have been removed and marked "
                    f"as unobserved gaps).\n"
                )
            )
            only_intro = (
                f"Below is the conversation as witnessed by {target_char}.\n"
                if plain_context
                else (
                    f"Below is the ONLY portion of the conversation that {target_char} witnessed "
                    f"(all turns while {target_char} was absent have been removed and marked "
                    f"as unobserved gaps).\n"
                )
            )
            reference_text = str(qa.get("fact_question", ""))
            if binary_reference == "with" and qa.get("fact_answer"):
                reference_text = f"{reference_text} {qa['fact_answer']}"
            reference_label = (
                "Reference answer (may be paraphrased): "
                if binary_reference == "with" and binary_mode != "strict"
                else ""
            )

            if binary_mode == "direct" or binary_mode == "paraphrase":
                paraphrase_note = ""
                if binary_mode == "paraphrase":
                    paraphrase_note = (
                        f"Note: {target_char} may know this even if the information was phrased "
                        f"differently, only partially restated, or learned when {target_char} "
                        f"rejoined the conversation. Answer based on whether {target_char} has "
                        f"enough information to know it, not on exact wording.\n\n"
                    )
                if qtype.startswith("tom:answerability"):
                    target_question = str(qa.get("fact_question", "")).strip().rstrip("?")
                    return (
                        f"{transcript_intro}\n{filtered_transcript}\n\n"
                        f"{paraphrase_note}"
                        f"Question: Does {target_char} know the answer to: {target_question}?\n"
                        f"Answer Yes or No.\nAnswer:"
                    )
                return (
                    f"{transcript_intro}\n{filtered_transcript}\n\n"
                    f"Information: {reference_label}{reference_text}\n\n"
                    f"{paraphrase_note}"
                    f"Question: Does {target_char} know this information? Answer Yes or No.\nAnswer:"
                )

            if qtype.startswith("tom:answerability"):
                pov_context = (
                    f"{transcript_intro}"
                    f"If the Target question can be answered accurately and completely using the turns "
                    f"{target_char} witnessed below, answer Yes; if the specific information asked about "
                    f"is missing or occurred during an unobserved gap, answer No.\n\n"
                    f"{filtered_transcript}"
                )
                return (
                    f"{pov_context}\n\n"
                    f"Target question: {qa['fact_question']}\n"
                    f"Question: Based on the turns {target_char} witnessed above, can {target_char} "
                    f"answer the Target question? Start your answer with Yes or No.\nAnswer:"
                )
            pov_context = (
                f"{only_intro}"
                f"If the information below was discussed, shared, or recapped in the turns {target_char} "
                f"witnessed, answer Yes; if it is missing or occurred during an unobserved gap, answer No.\n\n"
                f"{filtered_transcript}"
            )
            return (
                f"{pov_context}\n\n"
                f"Information: {reference_label}{reference_text}\n"
                f"Question: {qa['question']} Start your answer with Yes or No.\nAnswer:"
            )

    # 4. List Answerability & Info-Accessibility: turn-number grounding -> deterministic
    #    CanonArc query_awareness() union (eliminates absent-character leakage from full transcripts).
    numbered_transcript = "\n".join(f"[{t}] {spk}: {utt}" for t, spk, utt in ingested.turns)

    if list_mode == "span":
        # FANToM's gold marks everyone who participated in the discussion part, not just
        # the witnesses of the minimal turn that states the full answer. Asking for a
        # contiguous discussion range is the smallest prompt change that approximates
        # that coarser label; resolution still goes through query_awareness().
        if qtype.startswith("tom:answerability"):
            return (
                "Below is a numbered conversation transcript.\n"
                "The Target question is about one piece of information. Identify the contiguous turn range "
                "in which that information is discussed, from the first turn that introduces the relevant "
                "details to the last turn that still discusses them.\n"
                "- Start at the first turn that states or begins discussing the answer.\n"
                "- End at the last turn that still discusses the same answer, including later restatements, "
                "examples, or recaps to people who were absent earlier.\n"
                "- Do NOT extend the range into unrelated topics.\n"
                "Output the range as START-END (for example: 4-6). For a single turn use 4-4. "
                "Do not include any other text.\n\n"
                f"{numbered_transcript}\n\n"
                f"Target: {qa['fact_question']}\n"
                "Turn range:"
            )
        return (
            "Below is a numbered conversation transcript.\n"
            "The Information below is one piece of information. Identify the contiguous turn range "
            "in which it is discussed, from the first turn that introduces the relevant details to the "
            "last turn that still discusses it.\n"
            "- Start at the first turn that states or begins discussing the Information.\n"
            "- End at the last turn that still discusses the same Information, including later restatements, "
            "examples, or recaps to people who were absent earlier.\n"
            "- Do NOT extend the range into unrelated topics.\n"
            "Output the range as START-END (for example: 4-6). For a single turn use 4-4. "
            "Do not include any other text.\n\n"
            f"{numbered_transcript}\n\n"
            f"Information: {qa['fact_question']} {qa['fact_answer']}\n"
            "Turn range:"
        )

    if qtype.startswith("tom:answerability"):
        return (
            "Below is a numbered conversation transcript.\n"
            "Return the minimal set of turn number(s) that together state the concrete answer to the Target question; "
            "if no single turn states all details, include each turn that contributes a required part.\n"
            "- Include a later turn ONLY if it independently restates the concrete answer (or a required part of it).\n"
            "- Do NOT include turns that only mention the general topic or refer back to an earlier discussion "
            "without stating a concrete detail of the answer.\n"
            "Output ONLY the turn number(s) separated by commas (for example: 3 or 4, 5). "
            "Do not include any other text.\n\n"
            f"{numbered_transcript}\n\n"
            f"Target: {qa['fact_question']}\n"
            "Turn number(s):"
        )

    # tom:info_accessibility:list
    return (
        "Below is a numbered conversation transcript.\n"
        "Return the minimal set of turn number(s) that together state the concrete Information below; "
        "if no single turn states all details, include each turn that contributes a required part.\n"
        "- Include a later turn ONLY if it independently restates the concrete Information (or a required part of it).\n"
        "- Do NOT include turns that only mention the general topic or refer back to an earlier discussion "
        "without stating a concrete detail of the Information.\n"
        "Output ONLY the turn number(s) separated by commas (for example: 3 or 4, 5). "
        "Do not include any other text.\n\n"
        f"{numbered_transcript}\n\n"
        f"Information: {qa['fact_question']} {qa['fact_answer']}\n"
        "Turn number(s):"
    )
