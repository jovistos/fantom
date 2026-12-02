"""Dialogue parsing helpers for FANToM conversation transcripts.

FANToM transcripts are plain text lines of the form ``Speaker: utterance``.
These helpers deliberately live outside the upstream tree so the CanonArc
ingestion can be swapped or upgraded without touching ``eval_fantom.py``.
"""

from __future__ import annotations

import hashlib
import re

_SPEAKER_NAME_PAT = r"[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)?"
# Supports single speakers ("Sophia:") and joint speaker labels ("Bethany & Lyric:", "Bethany and Lyric:").
SPEAKER_LINE_RE = re.compile(rf"^\s*({_SPEAKER_NAME_PAT}(?:\s*(?:&|\band\b)\s*{_SPEAKER_NAME_PAT})*)\s*:\s*(.+)$")
_JOINT_SPEAKER_SPLIT_RE = re.compile(r"\s*(?:&|\band\b)\s*")


def split_speaker_label(speaker: str) -> list[str]:
    """Split a (possibly joint) speaker label like 'Bethany & Lyric' into individual names."""
    parts = [p.strip() for p in _JOINT_SPEAKER_SPLIT_RE.split(speaker) if p.strip()]
    return parts or [speaker.strip()]


def context_sha256(context: str) -> str:
    """Return the stable SHA-256 hex digest of a conversation context string."""
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _char_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return f"char_{slug}"


def parse_dialogue_turns(context: str) -> list[tuple[int, str, str]]:
    """Parse a FANToM dialogue transcript into 1-indexed (turn, speaker, utterance) tuples."""
    turns: list[tuple[int, str, str]] = []
    for raw_line in context.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = SPEAKER_LINE_RE.match(line)
        if match:
            speaker, utterance = match.group(1).strip(), match.group(2).strip()
            turns.append((len(turns) + 1, speaker, utterance))
        elif turns:
            idx, prev_speaker, prev_utt = turns[-1]
            turns[-1] = (idx, prev_speaker, f"{prev_utt} {line}")
    return turns


def _parse_turns_and_speakers(context: str) -> tuple[list[tuple[int, str, str]], list[str]]:
    turns = parse_dialogue_turns(context)
    speakers: list[str] = []
    for _, spk, _ in turns:
        for s in split_speaker_label(spk):
            if s not in speakers:
                speakers.append(s)
    return turns, speakers
