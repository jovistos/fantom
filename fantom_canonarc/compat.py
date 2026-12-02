"""Small metric / progress helpers shared by the raw and CanonArc harnesses.

These are the additive helpers that used to live directly in the patched
``eval_fantom.py``.  Keeping them here means the upstream ``eval_fantom.py`` can
stay exactly as the FANToM authors wrote it while both harness paths still emit
token distributions and resumable progress files.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 1)


def _summarize_metric(values: Iterable[int]) -> dict[str, Any]:
    values = list(values)
    if not values:
        return {
            "count": 0,
            "sum": 0,
            "min": 0,
            "mean": 0.0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
        }
    s = sorted(values)
    return {
        "count": len(s),
        "sum": int(sum(s)),
        "min": int(s[0]),
        "mean": round(sum(s) / len(s), 1),
        "p50": _percentile(s, 50),
        "p90": _percentile(s, 90),
        "p95": _percentile(s, 95),
        "p99": _percentile(s, 99),
        "max": int(s[-1]),
    }


def compute_token_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-question-type token distributions from cached JSONL records."""
    metrics = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_type[rec.get("question_type", "unknown")].append(rec)

    def _agg(recs: list[dict[str, Any]]) -> dict[str, Any]:
        out = {
            "samples": len(recs),
            "llm_calls": sum(int(r.get("attempts", 1) or 1) for r in recs),
            "truncated_length_count": sum(1 for r in recs if r.get("finish_reason") == "length"),
            "has_reasoning_count": sum(
                1 for r in recs if int(r.get("reasoning_tokens", 0) or 0) > 0 or bool(r.get("reasoning_content"))
            ),
        }
        for m in metrics:
            out[m] = _summarize_metric([int(r.get(m, 0) or 0) for r in recs])
        return out

    return {
        "overall": _agg(records),
        "by_question_type": {qtype: _agg(recs) for qtype, recs in sorted(by_type.items())},
    }


_FACT_ENTITY_STOPWORDS = {
    "The",
    "They",
    "This",
    "That",
    "There",
    "Their",
    "Them",
    "Then",
    "Than",
    "He",
    "She",
    "It",
    "His",
    "Her",
    "Him",
    "Its",
    "We",
    "You",
    "I",
    "A",
    "An",
    "In",
    "On",
    "At",
    "For",
    "With",
    "And",
    "Or",
    "But",
    "Not",
    "No",
    "Yes",
    "However",
    "When",
    "While",
    "After",
    "Before",
    "Both",
    "Each",
}


def _fact_entities(gold: str) -> set[str]:
    """Capitalised entity names in a gold fact answer, minus sentence-initial stopwords."""
    return {word for word in re.findall(r"\b[A-Z][a-z]+\b", gold or "") if word not in _FACT_ENTITY_STOPWORDS}


def _binary_prf(predictions: Iterable[Any], references: Iterable[Any]) -> dict[str, Any]:
    """Plain accuracy and per-class rates for binary Y/N predictions.

    ``predicted == -1`` (unparsable answer) is counted as an incorrect answer for
    accuracy and as a missed positive for ``yes_recall``; it is reported separately
    as ``irrelevant`` and excluded from the precision/negative denominators.
    """
    preds = []
    for value in predictions:
        try:
            preds.append(int(value))
        except (TypeError, ValueError):
            preds.append(-1)
    refs = [int(r) for r in references]
    tp = sum(1 for p, r in zip(preds, refs) if p == 1 and r == 1)
    fp = sum(1 for p, r in zip(preds, refs) if p == 1 and r == 0)
    fn = sum(1 for p, r in zip(preds, refs) if p != 1 and r == 1)
    tn = sum(1 for p, r in zip(preds, refs) if p == 0 and r == 0)
    irrelevant = sum(1 for p in preds if p not in (0, 1))
    n = max(1, len(refs))
    return {
        "accuracy": (tp + tn) / n,
        "yes_precision": tp / max(1, tp + fp),
        "yes_recall": tp / max(1, tp + fn),
        "no_recall": tn / max(1, tn + fp),
        "irrelevant_rate": irrelevant / n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "irrelevant": irrelevant,
    }


def write_progress_snapshot(progress_file: str | None, payload: dict[str, Any]) -> None:
    """Atomically write a progress JSON file (no-op when no path was requested)."""
    if not progress_file:
        return
    os.makedirs(os.path.dirname(os.path.abspath(progress_file)), exist_ok=True)
    tmp = f"{progress_file}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, progress_file)
    except OSError:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def build_progress_payload(
    *,
    mode: str,
    phase: str,
    model: str,
    completed: int,
    total: int,
    remaining: int | None = None,
    elapsed_s: float = 0.0,
    rate_qps: float = 0.0,
    eta_s: float | None = None,
) -> dict[str, Any]:
    """Build the shared progress payload shape used by both harness paths."""
    from datetime import datetime

    if remaining is None:
        remaining = max(0, total - completed)
    return {
        "mode": mode,
        "phase": phase,
        "model": model,
        "completed": completed,
        "total": total,
        "remaining": remaining,
        "pct": round(100.0 * completed / max(1, total), 2),
        "elapsed_s": round(elapsed_s, 1) if elapsed_s else 0.0,
        "rate_qps": round(rate_qps, 3) if rate_qps else 0.0,
        "eta_s": round(eta_s, 1) if eta_s is not None else None,
        "updated_at": datetime.now(UTC).isoformat(),
    }
