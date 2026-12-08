"""Shared reporting helpers for the resumable benchmark runner."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from fantom_canonarc.config import RESULTS_DIR


def make_model_tag(
    model: str,
    quant: str | None,
    no_think: bool,
    input_type: str,
    reasoning_effort: str | None = None,
    input_label: str | None = None,
) -> str:
    base = model.split("/")[-1]
    parts = [base]
    if quant:
        parts.append(quant)
    if no_think:
        parts.append("nothink")
    elif reasoning_effort:
        parts.append(f"reason-{reasoning_effort}")
    else:
        parts.append("thinking")
    parts.append(input_label or input_type)
    raw_tag = "_".join(parts)
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw_tag).strip("._-")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    s = max(0, round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def print_token_stats_table(label: str, token_stats_path: Path) -> None:
    if not token_stats_path.exists():
        return
    data = json.loads(token_stats_path.read_text(encoding="utf-8"))
    print(f"\n=== Token Distribution ({label}) ===")
    header = (
        f"{'Prompt / Question Type':<42} {'N':>6} {'Trunc':>5} | "
        f"{'Prompt p50/p95/max':>20} | {'Comp p50/p95/max':>18} | "
        f"{'Total p50/p95/max':>19}"
    )
    print(header)
    print("-" * len(header))

    def _row(name: str, entry: dict) -> None:
        p = entry["prompt_tokens"]
        c = entry["completion_tokens"]
        t = entry["total_tokens"]
        n = entry.get("samples", entry.get("conversations", 0))
        tr = entry.get("truncated_length_count", 0)
        print(
            f"{name:<42} {n:>6} {tr:>5} | "
            f"{p['p50']:>5}/{p['p95']:>5}/{p['max']:>6}   | "
            f"{c['p50']:>5}/{c['p95']:>5}/{c['max']:>6} | "
            f"{t['p50']:>5}/{t['p95']:>5}/{t['max']:>6}"
        )

    _row("OVERALL (QA)", data["overall"])
    if "ingestion" in data:
        _row("canonarc:ingestion (per conv)", data["ingestion"])
    for qtype, entry in data.get("by_question_type", {}).items():
        _row(qtype, entry)


def sync_reports_to_results(mode_dir: Path) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for prefix in ("REPORT_", "control_task_report_", "USAGE_", "TOKEN_STATS_"):
        for path in mode_dir.glob(f"{prefix}*.json"):
            shutil.copy2(path, RESULTS_DIR / path.name)
