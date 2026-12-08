"""Modular benchmark data loader, statistical helpers, and Plotly figure builders
for the CanonArc x FANToM Quarto technical report.

To add a new model later, append an entry to ``RUNS_10PCT`` below and re-render
``canonarc_fantom_report.qmd``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# canonarc/report/load_results.py -> canonarc/ (the fork root); outputs live at
# canonarc/outputs/results/.
FORK_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = FORK_ROOT / "outputs" / "results"

# Academic whitepaper color palette
COLOR_CANONARC = "#1B4F72"       # Deep Oxford / Navy Blue
COLOR_CANONARC_LIGHT = "#2E86C1" # Brighter Steel Blue (e.g., low-reasoning accent)
COLOR_RAW = "#B03A2E"            # Muted Terracotta / Brick Red
COLOR_RAW_LIGHT = "#D98880"      # Soft Coral
COLOR_NEUTRAL = "#5D6D7E"        # Slate Gray
COLOR_ACCENT = "#117A65"         # Deep Teal (break-even / reference)
COLOR_HUMAN = "#0F766E"          # Rich Emerald-Teal (Human ceiling reference)
COLOR_GRID = "#EAECEE"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

# Published Human baseline on FANToM short conversations (Kim et al., EMNLP 2023, Table 9 & App. B).
# 11 CS graduate student volunteers solved n=32 inaccessible sets under identical zero-shot instructions.
# Kim et al. omitted open-ended BeliefQ [Dist.] and redundant binary Y/N probes for humans, which is why
# ALL (excluding BeliefQ [Dist.]) is reported rather than ALL*.
HUMAN_BASELINE: dict[str, Any] = {
    "n_sets": 32,
    "n_volunteers": 11,
    "ALL*": None,
    "ALL": 87.5,
    "Belief_Choice": 93.8,
    "Belief_Dist": None,
    "First_Order": None,
    "Second_Order": None,
    "Ans_List": 90.6,
    "Info_List": 90.6,
    "Info_YN": None,
    "Fact_F1": None,
}


@dataclass(frozen=True)
class RunSpec:
    model_id: str
    model_label: str
    family: str
    deployment: str          # "Local 4-bit" or "Cloud API"
    params_label: str
    reasoning: str           # "No-Think" or "Low-Reasoning"
    mode: str                # "Raw" or "CanonArc"
    report_rel: str
    control_rel: str
    usage_rel: str
    fallback_ingest_usage_rel: str | None = None
    inacc_sets: int = 64
    acc_sets: int = 23
    num_questions: int = 1277
    unique_convs: int = 86


# Latest 10% stratified runs (87 sets: 64 inaccessible + 23 accessible, seed 99, 1,277 QAs)
RUNS_10PCT: list[RunSpec] = [
    # 1. Gemma 4-12B (No-Think — recommended go-to local model)
    RunSpec(
        model_id="gemma-4-12b",
        model_label="Gemma 4-12B",
        family="Gemma",
        deployment="Local 4-bit",
        params_label="12B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="Raw",
        report_rel="REPORT_short_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="gemma-4-12b",
        model_label="Gemma 4-12B",
        family="Gemma",
        deployment="Local 4-bit",
        params_label="12B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json",
    ),
    # 2. Qwen 3.8-27B (No-Think)
    RunSpec(
        model_id="qwen3.8-27b",
        model_label="Qwen 3.8-27B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="27B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="Raw",
        report_rel="matched_0.1/REPORT_short_input_qwen3.8-27b_nothink_strat0.1_s99_cot-False.json",
        control_rel="matched_0.1/control_task_report_short_input_qwen3.8-27b_nothink_strat0.1_s99_cot-False.json",
        usage_rel="matched_0.1/USAGE_short_input_qwen3.8-27b_nothink_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="qwen3.8-27b",
        model_label="Qwen 3.8-27B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="27B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_qwen3.8-27b_canonarc_v5_nothink_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.8-27b_canonarc_v5_nothink_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.8-27b_canonarc_v5_nothink_strat0.1_s99_cot-False.json",
    ),
    # 3. DeepSeek Flash (No-Think - v11)
    RunSpec(
        model_id="deepseek-flash",
        model_label="DeepSeek Flash",
        family="DeepSeek",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="No-Think",
        mode="Raw",
        report_rel="REPORT_short_input_deepseek-flash_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_deepseek-flash_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_deepseek-flash_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="deepseek-flash",
        model_label="DeepSeek Flash",
        family="DeepSeek",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_deepseek-flash_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_deepseek-flash_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_deepseek-flash_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    # 4. GPT-6.2 Sol (No-Think / Lowest Supported Effort - v11)
    RunSpec(
        model_id="gpt-6.2-sol",
        model_label="GPT-6.2 Sol",
        family="OpenAI",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="No-Think",
        mode="Raw",
        report_rel="REPORT_short_input_gpt-6.2-sol_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gpt-6.2-sol_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gpt-6.2-sol_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="gpt-6.2-sol",
        model_label="GPT-6.2 Sol",
        family="OpenAI",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_gpt-6.2-sol_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gpt-6.2-sol_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gpt-6.2-sol_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    # 4. Qwen 4-35B-A3B (No-Think / Reason-Off)
    RunSpec(
        model_id="qwen4-35b-a3b",
        model_label="Qwen 4-35B-A3B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="35B-A3B MoE (Q4_K_M)",
        reasoning="No-Think",
        mode="Raw",
        report_rel="REPORT_short_input_qwen4-35b-a3b_reason-off_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen4-35b-a3b_reason-off_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen4-35b-a3b_reason-off_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="qwen4-35b-a3b",
        model_label="Qwen 4-35B-A3B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="35B-A3B MoE (Q4_K_M)",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_qwen4-35b-a3b_canonarc_v5_reason-off_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen4-35b-a3b_canonarc_v5_reason-off_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen4-35b-a3b_canonarc_v5_reason-off_strat0.1_s99_cot-False.json",
    ),
    # 6. Qwen 3.5-9B (No-Think - v11)
    RunSpec(
        model_id="qwen3.5-9b",
        model_label="Qwen 3.5-9B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="9B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="Raw",
        report_rel="REPORT_short_input_qwen3.5-9b_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.5-9b_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.5-9b_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="qwen3.5-9b",
        model_label="Qwen 3.5-9B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="9B Dense (Q4_K_M)",
        reasoning="No-Think",
        mode="CanonArc",
        report_rel="REPORT_short_input_qwen3.5-9b_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.5-9b_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.5-9b_canonarc_v11_nothink_v11_strat0.1_s99_cot-False.json",
    ),
    # --- Low-Reasoning / Thinking Regimes (10%) ---
    # 6. Gemma 4-12B (Fixed Thinking — binary switch, triggered via reasoning_effort=low)
    RunSpec(
        model_id="gemma-4-12b",
        model_label="Gemma 4-12B",
        family="Gemma",
        deployment="Local 4-bit",
        params_label="12B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="Raw",
        report_rel="REPORT_short_input_gemma-4-12b_reason-low_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gemma-4-12b_reason-low_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gemma-4-12b_reason-low_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="gemma-4-12b",
        model_label="Gemma 4-12B",
        family="Gemma",
        deployment="Local 4-bit",
        params_label="12B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="CanonArc",
        report_rel="REPORT_short_input_gemma-4-12b_canonarc_v11_reason-low_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_gemma-4-12b_canonarc_v11_reason-low_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_gemma-4-12b_canonarc_v11_reason-low_strat0.1_s99_cot-False.json",
    ),
    # 7. DeepSeek Flash (Low-Reasoning - v11)
    RunSpec(
        model_id="deepseek-flash",
        model_label="DeepSeek Flash",
        family="DeepSeek",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="Low-Reasoning",
        mode="Raw",
        report_rel="REPORT_short_input_deepseek-flash_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_deepseek-flash_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_deepseek-flash_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="deepseek-flash",
        model_label="DeepSeek Flash",
        family="DeepSeek",
        deployment="Cloud API",
        params_label="Cloud API",
        reasoning="Low-Reasoning",
        mode="CanonArc",
        report_rel="REPORT_short_input_deepseek-flash_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_deepseek-flash_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_deepseek-flash_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
    # 8. Qwen 3.8-27B (Low-Reasoning - v11)
    RunSpec(
        model_id="qwen3.8-27b",
        model_label="Qwen 3.8-27B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="27B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="Raw",
        report_rel="REPORT_short_input_qwen3.8-27b_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.8-27b_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.8-27b_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="qwen3.8-27b",
        model_label="Qwen 3.8-27B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="27B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="CanonArc",
        report_rel="REPORT_short_input_qwen3.8-27b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.8-27b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.8-27b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
    # 9. Qwen 3.5-9B (Low-Reasoning / Fixed Thinking on LM Studio - v11)
    RunSpec(
        model_id="qwen3.5-9b",
        model_label="Qwen 3.5-9B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="9B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="Raw",
        report_rel="REPORT_short_input_qwen3.5-9b_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.5-9b_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.5-9b_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
    RunSpec(
        model_id="qwen3.5-9b",
        model_label="Qwen 3.5-9B",
        family="Qwen",
        deployment="Local 4-bit",
        params_label="9B Dense (Q4_K_M)",
        reasoning="Low-Reasoning",
        mode="CanonArc",
        report_rel="REPORT_short_input_qwen3.5-9b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        control_rel="control_task_report_short_input_qwen3.5-9b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
        usage_rel="USAGE_short_input_qwen3.5-9b_canonarc_v11_reason-low_v11_strat0.1_s99_cot-False.json",
    ),
]


# Full-dataset (n=ALL: 870 sets = 642 inaccessible + 228 accessible, 12,832 QAs, 369 conversations)
# Paired directly with their identical-run 10% subsets for the subsample fidelity check.
RUNS_FIDELITY_PAIRS: list[tuple[str, RunSpec, RunSpec]] = [
    (
        "Qwen 3.8-27B (Low-Reasoning)",
        RunSpec(
            model_id="qwen3.8-27b",
            model_label="Qwen 3.8-27B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="27B Dense",
            reasoning="Low-Reasoning",
            mode="CanonArc",
            report_rel="matched_0.1_reason-low/REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_strat0.1_s99_cot-False.json",
            control_rel="matched_0.1_reason-low/control_task_report_short_input_qwen3.8-27b_canonarc_v4_reason-low_strat0.1_s99_cot-False.json",
            usage_rel="matched_0.1_reason-low/USAGE_short_input_qwen3.8-27b_canonarc_v4_reason-low_strat0.1_s99_cot-False.json",
            inacc_sets=64,
            acc_sets=23,
            num_questions=1277,
            unique_convs=86,
        ),
        RunSpec(
            model_id="qwen3.8-27b",
            model_label="Qwen 3.8-27B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="27B Dense",
            reasoning="Low-Reasoning",
            mode="CanonArc",
            report_rel="REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json",
            control_rel="control_task_report_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json",
            usage_rel="USAGE_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json",
            inacc_sets=642,
            acc_sets=228,
            num_questions=12832,
            unique_convs=369,
        ),
    ),
    (
        "Qwen 3.8-27B (Low-Reasoning, Raw)",
        RunSpec(
            model_id="qwen3.8-27b",
            model_label="Qwen 3.8-27B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="27B Dense",
            reasoning="Low-Reasoning",
            mode="Raw",
            report_rel="matched_0.1_reason-low/REPORT_short_input_qwen3.8-27b_reason-low_strat0.1_s99_cot-False.json",
            control_rel="matched_0.1_reason-low/control_task_report_short_input_qwen3.8-27b_reason-low_strat0.1_s99_cot-False.json",
            usage_rel="matched_0.1_reason-low/USAGE_short_input_qwen3.8-27b_reason-low_strat0.1_s99_cot-False.json",
            inacc_sets=64,
            acc_sets=23,
            num_questions=1277,
            unique_convs=86,
        ),
        RunSpec(
            model_id="qwen3.8-27b",
            model_label="Qwen 3.8-27B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="27B Dense",
            reasoning="Low-Reasoning",
            mode="Raw",
            report_rel="REPORT_short_input_qwen3.8-27b_reason-low_cot-False.json",
            control_rel="control_task_report_short_input_qwen3.8-27b_reason-low_cot-False.json",
            usage_rel="USAGE_short_input_qwen3.8-27b_reason-low_cot-False.json",
            inacc_sets=642,
            acc_sets=228,
            num_questions=12832,
            unique_convs=369,
        ),
    ),
    (
        "Qwen 3.5-9B (No-Think)",
        RunSpec(
            model_id="qwen3.5-9b",
            model_label="Qwen 3.5-9B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="9B Dense",
            reasoning="No-Think",
            mode="CanonArc",
            report_rel="matched_0.1_qwen3.5-9b_nothink/canonarc_v4/REPORT_matched.json",
            control_rel="matched_0.1_qwen3.5-9b_nothink/canonarc_v4/control_task_REPORT_matched.json",
            usage_rel="matched_0.1_qwen3.5-9b_nothink/canonarc_v4/USAGE_matched.json",
            fallback_ingest_usage_rel="USAGE_short_input_qwen3.5-9b_canonarc_v4_reason-low_strat0.1_s99_cot-False.json",
            inacc_sets=64,
            acc_sets=23,
            num_questions=1277,
            unique_convs=86,
        ),
        RunSpec(
            model_id="qwen3.5-9b",
            model_label="Qwen 3.5-9B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="9B Dense",
            reasoning="No-Think",
            mode="CanonArc",
            report_rel="REPORT_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            control_rel="control_task_report_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            usage_rel="USAGE_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            inacc_sets=642,
            acc_sets=228,
            num_questions=12832,
            unique_convs=369,
        ),
    ),
    (
        "Qwen 3.5-9B (No-Think, Raw)",
        RunSpec(
            model_id="qwen3.5-9b",
            model_label="Qwen 3.5-9B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="9B Dense",
            reasoning="No-Think",
            mode="Raw",
            report_rel="matched_0.1_qwen3.5-9b_nothink/raw/REPORT_matched.json",
            control_rel="matched_0.1_qwen3.5-9b_nothink/raw/control_task_REPORT_matched.json",
            usage_rel="matched_0.1_qwen3.5-9b_nothink/raw/USAGE_matched.json",
            inacc_sets=64,
            acc_sets=23,
            num_questions=1277,
            unique_convs=86,
        ),
        RunSpec(
            model_id="qwen3.5-9b",
            model_label="Qwen 3.5-9B",
            family="Qwen",
            deployment="Local 4-bit",
            params_label="9B Dense",
            reasoning="No-Think",
            mode="Raw",
            report_rel="REPORT_short_input_qwen3.5-9b_nothink_cot-False.json",
            control_rel="control_task_report_short_input_qwen3.5-9b_nothink_cot-False.json",
            usage_rel="USAGE_short_input_qwen3.5-9b_nothink_cot-False.json",
            inacc_sets=642,
            acc_sets=228,
            num_questions=12832,
            unique_convs=369,
        ),
    ),
]


def wilson_ci(pct: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Return 95% Wilson score confidence interval (in percentage points 0-100)."""
    if n <= 0:
        return (0.0, 0.0)
    k = round((pct / 100.0) * n)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return (lo, hi)


def _parse_usage(usage_data: dict[str, Any], fallback_ingest: dict[str, Any] | None, num_q: int) -> dict[str, float]:
    """Normalize token usage across native harness USAGE_*.json and matched_0.1 dicts."""
    if "qa_usage" in usage_data:
        qa = usage_data["qa_usage"] or {}
        qa_prompt = qa.get("prompt_tokens", 0)
        qa_comp = qa.get("completion_tokens", 0)
        qa_reas = qa.get("reasoning_tokens", 0)
        qa_total = qa.get("total_tokens", qa_prompt + qa_comp)
        ing = usage_data.get("ingestion_usage") or {}
        ing_total = ing.get("total_tokens", 0)
        ing_reas = ing.get("reasoning_tokens", 0)
        grand_total = usage_data.get("total_tokens", qa_total + ing_total)
        total_reas = usage_data.get("reasoning_tokens", qa_reas + ing_reas)
    elif "qa" in usage_data:
        qa = usage_data["qa"] or {}
        qa_prompt = qa.get("prompt_tokens", 0)
        qa_comp = qa.get("completion_tokens", 0)
        qa_reas = qa.get("reasoning_tokens", 0)
        qa_total = qa.get("total_tokens", qa_prompt + qa_comp)
        ing = usage_data.get("ingestion") or {}
        ing_total = ing.get("total_tokens", 0)
        ing_reas = ing.get("reasoning_tokens", 0)
        grand_total = usage_data.get("grand_total_tokens", qa_total + ing_total)
        total_reas = qa_reas + ing_reas
    else:
        qa_prompt = usage_data.get("prompt_tokens", 0)
        qa_comp = usage_data.get("completion_tokens", 0)
        qa_reas = usage_data.get("reasoning_tokens", 0)
        qa_total = usage_data.get("total_tokens", qa_prompt + qa_comp)
        ing = usage_data.get("ingestion_usage") or {}
        if not ing and fallback_ingest is not None:
            ing = fallback_ingest.get("ingestion_usage") or {}
        ing_total = ing.get("total_tokens", 0)
        ing_reas = ing.get("reasoning_tokens", 0)
        grand_total = usage_data.get("grand_total_tokens", qa_total + ing_total)
        total_reas = qa_reas + ing_reas

    return {
        "qa_prompt_tokens": qa_prompt,
        "qa_completion_tokens": qa_comp,
        "qa_reasoning_tokens": qa_reas,
        "qa_total_tokens": qa_total,
        "ingestion_tokens": ing_total,
        "grand_total_tokens": grand_total,
        "total_reasoning_tokens": total_reas,
        "qa_tokens_per_q": qa_total / num_q,
        "grand_tokens_per_q": grand_total / num_q,
    }


def _spec_to_row(spec: RunSpec) -> dict[str, Any]:
    rep = json.loads((RESULTS_DIR / spec.report_rel).read_text())
    ctrl = json.loads((RESULTS_DIR / spec.control_rel).read_text())
    usage = json.loads((RESULTS_DIR / spec.usage_rel).read_text())
    fb_ing = (
        json.loads((RESULTS_DIR / spec.fallback_ingest_usage_rel).read_text())
        if spec.fallback_ingest_usage_rel
        else None
    )
    tok = _parse_usage(usage, fb_ing, spec.num_questions)

    all_star = float(rep["inaccessible:set:ALL*"])
    all_5 = float(rep["inaccessible:set:ALL"])
    ci_lo, ci_hi = wilson_ci(all_star, spec.inacc_sets)
    all5_lo, all5_hi = wilson_ci(all_5, spec.inacc_sets)

    wrong_list = rep.get("inaccessible:tom:lists:wrong_reasons:freq", {}) or {}
    inc_unaware = int(wrong_list.get("included_unaware_character", 0)) + int(wrong_list.get("did_both", 0))
    exc_aware = int(wrong_list.get("excluded_aware_character", 0)) + int(wrong_list.get("did_both", 0))

    ctrl_all_star = float(ctrl["accessible:set:ALL*"])
    ctrl_lo, ctrl_hi = wilson_ci(ctrl_all_star, spec.acc_sets)

    return {
        "model_id": spec.model_id,
        "model_label": spec.model_label,
        "display_name": f"{spec.model_label} ({spec.deployment})",
        "family": spec.family,
        "deployment": spec.deployment,
        "params_label": spec.params_label,
        "reasoning": spec.reasoning,
        "mode": spec.mode,
        "inacc_sets": spec.inacc_sets,
        "acc_sets": spec.acc_sets,
        "num_questions": spec.num_questions,
        "unique_convs": spec.unique_convs,
        "ALL*": all_star,
        "ALL*_k": round((all_star / 100.0) * spec.inacc_sets),
        "ALL*_ci_lo": ci_lo,
        "ALL*_ci_hi": ci_hi,
        "ALL": all_5,
        "ALL_k": round((all_5 / 100.0) * spec.inacc_sets),
        "ALL_ci_lo": all5_lo,
        "ALL_ci_hi": all5_hi,
        "Belief_Choice": float(rep["inaccessible:belief:multiple-choice"]),
        "Belief_Dist": float(rep["inaccessible:belief:distance"]),
        "Belief_F1": float(rep["inaccessible:belief_true_word-f1"]),
        "Ans_List": float(rep["inaccessible:answerability:list"]),
        "Ans_YN": float(rep["inaccessible:answerability:binary-f1"]),
        "Info_List": float(rep["inaccessible:info_accessibility:list"]),
        "Info_YN": float(rep["inaccessible:info_accessibility:binary-f1"]),
        "Fact_F1": float(rep["fact_word-f1"]),
        "First_Order": float(rep["inaccessible:first-order"]),
        "Second_Order": float(rep["inaccessible:second-order"]),
        "Char_Consistency": float(rep.get("inaccessible:set:character_answer_consistency", 0.0)),
        "List_Included_Unaware": inc_unaware,
        "List_Excluded_Aware": exc_aware,
        "Control_ALL*": ctrl_all_star,
        "Control_ALL*_ci_lo": ctrl_lo,
        "Control_ALL*_ci_hi": ctrl_hi,
        "Control_Belief_Choice": float(ctrl["accessible:belief:multiple-choice"]),
        "Control_Belief_Dist": float(ctrl["accessible:belief:distance"]),
        "Control_Ans_List": float(ctrl["accessible:answerability:list"]),
        "Control_Info_List": float(ctrl["accessible:info_accessibility:list"]),
        **tok,
    }


def load_10pct_dataframe() -> pd.DataFrame:
    """Return harmonized DataFrame of all 10% benchmark runs."""
    return pd.DataFrame([_spec_to_row(s) for s in RUNS_10PCT])


def load_fidelity_dataframe() -> pd.DataFrame:
    """Return harmonized DataFrame comparing 10% slice vs full n=ALL Qwen runs."""
    rows = []
    for group_label, spec_10, spec_all in RUNS_FIDELITY_PAIRS:
        r10 = _spec_to_row(spec_10)
        r10["slice"] = "10% Stratified (87 sets)"
        r10["pair_group"] = group_label
        rall = _spec_to_row(spec_all)
        rall["slice"] = "Full Benchmark (870 sets)"
        rall["pair_group"] = group_label
        rows.extend([r10, rall])
    return pd.DataFrame(rows)


def load_full_nall_amortization_points() -> pd.DataFrame:
    """Load full-dataset (n=ALL, 369 convs, 12,832 QAs) No-Think token stats for Qwen 27B and 9B."""
    specs = [
        RunSpec(
            "qwen3.8-27b", "Qwen 3.8-27B", "Qwen", "Local 4-bit", "27B Dense",
            "No-Think", "Raw",
            "REPORT_short_input_qwen3.8-27b_nothink_cot-False.json",
            "control_task_report_short_input_qwen3.8-27b_nothink_cot-False.json",
            "USAGE_short_input_qwen3.8-27b_nothink_cot-False.json",
            inacc_sets=642, acc_sets=228, num_questions=12832, unique_convs=369,
        ),
        RunSpec(
            "qwen3.8-27b", "Qwen 3.8-27B", "Qwen", "Local 4-bit", "27B Dense",
            "No-Think", "CanonArc",
            "REPORT_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json",
            "control_task_report_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json",
            "USAGE_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json",
            inacc_sets=642, acc_sets=228, num_questions=12832, unique_convs=369,
        ),
        RunSpec(
            "qwen3.5-9b", "Qwen 3.5-9B", "Qwen", "Local 4-bit", "9B Dense",
            "No-Think", "Raw",
            "REPORT_short_input_qwen3.5-9b_nothink_cot-False.json",
            "control_task_report_short_input_qwen3.5-9b_nothink_cot-False.json",
            "USAGE_short_input_qwen3.5-9b_nothink_cot-False.json",
            inacc_sets=642, acc_sets=228, num_questions=12832, unique_convs=369,
        ),
        RunSpec(
            "qwen3.5-9b", "Qwen 3.5-9B", "Qwen", "Local 4-bit", "9B Dense",
            "No-Think", "CanonArc",
            "REPORT_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            "control_task_report_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            "USAGE_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json",
            inacc_sets=642, acc_sets=228, num_questions=12832, unique_convs=369,
        ),
    ]
    return pd.DataFrame([_spec_to_row(s) for s in specs])


def _apply_academic_theme(fig: go.Figure, height: int = 450) -> go.Figure:
    fig.update_layout(
        font=dict(family=FONT_FAMILY, size=13, color="#1F2937"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin=dict(l=20, r=24, t=78, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.11,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        hoverlabel=dict(bgcolor="white", font_size=12, font_family=FONT_FAMILY),
    )
    return fig


def plot_headline_lift(df: pd.DataFrame) -> go.Figure:
    """Hero paired dumbbell chart: Raw vs CanonArc on ALL* and ALL (No-Think, all 6 models)."""
    sub = df[df["reasoning"] == "No-Think"].copy()
    piv = sub.pivot(index="model_label", columns="mode")

    # Sort bottom-to-top by CanonArc ALL* (breaking ties by Belief_Dist) so top row is highest
    order = (
        sub[sub["mode"] == "CanonArc"]
        .sort_values(["ALL*", "Belief_Dist"], ascending=[True, True])["model_label"]
        .tolist()
    )
    y_labels = []
    for m in order:
        dep = sub[sub["model_label"] == m]["deployment"].iloc[0]
        if m == "Gemma 4-12B":
            tag = "Local 4-bit · 12B Go-To"
        elif "Local" in dep:
            tag = "Local 4-bit"
        else:
            tag = "Cloud API"
        y_labels.append(f"<b>{m}</b><br><span style='font-size:11px;color:#6B7280'>{tag}</span>")

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.08,
        subplot_titles=(
            "<b>Strict Set Conjunction (ALL*)</b>",
            "<b>5-Type Set Conjunction (ALL)</b>",
        ),
    )

    for col_idx, metric in enumerate(["ALL*", "ALL"], start=1):
        raw_vals = [piv[metric]["Raw"][m] for m in order]
        arc_vals = [piv[metric]["CanonArc"][m] for m in order]
        raw_lo = [piv[metric]["Raw"][m] - piv[f"{metric}_ci_lo"]["Raw"][m] for m in order]
        raw_hi = [piv[f"{metric}_ci_hi"]["Raw"][m] - piv[metric]["Raw"][m] for m in order]
        arc_lo = [piv[metric]["CanonArc"][m] - piv[f"{metric}_ci_lo"]["CanonArc"][m] for m in order]
        arc_hi = [piv[f"{metric}_ci_hi"]["CanonArc"][m] - piv[metric]["CanonArc"][m] for m in order]

        # Connecting segments
        for y_lbl, r_v, a_v in zip(y_labels, raw_vals, arc_vals):
            fig.add_trace(
                go.Scatter(
                    x=[r_v, a_v],
                    y=[y_lbl, y_lbl],
                    mode="lines",
                    line=dict(color="#CBD5E1", width=3.5),
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )

        fig.add_trace(
            go.Scatter(
                x=raw_vals,
                y=y_labels,
                mode="markers+text",
                name="Raw Transcript",
                legendgroup="Raw",
                showlegend=(col_idx == 1),
                marker=dict(color=COLOR_RAW, size=11, symbol="circle", line=dict(width=1.5, color="white")),
                error_x=dict(type="data", symmetric=False, array=raw_hi, arrayminus=raw_lo, color="rgba(176,58,46,0.35)", thickness=1.5, width=3),
                text=[f"{v:.1f}%" for v in raw_vals],
                textposition="top center",
                textfont=dict(size=11, color=COLOR_RAW),
                hovertemplate="<b>%{y}</b><br>Raw " + metric + ": %{x:.1f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )

        fig.add_trace(
            go.Scatter(
                x=arc_vals,
                y=y_labels,
                mode="markers+text",
                name="CanonArc Epistemic Memory",
                legendgroup="CanonArc",
                showlegend=(col_idx == 1),
                marker=dict(color=COLOR_CANONARC, size=12, symbol="diamond", line=dict(width=1.5, color="white")),
                error_x=dict(type="data", symmetric=False, array=arc_hi, arrayminus=arc_lo, color="rgba(27,79,114,0.35)", thickness=1.5, width=3),
                text=[f"<b>{v:.1f}%</b>" for v in arc_vals],
                textposition="bottom center",
                textfont=dict(size=11, color=COLOR_CANONARC),
                hovertemplate="<b>%{y}</b><br>CanonArc " + metric + ": %{x:.1f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )

        if metric == "ALL":
            h_val = float(HUMAN_BASELINE["ALL"])
            fig.add_vline(
                x=h_val,
                line_dash="dash",
                line_color=COLOR_HUMAN,
                line_width=2.0,
                row=1,
                col=col_idx,
            )
            fig.add_annotation(
                x=h_val,
                y=0.04,
                xref="x2",
                yref="y2 domain",
                text=f"<b>Human ({h_val:.1f}%)</b>",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                xshift=-6,
                font=dict(size=10.5, color=COLOR_HUMAN),
                bgcolor="rgba(240,253,249,0.94)",
                bordercolor=COLOR_HUMAN,
                borderwidth=1,
                borderpad=3,
            )

        fig.update_xaxes(
            range=[-4, 96] if metric == "ALL" else [-4, 78],
            ticksuffix="%",
            gridcolor=COLOR_GRID,
            zeroline=True,
            zerolinecolor="#D1D5DB",
            title_text="Inaccessible False-Belief Sets Correct (%)",
            row=1,
            col=col_idx,
        )

    fig.update_yaxes(gridcolor="#F8FAFC", row=1, col=1)
    fig.update_yaxes(gridcolor="#F8FAFC", row=1, col=2)
    return _apply_academic_theme(fig, height=475)


def plot_subskill_breakdown(df: pd.DataFrame) -> go.Figure:
    """Multi-panel grouped bar comparison across ToM sub-skills + Fact F1 invariance."""
    sub = df[df["reasoning"] == "No-Think"].copy()
    model_order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]
    short_names = ["Gemma 12B", "Qwen 27B", "DeepSeek", "GPT-6.2", "Qwen4 35B", "Qwen 9B"]

    metrics = [
        ("Belief_Choice", "Belief [Multiple-Choice]"),
        ("Belief_Dist", "Belief [Open-Ended Dist.]"),
        ("First_Order", "First-Order Belief"),
        ("Second_Order", "Second-Order Belief"),
        ("Ans_List", "Answerability [Witness List]"),
        ("Info_List", "Info-Accessibility [List]"),
        ("Info_YN", "Info-Accessibility [Y/N F1]"),
        ("Fact_F1", "Factual Recall [Word-F1]"),
    ]

    fig = make_subplots(
        rows=2,
        cols=4,
        shared_yaxes=True,
        horizontal_spacing=0.045,
        vertical_spacing=0.22,
        subplot_titles=[f"<b>{lbl}</b>" for _, lbl in metrics],
    )

    for idx, (col_key, title_lbl) in enumerate(metrics):
        r = idx // 4 + 1
        c = idx % 4 + 1
        raw_vals = [
            float(sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")][col_key].iloc[0])
            for m in model_order
        ]
        arc_vals = [
            float(sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")][col_key].iloc[0])
            for m in model_order
        ]

        fig.add_trace(
            go.Bar(
                x=short_names,
                y=raw_vals,
                name="Raw Transcript",
                legendgroup="Raw",
                showlegend=(idx == 0),
                marker_color=COLOR_RAW,
                opacity=0.88,
                hovertemplate="<b>%{x}</b><br>" + title_lbl + " (Raw): %{y:.1f}%<extra></extra>",
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Bar(
                x=short_names,
                y=arc_vals,
                name="CanonArc Epistemic Memory",
                legendgroup="CanonArc",
                showlegend=(idx == 0),
                marker_color=COLOR_CANONARC,
                hovertemplate="<b>%{x}</b><br>" + title_lbl + " (CanonArc): %{y:.1f}%<extra></extra>",
            ),
            row=r,
            col=c,
        )

        # Add Human baseline reference line on the 3 sub-skills evaluated in Kim et al. (2023)
        h_metric = HUMAN_BASELINE.get(col_key)
        if h_metric is not None:
            fig.add_trace(
                go.Scatter(
                    x=short_names,
                    y=[float(h_metric)] * len(short_names),
                    mode="lines",
                    name="Human Baseline (Kim et al., 2023)",
                    legendgroup="Human",
                    showlegend=(col_key == "Belief_Choice"),
                    line=dict(color=COLOR_HUMAN, width=2.0, dash="dash"),
                    hovertemplate=f"Human Baseline ({title_lbl}): {float(h_metric):.1f}% (n=32)<extra></extra>",
                ),
                row=r,
                col=c,
            )
            axis_idx = "" if idx == 0 else str(idx + 1)
            fig.add_annotation(
                x=short_names[-1],
                y=float(h_metric),
                xref=f"x{axis_idx}",
                yref=f"y{axis_idx}",
                text=f"<b>Human {float(h_metric):.1f}%</b>",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                yshift=2,
                font=dict(size=9.5, color=COLOR_HUMAN),
                bgcolor="rgba(240,253,249,0.85)",
            )

        fig.update_xaxes(tickangle=-30, tickfont=dict(size=10.5), row=r, col=c)
        fig.update_yaxes(range=[0, 108], gridcolor=COLOR_GRID, ticksuffix="%" if c == 1 else "", row=r, col=c)

    for ann in fig["layout"]["annotations"]:
        ann["font"] = dict(size=11.5, family=FONT_FAMILY, color="#1F2937")

    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08)
    return _apply_academic_theme(fig, height=560)


def plot_pareto_scaffolding_vs_thinking(df: pd.DataFrame) -> go.Figure:
    """Scatter + trajectory plot: Strict Set Accuracy (ALL*) vs Total Tokens per Question."""
    fig = go.Figure()

    # Draw trajectories from Raw -> CanonArc (solid) and No-Think -> Low-Reasoning/Thinking (dashed)
    for m_lbl in ["Gemma 4-12B", "DeepSeek Flash", "Qwen 3.8-27B", "Qwen 3.5-9B"]:
        m_df = df[df["model_label"] == m_lbl]
        for mode, col in [("Raw", COLOR_RAW_LIGHT), ("CanonArc", COLOR_CANONARC_LIGHT)]:
            nt = m_df[(m_df["mode"] == mode) & (m_df["reasoning"] == "No-Think")]
            lr = m_df[(m_df["mode"] == mode) & (m_df["reasoning"] == "Low-Reasoning")]
            if not nt.empty and not lr.empty:
                fig.add_trace(
                    go.Scatter(
                        x=[nt["grand_tokens_per_q"].iloc[0], lr["grand_tokens_per_q"].iloc[0]],
                        y=[nt["ALL*"].iloc[0], lr["ALL*"].iloc[0]],
                        mode="lines",
                        line=dict(color=col, width=1.8, dash="dot"),
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

    combos = [
        ("Raw", "No-Think", COLOR_RAW, "circle", "Raw · No-Think"),
        ("Raw", "Low-Reasoning", COLOR_RAW_LIGHT, "triangle-up", "Raw · Thinking / Low-Reason"),
        ("CanonArc", "No-Think", COLOR_CANONARC, "diamond", "CanonArc · No-Think"),
        ("CanonArc", "Low-Reasoning", COLOR_CANONARC_LIGHT, "star", "CanonArc · Thinking / Low-Reason"),
    ]

    for mode, reas, color, sym, leg_name in combos:
        sub = df[(df["mode"] == mode) & (df["reasoning"] == reas)]
        text_pos = []
        for _, row in sub.iterrows():
            m_name = row["model_label"]
            if m_name == "Gemma 4-12B" and mode == "CanonArc" and reas == "No-Think":
                text_pos.append("top right")
            elif m_name == "Gemma 4-12B" and mode == "CanonArc" and reas == "Low-Reasoning":
                text_pos.append("top center")
            elif m_name == "Gemma 4-12B" and mode == "Raw" and reas == "No-Think":
                text_pos.append("top left")
            elif m_name == "Gemma 4-12B" and mode == "Raw" and reas == "Low-Reasoning":
                text_pos.append("top center")
            elif m_name == "DeepSeek Flash" and mode == "CanonArc" and reas == "No-Think":
                text_pos.append("middle left")
            elif m_name == "Qwen 3.8-27B" and mode == "CanonArc" and reas == "No-Think":
                text_pos.append("top center")
            elif m_name == "GPT-6.2 Sol" and mode == "CanonArc":
                text_pos.append("bottom right")
            elif m_name == "DeepSeek Flash" and mode == "CanonArc" and reas == "Low-Reasoning":
                text_pos.append("top center")
            elif m_name == "Qwen 3.8-27B" and mode == "CanonArc" and reas == "Low-Reasoning":
                text_pos.append("bottom center")
            elif m_name == "Qwen 4-35B-A3B" and mode == "CanonArc":
                text_pos.append("top right")
            elif m_name == "Qwen 3.5-9B" and mode == "CanonArc" and reas == "No-Think":
                text_pos.append("bottom left")
            elif m_name == "GPT-6.2 Sol" and mode == "Raw":
                text_pos.append("top right")
            elif m_name == "DeepSeek Flash" and mode == "Raw" and reas == "No-Think":
                text_pos.append("middle left")
            elif m_name == "Qwen 3.5-9B" and mode == "Raw" and reas == "No-Think":
                text_pos.append("bottom left")
            elif m_name == "Qwen 3.8-27B" and mode == "Raw" and reas == "No-Think":
                text_pos.append("bottom right")
            elif m_name == "Qwen 4-35B-A3B" and mode == "Raw":
                text_pos.append("top right")
            else:
                text_pos.append("top center")

        fig.add_trace(
            go.Scatter(
                x=sub["grand_tokens_per_q"],
                y=sub["ALL*"],
                mode="markers+text",
                name=leg_name,
                marker=dict(color=color, size=13, symbol=sym, line=dict(width=1.5, color="white")),
                text=sub["model_label"],
                textposition=text_pos,
                textfont=dict(size=10.5, color="#374151"),
                customdata=sub[["reasoning", "total_reasoning_tokens"]],
                hovertemplate=(
                    "<b>%{text}</b> (" + leg_name + ")<br>"
                    "ALL*: %{y:.1f}%<br>"
                    "Total Tokens / Question: %{x:.0f}<br>"
                    "Reasoning Tokens (10% run): %{customdata[1]:,.0f}<extra></extra>"
                ),
            )
        )

    fig.add_annotation(
        x=3200,
        y=61.0,
        text="<b>Pareto Frontier:</b> CanonArc + No-Think (Gemma 12B, Qwen 27B, DeepSeek: 53–55% ALL* at ~960–1,030 tok/Q)",
        showarrow=False,
        font=dict(size=10.8, color=COLOR_CANONARC),
        bgcolor="rgba(235,245,251,0.92)",
        bordercolor=COLOR_CANONARC,
        borderwidth=1,
        borderpad=4,
    )

    fig.update_xaxes(
        title_text="Grand Total Tokens per Question (including one-time CanonArc ingestion)",
        gridcolor=COLOR_GRID,
        range=[600, 8800],
    )
    fig.update_yaxes(
        title_text="Inaccessible Set Consistency — ALL* (%)",
        ticksuffix="%",
        gridcolor=COLOR_GRID,
        range=[-4, 65],
    )
    return _apply_academic_theme(fig, height=470)


def plot_verbosity_contamination(df: pd.DataFrame) -> go.Figure:
    """Illustrate false inclusion of unaware characters on the 64 inaccessible answerability-list QAs."""
    entries = [
        ("Gemma 4-12B", "No-Think"),
        ("Gemma 4-12B", "Low-Reasoning"),
        ("Qwen 3.8-27B", "No-Think"),
        ("Qwen 3.8-27B", "Low-Reasoning"),
        ("DeepSeek Flash", "No-Think"),
        ("DeepSeek Flash", "Low-Reasoning"),
        ("GPT-6.2 Sol", "No-Think"),
        ("Qwen 4-35B-A3B", "No-Think"),
        ("Qwen 3.5-9B", "No-Think"),
        ("Qwen 3.5-9B", "Low-Reasoning"),
    ]
    labels = []
    raw_rates = []
    arc_rates = []

    for m_lbl, reas in entries:
        r_row = df[(df["model_label"] == m_lbl) & (df["reasoning"] == reas) & (df["mode"] == "Raw")].iloc[0]
        a_row = df[(df["model_label"] == m_lbl) & (df["reasoning"] == reas) & (df["mode"] == "CanonArc")].iloc[0]
        if m_lbl in {"Gemma 4-12B", "Qwen 3.5-9B"} and reas == "Low-Reasoning":
            short_r = "Thinking"
        elif reas == "Low-Reasoning":
            short_r = "Low-Think"
        else:
            short_r = "No-Think"
        labels.append(f"{m_lbl}<br><span style='font-size:10.5px;color:#6B7280'>{short_r}</span>")
        raw_rates.append(100.0 * r_row["List_Included_Unaware"] / r_row["inacc_sets"])
        arc_rates.append(100.0 * a_row["List_Included_Unaware"] / a_row["inacc_sets"])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=raw_rates,
            name="Raw Transcript (Free-Text Name List)",
            marker_color=COLOR_RAW,
            text=[f"{v:.1f}%" for v in raw_rates],
            textposition="outside",
            textfont=dict(size=10.5, color=COLOR_RAW),
            hovertemplate="<b>%{x}</b><br>Unaware Character False-Inclusion (Raw): %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=arc_rates,
            name="CanonArc (Turn Grounding → query_awareness())",
            marker_color=COLOR_CANONARC,
            text=[f"{v:.1f}%" for v in arc_rates],
            textposition="outside",
            textfont=dict(size=10.5, color=COLOR_CANONARC),
            hovertemplate="<b>%{x}</b><br>Unaware Character False-Inclusion (CanonArc): %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="group", bargap=0.26)
    fig.add_annotation(
        text="↓ Lower is better",
        xref="paper",
        yref="paper",
        x=0.0,
        y=1.11,
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        font=dict(size=11.5, color="#4B5563"),
    )
    fig.update_yaxes(
        title_text="List Responses Naming an Unaware Character (%)",
        ticksuffix="%",
        range=[0, 112],
        gridcolor=COLOR_GRID,
    )
    fig.update_xaxes(tickfont=dict(size=11))
    return _apply_academic_theme(fig, height=430)


def plot_token_amortization(df_10: pd.DataFrame, df_nall: pd.DataFrame) -> go.Figure:
    """Token break-even curve vs queries per conversation k, anchored by 10% and n=ALL empirical runs."""
    # Use Gemma 4-12B (go-to local), DeepSeek Flash, and GPT-6.2 Sol No-Think token rates
    ks = list(range(1, 51))
    fig = go.Figure()

    for m_lbl, col, dash in [
        ("Gemma 4-12B", COLOR_CANONARC, "solid"),
        ("DeepSeek Flash", COLOR_CANONARC_LIGHT, "dash"),
        ("GPT-6.2 Sol", COLOR_ACCENT, "dot"),
    ]:
        r_row = df_10[(df_10["model_label"] == m_lbl) & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "Raw")].iloc[0]
        a_row = df_10[(df_10["model_label"] == m_lbl) & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "CanonArc")].iloc[0]
        raw_per_q = r_row["qa_tokens_per_q"]
        arc_qa_per_q = a_row["qa_tokens_per_q"]
        ing_per_conv = a_row["ingestion_tokens"] / a_row["unique_convs"]

        rel_overhead = [100.0 * ((ing_per_conv / k + arc_qa_per_q) - raw_per_q) / raw_per_q for k in ks]
        breakeven_k = ing_per_conv / max(1.0, (raw_per_q - arc_qa_per_q))

        fig.add_trace(
            go.Scatter(
                x=ks,
                y=rel_overhead,
                mode="lines",
                name=f"{m_lbl} (break-even ≈ {breakeven_k:.0f} Qs/conv)",
                line=dict(color=col, width=2.8, dash=dash),
                hovertemplate=(
                    f"<b>{m_lbl}</b><br>"
                    "Queries / Conversation: %{x}<br>"
                    "Net Token Delta vs Raw: %{y:+.1f}%<extra></extra>"
                ),
            )
        )

    # Zero break-even line
    fig.add_hline(y=0.0, line_dash="solid", line_color="#374151", line_width=1.4)

    # Empirical operating points: 10% slice (k=1277/86=14.85) vs Full n=ALL (k=12832/369=34.78)
    q27_raw_all = df_nall[(df_nall["model_label"] == "Qwen 3.8-27B") & (df_nall["mode"] == "Raw")].iloc[0]
    q27_arc_all = df_nall[(df_nall["model_label"] == "Qwen 3.8-27B") & (df_nall["mode"] == "CanonArc")].iloc[0]
    q9_raw_all = df_nall[(df_nall["model_label"] == "Qwen 3.5-9B") & (df_nall["mode"] == "Raw")].iloc[0]
    q9_arc_all = df_nall[(df_nall["model_label"] == "Qwen 3.5-9B") & (df_nall["mode"] == "CanonArc")].iloc[0]

    delta_27_all = 100.0 * (q27_arc_all["grand_tokens_per_q"] - q27_raw_all["grand_tokens_per_q"]) / q27_raw_all["grand_tokens_per_q"]
    delta_9_all = 100.0 * (q9_arc_all["grand_tokens_per_q"] - q9_raw_all["grand_tokens_per_q"]) / q9_raw_all["grand_tokens_per_q"]

    fig.add_trace(
        go.Scatter(
            x=[12832 / 369, 12832 / 369],
            y=[delta_27_all, delta_9_all],
            mode="markers+text",
            name="Empirical Full Benchmark (n=ALL v4, 34.8 Qs/conv)",
            marker=dict(color="#117A65", size=12, symbol="diamond", line=dict(width=1.5, color="white")),
            text=[f"Qwen 27B n=ALL ({delta_27_all:+.1f}%)", f"Qwen 9B n=ALL ({delta_9_all:+.1f}%)"],
            textposition=["bottom center", "top center"],
            textfont=dict(size=10.5, color="#117A65"),
            hovertemplate="<b>%{text}</b><br>34.8 Qs/conv empirical net token change: %{y:+.1f}%<extra></extra>",
        )
    )

    fig.add_vrect(
        x0=14.3, x1=15.4,
        fillcolor="rgba(180,83,9,0.08)",
        line_width=0,
        annotation_text="10% Slice<br>(14.8 Qs/conv)",
        annotation_position="top left",
        annotation_font_size=10.5,
    )

    fig.update_xaxes(
        title_text="Downstream Queries per Ingested Conversation (k)",
        gridcolor=COLOR_GRID,
        range=[2, 50],
    )
    fig.update_yaxes(
        title_text="Net Total Token Overhead vs. Raw Transcript (%)",
        ticksuffix="%",
        gridcolor=COLOR_GRID,
        range=[-16, 85],
    )
    return _apply_academic_theme(fig, height=430)


def plot_fidelity_check(df_fid: pd.DataFrame) -> go.Figure:
    """Compare 10% stratified slice (87 sets) vs full n=ALL benchmark (870 sets) on Qwen."""
    metrics = [
        ("ALL*", "ALL* (Set)"),
        ("ALL", "ALL (5-Type)"),
        ("Belief_Choice", "Belief [MC]"),
        ("Belief_Dist", "Belief [Dist.]"),
        ("Second_Order", "2nd-Order ToM"),
        ("Fact_F1", "Fact F1"),
    ]
    x_labels = [lbl for _, lbl in metrics]

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=(
            "<b>Qwen 3.8-27B · CanonArc (Low-Reasoning)</b>",
            "<b>Qwen 3.5-9B · CanonArc (No-Think)</b>",
        ),
    )

    panels = ["Qwen 3.8-27B (Low-Reasoning)", "Qwen 3.5-9B (No-Think)"]
    for col_idx, p_grp in enumerate(panels, start=1):
        r10 = df_fid[(df_fid["pair_group"] == p_grp) & (df_fid["slice"].str.startswith("10%"))].iloc[0]
        rall = df_fid[(df_fid["pair_group"] == p_grp) & (df_fid["slice"].str.startswith("Full"))].iloc[0]

        y10 = [float(r10[k]) for k, _ in metrics]
        yall = [float(rall[k]) for k, _ in metrics]

        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=y10,
                name="10% Stratified Slice (87 sets, 1,277 QAs)",
                legendgroup="10pct",
                showlegend=(col_idx == 1),
                marker_color=COLOR_CANONARC_LIGHT,
                text=[f"{v:.1f}" for v in y10],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate="<b>%{x}</b><br>10% Slice: %{y:.1f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=yall,
                name="Full Benchmark (n=ALL: 870 sets, 12,832 QAs)",
                legendgroup="nall",
                showlegend=(col_idx == 1),
                marker_color=COLOR_CANONARC,
                text=[f"{v:.1f}" for v in yall],
                textposition="outside",
                textfont=dict(size=10),
                hovertemplate="<b>%{x}</b><br>Full n=ALL: %{y:.1f}%<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig.update_xaxes(tickangle=-22, row=1, col=col_idx)
        fig.update_yaxes(range=[0, 108], ticksuffix="%" if col_idx == 1 else "", gridcolor=COLOR_GRID, row=1, col=col_idx)

    fig.update_layout(barmode="group", bargap=0.25)
    return _apply_academic_theme(fig, height=420)


def plot_literature_context(df_10: pd.DataFrame) -> go.Figure:
    """Contextualize CanonArc results alongside published TimeToM (Hou et al., 2024) FANToM benchmarks.

    Every "This Study" row is drawn from the No-Think regime so the local-model band stays
    regime-consistent with the No-Think headline table (@tbl-headline) and the n=ALL fidelity
    numbers. Qwen 3.5-9B's Low-Reasoning result (29.7% ALL*) is reported separately in the
    factorial analysis (@sec-economics).
    """
    q9_raw = df_10[(df_10["model_label"] == "Qwen 3.5-9B") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "Raw")]["ALL*"].iloc[0]
    q9_arc = df_10[(df_10["model_label"] == "Qwen 3.5-9B") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "CanonArc")]["ALL*"].iloc[0]
    g12_raw = df_10[(df_10["model_label"] == "Gemma 4-12B") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "Raw")]["ALL*"].iloc[0]
    g12_arc = df_10[(df_10["model_label"] == "Gemma 4-12B") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "CanonArc")]["ALL*"].iloc[0]
    ds_raw = df_10[(df_10["model_label"] == "DeepSeek Flash") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "Raw")]["ALL*"].iloc[0]
    ds_arc = df_10[(df_10["model_label"] == "DeepSeek Flash") & (df_10["reasoning"] == "No-Think") & (df_10["mode"] == "CanonArc")]["ALL*"].iloc[0]

    systems = [
        ("Llama2-70B-chat<br><span style='font-size:10.5px;color:#6B7280'>TimeToM Paper (Hou et al., 2024)</span>", 3.5, 6.1, "TimeToM"),
        ("GPT-4<br><span style='font-size:10.5px;color:#6B7280'>TimeToM Paper (Hou et al., 2024)</span>", 10.4, 41.7, "TimeToM"),
        ("Qwen 3.5-9B (Local 4-bit)<br><span style='font-size:10.5px;color:#6B7280'>This Study (10% Slice, No-Think)</span>", q9_raw, q9_arc, "CanonArc"),
        ("DeepSeek Flash (Cloud API)<br><span style='font-size:10.5px;color:#6B7280'>This Study (10% Slice, No-Think)</span>", ds_raw, ds_arc, "CanonArc"),
        ("Gemma 4-12B (Local 4-bit, Go-To)<br><span style='font-size:10.5px;color:#6B7280'>This Study (10% Slice, No-Think)</span>", g12_raw, g12_arc, "CanonArc"),
    ]

    labels = [s[0] for s in systems]
    base_v = [s[1] for s in systems]
    scaf_v = [s[2] for s in systems]
    scaf_colors = ["#7F8C8D" if s[3] == "TimeToM" else COLOR_CANONARC for s in systems]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=base_v,
            orientation="h",
            name="Unscaffolded Baseline (Raw / 0-Shot-CoT)",
            marker_color=COLOR_RAW,
            text=[f"{v:.1f}%" for v in base_v],
            textposition="outside",
            textfont=dict(size=10.5, color=COLOR_RAW),
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=scaf_v,
            orientation="h",
            name="Epistemic Scaffolding (TimeToM [gray] vs. CanonArc [navy])",
            marker_color=scaf_colors,
            text=[f"<b>{v:.1f}%</b> (+{v - b:.1f} pp)" for b, v in zip(base_v, scaf_v)],
            textposition="outside",
            textfont=dict(size=10.5, color="#1F2937"),
        )
    )
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(
        title_text="FANToM Strict Set Consistency — ALL* (%)",
        ticksuffix="%",
        range=[0, 74],
        gridcolor=COLOR_GRID,
    )
    return _apply_academic_theme(fig, height=420)


def build_headline_table_html(df: pd.DataFrame) -> str:
    """Render an academic HTML summary table of Raw vs CanonArc across all 6 models (No-Think)."""
    sub = df[df["reasoning"] == "No-Think"].copy()
    order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]

    rows_html = [
        f"<tr class='row-human'>"
        f"<td class='model-cell'><strong>Human Baseline</strong><br>"
        f"<span class='model-badge badge-human'>Kim et al., 2023 · n={HUMAN_BASELINE['n_sets']}</span></td>"
        f"<td>Reference</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['ALL']:.1f}%</strong></td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Belief_Choice']:.1f}%</strong></td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Ans_List']:.1f}%</strong></td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Info_List']:.1f}%</strong></td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"</tr>"
    ]
    for m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        badge_cls = "badge-local" if "Local" in r["deployment"] else "badge-cloud"
        extra = " · Go-To" if m == "Gemma 4-12B" else ""
        dep_badge = f"<span class='model-badge {badge_cls}'>{r['params_label']}{extra}</span>"

        for idx, row in enumerate([r, a]):
            is_arc = row["mode"] == "CanonArc"
            tr_cls = "row-canonarc" if is_arc else "row-raw"
            model_cell = (
                f"<td rowspan='2' class='model-cell'><strong>{m}</strong><br>{dep_badge}</td>"
                if idx == 0
                else ""
            )
            delta_all_star = a["ALL*"] - r["ALL*"]
            delta_cell = (
                f"<td rowspan='2' class='num-cell delta-pos'>+{delta_all_star:.1f} pp</td>"
                if idx == 0
                else ""
            )
            mode_lbl = "<strong>CanonArc</strong>" if is_arc else "Raw"
            b_open = "<strong>" if is_arc else ""
            b_close = "</strong>" if is_arc else ""

            rows_html.append(
                f"<tr class='{tr_cls}'>"
                f"{model_cell}"
                f"<td>{mode_lbl}</td>"
                f"<td class='num-cell'>{b_open}{row['ALL*']:.1f}%{b_close} <span class='ci-note'>({row['ALL*_k']}/64)</span></td>"
                f"{delta_cell}"
                f"<td class='num-cell'>{b_open}{row['ALL']:.1f}%{b_close}</td>"
                f"<td class='num-cell'>{row['Belief_Choice']:.1f}%</td>"
                f"<td class='num-cell'>{b_open}{row['Belief_Dist']:.1f}%{b_close}</td>"
                f"<td class='num-cell'>{row['First_Order']:.1f}%</td>"
                f"<td class='num-cell'>{row['Second_Order']:.1f}%</td>"
                f"<td class='num-cell'>{row['Ans_List']:.1f}%</td>"
                f"<td class='num-cell'>{row['Info_List']:.1f}%</td>"
                f"<td class='num-cell'>{row['Fact_F1']:.1f}</td>"
                f"</tr>"
            )

    return f"""
<div class="table-scroll">
<table class="academic-table">
  <thead>
    <tr>
      <th>Model &amp; Deployment</th>
      <th>Pipeline</th>
      <th class="num-cell">ALL* (Strict)</th>
      <th class="num-cell">&Delta; ALL*</th>
      <th class="num-cell">ALL (5-Type)</th>
      <th class="num-cell">Belief [MC]</th>
      <th class="num-cell">Belief [Dist.]</th>
      <th class="num-cell">1st-Ord</th>
      <th class="num-cell">2nd-Ord</th>
      <th class="num-cell">Ans [List]</th>
      <th class="num-cell">Info [List]</th>
      <th class="num-cell">Fact F1</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</div>
"""


def build_reasoning_table_html(df: pd.DataFrame) -> str:
    """Render 2x2 factorial comparison: {Raw, CanonArc} x {No-Think, Thinking/Low-Reasoning}."""
    models = ["Gemma 4-12B", "DeepSeek Flash", "Qwen 3.8-27B", "Qwen 3.5-9B"]
    rows_html = []
    for m in models:
        combos = [
            ("No-Think", "Raw"),
            ("Low-Reasoning", "Raw"),
            ("No-Think", "CanonArc"),
            ("Low-Reasoning", "CanonArc"),
        ]
        for idx, (reas, mode) in enumerate(combos):
            row = df[(df["model_label"] == m) & (df["reasoning"] == reas) & (df["mode"] == mode)].iloc[0]
            is_arc = mode == "CanonArc"
            tr_cls = "row-canonarc" if is_arc else "row-raw"
            if idx == 3:
                tr_cls += " group-end"
            m_cell = f"<td rowspan='4' class='model-cell'><strong>{m}</strong></td>" if idx == 0 else ""
            unaware_pct = 100.0 * row["List_Included_Unaware"] / row["inacc_sets"]
            reas_lbl = "Thinking (Fixed)*" if (m in {"Gemma 4-12B", "Qwen 3.5-9B"} and reas == "Low-Reasoning") else reas
            rows_html.append(
                f"<tr class='{tr_cls}'>"
                f"{m_cell}"
                f"<td>{'<strong>CanonArc</strong>' if is_arc else 'Raw'}</td>"
                f"<td>{reas_lbl}</td>"
                f"<td class='num-cell'>{'<strong>' if is_arc else ''}{row['ALL*']:.1f}%{'</strong>' if is_arc else ''}</td>"
                f"<td class='num-cell'>{row['ALL']:.1f}%</td>"
                f"<td class='num-cell'>{row['Belief_Choice']:.1f}%</td>"
                f"<td class='num-cell'>{row['Belief_Dist']:.1f}%</td>"
                f"<td class='num-cell'>{row['Ans_List']:.1f}%</td>"
                f"<td class='num-cell'>{unaware_pct:.1f}%</td>"
                f"<td class='num-cell'>{row['grand_tokens_per_q']:,.0f}</td>"
                f"</tr>"
            )

    return f"""
<div class="table-scroll">
<table class="academic-table">
  <thead>
    <tr>
      <th>Model</th>
      <th>Pipeline</th>
      <th>Reasoning Regime</th>
      <th class="num-cell">ALL*</th>
      <th class="num-cell">ALL</th>
      <th class="num-cell">Belief [MC]</th>
      <th class="num-cell">Belief [Dist.]</th>
      <th class="num-cell">Ans [List]</th>
      <th class="num-cell">Unaware Leak</th>
      <th class="num-cell">Tokens / Q</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</div>
"""


def build_token_table_html(df_10: pd.DataFrame, df_nall: pd.DataFrame) -> str:
    """Render exact token accounting across 10% No-Think runs plus n=ALL amortization proof."""
    sub = df_10[df_10["reasoning"] == "No-Think"]
    order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]
    rows_html = []

    for m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        qa_delta = 100.0 * (a["qa_total_tokens"] - r["qa_total_tokens"]) / r["qa_total_tokens"]
        net_delta = 100.0 * (a["grand_total_tokens"] - r["grand_total_tokens"]) / r["grand_total_tokens"]

        rows_html.append(
            f"<tr>"
            f"<td><strong>{m}</strong> <span class='ci-note'>(10%, 14.8 Q/conv)</span></td>"
            f"<td class='num-cell'>{r['qa_tokens_per_q']:,.0f}</td>"
            f"<td class='num-cell'>{a['qa_tokens_per_q']:,.0f} <span class='ci-note'>({qa_delta:+.1f}%)</span></td>"
            f"<td class='num-cell'>{a['ingestion_tokens'] / a['unique_convs']:,.0f}</td>"
            f"<td class='num-cell'>{a['grand_tokens_per_q']:,.0f}</td>"
            f"<td class='num-cell'>{net_delta:+.1f}%</td>"
            f"</tr>"
        )

    # Append empirical n=ALL rows (34.8 Q/conv)
    for m in ["Qwen 3.8-27B", "Qwen 3.5-9B"]:
        r = df_nall[(df_nall["model_label"] == m) & (df_nall["mode"] == "Raw")].iloc[0]
        a = df_nall[(df_nall["model_label"] == m) & (df_nall["mode"] == "CanonArc")].iloc[0]
        qa_delta = 100.0 * (a["qa_total_tokens"] - r["qa_total_tokens"]) / r["qa_total_tokens"]
        net_delta = 100.0 * (a["grand_total_tokens"] - r["grand_total_tokens"]) / r["grand_total_tokens"]
        rows_html.append(
            f"<tr class='row-canonarc'>"
            f"<td><strong>{m}</strong> <span class='model-badge badge-local'>Full n=ALL (34.8 Q/conv)</span></td>"
            f"<td class='num-cell'>{r['qa_tokens_per_q']:,.0f}</td>"
            f"<td class='num-cell'>{a['qa_tokens_per_q']:,.0f} <span class='ci-note'>({qa_delta:+.1f}%)</span></td>"
            f"<td class='num-cell'>{a['ingestion_tokens'] / a['unique_convs']:,.0f}</td>"
            f"<td class='num-cell'><strong>{a['grand_tokens_per_q']:,.0f}</strong></td>"
            f"<td class='num-cell delta-pos'><strong>{net_delta:+.1f}% (Net Savings)</strong></td>"
            f"</tr>"
        )

    return f"""
<div class="table-scroll">
<table class="academic-table">
  <thead>
    <tr>
      <th>Model &amp; Query Density</th>
      <th class="num-cell">Raw QA (tok/Q)</th>
      <th class="num-cell">CanonArc QA (tok/Q)</th>
      <th class="num-cell">Ingest / Conv (tok)</th>
      <th class="num-cell">CanonArc Grand (tok/Q)</th>
      <th class="num-cell">Net Token &Delta;</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</div>
"""


def build_fidelity_table_html(df_fid: pd.DataFrame) -> str:
    """Render 10% vs n=ALL fidelity comparison table for Qwen models."""
    groups = [
        ("Qwen 3.8-27B (Low-Reasoning, Raw)", "Qwen 3.8-27B", "Low-Reasoning", "Raw"),
        ("Qwen 3.8-27B (Low-Reasoning)", "Qwen 3.8-27B", "Low-Reasoning", "CanonArc"),
        ("Qwen 3.5-9B (No-Think, Raw)", "Qwen 3.5-9B", "No-Think", "Raw"),
        ("Qwen 3.5-9B (No-Think)", "Qwen 3.5-9B", "No-Think", "CanonArc"),
    ]
    rows_html = []
    for grp, m_lbl, reas, mode in groups:
        r10 = df_fid[(df_fid["pair_group"] == grp) & (df_fid["slice"].str.startswith("10%"))].iloc[0]
        rall = df_fid[(df_fid["pair_group"] == grp) & (df_fid["slice"].str.startswith("Full"))].iloc[0]
        is_arc = mode == "CanonArc"
        tr_cls = "row-canonarc" if is_arc else "row-raw"
        diff = r10["ALL*"] - rall["ALL*"]
        rows_html.append(
            f"<tr class='{tr_cls}'>"
            f"<td><strong>{m_lbl}</strong> ({reas})</td>"
            f"<td>{'<strong>CanonArc</strong>' if is_arc else 'Raw'}</td>"
            f"<td class='num-cell'>{r10['ALL*']:.1f}% <span class='ci-note'>[{r10['ALL*_ci_lo']:.1f}, {r10['ALL*_ci_hi']:.1f}]</span></td>"
            f"<td class='num-cell'><strong>{rall['ALL*']:.1f}%</strong> <span class='ci-note'>[{rall['ALL*_ci_lo']:.1f}, {rall['ALL*_ci_hi']:.1f}]</span></td>"
            f"<td class='num-cell'>{diff:+.1f} pp</td>"
            f"<td class='num-cell'>{r10['ALL']:.1f}% / {rall['ALL']:.1f}%</td>"
            f"<td class='num-cell'>{r10['Belief_Dist']:.1f}% / {rall['Belief_Dist']:.1f}%</td>"
            f"<td class='num-cell'>{r10['Second_Order']:.1f}% / {rall['Second_Order']:.1f}%</td>"
            f"</tr>"
        )

    return f"""
<div class="table-scroll">
<table class="academic-table">
  <thead>
    <tr>
      <th>Model &amp; Regime</th>
      <th>Pipeline</th>
      <th class="num-cell">10% Slice ALL* (95% CI)</th>
      <th class="num-cell">Full n=ALL ALL* (95% CI)</th>
      <th class="num-cell">Slice &minus; Full</th>
      <th class="num-cell">ALL (10% / Full)</th>
      <th class="num-cell">Belief Dist. (10% / Full)</th>
      <th class="num-cell">2nd-Ord (10% / Full)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</div>
"""


def build_control_table_html(df_10: pd.DataFrame) -> str:
    """Render accessible control-task diagnostics across all 6 models (No-Think, n=23 sets)."""
    sub = df_10[df_10["reasoning"] == "No-Think"]
    order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]
    rows_html = [
        f"<tr class='row-human'>"
        f"<td class='model-cell'><strong>Human Baseline</strong><br>"
        f"<span class='model-badge badge-human'>Kim et al., 2023 · n={HUMAN_BASELINE['n_sets']}</span></td>"
        f"<td>Reference</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['ALL']:.1f}%</strong></td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Belief_Choice']:.1f}%</strong></td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Ans_List']:.1f}%</strong></td>"
        f"<td class='num-cell'><strong>{HUMAN_BASELINE['Info_List']:.1f}%</strong></td>"
        f"<td class='num-cell'>&mdash;</td>"
        f"</tr>"
    ]
    for m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        r_mc = f"<strong>{r['Control_Belief_Choice']:.1f}%</strong>" if r["Control_Belief_Choice"] > a["Control_Belief_Choice"] else f"{r['Control_Belief_Choice']:.1f}%"
        a_mc = f"<strong>{a['Control_Belief_Choice']:.1f}%</strong>" if a["Control_Belief_Choice"] >= r["Control_Belief_Choice"] else f"{a['Control_Belief_Choice']:.1f}%"
        rows_html.append(
            f"<tr>"
            f"<td><strong>{m}</strong></td>"
            f"<td class='num-cell'>{r['Control_ALL*']:.1f}%</td>"
            f"<td class='num-cell'>{a['Control_ALL*']:.1f}%</td>"
            f"<td class='num-cell'>{r_mc} &rarr; {a_mc}</td>"
            f"<td class='num-cell'>{r['Control_Belief_Dist']:.1f}% &rarr; {a['Control_Belief_Dist']:.1f}%</td>"
            f"<td class='num-cell'>{r['Control_Ans_List']:.1f}% &rarr; {a['Control_Ans_List']:.1f}%</td>"
            f"<td class='num-cell'>{r['Control_Info_List']:.1f}% &rarr; {a['Control_Info_List']:.1f}%</td>"
            f"</tr>"
        )

    return f"""
<div class="table-scroll">
<table class="academic-table">
  <thead>
    <tr>
      <th>Model (No-Think, n=23 Accessible Sets)</th>
      <th class="num-cell">Raw Control ALL*</th>
      <th class="num-cell">CanonArc Control ALL*</th>
      <th class="num-cell">Accessible Belief [MC]</th>
      <th class="num-cell">Accessible Belief [Dist.]</th>
      <th class="num-cell">Accessible Ans [List]</th>
      <th class="num-cell">Accessible Info [List]</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
</div>
"""


# ---------------------------------------------------------------------------
# Multi-format Markdown pipe-table builders (for Typst PDF, LaTeX PDF, DOCX)
# ---------------------------------------------------------------------------


def build_headline_table_md(df: pd.DataFrame) -> str:
    """Render compact Markdown pipe table of Raw vs CanonArc across all 6 models (No-Think)."""
    sub = df[df["reasoning"] == "No-Think"].copy()
    order = [
        ("Gemma 4-12B", "Gemma 12B"),
        ("Qwen 3.8-27B", "Qwen 27B"),
        ("DeepSeek Flash", "DeepSeek"),
        ("GPT-6.2 Sol", "GPT-6.2"),
        ("Qwen 4-35B-A3B", "Qwen4 35B"),
        ("Qwen 3.5-9B", "Qwen 9B"),
    ]
    lines = [
        "| Model | Mode | ALL* | Δ | ALL | MC | Dist | 1st | 2nd | AnsL | InfoL | Fact |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Human** | Ref | — | — | **{HUMAN_BASELINE['ALL']:.1f}%** | "
        f"**{HUMAN_BASELINE['Belief_Choice']:.1f}%** | — | — | — | "
        f"**{HUMAN_BASELINE['Ans_List']:.1f}%** | **{HUMAN_BASELINE['Info_List']:.1f}%** | — |",
    ]
    for m, short_m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        delta = a["ALL*"] - r["ALL*"]
        lines.append(
            f"| **{short_m}** | Raw | {r['ALL*']:.1f}% | — | {r['ALL']:.1f}% | "
            f"{r['Belief_Choice']:.1f}% | {r['Belief_Dist']:.1f}% | {r['First_Order']:.1f}% | "
            f"{r['Second_Order']:.1f}% | {r['Ans_List']:.1f}% | {r['Info_List']:.1f}% | {r['Fact_F1']:.1f} |"
        )
        lines.append(
            f"| {short_m} | **Arc** | **{a['ALL*']:.1f}%** | **+{delta:.1f}** | **{a['ALL']:.1f}%** | "
            f"**{a['Belief_Choice']:.1f}%** | **{a['Belief_Dist']:.1f}%** | **{a['First_Order']:.1f}%** | "
            f"**{a['Second_Order']:.1f}%** | {a['Ans_List']:.1f}% | {a['Info_List']:.1f}% | {a['Fact_F1']:.1f} |"
        )
    return "\n".join(lines)


def build_reasoning_table_md(df: pd.DataFrame) -> str:
    """Render Markdown pipe table for 2x2 factorial {Raw, CanonArc} x {No-Think, Thinking/Low-Reasoning}."""
    models = ["Gemma 4-12B", "DeepSeek Flash", "Qwen 3.8-27B", "Qwen 3.5-9B"]
    lines = [
        "| Model | Mode | Regime | ALL* | ALL | MC | Dist | AnsL | Leak | Tok/Q |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in models:
        for reas, mode in [
            ("No-Think", "Raw"),
            ("Low-Reasoning", "Raw"),
            ("No-Think", "CanonArc"),
            ("Low-Reasoning", "CanonArc"),
        ]:
            row = df[(df["model_label"] == m) & (df["reasoning"] == reas) & (df["mode"] == mode)].iloc[0]
            leak = 100.0 * row["List_Included_Unaware"] / row["inacc_sets"]
            is_arc = mode == "CanonArc"
            p_str = "**Arc**" if is_arc else "Raw"
            r_str = "Think*" if (m in {"Gemma 4-12B", "Qwen 3.5-9B"} and reas == "Low-Reasoning") else ("Low" if reas == "Low-Reasoning" else "Off")
            a_str = f"**{row['ALL*']:.1f}%**" if is_arc else f"{row['ALL*']:.1f}%"
            lines.append(
                f"| {m} | {p_str} | {r_str} | {a_str} | {row['ALL']:.1f}% | "
                f"{row['Belief_Choice']:.1f}% | {row['Belief_Dist']:.1f}% | "
                f"{row['Ans_List']:.1f}% | {leak:.1f}% | {row['grand_tokens_per_q']:,.0f} |"
            )
    return "\n".join(lines)


def build_token_table_md(df_10: pd.DataFrame, df_nall: pd.DataFrame) -> str:
    """Render Markdown pipe table of token accounting and n=ALL amortization."""
    sub = df_10[df_10["reasoning"] == "No-Think"]
    order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]
    lines = [
        "| Model & Query Density | Raw QA (tok/Q) | CanonArc QA (tok/Q) | Ingest/Conv | Grand (tok/Q) | Net Δ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        qa_d = 100.0 * (a["qa_total_tokens"] - r["qa_total_tokens"]) / r["qa_total_tokens"]
        net_d = 100.0 * (a["grand_total_tokens"] - r["grand_total_tokens"]) / r["grand_total_tokens"]
        lines.append(
            f"| **{m}** (10%, 14.8 Q/c) | {r['qa_tokens_per_q']:,.0f} | "
            f"{a['qa_tokens_per_q']:,.0f} ({qa_d:+.1f}%) | {a['ingestion_tokens']/a['unique_convs']:,.0f} | "
            f"{a['grand_tokens_per_q']:,.0f} | {net_d:+.1f}% |"
        )
    for m in ["Qwen 3.8-27B", "Qwen 3.5-9B"]:
        r = df_nall[(df_nall["model_label"] == m) & (df_nall["mode"] == "Raw")].iloc[0]
        a = df_nall[(df_nall["model_label"] == m) & (df_nall["mode"] == "CanonArc")].iloc[0]
        qa_d = 100.0 * (a["qa_total_tokens"] - r["qa_total_tokens"]) / r["qa_total_tokens"]
        net_d = 100.0 * (a["grand_total_tokens"] - r["grand_total_tokens"]) / r["grand_total_tokens"]
        lines.append(
            f"| **{m}** (n=ALL, 34.8 Q/c) | {r['qa_tokens_per_q']:,.0f} | "
            f"{a['qa_tokens_per_q']:,.0f} ({qa_d:+.1f}%) | {a['ingestion_tokens']/a['unique_convs']:,.0f} | "
            f"**{a['grand_tokens_per_q']:,.0f}** | **{net_d:+.1f}%** |"
        )
    return "\n".join(lines)


def build_fidelity_table_md(df_fid: pd.DataFrame) -> str:
    """Render Markdown pipe table of 10% vs n=ALL Qwen fidelity check."""
    groups = [
        ("Qwen 3.8-27B (Low-Reasoning, Raw)", "Qwen 3.8-27B (Low)", "Raw"),
        ("Qwen 3.8-27B (Low-Reasoning)", "Qwen 3.8-27B (Low)", "**CanonArc**"),
        ("Qwen 3.5-9B (No-Think, Raw)", "Qwen 3.5-9B (No-Think)", "Raw"),
        ("Qwen 3.5-9B (No-Think)", "Qwen 3.5-9B (No-Think)", "**CanonArc**"),
    ]
    lines = [
        "| Model & Regime | Pipeline | 10% ALL* [95% CI] | Full n=ALL ALL* [95% CI] | Δ | Belief Dist. (10% / Full) | 2nd-Ord (10% / Full) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for grp, m_lbl, mode in groups:
        r10 = df_fid[(df_fid["pair_group"] == grp) & (df_fid["slice"].str.startswith("10%"))].iloc[0]
        rall = df_fid[(df_fid["pair_group"] == grp) & (df_fid["slice"].str.startswith("Full"))].iloc[0]
        diff = r10["ALL*"] - rall["ALL*"]
        lines.append(
            f"| **{m_lbl}** | {mode} | {r10['ALL*']:.1f}% [{r10['ALL*_ci_lo']:.1f}, {r10['ALL*_ci_hi']:.1f}] | "
            f"**{rall['ALL*']:.1f}%** [{rall['ALL*_ci_lo']:.1f}, {rall['ALL*_ci_hi']:.1f}] | {diff:+.1f} pp | "
            f"{r10['Belief_Dist']:.1f}% / {rall['Belief_Dist']:.1f}% | "
            f"{r10['Second_Order']:.1f}% / {rall['Second_Order']:.1f}% |"
        )
    return "\n".join(lines)


def build_control_table_md(df_10: pd.DataFrame) -> str:
    """Render Markdown pipe table of accessible control-task diagnostics."""
    sub = df_10[df_10["reasoning"] == "No-Think"]
    order = ["Gemma 4-12B", "Qwen 3.8-27B", "DeepSeek Flash", "GPT-6.2 Sol", "Qwen 4-35B-A3B", "Qwen 3.5-9B"]
    short = {
        "Gemma 4-12B": "Gemma 12B",
        "Qwen 3.8-27B": "Qwen 27B",
        "DeepSeek Flash": "DeepSeek",
        "GPT-6.2 Sol": "GPT-6.2",
        "Qwen 4-35B-A3B": "Qwen4 35B",
        "Qwen 3.5-9B": "Qwen 9B",
    }
    lines = [
        "| Model | Raw ALL* | CanonArc ALL* | Acc. MC (Raw → Arc) | Acc. Dist. (Raw → Arc) | Acc. Ans List | Acc. Info List |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in order:
        r = sub[(sub["model_label"] == m) & (sub["mode"] == "Raw")].iloc[0]
        a = sub[(sub["model_label"] == m) & (sub["mode"] == "CanonArc")].iloc[0]
        r_mc = f"**{r['Control_Belief_Choice']:.1f}**" if r["Control_Belief_Choice"] > a["Control_Belief_Choice"] else f"{r['Control_Belief_Choice']:.1f}"
        a_mc = f"**{a['Control_Belief_Choice']:.1f}**" if a["Control_Belief_Choice"] >= r["Control_Belief_Choice"] else f"{a['Control_Belief_Choice']:.1f}"
        lines.append(
            f"| **{short[m]}** | {r['Control_ALL*']:.1f}% | {a['Control_ALL*']:.1f}% | "
            f"{r_mc}→{a_mc} | "
            f"{r['Control_Belief_Dist']:.1f}→{a['Control_Belief_Dist']:.1f} | "
            f"{r['Control_Ans_List']:.1f}→{a['Control_Ans_List']:.1f} | "
            f"{r['Control_Info_List']:.1f}→{a['Control_Info_List']:.1f} |"
        )
    return "\n".join(lines)
