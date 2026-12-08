"""Deterministic, nested stratified subsampling for the FANToM benchmark dataset.

Why stratify instead of ``--max-sets`` (``df.head(N)``)?
-------------------------------------------------------
``fantom_v1.json`` is ordered by conversation ID and its leading prefix is
skewed relative to the full 870-set benchmark (e.g. ``head(100)`` has 16%
all-accessible control sets vs. 26% overall, and 34% second-order inaccessible
sets vs. 23% overall).

Why nested / progressive ordering?
----------------------------------
Rather than drawing an independent sample for each ``--sample-fraction``, this
module constructs a single deterministic **stratified priority ordering** of
the entire dataset (for a given ``seed``, ``conversation_input_type``, and
``aggregation_target``) and takes its leading ``round(N * fraction)`` units:

1. **Nested prefixes**: for any ``0 < f1 < f2 <= 1.0`` with the same seed,
   ``sample(f1)`` is a strict subset of ``sample(f2)``. Running ``0.1`` and
   then ``0.2`` reuses 100% of the cached ``0.1`` inferences and evaluates only
   the newly added ``0.1``.
2. **Exact proportionality at every prefix**: strata defined jointly by
   ``(acc_cat, tom_cat, n_chars)`` are interleaved by maximum quota deficit
   (``t * w_k - c_k``), keeping every stratum within ±1 unit of its exact
   proportion at every fraction.
3. **Length & conversation spread at every prefix**: within each stratum, items
   are ordered by dyadic midpoint bisection over transcript turn count (while
   preferring distinct ``conv_id`` values), so every prefix spans short and
   long transcripts across diverse conversations.

When ``aggregation_target`` is ``"part"`` or ``"conversation"``, whole
``part_id`` or ``conv_id`` groups are ordered and sampled intact so group-level
``ALL`` scores are never computed over partial groups.
"""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from typing import Any

import pandas as pd

DEFAULT_SAMPLE_SEED = 99


def validate_sampling_args(
    max_sets: int | None,
    sample_fraction: float | None,
) -> None:
    """Validate ``--max-sets`` and ``--sample-fraction`` arguments."""
    if max_sets is not None and sample_fraction is not None:
        raise ValueError("--max-sets and --sample-fraction are mutually exclusive.")
    if max_sets is not None and max_sets <= 0:
        raise ValueError(f"--max-sets must be a positive integer, got {max_sets}.")
    if sample_fraction is not None and (
        math.isnan(sample_fraction) or sample_fraction <= 0.0 or sample_fraction > 1.0
    ):
        raise ValueError(f"--sample-fraction must be in (0, 1], got {sample_fraction}.")


def is_stratified_subsampling(sample_fraction: float | None) -> bool:
    """Return True when ``sample_fraction`` selects a strict subset of the dataset."""
    return sample_fraction is not None and 0.0 < float(sample_fraction) < 1.0


def format_sample_slice_suffix(
    max_sets: int | None = None,
    sample_fraction: float | None = None,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> str:
    """Return a canonical, filesystem-safe filename suffix for the dataset slice."""
    if max_sets is not None:
        return f"_n{int(max_sets)}"
    if is_stratified_subsampling(sample_fraction):
        frac_str = f"{float(sample_fraction):g}"
        return f"_strat{frac_str}_s{int(sample_seed)}"
    return ""


def _count_turns(context: str) -> int:
    return sum(1 for line in (context or "").strip().splitlines() if line.strip())


def _set_stratum_key(
    row: pd.Series,
    conversation_input_type: str = "short",
) -> tuple[str, str, int]:
    """Compute the stratification key ``(acc_cat, tom_cat, n_chars)`` for one set."""
    belief_qas = row["beliefQAs"] or []
    ans_list = row["answerabilityQA_list"] or {}
    ans_bin = row["answerabilityQAs_binary"] or []

    belief_acc = sorted({q.get("missed_info_accessibility", "") for q in belief_qas})
    list_acc = ans_list.get("missed_info_accessibility", "")

    if conversation_input_type == "full":
        # Mirror eval_base.setup_fantom() full-context reclassification rules.
        if len(ans_list.get("wrong_answer", [])) > 0 or any(
            q.get("correct_answer") != "yes" for q in ans_bin
        ):
            list_acc = "inaccessible"
        n_chars = len(ans_bin)
    else:
        n_chars = sum(1 for q in ans_bin if q.get("correct_answer") != "no:long")

    if list_acc == "accessible" and belief_acc == ["accessible"]:
        acc_cat = "all_acc"
    elif list_acc == "inaccessible" and belief_acc == ["inaccessible"]:
        acc_cat = "all_inacc"
    else:
        acc_cat = "mixed"

    tom_types = {q.get("tom_type", "") for q in belief_qas}
    if any("cyclic" in t for t in tom_types):
        tom_cat = "2nd_inacc"
    elif any("second-order" in t for t in tom_types):
        tom_cat = "2nd_acc"
    else:
        tom_cat = "1st_only"

    return (acc_cat, tom_cat, n_chars)


def _dyadic_length_order(
    items: list[tuple[Any, Any, int]],
    rng: random.Random,
) -> list[tuple[Any, Any, int]]:
    """Order ``items`` = ``[(unit_id, conv_id, turn_count), ...]`` by recursive midpoint bisection.

    Every prefix of the returned list evenly covers the transcript-length
    distribution of the stratum while breaking ties randomly via ``rng``.
    """
    if len(items) <= 1:
        return list(items)

    ordered = list(items)
    rng.shuffle(ordered)
    ordered.sort(key=lambda x: x[2])

    result: list[tuple[Any, Any, int]] = []
    queue: deque[tuple[int, int]] = deque([(0, len(ordered))])
    while queue:
        lo, hi = queue.popleft()
        if lo >= hi:
            continue
        mid = (lo + hi) // 2
        result.append(ordered[mid])
        left = (lo, mid)
        right = (mid + 1, hi)
        if rng.random() < 0.5:
            queue.append(left)
            queue.append(right)
        else:
            queue.append(right)
            queue.append(left)
    return result


def _nested_stratified_order(
    strata: dict[Any, list[tuple[Any, Any, int]]],
    rng: random.Random,
) -> list[tuple[Any, Any]]:
    """Interleave all strata into a single nested priority ordering ``[(unit_id, stratum_key), ...]``.

    Uses maximum quota-deficit scheduling (``t * w_k - c_k``) so that EVERY
    prefix of length ``t`` maintains proportional representation across strata
    within ±1 unit. When selecting the next item from a stratum, prefers an
    upcoming item from an unseen ``conv_id`` (within a small lookahead window)
    to maximize conversation diversity in small prefixes.
    """
    total = sum(len(v) for v in strata.values())
    if total == 0:
        return []

    queues: dict[Any, list[tuple[Any, Any, int]]] = {
        k: _dyadic_length_order(strata[k], rng) for k in sorted(strata.keys())
    }
    weights = {k: len(strata[k]) / total for k in queues}
    counts = {k: 0 for k in queues}
    # Deterministic tie-break priority per stratum (varies with seed).
    tie_order = list(queues.keys())
    rng.shuffle(tie_order)
    tie_rank = {k: i for i, k in enumerate(tie_order)}

    ordered_units: list[tuple[Any, Any]] = []
    used_convs: set[Any] = set()

    for step in range(1, total + 1):
        best_key = max(
            (k for k, q in queues.items() if q),
            key=lambda k: (round(step * weights[k] - counts[k], 12), -tie_rank[k]),
        )
        q = queues[best_key]
        # Prefer an item from a conversation not yet seen within a small
        # lookahead window so we keep length spread AND conversation diversity.
        lookahead = min(len(q), 4)
        pick_idx = 0
        for i in range(lookahead):
            if q[i][1] not in used_convs:
                pick_idx = i
                break
        unit_id, conv_id, _turns = q.pop(pick_idx)
        used_convs.add(conv_id)
        counts[best_key] += 1
        ordered_units.append((unit_id, best_key))

    return ordered_units


def stratified_sample_fantom(
    df: pd.DataFrame,
    fraction: float,
    *,
    seed: int = DEFAULT_SAMPLE_SEED,
    conversation_input_type: str = "short",
    aggregation_target: str = "set",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a deterministic, nested stratified subsample of ``df`` and a metadata summary.

    Parameters
    ----------
    df:
        The loaded FANToM dataframe (one row per question set).
    fraction:
        Fraction of the dataset to keep, in ``(0, 1]``. ``1.0`` returns ``df``
        unmodified. For fixed ``(seed, conversation_input_type, aggregation_target)``,
        any smaller fraction is a strict subset of any larger fraction.
    seed:
        Random seed for deterministic sampling.
    conversation_input_type:
        ``"short"`` or ``"full"``; controls how accessibility strata, character
        counts, and transcript turn counts are computed.
    aggregation_target:
        ``"set"``, ``"part"``, or ``"conversation"``. For ``"part"`` and
        ``"conversation"``, entire groups are sampled intact so group-level
        ``ALL`` metrics remain valid.
    """
    validate_sampling_args(max_sets=None, sample_fraction=fraction)
    total_sets = len(df)

    if total_sets == 0 or not is_stratified_subsampling(fraction):
        return df, {
            "method": "full",
            "nested": True,
            "fraction": float(fraction),
            "seed": int(seed),
            "unit": aggregation_target,
            "selected_sets": total_sets,
            "total_sets": total_sets,
            "selected_units": total_sets,
            "total_units": total_sets,
            "num_strata": 0,
        }

    rng = random.Random(int(seed))
    ctx_col = "full_context" if conversation_input_type == "full" else "short_context"

    if aggregation_target == "set":
        strata: dict[tuple[str, str, int], list[tuple[Any, Any, int]]] = {}
        for idx, row in df.iterrows():
            key = _set_stratum_key(row, conversation_input_type=conversation_input_type)
            turns = _count_turns(row[ctx_col])
            conv_id = row["conv_id"] if "conv_id" in df.columns else str(row["set_id"]).split("-")[0]
            strata.setdefault(key, []).append((idx, conv_id, turns))

        target_n = max(1, min(total_sets, round(total_sets * float(fraction))))
        priority_order = _nested_stratified_order(strata, rng)
        prefix = priority_order[:target_n]

        selected_set = {unit_id for unit_id, _ in prefix}
        selected_counts = Counter(stratum_key for _, stratum_key in prefix)
        sampled_df = df.loc[[idx for idx in df.index if idx in selected_set]]
        meta = {
            "method": "stratified",
            "nested": True,
            "fraction": float(fraction),
            "seed": int(seed),
            "unit": "set",
            "selected_sets": len(sampled_df),
            "total_sets": total_sets,
            "selected_units": len(sampled_df),
            "total_units": total_sets,
            "num_strata": len(strata),
            "strata_counts": {
                f"{k[0]}|{k[1]}|c{k[2]}": {"selected": int(selected_counts.get(k, 0)), "total": len(strata[k])}
                for k in sorted(strata.keys())
            },
        }
        return sampled_df, meta

    # Group-level nested stratified sampling for "part" or "conversation" aggregation.
    if aggregation_target == "part":
        group_ids = (
            df["part_id"]
            if "part_id" in df.columns
            else df["set_id"].map(lambda s: "-".join(str(s).split("-")[:2]))
        )
    elif aggregation_target == "conversation":
        group_ids = (
            df["conv_id"]
            if "conv_id" in df.columns
            else df["set_id"].map(lambda s: str(s).split("-")[0])
        )
    else:
        raise ValueError(f"Unsupported aggregation_target: {aggregation_target!r}")

    group_strata: dict[tuple[bool, bool, str], list[tuple[Any, Any, int]]] = {}
    unique_groups = list(dict.fromkeys(group_ids.tolist()))
    for gid in unique_groups:
        g_df = df.loc[group_ids == gid]
        row_keys = [_set_stratum_key(r, conversation_input_type=conversation_input_type) for _, r in g_df.iterrows()]
        has_all_acc = any(k[0] == "all_acc" for k in row_keys)
        has_2nd_inacc = any(k[1] == "2nd_inacc" for k in row_keys)
        size_bucket = "small" if len(g_df) <= 2 else "large"
        g_key = (has_all_acc, has_2nd_inacc, size_bucket)
        avg_turns = round(sum(_count_turns(r[ctx_col]) for _, r in g_df.iterrows()) / max(1, len(g_df)))
        group_strata.setdefault(g_key, []).append((gid, gid, avg_turns))

    total_units = len(unique_groups)
    target_units = max(1, min(total_units, round(total_units * float(fraction))))
    priority_order = _nested_stratified_order(group_strata, rng)
    prefix = priority_order[:target_units]

    selected_group_set = {gid for gid, _ in prefix}
    selected_counts = Counter(stratum_key for _, stratum_key in prefix)
    sampled_df = df.loc[group_ids.isin(selected_group_set)]

    meta = {
        "method": "stratified",
        "nested": True,
        "fraction": float(fraction),
        "seed": int(seed),
        "unit": aggregation_target,
        "selected_sets": len(sampled_df),
        "total_sets": total_sets,
        "selected_units": len(selected_group_set),
        "total_units": total_units,
        "num_strata": len(group_strata),
        "strata_counts": {
            f"acc={int(k[0])}|2nd_inacc={int(k[1])}|{k[2]}": {
                "selected": int(selected_counts.get(k, 0)),
                "total": len(group_strata[k]),
            }
            for k in sorted(group_strata.keys())
        },
    }
    return sampled_df, meta
