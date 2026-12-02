"""Deterministic, stratified subsampling for the FANToM benchmark dataset.

Why stratify instead of ``--max-sets`` (``df.head(N)``)?
-------------------------------------------------------
``fantom_v1.json`` is ordered by conversation ID and its leading prefix is
skewed relative to the full 870-set benchmark (e.g. ``head(100)`` has 16%
all-accessible control sets vs. 26% overall, and 34% second-order inaccessible
sets vs. 23% overall).

Stratifying jointly by:

1. **Accessibility regime** (``all_acc``, ``all_inacc``, ``mixed``) — aware of
   ``conversation_input_type`` (``short`` vs. ``full``), so both the main
   inaccessible benchmark and the accessible control task keep their true
   proportions.
2. **ToM belief-order structure** (``1st_only``, ``2nd_acc``, ``2nd_inacc``) —
   preserving the balance of first-order, second-order accessible, and
   second-order cyclic/acyclic belief questions.
3. **Active character count** (``n_chars``) — preserving list/binary question
   difficulty.
4. **Within-stratum context-length & conversation spread** — sorting each
   stratum by turn count and picking one item per equal-size quantile bin
   (preferring distinct ``conv_id`` values) so transcript lengths and
   conversations are evenly represented.

When ``aggregation_target`` is ``"part"`` or ``"conversation"``, whole
``part_id`` or ``conv_id`` groups are sampled intact so group-level ``ALL``
scores are never computed over partial groups.
"""

from __future__ import annotations

import math
import random
from collections import Counter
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


def _largest_remainder_allocation(
    strata_sizes: dict[Any, int],
    target_n: int,
    rng: random.Random,
) -> dict[Any, int]:
    """Allocate ``target_n`` slots proportionally across strata (Hamilton method)."""
    total = sum(strata_sizes.values())
    if total == 0 or target_n <= 0:
        return {k: 0 for k in strata_sizes}
    if target_n >= total:
        return dict(strata_sizes)

    exact = {k: target_n * size / total for k, size in strata_sizes.items()}
    alloc = {k: min(strata_sizes[k], math.floor(q)) for k, q in exact.items()}
    remainder_slots = target_n - sum(alloc.values())

    if remainder_slots > 0:
        candidates = [k for k in sorted(strata_sizes.keys()) if alloc[k] < strata_sizes[k]]
        rng.shuffle(candidates)
        candidates.sort(key=lambda k: exact[k] - alloc[k], reverse=True)
        for k in candidates[:remainder_slots]:
            alloc[k] += 1

    return alloc


def _pick_length_and_conv_spread(
    items: list[tuple[Any, Any, int]],
    n_pick: int,
    rng: random.Random,
    used_convs: set[Any],
) -> list[Any]:
    """Pick ``n_pick`` items spread across length quantiles and distinct conversations.

    Each element in ``items`` is ``(unit_id, conv_id, turn_count)``.
    """
    if n_pick <= 0:
        return []
    if n_pick >= len(items):
        chosen = [item[0] for item in items]
        used_convs.update(item[1] for item in items)
        return chosen

    ordered = list(items)
    rng.shuffle(ordered)
    ordered.sort(key=lambda x: x[2])

    picked: list[Any] = []
    n_items = len(ordered)
    for b in range(n_pick):
        lo = int(b * n_items / n_pick)
        hi = max(lo + 1, int((b + 1) * n_items / n_pick))
        bucket = ordered[lo:hi]
        fresh = [item for item in bucket if item[1] not in used_convs]
        choice = rng.choice(fresh if fresh else bucket)
        picked.append(choice[0])
        used_convs.add(choice[1])
    return picked


def stratified_sample_fantom(
    df: pd.DataFrame,
    fraction: float,
    *,
    seed: int = DEFAULT_SAMPLE_SEED,
    conversation_input_type: str = "short",
    aggregation_target: str = "set",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a deterministic, stratified subsample of ``df`` and a metadata summary.

    Parameters
    ----------
    df:
        The loaded FANToM dataframe (one row per question set).
    fraction:
        Fraction of the dataset to keep, in ``(0, 1]``. ``1.0`` returns ``df``
        unmodified.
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
        alloc = _largest_remainder_allocation(
            {k: len(v) for k, v in strata.items()},
            target_n,
            rng,
        )

        selected_indices: list[Any] = []
        used_convs: set[Any] = set()
        for key in sorted(strata.keys()):
            selected_indices.extend(
                _pick_length_and_conv_spread(strata[key], alloc[key], rng, used_convs)
            )

        selected_set = set(selected_indices)
        sampled_df = df.loc[[idx for idx in df.index if idx in selected_set]]
        meta = {
            "method": "stratified",
            "fraction": float(fraction),
            "seed": int(seed),
            "unit": "set",
            "selected_sets": len(sampled_df),
            "total_sets": total_sets,
            "selected_units": len(sampled_df),
            "total_units": total_sets,
            "num_strata": len(strata),
            "strata_counts": {
                f"{k[0]}|{k[1]}|c{k[2]}": {"selected": alloc[k], "total": len(strata[k])}
                for k in sorted(strata.keys())
            },
        }
        return sampled_df, meta

    # Group-level stratified sampling for "part" or "conversation" aggregation.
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
    alloc = _largest_remainder_allocation(
        {k: len(v) for k, v in group_strata.items()},
        target_units,
        rng,
    )

    selected_groups: list[Any] = []
    used_groups: set[Any] = set()
    for key in sorted(group_strata.keys()):
        selected_groups.extend(
            _pick_length_and_conv_spread(group_strata[key], alloc[key], rng, used_groups)
        )

    selected_group_set = set(selected_groups)
    sampled_df = df.loc[group_ids.isin(selected_group_set)]
    stratum_summary = Counter()
    for key, items in group_strata.items():
        label = f"acc={int(key[0])}|2nd_inacc={int(key[1])}|{key[2]}"
        stratum_summary[label] = {"selected": alloc[key], "total": len(items)}

    meta = {
        "method": "stratified",
        "fraction": float(fraction),
        "seed": int(seed),
        "unit": aggregation_target,
        "selected_sets": len(sampled_df),
        "total_sets": total_sets,
        "selected_units": len(selected_group_set),
        "total_units": total_units,
        "num_strata": len(group_strata),
        "strata_counts": dict(sorted(stratum_summary.items())),
    }
    return sampled_df, meta
