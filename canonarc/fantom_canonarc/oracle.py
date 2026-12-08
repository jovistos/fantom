"""Oracle re-score of a cached FANToM CanonArc run.

Separates two sources of list-question loss:

1. the model picked the *wrong turn* (a gold-equal presence set exists), and
2. the gold label is *unreachable* at any single turn (no turn has exactly the
   gold witness set).

It also reports the binary oracle (all Yes/No questions forced to the gold
answer) so the two counterfactuals from the audit notes can be measured on the
same cache instead of assumed.

This is a diagnostic only.  Its scores are NOT model scores and must never be
reported as such.

Usage::

    python canonarc/scripts/oracle_rescore.py \
        --evaluated canonarc/outputs/cache/<model>/canonarc/evaluated_responses_*.json \
        --presence-cache canonarc/outputs/cache/<model>/canonarc/presence_cache

    # For a prompt-variant run:
    python canonarc/scripts/oracle_rescore.py --evaluated ... --presence-cache ... \
        --conversation-input-type short
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from types import SimpleNamespace

import pandas as pd

from fantom_canonarc.eval_base import FantomEvalAgent

LIST_TYPES = ("tom:answerability:list", "tom:info_accessibility:list")
BINARY_TYPES = ("tom:answerability:binary", "tom:info_accessibility:binary")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_presence_cache(cache_dir: str) -> dict[str, dict]:
    """Map context hash -> {turn: frozenset(witness names)} from presence cache JSONs."""
    by_hash: dict[str, dict] = {}
    for path in glob.glob(os.path.join(cache_dir, "*", "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, ValueError):
            continue
        ctx_hash = payload.get("context_sha256")
        turn_present = payload.get("turn_present")
        if not isinstance(ctx_hash, str) or not isinstance(turn_present, dict):
            continue
        by_hash[ctx_hash] = {int(t): frozenset(names) for t, names in turn_present.items() if isinstance(names, list)}
    return by_hash


def load_evaluated(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "results" in payload:
        return payload["results"]
    if isinstance(payload, list):
        return payload
    raise SystemExit(f"Unrecognised evaluated-responses file: {path}")


def make_agent(input_type: str, aggregation_target: str) -> FantomEvalAgent:
    """Bare scoring agent: no model, no dataset, no network."""
    agent = FantomEvalAgent.__new__(FantomEvalAgent)
    agent.args = SimpleNamespace(
        model="oracle-rescore",
        conversation_input_type=input_type,
        aggregation_target=aggregation_target,
    )
    return agent


def to_dataframe(results: list[dict], input_type: str) -> pd.DataFrame:
    df = pd.DataFrame(results)
    if input_type == "short":
        df = df[~(df["question_type"].str.endswith(":binary") & (df["correct_answer"] == "no:long"))].copy()
    df["conversation_id"] = df["set_id"].map(lambda x: x.split("-")[0])
    df["part_id"] = df["set_id"].map(lambda x: "-".join(x.split("-")[:2]))
    return df


def report_for(agent: FantomEvalAgent, df: pd.DataFrame) -> dict:
    return agent.score_and_analyze(df, target_scenario="inaccessible")


def apply_list_oracle(
    results: list[dict],
    presence_by_hash: dict[str, dict],
    agent: FantomEvalAgent,
) -> tuple[list[dict], dict]:
    """Replace each list prediction with the gold name list when a gold-equal turn exists."""
    out: list[dict] = []
    stats = {
        "list_qas": 0,
        "reachable": 0,
        "unreachable": 0,
        "missing_presence": 0,
        "unreachable_examples": [],
    }
    for qa in results:
        row = dict(qa)
        if qa.get("question_type") in LIST_TYPES:
            inaccessible = qa.get("missed_info_accessibility") == "inaccessible"
            if inaccessible:
                stats["list_qas"] += 1
            ctx_hash = _sha256(qa.get("context", ""))
            turn_present = presence_by_hash.get(ctx_hash)
            gold = set(qa.get("correct_answer") or [])
            if turn_present is None:
                if inaccessible:
                    stats["missing_presence"] += 1
                    stats["unreachable"] += 1
            else:
                gold_turn = next(
                    (t for t in sorted(turn_present) if turn_present[t] == frozenset(gold)),
                    None,
                )
                if gold_turn is None:
                    if inaccessible:
                        stats["unreachable"] += 1
                    if inaccessible and len(stats["unreachable_examples"]) < 10:
                        stats["unreachable_examples"].append(
                            {
                                "set_id": qa.get("set_id"),
                                "question_type": qa.get("question_type"),
                                "gold": sorted(gold),
                            }
                        )
                else:
                    if inaccessible:
                        stats["reachable"] += 1
                    row["prediction"] = ", ".join(sorted(gold))
                    result, excluded, included = agent.evaluate_list_q(qa, row["prediction"])
                    row["result"] = result
                    row["excluded_aware_character"] = excluded
                    row["included_unaware_character"] = included
        out.append(row)
    return out, stats


def apply_binary_oracle(results: list[dict], agent: FantomEvalAgent) -> tuple[list[dict], dict]:
    """Force every binary answer to the gold Yes/No decision."""
    out: list[dict] = []
    stats = {"binary_qas": 0, "false_negatives": 0, "false_positives": 0}
    for qa in results:
        row = dict(qa)
        if qa.get("question_type") in BINARY_TYPES:
            inaccessible = qa.get("missed_info_accessibility") == "inaccessible"
            gold = agent.yesno_to_int(qa["correct_answer"])
            predicted = int(qa.get("binarized_model_answer", -1))
            if inaccessible:
                stats["binary_qas"] += 1
                if gold == 1 and predicted != 1:
                    stats["false_negatives"] += 1
                elif gold == 0 and predicted == 1:
                    stats["false_positives"] += 1
            row["binarized_model_answer"] = gold
            row["prediction"] = qa["correct_answer"]
            row["result"] = True
        out.append(row)
    return out, stats


def _fmt(value) -> str:
    return "—" if value is None else f"{float(value):.1f}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluated", required=True, help="evaluated_responses JSON from a CanonArc run")
    parser.add_argument(
        "--presence-cache",
        required=True,
        help="Presence cache directory used by that run (the folder containing <model>/<hash>.json)",
    )
    parser.add_argument(
        "--conversation-input-type",
        default="short",
        choices=["short", "full"],
        help="Must match the run being re-scored (default: short).",
    )
    parser.add_argument(
        "--aggregation-target",
        default="set",
        choices=["set", "part", "conversation"],
        help="Must match the run's --aggregation-target (default: set).",
    )
    parser.add_argument("--json-out", default=None, help="Optional path for full JSON output.")
    args = parser.parse_args(argv)

    results = load_evaluated(args.evaluated)
    presence_by_hash = load_presence_cache(args.presence_cache)
    agent = make_agent(args.conversation_input_type, args.aggregation_target)

    list_rows, list_stats = apply_list_oracle(results, presence_by_hash, agent)
    binary_rows, binary_stats = apply_binary_oracle(results, agent)
    list_binary_rows, _ = apply_binary_oracle(list_rows, agent)

    scenarios = {
        "baseline": results,
        "list-oracle": list_rows,
        "binary-oracle": binary_rows,
        "list+binary-oracle": list_binary_rows,
    }
    reports = {
        name: report_for(agent, to_dataframe(rows, args.conversation_input_type)) for name, rows in scenarios.items()
    }

    header = (
        f"{'scenario':<22} {'All':>7} {'All*':>7} {'AnsQ[L]':>8} {'InfoQ[L]':>9} {'AnsQ[Y/N]':>10} {'InfoQ[Y/N]':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, report in reports.items():
        print(
            f"{name:<22}"
            f"{_fmt(report.get('inaccessible:set:ALL')):>7}"
            f"{_fmt(report.get('inaccessible:set:ALL*')):>7}"
            f"{_fmt(report.get('inaccessible:answerability:list')):>8}"
            f"{_fmt(report.get('inaccessible:info_accessibility:list')):>9}"
            f"{_fmt(report.get('inaccessible:answerability:binary-accuracy')):>10}"
            f"{_fmt(report.get('inaccessible:info_accessibility:binary-accuracy')):>11}"
        )

    print()
    print(
        f"Inaccessible list QAs: {list_stats['list_qas']} | gold-equal turn exists: "
        f"{list_stats['reachable']} | unreachable at any turn: {list_stats['unreachable']} "
        f"(missing presence: {list_stats['missing_presence']})"
    )
    if list_stats["unreachable_examples"]:
        print("Unreachable examples:")
        for item in list_stats["unreachable_examples"]:
            print(f"  {item['set_id']} {item['question_type']}: gold={item['gold']}")
    print(
        f"Inaccessible binary QAs: {binary_stats['binary_qas']} | "
        f"FN={binary_stats['false_negatives']} FP={binary_stats['false_positives']}"
    )
    print()
    print("Diagnostic only: the oracle rows are a mechanism ceiling, not model scores.")

    if args.json_out:
        payload = {
            "source": os.path.abspath(args.evaluated),
            "presence_cache": os.path.abspath(args.presence_cache),
            "conversation_input_type": args.conversation_input_type,
            "aggregation_target": args.aggregation_target,
            "list_stats": list_stats,
            "binary_stats": binary_stats,
            "reports": reports,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote {args.json_out}")


if __name__ == "__main__":
    main()
