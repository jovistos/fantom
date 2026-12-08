"""Resumable raw FANToM baseline entry point.

This exposes the same CLI as upstream ``eval_fantom.py`` but runs the harness
fork in :mod:`fantom_canonarc.eval_base`, so raw and CanonArc runs share the
same resumable cache format, token statistics, and metric implementation.
"""

from __future__ import annotations

import argparse

from fantom_canonarc.eval_base import FantomEvalAgent
from fantom_canonarc.sampling import DEFAULT_SAMPLE_SEED, validate_sampling_args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="arguments for evaluation of FANToM dataset with models")
    parser.add_argument("--model", type=str, help="name of the model to run evaluation")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size for evaluation")
    parser.add_argument(
        "--conversation-input-type",
        type=str,
        default="short",
        choices=["short", "full"],
        help="whether to use short or full conversation input",
    )
    parser.add_argument(
        "--input-label",
        type=str,
        default=None,
        help=(
            "Optional label used in report/cache filenames instead of the conversation input "
            "type (e.g. --conversation-input-type full --input-label long-context). Does not "
            "change which context is shown to the model."
        ),
    )
    parser.add_argument(
        "--aggregation-target",
        type=str,
        default="set",
        choices=["set", "part", "conversation"],
        help=(
            "whether to aggregate the ALL scores at the set, part, or conversation "
            "level. As the level increases, the task will be more difficult"
        ),
    )
    parser.add_argument(
        "--existing-response-file-name",
        type=str,
        default=None,
        help="name of the response file that you want to recompute the report for",
    )
    parser.add_argument("--use-cot", type=bool, default=False, help="whether to use cot or not")
    parser.add_argument(
        "--max-sets",
        type=int,
        default=None,
        help="optional limit on number of conversation sets to evaluate (for fast smoke tests)",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=None,
        help=(
            "evaluate on a deterministic stratified subsample of this fraction of the "
            "dataset, in (0, 1] (e.g. 0.2 for a representative 20%% sample). "
            "Mutually exclusive with --max-sets."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help=f"random seed for --sample-fraction stratified sampling (default: {DEFAULT_SAMPLE_SEED})",
    )
    parser.add_argument(
        "--no-think",
        action="store_true",
        default=False,
        help="append /no_think for Qwen3 models to run standard non-CoT evaluation",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["off", "low", "medium", "high", "xhigh"],
        help=(
            "Reasoning effort for models that support it (LM Studio reasoning_effort). "
            '"off" is sent as "none"; --no-think also forces "none".'
        ),
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help=(
            "Optional tag inserted into output/report filenames (e.g. 'nothink') so a "
            "run with a different generation config never overwrites another run's reports."
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="max concurrent worker threads for API/LM Studio calls (defaults to batch-size)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "directory to save/resume model responses, reports, and token stats "
            "(defaults to canonarc/outputs/results)"
        ),
    )
    parser.add_argument(
        "--progress-file",
        type=str,
        default=None,
        help="optional JSON file path updated after each batch with progress and ETA",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_sampling_args(args.max_sets, args.sample_fraction)
    except ValueError as exc:
        parser.error(str(exc))
    evaluator = FantomEvalAgent(args)
    evaluator.run()


if __name__ == "__main__":
    main()
