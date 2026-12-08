"""Command-line entry point for the CanonArc FANToM evaluation."""

from __future__ import annotations

import argparse

from fantom_canonarc.agent import CanonArcFantomEvalAgent
from fantom_canonarc.config import DEFAULT_PRESENCE_CACHE_DIR
from fantom_canonarc.sampling import DEFAULT_SAMPLE_SEED, validate_sampling_args


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate FANToM using CanonArc epistemic state & POV projection")
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument(
        "--canonarc-embedder",
        type=str,
        default=None,
        help=(
            "Embedder used inside CanonArc retrieval (default: offline n-gram hashing). "
            "Use 'lmstudio:<model>' for an OpenAI-compatible endpoint, e.g. "
            "'lmstudio:text-embedding-nomic-embed-text-v1.5'."
        ),
    )
    parser.add_argument(
        "--canonarc-top-k-episodes",
        type=int,
        default=None,
        help=(
            "Cap CanonArc retrieval to the top-K ranked episodes. Default keeps every "
            "POV-visible episode (len(turns)+5); a small K makes the episode ranker — and "
            "therefore the CanonArc embedder — actually affect the projected prompt."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--conversation-input-type",
        type=str,
        default="short",
        choices=["short", "full"],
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
    )
    parser.add_argument("--existing-response-file-name", type=str, default=None)
    parser.add_argument("--use-cot", type=bool, default=False)
    parser.add_argument("--max-sets", type=int, default=None)
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=None,
        help=(
            "Evaluate on a deterministic stratified subsample of this fraction of the "
            "dataset, in (0, 1] (e.g. 0.2 for a representative 20%% sample). "
            "Mutually exclusive with --max-sets."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help=f"Random seed for --sample-fraction stratified sampling (default: {DEFAULT_SAMPLE_SEED}).",
    )
    parser.add_argument("--no-think", action="store_true", default=False)
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        choices=["off", "low", "medium", "high", "xhigh"],
        help="Reasoning effort for models that support it (LM Studio reasoning_effort). "
        '"off" is sent as "none"; --no-think also forces "none".',
    )
    parser.add_argument(
        "--ingest-workers",
        type=int,
        default=None,
        help="Number of concurrent workers for CanonArc presence extraction (defaults to model executor workers).",
    )
    parser.add_argument(
        "--presence-cache-dir",
        type=str,
        default=DEFAULT_PRESENCE_CACHE_DIR,
        help="Directory for disk-cached CanonArc presence segments keyed by (model, sha256(context)).",
    )
    parser.add_argument(
        "--no-presence-cache",
        action="store_true",
        default=False,
        help="Disable disk caching of extracted presence segments.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent worker threads for API/LM Studio calls (defaults to batch-size).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save/resume model responses, reports, and token stats (defaults to canonarc/outputs/results).",
    )
    parser.add_argument(
        "--canonarc-version",
        type=str,
        default=None,
        help="Optional version tag appended to CanonArc report/cache filenames (e.g. 'v2').",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help=(
            "Optional tag inserted into report/cache filenames (e.g. 'nothink') so a run with a "
            "different generation config never overwrites another run's reports."
        ),
    )
    parser.add_argument(
        "--canonarc-binary-mode",
        type=str,
        default="strict",
        choices=["strict", "direct", "paraphrase"],
        help=(
            "Binary Y/N prompt mode: 'strict' (v0.2.0 verbatim/completeness check), "
            "'direct' (FANToM-style 'does X know ...?' on the same POV-filtered transcript), "
            "or 'paraphrase' (direct plus explicit tolerance for paraphrase/partial knowledge)."
        ),
    )
    parser.add_argument(
        "--canonarc-binary-context",
        type=str,
        default="marked",
        choices=["marked", "plain"],
        help=(
            "Binary prompt gap framing: 'marked' keeps the 'absent/unobserved gap' cues; "
            "'plain' removes the leading absence statement and neutralises gap markers."
        ),
    )
    parser.add_argument(
        "--canonarc-binary-reference",
        type=str,
        default="with",
        choices=["with", "without"],
        help=(
            "For info-accessibility binaries, include ('with') or omit ('without') the gold "
            "answer after the fact question."
        ),
    )
    parser.add_argument(
        "--canonarc-list-mode",
        "--list-mode",
        dest="canonarc_list_mode",
        type=str,
        default="turn",
        choices=["turn", "span", "cohort", "cohort-oracle"],
        help=(
            "List-question prompt/resolution mode: 'turn' (default, primary ToM metric) asks for "
            "the turn(s) that state the answer; 'span' asks for the contiguous discussion range; "
            "'cohort' is an opt-in diagnostic deriving the cohort from CanonArc presence-change "
            "intervals anchored by the model's selected turns (no benchmark metadata) and reporting "
            "model-answer and cohort-resolved scores side-by-side; 'cohort-oracle' is an explicit "
            "diagnostic ceiling using FANToM's joining_speaker metadata."
        ),
    )
    parser.add_argument(
        "--progress-file",
        type=str,
        default=None,
        help="Optional JSON file path updated after each batch with progress and ETA.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        validate_sampling_args(args.max_sets, args.sample_fraction)
    except ValueError as exc:
        parser.error(str(exc))

    evaluator = CanonArcFantomEvalAgent(args)
    evaluator.run()


if __name__ == "__main__":
    main()
