"""Reusable, resumable FANToM benchmark runner (Raw vs. CanonArc).

Features:
- Per-model cache directory under canonarc/outputs/cache/<model_tag>/ containing:
    - manifest.json
    - progress.json (live samples completed, remaining, rate, ETA)
    - raw/ (JSONL cache with prompts, responses, reasoning traces, per-sample
      tokens, reports, TOKEN_STATS)
    - canonarc/ (same + presence_cache/ with per-conversation segments and
      ingestion usage)
- Fully resumable across interruptions at any sample index.
- Parallelism aligned with LM Studio's PARALLEL slot count
  (--batch-size / --max-workers).
- Prints per-prompt-type token usage percentiles to help tune LM Studio
  context/max_tokens.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from fantom_canonarc.config import DEFAULT_CACHE_ROOT, PROJECT_ROOT
from fantom_canonarc.reporting import (
    format_duration,
    make_model_tag,
    print_token_stats_table,
    sync_reports_to_results,
)
from fantom_canonarc.sampling import DEFAULT_SAMPLE_SEED, validate_sampling_args

DEFAULT_CACHE_ROOT = Path(DEFAULT_CACHE_ROOT)


def run_mode(
    mode: str,
    args: argparse.Namespace,
    model_cache_dir: Path,
    progress_file: Path,
) -> None:
    canonarc_ver = (
        re.sub(r"[^A-Za-z0-9._-]+", "_", args.canonarc_version.strip()).strip("._-")
        if getattr(args, "canonarc_version", None)
        else ""
    )
    mode_subdir = f"canonarc_{canonarc_ver}" if (mode == "canonarc" and canonarc_ver) else mode
    mode_dir = model_cache_dir / mode_subdir
    mode_dir.mkdir(parents=True, exist_ok=True)

    module = "fantom_canonarc.raw_cli" if mode == "raw" else "fantom_canonarc.cli"
    cmd = [
        sys.executable,
        "-m",
        module,
        "--model",
        args.model,
        "--batch-size",
        str(args.batch_size),
        "--max-workers",
        str(args.max_workers),
        "--conversation-input-type",
        args.conversation_input_type,
        "--output-dir",
        str(mode_dir),
        "--progress-file",
        str(progress_file),
    ]
    if getattr(args, "input_label", None):
        cmd.extend(["--input-label", args.input_label])
    if args.max_sets is not None:
        cmd.extend(["--max-sets", str(args.max_sets)])
    if getattr(args, "sample_fraction", None) is not None:
        cmd.extend(["--sample-fraction", str(args.sample_fraction)])
        cmd.extend(["--sample-seed", str(getattr(args, "sample_seed", DEFAULT_SAMPLE_SEED))])
    if args.no_think:
        cmd.append("--no-think")
    if getattr(args, "reasoning_effort", None):
        cmd.extend(["--reasoning-effort", args.reasoning_effort])
    run_tag = getattr(args, "run_tag", None)
    if run_tag:
        cmd.extend(["--run-tag", run_tag])
    if mode == "canonarc" and getattr(args, "canonarc_embedder", None):
        cmd.extend(["--canonarc-embedder", args.canonarc_embedder])
    if mode == "canonarc" and getattr(args, "canonarc_top_k_episodes", None):
        cmd.extend(["--canonarc-top-k-episodes", str(args.canonarc_top_k_episodes)])
    if mode == "canonarc":
        presence_dir = mode_dir / "presence_cache"
        cmd.extend(["--presence-cache-dir", str(presence_dir)])
        cmd.extend(["--ingest-workers", str(args.max_workers)])
        if canonarc_ver:
            cmd.extend(["--canonarc-version", canonarc_ver])
        cmd.extend(["--canonarc-binary-mode", getattr(args, "canonarc_binary_mode", "strict")])
        cmd.extend(["--canonarc-binary-context", getattr(args, "canonarc_binary_context", "marked")])
        cmd.extend(["--canonarc-binary-reference", getattr(args, "canonarc_binary_reference", "with")])
        cmd.extend(["--canonarc-list-mode", getattr(args, "canonarc_list_mode", "turn")])

    print(f"\n{'=' * 72}")
    print(f"[Benchmark] Starting mode={mode} | model={args.model} | cache={mode_dir}")
    print(f"[Benchmark] Command: {' '.join(cmd)}")
    print(f"{'=' * 72}\n", flush=True)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"[Benchmark] mode={mode} exited with code {proc.returncode}")

    elapsed = time.perf_counter() - t0
    print(f"\n[Benchmark] Completed mode={mode} in {format_duration(elapsed)}", flush=True)
    sync_reports_to_results(mode_dir)

    for ts_file in sorted(mode_dir.glob("TOKEN_STATS_*.json")):
        print_token_stats_table(f"{args.model} ({mode})", ts_file)


def show_status(model_cache_dir: Path) -> None:
    progress_file = model_cache_dir / "progress.json"
    if progress_file.exists():
        p = json.loads(progress_file.read_text(encoding="utf-8"))
        print(
            f"[Status] mode={p.get('mode')} phase={p.get('phase')} | "
            f"{p.get('completed')}/{p.get('total')} ({p.get('pct')}%) | "
            f"remaining={p.get('remaining')} | rate={p.get('rate_qps')} q/s | "
            f"ETA={format_duration(p.get('eta_s'))} | updated={p.get('updated_at')}"
        )
    else:
        print(f"[Status] No progress.json found in {model_cache_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run resumable FANToM Raw & CanonArc benchmarks with per-model caching."
    )
    parser.add_argument("--model", type=str, required=True, help="Model identifier, e.g. local/qwen/qwen3.8-27b")
    parser.add_argument(
        "--canonarc-embedder",
        type=str,
        default=None,
        help=(
            "Embedder used inside CanonArc retrieval (default: offline n-gram hashing). "
            "Use 'lmstudio:<model>' for an OpenAI-compatible endpoint."
        ),
    )
    parser.add_argument(
        "--canonarc-top-k-episodes",
        type=int,
        default=None,
        help=(
            "Cap CanonArc retrieval to the top-K ranked episodes (default: all POV-visible "
            "episodes). A small K makes the episode ranker/embedder affect the prompt."
        ),
    )
    parser.add_argument("--quant", type=str, default=None, help="Quantization label for cache/table metadata, e.g. 4b")
    parser.add_argument("--modes", nargs="+", choices=["raw", "canonarc"], default=["raw", "canonarc"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--conversation-input-type", type=str, default="short", choices=["short", "full"])
    parser.add_argument(
        "--input-label",
        type=str,
        default=None,
        help=(
            "Optional label used in report/cache filenames and the cache directory instead of "
            "the conversation input type (e.g. --conversation-input-type full --input-label "
            "long-context). Does not change which context is shown to the model."
        ),
    )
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
        help=(
            "Reasoning effort sent to models that support it (LM Studio: "
            "off/low/medium/xhigh/on). 'off' is sent as 'none'. Mutually exclusive "
            "with --no-think, which also forces 'none'. The effort is included in "
            "the cache tag and report filename."
        ),
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help=(
            "Optional tag inserted into report filenames so a run with a different "
            "generation config (e.g. model-level thinking disabled) never overwrites "
            "another run's reports. Defaults to 'nothink' when --no-think is set."
        ),
    )
    parser.add_argument("--cache-root", type=str, default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument(
        "--canonarc-version",
        type=str,
        default=None,
        help=(
            "Optional version tag for CanonArc runs (e.g. 'v2'), isolating cache "
            "in canonarc_<ver>/ and tagging report filenames."
        ),
    )
    parser.add_argument(
        "--canonarc-binary-mode",
        type=str,
        default="strict",
        choices=["strict", "direct", "paraphrase"],
        help="CanonArc binary Y/N prompt mode (default: strict = v0.2.0 behavior).",
    )
    parser.add_argument(
        "--canonarc-binary-context",
        type=str,
        default="marked",
        choices=["marked", "plain"],
        help="CanonArc binary gap framing (default: marked).",
    )
    parser.add_argument(
        "--canonarc-binary-reference",
        type=str,
        default="with",
        choices=["with", "without"],
        help="Include the gold answer in info-accessibility binaries (default: with).",
    )
    parser.add_argument(
        "--canonarc-list-mode",
        "--list-mode",
        dest="canonarc_list_mode",
        type=str,
        default="turn",
        choices=["turn", "span", "cohort", "cohort-oracle"],
        help=(
            "CanonArc list prompt/resolution mode (default: turn). 'cohort' and 'cohort-oracle' "
            "are opt-in diagnostic modes reporting model-answer and cohort-resolved scores side-by-side."
        ),
    )
    parser.add_argument("--status", action="store_true", default=False, help="Print current progress and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.no_think and args.reasoning_effort:
        parser.error("--no-think and --reasoning-effort are mutually exclusive")
    try:
        validate_sampling_args(args.max_sets, args.sample_fraction)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.run_tag:
        if args.no_think:
            args.run_tag = "nothink"
        elif args.reasoning_effort:
            args.run_tag = f"reason-{args.reasoning_effort}"

    tag = make_model_tag(
        args.model,
        args.quant,
        args.no_think,
        args.conversation_input_type,
        args.reasoning_effort,
        input_label=args.input_label,
    )
    model_cache_dir = Path(args.cache_root) / tag
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    progress_file = model_cache_dir / "progress.json"

    if args.status:
        show_status(model_cache_dir)
        return

    manifest = {
        "model": args.model,
        "quant": args.quant,
        "thinking": not args.no_think,
        "reasoning_effort": getattr(args, "reasoning_effort", None),
        "run_tag": getattr(args, "run_tag", None),
        "conversation_input_type": args.conversation_input_type,
        "input_label": getattr(args, "input_label", None),
        "max_sets": args.max_sets,
        "sample_fraction": args.sample_fraction,
        "sample_seed": args.sample_seed if args.sample_fraction is not None else None,
        "batch_size": args.batch_size,
        "max_workers": args.max_workers,
        "modes": args.modes,
        "canonarc_embedder": getattr(args, "canonarc_embedder", None),
        "canonarc_top_k_episodes": getattr(args, "canonarc_top_k_episodes", None),
        "cache_dir": str(model_cache_dir),
        "canonarc_variants": {
            "binary_mode": getattr(args, "canonarc_binary_mode", "strict"),
            "binary_context": getattr(args, "canonarc_binary_context", "marked"),
            "binary_reference": getattr(args, "canonarc_binary_reference", "with"),
            "list_mode": getattr(args, "canonarc_list_mode", "turn"),
        },
        "started_at": datetime.now(UTC).isoformat(),
    }
    (model_cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for mode in args.modes:
        run_mode(mode, args, model_cache_dir, progress_file)

    manifest["completed_at"] = datetime.now(UTC).isoformat()
    (model_cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Benchmark] All requested modes complete. Full cache saved in: {model_cache_dir}")


if __name__ == "__main__":
    main()
