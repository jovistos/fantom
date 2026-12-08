# FANToM × CanonArc

This repository combines the original **FANToM** benchmark with a **CanonArc**
evaluation harness. The guiding rule is simple:

> The upstream FANToM tree stays untouched. All CanonArc integration lives in
> `fantom_canonarc/`.

That separation is deliberate: CanonArc is an external, actively developed
library. Keeping the adapter in one package makes it possible to audit,
upgrade, or temporarily disable the integration without rewriting the benchmark
code or fighting merges with upstream FANToM.

## Layout

```text
.
├── eval_fantom.py              # upstream FANToM evaluator (UNTOUCHED)
├── agents/                     # upstream FANToM agents (UNTOUCHED)
├── task/                       # upstream FANToM dataset loader (UNTOUCHED)
├── assets/                     # upstream FANToM assets (UNTOUCHED)
├── README.md                   # upstream FANToM README (UNTOUCHED)
├── environment.yml             # upstream FANToM conda env (UNTOUCHED)
│
├── fantom_canonarc/            # ALL integration code lives here
│   ├── config.py               # paths / .env bootstrap
│   ├── compat.py               # token stats, progress, extra metrics
│   ├── eval_base.py            # harness-patched upstream evaluator (pinned fork)
│   ├── model_loader.py         # provider routing
│   ├── model_openai_compat.py  # DeepSeek / Gemini / OpenAI / LM Studio backend
│   ├── dialogue.py             # transcript parsing
│   ├── presence.py             # presence cache + validation
│   ├── ingestion.py            # conversation -> in-memory CanonArc World/Timeline
│   ├── prompts.py              # CanonArc-projected prompts
│   ├── list_resolution.py      # turn answers -> query_awareness()
│   ├── agent.py                # CanonArcFantomEvalAgent
│   ├── cli.py                  # CanonArc eval CLI
│   ├── raw_cli.py              # resumable raw baseline CLI
│   ├── reporting.py            # token tables / report sync
│   ├── benchmark.py            # raw + CanonArc resumable runner
│   ├── oracle.py               # diagnostic oracle re-score
│   └── doctor.py               # environment / provenance audit
│
├── eval_fantom_canonarc.py     # thin entry point -> fantom_canonarc.cli
├── eval_fantom_raw.py          # thin entry point -> fantom_canonarc.raw_cli
├── run_benchmark.py            # thin entry point -> fantom_canonarc.benchmark
├── scripts/oracle_rescore.py   # thin entry point -> fantom_canonarc.oracle
├── QWEN_NALL_RESULTS.md        # qwen n=ALL result write-up (transferred)
│
├── data/fantom/                # copied benchmark dataset (tracked)
│   ├── fantom_v1.json
│   └── .built
├── data/results/               # generated reports (git-ignored)
└── data/cache/                 # resumable per-model cache (git-ignored)
```

## Installation

Use the local CanonArc checkout in `../canonarc` (the repo in `WORK/`), so the
harness always runs the latest version you are developing there.

> The upstream `environment.yml` targets Python 3.9 and is kept only for the
> original FANToM harness. CanonArc requires Python >= 3.11; use the venv /
> `requirements-canonarc.txt` instructions below for the integration.

```bash
cd /home/jovis/Documents/WORK/fantom
python -m venv .venv
source .venv/bin/activate

# Harness dependencies (pinned to a known-good set)
pip install -r requirements-canonarc.txt

# Latest CanonArc from the sibling checkout (editable)
pip install -e ../canonarc

# This integration package (editable)
pip install -e .
```

`uv` users can instead run `uv sync`, which uses the
`[tool.uv.sources] canonarc = { path = "../canonarc", editable = true }`
mapping in `pyproject.toml`.

Create a local `.env` from `.env.example` and fill in the keys you use. The
real `.env` is git-ignored; only `.env.example` is committed.

## Running

```bash
# CanonArc-projected evaluation
python eval_fantom_canonarc.py --model deepseek-flash

# Raw baseline with the same resumable cache / token stats
python eval_fantom_raw.py --model deepseek-flash

# Raw + CanonArc, per-model cache, fully resumable
python run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --batch-size 10 --max-workers 10

# Representative 20% stratified subsample (nested & progressive: running 0.1
# then 0.2 reuses 100% of cached 0.1 inferences and runs only the new 0.1)
python run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --sample-fraction 0.2 --sample-seed 99

# Check progress of a resumable run
python run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --status

# Full-conversation split, labeled `long-context` so it never collides with
# the short-input reports (`--input-label` only renames artifacts; the prompt
# context is still controlled by --conversation-input-type)
python run_benchmark.py --model local/google/gemma-4-12b --quant 4b \
    --reasoning-effort off --conversation-input-type full \
    --input-label long-context --sample-fraction 0.1 --sample-seed 99

# Audit which CanonArc checkout / dataset / keys are active
python -m fantom_canonarc.doctor
# strict mode returns non-zero if CanonArc or the dataset is missing
python -m fantom_canonarc.doctor --strict

# Diagnostic oracle re-score of an existing run
python scripts/oracle_rescore.py \
    --evaluated data/cache/<model_tag>/canonarc/evaluated_responses_*.json \
    --presence-cache data/cache/<model_tag>/canonarc/presence_cache
```

Common CanonArc-only flags:

| Flag | Meaning |
| --- | --- |
| `--canonarc-binary-mode strict\|direct\|paraphrase` | Binary Y/N prompt style |
| `--canonarc-binary-context marked\|plain` | Keep or neutralise absence-gap markers |
| `--canonarc-binary-reference with\|without` | Include the gold answer in info-accessibility binaries |
| `--canonarc-list-mode turn\|span` | Ask for grounding turns or a contiguous span |
| `--presence-cache-dir PATH` | Reuse extracted presence masks |
| `--ingest-workers N` | Concurrency for ingestion LLM calls |
| `--conversation-input-type short\|full` | Prompt context: set-relevant part (`short`) or whole conversation (`full`) |
| `--input-label LABEL` | Artifact/cache label overriding the input type (e.g. `full` → `long-context`); does not change the prompt context |
| `--canonarc-version TAG` | Isolate a run in `canonarc_<TAG>/` and tag reports |
| `--sample-fraction FLOAT` | Deterministic stratified subsample in `(0, 1]` (all CLIs; mutually exclusive with `--max-sets`) |
| `--sample-seed INT` | Seed for `--sample-fraction` stratified sampling (default: `99`) |
| `--canonarc-embedder SPEC` | CanonArc retrieval embedder (default: offline n-gram hashing). `lmstudio:<model>` uses an OpenAI-compatible `/v1/embeddings` endpoint (e.g. `lmstudio:text-embedding-nomic-embed-text-v1.5`); neural runs get an `_arc-emb-<model>` filename suffix. |

## What is (and is not) copied

Copied from the previous workspace:

- the benchmark dataset (`data/fantom/fantom_v1.json` + `.built`),
- the `.env` keys and environment files,
- the harness logic, refactored into `fantom_canonarc/`.

Intentionally **not** copied at refactor time:

- `BENCHMARKS*.md` (model result write-ups),
- `data/cache/`, `data/results/`, `data/logs/`, `data/tmp/` (inference data,
  diagnostic caches, smoke runs, and scratch audit scripts),
- the previous `.venv` and `__pycache__` directories.

Subsequently transferred (2026-12-02): the complete **`qwen/qwen3.8-27b`
`n=ALL`** inference results — raw and `canonarc` v4, for both
`--no-think` and `--reasoning-effort low` — into
`data/cache/qwen3.8-27b_4b_{nothink,reason-low}_short/` and `data/results/`.
The dataset is ready to use and `task/dataset_loader.py` reports
`Already built at data/fantom`. See
[`QWEN_NALL_RESULTS.md`](QWEN_NALL_RESULTS.md) for the result write-up.

## Upgrading CanonArc

CanonArc upgrades should not require touching the upstream FANToM files:

1. Pull the latest `../canonarc` checkout.
2. Reinstall it if needed: `pip install -e ../canonarc`.
3. Run the smoke tests: `pytest tests/`.
4. Run a small live check:
   `python eval_fantom_canonarc.py --model deepseek-flash --max-sets 2`.
5. If CanonArc changed an API, update only the adapter modules
   (`ingestion.py`, `prompts.py`, `list_resolution.py`, `agent.py`).

## Upgrading FANToM upstream

`fantom_canonarc/eval_base.py` is a pinned fork of upstream `eval_fantom.py`.
It exists only because the harness needs resumable inference, configurable
output dirs, batched belief embeddings, and richer metrics. When upstream
`eval_fantom.py` changes:

```bash
diff -u eval_fantom.py fantom_canonarc/eval_base.py
```

Port upstream-only hunks into `eval_base.py`; keep the harness-specific diff
small and documented in that file's module docstring. The upstream file itself
is never edited, so `git merge`/rebase with the original repository stays clean.

## Provenance

The harness was refactored from the previous `fantom_old` workspace:

- `eval_fantom_canonarc.py` → `fantom_canonarc/{agent,ingestion,prompts,presence,dialogue,list_resolution,cli}.py`
- `run_benchmark.py` → `fantom_canonarc/{benchmark,reporting}.py`
- `scripts/oracle_rescore.py` → `fantom_canonarc/oracle.py`
- patched `eval_fantom.py` → `fantom_canonarc/eval_base.py`
- patched `agents/load_model.py` + `agents/openai_compat.py` → `fantom_canonarc/{model_loader,model_openai_compat}.py`
- `agents/base.py` detailed-interaction helpers → `fantom_canonarc/model_loader.py` (`DetailedAgentAdapter`)

The refactor keeps behaviour and CLI compatibility with the previous harness
while making the dependency on CanonArc explicit and upgradeable.
