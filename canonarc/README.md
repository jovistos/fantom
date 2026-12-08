# FANToM × CanonArc

This is a **fork** of the upstream [FANToM](https://github.com/hyunwookim/fantom)
benchmark that adds a **CanonArc** evaluation harness. The guiding rule is simple:

> The upstream FANToM tree stays untouched at the repository root. Everything
> this fork adds lives under `canonarc/`.

That separation is deliberate: CanonArc is an external, actively developed
library. Keeping the adapter and all fork-only material in one directory makes it
possible to audit, upgrade, or temporarily disable the integration without
rewriting the benchmark code or fighting merges with upstream FANToM.

## Layout

```text
<repo root>/                       # upstream FANToM — untouched
├── README.md                      # upstream FANToM README
├── LICENSE                        # upstream license
├── environment.yml                # upstream conda env (Python 3.9)
├── eval_fantom.py                 # upstream evaluator
├── agents/                        # upstream agents
├── task/                          # upstream dataset loader
├── assets/                        # upstream assets
├── data/fantom/                   # upstream benchmark dataset (tracked)
│   ├── fantom_v1.json
│   └── .built
├── .gitignore                     # upstream, extended with fork-only ignores
│
└── canonarc/                      # EVERYTHING this fork adds
    ├── README.md                  # this file
    ├── pyproject.toml             # package + entry points + tool config
    ├── requirements-canonarc.txt  # pinned harness dependencies
    ├── .env.example               # provider keys template (copy to .env)
    │
    ├── fantom_canonarc/           # the integration package
    │   ├── config.py              # paths / .env bootstrap
    │   ├── compat.py              # token stats, progress, extra metrics
    │   ├── eval_base.py           # harness-patched upstream evaluator (pinned fork)
    │   ├── model_loader.py        # provider routing
    │   ├── model_openai_compat.py # DeepSeek / Gemini / OpenAI / LM Studio backend
    │   ├── dialogue.py            # transcript parsing
    │   ├── presence.py            # presence cache + validation
    │   ├── ingestion.py           # conversation -> in-memory CanonArc World/Timeline
    │   ├── prompts.py             # CanonArc-projected prompts
    │   ├── list_resolution.py     # turn answers -> query_awareness()
    │   ├── agent.py               # CanonArcFantomEvalAgent
    │   ├── cli.py                 # CanonArc eval CLI
    │   ├── raw_cli.py             # resumable raw baseline CLI
    │   ├── reporting.py           # token tables / report sync
    │   ├── benchmark.py           # raw + CanonArc resumable runner
    │   ├── oracle.py              # diagnostic oracle re-score
    │   ├── embeddings.py          # pluggable retrieval embedders
    │   ├── structured.py          # structured-output validation
    │   └── doctor.py              # environment / provenance audit
    │
    ├── tests/                     # pytest suite for the package
    │
    ├── scripts/                   # thin CLI entry points
    │   ├── eval_fantom_canonarc.py  # -> fantom_canonarc.cli
    │   ├── eval_fantom_raw.py       # -> fantom_canonarc.raw_cli
    │   ├── run_benchmark.py         # -> fantom_canonarc.benchmark
    │   └── oracle_rescore.py        # -> fantom_canonarc.oracle
    │
    ├── docs/
    │   ├── results/               # benchmark write-ups (flat model results)
    │   └── notebooks/
    │       └── FANTOM_LABEL_SEMANTICS_SAMPLES.ipynb
    │
    ├── report/                    # Quarto technical report
    │
    └── outputs/                   # generated at runtime (git-ignored)
        ├── cache/                 # resumable per-model responses
        ├── results/               # reports, token stats, usage tables
        ├── logs/
        ├── tmp/                   # scratch/audit scripts
        └── hf_cache/              # Hugging Face metrics/models caches
```

Run commands from the repository root; only the upstream files sit there, and
`fantom_canonarc.config` points the harness at both trees.

## Installation

Use the local CanonArc library checkout in `../canonarc` (the repo in `WORK/`), so
the harness always runs the latest version you are developing there.

> The upstream `environment.yml` targets Python 3.9 and is kept only for the
> original FANToM harness. CanonArc requires Python >= 3.11; use the venv /
> `requirements-canonarc.txt` instructions below for the integration.

```bash
cd /home/jovis/Documents/WORK/fantom
python -m venv .venv
source .venv/bin/activate

# Harness dependencies (pinned to a known-good set)
pip install -r canonarc/requirements-canonarc.txt

# Latest CanonArc from the sibling checkout (editable)
pip install -e ../canonarc

# This integration package (editable)
pip install -e canonarc
```

`uv` users can instead run `uv sync`, which uses the
`[tool.uv.sources] canonarc = { path = "../../canonarc", editable = true }`
mapping in `canonarc/pyproject.toml`. Because the project file now lives in
`canonarc/`, run either `cd canonarc && uv sync` or `uv sync --project canonarc`.

Create a local `.env` from `.env.example` and fill in the keys you use:

```bash
cp canonarc/.env.example canonarc/.env
```

The real `.env` is git-ignored; only `.env.example` is committed. The loader also
accepts a legacy `<repo root>/.env` for checkouts created before the split.

## Running

```bash
# CanonArc-projected evaluation
python canonarc/scripts/eval_fantom_canonarc.py --model deepseek-flash

# Raw baseline with the same resumable cache / token stats
python canonarc/scripts/eval_fantom_raw.py --model deepseek-flash

# Raw + CanonArc, per-model cache, fully resumable
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --batch-size 10 --max-workers 10

# Representative 20% stratified subsample (nested & progressive: running 0.1
# then 0.2 reuses 100% of cached 0.1 inferences and runs only the new 0.1)
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --sample-fraction 0.2 --sample-seed 99

# Check progress of a resumable run
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --status

# Full-conversation split, labeled `long-context` so it never collides with
# the short-input reports (`--input-label` only renames artifacts; the prompt
# context is still controlled by --conversation-input-type)
python canonarc/scripts/run_benchmark.py --model local/google/gemma-4-12b --quant 4b \
    --reasoning-effort off --conversation-input-type full \
    --input-label long-context --sample-fraction 0.1 --sample-seed 99

# Audit which CanonArc checkout / dataset / keys are active
python -m fantom_canonarc.doctor
# strict mode returns non-zero if CanonArc or the dataset is missing
python -m fantom_canonarc.doctor --strict

# Diagnostic oracle re-score of an existing run
python canonarc/scripts/oracle_rescore.py \
    --evaluated canonarc/outputs/cache/<model_tag>/canonarc/evaluated_responses_*.json \
    --presence-cache canonarc/outputs/cache/<model_tag>/canonarc/presence_cache
```

Installed console scripts are equivalent shortcuts: `fantom-canonarc`,
`fantom-raw`, `fantom-benchmark`, `fantom-oracle`, and `fantom-doctor`.

All generated artifacts default to `canonarc/outputs/` (`results/`, `cache/`,
`logs/`, `tmp/`) and are git-ignored.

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

## Tests

```bash
pytest canonarc/tests          # from the repo root
# or: cd canonarc && pytest
```

## Results and report

- `docs/results/` — model-by-model benchmark write-ups (raw vs. CanonArc).
- `report/` — Quarto technical report; render with
  `cd canonarc/report && quarto render`.
- `outputs/results/` — generated JSON reports the Quarto report reads.

## What is (and is not) copied

Copied from the previous workspace:

- the benchmark dataset (`data/fantom/fantom_v1.json` + `.built`),
- the `.env` keys and environment files (now under `canonarc/`),
- the harness logic, refactored into `canonarc/fantom_canonarc/`.

Intentionally **not** copied at refactor time:

- `BENCHMARKS*.md` (model result write-ups),
- inference data, diagnostic caches, smoke runs, and scratch audit scripts
  (now regenerated under `canonarc/outputs/`),
- the previous `.venv` and `__pycache__` directories.

Subsequently transferred (2026-12-02): the complete **`qwen/qwen3.8-27b`
`n=ALL`** inference results — raw and `canonarc` v4, for both
`--no-think` and `--reasoning-effort low` — into
`canonarc/outputs/cache/qwen3.8-27b_4b_{nothink,reason-low}_short/` and
`canonarc/outputs/results/`. The dataset is ready to use and
`task/dataset_loader.py` reports `Already built at data/fantom`. See
[`docs/results/QWEN_NALL_RESULTS.md`](docs/results/QWEN_NALL_RESULTS.md) for the
result write-up.

## Upgrading CanonArc

CanonArc upgrades should not require touching the upstream FANToM files:

1. Pull the latest `../canonarc` checkout.
2. Reinstall it if needed: `pip install -e ../canonarc`.
3. Run the smoke tests: `pytest canonarc/tests`.
4. Run a small live check:
   `python canonarc/scripts/eval_fantom_canonarc.py --model deepseek-flash --max-sets 2`.
5. If CanonArc changed an API, update only the adapter modules
   (`ingestion.py`, `prompts.py`, `list_resolution.py`, `agent.py`).

## Upgrading FANToM upstream

`canonarc/fantom_canonarc/eval_base.py` is a pinned fork of upstream
`eval_fantom.py`. It exists only because the harness needs resumable inference,
configurable output dirs, batched belief embeddings, and richer metrics. When
upstream `eval_fantom.py` changes:

```bash
diff -u eval_fantom.py canonarc/fantom_canonarc/eval_base.py
```

Port upstream-only hunks into `eval_base.py`; keep the harness-specific diff
small and documented in that file's module docstring. The upstream file itself
is never edited, so `git merge`/rebase with the original repository stays clean.

## Provenance

The harness was refactored from the previous `fantom_old` workspace:

- `eval_fantom_canonarc.py` → `fantom_canonarc/{agent,ingestion,prompts,presence,dialogue,list_resolution,cli}.py`
- `run_benchmark.py` → `fantom_canonarc/{benchmark,reporting}.py`
- `oracle_rescore.py` → `fantom_canonarc/oracle.py`
- patched `eval_fantom.py` → `fantom_canonarc/eval_base.py`
- patched `agents/load_model.py` + `agents/openai_compat.py` → `fantom_canonarc/{model_loader,model_openai_compat}.py`
- `agents/base.py` detailed-interaction helpers → `fantom_canonarc/model_loader.py` (`DetailedAgentAdapter`)

The refactor keeps behaviour and CLI compatibility with the previous harness
while making the dependency on CanonArc explicit and upgradeable.
