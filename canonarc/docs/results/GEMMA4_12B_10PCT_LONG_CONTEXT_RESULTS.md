# `google/gemma-4-12b` — 10% FANToM **full-context (`long-context`)** slice — raw vs CanonArc v11 (no-think)

**Scope.** First run in this repo on the **full-conversation** split rather than the
short set-relevant input used by every other `REPORT_short_input_*` run. One model,
one generation regime, one deterministic 10% slice:

| | |
| :--- | :--- |
| Model | `google/gemma-4-12b`, Q4_K_M, no thinking (`reasoning_effort="none"`) |
| Input type | `--conversation-input-type full` (whole conversation, ~1.9× the short context) |
| Filename label | `long-context` (via the new `--input-label` flag, so it never collides with `short`) |
| Slice | `--sample-fraction 0.1 --sample-seed 99`, set-level aggregation |
| Sets / questions | **87 / 1,285** across **87** conversations (short reference: 87 / 1,277 across 86) |
| Inaccessible / control sets | **77 / 10** after full-context reclassification (short reference: 64 / 23) |
| Serving | LM Studio, 32,768-token context, 4 parallel slots, 4 workers |
| Retrieval embedder | default offline n-gram hashing (no neural embedder) |

Wall clock: raw **27m 47s**, CanonArc **40m 14s** (≈68 min total). No truncated
responses and no retry storms in either run.

## 1. Headline — long-context slice (inaccessible scenario)

| Metric | long raw | long CA v11 | Δ (CA − raw) |
| :--- | ---: | ---: | ---: |
| ALL* (strict set conjunction) | 3.9 | **45.5** | +41.6 |
| ALL (5-type conjunction) | 6.5 | 49.4 | +42.9 |
| BeliefQ [Choice] | 85.1 | 90.1 | +5.0 |
| BeliefQ [Dist.] | 26.7 | 82.2 | +55.4 |
| Belief token-F1 | 27.4 | 49.6 | +22.2 |
| AnsQ [List] | 19.5 | 70.1 | +50.6 |
| AnsQ [Y/N] weighted F1 | 72.9 | 89.8 | +16.9 |
| InfoQ [List] | 42.9 | 76.6 | +33.8 |
| InfoQ [Y/N] weighted F1 | 81.9 | 90.0 | +8.1 |
| Fact token-F1 | 45.7 | 45.7 | 0.0 |
| First-order | 21.2 | 78.8 | +57.6 |
| Second-order | 37.1 | 88.6 | +51.4 |
| Second-order acyclic | 55.6 | 88.9 | +33.3 |

Fully-correct inaccessible sets: raw **3/77** (3.9%), CanonArc **35/77** (45.5%).
CanonArc remains the dominant lever on the full split, but the absolute level is
below the short-input run (34/64, 53.1%).

## 2. Does CanonArc's lift grow with longer distractors? — No (on this slice)

| Metric | short slice | long slice |
| :--- | ---: | ---: |
| raw ALL* | 0.0 (0/64) | 3.9 (3/77) |
| CanonArc ALL* | 53.1 (34/64) | 45.5 (35/77) |
| **CanonArc lift** | **+53.1 pp** | **+41.6 pp** |
| raw ALL | 1.6 | 6.5 |
| CanonArc ALL | 59.4 | 49.4 |
| **ALL lift** | **+57.8 pp** | **+42.9 pp** |

- CanonArc's *absolute* number of fully-correct inaccessible sets barely moves
  (**34 → 35**), but the long slice has a larger and stricter base
  (**64 → 77** sets): the `full` accessibility rule marks more sets as containing
  inaccessible questions (642 → 753 dataset-wide), so a proportional 10% slice
  carries more of them. That denominator is a substantial part of the headline
  gap, not a collapse in CanonArc quality.
- Raw also moves off the floor (0.0 → 3.9), which mechanically shrinks the lift.
- The two 10% slices are **not the same sets**: only **12 / 87** sets overlap
  (41 conversations overlap). On the **10 sets that are inaccessible in both
  slices**, the per-set outcomes are *identical* across input types:
  raw **0/10** (short) vs **0/10** (long), CanonArc **8/10** (short) vs **8/10**
  (long), with the same sets correct and incorrect. On this matched subset, longer
  distractors changed nothing.

**Interpretation.** CanonArc's projection removes turns a POV character did *not*
observe; it does not remove observed-but-irrelevant turns. `full_context` adds
other parts of the same conversation, much of which the character did observe, so
the extra text survives projection and acts as a distractor for both pipelines.
Hence the lift stays large but does not grow.

## 3. Token economics — per-query savings do grow

Token accounting (same runs, no reasoning tokens):

| Run | QA prompt tok | QA compl tok | Ingestion tok | Total tok |
| :--- | ---: | ---: | ---: | ---: |
| short raw | 1,124,196 | 51,076 | — | 1,175,272 |
| short CA v11 | 994,788 | 37,711 | 274,919 | 1,307,418 |
| long raw | 1,910,891 | 56,446 | — | 1,967,337 |
| long CA v11 | 1,652,665 | 47,579 | 418,436 | 2,118,680 |

Break-even form `T_arc(k) = C_ing + k·c_arc` (all totals per query/conversation):

| | short | long | change |
| :--- | ---: | ---: | ---: |
| queries per conversation `k` | 14.85 | 14.77 | ≈ same |
| raw total tok/Q `c_raw` | 920.3 | 1,531.0 | +66% |
| CanonArc QA tok/Q `c_arc` | 808.5 | 1,323.1 | +64% |
| **saving/Q `c_raw − c_arc`** | **111.8 (12.1%)** | **207.9 (13.6%)** | **+86% absolute, +1.5 pp** |
| ingestion tok/conversation `C_ing` | 3,197 | 4,810 | +50% |
| **break-even `k* = C_ing / saving`** | **28.6** | **23.1** | **−5.5 queries** |
| net token overhead at `k ≈ 14.8` | +11.2% | +7.7% | −3.5 pp |

So the "token savings grow" hypothesis is **partly confirmed**: per-query savings
almost double and CanonArc breaks even at a *lower* query density on long
context, because the projected prompt is always shorter than the full transcript.
But the *percentage* saving only inches up (12.1% → 13.6%) — the full transcript
inflates both sides of the ratio — and on a sparse 10% slice CanonArc is still net
token-positive.

## 4. Control task (10 fully accessible long-context sets)

| Metric | long raw | long CA v11 |
| :--- | ---: | ---: |
| ALL* | 10.0 (1/10) | 20.0 (2/10) |
| ALL | 10.0 | 30.0 |
| BeliefQ [Choice] | 80.8 | 78.8 |
| BeliefQ [Dist.] | 84.6 | 71.2 |
| AnsQ [List] | 60.0 | 70.0 |
| InfoQ [List] | 80.0 | 70.0 |
| Fact token-F1 | 45.7 | 45.7 |

With only **10** control sets this is noise-level; it does not meaningfully test
the short-slice CanonArc control regression (short: raw 17.4 vs CA 8.7 over 23
sets).

## 5. Caveats

- **Different slices.** Short and long 10% samples share only 12/87 sets
  (10 inaccessible). Cross-slice ALL* differences are mostly composition, not
  context length; the within-slice lift and the 10-set matched check are the
  sound comparisons here.
- **Full-input scoring is stricter by construction.** Upstream marks a set
  inaccessible when the list question has wrong answers under full input, giving
  77 inaccessible sets vs 64 on short; `no:long` binaries are also retained
  (re-scoring ALL* with them dropped leaves 3.9 / 45.5 / 0.0 / 53.1 unchanged).
- **10% noise.** One set is worth 1.3 pp of long-slice ALL* (1/77) and 1.6 pp on
  the short slice (1/64); the 11.6 pp lift gap is only a handful of sets on
  different bases, so treat it as directional.
- **"Long-context" here is ~2× the short transcript, not 32k tokens.** Long raw
  prompt-token p50/p95/max = 1,486 / 1,797 / 1,956; long CanonArc =
  1,360 / 1,860 / 2,190.
- **One model, one seed, no thinking.** Gemma's `low`/`medium`/`high` all enable
  its single thinking mode, so a "reasoning" long-context run is a separate,
  much more expensive experiment.
- **CanonArc prompt percentiles cross.** On long context CanonArc's median prompt
  is shorter (1,360 vs 1,486) but its p95/max are *longer* (1,860/2,190 vs
  1,797/1,956), so savings are not uniform across question types.

## 6. Reproduce

```bash
# LM Studio: google/gemma-4-12b, 32768 ctx, 4 parallel slots
HF_HOME=$PWD/canonarc/outputs/hf_cache .venv/bin/python canonarc/scripts/run_benchmark.py \
    --model local/google/gemma-4-12b --quant 4b \
    --reasoning-effort off \
    --conversation-input-type full --input-label long-context \
    --sample-fraction 0.1 --sample-seed 99 \
    --batch-size 4 --max-workers 4 --canonarc-version v11 \
    --modes raw canonarc
```

`--input-label` only changes artifact names; `--conversation-input-type full`
selects the full transcript. Without the label the same run would be written as
`*_full_input_*`.

## 7. Artifacts

- Reports: [`REPORT_long-context_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json`](canonarc/outputs/results/REPORT_long-context_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json),
  [`REPORT_long-context_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json`](canonarc/outputs/results/REPORT_long-context_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json)
- Control: [`control_task_report_long-context_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json`](canonarc/outputs/results/control_task_report_long-context_input_gemma-4-12b_reason-off_strat0.1_s99_cot-False.json),
  [`control_task_report_long-context_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json`](canonarc/outputs/results/control_task_report_long-context_input_gemma-4-12b_canonarc_v11_reason-off_strat0.1_s99_cot-False.json)
- Usage / token stats: `USAGE_*` and `TOKEN_STATS_*` with the same suffixes.
- Cache: `canonarc/outputs/cache/gemma-4-12b_4b_reason-off_long-context/{raw,canonarc_v11}/`
  (responses, evaluated responses, presence cache).
- Log: `canonarc/outputs/logs/gemma_10pct_long-context_nothink.log`.

## 8. Bottom line

1. **Lift does not grow with the full-context split**: +41.6 pp `ALL*` vs
   +53.1 pp on short, and identical per-set outcomes on the 10 sets shared by
   both slices. CanonArc is still the dominant lever, but longer *observed*
   distractors are not pruned by POV projection.
2. **Per-query token savings do grow** (112 → 208 tok/Q, +86%) and the break-even
   density falls from ~29 to ~23 queries/conversation; the net overhead at the
   observed `k ≈ 14.8` drops from +11.2% to +7.7%. As a *percentage*, however,
   savings only move 12.1% → 13.6%.
3. A clean distractor-scaling claim needs a **same-set** short-vs-full ablation
   (12/87 overlap is too small) or a split where the extra context is genuinely
   *unobserved* by the projected POV.
