# `deepseek-flash` — 10% FANToM (raw + CanonArc v11), No-Think vs Low-Reasoning

**TL;DR** — On the matched 10% slice, CanonArc v11 lifts DeepSeek Flash from the raw
floor (`ALL*` 0.0 no-think, 6.2 low) to **54.7% `ALL*` (35/64)** under both reasoning
settings. Reasoning low therefore *ties* no-think on the headline conjunction but
raises the five-type conjunction from **57.8 to 64.1** (37 → 41 fully-correct sets) —
the highest `ALL` of any model run so far on the v11 10% slice. The cost profile is
mild for a cloud API: **+45% CanonArc tokens and +87% wall clock** over no-think
(`12m 00s` vs `6m 25s` for both modes). The old control-task regression persists for
no-think CanonArc (7/23 → 3/23 `ALL*`), but disappears at set level with reasoning low
(5/23 vs 5/23), although the list scores remain depressed under CanonArc. v11 reproduces
the earlier v4 numbers within sampling/API noise.

## Setup

- **Slice:** deterministic stratified 10% sample — **87 / 870 sets** (1,277 questions),
  `--sample-fraction 0.1 --sample-seed 99`, `short` conversation input. 64 inaccessible
  (false-belief) sets, 23 fully accessible control sets, 86 conversations. Same
  `matched_0.1` slice as every other 10% run in this repo.
- **Model:** DeepSeek cloud API, `deepseek-flash`, temperature 0, `max_tokens=4096`
  (the harness doubles it to 8,192 once when a completion is empty). Same
  `system_fingerprint` (`bc19ba97cbe016479903222bb1578db6`) as the 2026-12-04 v2 run.
- **Two generation settings, four runs:**

  | Run | Flag | Reasoning tokens reported | Thinking |
  | :--- | :--- | ---: | :--- |
  | no-think | `reasoning_effort="none"` (`--no-think`) | 0 | off |
  | low | `reasoning_effort="low"` | 314,785 raw / 506,531 CanonArc | on |

- **CanonArc:** 0.2.0 (`8289dee`, dirty checkout), version tag **`v11`**,
  `strict` / `marked` / `with` / `turn`, **default offline n-gram embedder**
  (no neural embedder), 86 conversations ingested, 191 / 190 ingestion calls
  (no-think / low).
- **Run window:** 2026-12-07 10:27–10:33 (no-think) and 10:33–10:45 (low), local time.
  16 workers, no API failures at the request level.

## 1. False-belief headline (64 inaccessible sets)

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL` the
five-type conjunction.

| Metric (inaccessible) | No-Think raw | No-Think CanonArc | Low raw | Low CanonArc |
| :--- | ---: | ---: | ---: | ---: |
| `ALL*` (set conjunction) | 0.0 | **54.7** | 6.2 | **54.7** |
| `ALL` (5-type conjunction) | 3.1 | 57.8 | 39.1 | **64.1** |
| BeliefQ [Choice] | 84.2 | 92.1 | 78.2 | **96.0** |
| BeliefQ [Dist.] | 26.7 | **86.1** | 38.6 | 81.2 |
| BeliefQ token-F1 | 29.2 | 46.5 | 32.5 | **47.8** |
| AnswerabilityQ [List] | 37.5 | **84.4** | 76.6 | 82.8 |
| AnswerabilityQ [Y/N] weighted F1 | 83.8 | 91.7 | 92.0 | **93.0** |
| Info-AccessQ [List] | 21.9 | **79.7** | 70.3 | **79.7** |
| Info-AccessQ [Y/N] weighted F1 | 84.5 | 90.9 | 90.5 | **93.0** |
| FactQ token-F1 | **52.0** | 51.8 | 48.9 | 48.5 |
| First-order | 18.8 | **84.4** | 26.6 | 79.7 |
| Second-order | 40.5 | **89.2** | 59.5 | 83.8 |
| Second-order acyclic | 44.4 | **88.9** | 66.7 | **88.9** |

Fully-correct inaccessible sets (`ALL*` / `ALL`): no-think raw **0 / 2**, no-think
CanonArc **35 / 37**, low raw **4 / 25**, low CanonArc **35 / 41**.

- **CanonArc is the dominant lever.** It moves `ALL*` by **+54.7 pp** (no-think) and
  **+48.4 pp** (low), and fully-correct sets from 0 → 35 and 4 → 35. On paired sets,
  35 / 31 sets are correct only under CanonArc and **0** only under raw
  (exact McNemar p ≈ 5.8e-11 / 9.3e-10).
- **Reasoning low ties the headline under CanonArc** (35/64 both, 2 gained, 2 lost,
  p = 1.0) but produces **four more fully-correct sets on `ALL`** (37 → 41). The gain is
  carried by the binary questions — answerability Y/N 91.7 → 93.0, info Y/N 90.9 → 93.0 —
  and by belief multiple-choice 92.1 → **96.0**.
- **Low is a mixed profile, not a uniform upgrade.** Under CanonArc it *loses* belief
  distance (86.1 → 81.2), answerability lists (84.4 → 82.8), first-order (84.4 → 79.7)
  and second-order (89.2 → 83.8). The distance drop is almost certainly partly scorer
  wording (cosine against paraphrased answers), but the second/first-order drops are real.
- **Raw `ALL` for low is mostly an answer-style effect.** Low's raw lists go
  37.5 → 76.6 (answerability) and 21.9 → 70.3 (info) because the model now writes fuller
  list answers, while `ALL*` only moves 0 → 4 sets. Do not read low raw `ALL` 39.1 as a
  capability jump; it is still ~25 pp below CanonArc low `ALL`.

## 2. Paired set-level comparisons

Exact McNemar on the 64 inaccessible sets.

| Comparison | Before | After | Gained | Lost | p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| raw → CanonArc, no-think | 0/64 | 35/64 | 35 | 0 | 5.8e-11 |
| raw → CanonArc, low | 4/64 | 35/64 | 31 | 0 | 9.3e-10 |
| no-think → low, raw | 0/64 | 4/64 | 4 | 0 | 0.125 |
| no-think → low, CanonArc | 35/64 | 35/64 | 2 | 2 | 1.0 |

## 3. What reasoning-low changes under CanonArc

Per-question accuracy on the 776 inaccessible belief/list/binary questions (fact
questions excluded from these types):

| Question type | No-Think | Low | Δ |
| :--- | ---: | ---: | ---: |
| belief multiple-choice | 92.1 | 96.0 | +4.0 |
| belief distance (semantic) | 86.1 | 81.2 | −5.0 |
| answerability binary | 91.5 | 92.8 | +1.3 |
| answerability list | 84.4 | 82.8 | −1.6 |
| info-accessibility binary | 90.6 | 92.8 | +2.2 |
| info-accessibility list | 79.7 | 79.7 | 0.0 |

At the question level low is a net **+6** (30 questions wrong → right, 24 right → wrong);
the set-level benefit comes from those flips concentrating in sets that were one binary
away from clean.

## 4. v11 vs the earlier v4 / v2 runs

Same slice; earlier DeepSeek runs used CanonArc v4 (v1 no-think, v2 no-think rerun, v1
reasoning-low). Set counts are recomputed from the stored evaluated responses.

| DeepSeek run | `ALL*` | `ALL` | Belief MC | Belief dist | Ans list | Info list | Fact F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no-think raw · v4 (v2) | 3.1 (2/64) | 4.7 (3/64) | 85.1 | 32.7 | 35.9 | 23.4 | 51.8 |
| **no-think raw · v11** | **0.0 (0/64)** | **3.1 (2/64)** | 84.2 | 26.7 | 37.5 | 21.9 | 52.0 |
| no-think CA · v4 (v2) | 53.1 (34/64) | 57.8 (37/64) | 93.1 | 88.1 | 84.4 | 79.7 | 51.5 |
| **no-think CA · v11** | **54.7 (35/64)** | **57.8 (37/64)** | 92.1 | 86.1 | 84.4 | 79.7 | 51.8 |
| low raw · v4 | 9.4 (6/64) | 50.0 (32/64) | 80.2 | 33.7 | 81.3 | 70.3 | 48.2 |
| **low raw · v11** | **6.2 (4/64)** | **39.1 (25/64)** | 78.2 | 38.6 | 76.6 | 70.3 | 48.9 |
| low CA · v4 | 51.6 (33/64) | 60.9 (39/64) | 97.0 | 87.1 | 85.9 | 79.7 | 49.0 |
| **low CA · v11** | **54.7 (35/64)** | **64.1 (41/64)** | 96.0 | 81.2 | 82.8 | 79.7 | 48.5 |

- **No-think CanonArc is a replication:** +1 set `ALL*`, identical `ALL`, 79.7 info list
  in both versions. The v4 run's own v1/v2 pair already spanned 53.1–54.7 `ALL*`.
- **Low CanonArc is +2 sets** (33 → 35 `ALL*`, 39 → 41 `ALL`), with 5 sets gained and
  3 lost; v11 prompt changes and API nondeterminism are confounded, so this is
  "no measurable regression, slightly better point estimate", not a clean v11 win.
- **Raw moves in the opposite direction and is pure floor noise** (2 → 0 and 6 → 4
  `ALL*`). Raw is 0–6 sets on 64; single-set changes are worthless.

## 5. Cross-model at CanonArc v11 (same 87-set slice)

Same prompts/scorer, same slice; Qwen 27B used the nomic embedder (reported identical
`ALL*` to the default), Gemma and DeepSeek used the default n-gram embedder.

| Metric (inaccessible) | DeepSeek NT | DeepSeek low | Qwen 3.8-27B NT | Gemma 4-12B NT | Gemma 4-12B low |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ALL*` | **54.7** | **54.7** | **54.7** | 53.1 | 50.0 |
| `ALL` | 57.8 | **64.1** | 60.9 | 59.4 | 54.7 |
| BeliefQ [Choice] | 92.1 | **96.0** | 92.1 | 95.0 | 95.0 |
| BeliefQ [Dist.] | 86.1 | 81.2 | 85.1 | **91.1** | 90.1 |
| AnswerabilityQ [List] | 84.4 | 82.8 | **87.5** | 82.8 | 82.8 |
| Info-AccessQ [List] | 79.7 | 79.7 | **81.2** | 78.1 | 79.7 |
| AnswerabilityQ [Y/N] | 91.7 | 93.0 | **93.4** | 90.3 | 89.8 |
| Info-AccessQ [Y/N] | 90.9 | 93.0 | **93.8** | 92.6 | 93.8 |
| FactQ token-F1 | **51.8** | 48.5 | 48.6 | 47.4 | 49.8 |
| First-order | 84.4 | 79.7 | 82.8 | **92.2** | 87.5 |
| Second-order | 89.2 | 83.8 | 89.2 | 89.2 | **94.6** |
| Second-order acyclic | 88.9 | 88.9 | **94.4** | 83.3 | **94.4** |

DeepSeek's low-CanonArc `ALL` 64.1 is the highest five-type conjunction in this
same-version table; its `ALL*` ties Qwen for the top. The trade-off is that Qwen keeps
the answerability/info-list edges, while Gemma keeps the belief-distance and first-order
edges.

## 6. Control task (23 fully accessible sets)

Guard against a method "winning" by suppressing information.

| Control metric | No-Think raw | No-Think CanonArc | Low raw | Low CanonArc |
| :--- | ---: | ---: | ---: | ---: |
| `ALL*` | **30.4 (7/23)** | 13.0 (3/23) | 21.7 (5/23) | 21.7 (5/23) |
| `ALL` | 30.4 | 21.7 | 21.7 | 21.7 |
| BeliefQ [Choice] | 65.5 | **90.9** | 80.0 | 81.8 |
| BeliefQ [Dist.] | 80.0 | 52.7 | **92.7** | 87.3 |
| AnswerabilityQ [List] | **78.3** | 34.8 | 39.1 | 39.1 |
| AnswerabilityQ [Y/N] | **94.0** | 87.1 | 87.9 | 90.3 |
| Info-AccessQ [List] | **91.3** | 65.2 | 60.9 | 65.2 |
| Info-AccessQ [Y/N] | **98.7** | 79.4 | 90.3 | 81.2 |

- **No-think still regresses under CanonArc:** `ALL*` 7/23 → 3/23 (5 lost, 1 gained,
  p ≈ 0.22); answerability lists 78.3 → 34.8 and info lists 91.3 → 65.2.
- **With reasoning low the set-level regression disappears** (5/23 vs 5/23, p = 1.0) and
  belief distance is strong (92.7 raw / 87.3 CA). But the list scores are weak on *both*
  sides (39.1 / 39.1), so this is not a clean control pass — it is a different failure
  profile.
- The 23-set control is a guard, not a precision instrument: one set = 4.3 pp.

## 7. Tokens and wall clock

Counts are API-reported; token totals include the one-time CanonArc ingestion.

| Run | LLM calls | Prompt tok | Completion tok | Reasoning tok | Total tok | Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| no-think raw | 1,277 | 1,076,843 | 69,174 | 0 | 1,146,017 | 3m 31s |
| no-think CanonArc | 1,468 | 1,193,925 | 32,410 | 0 | **1,226,335** | 2m 54s |
| low raw | 1,277 | 1,110,045 | 337,810 | 314,785 | 1,447,855 | 5m 28s |
| low CanonArc | 1,477 | 1,244,754 | 537,389 | 506,531 | **1,782,143** | 6m 31s |

- **CanonArc adds +7% total tokens under no-think** (1.15M → 1.23M) **and +23% under
  low** (1.45M → 1.78M): the projected QA prompts are ~130k / ~116k tokens shorter than
  raw, which repays part of the 257k / 313k ingestion bill.
- **Reasoning low costs ~+45% CanonArc tokens** (1.23M → 1.78M) and +87% wall clock
  (6m 25s → 12m 00s). For a cloud API this is the cheapest thinking regime in the
  comparison; it is still ~2× the no-think run.
- **Ingestion cost rises with low:** 256,828 → 312,849 tokens (191 → 190 calls,
  reasoning 0 → 53,320), i.e. the model reasons through extraction calls too.
- **Factual recall does not benefit from CanonArc or reasoning:** 48.5–52.0 across all
  four runs.

## 8. Failure modes and caveats

- **Retry storms in low CanonArc:** 10 / 1,277 questions returned empty content at the
  4,096-token cap and were retried at 8,192 (8 list questions, 1 answerability binary,
  1 belief MC). All 10 produced a final answer at `stop`, none were truncated, and no
  prediction is empty. They add 10 LLM calls and roughly 40k wasted completion tokens.
  No retries occurred in no-think.
- **Belief distance is fragile:** low CanonArc scores 81.2 despite the best
  multiple-choice score (96.0). The metric is a cosine comparison against paraphrases, so
  verbose answers can lose; do not read the −5 pp as a reasoning regression.
- **Raw `ALL` is answer-style-sensitive:** low's raw lists rise 37.5 → 76.6 and
  21.9 → 70.3 partly because answers enumerate more characters. On the accessible
  control the same style *hurts* answerability/list (78.3 → 39.1), which is why the
  control cannot be read alone.
- **v11/v4 is confounded:** v11 bundles the uncommitted adapter/prompt changes with API
  nondeterminism. The raw arm bounds the latter but cannot separate it from code effects;
  the v4 run itself spanned 53.1–54.7 `ALL*` across v1/v2.
- **Small sample:** 87 sets, 64 inaccessible. One set = 1.6 pp `ALL*`; a 2–3 set
  difference is noise. The paired tests above are the tighter comparison.
- **One slice, one seed.** Results are specific to `seed 99`, `short` input and the
  matched 86 conversations; the full-dataset numbers may differ.
- **Presence validation:** 0 errors, 8 warnings (no-think) / 9 warnings (low) on 86
  conversations — same family of leave-cue/presence mismatches as earlier runs.

## 9. Bottom line

1. **CanonArc remains the only thing that makes DeepSeek usable on FANToM:** raw is 0–4
   fully-correct false-belief sets, CanonArc is 35/64 under both efforts.
2. **Reasoning low does not beat no-think on the headline** — both are 54.7 `ALL*` —
   **but it is the stronger conjunction model** (64.1 vs 57.8 `ALL`, 41 vs 37 sets),
   driven by belief MC and the binary questions.
3. **The cost is modest for a cloud API:** +45% CanonArc tokens, +87% wall clock
   (12m vs 6m 25s), with 10 retries and no truncations.
4. **v11 reproduces the v4 results within noise**, with low CanonArc at the top of
   DeepSeek's range (35/64 `ALL*`, 41/64 `ALL`).
5. **The control flag is not cleared.** No-think CanonArc still costs 4 control sets;
   reasoning low levels the set count but leaves list scores low on both raw and CanonArc.

## 10. Reproduce

```bash
export HF_METRICS_CACHE=$PWD/canonarc/outputs/tmp/hf_metrics

# No-think, both modes, 10% slice, CanonArc v11
python canonarc/scripts/run_benchmark.py --model deepseek-flash \
  --sample-fraction 0.1 --sample-seed 99 --no-think \
  --canonarc-version v11 --batch-size 16 --max-workers 16 \
  --modes raw canonarc --run-tag nothink_v11 \
  --cache-root canonarc/outputs/cache/v11_ds

# Reasoning low, both modes, same slice / version
python canonarc/scripts/run_benchmark.py --model deepseek-flash \
  --sample-fraction 0.1 --sample-seed 99 --reasoning-effort low \
  --canonarc-version v11 --batch-size 16 --max-workers 16 \
  --modes raw canonarc --run-tag reason-low_v11 \
  --cache-root canonarc/outputs/cache/v11_ds
```

No `--canonarc-embedder` flag: the default offline n-gram embedder is used.

**Artifacts**

- `canonarc/outputs/cache/v11_ds/deepseek-flash_nothink_short/` (raw + `canonarc_v11/`)
- `canonarc/outputs/cache/v11_ds/deepseek-flash_reason-low_short/` (raw + `canonarc_v11/`)
- raw reports: `canonarc/outputs/results/REPORT_short_input_deepseek-flash_{nothink,reason-low}_v11_strat0.1_s99_cot-False.json`
- CanonArc reports: `canonarc/outputs/results/REPORT_short_input_deepseek-flash_canonarc_v11_{nothink,reason-low}_v11_strat0.1_s99_cot-False.json`
- control/token/usage companions share the same stems with `control_task_report_` / `TOKEN_STATS_` / `USAGE_` prefixes
- logs: `canonarc/outputs/logs/deepseek_v11_{nothink,reasonlow}.log`

Prior DeepSeek write-ups: [v1 no-think](DEEPSEEK_FLASH_0.1_RESULTS.md),
[v2 no-think](DEEPSEEK_FLASH_0.1_V2_RESULTS.md),
[reasoning low](DEEPSEEK_FLASH_0.1_REASONLOW_RESULTS.md).
