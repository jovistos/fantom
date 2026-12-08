# 10% FANToM · CanonArc v11 sweep — GPT-6.2 Sol, Qwen 3.5-9B, Qwen 3.8-27B low

**TL;DR** — On the identical 87-set / 1,277-question 10% slice and the same CanonArc
**v11** prompts used for DeepSeek/Gemma:

- **Qwen 3.8-27B + low + CanonArc** scores **50.0% `ALL*` (32/64)** and **62.5% `ALL`
  (40/64)**. Against the 27B no-think v11 run (54.7 `ALL*`, 60.9 `ALL`) that is
  **−3.1 pp `ALL*` (5 sets lost, 2 gained, McNemar p = 0.45) but +1.6 pp `ALL`** —
  a trade of set-level consistency for conjunction width.
- **Qwen 3.5-9B low + CanonArc** scores **29.7% `ALL*` (19/64)** and **32.8% `ALL`
  (21/64)** vs **26.6 / 29.7 (17/19)** no-think: **+2 sets `ALL*`**, not significant
  (p = 0.69), at roughly **22× the wall clock** and **7.7× the tokens**. Its “low” is a
  binary switch that LM Studio maps to **thinking-on** — 8.0M reasoning tokens on
  CanonArc alone, 733 retry calls and 10 empty final answers.
- **GPT-6.2 Sol (No-Think) + CanonArc** scores **46.9% `ALL*` (30/64)** and **60.9%
  `ALL` (39/64)** — **2 sets below** its v4 result (50.0), but with better list scores
  (answerability 82.8 vs 79.7, info 78.1 vs 75.0). Raw stays at 6.2 `ALL*` / 57.8 `ALL`.
- **CanonArc remains the dominant lever** for every configuration; v11's list prompts
  materially lift GPT and 9B list scores, while the control-task regression persists
  for most configurations and is worst for 27B low CanonArc (**1/23 `ALL*`**).

## Setup

- **Slice:** deterministic stratified 10% sample — **87 / 870 sets** (1,277 questions),
  `--sample-fraction 0.1 --sample-seed 99`, `short` input. 64 inaccessible
  (false-belief) sets, 23 fully accessible control sets, 86 conversations. Same
  `matched_0.1` slice as every other 10% run here.
- **CanonArc:** 0.2.0 (`8289dee`, dirty), version tag **`v11`**,
  `strict` / `marked` / `with` / `turn`, default offline n-gram embedder (no neural
  embedder). Ingestion: fresh for 27B low (190 calls, 368k tokens); **borrowed from the
  9B no-think v11 run for 9B low** (86/86 cache hits; QA only is genuinely low/thinking).
- **Serving:**

  | Run | Generation | Serving |
  | :--- | :--- | :--- |
  | GPT-6.2 Sol NT | `gpt-6.2-sol`, default temperature, `max_completion_tokens=4096`, 0 reasoning tokens | OpenAI cloud API |
  | Qwen 3.5-9B NT | `reasoning_effort="none"` | LM Studio, 20 slots, 70,656 ctx |
  | Qwen 3.5-9B low | `reasoning_effort="low"` → LM Studio **“on”** (low unsupported) | LM Studio, 12 slots, 98,304 ctx |
  | Qwen 3.8-27B low | `reasoning_effort="low"` | LM Studio, 10 slots, 37,120 ctx |

- **Run window:** 2026-12-07 16:07 → 2026-12-08 06:21 local. Each local model ran
  alone on the single RTX 3090; wall clocks below include scoring but not queueing
  between models.

## 1. Headline by configuration (64 inaccessible sets)

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL` the
five-type conjunction.

| Metric | GPT NT raw | GPT NT CA | 9B NT raw | 9B NT CA | 9B low raw | 9B low CA | 27B low raw | 27B low CA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ALL*` | 6.2 | **46.9** | 0.0 | 26.6 | 3.1 | **29.7** | 0.0 | **50.0** |
| `ALL` | 57.8 | 60.9 | 0.0 | 29.7 | 21.9 | 32.8 | 0.0 | **62.5** |
| BeliefQ [Choice] | 81.2 | **96.0** | 52.5 | 78.2 | 73.3 | 83.2 | 86.1 | **96.0** |
| BeliefQ [Dist.] | 17.8 | 75.2 | 39.6 | 67.3 | 27.7 | **82.2** | 23.8 | 80.2 |
| AnswerabilityQ [List] | 79.7 | 82.8 | 34.4 | 71.9 | 59.4 | 70.3 | 0.0 | **84.4** |
| AnswerabilityQ [Y/N] | 94.2 | 92.0 | 63.3 | 81.0 | 81.9 | 76.8 | 81.3 | **94.2** |
| Info-AccessQ [List] | 75.0 | 78.1 | 4.7 | 65.6 | 48.4 | 65.6 | 0.0 | **79.7** |
| Info-AccessQ [Y/N] | 91.5 | 92.1 | 82.1 | 82.5 | 85.2 | 82.5 | 87.7 | **94.3** |
| FactQ token-F1 | 42.9 | 42.8 | 44.1 | 43.7 | 49.5 | 50.6 | 38.0 | 37.5 |
| First-order | 7.8 | 73.4 | 25.0 | 62.5 | 15.6 | 73.4 | 18.8 | 76.6 |
| Second-order | 35.1 | 78.4 | 64.9 | 75.7 | 48.6 | **97.3** | 32.4 | 86.5 |
| Second-order acyclic | 50.0 | 88.9 | 72.2 | 77.8 | 61.1 | **100.0** | 33.3 | 94.4 |

Fully-correct sets (`ALL*` / `ALL`): GPT raw **4 / 37**, GPT CanonArc **30 / 39**;
9B NT raw **0 / 0**, 9B NT CanonArc **17 / 19**; 9B low raw **2 / 14**, 9B low
CanonArc **19 / 21**; 27B low raw **0 / 0**, 27B low CanonArc **32 / 40**.

## 2. Cross-model CanonArc v11 ranking (same slice, same prompts)

| Run | `ALL*` | `ALL` | Belief MC | Belief dist | Ans list | Info list | Fact F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek Flash low (ref) | **54.7** | **64.1** | 96.0 | 81.2 | 82.8 | 79.7 | 48.5 |
| Qwen 3.8-27B NT (ref) | **54.7** | 60.9 | 92.1 | 85.1 | 87.5 | 81.2 | 48.6 |
| DeepSeek Flash NT (ref) | **54.7** | 57.8 | 92.1 | 86.1 | 84.4 | 79.7 | 51.8 |
| Gemma 4-12B NT (ref) | 53.1 | 59.4 | 95.0 | **91.1** | 82.8 | 78.1 | 47.4 |
| Qwen 3.8-27B low | 50.0 | 62.5 | 96.0 | 80.2 | 84.4 | 79.7 | 37.5 |
| Gemma 4-12B low (ref) | 50.0 | 54.7 | 95.0 | 90.1 | 82.8 | 79.7 | 49.8 |
| GPT-6.2 Sol NT | 46.9 | 60.9 | 96.0 | 75.2 | 82.8 | 78.1 | 42.8 |
| Qwen 3.5-9B low | 29.7 | 32.8 | 83.2 | 82.2 | 70.3 | 65.6 | 50.6 |
| Qwen 3.5-9B NT | 26.6 | 29.7 | 78.2 | 67.3 | 71.9 | 65.6 | 43.7 |

- **DeepSeek low still has the best `ALL`** (64.1); the 27B no-think and DeepSeek
  no-think/low runs tie for the best `ALL*` (54.7).
- **27B low loses 4.7 pp `ALL*` vs 27B no-think** (32 vs 35 sets) but gains 1.6 pp
  `ALL` (40 vs 39). Its fact F1 falls 48.6 → 37.5 and first-order 82.8 → 76.6; belief
  MC rises 92.1 → 96.0.
- **GPT is mid-pack at 46.9 `ALL*`**, with strong binaries (92.0 / 92.1) and belief MC
  (96.0), but the weakest belief distance among the mid/top models (75.2).
- **9B low overtakes 9B no-think by 2 sets** but remains ~20 pp behind GPT on `ALL*`.

## 3. Raw behavior and answer style

- **GPT raw `ALL` 57.8 with only 6.2 `ALL*`.** Its terse raw answers parse well on lists
  (79.7 / 75.0) and binaries (94.2 / 91.5), but set-level consistency is poor (4/64).
- **27B low raw collapses to 0 on both list families** (answerability and
  info-accessibility list = 0.0) while belief MC is 86.1. The reasoning traces name both
  aware and unaware characters, and the strict FANToM list scorer counts any named
  unaware character as a false inclusion. **This is an answer-style artifact, not a
  capability reading**; CanonArc's structured turn prompt restores lists to 84.4 / 79.7.
- **9B low raw** is intermediate (lists 59.4 / 48.4, MC 73.3), and raw `ALL` 21.9 is
  still far below its CanonArc 32.8.
- For every new configuration, raw `ALL*` is 0–6 sets versus 19–32 under CanonArc.

## 4. Effect of reasoning-low

| Comparison (`ALL*`, 64 sets) | Before | After | Gained | Lost | p |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 9B raw: no-think → low | 0/64 | 2/64 | 2 | 0 | 0.5 |
| 9B CanonArc: no-think → low | 17/64 | 19/64 | 4 | 2 | 0.69 |
| 27B CanonArc: no-think → low | 35/64 | 32/64 | 2 | 5 | 0.45 |
| 27B raw: no-think → low (v4 ref) | 0/64 | 0/64 | 0 | 0 | 1.0 |

- **9B low** gains on belief distance (67.3 → 82.2), second-order (75.7 → 97.3) and
  acyclic (77.8 → 100.0), but **loses answerability Y/N** (81.0 → 76.8) and is flat on
  both list families. Two extra sets, p = 0.69: not a result on 64 sets.
- **27B low** gains MC (92.1 → 96.0) and `ALL` (39 → 40 sets) but loses belief distance
  (85.1 → 80.2), answerability list (87.5 → 84.4), fact F1 (48.6 → 37.5), first-order
  (82.8 → 76.6) and one control set. The 5-set `ALL*` loss is not significant on its
  own, but the fact-recall drop is consistent with prior Qwen thinking runs.
- For reference on the same v11 slice: DeepSeek low is flat on `ALL*` and +6.3 pp on
  `ALL`; Gemma low is −3.1 pp `ALL*` and −4.7 pp `ALL`. **Reasoning low is not a
  reliable upgrade on this benchmark — CanonArc is.**

## 5. Control task (23 fully accessible sets)

| Run | `ALL*` | `ALL` | Belief dist | Ans list | Info list |
| :--- | ---: | ---: | ---: | ---: | ---: |
| GPT NT raw | **39.1 (9/23)** | 39.1 | 98.2 | 39.1 | 60.9 |
| GPT NT CanonArc | 26.1 (6/23) | 26.1 | 85.5 | 47.8 | 73.9 |
| 9B NT raw | 4.3 (1/23) | 4.3 | 80.0 | 73.9 | 95.7 |
| 9B NT CanonArc | 13.0 (3/23) | 17.4 | 69.1 | 52.2 | 60.9 |
| 9B low raw | **34.8 (8/23)** | 34.8 | 96.4 | 65.2 | 87.0 |
| 9B low CanonArc | 8.7 (2/23) | 8.7 | 67.3 | 43.5 | 47.8 |
| 27B low raw | **34.8 (8/23)** | 39.1 | 92.7 | 91.3 | 100.0 |
| 27B low CanonArc | **4.3 (1/23)** | 8.7 | 81.8 | 65.2 | 65.2 |
| 27B NT CanonArc (ref) | 8.7 (2/23) | 8.7 | 80.0 | 34.8 | 47.8 |
| DeepSeek NT CanonArc (ref) | 13.0 (3/23) | 21.7 | 52.7 | 34.8 | 65.2 |
| DeepSeek low CanonArc (ref) | 21.7 (5/23) | 21.7 | 87.3 | 39.1 | 65.2 |
| Gemma NT CanonArc (ref) | 8.7 (2/23) | 8.7 | 63.6 | 43.5 | 60.9 |
| Gemma low CanonArc (ref) | 13.0 (3/23) | 13.0 | 63.6 | 56.5 | 60.9 |

- **The CanonArc control regression is the norm.** Most CanonArc rows sit below their
  raw counterparts (9B NT is the small exception, 1/23 → 3/23; DeepSeek low holds 5/23).
  The new 27B low CanonArc run is the worst at **1/23**, down from 3/23 for 27B low +
  CanonArc v4.
- **9B low improves the raw control** sharply (1/23 → 8/23), but CanonArc low drops it
  back to 2/23. The same pattern appears for 27B low (8/23 raw → 1/23 CanonArc).
- The control subset is 23 sets: one set = 4.3 pp. Treat these as guardrails, not
  precision measurements.

## 6. Cost, wall clock, and failure modes

| Run | Wall | QA calls | Prompt tok | Completion tok | Reasoning tok | Total tok | Trunc | Empty |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT NT raw | 4m 22s | 1,277 | 1,043,803 | 18,479 | 0 | 1,062,282 | 0 | 0 |
| GPT NT CA | 5m 19s | 1,277 | 1,182,423 | 44,024 | 0 | 1,226,447 | 0 | 0 |
| 9B NT raw | 13m 11s | 1,277 | 1,119,578 | 54,581 | 0 | 1,174,159 | 0 | 0 |
| 9B NT CA | 14m 29s | 1,277 | 1,301,683 | 51,617 | 0 | 1,353,300 | 0 | 0 |
| 9B low raw | 2h 54m | 1,688 | 1,479,277 | 5,200,432 | 5,001,407 | 6,679,709 | 5 | 0 |
| 9B low CA | **7h 05m** | **2,010** | 1,994,677 | 8,380,065 | **8,042,689** | **10,374,742** | **18** | **10** |
| 27B low raw | 58m 22s | 1,277 | 1,150,226 | 544,177 | 439,473 | 1,694,403 | 0 | 0 |
| 27B low CA | 1h 11m | 1,278 | 1,284,845 | 627,661 | 518,380 | 1,912,506 | 0 | 0 |

- **9B “low” is pathological.** LM Studio reports `reasoning_effort=low` as unsupported
  and falls back to `on`; with no budget, the model produces a median 1.9k and p95 9.4k
  reasoning tokens. 527 CanonArc questions needed a retry (733 extra QA calls), 10
  questions still ended empty after the retry ceiling and are scored wrong, and 18 hit
  the length cap. Total cost: **~17M tokens and ~10 hours** for two modes.
- **27B low is well-behaved:** 0 truncations, 1 retry, 1.69M / 1.91M tokens, ~2 hours
  for both modes. Its reasoning volume is an order of magnitude smaller than 9B's
  (439k vs 5.0M on raw).
- **GPT is by far the cheapest in wall clock** (4m / 5m) and its “No-Think” is the
  lowest supported effort (`reasoning_effort=low` under the hood); it reported **0**
  reasoning tokens, i.e. effectively no thinking.
- **9B NT retries:** 204 ingestion calls (vs the usual 190), 0 final empties, no
  truncations.

## 7. v11 vs earlier v4 runs for these models

| Model / mode | v4 `ALL*` | v11 `ALL*` | v4 `ALL` | v11 `ALL` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| GPT NT CanonArc | 50.0 (32/64) | 46.9 (30/64) | 60.9 | 60.9 | lists 79.7/75.0 → 82.8/78.1; 3 gained / 5 lost |
| 9B NT CanonArc | 23.4 (15/64) | 26.6 (17/64) | 26.6 | 29.7 | lists 43.8/42.2 → 71.9/65.6 |
| 9B low CanonArc | 28.1 (18/64) | 29.7 (19/64) | 29.7 | 32.8 | lists 43.8/40.6 → 70.3/65.6; 2nd 91.9 → 97.3 |
| 27B low CanonArc | 50.0 (32/64) | 50.0 (32/64) | 60.9 | 62.5 | info 75.0 → 79.7; ans 87.5 → 84.4; fact ~flat |

- **v11 is a replication for 27B low** (identical `ALL*`, +1.6 `ALL`) and a **small
  net gain for 9B** (+2 sets no-think, +1 set low), driven almost entirely by the new
  list prompts.
- **GPT loses 2 sets** under v11 (5 lost, 3 gained) while lists improve. This is within
  the 10% noise band, but it is the only model where the v11 point estimate moved the
  wrong way.
- All v4/v11 differences bundle prompt changes (548 / 1,277 prompts differ) with API /
  serving nondeterminism; none should be read as a clean version effect.

## 8. Caveats

- **Small sample, one slice.** 87 sets (64 inaccessible, 23 accessible), seed 99,
  `short` input. One set = 1.6 pp `ALL*`; a 2–3 set difference is noise.
- **9B “low” is not a controlled effort.** It is the model's only thinking mode, with no
  budget, and its 9B-specific retry storms inflate both cost and variance. Its CanonArc
  ingestion was borrowed from the no-think cache; only QA is low/thinking.
- **27B raw lists are unreadable as capability.** The raw list scores are 0 because the
  verbose reasoning names unaware characters; use the CanonArc columns for that
  comparison.
- **GPT is not temperature- or effort-matched.** It rejects `temperature=0` and
  `reasoning_effort="none"`; the run uses the default temperature and the lowest
  supported effort (`low`), with 0 reasoning tokens.
- **Control n = 23** and CanonArc control regressions are consistent across every model;
  the 27B low CanonArc 1/23 result is a red flag, not a precise estimate.
- **Serving differs across models** (cloud vs 12–20 local slots, 37k–131k context), so
  wall-clock and token comparisons mix model and deployment effects.

## 9. Bottom line

1. **No new configuration beats the DeepSeek low / 27B no-think pair on `ALL*` (54.7).**
   DeepSeek low keeps the best `ALL` (64.1); 27B low is the best new `ALL` entrant (62.5)
   but pays 4.7 pp `ALL*` and a large fact-recall drop.
2. **Reasoning low is a wash-to-negative for the 27B** (5 sets lost for +1 `ALL`) and
   **a small, non-significant +2 sets for the 9B** at ~10× the cost. The 9B low run is
   the clearest "not worth it" result in the sweep.
3. **GPT-6.2 Sol is mid-pack under v11** (46.9 `ALL*`, 60.9 `ALL`), 2 sets below its v4
   point estimate, with strong binaries/MC but the weakest belief-distance of the
   mid/top models.
4. **v11's list prompts help GPT and 9B lists a lot** (9B +28/+23 pp on the two list
   families) and are neutral-to-positive for the headline; 27B low replicates its v4
   `ALL*`.
5. **The control regression is not solved by any model or effort.** 27B low CanonArc
   drops to 1/23, the worst control result in the sweep.

## 10. Reproduce

```bash
export HF_METRICS_CACHE=$PWD/canonarc/outputs/tmp/hf_metrics

# GPT-6.2 Sol, no-think
python canonarc/scripts/run_benchmark.py --model gpt-6.2-sol \
  --sample-fraction 0.1 --sample-seed 99 --no-think \
  --canonarc-version v11 --batch-size 12 --max-workers 12 \
  --modes raw canonarc --run-tag nothink_v11 \
  --cache-root canonarc/outputs/cache/v11_ds

# Qwen 3.5-9B, no-think (LM Studio: 20 slots / 70k ctx)
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.5-9b --quant 4b \
  --sample-fraction 0.1 --sample-seed 99 --no-think \
  --canonarc-version v11 --batch-size 20 --max-workers 20 \
  --modes raw canonarc --run-tag nothink_v11 \
  --cache-root canonarc/outputs/cache/v11_ds

# Qwen 3.5-9B, low (LM Studio: 12 slots / 98k ctx; ingestion cache copied
# from the no-think v11 run first)
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.5-9b --quant 4b \
  --sample-fraction 0.1 --sample-seed 99 --reasoning-effort low \
  --canonarc-version v11 --batch-size 12 --max-workers 12 \
  --modes raw canonarc --run-tag reason-low_v11 \
  --cache-root canonarc/outputs/cache/v11_ds

# Qwen 3.8-27B, low (LM Studio: 10 slots / 37k ctx)
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
  --sample-fraction 0.1 --sample-seed 99 --reasoning-effort low \
  --canonarc-version v11 --batch-size 10 --max-workers 10 \
  --modes raw canonarc --run-tag reason-low_v11 \
  --cache-root canonarc/outputs/cache/v11_ds
```

No `--canonarc-embedder` flag: the default offline n-gram embedder is used.

**Artifacts**

- Caches: `canonarc/outputs/cache/v11_ds/gpt-6.2-sol_nothink_short/`,
  `canonarc/outputs/cache/v11_ds/qwen3.5-9b_4b_{nothink,reason-low}_short/`,
  `canonarc/outputs/cache/v11_ds/qwen3.8-27b_4b_reason-low_short/` (each with `raw/` and
  `canonarc_v11/`).
- Reports (same stems with `control_task_report_` / `TOKEN_STATS_` / `USAGE_` prefixes):
  `canonarc/outputs/results/REPORT_short_input_gpt-6.2-sol_{nothink,canonarc_v11_nothink}_v11_strat0.1_s99_cot-False.json`,
  `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_{nothink,canonarc_v11_nothink}_v11_strat0.1_s99_cot-False.json`,
  `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_{reason-low,canonarc_v11_reason-low}_v11_strat0.1_s99_cot-False.json`,
  `canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_{reason-low,canonarc_v11_reason-low}_v11_strat0.1_s99_cot-False.json`.
- Logs: `canonarc/outputs/logs/{gpt62_v11_nothink,qwen35_9b_v11_nothink,qwen35_9b_v11_reasonlow,qwen38_27b_v11_reasonlow}.log`.

Reference write-ups: [DeepSeek Flash v11](DEEPSEEK_FLASH_V11_10PCT_RESULTS.md),
[Gemma 4-12B](GEMMA4_12B_10PCT_RESULTS.md),
[Qwen 3.5-9B reasoning comparison](QWEN3.5-9B_10PCT_REASONING_COMPARISON.md),
[GPT-6.2 Sol v4](GPT62_SOL_0.1_RESULTS.md).
