# `google/gemma-4-12b` — 10% FANToM (raw + CanonArc v11) vs `qwen/qwen3.8-27b`

**Sample:** deterministic stratified 10% sample, **87 / 870 sets** (1,277 questions),
`--sample-seed 99`, `short` conversation input — the same `matched_0.1` slice used
for every other 10% run. 64 inaccessible (false-belief) sets, 23 accessible
control sets.

**Generation:** two runs of the same checkpoint:

| Run | Flag sent to LM Studio | What the model actually does |
| :--- | :--- | :--- |
| nothink | `reasoning_effort="none"` (`--reasoning-effort off`) | no thinking block |
| thinking | `reasoning_effort="low"` (`--reasoning-effort low`) | the model's fixed thinking block |

> **`low` is not a budget on this checkpoint.** `low`, `medium` and
> `high` all produce *identical* reasoning lengths (verified on a probe prompt:
> 124 reasoning tokens in every case), and `none` is the only setting that
> disables thinking (`off` is rejected by the server; the harness maps
> `off` → `none`). Gemma 4 12B therefore has a **binary** thinking switch, not a
> graded effort. The "thinking" columns below are the model's default thinking
> level — not a 2k-token low budget.

**Serving:** RTX 3090 24 GB, LM Studio, **Q4_K_M** (7.04 GiB), **full GPU
offload**, 32,768-token context, **4 parallel slots / 4 harness workers**.

**Retrieval embedder:** **default offline n-gram hashing** (no neural embedder),
as requested. The existing 27B 10% references (`canonarc_v5` and `canonarc_v11`)
score **identically** with the default and with the nomic neural embedder
(`ALL*` 54.688 in both), so the 27B comparison is valid.

## 1. CanonArc v11 — inaccessible / false-belief scenario

| Metric | 27B nothink | gemma nothink | Δ | gemma thinking | Δ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| ALL* (strict set conjunction) | 54.7 | 53.1 | -1.6 | 50.0 | -4.7 |
| ALL (5-type conjunction) | 60.9 | 59.4 | -1.5 | 54.7 | -6.2 |
| BeliefQ [Choice] | 92.1 | 95.0 | +2.9 | 95.0 | +2.9 |
| BeliefQ [Dist.] | 85.1 | 91.1 | +6.0 | 90.1 | +5.0 |
| Belief token-F1 | 49.1 | 50.8 | +1.7 | 45.3 | -3.8 |
| AnsQ [List] | 87.5 | 82.8 | -4.7 | 82.8 | -4.7 |
| AnsQ [Y/N] weighted F1 | 93.4 | 90.3 | -3.1 | 89.8 | -3.6 |
| InfoQ [List] | 81.2 | 78.1 | -3.1 | 79.7 | -1.5 |
| InfoQ [Y/N] weighted F1 | 93.8 | 92.6 | -1.2 | 93.8 | 0.0 |
| Fact token-F1 | 48.6 | 47.4 | -1.2 | 49.8 | +1.2 |
| First-order | 82.8 | 92.2 | +9.4 | 87.5 | +4.7 |
| Second-order | 89.2 | 89.2 | 0.0 | 94.6 | +5.4 |
| Second-order acyclic | 94.4 | 83.3 | -11.1 | 94.4 | 0.0 |

Δ = gemma − 27B. Fully-correct inaccessible sets (`ALL*`): 27B 35/64,
gemma nothink 34/64, gemma thinking 32/64.

**The 12B model ties the 27B on the headline conjunction scores** (53.1 vs 54.7,
well inside the ±few-pp noise of 64 sets) and beats it on belief multiple-choice
(+2.9), belief distance (+6.0) and first-order (+9.4). The 27B keeps clear edges
on answerability [List] (−4.7 for gemma), info [List] (−3.1) and second-order
acyclic (−11.1).

## 2. Raw FANToM — same slice

| Metric | 27B nothink | gemma nothink | gemma thinking |
| :--- | ---: | ---: | ---: |
| ALL* | 0.0 | 0.0 | 4.7 |
| ALL | 1.6 | 1.6 | 20.3 |
| BeliefQ [Choice] | 54.5 | 94.1 | 94.1 |
| BeliefQ [Dist.] | 32.7 | 33.7 | 32.7 |
| Belief token-F1 | 26.4 | 26.4 | 30.0 |
| AnsQ [List] | 43.8 | 28.1 | 45.3 |
| AnsQ [Y/N] weighted F1 | 70.9 | 70.2 | 85.3 |
| InfoQ [List] | 12.5 | 56.2 | 43.8 |
| InfoQ [Y/N] weighted F1 | 79.1 | 80.9 | 84.6 |
| Fact token-F1 | 49.0 | 47.4 | 49.8 |
| First-order | 29.7 | 26.6 | 26.6 |
| Second-order | 37.8 | 45.9 | 43.2 |
| Second-order acyclic | 55.6 | 55.6 | 50.0 |

Raw FANToM is at the floor for every model here, but gemma's raw profile is
unusual: **belief multiple-choice 94.1 vs 54.5** and **info-accessibility
[list] 56.2 vs 12.5** — while answerability [list] is *worse* (28.1 vs 43.8).
Thinking lifts raw `ALL*` from 0.0 to **4.7** and `ALL` from 1.6 to **20.3**,
mostly through answerability/binary and fact gains; it does not fix
info-accessibility [list].

## 3. Effect of thinking on gemma

| | Raw Δ | CanonArc Δ |
| :--- | ---: | ---: |
| ALL* | **+4.7** | -3.1 |
| ALL | **+18.8** | -4.7 |
| BeliefQ [Dist.] | -1.0 | -1.0 |
| AnsQ [List] | +17.2 | 0.0 |
| AnsQ [Y/N] | +15.1 | -0.5 |
| InfoQ [List] | -12.5 | +1.6 |
| Fact F1 | +2.4 | +2.4 |
| Second-order acyclic | -5.6 | **+11.1** |

Thinking pays off on **raw** (3/64 fully-correct sets vs 0/64) but
under CanonArc it is a wash on the headline (50.0 vs 53.1, i.e. 32 vs 34 sets —
noise) and only clearly helps second-order acyclic. **CanonArc, not thinking,
is the big lever for this model**: raw 4.7 → CanonArc 50.0 `ALL*`.

## 4. Control task (23 fully accessible sets)

| Metric | 27B raw | gemma raw Nth | gemma raw think | 27B CA | gemma CA Nth | gemma CA think |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL* | 26.1 | 17.4 | 26.1 | 8.7 | 8.7 | 13.0 |
| ALL | 26.1 | 26.1 | 26.1 | 8.7 | 8.7 | 13.0 |
| BeliefQ [Choice] | 78.2 | 80.0 | 81.8 | 83.6 | 76.4 | 78.2 |
| BeliefQ [Dist.] | 87.3 | 83.6 | 92.7 | 80.0 | 63.6 | 63.6 |
| InfoQ [List] | 91.3 | 78.3 | 73.9 | 47.8 | 60.9 | 60.9 |
| AnsQ [List] | 56.5 | 73.9 | 60.9 | 34.8 | 43.5 | 56.5 |
| Fact token-F1 | 49.0 | 47.4 | 49.8 | 48.6 | 47.4 | 49.8 |

The CanonArc control regression seen on the larger models persists for gemma
(raw 26.1 → CA 8.7 with nothink), and thinking recovers part of it (13.0).
Gemma's raw control score matches the 27B, and its answerability [list] on the
control task is actually higher (73.9 vs 56.5).

## 5. Cost and wall clock

| Run | Wall | LLM calls | Prompt tok | Completion tok | Reasoning tok | Total (incl. ingestion) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| gemma raw · nothink | **24m 05s** | 1,277 | 1,124,196 | 51,076 | 0 | 1,175,272 |
| gemma CA · nothink | **29m 54s** | 1,469 | 1,250,315 | 57,103 | 0 | 1,582,337 |
| gemma raw · thinking | **5h 16m 19s** | 1,451 | 1,294,294 | 2,610,236 | 2,530,072 | 3,904,530 |
| gemma CA · thinking | **7h 19m 16s** | 1,761 | 1,577,575 | 3,607,368 | 3,545,061 | 6,574,467 |
| 27B raw · nothink (ref) | — | — | 1,170,658 | 79,654 | 0 | 1,250,312 |
| 27B CA v11 · nothink (ref) | 39m 38s | 1,468 | 1,246,629 | 67,764 | 0 | 1,581,403 |

- Thinking costs **3.3×** the raw tokens and **4.2×** the CanonArc tokens, and
  **14×** the wall clock (12h 36m vs 54m for the full 10%).
- CanonArc ingestion alone cost **1.39M completion tokens** with thinking on,
  versus 275k with it off — gemma reasons through every extraction call.
- Gemma nothink is essentially token-identical to the 27B nothink run on
  CanonArc (1.582M vs 1.581M total).

## 6. Failure modes and caveats

- **Retry storms dominate the thinking run's cost.** On a handful of list
  questions the model enters a reasoning loop: it emits no final content at
  4,096 tokens, the harness retries at 8,192, and the model loops again.
  - raw: 12 questions ≥20k completion tokens (542k tokens, 6 empty answers)
  - CanonArc: 20 questions ≥20k (962k tokens, 9 empty answers), several hitting
    the full 8-attempt ceiling at 61,440 tokens each.
  These empty/truncated answers are scored as-is; they cost roughly 1.5M tokens
  (~4 h) across the two thinking runs. The nothink run has no such failures.
- **Truncations:** 13 raw and 10 CanonArc thinking responses hit the length cap;
  the 27B nothink run had 1 and 0.
- **Thinking is binary:** do not read the "thinking" column as a controlled low
  effort; it is the model's only thinking mode.
- **27B low reference is `v4` prompts** (older CanonArc prompt version), while
  gemma thinking is v11. For context only, 27B v4 low: `ALL*` 50.0, `ALL` 60.9,
  belief distance 79.2, second-order 86.5, acyclic 88.9, fact F1 37.8;
  gemma v11 thinking: 50.0, 54.7, 90.1, 94.6, 94.4, 49.8. Not a like-for-like
  comparison; the 27B has no 10% v11 low run.
- **10% sampling noise:** 64 inaccessible sets, so each set is worth 1.6 pp of
  `ALL*`; differences of a few points are not meaningful.
- The only 27B checkpoint in the harness is `qwen/qwen3.8-27b`; there is no
  `qwen3.5-27b` in LM Studio.

## 7. Bottom line

1. **At 12B, gemma matches the 27B under CanonArc v11** on this 10% slice:
   `ALL*` 53.1 vs 54.7 (nothink), and 50.0 vs 50.0 against the 27B's low run
   (different prompt version). It is not a weaker ToM reasoner at equal
   prompting — it is essentially the same headline with a different profile.
2. **Gemma's edge** is belief multiple-choice (+2.9), belief distance (+6.0),
   first-order (+9.4) and factual recall under CanonArc (49.8 vs 48.6).
   **The 27B's edge** is answerability [List] (+4.7), info [List] (+3.1) and
   second-order acyclic (+11.1).
3. **Thinking is only worth it on raw FANToM** (0 → 4.7 `ALL*`, 1.6 → 20.3
   `ALL`); under CanonArc it changes nothing beyond noise and costs 14× wall
   clock and 4× tokens.
4. **CanonArc remains the dominant lever** for both models: gemma raw 4.7 →
   CanonArc 50.0 `ALL*` with thinking, 0.0 → 53.1 without.

## 8. Reproduce

```bash
lms load google/gemma-4-12b --gpu max -c 32768 --parallel 4 \
    --identifier google/gemma-4-12b

# nothink (54 min total on the 10% slice)
python canonarc/scripts/run_benchmark.py --model local/google/gemma-4-12b --quant 4b \
    --reasoning-effort off --sample-fraction 0.1 --sample-seed 99 \
    --batch-size 4 --max-workers 4 --canonarc-version v11

# thinking (12.6 h total; gemma has no graded effort — low == fixed thinking)
python canonarc/scripts/run_benchmark.py --model local/google/gemma-4-12b --quant 4b \
    --reasoning-effort low --sample-fraction 0.1 --sample-seed 99 \
    --batch-size 4 --max-workers 4 --canonarc-version v11
```

No `--canonarc-embedder` flag: the default offline n-gram embedder is used.

**Artifacts**

- `canonarc/outputs/cache/gemma-4-12b_4b_reason-off_short/` (raw + `canonarc_v11/`)
- `canonarc/outputs/cache/gemma-4-12b_4b_reason-low_short/` (raw + `canonarc_v11/`)
- `canonarc/outputs/results/REPORT_short_input_gemma-4-12b_reason-{off,low}_strat0.1_s99_cot-False.json`
- `canonarc/outputs/results/REPORT_short_input_gemma-4-12b_canonarc_v11_reason-{off,low}_strat0.1_s99_cot-False.json`
- `canonarc/outputs/results/control_task_report_short_input_gemma-4-12b_*_strat0.1_s99_cot-False.json`
- logs: `canonarc/outputs/logs/gemma_10pct_{nothink,think}.log`
