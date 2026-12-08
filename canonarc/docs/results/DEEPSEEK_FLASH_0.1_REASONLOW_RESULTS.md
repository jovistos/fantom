# FANToM · DeepSeek Flash at 10%, reasoning low — raw vs CanonArc, compared with reasoning-low Qwen 3.8-27B

**TL;DR** — With `reasoning_effort=low` on both sides, the two models **converge on the CanonArc result**: DeepSeek Flash **51.6% `ALL*`** (33/64 fully-correct false-belief sets) vs Qwen 3.8-27B **50.0%** (32/64), and both land at **60.9% `ALL`** (39/64). On paired sets that is a statistical tie (McNemar p = 1.0). DeepSeek is stronger on belief accuracy, info-accessibility lists, fact recall, and first/second-order reasoning; Qwen is stronger on answerability lists, belief token-F1, and answerability Y/N. Reasoning low helps Qwen much more than DeepSeek relative to the no-thinking run, which is what closes the gap. The raw-list columns are not directly comparable: Qwen's verbose reasoning names an unaware character in **97.7%** of raw list answers, collapsing its raw list score to ~2%.

## Setup

- **Slice:** the same deterministic 10% stratified sample as the no-thinking doc — **87/870 sets** (seed 99, short context), 64 inaccessible / 23 accessible, **1,277 questions** (854 false-belief, 336 control, 87 fact).
- **DeepSeek Flash:** API model `deepseek-flash`, temperature 0, `max_tokens=4096`, `reasoning_effort="low"`. The run reports **305,689 reasoning tokens** on raw and **628,312** on CanonArc (including ingestion), with **0 truncated responses**.
- **Qwen:** the full 870-set `reason-low` cache (`thinking: true`, `reasoning_effort: low`), restricted to the **identical 87 sets** and re-scored with the same scorer. This is **not** the earlier capped n=100 thinking baseline. The full-run re-aggregation reproduces Qwen's official reason-low report on every metric field.
- **Both sides think.** This doc deliberately compares reasoning-low to reasoning-low; the no-thinking comparison is in [`DEEPSEEK_FLASH_0.1_RESULTS.md`](DEEPSEEK_FLASH_0.1_RESULTS.md).

## 1. False-belief headline

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL` the five-type conjunction. † = raw value is answer-style-sensitive on this slice (see the note below).

| Metric (inaccessible) | DeepSeek raw | DeepSeek CanonArc | Qwen raw | Qwen CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` (set conjunction) † | 9.4 | **51.6** | 0.0 | 50.0 |
| `ALL` (5-type conjunction) † | 50.0 | **60.9** | 0.0 | **60.9** |
| BeliefQ [Choice] | 80.2 | **97.0** | 89.1 | 94.1 |
| BeliefQ [Dist.] | 33.7 | **87.1** | 28.7 | 79.2 |
| BeliefQ token-F1 | 32.9 | 46.9 | 31.1 | **51.5** |
| AnswerabilityQ [List] † | 81.3 | 85.9 | 3.1 | **87.5** |
| AnswerabilityQ [Y/N] | 92.5 | 91.7 | 83.1 | **94.2** |
| Info-AccessQ [List] † | 70.3 | **79.7** | 1.6 | 75.0 |
| Info-AccessQ [Y/N] | 93.7 | **94.3** | 88.5 | 93.4 |
| FactQ token-F1 | 48.2 | 49.0 | 37.3 | 37.8 |

Fully-correct inaccessible sets: DeepSeek raw **6/64**, DeepSeek CanonArc **33/64**; Qwen raw **0/64**, Qwen CanonArc **32/64**. `ALL`: 32/64, 39/64, 0/64, 39/64.

**† Why the raw columns are style-sensitive.** On raw list questions, Qwen's reasoning answers enumerate who does and does not know, so an unaware character appears in **125/128 (97.7%)** of its answers; DeepSeek's terse final answers do so in **18/128 (14.1%)**. The strict FANToM list scorer treats any named unaware character as a false inclusion, so Qwen's raw AnsQ/InfoQ lists collapse to 3.1/1.6 while DeepSeek's land at 81.3/70.3. CanonArc's structured turn prompt removes the effect (unaware inclusion falls to **7.0%** for DeepSeek and **9.4%** for Qwen). Read the CanonArc columns for model comparison; read the raw columns as "what the harness does with each model's natural answer style".

- **CanonArc equalises the two models on set-level correctness.** 33 vs 32 fully-correct sets, `ALL` exactly 39/64 each, paired McNemar p = 1.0. The no-thinking run had DeepSeek ahead by 7 sets; reasoning low closes that.
- **DeepSeek is the more accurate belief tracker under CanonArc:** +2.9 pp belief multiple-choice (97.0 vs 94.1), +7.9 pp belief distance (87.1 vs 79.2), +4.7 pp info-accessibility list (79.7 vs 75.0), +11.2 pp fact F1 (49.0 vs 37.8), +10.9 pp first-order (85.9 vs 75.0), and +2.7 pp second-order belief (89.2 vs 86.5).
- **Qwen keeps the answerability and lexical edges:** +1.6 pp answerability list (87.5 vs 85.9), +4.6 pp belief token-F1 (51.5 vs 46.9), and +2.5 pp answerability Y/N (94.2 vs 91.7). Info Y/N is effectively tied (94.3 vs 93.4 in DeepSeek's favour).
- **Reasoning low is a Qwen win, not a DeepSeek win.** Versus the no-thinking run, Qwen CanonArc gains **+6.2 pp `ALL*`** and **+10.9 pp `ALL`**; DeepSeek moves **−3.1 pp `ALL*`** and **+3.1 pp `ALL`**. On raw, Qwen's multiple-choice leaps 54.5 → 89.1 while its list format collapses; DeepSeek's raw lists improve 39.1/26.6 → 81.3/70.3.
- **Reasoning costs factual recall for both.** CanonArc fact F1 falls 52.1 → 49.0 for DeepSeek and **49.7 → 37.8** for Qwen, consistent with the Qwen n=ALL result.

## 2. Token usage

Counts are API-reported. Tokenizers differ, so cross-model totals are indicative rather than exact.

| Run | Prompt | Completion | Reasoning | QA total / Q | Ingestion | Grand total / Q |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek raw | 1,110,045 | 328,091 | 305,689 | 1,126 | — | 1,126 |
| DeepSeek CanonArc | 1,005,309 | 593,978 | 572,806 | 1,252 | 301,400 | 1,488 |
| Qwen raw | 1,150,226 | 545,863 | 440,327 | 1,328 | — | 1,328 |
| Qwen CanonArc | 1,012,337 | 558,479 | 463,342 | 1,230 | 343,250 | 1,499 |

- **The CanonArc totals are nearly identical** (1.90M DeepSeek vs 1.91M Qwen), but the composition differs: DeepSeek spends more on reasoning under CanonArc (628k vs 552k, including ingestion), Qwen spends more on raw reasoning (440k vs 306k).
- **Reasoning adds ~45–60% to the bill.** Per question, DeepSeek CanonArc goes 938 → 1,488 and Qwen CanonArc 1,033 → 1,499 versus the no-thinking runs. Raw: DeepSeek 899 → 1,126; Qwen 979 → 1,328.
- **DeepSeek is the cheaper raw run** (~15% fewer tokens per question), mostly from shorter completions and less raw reasoning. Under CanonArc the two are within 1%.
- Wall clock at 20 workers: **4m07s raw + 6m50s CanonArc ≈ 11 minutes**, including scoring. DeepSeek's API latency is the dominant difference from the local Qwen run, not token volume.

## 3. Control task

23 fully accessible sets (336 questions). The guard against a method "winning" by suppressing information.

| Control metric | DeepSeek raw | DeepSeek CanonArc | Qwen raw | Qwen CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` | 26.1 (6/23) | 13.0 (3/23) | 26.1 (6/23) | 13.0 (3/23) |
| BeliefQ [Dist.] | 89.1 | 87.3 | 94.5 | 80.0 |
| Info-AccessQ [List] | 65.2 | 60.9 | 100.0 | 60.9 |
| AnswerabilityQ [List] | 43.5 | 56.5 | 91.3 | 60.9 |

Both CanonArc runs drop `ALL*` from 26.1 to 13.0 (6/23 → 3/23) and both info-accessibility lists fall to 60.9. With reasoning low, the control regression is a **CanonArc property, not a model-specific one**. The raw lists also show the style effect from the opposite direction: Qwen's "name everyone" reasoning scores 100/91.3 on accessible sets — where there is no unaware character to falsely include — while DeepSeek's terser answers score 65.2/43.5. The turn→witness resolution is still the first thing to fix before treating CanonArc as a general wrapper.

## Caveats

- **Small sample.** 87 sets, 64 inaccessible. Set-level metrics carry roughly ±10–12 pp of 95% sampling noise; paired tests are tighter. The DeepSeek–Qwen `ALL*` difference here is 1 set and p = 1.0, so "tie" is the honest reading.
- **Raw columns are confounded by answer style**, as quantified above (97.7% vs 14.1% unaware-name inclusion). Do not read DeepSeek's raw `ALL` 50.0 vs Qwen's 0.0 as a capability gap; it is mostly list parsing.
- **Qwen is a re-score, not a rerun.** Its stored per-question scores from the full reason-low run were re-aggregated on the 87-set subset; the full-run re-aggregation matches its official report on every metric field.
- **Deployment differs.** DeepSeek Flash is a cloud API; Qwen is a local Q4_K_M 27B. DeepSeek ran with `max_tokens=4096` (the harness doubles it on an empty completion); Qwen's n=ALL reason-low run is used, not the earlier capped n=100 thinking baseline.
- Ingestion validation (DeepSeek): 86 conversations, **0 errors**, 7 warnings (leave-cue/presence mismatches), 30 info notes.

## Reproduce

```bash
# DeepSeek Flash, 10% stratified slice, reasoning low, raw + CanonArc v4
python canonarc/scripts/run_benchmark.py --model deepseek-flash \
  --sample-fraction 0.1 --sample-seed 99 --reasoning-effort low \
  --canonarc-version v4 --batch-size 20 --max-workers 20 \
  --modes raw canonarc
```

Artifacts: `canonarc/outputs/results/REPORT_short_input_deepseek-flash_reason-low_strat0.1_s99_cot-False.json`, `canonarc/outputs/results/REPORT_short_input_deepseek-flash_canonarc_v4_reason-low_strat0.1_s99_cot-False.json`, and the matched Qwen reason-low re-scores under `canonarc/outputs/results/matched_0.1_reason-low/`.
