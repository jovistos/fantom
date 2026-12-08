# FANToM · DeepSeek Flash at 10%, no thinking — raw vs CanonArc, compared with non-thinking Qwen 3.8-27B

**TL;DR** — CanonArc lifts DeepSeek Flash from a near-floor raw baseline (1.6% `ALL*`) to the top point estimate in this comparison: **54.7% `ALL*`** and **35/64 fully-correct false-belief sets**, ahead of non-thinking Qwen 3.8-27B + CanonArc (43.8%, 28/64) — a set-level gap that is still within sampling noise. DeepSeek, under CanonArc, is the stronger belief and second-order reasoner; Qwen keeps an edge on info-accessibility lists and binary Y/N. The one red flag is the control task: DeepSeek + CanonArc drops on fully accessible conversations, mostly on list questions.

## Setup

- **Slice:** deterministic 10% stratified sample — **87/870 sets** (seed 99, short context), 64 inaccessible / 23 accessible, **1,277 questions** (854 false-belief, 336 control, 87 fact).
- **DeepSeek Flash:** API model `deepseek-flash`, temperature 0, `max_tokens=4096`, non-thinking (`reasoning_effort="none"`). Every run reports **0 reasoning tokens** and **0 truncated responses**. Raw and CanonArc v4 (`strict` / `marked` / `with` / `turn`) use the same prompts and scorer as the Qwen comparison.
- **Both sides are no-thinking.** DeepSeek runs with `reasoning_effort="none"`; Qwen comes from its `nothink` cache (`thinking: false`, run tag `nothink`, 0 reasoning tokens), **not** the `reason-low` run. The comparison isolates CanonArc, not reasoning budget.
- **Qwen columns are not its published n=ALL numbers.** They are a re-score of the full `qwen3.8-27b` Q4 non-thinking cache restricted to the **identical 87 sets** (same `set_id`s, prompts, and scorer), so all four columns are apples-to-apples. The full 870-set run is in [`QWEN_NALL_RESULTS.md`](QWEN_NALL_RESULTS.md).

## 1. False-belief headline

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL` the five-type conjunction.

| Metric (inaccessible) | DeepSeek raw | DeepSeek CanonArc | Qwen raw | Qwen CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` (set conjunction) | 1.6 | **54.7** | 0.0 | 43.8 |
| `ALL` (5-type conjunction) | 9.4 | **57.8** | 1.6 | 50.0 |
| BeliefQ [Choice] | 83.2 | **95.1** | 54.5 | 77.2 |
| BeliefQ [Dist.] | 30.7 | **90.1** | 32.7 | 83.2 |
| BeliefQ token-F1 | 28.8 | 44.1 | 26.4 | **47.5** |
| AnswerabilityQ [List] | 39.1 | **82.8** | 43.8 | **82.8** |
| AnswerabilityQ [Y/N] | 81.9 | 92.1 | 70.9 | **94.6** |
| Info-AccessQ [List] | 26.6 | 75.0 | 12.5 | **82.8** |
| Info-AccessQ [Y/N] | 80.9 | 90.9 | 79.1 | **93.7** |
| FactQ token-F1 | 51.2 | **52.1** | 49.0 | 49.7 |

Fully-correct inaccessible sets: DeepSeek raw **1/64**, DeepSeek CanonArc **35/64**; Qwen raw **0/64**, Qwen CanonArc **28/64**.

- **CanonArc is what makes DeepSeek usable here.** The raw model is at the floor on set-level correctness despite a respectable belief multiple-choice score (83.2%). CanonArc raises `ALL*` by **+53.1 pp**, `ALL` by **+48.4 pp**, Info-AccessQ [List] by **+48.4 pp**, and BeliefQ [Dist.] by **+59.4 pp** — 34 more fully-correct sets.
- **DeepSeek + CanonArc leads on set-level and belief reasoning:** +10.9 pp `ALL*`, +7.8 pp `ALL`, +17.8 pp belief multiple-choice, +6.9 pp belief distance, and +13.5 pp second-order belief (91.9 vs 78.4, not in the table).
- **Qwen + CanonArc still wins the retrieval-style questions:** Info-AccessQ [List] (82.8 vs 75.0) and both binary Y/N F1s (~94–95 vs ~91–92). Answerability [List] is a tie at 82.8.
- **Raw multiple-choice accuracy is misleading.** DeepSeek picks the right belief option 83.2% of the time yet gets only 1/64 sets fully right — the failure is in consistent presence tracking, not in choosing between two candidates.
- **Factual recall is flat.** ~50 F1 for every model/mode; CanonArc neither helps nor hurts it.

## 2. Token usage

Counts are API-reported. Tokenizers differ between the two models, so cross-model token totals are **indicative, not exact**.

| Run | QA prompt | QA completion | QA total / Q | Ingestion | Grand total / Q |
|---|---:|---:|---:|---:|---:|
| DeepSeek raw | 1,076,843 | 70,605 | 899 | — | 899 |
| DeepSeek CanonArc | 931,227 | 22,936 | 747 | 243,721 | 938 |
| Qwen raw | 1,170,658 | 79,654 | 979 | — | 979 |
| Qwen CanonArc | 1,034,357 | 25,162 | 830 | 259,955 | 1,033 |

- CanonArc cuts **QA** tokens by ~17% (DeepSeek) / ~15% (Qwen) — the POV-projected prompts are shorter — but the one-time ingestion cost (86 conversations, 192 calls, 243.7k tokens) more than offsets it: net **+4.4%** (DeepSeek) and **+5.5%** (Qwen).
- DeepSeek uses ~8% fewer reported tokens per question than Qwen here, mostly from terser completions (18 vs 20 tokens/Q under CanonArc) and its tokenizer.
- Wall clock: raw inference **2m00s**; CanonArc ingestion + inference **1m42s**. The CPU-bound scoring passes add ~2.5 min per mode, so the full two-mode run is ~7 minutes at 10 workers.

## 3. Control task

23 fully accessible sets (336 questions). This is the guard against a method "winning" by suppressing information.

| Control metric | DeepSeek raw | DeepSeek CanonArc | Qwen raw | Qwen CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` | 26.1 (6/23) | 13.0 (3/23) | 26.1 (6/23) | 26.1 (6/23) |
| BeliefQ [Dist.] | 83.6 | 52.7 | 87.3 | 74.5 |
| Info-AccessQ [List] | 91.3 | 60.9 | 91.3 | 60.9 |
| AnswerabilityQ [List] | 82.6 | 47.8 | 56.5 | 56.5 |

DeepSeek + CanonArc is the only configuration that loses control `ALL*`: it halves, and its list questions drop hard, while Qwen + CanonArc holds `ALL*` at 26.1. Both CanonArc modes regress on the accessible info-accessibility list, so part of this is the projection itself; but DeepSeek also loses answerability lists (19/23 → 11/23), which Qwen does not. The mechanism is visible in the records: CanonArc asks for the *turns* that state the answer and resolves them to characters, while the raw prompt asks for character names directly. On accessible sets the model often returns a single turn (`"4"`, `"9"`), so characters who witnessed the information but did not speak in that turn are dropped — the likely source of the 8-set gap. With only 23 sets the `ALL*` difference (3 sets) is noisy, but the list gap is large enough to flag, and the turn→witness union is the first thing to fix before trusting CanonArc as a general-purpose wrapper.

## Caveats

- **Small sample.** 87 sets, 64 of them inaccessible. Set-level metrics carry roughly ±10–12 pp of 95% sampling noise; treat single-digit differences between models as suggestive, not settled.
- **The DeepSeek–Qwen gap is directional, not significant on this slice.** On paired sets DeepSeek is fully correct on 11 sets that Qwen misses, while Qwen is correct on 4 that DeepSeek misses (exact McNemar p ≈ 0.12 for `ALL*`; p ≈ 0.33 for `ALL`). The belief-question margins are larger.
- **Qwen is a re-score, not a rerun.** Its stored per-question scores from the full non-thinking run were re-aggregated on the 87-set subset with the current scorer; re-aggregating the *full* run reproduces its official report on every metric field, so subsetting is the only change. The earlier n=ALL table in [`QWEN_NALL_RESULTS.md`](QWEN_NALL_RESULTS.md) (raw `ALL*` 0.5, CanonArc 36.8) is a different, larger sample and should not be compared directly to this table.
- **Deployment differs.** DeepSeek Flash is a cloud API; Qwen is a local Q4_K_M 27B with thinking disabled. The cross-model deltas mix model quality with serving/quantization.
- **CanonArc version.** DeepSeek ran against the current CanonArc 0.2.0 checkout with the v4 prompt configuration; Qwen's transferred run used the same v4 configuration, but its original commit hash was not recorded.
- Ingestion validation: 86 conversations, **0 errors**, 7 warnings (leave-cue/presence mismatches), 30 info notes.

## Reproduce

```bash
# DeepSeek Flash, 10% stratified slice, no thinking, raw + CanonArc v4
python canonarc/scripts/run_benchmark.py --model deepseek-flash \
  --sample-fraction 0.1 --sample-seed 99 --no-think \
  --canonarc-version v4 --batch-size 10 --max-workers 10 \
  --modes raw canonarc
```

Artifacts: `canonarc/outputs/results/REPORT_short_input_deepseek-flash_nothink_strat0.1_s99_cot-False.json`, `canonarc/outputs/results/REPORT_short_input_deepseek-flash_canonarc_v4_nothink_strat0.1_s99_cot-False.json`, and the matched Qwen re-scores under `canonarc/outputs/results/matched_0.1/`.

Reasoning-low companion: [DEEPSEEK_FLASH_0.1_REASONLOW_RESULTS.md](DEEPSEEK_FLASH_0.1_REASONLOW_RESULTS.md).

**v2 rerun:** [DEEPSEEK_FLASH_0.1_V2_RESULTS.md](DEEPSEEK_FLASH_0.1_V2_RESULTS.md) repeats this configuration on the 2026-12-04 checkout (CanonArc `1146fc2` plus recap/direct-awareness changes). The headline is unchanged within noise (`ALL*` 53.1% vs 54.7%); the control regression remains.
