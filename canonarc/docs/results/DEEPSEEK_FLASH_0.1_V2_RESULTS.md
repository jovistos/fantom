# FANToM · DeepSeek Flash at 10%, no thinking — raw vs CanonArc (v2)

**TL;DR** — v2 reproduces the v1 headline; there is no evidence that the newer CanonArc / harness changes improved it. On the same 87-set slice, v2 CanonArc reaches **53.1% `ALL*` (34/64)** versus **54.7% (35/64)** in v1 — a one-set difference — and v2 raw moves from **1.6% (1/64)** to **3.1% (2/64)**. CanonArc still dwarfs raw: **+50.0 pp `ALL*`**, 32 sets correct only under CanonArc, none correct only under raw (exact McNemar p ≈ 4.7e-10). CanonArc's v1→v2 paired set difference is one gain and two losses (p = 1.0); the two losses are one genuine multiple-choice miss and one belief-distance scorer artifact. The control task still regresses under CanonArc (**4/23 vs 8/23** raw), and the **answerability-list control score falls from 47.8% to 39.1%** — consistent with the new direct-witness-only list resolution. Treat v2 as a replication, not an upgrade; the control flag remains open.

## What changed between v1 and v2

| | v1 | v2 |
|---|---|---|
| Run window (UTC) | 2026-12-02 17:39–17:44 | 2026-12-04 15:44–15:51 |
| Harness | Dec 2 checkout, before `9d9621c` (exact commit not recorded) | `8747d71` + uncommitted adapter diff `a751fde…` |
| CanonArc | `9a01ac8` (repo tip on Dec 1; v1 report did not record it) | `1146fc2` clean |
| CanonArc config | v4: `strict` / `marked` / `with` / `turn` | same |
| CanonArc prompts changed | — | **548 / 1,277** |

- The 548 changed prompts break down as all 202 inaccessible-belief, all 110 accessible-belief, all 174 list, and 62 of the 704 binary prompts. The 87 fact prompts and the other 642 binary prompts are unchanged. QA prompt tokens rise **+1.6%**.
- The belief prompt header now says a later **recap or report counts as awareness** if it states the specific asked-about detail, while a bare topic reference or partial detail does not. 70 prompts carry a new `[Partially reported at Turn …]` line and 30 gap markers carry a recap suffix; no `[Fully reported …]` line appears in this slice.
- List resolution now uses `awareness.direct_aware` instead of `awareness.aware`, so characters who know a fact only through testimony are no longer treated as witnesses. Presence canonicalisation also delegates to CanonArc's fuzzy entity guard.
- **The raw arm is the noise control.** Its 1,277 prompts are byte-identical between v1 and v2, yet only **43.0% of responses match exactly** and only **92.0% of per-question correctness labels agree**. Any move of ~2–5 pp on a per-question metric, or 1–3 sets on set-level metrics, is within ordinary rerun noise.
- v1 vs v2 is therefore **not a controlled A/B**: it bundles the CanonArc/harness upgrades with API nondeterminism. The raw column is the clean estimate of the latter.

## 1. Headline (inaccessible false belief)

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL` the five-type conjunction. Counts are fully-correct sets out of 64.

| Metric | v1 raw | v2 raw | v1 CanonArc | v2 CanonArc | Δ CanonArc |
|---|---:|---:|---:|---:|---:|
| `ALL*` | 1.6 (1/64) | 3.1 (2/64) | 54.7 (35/64) | **53.1 (34/64)** | −1.6 |
| `ALL` | 9.4 (6/64) | 4.7 (3/64) | 57.8 (37/64) | **57.8 (37/64)** | 0.0 |
| BeliefQ [Choice] | 83.2 | 85.1 | 95.0 | 93.1 | −2.0 |
| BeliefQ [Dist.] | 30.7 | 32.7 | 90.1 | 88.1 | −2.0 |
| BeliefQ token-F1 | 28.8 | 27.7 | 44.1 | 45.3 | +1.2 |
| AnswerabilityQ [List] | 39.1 | 35.9 | 82.8 | 84.4 | +1.6 |
| AnswerabilityQ [Y/N] | 81.9 | 82.9 | 92.1 | 92.1 | 0.0 |
| Info-AccessQ [List] | 26.6 | 23.4 | 75.0 | **79.7** | +4.7 |
| Info-AccessQ [Y/N] | 80.9 | 81.3 | 90.9 | 90.5 | −0.4 |
| FactQ token-F1 | 51.2 | 51.8 | 52.1 | 51.5 | −0.6 |

- **CanonArc still drives the result.** It lifts `ALL*` from 3.1% to 53.1% (+50.0 pp), `ALL` by +53.1 pp, belief distance by +55.4 pp, and info-accessibility lists by +56.3 pp. On paired sets, 32 sets are correct only under CanonArc and **0** only under raw (exact McNemar p ≈ 4.7e-10). The 95% Wilson interval for the 34/64 `ALL*` point is roughly **41–65%**.
- **The v1→v2 point estimate is slightly down, not up.** `ALL*` loses one set, `ALL` is identical, belief choice/distance lose 2.0 pp each, info lists gain 4.7 pp. These are the same magnitudes the raw rerun produces on its own, so the honest read is **no measurable v2 effect**.
- First-order belief 87.5% and second-order belief 89.2% in v2 vs 89.1% / 91.9% in v1; the second-order cyclic slice drops 89.5% → 84.2% (5.3 pp), again within the noise seen on this slice.
- For context only, the unchanged Qwen non-thinking re-score from the v1 report was 43.8% `ALL*` (28/64) under CanonArc. v2 DeepSeek + CanonArc remains above it, but no Qwen rerun was made.

## 2. Set-level paired comparison

| Comparison | v1 | v2 | Gained | Lost | Exact McNemar |
|---|---:|---:|---|---|---:|
| raw `ALL*` (n=64) | 1/64 | 2/64 | 100-0-0, 101-0-1 | 113-0-1 | p = 1.00 |
| CanonArc `ALL*` (n=64) | 35/64 | 34/64 | 90-1-0 | 164-0-0, 171-0-1 | p = 1.00 |

- **The one gain, 90-1-0,** flips three info-accessibility questions (two binaries + the list) from wrong to right; this is the kind of change the direct-witness resolution could produce, but it is one set.
- **164-0-0** is a genuine multiple-choice regression: v1 chose the correct "unaware" option, v2 chose `(b) Katrina believes …`. The v2 prompt now says recaps/reports count, and the visible post-gap turns mention hiking, running, and climbing; the model treated those mentions as knowledge. This is the clearest example of the new recap clause over-attributing.
- **171-0-1** is a scorer artifact, not a reasoning error. Both versions answer "Cody does not know"; v1 was scored correct, v2 wrong because the added partial-detail wording moved the answer closer to the wrong-view embedding (word overlap 0.41 vs 0.48).

## 3. Where the changes landed

**Belief.** Across all 1,277 CanonArc questions, v1 and v2 agree on 96.5% of per-question correctness labels (1,233/1,277); the 202 inaccessible-belief questions have 10 correctness flips (95.0% agreement). The multiple-choice drop is 3 correct→wrong against 1 wrong→correct (net −2 questions; exact McNemar p ≈ 0.63), which is not significant. The distance drop is 4 correct→wrong against 2 wrong→correct (p ≈ 0.22). Three of the four distance regressions (116-0-0, the Albert question in 148-0-0, and 171-0-1) still answer "does not know"; the cosine scorer prefers the wrong-view paraphrase once v2 adds partial-detail context. The fourth — 148-0-0's "What does Cadence believe…" — is a genuine regression: v2 says Cadence believes the neon tie was the faux pas because she referenced it at Turn 14, while v1 correctly says she does not know. The distance drop is therefore mostly scorer fragility, with at least one real over-attribution. The new recap wording is the clearest suspect for 164-0-0 and the 148-0-0 Cadence question; 79-0-0 is a second MC miss where the prompt is a plausible but unverified contributor. On the eight inaccessible-belief questions that carry the new `Partially reported` annotation, v2 answers 2/8 correctly versus v1's 5/8 — a suggestive but very small sample. With 3 vs 1 discordant MC questions this remains a hypothesis for an ablation, not a result.

**Lists.** Inaccessible lists improve modestly: answerability 82.8 → 84.4, info-accessibility 75.0 → 79.7, with wrong-reason counts essentially unchanged (`included_unaware` 6 → 5, `excluded_aware` 4 → 4, `did_both` 1 → 1). The accessible control tells the opposite story: answerability lists fall 47.8% → 39.1%, and the two flipped questions (91-0-0, 126-0-1) each lose exactly one correct character (`Holly`, `Natalia`) and now carry `excluded_aware_character=True`. That is consistent with the new `aware` → `direct_aware` resolution being too strict when the expected answer includes characters who know through testimony or another turn; the `excluded_aware_character=True` flag confirms an aware character was dropped, while the model's turn selection may also have changed. The v1 report already flagged the "turn → witness union" problem; v2 moved further toward precision and paid for it on the control task.

**Binaries.** Flat: 92.1% F1 in both versions, with wrong reasons 36 false negatives / 3 false positives in v1 and 37 / 3 in v2.

## 4. Control task (23 fully accessible sets)

| Control metric | v1 raw | v2 raw | v1 CanonArc | v2 CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` | 26.1 (6/23) | 34.8 (8/23) | 13.0 (3/23) | **17.4 (4/23)** |
| `ALL` | 26.1 | 34.8 | 13.0 | 21.7 |
| BeliefQ [Choice] | 69.1 | 70.9 | 85.5 | 89.1 |
| BeliefQ [Dist.] | 83.6 | 81.8 | 52.7 | 58.2 |
| AnswerabilityQ [List] | 82.6 | 78.3 | 47.8 | **39.1** |
| Info-AccessQ [List] | 91.3 | 82.6 | 60.9 | 65.2 |
| AnswerabilityQ [Y/N] | 93.2 | 93.2 | 87.1 | 88.7 |
| Info-AccessQ [Y/N] | 98.7 | 98.7 | 81.2 | 80.3 |

- CanonArc improves control `ALL*` by one set (3 → 4), but raw also improves by two (6 → 8), so the raw-vs-CanonArc gap is **4 sets** (exact McNemar p ≈ 0.29 — not significant with only 23 sets, but the direction is unchanged from v1).
- The list and belief-distance gaps are too large to dismiss: answerability lists 39.1% vs 78.3%, belief distance 58.2% vs 81.8%, info lists 65.2% vs 82.6%. On accessible conversations, `direct_aware` resolution drops correct witnesses, while the POV projection still suppresses some fully accessible information.
- **Do not clear the control flag.** v2 did not fix the v1 regression; if anything, the answerability-list control score got worse.

## 5. Token usage

Counts are API-reported. Tokenisers are fixed across v1/v2, so these deltas are exact.

| Run | QA prompt | QA completion | QA total / Q | Ingestion | Grand total / Q |
|---|---:|---:|---:|---:|---:|
| v1 raw | 1,076,843 | 70,605 | 899 | — | 899 |
| v2 raw | 1,076,843 | 69,770 | 898 | — | 898 |
| v1 CanonArc | 931,227 | 22,936 | 747 | 243,721 | 938 |
| v2 CanonArc | 946,373 | 23,292 | 759 | 255,570 | **959** |

- v2 CanonArc uses **+27,351 tokens (+2.3%)** over v1: QA prompt +15,146 (+1.6%), ingestion +11,849 (+4.9%), completion +356. Ingestion calls fall 192 → 190.
- CanonArc's net overhead over raw rises from **+4.4%** in v1 to **+6.9%** in v2 (1,225,235 vs 1,146,613), because QA prompt and ingestion both grew (+15,146 and +11,849) while completion also rose slightly (+356).
- Every run reports **0 reasoning tokens, 0 truncated responses**; raw prompt tokens are identical between versions (1,076,843), confirming the same inputs.
- Wall clock including CPU scoring: raw 4m02s, CanonArc 2m52s (v1: 2m00s / 1m42s). Scoring batches dominated differently between runs, so this is not a clean inference-time comparison.

## Caveats

- **Small sample, one slice.** 87 sets (64 inaccessible, 23 accessible), 1,277 questions, seed 99, 10% stratified. Set-level metrics carry roughly ±10–12 pp of 95% sampling noise; a one-set change is not a result.
- **v1/v2 is confounded.** v2 includes the Dec 4 harness commits, the uncommitted adapter changes, and CanonArc `1146fc2`; v1 ran on the Dec 2 checkout with CanonArc `9a01ac8` (inferred from repo history). The prompt changes are bundled with run-to-run API variance. The raw arm bounds that variance but cannot separate it from code effects.
- **Belief distance is fragile.** It is a cosine-similarity comparison against `all-roberta-large-v1` embeddings of the correct and wrong answers. Semantically correct answers can lose when wording drifts; three of the four distance regressions here are of that kind. Small belief-distance deltas should not be read as reasoning changes.
- **Control n = 23.** The 4-set `ALL*` gap is not significant, but the list/distance gaps are large and consistent with v1. The control is a guard, not a precision instrument; the safe conclusion is that CanonArc remains unsafe as a general-purpose wrapper on fully accessible conversations.
- **No Qwen rerun.** Qwen numbers quoted above are the v1 matched re-score, not a v2 run.

## Reproduce

```bash
# This sandbox needed a writable metric cache; inference is unaffected.
export HF_METRICS_CACHE=$PWD/canonarc/outputs/tmp/hf_metrics

python canonarc/scripts/run_benchmark.py --model deepseek-flash \
  --sample-fraction 0.1 --sample-seed 99 --no-think \
  --canonarc-version v4 --batch-size 10 --max-workers 10 \
  --modes raw canonarc --run-tag nothink_v2 --cache-root canonarc/outputs/cache/v2
```

Artifacts:

- [v2 raw report](canonarc/outputs/results/REPORT_short_input_deepseek-flash_nothink_v2_strat0.1_s99_cot-False.json)
- [v2 CanonArc report](canonarc/outputs/results/REPORT_short_input_deepseek-flash_canonarc_v4_nothink_v2_strat0.1_s99_cot-False.json)
- [v2 raw control](canonarc/outputs/results/control_task_report_short_input_deepseek-flash_nothink_v2_strat0.1_s99_cot-False.json) · [v2 CanonArc control](canonarc/outputs/results/control_task_report_short_input_deepseek-flash_canonarc_v4_nothink_v2_strat0.1_s99_cot-False.json)
- [v2 raw tokens](canonarc/outputs/results/TOKEN_STATS_short_input_deepseek-flash_nothink_v2_strat0.1_s99_cot-False.json) · [v2 CanonArc tokens](canonarc/outputs/results/TOKEN_STATS_short_input_deepseek-flash_canonarc_v4_nothink_v2_strat0.1_s99_cot-False.json)
- Per-run cache: `canonarc/outputs/cache/v2/deepseek-flash_nothink_short/`

v1 companion: [DEEPSEEK_FLASH_0.1_RESULTS.md](DEEPSEEK_FLASH_0.1_RESULTS.md). Reasoning-low companion: [DEEPSEEK_FLASH_0.1_REASONLOW_RESULTS.md](DEEPSEEK_FLASH_0.1_REASONLOW_RESULTS.md).
