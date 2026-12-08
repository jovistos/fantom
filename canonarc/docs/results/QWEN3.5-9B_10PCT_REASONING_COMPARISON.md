# FANToM · qwen/qwen3.5-9b at 10% — reasoning low vs no thinking

Same model, same 87-set / 1,277-question stratified slice (seed 99), same prompts and scorer. Only generation differs: **no thinking** (`reasoning_effort="none"`) vs **reasoning low** with a **2k-token reasoning budget**. The no-thinking columns are a re-score of the full n=ALL run restricted to the identical 87 sets, so the comparison is apples-to-apples.

**TL;DR** — Low reasoning helps, but not uniformly. It lifts raw `ALL*` from the floor (0 → 6.25) and CanonArc `ALL*` from 23.4 → 28.1, and raises belief multiple-choice substantially (51.5 → 69.3 raw; 78.2 → 86.1 CanonArc). But it **costs** binary Y/N, first-order belief, and belief-distance accuracy, and it burns ~2.7× the tokens. CanonArc remains the bigger lever: even with low reasoning, raw is far behind CanonArc (6.25 vs 28.1 `ALL*`).

## 1. Scores (inaccessible / false belief)

| Metric | NoThink raw | Low raw | NoThink CanonArc | Low CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` (set conjunction) | 0.0 | **6.3** | 23.4 | **28.1** |
| `ALL` (5-type conjunction) | 0.0 | **17.2** | 26.6 | **29.7** |
| BeliefQ [Choice] | 51.5 | **69.3** | 78.2 | **86.1** |
| BeliefQ [Dist.] | **42.6** | 39.6 | **82.2** | 80.2 |
| BeliefQ token-F1 | 24.4 | **28.9** | 50.6 | **53.1** |
| AnswerabilityQ [List] | 35.9 | **50.0** | 43.8 | 43.8 |
| AnswerabilityQ [Y/N] | 62.5 | **79.7** | **78.6** | 74.2 |
| Info-AccessQ [List] | 7.8 | **54.7** | **42.2** | 40.6 |
| Info-AccessQ [Y/N] | 81.3 | **87.3** | **79.7** | 76.9 |
| FactQ token-F1 | 43.9 | **49.7** | 43.8 | **49.5** |

First-order belief: 31.3 → 29.7 raw; **79.7 → 73.4** CanonArc. Second-order: 62.2 → 56.8 raw; **86.5 → 91.9** CanonArc.

Fully-correct inaccessible sets: raw 0/64 → **4/64**; CanonArc 15/64 → **18/64**.

- **Raw: reasoning rescues the floor.** `ALL` 0 → 17.2, MC 51.5 → 69.3, Info List 7.8 → 54.7, Ans List 35.9 → 50.0, Fact 43.9 → 49.7. But belief distance (42.6 → 39.6) and second-order (62.2 → 56.8) get worse.
- **CanonArc: reasoning adds a modest set-level gain.** `ALL*` +4.7 pp, `ALL` +3.1 pp, MC +7.9 pp, fact +5.7 pp, second-order +5.4 pp. It **loses** answerability Y/N (−4.3 pp), info Y/N (−2.8 pp), first-order (−6.3 pp), and belief distance (−2.0 pp).
- **The reasoning premium is smaller than the CanonArc premium.** Low raw is still 21.9 pp behind low CanonArc on `ALL*`; no-think raw is 23.4 pp behind no-think CanonArc. CanonArc does more for this model than thinking does.
- **Fact F1 improves under both settings** (raw 43.9 → 49.7; CanonArc 43.8 → 49.5), unlike the larger Qwen where thinking hurt factual recall.

## 2. Control task (23 fully accessible sets)

| Control metric | NoThink raw | Low raw | NoThink CanonArc | Low CanonArc |
|---|---:|---:|---:|---:|
| `ALL*` | 4.3 (1/23) | **30.4 (7/23)** | **13.0 (3/23)** | 8.7 (2/23) |
| `ALL` | 4.3 | **34.8** | **26.1** | 13.0 |
| BeliefQ [Dist.] | 80.0 | 81.8 | **52.7** | 50.9 |
| Info-AccessQ [List] | **95.7** | 91.3 | **65.2** | 60.9 |
| AnswerabilityQ [List] | **73.9** | 65.2 | 60.9 | **73.9** |

Reasoning low improves the **raw** control score dramatically (4.3 → 30.4), but **CanonArc low is worse than CanonArc no-think** (13.0 → 8.7). The CanonArc control regression seen on the larger models persists, and reasoning does not fix it.

## 3. Cost

| Run | Total tokens | Tokens / Q | Reasoning tokens | Truncated |
|---|---:|---:|---:|---:|
| NoThink raw (10%) | 1,176,920 | 922 | 0 | 0 |
| Low raw (10%) | 3,206,193 | **2,511** | 1,975,335 | 4 |
| NoThink CanonArc (10%) | 1,311,777 | 1,027 | 0 | 0 |
| Low CanonArc (10%) | 3,598,892 | **2,818** | 2,212,961 | 2 |

- Reasoning low costs **2.7×** the tokens of no-thinking in both modes.
- Wall clock (different serving configs — low ran on 17k context / 4 slots, no-think n=ALL on 70k / 20 slots, so **not** a like-for-like speed comparison): low raw **2h 24m**; low CanonArc **~2h 58m** (QA 2h57m + scoring). Total **~5h 22m** for 1,277 questions.
- Low CanonArc used the **cached no-thinking presence masks** (86/86 cache hits, 0 ingestion errors). Only QA generation is low-reasoning; the presence extraction was not re-run.

## Caveats

- **Small sample.** 87 sets, 64 inaccessible / 23 accessible. Set-level differences of a few points are within noise.
- **Low CanonArc ingestion is borrowed.** The presence masks come from the no-thinking run because low-effort ingestion looped/retried indefinitely (LM Studio reports `reasoning_effort=low` as unsupported for this model and falls back to `on`). QA is genuinely low-reasoning; the extraction step is not.
- **Truncations.** 4/1,277 raw and 2/1,277 CanonArc low responses hit the 4,096-token cap; they are scored as-is.
- **The no-thinking baseline is a 10% re-score** of the full n=ALL run, not a separate 10% rerun. The full no-thinking n=ALL results are in [`QWEN3.5-9B_NALL_RESULTS.md`](QWEN3.5-9B_NALL_RESULTS.md).

## Artifacts

- No-thinking 10% re-scores: `canonarc/outputs/results/matched_0.1_qwen3.5-9b_nothink/`
- Low raw: `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_reason-low_strat0.1_s99_cot-False.json`
- Low CanonArc: `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_canonarc_v4_reason-low_strat0.1_s99_cot-False.json`
- Control reports and `USAGE_*` alongside them.
