# FANToM · qwen/qwen3.5-9b (Q4_K_M) — n=ALL, no thinking

Full 870-set / 12,832-question run on LM Studio, raw + CanonArc v4, short context, thinking disabled. 70,656-token context, prefix caching on, 20 parallel slots.

## 1. Scores (inaccessible / false belief)

| Metric | Raw | CanonArc v4 |
|---|---:|---:|
| `ALL*` (set conjunction) | 0.2 | **32.2** |
| `ALL` (5-type conjunction) | 0.2 | **36.8** |
| BeliefQ [Choice] | 51.2 | **81.8** |
| BeliefQ [Dist.] | 46.8 | **81.6** |
| BeliefQ token-F1 | 25.2 | **52.4** |
| AnswerabilityQ [List] | 33.2 | **58.5** |
| AnswerabilityQ [Y/N] | 63.9 | **83.5** |
| Info-AccessQ [List] | 6.4 | **57.6** |
| Info-AccessQ [Y/N] | 82.8 | **85.5** |
| FactQ token-F1 | 42.9 | 42.7 |

Fully-correct inaccessible sets: raw **1/642**, CanonArc **207/642**; `ALL`: 1/642 → 236/642. First-order belief 37.2 → **78.8**; second-order 64.4 → **86.6**.

Control task (228 fully accessible sets): `ALL*` **7.5 (17/228) → 21.9 (50/228)**; `ALL` 9.6 (22/228) → **28.5 (65/228)**. Unlike the larger models, CanonArc *improves* this model's control headroom, though belief distance (81.4 → 64.7) and the accessible lists (Info 93.5 → 71.6, Ans 75.1 → 59.8) still regress.

Context: versus `qwen3.8-27b` non-thinking (n=ALL), this 9B is ~4.6 pp behind on CanonArc `ALL*` (32.2 vs 36.8) and lower on fact F1 (42.7 vs 49.2), but ahead on belief multiple-choice (81.8 vs 72.7) and raw belief distance (46.8 vs 31.6).

## 2. Speed, prefix caching, and ETA

| Mode | Wall clock | End-to-end rate | QA-only rate | Tokens | Tokens/Q |
|---|---:|---:|---:|---:|---:|
| Raw | **1h 47m 14s** | 1.99 q/s | ~2.12 q/s | 12,163,456 | 948 |
| CanonArc | 1h 58m 22s | 1.81 q/s | **2.16 q/s** | 11,812,271 | 921 |

- **CanonArc's QA loop is actually slightly faster than raw** (2.16 vs ~2.12 q/s) because POV-projected prompts are shorter (~809 vs ~903 tokens). End-to-end it is ~10% slower because of one-time ingestion: 369 conversations, 877 calls, ~13 min, 1,172,989 tokens.
- **Total: 3h 45m 36s** for both modes, 0 truncated responses, 0 ingestion errors (46 warnings, 152 info).
- **Prefix caching is doing the work.** LM Studio's slot selector reports LCP similarity `f_sim_best = 0.868`, and many prompts complete prefill at 100% cache hit. The harness already orders prompts by conversation/prompt prefix to make this possible.
- **10 vs 20 workers is a wash:** 2.12 vs 2.15 q/s on raw. Concurrency 20 does not add throughput beyond ~10 here; the cache hit rate and prompt length dominate. Cache entries are evicted under memory pressure, so hit rate varies over the run.
- **ETA accuracy:** the early raw rate (2.15 q/s → ~1h32m) overshot; actual raw averaged 1.99 q/s and took 1h47m. CanonArc landed inside the 1.5–2h estimate (1h58m). Total prediction was ~3h20–3h30; actual 3h46m.
- Thinking is off: `reasoning_effort="none"`, 0 reasoning tokens. Note that `/no_think` alone does **not** suppress this model's thinking; the API-level `reasoning_effort="none"` is what does it.

Artifacts: `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_nothink_cot-False.json`, `canonarc/outputs/results/REPORT_short_input_qwen3.5-9b_canonarc_v4_nothink_cot-False.json`, plus `USAGE_*`, `TOKEN_STATS_*`, and control reports alongside them. Cache: `canonarc/outputs/cache/qwen3.5-9b_4b_nothink_short/`.

Reasoning-low vs no-thinking on the same 10% slice: [QWEN3.5-9B_10PCT_REASONING_COMPARISON.md](QWEN3.5-9B_10PCT_REASONING_COMPARISON.md).
