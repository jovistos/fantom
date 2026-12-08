# FANToM · GPT-6.2 Sol at 10%, no reasoning — raw vs CanonArc

**TL;DR** — On the deterministic 10% slice (87 sets / 1,277 questions), GPT-6.2 Sol
scores **6.2% `ALL*` / 59.4% `ALL`** raw and **50.0% `ALL*` / 60.9% `ALL`** under
CanonArc v4. CanonArc buys **+43.8 pp `ALL*`** and **+56.4 pp BeliefQ [Dist.]**, at
**$4.98** total API cost and **8m32s** wall clock for both modes.

## Setup

- **Slice:** same deterministic stratified 10% sample used by the DeepSeek and Qwen
  0.1 runs — **87/870 sets** (seed 99, `short` context), 64 inaccessible / 23
  accessible sets, **1,277 questions**.
- **Model:** OpenAI `gpt-6.2-sol` via Chat Completions, `max_completion_tokens=4096`.
- **No reasoning:** GPT-6.2 Sol **rejects `reasoning_effort="none"`** (HTTP 400,
  documented). The harness therefore sends the lowest supported effort, `"low"`,
  for this model. Measured reasoning tokens: **0** in raw and **32** in CanonArc
  (out of 1,277 generations) — effectively no reasoning.
- **Temperature:** the model only accepts the default (`1`); `temperature=0` is
  rejected, so it was omitted. This differs from the temperature-0 runs of the
  other models.
- **CanonArc v4:** `strict` / `marked` / `with` / `turn` (same variants as the
  previous 0.1 runs).
- **Pricing:** standard $2/M input, $10/M output, $0.10/M cached input.

## 1. False-belief headline

Percentages; higher is better. `ALL*` is the strict set-level conjunction, `ALL`
the five-type conjunction.

| Metric (inaccessible) | raw | CanonArc |
|---|---:|---:|
| `ALL*` (set conjunction) | 6.2 | **50.0** |
| `ALL` (5-type conjunction) | 59.4 | **60.9** |
| BeliefQ [Choice] | 83.2 | **96.0** |
| BeliefQ [Dist.] | 19.8 | **76.2** |
| BeliefQ token-F1 | 27.3 | **43.0** |
| AnswerabilityQ [List] | **82.8** | 79.7 |
| AnswerabilityQ [Y/N] | **93.3** | 92.4 |
| Info-AccessQ [List] | 73.4 | **75.0** |
| Info-AccessQ [Y/N] | **92.3** | 91.3 |
| FactQ token-F1 | 42.4 | **43.3** |
| First-order belief | 14.1 | **73.4** |
| Second-order belief | 29.7 | **81.1** |
| Fully-correct inaccessible sets | 4/64 | **32/64** |

- The gain is concentrated in **belief tracking**, not in answer format: belief
  distance +56.4 pp and second-order belief +51.4 pp, while list/binary scores are
  flat within ±3 pp.
- Raw set-level correctness (4/64) is far below its raw multiple-choice accuracy
  (83.2%) — the model often names the right belief but fails to answer every
  question in a set consistently.

## 2. Control task (23 fully accessible sets, 336 questions)

| Control metric | raw | CanonArc |
|---|---:|---:|
| `ALL*` | **39.1 (9/23)** | 26.1 (6/23) |
| AnswerabilityQ [ALL] | 39.1 | 43.5 |
| Info-AccessQ [ALL] | **47.8** | 26.1 |

CanonArc loses ~13 pp on the control task, driven by info-accessibility on fully
accessible conversations — the same direction as the DeepSeek/Qwen control
results, though the subset is small (23 sets).

## 3. Tokens, cost, time

API-reported tokens; the OpenAI tokenizer count is exact for this run.

| Run | Prompt tokens | Completion tokens | Reasoning | API cost | Wall clock |
|---|---:|---:|---:|---:|---:|
| raw | 1,043,803 | 18,926 | 0 | **$2.27** | 4m00s |
| CanonArc | 1,164,018 | 42,572 | 32 | **$2.71** | 4m32s |
| **Total** | **2,207,821** | **61,498** | **32** | **$4.98** | **8m32s** |

- CanonArc QA prompts are ~11% smaller (930k vs 1,044k), but the one-time
  ingestion (190 calls, 234k prompt tokens, 14k completion tokens) more than
  offsets it: net +11.5% prompt tokens.
- Cost includes the $0.10/M cached-input discount for 26.9k cached tokens; list
  price without the discount would be $5.03.
- **Estimate vs actual:** the 2% nested calibration slice predicted ~$5.1 and
  ~9–10 min; the actual run came in at **$4.98 / 8m32s** (the 2% inferences were
  reused, so only the remaining 80% of questions were generated).

## 4. Caveats

1. `reasoning_effort="none"` is not available for this model; the run is
   effectively "lowest effort", and the report filenames carry the `nothink` tag
   for consistency with the other 0.1 runs. Reasoning tokens were 32 total.
2. The API rejects `temperature=0` for GPT-6.2 Sol, so this run uses the default
   temperature (1). It is not temperature-matched to the DeepSeek/Qwen runs.
3. Three CanonArc list questions hit empty-content retries; one (set `23-0-0`)
   still returned an empty answer after 8 attempts and is scored wrong. Raw mode
   had no retries and no truncations (`truncated_length_count=0`).
4. Code change: `fantom_canonarc/model_openai_compat.py` now sends
   `max_completion_tokens` (instead of `max_tokens`), omits temperature for
   GPT-5/6/o-series, and downgrades `none`/`minimal` to `low` for models that
   reject them. Ruff and `py_compile` pass; the change is uncommitted.

## Files

- `canonarc/outputs/results/REPORT_short_input_gpt-6.2-sol_nothink_strat0.1_s99_cot-False.json`
- `canonarc/outputs/results/REPORT_short_input_gpt-6.2-sol_canonarc_v4_nothink_strat0.1_s99_cot-False.json`
- `canonarc/outputs/results/USAGE_short_input_gpt-6.2-sol{,_canonarc_v4}_nothink_strat0.1_s99_cot-False.json`
- `canonarc/outputs/results/control_task_report_short_input_gpt-6.2-sol{,_canonarc_v4}_nothink_strat0.1_s99_cot-False.json`
- Resumable cache: `canonarc/outputs/cache/gpt-6.2-sol_nothink_short/`
