# FANToM `n=ALL` — `qwen/qwen3.8-27b` results (raw + `canonarc` v4)

> **Scope.** This document presents every transferred `qwen/qwen3.8-27b` run at **`n=ALL` = 870 sets / 12,832 questions**, in both **raw** and **`canonarc` v4** evaluation modes, across two generation regimes: **LM Studio thinking disabled (`--no-think`)** and **`reasoning_effort=low`**. The `n=100` thinking runs and all other models were deliberately **not** transferred.
>
> **Provenance.** Copied byte-for-byte from `../fantom_old` on **2026-12-02**; verified with `diff -r` and SHA-256 (see §10). The new repository's resumable cache layout (`canonarc/outputs/cache/<model_tag>/<mode>/`) and report layout (`canonarc/outputs/results/`) are unchanged by the transfer, so the new harness can resume/audit these runs directly.

**Headline (inaccessible scenario, `ALL*` / `ALL`):** no-think raw **0.5 / 1.7** → `canonarc` **36.8 / 40.2**; low effort raw **0.2 / 0.2** → `canonarc` **49.4 / 60.4**. The strongest transferred configuration is **`canonarc` + `reasoning_effort=low`**.

---

## 1. What was transferred

| Run | Generation | Mode | Cache directory | QA responses |
| :--- | :--- | :--- | :--- | ---: |
| Raw · no-think | `no-think` | raw | [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/) | 12,832 |
| CanonArc · no-think | `no-think` | canonarc v4 | [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/) | 12,832 |
| Raw · effort low | `reasoning_effort=low` | raw | [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/) | 12,832 |
| CanonArc · effort low | `reasoning_effort=low` | canonarc v4 | [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/) | 12,832 |

Each run directory contains the complete inference record:

- `model_responses_*.jsonl` — per-question prompt, raw response, reasoning channel, per-sample token counts (resumable cache);
- `evaluated_responses_*.json` — the scored per-question records (`result`, `prediction`, `set_id`, `question_type`);
- `REPORT_*.json` — aggregate FANToM metrics (inaccessible scenario);
- `control_task_report_*.json` — aggregate metrics for the accessible/control scenario;
- `USAGE_*.json` and `TOKEN_STATS_*.json` — exact token accounting and distributions;
- `presence_cache/` (`canonarc` only) — 369 per-conversation presence masks and validation records.

The same four JSON report families are also mirrored into `canonarc/outputs/results/` (the harness's normal report-sync behaviour), alongside the two author-written comparison notes [`COMPARISON_qwen3.8-27b_nothink_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_nothink_all.md) and [`COMPARISON_qwen3.8-27b_reason-low_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_reason-low_all.md).

**Run configuration (all four runs):** `qwen/qwen3.8-27b` `Q4_K_M` (`4b`), local LM Studio, `short` conversation input, `--batch-size 10 --max-workers 10`, 10 parallel slots, 37,120-token context, `canonarc` `v4` variants `strict` / `marked` / `with` / `turn`.

The benchmark dataset in the destination is byte-identical to the source (`fantom_v1.json` SHA-256 `6a898e95…bc7c6e`), so all scores are directly comparable.

## 2. Headline results — inaccessible / false-belief scenario

All values are percentages (0–100). **Bold** marks the better run within each generation regime (`raw` vs `canonarc`).

| Metric | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| ALL* — strict set conjunction | 0.5 | **36.8** | 0.2 | **49.4** |
| ALL — 5-type set conjunction | 1.7 | **40.2** | 0.2 | **60.4** |
| BeliefQ [Choice] | 53.1 | **72.7** | 88.5 | **96.8** |
| BeliefQ [Dist.] | 31.6 | **85.1** | 29.7 | **83.6** |
| Belief F1 (correct responses only) | 27.0 | **48.3** | 31.4 | **51.8** |
| AnsQ — set ALL | 17.5 | **67.2** | 1.4 | **69.7** |
| AnsQ [List] | 48.2 | **78.8** | 2.7 | **81.9** |
| AnsQ [Y/N] — weighted F1 | 71.6 | **91.8** | 83.0 | **91.5** |
| InfoQ — set ALL | 10.0 | **70.7** | 0.3 | **70.2** |
| InfoQ [List] | 20.7 | **78.9** | 0.6 | **78.2** |
| InfoQ [Y/N] — weighted F1 | 78.8 | **92.8** | 88.5 | **93.3** |
| Fact F1 | 49.0 | **49.2** | **38.9** | 38.8 |
| First-Order | 28.2 | **83.0** | 25.7 | **81.3** |
| Second-Order | 37.9 | **88.9** | 37.0 | **87.7** |
| Second-Order Acyclic | 39.4 | **89.7** | 38.9 | **88.6** |

> **Caveat on the low-effort choice column.** The upstream letter-anywhere rule inflates `BeliefQ [Choice]` at low effort. The strict first-commitment re-score is **≈75%** for both low-effort runs, not 88.5 / 96.8 (see §8.1).

### 2.1 Set-level conjunction (642 inaccessible sets)

`ALL` requires *every* belief-MC, answerability and info-accessibility question in a set to be correct. Counts are the implied fully-correct sets out of **642**; the percentage in parentheses is the report value.

| Run | ALL* (all target questions correct) | ALL (5-type conjunction correct) |
| :--- | ---: | ---: |
| Raw · no-think | 3 / 642 (0.5%) | 11 / 642 (1.7%) |
| CanonArc · no-think | 236 / 642 (36.8%) | 258 / 642 (40.2%) |
| Raw · effort low | 1 / 642 (0.2%) | 1 / 642 (0.2%) |
| CanonArc · effort low | 317 / 642 (49.4%) | 388 / 642 (60.4%) |

### 2.2 Deltas on the headline metrics

Positive = the second run is higher. The first two columns isolate the effect of `canonarc`; the last two isolate the effect of raising effort from no-think to low *within* a mode.

| Metric | CanonArc − Raw (NoThink) | CanonArc − Raw (low) | Low − NoThink (Raw) | Low − NoThink (CanonArc) |
| :--- | ---: | ---: | ---: | ---: |
| ALL* — strict set conjunction | +36.3 | +49.2 | -0.3 | +12.6 |
| ALL — 5-type set conjunction | +38.5 | +60.3 | -1.6 | +20.2 |
| BeliefQ [Choice] | +19.6 | +8.3 | +35.4 | +24.1 |
| BeliefQ [Dist.] | +53.5 | +53.9 | -1.9 | -1.5 |
| AnsQ [List] | +30.6 | +79.3 | -45.6 | +3.1 |
| InfoQ [List] | +58.2 | +77.5 | -20.1 | -0.8 |
| Fact F1 | +0.1 | -0.1 | -10.1 | -10.4 |
| Second-Order | +51.0 | +50.7 | -0.9 | -1.1 |

## 3. Theory-of-mind order and character consistency

| Metric | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| First-Order | 28.2 | 83.0 | 25.7 | 81.3 |
| Second-Order | 37.9 | 88.9 | 37.0 | 87.7 |
| Second-Order Acyclic | 39.4 | 89.7 | 38.9 | 88.6 |
| Second-Order Cyclic | 36.4 | 88.1 | 35.2 | 86.9 |
| ALL_character | 40.0 | 75.3 | 52.4 | 77.6 |
| Character answer consistency | 52.2 | 89.6 | 66.7 | 85.2 |

## 4. Control task — accessible scenario

The control task asks the same question types when the queried character *did* witness the relevant turns. A well-behaved system should stay high here while improving the inaccessible scenario. Values are percentages.

| Metric | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| ALL* — strict set conjunction | 17.1 | 24.1 | 30.3 | 15.4 |
| ALL — 5-type set conjunction | 18.4 | 27.2 | 34.2 | 20.2 |
| BeliefQ [Choice] | 82.1 | 89.0 | 79.5 | 85.2 |
| BeliefQ [Dist.] | 87.2 | 79.9 | 89.9 | 78.1 |
| Belief F1 (correct responses only) | 30.1 | 45.1 | 32.3 | 40.1 |
| AnsQ — set ALL | 25.3 | 34.5 | 55.0 | 35.4 |
| AnsQ [List] | 54.6 | 45.0 | 91.3 | 50.7 |
| AnsQ [Y/N] — weighted F1 | 78.8 | 94.4 | 91.0 | 92.4 |
| InfoQ — set ALL | 80.8 | 45.0 | 57.6 | 27.5 |
| InfoQ [List] | 91.7 | 52.4 | 96.5 | 53.3 |
| InfoQ [Y/N] — weighted F1 | 97.6 | 95.8 | 92.0 | 86.7 |
| Fact F1 | 49.0 | 49.2 | 38.9 | 38.8 |
| First-Order | 93.0 | 76.8 | 90.8 | 77.6 |
| Second-Order | 83.1 | 82.1 | 89.3 | 78.4 |
| Second-Order Acyclic | 75.0 | 50.0 | 68.8 | 50.0 |

*Fact F1 is identical in both scenarios because fact questions are not filtered by accessibility; the value is repeated here only for completeness.*

### 4.1 Accessible error breakdown

| Diagnostic | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| List: wrongly excluded an aware character (count) | 99 | 121 | 13 | 108 |
| List: wrongly included an unaware character (count) | 4 | 3 | 6 | 3 |
| List: did both (count) | 1 | 2 | 1 | 2 |
| Binary: false negatives (count) | 312 | 145 | 246 | 295 |
| Binary: false positives (count) | 0 | 1 | 0 | 0 |

## 5. Set-conjunction ablations (inaccessible scenario)

Each row drops one question family from the 5-type `ALL` conjunction. The gap between `ALL` and these rows shows which question type drives the set-level score.

| Variant | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| ALL without belief MC | 3.6 | 60.8 | 0.0 | 62.4 |
| ALL without AnsQ [List] | 2.0 | 41.3 | 0.3 | 61.4 |
| ALL without AnsQ [Y/N] | 4.2 | 45.6 | 0.2 | 66.2 |
| ALL without InfoQ [List] | 4.8 | 41.1 | 1.4 | 63.1 |
| ALL without InfoQ [Y/N] | 2.8 | 42.2 | 0.2 | 63.2 |
| ALL without both binary types | 7.2 | 49.8 | 0.2 | 72.6 |
| ALL without both list types | 5.8 | 44.7 | 38.2 | 66.7 |

## 6. Token usage

Exact totals from `USAGE_*.json`. `QA total` excludes the one-time `canonarc` ingestion pass; `Grand total` includes it. Token/QA divides the grand total by 12,832 questions.

| Run | Sets / QAs | QA calls | Ingest calls | Prompt (QA) | Completion (QA) | Reasoning (QA) | QA total | Ingestion | Grand total | Tokens / QA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw · no-think | 870 / 12,832 | 12,832 | — | 12,102,562 | 774,469 | 0 | 12,877,031 | — | 12,877,031 | 1004 |
| CanonArc · no-think | 870 / 12,832 | 12,839 | 816 | 10,562,033 | 243,970 | 0 | 10,806,003 | 1,124,597 | 11,930,600 | 930 |
| Raw · effort low | 870 / 12,832 | 12,832 | — | 11,897,250 | 5,280,934 | 4,247,902 | 17,178,184 | — | 17,178,184 | 1339 |
| CanonArc · effort low | 870 / 12,832 | 12,834 | 825 | 10,330,742 | 5,523,030 | 4,560,564 | 15,853,772 | 1,474,159 | 17,327,931 | 1350 |

No run truncated a response (`truncated_length_count = 0` in all four QA usages). Reasoning tokens: **0** for both no-think runs, **4,247,902** raw and **4,560,564** `canonarc` at low effort, plus **373,722** ingestion reasoning.

### 6.1 Per-question token distribution (QA prompts)

`p50 / p95 / max` from `TOKEN_STATS_*.json` (`overall`).

| Run | Prompt p50 / p95 / max | Completion p50 / p95 / max | Reasoning p50 / p95 / max | Total p50 / p95 / max |
| :--- | ---: | ---: | ---: | ---: |
| Raw · no-think | 868 / 1450 / 1,937 | 4 / 257 / 3,350 | 0 / 0 / 0 | 909 / 1601 / 4,496 |
| CanonArc · no-think | 804 / 1422 / 8,512 | 4 / 68 / 1,206 | 0 / 0 / 0 | 824 / 1441 / 8,536 |
| Raw · effort low | 852 / 1434 / 1,921 | 362 / 873 / 2,573 | 280 / 734 / 2,302 | 1270 / 2081 / 4,176 |
| CanonArc · effort low | 784 / 1407 / 2,754 | 337 / 1079 / 9,085 | 249 / 1003 / 8,939 | 1153 / 2206 / 11,839 |

### 6.2 Total QA tokens by question type

| Question type | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| Fact | 840,699 | 840,461 | 1,026,352 | 1,027,746 |
| AnsQ [Y/N] | 3,331,240 | 2,717,664 | 4,525,614 | 3,785,978 |
| AnsQ [List] | 1,018,872 | 947,161 | 1,325,628 | 1,335,851 |
| Belief accessible (open) | 593,094 | 476,522 | 765,234 | 656,323 |
| Belief accessible [Choice] | 590,694 | 539,015 | 925,510 | 910,431 |
| Belief inaccessible (open) | 1,043,755 | 648,986 | 1,313,489 | 908,952 |
| Belief inaccessible [Choice] | 1,014,070 | 773,061 | 1,590,344 | 1,275,790 |
| InfoQ [Y/N] | 3,506,964 | 2,875,327 | 4,407,943 | 4,038,182 |
| InfoQ [List] | 937,643 | 987,806 | 1,298,070 | 1,914,519 |

## 7. Runtime

Wall-clock from the run manifests / segment logs. The low-effort raw pass was split into three segments after two interruptions; its time is the sum of the segments.

| Mode | NoThink | Effort low | Δ | Slowdown |
| :--- | ---: | ---: | ---: | ---: |
| raw | 4h 42m 36s | 9h 07m 24s | +4h 24m 48s | 1.94× |
| `canonarc` | 6h 03m 58s | 11h 02m 20s | +4h 58m 22s | 1.82× |
| **Total** | **10h 46m 34s** | **20h 09m 44s** | **+9h 23m 10s** | **1.87×** |

Per question: raw **1.32 s → 2.56 s**; `canonarc` **1.70 s → 3.10 s**.

## 8. Scoring audits

The audit numbers below come from the two copied comparison notes ([`COMPARISON_qwen3.8-27b_nothink_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_nothink_all.md), [`COMPARISON_qwen3.8-27b_reason-low_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_reason-low_all.md)); they are not fields in the `REPORT_*.json` files.

### 8.1 Multiple-choice: upstream rule vs strict first commitment

The upstream scorer credits a choice if the letter appears **anywhere** in the response. The strict audit re-scores the committed answer. The 1,540 items are all belief-MC items in both scenarios (547 accessible + 993 inaccessible), so the "harness" column is not the same quantity as the inaccessible-only `BeliefQ [Choice]` in §2.

| Run | MC items | Harness (letter anywhere) | Strict (first commitment) | Inflation |
| :--- | ---: | ---: | ---: | ---: |
| Raw · NoThink | 1,540 | 63.4 | 63.1 | +0.3 pp |
| CanonArc · NoThink | 1,540 | 78.5 | 78.0 | +0.5 pp |
| Raw · low | 1,540 | 85.3 | 75.4 | **+9.9 pp** |
| CanonArc · low | 1,540 | 92.7 | 74.9 | **+17.8 pp** |

For no-think the inflation is **negligible (≤ 0.5 pp)**; at low effort the model restates options in `content`, so the harness `BeliefQ [Choice]` (88.5 raw / 96.8 `canonarc`) overstates the committed score by ~10–18 pp. Quote **≈75%** for both low-effort runs.

### 8.2 List questions: whole-response vs committed answer

1,740 list items (870 answerability + 870 info-accessibility). *Gold coverage* is the share of gold characters named; *unaware inclusion* is the share of responses that wrongly name a character who did not witness the fact.

| Run | List items | Harness | Committed | Gold coverage | Unaware inclusion |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw · NoThink | 1,740 | 44.7 | 44.8 | 80.2 | 36.4 |
| CanonArc · NoThink | 1,740 | 70.9 | 70.9 | 79.6 | 9.5 |
| Raw · low | 1,740 | 25.9 | 25.9 | **98.0** | **72.4** |
| CanonArc · low | 1,740 | 72.6 | 72.6 | 80.3 | 8.2 |

Harness ≈ committed everywhere (no reasoning-text leakage). The no-think and low-effort raw failures are genuine presence-tracking failures: the low-effort model names almost every gold character (98.0%) but also names unaware characters 72.4% of the time, which the whole-response rule scores as wrong. `canonarc` cuts unaware inclusion to ~8–10%.

### 8.3 Where the list errors come from (inaccessible scenario)

Counts of diagnosed failure modes from the report's `wrong_reasons:freq` blocks. A response can be counted in more than one list category.

| Diagnostic | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| List: excluded an aware character | 186 | 64 | 13 | 55 |
| List: included an unaware character | 141 | 66 | 610 | 58 |
| List: did both | 5 | 6 | 1 | 3 |
| Binary: false negatives | 444 | 146 | 257 | 257 |
| Binary: false positives | 624 | 195 | 368 | 86 |
| Binary: irrelevant response | 1 | 0 | 0 | 0 |

## 9. Reading the results

- **No-think raw is near the floor.** `ALL*` = 0.5% and `ALL` = 1.7% — only **11 of 642** inaccessible sets survive the `ALL` conjunction. Per-question belief MC is 53.1% and list/binary metrics are weak across the board.
- **`canonarc` is the decisive gain for no-think.** It lifts `ALL*` to **36.8%** and `ALL` to **40.2%** (**258/642** sets), with belief distance 85.1%, list 78.8/78.9%, and binary F1 91.8/92.8%. That is a **+36.3 pp** `ALL*` / **+38.5 pp** `ALL` improvement over raw.
- **Low effort helps belief MC but destroys raw list answers.** Harness belief MC rises to 88.5%, but unaware-name inclusion jumps to 72.4% and raw `ALL` collapses to 0.2% — the `ALL_without_list` ablation is **38.2%**, showing list questions alone cause the collapse.
- **`canonarc` rescues low effort and produces the best overall run here.** With `canonarc`, low effort reaches **`ALL*` 49.4% / `ALL` 60.4%** (**317/642** / **388/642** sets), list scores 81.9/78.2%, and unaware-name inclusion drops to 8.2%. This is the strongest configuration in the transferred set.
- **All-in token cost.** No-think: 12.88M raw / 11.93M `canonarc`; low effort: 17.18M raw / 17.33M `canonarc`. Per-question: 1,004 / 930 (no-think) and 1,339 / 1,350 (low).
- **Runtime.** Low effort is **1.87×** slower overall (20h10m vs 10h47m), driven by 9.18M reasoning tokens.
- **The control task is a trade-off, not a free win.** At no-think, `canonarc` *improves* the accessible set conjunctions (17.1 → 24.1 `ALL*`; 18.4 → 27.2 `ALL`) but *lowers* accessible info-accessibility list (91.7 → 52.4) and first-order (93.0 → 76.8). At low effort the accessible set scores are lower for `canonarc` (15.4 / 20.2) than for raw (30.3 / 34.2). The inaccessible-scenario gains therefore come with measurable accessible-scenario costs.
- **Fact F1 falls at low effort** (49.0 → 38.9 raw; 49.2 → 38.8 `canonarc`) even though `fact_contains_all_gold_entities` rises (65.6 → 83.2 raw; 65.3 → 83.5 `canonarc`): the low-effort model names more gold entities but writes longer, less precise fact answers.

## 10. Caveats and provenance

1. **`canonarc` is not the same build across the two regimes.** The no-think runs used the 0.2.0 / `899da24` code; the low-effort `canonarc` run used `main @ 9a01ac8` (`show_witnesses` → `show_awareness`). The **raw** comparisons are unaffected; **canonarc-vs-canonarc** and **low-vs-no-think under `canonarc`** deltas are indicative, not a clean controlled comparison.
2. **The low-effort raw pass was interrupted twice** (a GPU stop and a failed duplicate `lms load`). Its wall-clock is the sum of three segments (1,800 s + 23,324 s + 7,720 s); the cache is complete and reports 100% at 12,832/12,832.
3. **No-think changes the prompt for Qwen.** `--no-think` appends `/no_think` to the prompt in addition to the LM Studio toggle, so no-think and low-effort prompts differ by that control token.
4. **`BeliefQ [Choice]` at low effort is inflated** by the upstream letter-anywhere rule; use the strict audit (≈75%) from §8.1.
5. **`BeliefQ [Dist.]` is an embedding-similarity metric** and is depressed by verbose answers; compare it alongside belief MC rather than alone.
6. **Reports are percentages stored with 3 decimals.** The appendix reproduces every stored value at 2-decimal precision; the raw JSONs are authoritative.
7. **`canonarc` ingestion** covered 369 unique short-context conversations (816 calls at no-think, 825 at low effort) with **0 presence-validation errors** (44 warnings / 126 info at no-think; 41 warnings / 127 info at low).
8. **These are the original pre-refactor artifacts.** They were produced by the `fantom_old` harness; the refactored `fantom_canonarc` harness keeps the same report filenames, `<model_tag>/<mode>/` cache layout, and pinned scoring fork (`fantom_canonarc/eval_base.py`), so no field translation was needed.

**Verification performed on transfer:**

- `diff -r` between source and destination cache trees: **identical** for both model tags.
- File counts: **383** files in each model cache tree; 16 report JSONs + 2 comparison MDs in `canonarc/outputs/results/`.
- `cmp` of all 18 report/comparison files against the source: **identical**.
- Dataset `data/fantom/fantom_v1.json`: SHA-256 `6a898e95df9fa48608232e45a8eb8f531e4d633aaf1a023a2b910991a6bc7c6e` in both trees.

### 10.1 Artifact checksums (SHA-256)

| Artifact | SHA-256 |
| :--- | :--- |
| [`REPORT_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_nothink_cot-False.json) | `ae6ce389b9991903443dd4c803e0f493b5b1f0ee32311984f954b996fda02dff` |
| [`REPORT_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | `7bc61a0a0cc58c4ef26bad2b2be87d2f99124045776b9d131a025da00097afd5` |
| [`REPORT_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_reason-low_cot-False.json) | `4de710c8256da2cb75bf268c262a2fe3b1ec67980aa403a44cb75be0e33b8780` |
| [`REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | `339d0eb4ec32f80a26e7d8945754c48a8d7d4c9c8b21c6ced9a4a042d3b0485e` |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/manifest.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/manifest.json) | `bd0782da2b338a33d38813b421a103661bb404491b0f538cd43a02e72a8c2784` |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/manifest.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/manifest.json) | `c14492d2773fb8884eaececd73b1ecc6e70e1f163149c2eab2678d59074bafc0` |

## Appendix A — complete inaccessible-scenario report

Every numeric field in the four `REPORT_*.json` files. Keys are reproduced verbatim so they can be matched against the JSON. Counts (`*-tp`, `*-fp`, `*-fn`, `*-tn`, `*-irrelevant`) are integers; all other values are percentages.

| Metric key | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| `inaccessible:set:ALL*` | 0.47 | 36.76 | 0.16 | 49.38 |
| `inaccessible:set:ALL` | 1.71 | 40.19 | 0.16 | 60.44 |
| `inaccessible:set:ALL_without_tom:belief:inaccessible:multiple-choice` | 3.59 | 60.84 | 0.00 | 62.40 |
| `inaccessible:set:ALL_without_tom:answerability:list` | 2.02 | 41.28 | 0.31 | 61.37 |
| `inaccessible:set:ALL_without_tom:answerability:binary` | 4.21 | 45.64 | 0.16 | 66.20 |
| `inaccessible:set:ALL_without_tom:info_accessibility:list` | 4.83 | 41.12 | 1.40 | 63.08 |
| `inaccessible:set:ALL_without_tom:info_accessibility:binary` | 2.80 | 42.21 | 0.16 | 63.24 |
| `inaccessible:set:ALL_without_binary` | 7.17 | 49.84 | 0.16 | 72.59 |
| `inaccessible:set:ALL_without_list` | 5.76 | 44.70 | 38.16 | 66.67 |
| `inaccessible:set:ALL_without_belief` | 3.59 | 60.84 | 0.00 | 62.40 |
| `inaccessible:belief:multiple-choice` | 53.07 | 72.71 | 88.52 | 96.78 |
| `inaccessible:belief:distance` | 31.62 | 85.10 | 29.71 | 83.58 |
| `inaccessible:belief_true_word-f1` | 26.97 | 48.31 | 31.45 | 51.79 |
| `inaccessible:answerability:set:ALL` | 17.47 | 67.24 | 1.40 | 69.73 |
| `inaccessible:answerability:list` | 48.21 | 78.78 | 2.65 | 81.90 |
| `inaccessible:answerability:binary-f1` | 71.61 | 91.79 | 82.99 | 91.53 |
| `inaccessible:info_accessibility:set:ALL` | 9.98 | 70.67 | 0.31 | 70.20 |
| `inaccessible:info_accessibility:list` | 20.75 | 78.94 | 0.62 | 78.16 |
| `inaccessible:info_accessibility:binary-f1` | 78.78 | 92.79 | 88.54 | 93.29 |
| `inaccessible:answerability:binary-accuracy` | 70.79 | 91.82 | 83.19 | 91.46 |
| `inaccessible:answerability:binary-yes_precision` | 82.61 | 93.87 | 87.07 | 95.14 |
| `inaccessible:answerability:binary-yes_recall` | 74.68 | 94.70 | 89.71 | 92.74 |
| `inaccessible:answerability:binary-no_recall` | 61.15 | 84.71 | 67.08 | 88.30 |
| `inaccessible:answerability:binary-irrelevant_rate` | 0.04 | 0.00 | 0.00 | 0.00 |
| `inaccessible:answerability:binary-tp` | 1,183 | 1,500 | 1,421 | 1,469 |
| `inaccessible:answerability:binary-fp` | 249 | 98 | 211 | 75 |
| `inaccessible:answerability:binary-fn` | 401 | 84 | 163 | 115 |
| `inaccessible:answerability:binary-tn` | 392 | 543 | 430 | 566 |
| `inaccessible:answerability:binary-irrelevant` | 1 | 0 | 0 | 0 |
| `inaccessible:info_accessibility:binary-accuracy` | 81.17 | 92.85 | 88.72 | 93.12 |
| `inaccessible:info_accessibility:binary-yes_precision` | 80.42 | 94.01 | 90.47 | 99.24 |
| `inaccessible:info_accessibility:binary-yes_recall` | 97.22 | 96.09 | 94.07 | 91.03 |
| `inaccessible:info_accessibility:binary-no_recall` | 41.50 | 84.87 | 75.51 | 98.28 |
| `inaccessible:info_accessibility:binary-irrelevant_rate` | 0.00 | 0.00 | 0.00 | 0.00 |
| `inaccessible:info_accessibility:binary-tp` | 1,540 | 1,522 | 1,490 | 1,442 |
| `inaccessible:info_accessibility:binary-fp` | 375 | 97 | 157 | 11 |
| `inaccessible:info_accessibility:binary-fn` | 44 | 62 | 94 | 142 |
| `inaccessible:info_accessibility:binary-tn` | 266 | 544 | 484 | 630 |
| `inaccessible:info_accessibility:binary-irrelevant` | 0 | 0 | 0 | 0 |
| `fact_word-f1` | 49.03 | 49.16 | 38.89 | 38.78 |
| `fact_contains_all_gold_entities` | 65.59 | 65.34 | 83.17 | 83.54 |
| `inaccessible:first-order` | 28.19 | 83.02 | 25.70 | 81.31 |
| `inaccessible:second-order` | 37.89 | 88.89 | 37.04 | 87.75 |
| `inaccessible:second-order:acyclic` | 39.43 | 89.71 | 38.86 | 88.57 |
| `inaccessible:second-order:cyclic` | 36.36 | 88.07 | 35.23 | 86.93 |
| `inaccessible:set:ALL_character` | 39.97 | 75.28 | 52.35 | 77.61 |
| `inaccessible:set:character_answer_consistency` | 52.18 | 89.62 | 66.74 | 85.17 |

## Appendix B — complete accessible/control report

Every numeric field in the four `control_task_report_*.json` files.

| Metric key | Raw · NoThink | CanonArc · NoThink | Raw · low | CanonArc · low |
| :--- | ---: | ---: | ---: | ---: |
| `accessible:set:ALL*` | 17.11 | 24.12 | 30.26 | 15.35 |
| `accessible:set:ALL` | 18.42 | 27.19 | 34.21 | 20.18 |
| `accessible:set:ALL_without_tom:belief:accessible:multiple-choice` | 23.68 | 29.82 | 42.10 | 21.49 |
| `accessible:set:ALL_without_tom:answerability:list` | 27.19 | 35.09 | 35.09 | 23.25 |
| `accessible:set:ALL_without_tom:answerability:binary` | 38.60 | 31.58 | 45.61 | 21.05 |
| `accessible:set:ALL_without_tom:info_accessibility:list` | 18.86 | 29.39 | 34.21 | 21.93 |
| `accessible:set:ALL_without_tom:info_accessibility:binary` | 18.86 | 29.39 | 42.98 | 26.32 |
| `accessible:set:ALL_without_binary` | 40.35 | 35.97 | 64.91 | 30.70 |
| `accessible:set:ALL_without_list` | 29.39 | 53.51 | 36.40 | 30.26 |
| `accessible:set:ALL_without_belief` | 23.68 | 29.82 | 42.10 | 21.49 |
| `accessible:belief:multiple-choice` | 82.08 | 89.03 | 79.53 | 85.19 |
| `accessible:belief:distance` | 87.20 | 79.89 | 89.94 | 78.06 |
| `accessible:belief_true_word-f1` | 30.12 | 45.11 | 32.27 | 40.13 |
| `accessible:answerability:set:ALL` | 25.33 | 34.50 | 55.02 | 35.37 |
| `accessible:answerability:list` | 54.59 | 44.98 | 91.27 | 50.66 |
| `accessible:answerability:binary-f1` | 78.76 | 94.40 | 90.97 | 92.38 |
| `accessible:info_accessibility:set:ALL` | 80.79 | 44.98 | 57.64 | 27.51 |
| `accessible:info_accessibility:list` | 91.70 | 52.40 | 96.51 | 53.27 |
| `accessible:info_accessibility:binary-f1` | 97.60 | 95.77 | 91.99 | 86.72 |
| `accessible:answerability:binary-accuracy` | 65.15 | 89.61 | 83.65 | 86.06 |
| `accessible:answerability:binary-yes_precision` | 100.00 | 99.86 | 100.00 | 100.00 |
| `accessible:answerability:binary-yes_recall` | 65.10 | 89.72 | 83.63 | 86.04 |
| `accessible:answerability:binary-no_recall` | 100.00 | 0.00 | 100.00 | 100.00 |
| `accessible:answerability:binary-irrelevant_rate` | 0.00 | 0.00 | 0.00 | 0.00 |
| `accessible:answerability:binary-tp` | 513 | 707 | 659 | 678 |
| `accessible:answerability:binary-fp` | 0 | 1 | 0 | 0 |
| `accessible:answerability:binary-fn` | 275 | 81 | 129 | 110 |
| `accessible:answerability:binary-tn` | 1 | 0 | 1 | 1 |
| `accessible:answerability:binary-irrelevant` | 0 | 0 | 0 | 0 |
| `accessible:info_accessibility:binary-accuracy` | 95.31 | 91.89 | 85.17 | 76.55 |
| `accessible:info_accessibility:binary-yes_precision` | 100.00 | 100.00 | 100.00 | 100.00 |
| `accessible:info_accessibility:binary-yes_recall` | 95.31 | 91.89 | 85.17 | 76.55 |
| `accessible:info_accessibility:binary-no_recall` | 0.00 | 0.00 | 0.00 | 0.00 |
| `accessible:info_accessibility:binary-irrelevant_rate` | 0.00 | 0.00 | 0.00 | 0.00 |
| `accessible:info_accessibility:binary-tp` | 752 | 725 | 672 | 604 |
| `accessible:info_accessibility:binary-fp` | 0 | 0 | 0 | 0 |
| `accessible:info_accessibility:binary-fn` | 37 | 64 | 117 | 185 |
| `accessible:info_accessibility:binary-tn` | 0 | 0 | 0 | 0 |
| `accessible:info_accessibility:binary-irrelevant` | 0 | 0 | 0 | 0 |
| `fact_word-f1` | 49.03 | 49.16 | 38.89 | 38.78 |
| `fact_contains_all_gold_entities` | 65.59 | 65.34 | 83.17 | 83.54 |
| `accessible:first-order` | 92.98 | 76.75 | 90.79 | 77.63 |
| `accessible:second-order` | 83.07 | 82.13 | 89.34 | 78.37 |
| `accessible:second-order:accessible` | 83.92 | 84.27 | 91.26 | 80.77 |
| `accessible:second-order:acyclic` | 75.00 | 50.00 | 68.75 | 50.00 |
| `accessible:second-order:cyclic` | 76.47 | 76.47 | 76.47 | 64.71 |
| `accessible:set:ALL_character` | 56.39 | 73.92 | 72.06 | 61.13 |
| `accessible:set:character_answer_consistency` | 57.03 | 80.73 | 77.69 | 68.06 |

## Appendix C — file inventory

| Path | Bytes | Description |
| :--- | ---: | :--- |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/model_responses_short_input_qwen3.8-27b_nothink_cot-False.jsonl`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/model_responses_short_input_qwen3.8-27b_nothink_cot-False.jsonl) | 60,722,450 | per-question inference cache |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/evaluated_responses_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/evaluated_responses_short_input_qwen3.8-27b_nothink_cot-False.json) | 113,359,708 | scored records |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/REPORT_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/REPORT_short_input_qwen3.8-27b_nothink_cot-False.json) | 2,950 | aggregate report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/control_task_report_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/control_task_report_short_input_qwen3.8-27b_nothink_cot-False.json) | 2,827 | control-task report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/USAGE_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/USAGE_short_input_qwen3.8-27b_nothink_cot-False.json) | 461 | token usage |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/TOKEN_STATS_short_input_qwen3.8-27b_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/raw/TOKEN_STATS_short_input_qwen3.8-27b_nothink_cot-False.json) | 14,231 | token distribution |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/model_responses_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.jsonl`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/model_responses_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.jsonl) | 50,778,044 | per-question inference cache |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/evaluated_responses_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/evaluated_responses_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | 112,814,505 | scored records |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/REPORT_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/REPORT_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | 2,920 | aggregate report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/control_task_report_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/control_task_report_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | 2,856 | control-task report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/USAGE_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/USAGE_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | 1,126 | token usage |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/TOKEN_STATS_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/TOKEN_STATS_short_input_qwen3.8-27b_canonarc_v4_nothink_cot-False.json) | 15,371 | token distribution |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/model_responses_short_input_qwen3.8-27b_reason-low_cot-False.jsonl`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/model_responses_short_input_qwen3.8-27b_reason-low_cot-False.jsonl) | 86,634,427 | per-question inference cache |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/evaluated_responses_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/evaluated_responses_short_input_qwen3.8-27b_reason-low_cot-False.json) | 116,612,415 | scored records |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/REPORT_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/REPORT_short_input_qwen3.8-27b_reason-low_cot-False.json) | 2,907 | aggregate report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/control_task_report_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/control_task_report_short_input_qwen3.8-27b_reason-low_cot-False.json) | 2,831 | control-task report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/USAGE_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/USAGE_short_input_qwen3.8-27b_reason-low_cot-False.json) | 475 | token usage |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/TOKEN_STATS_short_input_qwen3.8-27b_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/raw/TOKEN_STATS_short_input_qwen3.8-27b_reason-low_cot-False.json) | 14,534 | token distribution |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/model_responses_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.jsonl`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/model_responses_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.jsonl) | 79,915,850 | per-question inference cache |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/evaluated_responses_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/evaluated_responses_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | 116,209,253 | scored records |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | 2,919 | aggregate report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/control_task_report_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/control_task_report_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | 2,829 | control-task report |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/USAGE_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/USAGE_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | 1,102 | token usage |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/TOKEN_STATS_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/TOKEN_STATS_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json) | 15,765 | token distribution |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/manifest.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/manifest.json) | 589 | run manifest / flags / timestamps |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/progress.json`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/progress.json) | 265 | completion progress |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/presence_cache/`](canonarc/outputs/cache/qwen3.8-27b_4b_nothink_short/canonarc_v4/presence_cache/) | 618,339 | presence masks (369 files) |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/manifest.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/manifest.json) | 612 | run manifest / flags / timestamps |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/progress.json`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/progress.json) | 265 | completion progress |
| [`canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/presence_cache/`](canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/presence_cache/) | 1,152,905 | presence masks (369 files) |
| [`canonarc/outputs/results/COMPARISON_qwen3.8-27b_nothink_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_nothink_all.md) | 5,514 | author comparison note |
| [`canonarc/outputs/results/COMPARISON_qwen3.8-27b_reason-low_all.md`](canonarc/outputs/results/COMPARISON_qwen3.8-27b_reason-low_all.md) | 5,069 | author comparison note |

## Reproduce

From the repository root, with the local LM Studio server running:

```bash
# no-think: raw + canonarc v4
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --no-think --run-tag nothink --canonarc-version v4 \
    --conversation-input-type short --batch-size 10 --max-workers 10

# low effort: raw + canonarc v4
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --reasoning-effort low --canonarc-version v4 \
    --conversation-input-type short --batch-size 10 --max-workers 10

# status of a cached run
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b \
    --no-think --canonarc-version v4 --status
```

Reports are synced to `canonarc/outputs/results/` automatically; the per-model cache retains the resumable JSONL and evaluated records.

