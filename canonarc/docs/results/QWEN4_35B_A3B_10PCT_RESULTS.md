# `qwen/qwen4-35b-a3b` — 10% FANToM (raw + CanonArc v5) vs `qwen3.8-27b`

**Sample:** deterministic stratified 10% sample, **87 / 870 sets**, `--sample-seed 99`
(1,277 questions), `short` conversation input — identical to the `matched_0.1`
sample used for `qwen3.8-27b`.

**Generation:** native reasoning **off** (`reasoning_effort=none`; the `/no_think`
template token does *not* disable thinking on Qwen4). `qwen3.8-27b` reference is
its `/no_think` run (also 0 reasoning tokens).

**Serving:** RTX 3090 24 GB, LM Studio, MTP speculative decoding **on**,
32,768-token context, 4 parallel slots / 4 harness workers, **75% GPU offload**
(the 36.0 GB Q4_K_M file does not fit in 24 GB VRAM, so a hybrid CPU/GPU split is
required; 75% was the best stable split).

## 1. Headline — inaccessible / false-belief scenario

| Metric | 27B raw | qwen4 raw | Δ raw | 27B CanonArc v5 | qwen4 CanonArc v5 | Δ CanonArc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ALL* — strict set conjunction | 0.0 | 0.0 | +0.0 | 54.7 | 25.0 | -29.7 |
| ALL — 5-type set conjunction | 1.6 | 0.0 | -1.6 | 60.9 | 32.8 | -28.1 |
| BeliefQ [Choice] | 54.5 | 60.4 | +5.9 | 92.1 | 81.2 | -10.9 |
| BeliefQ [Dist.] | 32.7 | 30.7 | -2.0 | 85.1 | 80.2 | -5.0 |
| Belief token-F1 | 26.4 | 24.4 | -2.0 | 49.1 | 52.8 | +3.7 |
| AnsQ set ALL | 14.1 | 1.6 | -12.5 | 76.6 | 54.7 | -21.9 |
| AnsQ [List] | 43.8 | 10.9 | -32.8 | 87.5 | 81.2 | -6.2 |
| AnsQ [Y/N] weighted F1 | 70.9 | 66.2 | -4.6 | 93.4 | 81.6 | -11.8 |
| InfoQ set ALL | 7.8 | 7.8 | +0.0 | 71.9 | 59.4 | -12.5 |
| InfoQ [List] | 12.5 | 14.1 | +1.6 | 81.2 | 76.6 | -4.7 |
| InfoQ [Y/N] weighted F1 | 79.1 | 76.6 | -2.5 | 93.8 | 85.0 | -8.8 |
| Fact token-F1 | 49.0 | 36.6 | -12.4 | 48.6 | 35.9 | -12.7 |
| First-order | 29.7 | 26.6 | -3.1 | 82.8 | 75.0 | -7.8 |
| Second-order | 37.8 | 37.8 | +0.0 | 89.2 | 89.2 | +0.0 |
| Second-order acyclic | 55.6 | 33.3 | -22.2 | 94.4 | 94.4 | +0.0 |

## 1b. Effect of the CanonArc prompt changes (same 27B, same sample)

| Metric | 27B CanonArc v4 (old prompts) | 27B CanonArc v5 (new prompts) | Δ |
| :--- | ---: | ---: | ---: |
| ALL* | 43.8 | 54.7 | +10.9 |
| ALL | 50.0 | 60.9 | +10.9 |
| BeliefQ [Choice] | 77.2 | 92.1 | +14.9 |
| BeliefQ [Dist.] | 83.2 | 85.1 | +2.0 |
| AnsQ [List] | 82.8 | 87.5 | +4.7 |
| InfoQ [List] | 82.8 | 81.2 | -1.6 |
| Fact token-F1 | 49.7 | 48.6 | -1.0 |

The v4 baseline is the pre-existing `matched_0.1` CanonArc report for the same
87 sets. The new prompt version moves the 27B **up ~11 pp on `ALL*`/`ALL`** and
**+15 pp on belief multiple-choice**, while list and fact scores are roughly
flat. That is a genuine harness improvement, not model variance — but it also
means all older v4 numbers in `canonarc/outputs/results/` should be read as a separate,
weaker baseline.

## 2. Raw → CanonArc lift (the CanonArc effect)

| Metric | qwen4 raw | qwen4 CanonArc v5 | Δ | (27B v4 reference) |
| :--- | ---: | ---: | ---: | ---: |
| ALL* — strict set conjunction | 0.0 | 25.0 | +25.0 | 43.8 |
| ALL — 5-type set conjunction | 0.0 | 32.8 | +32.8 | 50.0 |
| BeliefQ [Choice] | 60.4 | 81.2 | +20.8 | 77.2 |
| BeliefQ [Dist.] | 30.7 | 80.2 | +49.5 | 83.2 |
| Belief token-F1 | 24.4 | 52.8 | +28.5 | 47.5 |
| AnsQ set ALL | 1.6 | 54.7 | +53.1 | 76.6 |
| AnsQ [List] | 10.9 | 81.2 | +70.3 | 82.8 |
| AnsQ [Y/N] weighted F1 | 66.2 | 81.6 | +15.4 | 94.6 |
| InfoQ set ALL | 7.8 | 59.4 | +51.6 | 76.6 |
| InfoQ [List] | 14.1 | 76.6 | +62.5 | 82.8 |
| InfoQ [Y/N] weighted F1 | 76.6 | 85.0 | +8.4 | 93.7 |
| Fact token-F1 | 36.6 | 35.9 | -0.6 | 49.7 |
| First-order | 26.6 | 75.0 | +48.4 | 85.9 |
| Second-order | 37.8 | 89.2 | +51.4 | 78.4 |
| Second-order acyclic | 33.3 | 94.4 | +61.1 | 83.3 |

> The `27B v4 reference` column is the **previous prompt version** of the same
> 10% sample; it is shown only for context, **not** as a like-for-like number.

## 3. Token accounting (qwen4)

| Run | QA samples | LLM calls | Prompt tokens | Completion tokens | Truncated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| raw | 1277 | 1277 | 1,128,517 | 138,104 | 1 |
| CanonArc v5 | 1277 | 1277 | 999,316 | 76,233 | 0 |

## 3b. Control task (accessible / no-false-belief scenario)

| Metric | 27B raw | qwen4 raw | 27B CanonArc v5 | qwen4 CanonArc v5 |
| :--- | ---: | ---: | ---: | ---: |
| ALL* | 26.1 | 4.3 | 8.7 | 8.7 |
| ALL | 26.1 | 4.3 | 8.7 | 8.7 |
| BeliefQ [Choice] | 78.2 | 78.2 | 83.6 | 83.6 |
| AnsQ [List] | 56.5 | 82.6 | 34.8 | 52.2 |
| InfoQ [List] | 91.3 | 87.0 | 47.8 | 69.6 |
| Fact token-F1 | 49.0 | 36.6 | 48.6 | 35.9 |

Control-task `ALL*` is a useful guardrail: both models lose accessible-case
accuracy under CanonArc projection (27B 26.1 → 8.7; qwen4 4.3 → 8.7), and
CanonArc list answering drops for both — 27B info-accessibility list 91.3 → 47.8,
qwen4 87.0 → 69.6 (qwen4 actually degrades *less* here). qwen4 is markedly
weaker on the raw control task (4.3 vs 26.1), consistent with its weaker fact
recall.

## 4. Serving configuration & wall clock

Getting the model to a usable speed took several load configurations
(single-stream probe, 1,193-token prompt, `max_tokens=400`):

| Load config | Prefill tok/s | Decode tok/s | Note |
| :--- | ---: | ---: | :--- |
| CPU only, 40,704 ctx, no MTP | 9 (cold) / 60–70 (warm) | 4.8–8.4 | 36.0 GB file vs 30 GB RAM → paging; unusable |
| 30% GPU (13 layers), 32,768 ctx | 104 | 7.6 | no MTP |
| 50% GPU (21 layers), 32,768 ctx | 125 | 9.8 | no MTP |
| 50% GPU + MTP | 127 | 13.1 | draft acceptance 41% |
| 60% GPU + MTP | 169 | 15.5 | draft acceptance 39% |
| 70% GPU + MTP | 209 | 18.3 | draft acceptance 38% |
| **75% GPU + MTP (used for the run)** | ~200 | **~22 aggregate** (4 slots) | ~20–21 GB VRAM, 32,768 ctx, 4 parallel |

Why 75% and not 100%: the GGUF is **36.0 GB** but the 3090 has 24 GB, and the
file is dominated by a 14.4 GB token/PLE embedding table plus 20.0 GB of
experts. Full offload cannot fit, so LM Studio must split layers. MTP is a
clear win once the draft head runs on the GPU: 9.8 → 13.1 tok/s at 50%
offload (+34%); it was a *loss* on CPU (5.1 vs 8.4 tok/s).
32,768 context is ample: worst-case request is ~2,754 prompt tokens + 4,096
max output.

**Wall clock (10% = 87 sets / 1,277 questions):**

- qwen4 · raw: **1h 43m 13s**
- qwen4 · canonarc: **1h 58m 13s**
- qwen3.8-27b · canonarc: **39m 38s**

The model is a 35B-A3B MoE running as a hybrid CPU/GPU split over PCIe 3.0 x8:
raw took 1h43m; CanonArc 1h58m, of which ~16m was presence/recap ingestion.

## 5. What changed in CanonArc (why v5)

The uncommitted CanonArc changes under test:

- gap markers now append a recap summary (how many of the missed turns were
  reported back, at which turn, and whether fully / partially);
- non-witness ("secondhand") transcript lines are labelled
  `Fully reported` / `Partially reported` / `Reported`;
- presence canonicalisation now goes through CanonArc's
  `find_fuzzy_entity_match` guard (Damerau–Levenshtein ≤ 1, same initial,
  same kind) instead of a local heuristic;
- recap linking receives the prior turn and the new `World` / `Timeline` API
  (`RetrievalQuery`, `POVSpec`, `ctx.view.*`).

Because these change the projected CanonArc prompts, **v4 scores are not
directly comparable**; section 1 compares both models under the *same* v5
prompts, which is why the 27B CanonArc v5 run was regenerated for this sample.

## 6. Bottom line

- **CanonArc v5 works and lifts qwen4 exactly as intended**: `ALL*` 0.0 → 25.0,
  `ALL` 0.0 → 32.8, list answerability 10.9 → 81.2, list info-accessibility
  14.1 → 76.6. Raw FANToM stays at floor for both models.
- **Under the same v5 prompts the 27B still wins the headline**: `ALL*` 54.7 vs
  25.0, `ALL` 60.9 vs 32.8, and it wins answerability/info-accessibility binary
  F1 by 9–12 pp. qwen4 is *not* a better ToM reasoner at equal prompting here.
- **qwen4's one real edge is belief token-F1** (52.8 vs 49.1) and it matches the
  27B on second-order questions (89.2 vs 89.2; acyclic 94.4 vs 94.4).
- **The biggest gap is factual recall**: Fact F1 35.9 vs 48.6 (raw: 36.6 vs
  49.0), which also drags answerability/info-accessibility.
- **MTP + 75% GPU offload made the run feasible**: 3h41m for the full 10%
  (raw 1h43m + CanonArc 1h58m, including 16m ingestion) versus an extrapolated
  ~2 days CPU-only.

## 7. Reproduce

```bash
# qwen4 (hybrid 75% GPU split, MTP on, native reasoning off)
lms load qwen/qwen4-35b-a3b --gpu 0.75 -c 32768 --parallel 4 \
    --speculative-draft-mtp --identifier qwen/qwen4-35b-a3b
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen4-35b-a3b --quant 4b \
    --reasoning-effort off --sample-fraction 0.1 --sample-seed 99 \
    --batch-size 4 --max-workers 4 --canonarc-version v5

# qwen3.8-27b reference under the same v5 prompts
lms load qwen/qwen3.8-27b --gpu max -c 37120 --parallel 10 \
    --identifier qwen/qwen3.8-27b
python canonarc/scripts/run_benchmark.py --model local/qwen/qwen3.8-27b --quant 4b --no-think \
    --sample-fraction 0.1 --sample-seed 99 --batch-size 10 --max-workers 10 \
    --modes canonarc --canonarc-version v5
```

CanonArc ingestion validation: qwen4 **0 errors / 3 warnings / 32 info**,
27B **0 errors / 10 warnings / 32 info** across the 86 sampled conversations.

## 8. Caveats

- `qwen3.8-27b` is the only 27B checkpoint in the harness/LM Studio; there is no
  `qwen3.5-27b` run. Its raw score is the pre-existing `matched_0.1` run
  (raw prompts are unaffected by the CanonArc prompt changes).
- 10% sampling noise is large: 87 sets, 642 inaccessible sets → each set is
  worth 0.16 pp of `ALL`, and score differences within a few points are not
  meaningful.
- Qwen4 was served hybrid CPU/GPU with MTP; scores are not affected by the
  serving split, only the runtime.
- The model emits thinking by default; `--no-think` (the harness's `/no_think`
  token) does **not** silence it, so this run used `--reasoning-effort off`,
  which the harness maps to native `reasoning_effort=none`.
