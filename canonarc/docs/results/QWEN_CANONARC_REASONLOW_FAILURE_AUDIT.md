# Qwen 3.8-27B · CanonArc v4 · reasoning low — failed-sample audit

**Scope.** The completed `qwen/qwen3.8-27b` 4-bit run on the full 870-set FANToM
dataset, short context, `reasoning_effort=low`, CanonArc v4
(`strict` / `marked` / `with` / `turn`). Files:

- `canonarc/outputs/cache/qwen3.8-27b_4b_reason-low_short/canonarc_v4/evaluated_responses_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`
- `canonarc/outputs/results/REPORT_short_input_qwen3.8-27b_canonarc_v4_reason-low_cot-False.json`

The `qwen3.5-9b` reason-low CanonArc run is still in progress (≈86% at audit
time) and has no evaluated/report file, so it is not included.

The goal was to separate *model* failures from *harness* failures. The short
version: **about half of the set-level loss is not open-ended Theory-of-Mind
reasoning. It is a mismatch between FANToM's cohort-level "who knows" labels and
CanonArc's turn-level POV projection**, plus a handful of genuine scoring/prompt
bugs.

---

## 1. Headline decomposition

642 inaccessible sets, 12,832 QAs. Report headline:

| Metric (inaccessible) | Value |
|---|---:|
| `ALL*` (set conjunction) | **49.4** (317/642) |
| `ALL` (five-type conjunction) | **60.4** |
| BeliefQ [Choice] | 96.8 |
| BeliefQ [Dist.] | 83.6 |
| AnswerabilityQ [List] | 81.9 |
| Info-AccessQ [List] | 78.2 |
| AnswerabilityQ [Y/N] | 91.5 |
| Info-AccessQ [Y/N] | 93.1 |
| FactQ token-F1 | 38.8 |

Failure attribution over the 642 inaccessible sets (a set can appear in more
than one row):

| Sets touched by failure in… | Sets | Share |
|---|---:|---:|
| any binary question | **203** | 31.6% |
| any list question | **158** | 24.6% |
| belief distance (open-ended) | **141** | 22.0% |
| belief multiple-choice | 30 | 4.7% |
| **only** belief distance | 71 | 11.1% |
| **only** binary | 60 | 9.3% |
| **only** list | 25 | 3.9% |

Binary/list questions dominate the set-level conjunction. The open-ended belief
question is the largest *single* failure family, but it is not the reason
`ALL*` is 49 rather than 75.

---

## 2. Pattern A — list resolution is turn-level; the labels are cohort-level

### What the harness does

`fantom_canonarc/prompts.py:402-438` asks the model for **only** the turn(s) that
"directly state the concrete answer", and explicitly tells it *not* to include
turns that mention only a partial detail. `fantom_canonarc/list_resolution.py:213`
then calls `query_awareness(..., at_step=max_turn+1)`, i.e. **who is aware at the
end of the conversation**, including testimony/recaps.

### What the labels actually mean

The dataset's `answerabilityQA_list` / `infoAccessibilityQA_list` are not
"I witnessed the exact statement turn". They are the **cohort that shared the
information before the joining speaker arrived**. The dataset even carries
`joining_speaker` and `missed_info` for every set; `missed_info` reads like
"Before Tristen joined, Emanuel, Kali and Jerry discussed…".

### Measured effect

On the 1,282 inaccessible list QAs:

| Resolution | Correct | Share |
|---|---:|---:|
| Current: model-selected turns → end-state awareness | 1,026 | 80.0% |
| Current + word-boundary name scoring | 1,030 | 80.3% |
| Direct witnesses of model-selected turns + word-boundary scoring | 1,043 | 81.4% |
| **Absence-gap cohort of `joining_speaker` + word-boundary scoring** | **1,250** | **97.5%** |
| Oracle (a gold-equal turn exists) | 1,274 | 99.4% |

The 256 list failures break down as:

| Failure mode | QAs |
|---|---:|
| Turn selection (selected turns' witnesses ≠ gold) | **202** |
| — prediction is a strict subset of gold | 92 |
| — prediction is a strict superset of gold | 104 |
| — mixed | 6 |
| Model returned no parseable turn (`None` / prose) | 31 |
| Gold-equal turn selected, but `query_awareness` added a testimony-aware character | 15 |
| Same as gold, but substring name scoring failed it | 4 |
| No single turn has the gold witness set | 4 |

**Examples**

- `2-1-0` (answerability list). Question: Emanuel's potluck tradition and the
  current best-dish titleholder. Model selects turns `2, 6`; their witnesses are
  Kali + Emanuel. Gold is `Jerry, Kali, Emanuel`. Jerry joins at turn 11 and was
  never shown the potluck turns, but the benchmark counts him as part of the
  pre-Tristen cohort. The model is answering the question the prompt asked; the
  label is answering a different question.
- `5-0-0`. Model selects turn 17 ("We were just sharing our thoughts about the
  future, Shayla"). Its witnesses are Edwin, Lyric, Shayla. Gold is
  `Edwin, Lyric, Ryleigh` — Shayla is excluded because the information event was
  before she joined, and Ryleigh is included because she was in the pre-Shayla
  segment. A turn-level witness query cannot produce that set.
- `4-1-0`. Model selects turn 5 (Alayna's upbringing); witnesses Joaquin +
  Alayna. Gold is `Alayna, Jaden, Joaquin`. Same under-inclusion pattern.
- `169-0-0`. Selected turns' direct witnesses equal gold, but end-state
  `query_awareness` adds Angel (who learned by testimony later) → false
  failure. This is the 15-QA resolution-semantics bucket.

**Important caveat.** The absence-gap cohort is not a perfect label either. On
28 QAs it is a strict superset of gold (e.g. `168-2-1`: Juliana/Destiny were
present during Cesar's absence but did not share the specific time-management
information; gold is just `Billy, Ty`), and 4 QAs are a subset (set `76`, a
presence-map error). That is why the cohort is a *97.5%* explanation, not 100%.

### Control-task consequence

The same mechanism explains the control regression, which is much larger than
the inaccessible-set list loss:

| Accessible list metric | Raw | CanonArc | All-participants cohort |
|---|---:|---:|---:|
| AnswerabilityQ [List] | 91.3 | **50.7** | **96.9** |
| Info-AccessQ [List] | 96.5 | **53.3** | **96.9** |
| Control `ALL*` | 30.3 | **15.4** | **60.5** |

On accessible sets, "everyone in the conversation knows" is 438/458 exact against
gold; resolving to all participants recovers almost all of the lost 40+ pp. This
is the strongest evidence that the control regression is a resolution artifact,
not information suppression.

---

## 3. Pattern B — binary questions are cohort-membership questions

For the 4,450 scored inaccessible binary QAs, gold is almost exactly
**"is the target in the pre-join cohort?"**:

| Test | Agreement |
|---|---:|
| `target ∈ absence-gap cohort` vs gold Yes/No | **4,442 / 4,450 (99.8%)** |
| `target ever present` vs accessible gold Yes/No (1,880 QAs) | 1,865 / 1,880 (99.2%) |

The only 8 mismatches are set `76-0-0/1`, where `Hunter` is spuriously marked
present from turn 1 (he actually joins at turn 10).

Current model behavior is already mostly cohort-like — it answers Yes for 91.9%
of cohort members and No for 92.7% of non-members — but the 8% edge cases are
systematic:

- **257 false negatives**: the target is in the cohort but joined after the
  exact information turn, so CanonArc shows only their own later turns and the
  model correctly says "not in my transcript". `2-1-0` Jerry is the canonical
  example: Jerry is cohort, but his projected transcript starts at turn 11 and
  omits the potluck turns 2-6.
- **86 false positives** (scored QAs): the target is not in the cohort but hears
  a recap/partial mention in their own turns, so the model says Yes. `5-0-0`
  Shayla hears Lyric's recap; `0-0-1` Gianna hears a partial discussion after
  rejoining; `10-0-1` Sophia hears a related mention.

Oracle: forcing binary answers to gold raises `ALL*` from 49.4 to 58.6.
Cohort-membership binary resolution (not gold) gives the same 58.6 with 99.8%
binary accuracy — because the label and the cohort are the same thing.

**Interpretation caveat.** This does not mean the model is bad at binary ToM; it
means the benchmark's binary label is a cohort-membership fact that is derivable
from the presence map, while CanonArc asks a stricter "what did this character
actually witness?" question. The two only disagree on joiners and recap
listeners.

---

## 4. Pattern C — genuine scoring bugs

### 4.1 Substring name matching (4 QAs, 2 sets)

`fantom_canonarc/eval_base.py:227` implements list scoring as
`character.lower() in model_response.lower()`. Set `163-1-0/1`:

- gold: `["Leilani", "Erika"]`
- wrong: `["Aubrey", "Erik", "Denise"]`
- prediction: `"Erika, Leilani"` → scored wrong because `"erik"` is a substring
  of `"erika"`.

A word-boundary match fixes these four rows. It also protects against future
name pairs (`Ana`/`Anabel`, etc.).

### 4.2 End-state awareness vs direct witnesses (15 QAs, 8 sets)

`list_resolution.py:213` asks who is aware at `max_turn+1`, including testimony.
For FANToM's "who was in the information cohort" label, direct witnesses of the
selected turns are the closer quantity. Direct-witness resolution fixes 13 net
list QAs (1,030 → 1,043 with word-boundary scoring), including `36-0-2`,
`67-0-0`, `91-0-2`, `114-1-1`, `169-0-0`, `174-1-0`, `180-0-0`, `198-0-0`.

### 4.3 Open-ended belief scoring is embedding-fragile

`fantom_canonarc/eval_base.py:171` scores a belief answer by cosine similarity
to `correct_answer` vs `wrong_answer` with `all-roberta-large-v1`. On 163
belief-distance failures, **31 are near-ties** (`sim_correct` within 0.02 of
`sim_wrong`); about 20 of those look semantically correct on inspection (same
verdict and target). Example `4-0-0`:

- gold: "Joaquin is unaware about who predominantly raised Alayna…"
- prediction: "Joaquin does not know or is unaware of who predominantly raised
  Alayna…"
- `sim_correct=0.817`, `sim_wrong=0.824` → scored wrong by 0.007.

This is not a huge effect (≈2 pp on belief distance), but it means the metric is
partly measuring paraphrase style. A verdict-aware judge or a near-tie fallback
(LLM judge / exact verdict agreement) would be more stable.

### 4.4 List prompt produces "None" on distributed answers (31 QAs)

The `turn` prompt demands a single turn that independently states the
**complete** answer. When the answer is distributed over several turns, the
model correctly concludes "no turn states all of it" and outputs `None`; the
resolver returns an empty string. Examples: `15-1-0`, `18-1-2`, `19-0-2`,
`34-0-2`, `41-0-1`, `53-0-1`, `68-1-2`, `71-1-0`, `96-0-1`, `113-0-0`,
`115-0-0`.

The prompt says "turn number(s)" but then forbids partial turns, which is
contradictory for FANToM's multi-turn answers. The `span` mode exists but was
not used.

---

## 5. Pattern D — belief prompt issues

163 open-ended belief failures, directionally:

| Gold → prediction | QAs |
|---|---:|
| gold unaware, prediction aware | 63 |
| gold aware, prediction unaware | 31 |
| other content error | 69 |

- **31 gold-aware / prediction-unaware**: in all 30 with a visible gap marker,
  the visible transcript also contains a recap/partial statement whose content
  overlaps the gold answer. The model anchors on the gap marker ("turns 1–11
  occurred while X was absent") and ignores the later recap. `8-0-0` is the
  clearest case: Orlando recaps "Curtis and I were discussing job hunting and
  building network in particular industries" at turn 12; the model still says
  Mia does not know because the initial advice was in the gap. A prompt note
  that a later recap/testimony counts when it conveys the asked-about detail
  should recover a subset of these.
- **63 gold-unaware / prediction-aware**: the mirror image — the target heard a
  partial/related mention and the model treats it as knowledge. The same note
  must therefore also say that a partial mention is not enough; a completeness
  clause is needed to avoid trading one bucket for the other. This needs an
  ablation, not a blind prompt edit.
- **Second-order POV-chain parser misses possessives.** `extract_pov_chain_from_question`
  (`prompts.py:30-80`) recognizes `X's beliefs/thoughts/understanding/...` but
  not `X's views`, `X's opinion`, `X's favorite books`, `X's main points`,
  `X's interpretation`, etc. 39 of 670 second-order belief questions (5.8%) get a 1-name chain
  instead of 2; 12 of those are on inaccessible rows, so the prompt shows only the outer observer's view. It also
  falsely adds an inner name to 2 first-order questions ("Gerald's
  understanding"). Only 12 inaccessible belief rows are affected in this run,
  but it is a latent correctness bug and a cheap fix (gate on `tom_type`).
- **MC failures (32)** are mostly genuine wrong choices, not parser failures;
  no action needed.

---

## 6. Pattern E — presence/ingestion errors

The presence cache has 369 conversations, 0 validation errors, 41
`leave_cue_but_present` warnings, and 127 informational flags. The failures that
actually reach the scores are small but clear:

| Set | Problem | Effect |
|---|---|---|
| `51-0-0/1` | `Mackenzie` and `Makenzie` treated as two people | list superset |
| `166-*` | `Scarlett` and `Scarlet` treated as two people | list/belief superset |
| `210-1-1` | `Everett` and `Everevt` | list superset |
| `76-0-0/1` | `Hunter` marked present turns 1–9; he joins at turn 10 | 4 list + 8 binary label mismatches |

Fixes: canonicalize near-duplicate names (merge variants with edit distance 1
and same first letter), and add a deterministic post-check: if a character is
explicitly greeted as joining at turn T, they must not be present before T.
A broader "no presence before first appearance" rule is **not** safe — silent
listeners are legitimate — but join/welcome cues are.

---

## 7. What the harness could change — prioritized

Numbers below are mechanism ceilings on the existing cache, not rerun scores.
`canonarc/outputs/tmp/audit/simulate_cohort.py` and `simulate_control.py` reproduce them.

### P0 — pure bugs, low risk

1. **Word-boundary list scoring** (`eval_base.py:227`). +4 QAs, +0.3 pp `ALL*`.
2. **Direct-witness list resolution** for the FANToM label (or a flag):
   replace `query_awareness(at_step=max_turn+1)` with the direct witnesses of
   the selected turns. +13 net list QAs; fixes the 15 false positives in 8 sets.
3. **POV-chain order gate**: for `tom_type=first-order`, keep only the outer
   observer; for second-order, broaden the possessive nouns. Fixes 39 second-order
   chains + 2 first-order false positives.
4. **Name canonicalization / join-cue validation** in presence ingestion. Fixes
   sets 51, 166, 210, 76.

### P1 — semantics, needs a version tag and an ablation

5. **Add a `cohort` list/binary mode** (recommended as an optional mode, not a
   silent replacement):
   - add `joining_speaker`/`part_id` to each flattened QA in `eval_base.py:805`;
   - for inaccessible list questions, resolve to the absence-gap cohort of the
     joining speaker (use the model's selected turns only to choose among
     multiple gaps);
   - for inaccessible binary questions, project the information-sharing
     interval for cohort members and suppress/neutralise it for non-members
     (or, in a diagnostic mode, answer by cohort membership);
   - for accessible questions, use the part/all-participant cohort.
   Mechanism ceiling: `ALL*` 49.4 → **75.2**, control `ALL*` 15.4 → **60.5**,
   control lists → **96.9**, control binary → **~100**. This is a very large
   effect; it must be labelled "cohort-resolved" and reported alongside the
   model-answer score, because it turns list/binary into presence-map
   derivation rather than model reasoning.
6. **Fix the list prompt**: allow a set of turns that *together* state the
   answer; explicitly say "if no single turn states all details, return the
   turns that contribute the required parts." This targets the 31 `None` rows
   and the 92 subset failures. The existing `span` mode is a partial version.
7. **Belief recap/completeness note**: add to the belief prompt that a later
   recap counts only if it conveys the specific asked-about detail, and a partial
   mention does not. Run a 10% ablation first; the direction is two-sided
   (31 gold-aware FNs vs 63 gold-unaware FPs).

### P2 — measurement quality

8. **Verdict-aware belief scoring**: use a lightweight verdict check (unaware vs
   aware) plus the embedding score, and send near-ties to an LLM judge. ~20
   near-tie false negatives on this run.
9. **Report both metrics**: "model-answer CanonArc" and "cohort-resolved
   CanonArc". The current `ALL*` conflates ToM with who-knows resolution; a
   reader cannot tell whether 49.4 is a reasoning or a label-convention number.
10. **Version the change**: run under `--canonarc-version v5` so no cache mixes
    old turn-level and new cohort-level resolutions.

---

## 8. Caveats

- **Cohort resolution is not free accuracy.** It uses `joining_speaker` and the
  presence map, both of which are benchmark metadata / an auxiliary extraction.
  It makes list/binary nearly deterministic; it is a faithful wrapper of
  FANToM's annotation convention, not evidence of improved ToM.
- **The cohort is not exactly gold**: 28 list QAs are a strict superset of gold,
  4 are a subset; binary has 8 exceptions. A hybrid that uses the model's
  selected turns to narrow the cohort is likely better than pure cohort.
- **The belief scorer is noisy**: the 20 near-tie estimate is a heuristic
  inspection, not an LLM-judged ground truth. A proper judge would be needed
  before changing the headline metric.
- **Control simulation is generous**: "all participants" matches 438/458
  accessible list gold exactly and scores 96.9% after wrong-name filtering; the
  20 exceptions are mostly late joiners / name variants.
- **Small base for some buckets**: 4 scoring-substring QAs, 15 resolution QAs,
  31 no-turn QAs. Percentages on 642 sets carry ±3–4 pp; per-question counts are
  more reliable.

---

## 9. Reproduce

```bash
# 1. Build the joined per-QA audit table (evaluated scores + prompts + presence + dataset).
python canonarc/outputs/tmp/audit/build_joined.py

# 2. Failure CSV (inaccessible QAs only).
python canonarc/outputs/tmp/audit/make_failure_csv.py

# 3. Cohort/oracle counterfactuals.
python canonarc/outputs/tmp/audit/simulate_cohort.py
python canonarc/outputs/tmp/audit/simulate_control.py

# 4. Recompute belief embedding similarities (needs the cached roberta-large model).
TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 python canonarc/outputs/tmp/audit/score_belief.py
```

Artifacts:

- `canonarc/outputs/tmp/audit/joined.json` — all 12,832 QAs with model prompt/response,
  presence map, cohort fields and scores.
- `canonarc/outputs/tmp/audit/qwen27b_reasonlow_inaccessible_failures.csv` — 799 failed
  inaccessible QAs with category, detail, prompt tail and raw model output.
- `canonarc/outputs/tmp/audit/belief_sims.json` — recomputed belief cosine similarities.
- `canonarc/outputs/tmp/audit/simulate_cohort.py`, `simulate_control.py` — counterfactual
  tables in this report.

The original report and raw cache are untouched.
