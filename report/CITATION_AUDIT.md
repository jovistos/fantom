# Citation audit — `canonarc_fantom_report.qmd`

**Scope.** Every in-text citation in the report was checked against the cited work itself (arXiv/ACL PDF, PNAS, or the official GitHub repository/source), not against the bibliography text. This covers all 20 BibTeX entries plus the six linked open-source projects (Graphiti, Letta, Mem0, Cognee, Memoria, Honcho, Concordia). Numeric claims were checked against the specific table/paragraph named in the report.

**Result.** 6 claims need correction, 8 are imprecise/minor, and the remainder are supported. No fabricated references: all 20 entries resolve to real works.

---

## 1. Material discrepancies (recommend correcting)

### 1.1 RecToM “98.5%–100% on 4th-order Hi-ToM” — wrong range
**Report:** line 162 — “Recursive replay … (achieving 98.5%–100% on 4th-order Hi-ToM)”.
**Source:** RecToM Table 1 ([arXiv:2606.11724](https://arxiv.org/abs/2606.11724), Table 1). 4th-order Hi-ToM accuracy is GPT‑5.4 100.00, Gemini‑3 97.50, Qwen3.5 100.00, Gemma‑4 97.50 → **97.5%–100%**. The figure **98.5%** is Gemini‑3’s **overall** Hi-ToM score, not its 4th-order score.
**Fix:** “97.5%–100% on 4th-order Hi-ToM (98.5%–100% overall)”.

### 1.2 “9B–12B models … surpass both Llama2-70B + TimeToM and GPT-4 + TimeToM” — false at the 9B end
**Report:** line 377 — “CanonArc enables compact 4-bit 9B–12B models (26.6%–53.1% ALL*) to surpass both Llama2-70B + TimeToM and GPT-4 + TimeToM”.
**Source:** TimeToM Table 2 ([ACL 2024 Findings](https://aclanthology.org/2024.findings-acl.685/)): Llama2‑70B‑chat + TimeToM = **6.1% ALL***, GPT‑4 + TimeToM = **41.7% ALL***. Qwen 3.5‑9B = 26.6%, which is **below** 41.7%. Only the 12B configuration (53.1%) and the 27B model surpass GPT‑4 + TimeToM.
**Fix:** “the 12B model surpasses both; the 9B model surpasses Llama2‑70B + TimeToM but still trails GPT‑4 + TimeToM”.

### 1.3 Sclar et al. cited for `O(N^k)` — source says exponential in ToM order
**Report:** line 197 — “Explicitly enumerating multi-character belief graphs across N participants up to order k incurs O(N^k) permutation blowup [@sclar2023minding]”.
**Source:** Sclar et al. 2023 ([ACL 2023](https://aclanthology.org/2023.acl-long.780/)), §3.3 “Notes on Memory Efficiency”: “Memory requirements grow exponentially with **m, the maximum order of theory of mind** considered.” The paper does not give an `O(N^k)` over N participants.
**Fix:** either cite it for “memory grows exponentially with ToM order” or drop the citation from the `N^k` sentence.

### 1.4 ComoRAG described as “graph-organized” — it is memory-organized
**Report:** line 203 — “… and `ComoRAG` [@wang2025comorag] manage tiered or graph-organized long-context recall.”
**Source:** ComoRAG ([arXiv:2508.10419](https://arxiv.org/abs/2508.10419)) is a “cognitive-inspired **memory-organized** RAG” built on a dynamic memory workspace/global memory pool; it is explicitly contrasted with GraphRAG, not built on a graph.
**Fix:** “memory-organized long-context recall (ComoRAG)” or “tiered memory stores (Letta/Mem0/Cognee) and memory-organized reasoning (ComoRAG)”.

### 1.5 AutoToM cost figures are benchmark-specific / selectively bounded
**Report:** lines 167, 177, 413 — “~17–35 LLM calls and ~8.0K tokens/question”.
**Source:** AutoToM ([arXiv:2502.15676](https://arxiv.org/abs/2502.15676)), Table A2 and Table A10. The **8.0K tokens/question** figure is **MMToM-QA only**. API calls per question are ToMi 32.2, BigToM 13.8, MMToM-QA 17.6, MuMA-ToM 35.1, Hi-ToM 36.5, all-benchmark 27.0 → the full range is **~14–36**, not 17–35.
**Fix:** “~14–36 calls/question (≈8K tokens/question on MMToM-QA)”.

### 1.6 Ullman cited for conversational information asymmetry — scope mismatch
**Report:** line 113 — “frontier and open-weight LLMs remain brittle under realistic conversational information asymmetry [@ullman2023large; @kim2023fantom]”.
**Source:** Ullman 2023 ([arXiv:2302.08399](https://arxiv.org/abs/2302.08399)) shows brittleness under **trivial alterations to false-belief tasks**, not under multi-party conversational information asymmetry. Kim et al. 2023 (FANToM) supports the conversational claim.
**Fix:** attribute the conversational-asymmetry claim to FANToM; keep Ullman for “brittle under small task perturbations”.

---

## 2. Minor precision / metadata issues

| # | Location | Issue | Correction |
|---|---|---|---|
| 2.1 | line 336 | “Human baseline on **5-type ALL** (87.5%)” | FANToM’s `ALL` nominally has 5 types, but humans were asked only Belief [Choice], Answerability [List], InfoAccess [List]; the paper explicitly omits both Y/N probes (Table 9 leaves those cells blank). The 87.5 figure therefore cannot be a 5-type conjunction and is effectively over the three human-administered families. Call it “human `ALL` (87.5%)”. |
| 2.2 | lines 122, 145 | EnigmaToM grouped under “prompt slicing” / “LLM Text Slicing” | EnigmaToM is a neuro-symbolic NKB + spatial-mask method, not text prompt slicing. The detailed description at line 148 is accurate. |
| 2.3 | `references.bib` | RecToM venue is “EMNLP 2026” (main) | It is **Findings of EMNLP 2026** ([2026.findings-emnlp.276](https://aclanthology.org/2026.findings-emnlp.276/)). |
| 2.4 | `references.bib` | PDDL-Mind second author “Zhu, Bill Wang”; key `wang2026pddlmind` | Actual author is **Wang Bill Zhu** (family name Wang). First author is Qiutong Tony Yi, so the key is also misleading. |
| 2.5 | line 203 | Graphiti backends “(Neo4j, FalkorDB, Kuzu)” | Current Graphiti README lists Neo4j, FalkorDB, Amazon Neptune, Relate; Kuzu is not listed (the Zep paper mentions Neo4j). |
| 2.6 | line 208 | Concordia “transient flat lists in Python RAM” | Concordia’s `AssociativeMemoryBank` is an in-memory pandas DataFrame of text + embedding with no persistence. “In-memory, non-persistent” is accurate; “flat lists” is imprecise. |
| 2.7 | lines 135, 465 | FANToM short context “~15–30 turns” | Dataset short contexts are 12–52 turns (median 20, mean 23.2); the paper reports mean 13.8. “~15–30” is a typical range, not the full range. |
| 2.8 | lines 323–324 vs 349 | Fidelity bullets compare CanonArc **v4** (50.0% / 23.4%) while the headline table is **v11** (54.7% / 26.6%) | The section says v4, but the bullets omit it. Add “v4” to avoid the apparent contradiction. Not a reference error. |

---

## 3. Verified correct (selected)

### FANToM (Kim et al., 2023)
- Human baseline: **87.5 ALL, 93.8 Belief [MC], 90.6 Ans [List], 90.6 Info [List]**; **11** student volunteers; **32** sets; Table 9 & App. B. ✔
- `ALL` excludes Belief [Dist.]; `ALL*` requires all six ToM question types; human testees were not asked the binary Y/N probes. ✔
- Dataset: **870 sets** (642 inaccessible / 228 accessible), **12,832** harness QAs, **369** unique short contexts (reproduced from `data/fantom/fantom_v1.json`). ✔
- Set `38-0-0`: Mila joins at Turn 10, 11-question bundle, gold witnesses Jessica/Lincoln. ✔
- Set `2-1-0`: Jerry joins at Turn 11 after the Turn 2–6 potluck facts; gold list includes Jerry. ✔
- Grading uses `all-roberta-large-v1` cosine distance against correct/wrong answers (matches `eval_fantom.py`). ✔

### TimeToM (Hou et al., 2024)
- Per-character TBSC, `t1..tN` timeline labels, optional belief-compression pass, `T_A ∩ T_B` belief solver, and list prompts concatenating all characters’ TBSCs — all match the paper and Appendix B prompts. ✔
- Table 2: Llama2-70B-chat **3.5 → 6.1**; GPT-4 **10.4 → 41.7**. ✔
- Table 3: GPT-4 tool **96.0** vs final feedback **95.0**; GPT-3.5 final **72.0** > tool **69.0**. ✔

### EnigmaToM (Xu et al., 2025)
- O(m) character-centric spatial scene graphs, Llama-3.1-8B fine-tuned on OpenPI2.0, query-conditioned entity/attribute extraction, and masking `G_Eaug ⊗ ∏ G_cj` — all match. ✔

### PDDL-Mind (Yi et al., 2026)
- 7 actions (`move, open, close, grab, drop, ask, tell`), predicates `at/seen/heard`, symbolic precondition checking, **three** LLM calls, full verified trace passed to CoT. ✔

### S³AP / Social World Models (Zhou et al., 2026)
- Dec-POMDP formulation, JSON state/observations/actions, `<mental_state>` tag, *Foresee and Act* one-step lookahead, SOTOPIA-hard gains, and explicit absence of a memory field — all match. ✔

### RecToM (Lei et al., 2026)
- Persistent `π_t` / transient `τ_t` events, recursive perspective construction along the character chain, KD45 analysis, **8.7K–10.2K** tokens per FANToM belief question — all match. (Only the 4th-order range is wrong; see 1.1.) ✔

### HopTrace (You et al., 2026)
- October 2026, order inflation across benchmarks, HopToM, perspective records `V_t[π_t; Δ_t](m_t)` distinguishing joint / one-sided / presumed observation, deterministic solver, **20–39×** fewer tokens — all match. ✔

### DEL-ToM (Wu et al., 2025)
- DEL simulator-trained verifier (Process Belief Model) scoring candidate belief traces at inference time. ✔

### AutoToM (Zhang et al., 2025)
- Automated Bayesian inverse planning, iterative model refinement, I-POMDP basis. (Only the cost figures are overgeneralized; see 1.5.) ✔

### BELIEFMEM (Meng et al., 2026)
- AGM expansion/revision/contraction, non-destructive predecessor chains, single-assistant evolving knowledge. ✔

### Zep / Graphiti (Rasmussen et al., 2025)
- Bi-temporal model with `t_valid`/`t_invalid` edge invalidation. ✔

### Memoria, Honcho, Concordia
- **Memoria**: “Git for AI Agent Memory”, CoW snapshots, zero-copy branching, time-travel rollback, MatrixOne backend. ✔
- **Honcho**: `observe_me` / `observe_others`, `(observer, observed)` collections, Deriver/Dreamer workers, Peer Cards, Dialectic loop, Postgres/pgvector. ✔ (Minor: README names the pair `(observer, observed)`, not `(observer_peer, observed_peer)`.)
- **Concordia**: Game Master, partially observing agents, in-memory (non-persistent) memory. ✔ (Wording caveat in 2.6.)

---

## 4. Bottom line

- **All citations are real and resolve to the claimed works.**
- **Six claims should be corrected**: RecToM 4th-order range, the 9B-vs-GPT-4+TimeToM comparison, the Sclar `O(N^k)` citation, the ComoRAG “graph-organized” description, the AutoToM cost generalization, and the Ullman scope.
- **Eight minor issues** are wording/metadata/version-clarity, not substance.
- The FANToM human baseline, ALL*/ALL semantics, TimeToM Table 2/3 numbers, EnigmaToM/PDDL-Mind/S³AP/HopTrace mechanism descriptions, and the open-source ecosystem characterizations are otherwise accurate.
