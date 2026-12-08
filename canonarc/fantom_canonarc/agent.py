"""The CanonArc-backed FANToM evaluator agent.

Subclasses the harness-patched upstream evaluator (``eval_base.py``) and
replaces only the inference path: conversations are ingested into CanonArc,
every prompt is POV-projected, and list answers are resolved through epistemic
awareness.  Scoring and report generation stay identical to the raw baseline.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed
from concurrent.futures import wait as futures_wait
from datetime import UTC, datetime
from typing import Any

from tqdm import tqdm

from fantom_canonarc.compat import (
    _summarize_metric,
    build_inference_audit_record,
    make_qa_cache_key,
    record_cache_key,
    write_progress_snapshot,
)
from fantom_canonarc.config import DEFAULT_PRESENCE_CACHE_DIR
from fantom_canonarc.dialogue import (
    _parse_turns_and_speakers,
    context_sha256,
)
from fantom_canonarc.embeddings import build_canonarc_embedder, canonarc_embedder_suffix
from fantom_canonarc.eval_base import FantomEvalAgent
from fantom_canonarc.ingestion import (
    IngestedConversation,
    _extract_full_ingestion_for_conversation,
    _merge_usage_dicts,
    build_ingested_conversation,
    ingest_conversation_into_canonarc,
)
from fantom_canonarc.list_resolution import (
    COHORT_LIST_MODES,
    resolve_list_response_via_canonarc,
)
from fantom_canonarc.presence import (
    PresenceSegmentCache,
    validate_presence_segments,
)
from fantom_canonarc.prompts import (
    build_canonarc_prompt,
    extract_pov_chain_from_question,
    extract_target_character_from_binary_question,
)
from fantom_canonarc.sampling import (
    DEFAULT_SAMPLE_SEED,
    format_sample_slice_suffix,
)


def sort_inference_indices(
    qas: list[dict[str, Any]],
    prompts: list[str],
) -> list[int]:
    """Return original QA indices grouped by (conversation, prompt prefix) for KV-cache reuse.

    Keeps conversations in their first-seen order and sorts QAs within each
    conversation by prompt text (with original index as tie-breaker), placing
    QAs that share the same instruction header and POV transcript slice
    adjacent in the dispatch queue without modifying any prompt text.
    """
    conv_order: dict[str, int] = {}
    for qa in qas:
        ctx = qa["context"]
        if ctx not in conv_order:
            conv_order[ctx] = len(conv_order)

    return sorted(
        range(len(prompts)),
        key=lambda idx: (conv_order[qas[idx]["context"]], prompts[idx], idx),
    )


class CanonArcFantomEvalAgent(FantomEvalAgent):
    """FantomEvalAgent augmented with CanonArc epistemic ingestion and POV projection."""

    def __init__(self, args):
        super().__init__(args)
        max_sets = getattr(self.args, "max_sets", None)
        sample_fraction = getattr(self.args, "sample_fraction", None)
        sample_seed = getattr(self.args, "sample_seed", DEFAULT_SAMPLE_SEED)
        if sample_seed is None:
            sample_seed = DEFAULT_SAMPLE_SEED
        model_name_suffix = self.args.model.split("/")[-1]
        slice_suffix = format_sample_slice_suffix(max_sets, sample_fraction, sample_seed)
        raw_ver = getattr(self.args, "canonarc_version", None)
        ver_clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_ver).strip()).strip("._-") if raw_ver else ""
        ver_suffix = f"_{ver_clean}" if ver_clean else ""
        # Prompt-variant switches. Non-default variants get a filename suffix so a
        # resumed savepoint can never silently mix responses from different prompts.
        self.canonarc_binary_mode = getattr(self.args, "canonarc_binary_mode", "strict")
        self.canonarc_binary_context = getattr(self.args, "canonarc_binary_context", "marked")
        self.canonarc_binary_reference = getattr(self.args, "canonarc_binary_reference", "with")
        self.canonarc_list_mode = getattr(self.args, "canonarc_list_mode", "turn")
        variant_parts: list[str] = []
        if self.canonarc_binary_mode != "strict":
            variant_parts.append(f"bin-{self.canonarc_binary_mode}")
        if self.canonarc_binary_context != "marked":
            variant_parts.append(f"ctx-{self.canonarc_binary_context}")
        if self.canonarc_binary_reference != "with":
            variant_parts.append(f"ref-{self.canonarc_binary_reference}")
        if self.canonarc_list_mode != "turn":
            variant_parts.append(f"list-{self.canonarc_list_mode}")
        self.variant_suffix = f"_{'_'.join(variant_parts)}" if variant_parts else ""
        run_tag = getattr(self.args, "run_tag", None) or ""
        tag_suffix = f"_{run_tag}" if run_tag else ""
        # `--input-label` overrides the filename label only; prompt context still
        # follows conversation_input_type (e.g. full + label long-context).
        input_label = getattr(self.args, "input_label", None) or self.args.conversation_input_type
        self.canonarc_embedder = build_canonarc_embedder(getattr(self.args, "canonarc_embedder", None))
        arc_emb_suffix = canonarc_embedder_suffix(getattr(self.args, "canonarc_embedder", None))
        self.canonarc_top_k = getattr(self.args, "canonarc_top_k_episodes", None)
        top_k_suffix = f"_topk{int(self.canonarc_top_k)}" if self.canonarc_top_k else ""
        self.output_filename_suffix = (
            f"_{input_label}_input_{model_name_suffix}"
            f"_canonarc{ver_suffix}{self.variant_suffix}{tag_suffix}{slice_suffix}{arc_emb_suffix}{top_k_suffix}_cot-{self.args.use_cot}.json"
        )
        self.cache_filename_suffix = (
            f"_{input_label}_input_{model_name_suffix}"
            f"_canonarc{ver_suffix}{self.variant_suffix}{tag_suffix}{arc_emb_suffix}{top_k_suffix}_cot-{self.args.use_cot}.json"
        )
        self._ingested_cache: dict[str, IngestedConversation] = {}
        cache_dir = getattr(self.args, "presence_cache_dir", DEFAULT_PRESENCE_CACHE_DIR)
        self._presence_cache: PresenceSegmentCache | None = (
            None if getattr(self.args, "no_presence_cache", False) else PresenceSegmentCache(cache_dir=cache_dir)
        )

    def _resolve_ingest_workers(self) -> int:
        explicit = getattr(self.args, "ingest_workers", None)
        if explicit is not None:
            return max(1, int(explicit))
        executor = getattr(self.model, "executor", None)
        exec_workers = getattr(executor, "_max_workers", None)
        if exec_workers:
            return max(1, int(exec_workers))
        return max(1, int(getattr(self.args, "batch_size", 8)))

    def _get_or_ingest(self, context: str) -> IngestedConversation:
        key = context_sha256(context)
        if key not in self._ingested_cache:
            self._ingested_cache[key] = ingest_conversation_into_canonarc(
                self.model,
                context,
                model_name=self.args.model,
                presence_cache=self._presence_cache,
                embedder=self.canonarc_embedder,
            )
        return self._ingested_cache[key]

    def _ingest_unique_conversations(
        self, unique_contexts: list[str]
    ) -> tuple[int, int, list[dict[str, Any]], list[dict[str, Any]]]:
        """Ingest unique conversations using disk cache + concurrent presence & recap extraction.

        Presence extraction + join/re-entry recap/overhearing linking (LLM I/O) run
        concurrently across ThreadPoolExecutor workers, while final in-memory
        CanonArc ``World`` (in-memory SQLite) construction runs on the main thread.
        Returns (cache_hits, cache_misses, ingestion_usage_records, presence_validation_records).
        """
        model_name = self.args.model
        uncached: list[
            tuple[
                str,
                list[tuple[int, str, str]],
                list[str],
                tuple[list[str], dict[int, list[str]], dict[str, Any]] | None,
            ]
        ] = []
        cache_hits = 0
        ingest_records: list[dict[str, Any]] = []
        validation_records: list[dict[str, Any]] = []

        for ctx_str in unique_contexts:
            ctx_hash = context_sha256(ctx_str)
            if ctx_hash in self._ingested_cache:
                cache_hits += 1
                continue
            turns, speakers = _parse_turns_and_speakers(ctx_str)
            cached = (
                self._presence_cache.get_full(model_name, ctx_hash, turns=turns)
                if self._presence_cache is not None
                else None
            )
            if cached is not None and cached[3] is not None:
                characters, turn_present, meta, recap_updates, recap_usage = cached
                self._ingested_cache[ctx_hash] = build_ingested_conversation(
                    turns, characters, turn_present, recap_updates=recap_updates, embedder=self.canonarc_embedder
                )
                combined_meta = _merge_usage_dicts(meta, recap_usage)
                if combined_meta:
                    ingest_records.append(combined_meta)
                validation_records.append(
                    {
                        "context_sha256": ctx_hash,
                        **validate_presence_segments(turns, characters, turn_present),
                    }
                )
                cache_hits += 1
            else:
                cached_presence = (cached[0], cached[1], cached[2]) if cached is not None else None
                uncached.append((ctx_hash, turns, speakers, cached_presence))

        cache_misses = len(uncached)
        if not uncached:
            return cache_hits, cache_misses, ingest_records, validation_records

        workers = min(self._resolve_ingest_workers(), len(uncached))
        ingest_start = time.perf_counter()
        newly_done = 0
        total_convs = len(unique_contexts)
        write_progress_snapshot(
            self.progress_file,
            {
                "mode": "canonarc",
                "phase": "ingestion",
                "model": self.args.model,
                "completed": cache_hits,
                "total": total_convs,
                "remaining": cache_misses,
                "pct": round(100.0 * cache_hits / max(1, total_convs), 2),
                "elapsed_s": 0.0,
                "rate_qps": 0.0,
                "eta_s": None,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )

        with tqdm(
            total=total_convs,
            initial=cache_hits,
            desc="CanonArc Ingestion",
        ) as pbar:
            if workers <= 1:
                for ctx_hash, turns, speakers, cached_presence in uncached:
                    (
                        characters,
                        turn_present,
                        used_fallback,
                        usage_meta,
                        recap_updates,
                        recap_usage,
                    ) = _extract_full_ingestion_for_conversation(
                        self.model, turns, speakers, cached_presence=cached_presence
                    )
                    validation = validate_presence_segments(turns, characters, turn_present)
                    if self._presence_cache is not None and not used_fallback:
                        self._presence_cache.set(
                            model_name,
                            ctx_hash,
                            characters,
                            turn_present,
                            usage=usage_meta,
                            recap_updates=recap_updates,
                            recap_usage=recap_usage,
                            validation=validation,
                        )
                    validation_records.append({"context_sha256": ctx_hash, **validation})
                    self._ingested_cache[ctx_hash] = build_ingested_conversation(
                        turns, characters, turn_present, recap_updates=recap_updates, embedder=self.canonarc_embedder
                    )
                    ingest_records.append(_merge_usage_dicts(usage_meta, recap_usage))
                    newly_done += 1
                    pbar.update(1)
                    elapsed = time.perf_counter() - ingest_start
                    rate = newly_done / elapsed if elapsed > 0 else 0.0
                    rem = cache_misses - newly_done
                    write_progress_snapshot(
                        self.progress_file,
                        {
                            "mode": "canonarc",
                            "phase": "ingestion",
                            "model": self.args.model,
                            "completed": cache_hits + newly_done,
                            "total": total_convs,
                            "remaining": rem,
                            "pct": round(100.0 * (cache_hits + newly_done) / max(1, total_convs), 2),
                            "elapsed_s": round(elapsed, 1),
                            "rate_qps": round(rate, 3),
                            "eta_s": round(rem / rate, 1) if rate > 0 else None,
                            "updated_at": datetime.now(UTC).isoformat(),
                        },
                    )
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    future_to_item = {
                        pool.submit(
                            _extract_full_ingestion_for_conversation,
                            self.model,
                            turns,
                            speakers,
                            cached_presence=cached_presence,
                        ): (ctx_hash, turns)
                        for ctx_hash, turns, speakers, cached_presence in uncached
                    }
                    for future in as_completed(future_to_item):
                        ctx_hash, turns = future_to_item[future]
                        (
                            characters,
                            turn_present,
                            used_fallback,
                            usage_meta,
                            recap_updates,
                            recap_usage,
                        ) = future.result()
                        validation = validate_presence_segments(turns, characters, turn_present)
                        if self._presence_cache is not None and not used_fallback:
                            self._presence_cache.set(
                                model_name,
                                ctx_hash,
                                characters,
                                turn_present,
                                usage=usage_meta,
                                recap_updates=recap_updates,
                                recap_usage=recap_usage,
                                validation=validation,
                            )
                        validation_records.append({"context_sha256": ctx_hash, **validation})
                        self._ingested_cache[ctx_hash] = build_ingested_conversation(
                            turns, characters, turn_present, recap_updates=recap_updates, embedder=self.canonarc_embedder
                        )
                        ingest_records.append(_merge_usage_dicts(usage_meta, recap_usage))
                        newly_done += 1
                        pbar.update(1)
                        elapsed = time.perf_counter() - ingest_start
                        rate = newly_done / elapsed if elapsed > 0 else 0.0
                        rem = cache_misses - newly_done
                        write_progress_snapshot(
                            self.progress_file,
                            {
                                "mode": "canonarc",
                                "phase": "ingestion",
                                "model": self.args.model,
                                "completed": cache_hits + newly_done,
                                "total": total_convs,
                                "remaining": rem,
                                "pct": round(100.0 * (cache_hits + newly_done) / max(1, total_convs), 2),
                                "elapsed_s": round(elapsed, 1),
                                "rate_qps": round(rate, 3),
                                "eta_s": round(rem / rate, 1) if rate > 0 else None,
                                "updated_at": datetime.now(UTC).isoformat(),
                            },
                        )

        return cache_hits, cache_misses, ingest_records, validation_records

    def _load_completed_savepoint(self) -> tuple[dict[str, dict[str, Any]], str]:
        responses_filename = "model_responses" + self.cache_filename_suffix + "l"  # jsonl
        response_filename_path = os.path.join(self.output_dir, responses_filename)
        completed_by_key: dict[str, dict[str, Any]] = {}
        if os.path.exists(response_filename_path):
            print(f"File {response_filename_path} exists. Reading cached responses from file...")
            with open(response_filename_path, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = record_cache_key(rec)
                        if key is not None:
                            completed_by_key[key] = rec
                    except (json.JSONDecodeError, KeyError, ValueError):
                        print(f"[CanonArc Cache] Skipping malformed line {line_no} in {response_filename_path}")
        return completed_by_key, response_filename_path

    def get_responses_from_file(self, response_filename):
        setup = response_filename.removeprefix("model_responses").removesuffix(".jsonl")
        valid_setups = {
            self.output_filename_suffix.removesuffix(".json"),
            self.cache_filename_suffix.removesuffix(".json"),
        }
        assert setup in valid_setups, "The response file name does not match the output or cache file name"
        response_file = os.path.join(self.output_dir, response_filename)
        completed_by_key: dict[str, dict[str, Any]] = {}
        completed_by_index: dict[int, dict[str, Any]] = {}
        with open(response_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = record_cache_key(rec)
                if key is not None:
                    completed_by_key[key] = rec
                if "index" in rec:
                    completed_by_index[int(rec["index"])] = rec

        # When reading from a unified cache for a subsampled run, match by stable qa_key
        # if all projected prompts are available; otherwise fall back to index order.
        if len(completed_by_index) == len(self.flattened_fantom) and all(
            i in completed_by_index for i in range(len(self.flattened_fantom))
        ):
            self._completed_records = [completed_by_index[i] for i in range(len(self.flattened_fantom))]
        else:
            matched: list[dict[str, Any]] = []
            for qa in self.flattened_fantom:
                ingested = self._get_or_ingest(qa["context"])
                prompt = build_canonarc_prompt(
                    ingested,
                    qa,
                    self.prompt_header,
                    binary_mode=self.canonarc_binary_mode,
                    binary_context=self.canonarc_binary_context,
                    binary_reference=self.canonarc_binary_reference,
                    list_mode=self.canonarc_list_mode,
                    top_k_episodes=self.canonarc_top_k,
                )
                k = make_qa_cache_key(str(qa.get("set_id", "")), str(qa.get("question_type", "")), prompt)
                matched.append(completed_by_key[k])
            self._completed_records = matched
        return [rec["response"] for rec in self._completed_records]

    def run_batch_inference(self):
        os.makedirs(self.output_dir, exist_ok=True)
        # 1. Ingest all unique conversations into CanonArc first
        unique_contexts: list[str] = []
        seen_hashes: set[str] = set()
        for qa in self.flattened_fantom:
            ctx_str = qa["context"]
            h = hashlib.sha256(ctx_str.encode("utf-8")).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                unique_contexts.append(ctx_str)

        print(
            f"[CanonArc] Ingesting {len(unique_contexts)} unique conversations "
            f"(workers={self._resolve_ingest_workers()}, "
            f"cache={'off' if self._presence_cache is None else self._presence_cache.cache_dir})..."
        )
        cache_hits, cache_misses, ingest_records, validation_records = self._ingest_unique_conversations(
            unique_contexts
        )
        ingest_usage = {
            "llm_calls": sum(int(r.get("llm_calls", 1) or 1) for r in ingest_records),
            "prompt_tokens": sum(int(r.get("prompt_tokens", 0) or 0) for r in ingest_records),
            "completion_tokens": sum(int(r.get("completion_tokens", 0) or 0) for r in ingest_records),
            "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0) or 0) for r in ingest_records),
            "total_tokens": sum(int(r.get("total_tokens", 0) or 0) for r in ingest_records),
        }
        presence_validation = {
            "conversations": len(validation_records),
            "conversations_with_flags": sum(1 for r in validation_records if r.get("flags")),
            "errors": sum(int(r.get("counts", {}).get("error", 0)) for r in validation_records),
            "warnings": sum(int(r.get("counts", {}).get("warning", 0)) for r in validation_records),
            "info": sum(int(r.get("counts", {}).get("info", 0)) for r in validation_records),
            "by_kind": dict(
                Counter(
                    flag.get("kind", "unknown") for r in validation_records for flag in r.get("flags", [])
                ).most_common()
            ),
        }
        self.extra_usage_metadata = {
            "unique_conversations": len(unique_contexts),
            "ingestion_cache_hits": cache_hits,
            "ingestion_cache_misses": cache_misses,
            "ingestion_usage": ingest_usage,
            "presence_validation": presence_validation,
        }
        print(
            f"[CanonArc] Presence validation: {presence_validation['conversations']} conversations, "
            f"{presence_validation['conversations_with_flags']} with flags "
            f"({presence_validation['errors']} errors, {presence_validation['warnings']} warnings, "
            f"{presence_validation['info']} info)."
        )
        printed_flags = 0
        for rec in validation_records:
            for flag in rec.get("flags", []):
                if flag.get("severity") not in ("error", "warning"):
                    continue
                if printed_flags >= 25:
                    print("  [presence] ... (further flags suppressed; see presence cache JSON)")
                    break
                print(
                    f"  [presence:{flag['severity']}] {rec['context_sha256'][:8]} "
                    f"turn {flag.get('turn')}: {flag.get('detail')}"
                )
                printed_flags += 1
            if printed_flags >= 25:
                break
        if ingest_records:
            self.extra_token_stats = {
                "ingestion": {
                    "conversations": len(ingest_records),
                    "llm_calls": ingest_usage["llm_calls"],
                    "truncated_length_count": sum(1 for r in ingest_records if r.get("finish_reason") == "length"),
                    "prompt_tokens": _summarize_metric([int(r.get("prompt_tokens", 0) or 0) for r in ingest_records]),
                    "completion_tokens": _summarize_metric(
                        [int(r.get("completion_tokens", 0) or 0) for r in ingest_records]
                    ),
                    "reasoning_tokens": _summarize_metric(
                        [int(r.get("reasoning_tokens", 0) or 0) for r in ingest_records]
                    ),
                    "total_tokens": _summarize_metric([int(r.get("total_tokens", 0) or 0) for r in ingest_records]),
                }
            }
        print(
            f"[CanonArc] Ingestion complete (cache hits={cache_hits}, misses={cache_misses}). "
            f"Tokens used for ingestion: {ingest_usage.get('total_tokens', 0):,} "
            f"(prompt={ingest_usage.get('prompt_tokens', 0):,}, "
            f"completion={ingest_usage.get('completion_tokens', 0):,})"
        )

        # 2. Build CanonArc-projected prompts for every QA (prompt-variant flags applied)
        projected_inputs = [
            build_canonarc_prompt(
                self._get_or_ingest(qa["context"]),
                qa,
                self.prompt_header,
                binary_mode=self.canonarc_binary_mode,
                binary_context=self.canonarc_binary_context,
                binary_reference=self.canonarc_binary_reference,
                list_mode=self.canonarc_list_mode,
                top_k_episodes=self.canonarc_top_k,
            )
            for qa in self.flattened_fantom
        ]

        # 3. Sort inference queue by (conversation, prompt prefix) for KV-cache reuse,
        #    while saving/resuming by stable qa_key so 0.1 -> 0.2 -> 1.0 reuse every
        #    completed inference without re-running it.
        ordered_indices = sort_inference_indices(self.flattened_fantom, projected_inputs)
        completed_by_key, response_filename_path = self._load_completed_savepoint()
        total = len(projected_inputs)
        qa_keys = [
            make_qa_cache_key(str(qa.get("set_id", "")), str(qa.get("question_type", "")), prompt)
            for qa, prompt in zip(self.flattened_fantom, projected_inputs)
        ]
        pending_indices = [idx for idx in ordered_indices if qa_keys[idx] not in completed_by_key]
        cached_count = total - len(pending_indices)
        workers = max(1, int(getattr(self.args, "max_workers", None) or self.args.batch_size or 1))
        qa_start = time.perf_counter()
        newly_done = 0

        print(
            f"[CanonArc] Generating {len(pending_indices)} responses ({cached_count}/{total} cached, workers={workers})..."
        )
        write_progress_snapshot(
            self.progress_file,
            {
                "mode": "canonarc",
                "phase": "qa",
                "model": self.args.model,
                "completed": cached_count,
                "total": total,
                "remaining": len(pending_indices),
                "pct": round(100.0 * cached_count / max(1, total), 2),
                "elapsed_s": 0.0,
                "rate_qps": 0.0,
                "eta_s": None,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )

        canonarc_mode_meta = {
            "version": getattr(self.args, "canonarc_version", None),
            "binary_mode": self.canonarc_binary_mode,
            "binary_context": self.canonarc_binary_context,
            "binary_reference": self.canonarc_binary_reference,
            "list_mode": self.canonarc_list_mode,
        }

        def _run_one(idx: int):
            prompt_text = projected_inputs[idx]
            if hasattr(self.model, "interact_detailed"):
                detail = self.model.interact_detailed(prompt_text)
            else:
                detail = {"content": self.model.interact(prompt_text)}
            return idx, prompt_text, detail

        if pending_indices:
            with (
                open(response_filename_path, "a", encoding="utf-8") as f,
                tqdm(total=total, initial=cached_count, desc="CanonArc QA") as pbar,
                ThreadPoolExecutor(max_workers=workers) as pool,
            ):
                pending_iter = iter(pending_indices)
                in_flight = set()
                for _ in range(min(workers, len(pending_indices))):
                    nxt = next(pending_iter, None)
                    if nxt is not None:
                        in_flight.add(pool.submit(_run_one, nxt))

                while in_flight:
                    done_set, in_flight = futures_wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done_set:
                        idx, prompt_text, detail = fut.result()
                        qa = self.flattened_fantom[idx]
                        ingested = self._get_or_ingest(qa["context"])
                        raw_content = detail.get("content", "")
                        parsed = self.parse_response(raw_content)
                        qtype = str(qa.get("question_type", ""))
                        pov_chain: list[str] | None = None
                        if qtype.startswith("tom:belief:"):
                            pov_chain = extract_pov_chain_from_question(
                                str(qa.get("question", "")),
                                ingested.characters,
                                tom_type=qa.get("tom_type"),
                            )
                        elif qtype.endswith(":binary"):
                            target = extract_target_character_from_binary_question(
                                str(qa.get("question", "")), ingested.characters
                            )
                            pov_chain = [target] if target else []

                        canonarc_extra: dict[str, Any] = {
                            "canonarc_mode": canonarc_mode_meta,
                            "canonarc_characters": ingested.characters,
                            "canonarc_turn_count": len(ingested.turns),
                            "canonarc_pov_chain": pov_chain,
                        }
                        final_response = parsed
                        if qtype.endswith(":list"):
                            canonarc_extra["raw_turn_response"] = parsed
                            if self.canonarc_list_mode in COHORT_LIST_MODES:
                                model_answer_resolved = resolve_list_response_via_canonarc(
                                    ingested,
                                    parsed,
                                    qa=qa,
                                    list_mode="turn",
                                )
                                cohort_resolved = resolve_list_response_via_canonarc(
                                    ingested,
                                    parsed,
                                    qa=qa,
                                    list_mode=self.canonarc_list_mode,
                                )
                                canonarc_extra["model_answer_resolved_response"] = model_answer_resolved
                                canonarc_extra["cohort_resolved_response"] = cohort_resolved
                                canonarc_extra["cohort_list_mode"] = self.canonarc_list_mode
                                # Keep primary response stream as model-answer CanonArc.
                                final_response = model_answer_resolved
                            else:
                                resolved = resolve_list_response_via_canonarc(
                                    ingested,
                                    parsed,
                                    qa=qa,
                                    list_mode=self.canonarc_list_mode,
                                )
                                final_response = resolved

                        record = build_inference_audit_record(
                            idx=idx,
                            qa=qa,
                            base_prompt=prompt_text,
                            sent_prompt=prompt_text,
                            parsed_response=final_response,
                            detail=detail,
                            model_name=self.args.model,
                            mode="canonarc",
                            extra=canonarc_extra,
                        )
                        completed_by_key[qa_keys[idx]] = record
                        json.dump(record, f)
                        f.write("\n")
                        newly_done += 1
                        pbar.update(1)

                        nxt = next(pending_iter, None)
                        if nxt is not None:
                            in_flight.add(pool.submit(_run_one, nxt))

                    f.flush()
                    elapsed = time.perf_counter() - qa_start
                    rate = newly_done / elapsed if elapsed > 0 else 0.0
                    done_now = cached_count + newly_done
                    remaining = total - done_now
                    eta = remaining / rate if rate > 0 else None
                    write_progress_snapshot(
                        self.progress_file,
                        {
                            "mode": "canonarc",
                            "phase": "qa",
                            "model": self.args.model,
                            "completed": done_now,
                            "total": total,
                            "remaining": remaining,
                            "pct": round(100.0 * done_now / max(1, total), 2),
                            "elapsed_s": round(elapsed, 1),
                            "rate_qps": round(rate, 3),
                            "eta_s": round(eta, 1) if eta is not None else None,
                            "updated_at": datetime.now(UTC).isoformat(),
                        },
                    )

        self._completed_records = [completed_by_key[qa_keys[i]] for i in range(total)]
        model_responses = [rec["response"] for rec in self._completed_records]

        qa_total_tokens = sum(int(r.get("total_tokens", 0) or 0) for r in self._completed_records)
        grand_total = qa_total_tokens + ingest_usage.get("total_tokens", 0)
        print(
            f"[CanonArc] Total tokens (ingestion + QA, including cached): {grand_total:,} "
            f"(ingestion={ingest_usage.get('total_tokens', 0):,}, qa={qa_total_tokens:,})"
        )
        return model_responses

    def _build_cohort_evaluated_outputs(
        self,
        evaluated_outputs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Re-evaluate only ``:list`` rows using the active diagnostic cohort mode.

        Reuses all non-list evaluations (including belief embeddings) so dual
        reporting incurs no extra LLM or embedding-model work.
        """
        records = getattr(self, "_completed_records", None) or []
        cohort_outputs: list[dict[str, Any]] = []
        for idx, qa in enumerate(evaluated_outputs):
            row = dict(qa)
            if str(qa.get("question_type", "")).endswith(":list"):
                rec = records[idx] if idx < len(records) else {}
                cohort_pred = rec.get("cohort_resolved_response")
                if cohort_pred is None:
                    raw_turns = rec.get("raw_turn_response", "")
                    ingested = self._get_or_ingest(qa["context"])
                    cohort_pred = resolve_list_response_via_canonarc(
                        ingested,
                        raw_turns,
                        qa=qa,
                        list_mode=self.canonarc_list_mode,
                    )
                res, exc, inc = self.evaluate_list_q(qa, cohort_pred)
                row["prediction"] = cohort_pred
                row["result"] = res
                row["excluded_aware_character"] = exc
                row["included_unaware_character"] = inc
                # Annotate primary evaluated row so evaluated_responses_*.json keeps both.
                qa["cohort_list_mode"] = self.canonarc_list_mode
                qa["cohort_prediction"] = cohort_pred
                qa["cohort_result"] = res
            cohort_outputs.append(row)
        return cohort_outputs

    def _score_reports_quiet(self, qa_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        import pandas as pd

        df = pd.DataFrame(qa_results)
        if self.args.conversation_input_type == "short":
            df.drop(
                df[(df["question_type"].str.endswith(":binary")) & (df["correct_answer"] == "no:long")].index,
                inplace=True,
            )
        df["conversation_id"] = df["set_id"].map(lambda x: x.split("-")[0])
        df["part_id"] = df["set_id"].map(lambda x: "-".join(x.split("-")[:2]))
        return {
            "fantom": self.score_and_analyze(df, target_scenario="inaccessible"),
            "control_task": self.score_and_analyze(df, target_scenario="accessible"),
        }

    def _print_dual_cohort_summary(
        self,
        primary_reports: dict[str, dict[str, Any]],
        cohort_reports: dict[str, dict[str, Any]],
    ) -> None:
        agg = self.args.aggregation_target
        mode_label = self.canonarc_list_mode
        print(f"\n[[ Dual Report: Model-Answer (primary) vs Cohort-Resolved (diagnostic: {mode_label}) ]]")
        print(f"{'Metric':<46} {'Model-Answer':>14} {f'{mode_label}':>14} {'Delta':>10}")
        print("-" * 88)
        for report_key, scenario in (("fantom", "inaccessible"), ("control_task", "accessible")):
            p_rep = primary_reports[report_key]
            c_rep = cohort_reports[report_key]
            keys = [
                f"{scenario}:{agg}:ALL*",
                f"{scenario}:{agg}:ALL",
                f"{scenario}:answerability:list",
                f"{scenario}:info_accessibility:list",
                f"{scenario}:set:ALL_character",
                f"{scenario}:set:character_answer_consistency",
            ]
            for k in keys:
                pv = p_rep.get(k)
                cv = c_rep.get(k)
                if isinstance(pv, (int, float)) and isinstance(cv, (int, float)):
                    delta = cv - pv
                    print(f"{k:<46} {pv:>13.3f} {cv:>13.3f} {delta:>+10.3f}")
        print()

    def run(self):
        os.makedirs(self.output_dir, exist_ok=True)
        if self.args.existing_response_file_name is None:
            model_responses = self.run_batch_inference()
        else:
            print(">>> Reading responses from file...")
            model_responses = self.get_responses_from_file(self.args.existing_response_file_name)

        evaluated_outputs = self.evaluate_response(self.flattened_fantom, model_responses)
        reports = self.run_reports(evaluated_outputs)

        if self.canonarc_list_mode in COHORT_LIST_MODES:
            cohort_evaluated_outputs = self._build_cohort_evaluated_outputs(evaluated_outputs)
            cohort_reports = self._score_reports_quiet(cohort_evaluated_outputs)
            self._print_dual_cohort_summary(reports, cohort_reports)
            for key in ("fantom", "control_task"):
                reports[key]["primary_metric_mode"] = "model_answer"
                reports[key]["diagnostic_list_mode"] = self.canonarc_list_mode
                reports[key]["diagnostic_cohort_report"] = cohort_reports[key]

        self.dump_report_outputs(reports, evaluated_outputs)
