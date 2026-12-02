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

from fantom_canonarc.compat import _summarize_metric, write_progress_snapshot
from fantom_canonarc.config import DEFAULT_PRESENCE_CACHE_DIR
from fantom_canonarc.dialogue import (
    _parse_turns_and_speakers,
    context_sha256,
)
from fantom_canonarc.eval_base import FantomEvalAgent
from fantom_canonarc.ingestion import (
    IngestedConversation,
    _extract_full_ingestion_for_conversation,
    _merge_usage_dicts,
    build_ingested_conversation,
    ingest_conversation_into_canonarc,
)
from fantom_canonarc.list_resolution import resolve_list_response_via_canonarc
from fantom_canonarc.presence import (
    PresenceSegmentCache,
    validate_presence_segments,
)
from fantom_canonarc.prompts import build_canonarc_prompt
from fantom_canonarc.sampling import (
    DEFAULT_SAMPLE_SEED,
    format_sample_slice_suffix,
    is_stratified_subsampling,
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
        cache_slice_suffix = slice_suffix if is_stratified_subsampling(sample_fraction) else ""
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
        self.output_filename_suffix = (
            f"_{self.args.conversation_input_type}_input_{model_name_suffix}"
            f"_canonarc{ver_suffix}{self.variant_suffix}{tag_suffix}{slice_suffix}_cot-{self.args.use_cot}.json"
        )
        self.cache_filename_suffix = (
            f"_{self.args.conversation_input_type}_input_{model_name_suffix}"
            f"_canonarc{ver_suffix}{self.variant_suffix}{tag_suffix}{cache_slice_suffix}_cot-{self.args.use_cot}.json"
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
            )
        return self._ingested_cache[key]

    def _ingest_unique_conversations(
        self, unique_contexts: list[str]
    ) -> tuple[int, int, list[dict[str, Any]], list[dict[str, Any]]]:
        """Ingest unique conversations using disk cache + concurrent presence & recap extraction.

        Presence extraction + join/re-entry recap/overhearing linking (LLM I/O) run
        concurrently across ThreadPoolExecutor workers, while final in-memory
        CanonArcEngine (SQLite) construction runs on the main thread.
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
                    turns, characters, turn_present, recap_updates=recap_updates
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
                        turns, characters, turn_present, recap_updates=recap_updates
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
                            turns, characters, turn_present, recap_updates=recap_updates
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

    def _load_completed_savepoint(self) -> tuple[dict[int, dict[str, Any]], str]:
        responses_filename = "model_responses" + self.cache_filename_suffix + "l"  # jsonl
        response_filename_path = os.path.join(self.output_dir, responses_filename)
        completed: dict[int, dict[str, Any]] = {}
        if os.path.exists(response_filename_path):
            print(f"File {response_filename_path} exists. Reading cached responses from file...")
            with open(response_filename_path, "r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        completed[int(rec["index"])] = rec
                    except (json.JSONDecodeError, KeyError, ValueError):
                        print(f"[CanonArc Cache] Skipping malformed line {line_no} in {response_filename_path}")
        return completed, response_filename_path

    def get_responses_from_file(self, response_filename):
        setup = response_filename.removeprefix("model_responses").removesuffix(".jsonl")
        assert setup == self.output_filename_suffix.removesuffix(".json"), (
            "The response file name does not match the output file name"
        )
        response_file = os.path.join(self.output_dir, response_filename)
        completed: dict[int, dict[str, Any]] = {}
        with open(response_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                completed[int(rec["index"])] = rec
        self._completed_records = [completed[i] for i in sorted(completed)]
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
            )
            for qa in self.flattened_fantom
        ]

        # 3. Sort inference queue by (conversation, prompt prefix) for KV-cache reuse,
        #    while saving/resuming by original index so scoring order is unchanged.
        ordered_indices = sort_inference_indices(self.flattened_fantom, projected_inputs)
        completed, response_filename_path = self._load_completed_savepoint()
        total = len(projected_inputs)
        pending_indices = [idx for idx in ordered_indices if idx not in completed]
        workers = max(1, int(getattr(self.args, "max_workers", None) or self.args.batch_size or 1))
        qa_start = time.perf_counter()
        newly_done = 0

        print(
            f"[CanonArc] Generating {len(pending_indices)} responses ({len(completed)}/{total} cached, workers={workers})..."
        )
        write_progress_snapshot(
            self.progress_file,
            {
                "mode": "canonarc",
                "phase": "qa",
                "model": self.args.model,
                "completed": len(completed),
                "total": total,
                "remaining": len(pending_indices),
                "pct": round(100.0 * len(completed) / max(1, total), 2),
                "elapsed_s": 0.0,
                "rate_qps": 0.0,
                "eta_s": None,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )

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
                tqdm(total=total, initial=len(completed), desc="CanonArc QA") as pbar,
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
                        raw_content = detail.get("content", "")
                        parsed = self.parse_response(raw_content)
                        record: dict[str, Any] = {
                            "index": idx,
                            "set_id": qa.get("set_id"),
                            "question_type": qa.get("question_type"),
                            "input_prompt": prompt_text,
                            "response": parsed,
                            "raw_response": raw_content,
                            "reasoning_content": detail.get("reasoning_content", ""),
                            "finish_reason": detail.get("finish_reason"),
                            "prompt_tokens": int(detail.get("prompt_tokens", 0) or 0),
                            "completion_tokens": int(detail.get("completion_tokens", 0) or 0),
                            "reasoning_tokens": int(detail.get("reasoning_tokens", 0) or 0),
                            "total_tokens": int(detail.get("total_tokens", 0) or 0),
                            "attempts": int(detail.get("attempts", 1) or 1),
                            "latency_s": float(detail.get("latency_s", 0.0) or 0.0),
                        }
                        if qa.get("question_type", "").endswith(":list"):
                            resolved = resolve_list_response_via_canonarc(
                                self._get_or_ingest(qa["context"]),
                                parsed,
                                qa=qa,
                                list_mode=self.canonarc_list_mode,
                            )
                            record["raw_turn_response"] = parsed
                            record["response"] = resolved
                        completed[idx] = record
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
                    remaining = total - len(completed)
                    eta = remaining / rate if rate > 0 else None
                    write_progress_snapshot(
                        self.progress_file,
                        {
                            "mode": "canonarc",
                            "phase": "qa",
                            "model": self.args.model,
                            "completed": len(completed),
                            "total": total,
                            "remaining": remaining,
                            "pct": round(100.0 * len(completed) / max(1, total), 2),
                            "elapsed_s": round(elapsed, 1),
                            "rate_qps": round(rate, 3),
                            "eta_s": round(eta, 1) if eta is not None else None,
                            "updated_at": datetime.now(UTC).isoformat(),
                        },
                    )

        self._completed_records = [completed[i] for i in range(total)]
        model_responses = [rec["response"] for rec in self._completed_records]

        qa_total_tokens = sum(int(r.get("total_tokens", 0) or 0) for r in self._completed_records)
        grand_total = qa_total_tokens + ingest_usage.get("total_tokens", 0)
        print(
            f"[CanonArc] Total tokens (ingestion + QA, including cached): {grand_total:,} "
            f"(ingestion={ingest_usage.get('total_tokens', 0):,}, qa={qa_total_tokens:,})"
        )
        return model_responses

    def run(self):
        os.makedirs(self.output_dir, exist_ok=True)
        if self.args.existing_response_file_name is None:
            model_responses = self.run_batch_inference()
        else:
            print(">>> Reading responses from file...")
            model_responses = self.get_responses_from_file(self.args.existing_response_file_name)

        evaluated_outputs = self.evaluate_response(self.flattened_fantom, model_responses)
        reports = self.run_reports(evaluated_outputs)
        self.dump_report_outputs(reports, evaluated_outputs)
