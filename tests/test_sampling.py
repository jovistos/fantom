"""Tests for nested stratified subsampling, progressive cache reuse, and audit logs."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest

import task.dataset_loader as loader
from fantom_canonarc import benchmark, cli, eval_base, raw_cli
from fantom_canonarc.agent import CanonArcFantomEvalAgent
from fantom_canonarc.compat import make_qa_cache_key, record_cache_key
from fantom_canonarc.eval_base import FantomEvalAgent
from fantom_canonarc.sampling import (
    DEFAULT_SAMPLE_SEED,
    _set_stratum_key,
    format_sample_slice_suffix,
    stratified_sample_fantom,
    validate_sampling_args,
)


@pytest.fixture(scope="module")
def fantom_df() -> pd.DataFrame:
    return loader.load()


def test_validate_sampling_args():
    validate_sampling_args(None, None)
    validate_sampling_args(5, None)
    validate_sampling_args(None, 0.2)
    validate_sampling_args(None, 1.0)

    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_sampling_args(5, 0.2)
    with pytest.raises(ValueError, match="positive integer"):
        validate_sampling_args(0, None)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        validate_sampling_args(None, 0.0)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        validate_sampling_args(None, -0.1)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        validate_sampling_args(None, 1.5)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        validate_sampling_args(None, float("nan"))


def test_format_sample_slice_suffix():
    assert format_sample_slice_suffix() == ""
    assert format_sample_slice_suffix(max_sets=10) == "_n10"
    assert format_sample_slice_suffix(sample_fraction=1.0) == ""
    assert format_sample_slice_suffix(sample_fraction=0.2, sample_seed=99) == "_strat0.2_s99"
    assert format_sample_slice_suffix(sample_fraction=0.20, sample_seed=99) == "_strat0.2_s99"
    assert format_sample_slice_suffix(sample_fraction=0.25, sample_seed=7) == "_strat0.25_s7"


@pytest.mark.parametrize("fraction", [0.1, 0.2, 0.5])
def test_stratified_sample_proportionality_and_order(fantom_df, fraction):
    sampled, meta = stratified_sample_fantom(fantom_df, fraction, seed=99)
    assert len(sampled) == round(len(fantom_df) * fraction)
    assert meta["method"] == "stratified"
    assert meta["nested"] is True
    assert meta["selected_sets"] == len(sampled)
    assert meta["total_sets"] == len(fantom_df)
    assert list(sampled.index) == sorted(sampled.index)

    # Stratum proportions must match the full dataset to within 1 set.
    full_keys = fantom_df.apply(lambda r: _set_stratum_key(r, "short"), axis=1)
    samp_keys = sampled.apply(lambda r: _set_stratum_key(r, "short"), axis=1)
    full_counts = full_keys.value_counts()
    samp_counts = samp_keys.value_counts()
    for key, n_full in full_counts.items():
        expected = len(sampled) * n_full / len(fantom_df)
        actual = int(samp_counts.get(key, 0))
        assert abs(actual - expected) <= 1.0 + 1e-9, f"stratum {key}: got {actual}, expected ~{expected:.2f}"

    # Marginal accessibility and ToM-order proportions should be within 1.5 percentage points.
    for dim_idx in (0, 1, 2):
        full_dist = full_keys.map(lambda k, i=dim_idx: k[i]).value_counts(normalize=True)
        samp_dist = samp_keys.map(lambda k, i=dim_idx: k[i]).value_counts(normalize=True)
        for val, prop in full_dist.items():
            assert abs(float(samp_dist.get(val, 0.0)) - float(prop)) < 0.015


@pytest.mark.parametrize("agg_target", ["set", "part", "conversation"])
def test_stratified_sample_is_strictly_nested(fantom_df, agg_target):
    input_type = "full" if agg_target == "conversation" else "short"
    prev_ids: set[str] = set()
    for frac in (0.05, 0.1, 0.2, 0.5, 1.0):
        sampled, _ = stratified_sample_fantom(
            fantom_df,
            frac,
            seed=99,
            conversation_input_type=input_type,
            aggregation_target=agg_target,
        )
        curr_ids = set(sampled["set_id"])
        assert prev_ids < curr_ids, f"fraction {frac} is not a strict superset of previous fraction"
        prev_ids = curr_ids


def test_stratified_sample_determinism_and_seed_variation(fantom_df):
    s1, _ = stratified_sample_fantom(fantom_df, 0.15, seed=42)
    s2, _ = stratified_sample_fantom(fantom_df, 0.15, seed=42)
    s3, _ = stratified_sample_fantom(fantom_df, 0.15, seed=43)

    assert s1["set_id"].tolist() == s2["set_id"].tolist()
    assert s1["set_id"].tolist() != s3["set_id"].tolist()


def test_stratified_sample_fraction_one_is_noop(fantom_df):
    sampled, meta = stratified_sample_fantom(fantom_df, 1.0, seed=99)
    assert len(sampled) == len(fantom_df)
    assert sampled["set_id"].tolist() == fantom_df["set_id"].tolist()
    assert meta["method"] == "full"


@pytest.mark.parametrize("agg_target,col", [("part", "part_id"), ("conversation", "conv_id")])
def test_stratified_sample_group_integrity(fantom_df, agg_target, col):
    input_type = "full" if agg_target == "conversation" else "short"
    sampled, meta = stratified_sample_fantom(
        fantom_df,
        0.2,
        seed=99,
        conversation_input_type=input_type,
        aggregation_target=agg_target,
    )
    assert meta["unit"] == agg_target
    selected_groups = set(sampled[col].unique())
    expected_rows = fantom_df[fantom_df[col].isin(selected_groups)]
    # Every selected part/conversation must be included in full (never split).
    assert sampled["set_id"].tolist() == expected_rows["set_id"].tolist()
    assert len(selected_groups) == round(fantom_df[col].nunique() * 0.2)


def test_legacy_record_cache_key_compatibility():
    prompt = "Alice: hi\n\nQuestion: what?\nAnswer:"
    expected = make_qa_cache_key("0-0-0", "fact", prompt)
    legacy_rec = {"index": 0, "set_id": "0-0-0", "question_type": "fact", "input_prompt": prompt}
    assert record_cache_key(legacy_rec) == expected


def test_cli_parsers_accept_and_validate_sample_fraction():
    for parser_fn, base_argv in (
        (benchmark.build_arg_parser, ["--model", "test-model"]),
        (cli.build_arg_parser, ["--model", "test-model"]),
        (raw_cli.build_arg_parser, ["--model", "test-model"]),
    ):
        parser = parser_fn()
        args = parser.parse_args([*base_argv, "--sample-fraction", "0.25", "--sample-seed", "7"])
        assert args.sample_fraction == 0.25
        assert args.sample_seed == 7

        defaults = parser.parse_args(base_argv)
        assert defaults.sample_fraction is None
        assert defaults.sample_seed == DEFAULT_SAMPLE_SEED


def test_cli_parsers_accept_input_label():
    for parser_fn, base_argv in (
        (benchmark.build_arg_parser, ["--model", "test-model"]),
        (cli.build_arg_parser, ["--model", "test-model"]),
        (raw_cli.build_arg_parser, ["--model", "test-model"]),
    ):
        args = parser_fn().parse_args(
            [*base_argv, "--conversation-input-type", "full", "--input-label", "long-context"]
        )
        assert args.conversation_input_type == "full"
        assert args.input_label == "long-context"
        # Unset by default, so normal full runs keep the `_full_input_` name.
        assert parser_fn().parse_args(base_argv).input_label is None


def test_make_model_tag_uses_input_label():
    from fantom_canonarc.reporting import make_model_tag

    assert (
        make_model_tag("local/google/gemma-4-12b", "4b", False, "full", "off", input_label="long-context")
        == "gemma-4-12b_4b_reason-off_long-context"
    )
    assert (
        make_model_tag("local/google/gemma-4-12b", "4b", False, "full", "off")
        == "gemma-4-12b_4b_reason-off_full"
    )


class _FakeModel:
    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.calls = 0
        self.qa_calls = 0

    def interact(self, prompt, temperature=None, max_tokens=None, **kwargs):
        return self.interact_detailed(prompt)["content"]

    def interact_detailed(self, prompt, temperature=None, max_tokens=None, response_format=None):
        self.calls += 1
        if "You are analyzing an in-person multi-party conversation" in prompt:
            match = re.search(r"Characters who speak in this transcript: (.*)", prompt)
            speakers = [s.strip() for s in match.group(1).split(",") if s.strip()]
            turn_count = int(re.search(r"Partition turns 1\.\.(\d+)", prompt).group(1))
            content = json.dumps(
                {
                    "characters": speakers,
                    "segments": [{"start_turn": 1, "end_turn": turn_count, "present": speakers}],
                }
            )
        else:
            self.qa_calls += 1
            if "Turn number(s):" in prompt or "Output ONLY the turn number(s)" in prompt:
                content = "1"
            elif "Yes or No" in prompt:
                content = "No"
            else:
                content = "I don't know."
        return {
            "content": content,
            "reasoning_content": "step-by-step",
            "finish_reason": "stop",
            "prompt_tokens": 50,
            "completion_tokens": 5,
            "reasoning_tokens": 2,
            "cached_prompt_tokens": 12,
            "total_tokens": 55,
            "attempts": 1,
            "latency_s": 0.001,
            "response_model": "offline-smoke-v1",
            "completion_id": f"cmpl-{self.calls}",
            "system_fingerprint": "fp-test",
            "request_temperature": 0.0,
            "request_max_tokens": 512,
            "request_reasoning_effort": "low",
            "retry_errors": [],
        }


def _make_args(tmp_path, *, sample_fraction: float, subdir: str):
    return SimpleNamespace(
        model="offline-smoke",
        batch_size=1,
        conversation_input_type="short",
        aggregation_target="set",
        existing_response_file_name=None,
        use_cot=False,
        max_sets=None,
        sample_fraction=sample_fraction,
        sample_seed=99,
        no_think=False,
        reasoning_effort="low",
        ingest_workers=1,
        presence_cache_dir=str(tmp_path / "presence_cache"),
        no_presence_cache=False,
        max_workers=1,
        output_dir=str(tmp_path / subdir),
        canonarc_version=None,
        run_tag=None,
        canonarc_binary_mode="strict",
        canonarc_binary_context="marked",
        canonarc_binary_reference="with",
        canonarc_list_mode="turn",
        progress_file=str(tmp_path / "progress.json"),
    )


def test_raw_progressive_fraction_reuses_cache_and_writes_audit_fields(tmp_path, monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)

    # Step 1: run on 0.005 (~4 sets)
    agent1 = FantomEvalAgent(_make_args(tmp_path, sample_fraction=0.005, subdir="raw"))
    n_qas_1 = len(agent1.flattened_fantom)
    resp1 = agent1.run_batch_inference()
    assert len(resp1) == n_qas_1
    assert fake.qa_calls == n_qas_1
    assert "_strat0.005_s99" in agent1.output_filename_suffix
    assert "_strat" not in agent1.cache_filename_suffix

    # Step 2: expand to 0.01 (~9 sets) — must skip all 0.005 QAs and run ONLY the delta!
    agent2 = FantomEvalAgent(_make_args(tmp_path, sample_fraction=0.01, subdir="raw"))
    n_qas_2 = len(agent2.flattened_fantom)
    assert n_qas_2 > n_qas_1
    assert set(agent1.fantom_df_to_run["set_id"]) < set(agent2.fantom_df_to_run["set_id"])
    resp2 = agent2.run_batch_inference()
    assert len(resp2) == n_qas_2
    assert fake.qa_calls == n_qas_2  # exact delta: only (n_qas_2 - n_qas_1) new calls!

    # Verify unified cache file contains rich audit fields on every record.
    cache_file = next((tmp_path / "raw").glob("model_responses_*.jsonl"))
    records = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == n_qas_2
    for rec in records:
        for field in (
            "qa_key",
            "base_prompt_sha256",
            "context_sha256",
            "global_index",
            "timestamp",
            "mode",
            "model",
            "part_id",
            "conv_id",
            "question",
            "correct_answer",
            "response_model",
            "completion_id",
            "system_fingerprint",
            "request_temperature",
            "request_max_tokens",
            "request_reasoning_effort",
            "cached_prompt_tokens",
            "retry_errors",
        ):
            assert field in rec, f"missing audit field {field}"
        assert rec["mode"] == "raw"
        assert rec["response_model"] == "offline-smoke-v1"
        assert rec["cached_prompt_tokens"] == 12


def test_input_label_renames_artifacts_but_keeps_full_context(tmp_path, monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)

    args = _make_args(tmp_path, sample_fraction=0.005, subdir="raw")
    args.conversation_input_type = "full"
    args.input_label = "long-context"
    agent = FantomEvalAgent(args)

    # Artifacts (and therefore the resumable cache) carry the label, never `_full_input_`.
    assert "_long-context_input_" in agent.output_filename_suffix
    assert "_long-context_input_" in agent.cache_filename_suffix
    assert "_full_input_" not in agent.output_filename_suffix

    # The prompt context still follows --conversation-input-type full.
    first_set = agent.fantom_df_to_run.iloc[0]
    fact_qa = next(qa for qa in agent.flattened_fantom if qa["set_id"] == first_set["set_id"])
    assert fact_qa["context"] == first_set["full_context"].strip()



def test_canonarc_progressive_fraction_reuses_cache_and_writes_audit_fields(tmp_path, monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)

    # Step 1: run on 0.005 (~4 sets)
    agent1 = CanonArcFantomEvalAgent(_make_args(tmp_path, sample_fraction=0.005, subdir="canonarc"))
    n_qas_1 = len(agent1.flattened_fantom)
    resp1 = agent1.run_batch_inference()
    assert len(resp1) == n_qas_1
    assert fake.qa_calls == n_qas_1

    # Step 2: expand to 0.01 (~9 sets) — must skip all 0.005 QAs and run ONLY the delta!
    agent2 = CanonArcFantomEvalAgent(_make_args(tmp_path, sample_fraction=0.01, subdir="canonarc"))
    n_qas_2 = len(agent2.flattened_fantom)
    assert n_qas_2 > n_qas_1
    resp2 = agent2.run_batch_inference()
    assert len(resp2) == n_qas_2
    assert fake.qa_calls == n_qas_2  # zero re-runs of already-completed 0.005 QAs!

    # Step 3: re-running 0.01 again makes zero new LLM calls.
    calls_before = fake.calls
    agent3 = CanonArcFantomEvalAgent(_make_args(tmp_path, sample_fraction=0.01, subdir="canonarc"))
    resp3 = agent3.run_batch_inference()
    assert resp3 == resp2
    assert fake.calls == calls_before

    # Verify CanonArc-specific audit fields are present in the unified JSONL cache.
    cache_file = next((tmp_path / "canonarc").glob("model_responses_*.jsonl"))
    records = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == n_qas_2
    assert all(rec["mode"] == "canonarc" for rec in records)
    assert all("canonarc_mode" in rec and "canonarc_characters" in rec and "canonarc_turn_count" in rec for rec in records)
    assert any(rec.get("canonarc_pov_chain") for rec in records)
    assert any("raw_turn_response" in rec for rec in records)
