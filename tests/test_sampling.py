"""Tests for stratified dataset subsampling across CLI and evaluator paths."""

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


def test_stratified_sample_proportionality_and_order(fantom_df):
    sampled, meta = stratified_sample_fantom(fantom_df, 0.2, seed=99)
    assert len(sampled) == round(len(fantom_df) * 0.2)
    assert meta["method"] == "stratified"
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


class _FakeModel:
    def __init__(self) -> None:
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.calls = 0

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
        elif "Turn number(s):" in prompt or "Output ONLY the turn number(s)" in prompt:
            content = "1"
        elif "Yes or No" in prompt:
            content = "No"
        else:
            content = "I don't know."
        return {
            "content": content,
            "reasoning_content": "",
            "finish_reason": "stop",
            "prompt_tokens": 50,
            "completion_tokens": 5,
            "reasoning_tokens": 0,
            "total_tokens": 55,
            "attempts": 1,
            "latency_s": 0.001,
        }


def test_agent_stratified_sample_isolates_cache_and_resumes(tmp_path, monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)

    args = SimpleNamespace(
        model="offline-smoke",
        batch_size=1,
        conversation_input_type="short",
        aggregation_target="set",
        existing_response_file_name=None,
        use_cot=False,
        max_sets=None,
        sample_fraction=0.005,  # ~4 sets out of 870
        sample_seed=99,
        no_think=False,
        reasoning_effort=None,
        ingest_workers=1,
        presence_cache_dir=str(tmp_path / "presence_cache"),
        no_presence_cache=False,
        max_workers=1,
        output_dir=str(tmp_path / "canonarc"),
        canonarc_version=None,
        run_tag=None,
        canonarc_binary_mode="strict",
        canonarc_binary_context="marked",
        canonarc_binary_reference="with",
        canonarc_list_mode="turn",
        progress_file=str(tmp_path / "progress.json"),
    )

    agent = CanonArcFantomEvalAgent(args)
    assert len(agent.fantom_df_to_run) == round(870 * 0.005)
    assert "_strat0.005_s99" in agent.output_filename_suffix
    assert "_strat0.005_s99" in agent.cache_filename_suffix
    assert agent.sampling_metadata["method"] == "stratified"

    responses = agent.run_batch_inference()
    first_calls = fake.calls
    assert len(responses) == len(agent.flattened_fantom)

    # Savepoint file must carry the stratified slice suffix so it never collides with full runs.
    cache_files = list((tmp_path / "canonarc").glob("model_responses_*_strat0.005_s99_*.jsonl"))
    assert len(cache_files) == 1

    # Resuming with the same fraction & seed must hit the savepoint with zero new LLM calls.
    agent2 = CanonArcFantomEvalAgent(args)
    responses2 = agent2.run_batch_inference()
    assert responses2 == responses
    assert fake.calls == first_calls
