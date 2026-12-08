"""Offline end-to-end test of the CanonArc inference path.

Uses a fake LLM so the test exercises the real code path (ingestion, presence
cache, prompt construction, list resolution, JSONL savepoint, resume) without
network access.  This is the test to run after upgrading CanonArc.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fantom_canonarc import eval_base
from fantom_canonarc.agent import CanonArcFantomEvalAgent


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
                    "segments": [
                        {"start_turn": 1, "end_turn": turn_count, "present": speakers}
                    ],
                }
            )
        elif "Turn range:" in prompt:
            content = "1-2"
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
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "reasoning_tokens": 0,
            "total_tokens": 110,
            "attempts": 1,
            "latency_s": 0.01,
        }

    def usage_summary(self) -> dict:
        return {"llm_calls": self.calls, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _args(tmp_path):
    return SimpleNamespace(
        model="offline-smoke",
        batch_size=1,
        conversation_input_type="short",
        aggregation_target="set",
        existing_response_file_name=None,
        use_cot=False,
        max_sets=1,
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


def test_canonarc_inference_and_resume(tmp_path, monkeypatch):
    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)
    args = _args(tmp_path)

    agent = CanonArcFantomEvalAgent(args)
    responses = agent.run_batch_inference()
    assert responses and len(responses) == len(agent.flattened_fantom)
    first_run_calls = fake.calls
    assert first_run_calls > 0

    # A second agent must reuse the disk presence cache and JSONL savepoint.
    agent2 = CanonArcFantomEvalAgent(args)
    responses2 = agent2.run_batch_inference()
    assert responses2 == responses
    assert fake.calls == first_run_calls

    response_file = next((tmp_path / "canonarc").glob("model_responses_*.jsonl"))
    records = [json.loads(line) for line in response_file.read_text().splitlines() if line]
    assert len(records) == len(responses)
    assert all("question_type" in rec and "response" in rec for rec in records)


def test_canonarc_cohort_dual_reporting(tmp_path, monkeypatch):
    import numpy as np

    class _FakeEmbedder:
        def encode(self, texts, **kwargs):
            return np.ones((len(texts), 4), dtype=np.float32)

    fake = _FakeModel()
    monkeypatch.setattr(eval_base, "load_model", lambda *a, **k: fake)
    args = _args(tmp_path)
    args.canonarc_list_mode = "cohort"

    agent = CanonArcFantomEvalAgent(args)
    monkeypatch.setattr(agent, "_get_embedder", lambda: _FakeEmbedder())

    # Flattened list QAs carry part_id and joining_speaker metadata for diagnostics.
    list_qas = [qa for qa in agent.flattened_fantom if qa["question_type"].endswith(":list")]
    assert list_qas
    assert all("part_id" in qa and "joining_speaker" in qa for qa in list_qas)

    agent.run()

    response_file = next((tmp_path / "canonarc").glob("model_responses_*_list-cohort*.jsonl"))
    records = [json.loads(line) for line in response_file.read_text().splitlines() if line]
    list_records = [rec for rec in records if rec["question_type"].endswith(":list")]
    assert list_records
    for rec in list_records:
        assert rec["cohort_list_mode"] == "cohort"
        assert "raw_turn_response" in rec
        assert "model_answer_resolved_response" in rec
        assert "cohort_resolved_response" in rec
        assert rec["response"] == rec["model_answer_resolved_response"]

    report_file = next((tmp_path / "canonarc").glob("REPORT_*_list-cohort*.json"))
    report = json.loads(report_file.read_text())
    assert report["primary_metric_mode"] == "model_answer"
    assert report["diagnostic_list_mode"] == "cohort"
    assert isinstance(report["diagnostic_cohort_report"], dict)
    assert "inaccessible:answerability:list" in report["diagnostic_cohort_report"]
