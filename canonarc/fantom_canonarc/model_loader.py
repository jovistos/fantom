"""Model routing for the harness.

Historically the FANToM repo loaded each provider through a dedicated class in
``agents/load_model.py``.  The CanonArc work added a single modern
OpenAI-compatible backend (DeepSeek / Gemini / OpenAI / LM Studio).  To keep the
upstream tree untouched this module owns the routing decision:

* modern OpenAI-compatible providers -> :class:`OpenAICompatAgent`
* legacy providers supported upstream -> upstream ``agents.load_model`` wrapped
  in :class:`DetailedAgentAdapter` so the harness still gets uniform
  ``interact_detailed`` records (with zeroed token counts when the provider
  cannot report usage).
"""

from __future__ import annotations

import time
from typing import Any

from fantom_canonarc.config import load_env_files

# Imported lazily in load_model() after config has put the repo root on sys.path.
_legacy_load_model = None


class DetailedAgentAdapter:
    """Give a legacy FANToM agent the ``interact_detailed`` surface.

    Legacy agents only expose ``interact()``.  The harness relies on detailed
    records for resumable JSONL caches and token statistics, so we synthesise a
    detailed record with a measured latency and zero token counts.
    """

    def __init__(self, inner: Any):
        self._inner = inner
        self.executor = getattr(inner, "executor", None)
        # The legacy harness raised the fallback completion budget from 512 to
        # 4096. Upstream classes that set an explicit value keep it.
        args = getattr(inner, "args", None)
        if args is not None and getattr(args, "max_tokens", None) == 512:
            args.max_tokens = 4096

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def interact(self, prompt, temperature=None, max_tokens=None, **kwargs):
        return self._inner.interact(prompt, temperature=temperature, max_tokens=max_tokens)

    def interact_detailed(self, prompt, temperature=None, max_tokens=None, **kwargs) -> dict:
        started = time.perf_counter()
        content = self.interact(prompt, temperature=temperature, max_tokens=max_tokens)
        return {
            "content": content,
            "reasoning_content": "",
            "finish_reason": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "attempts": 1,
            "latency_s": round(time.perf_counter() - started, 3),
        }

    def batch_interact(self, prompts, temperature=None, max_tokens=None):
        return self._inner.batch_interact(prompts, temperature=temperature, max_tokens=max_tokens)


def _legacy_loader():
    global _legacy_load_model
    if _legacy_load_model is None:
        from agents.load_model import load_model as upstream_load_model

        _legacy_load_model = upstream_load_model
    return _legacy_load_model


def load_model(model_name: str, **kwargs: Any):
    """Load a chat model for the harness.

    Accepted kwargs mirror the legacy patched loader: ``no_think``,
    ``reasoning_effort``, and ``max_workers``.  Unknown kwargs are ignored for
    legacy providers instead of crashing their constructors.
    """
    load_env_files()

    max_workers = kwargs.get("max_workers")
    common = {
        "temperature": 0,
        "max_tokens": 4096,
        "reasoning_effort": kwargs.get("reasoning_effort"),
        "no_think": bool(kwargs.get("no_think", False)),
    }
    if max_workers is not None:
        common["max_workers"] = max_workers

    if model_name.startswith("deepseek"):
        from fantom_canonarc.model_openai_compat import OpenAICompatAgent

        # Legacy loader default; an explicit caller value (including the None
        # that eval_base passes when no --reasoning-effort flag is used) wins.
        if "reasoning_effort" not in kwargs:
            common["reasoning_effort"] = "low"
        return OpenAICompatAgent({"model": model_name, **common})

    if model_name.startswith(("local/", "lmstudio/")):
        from fantom_canonarc.model_openai_compat import OpenAICompatAgent

        # Local reasoning is opt-in: send reasoning_effort only when the caller
        # selects one explicitly (LM Studio otherwise uses the model's own setting).
        return OpenAICompatAgent({"model": model_name, **common})

    if model_name.startswith("gemini"):
        from fantom_canonarc.model_openai_compat import OpenAICompatAgent

        if "reasoning_effort" not in kwargs:
            common["reasoning_effort"] = "low"
        return OpenAICompatAgent({"model": model_name, **common})

    if model_name.startswith(("gpt-", "openai/")):
        from fantom_canonarc.model_openai_compat import OpenAICompatAgent

        return OpenAICompatAgent({"model": model_name, **common})

    # Legacy upstream providers (Together, Claude, Zephyr, text-davinci).
    return DetailedAgentAdapter(_legacy_loader()(model_name))
