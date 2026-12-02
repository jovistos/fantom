"""Modern OpenAI-compatible async agent for FANToM.

Supports DeepSeek, Gemini, OpenAI, and LM Studio through the same OpenAI chat
completions surface.  This is a near-verbatim relocation of the backend that
lived in the legacy ``agents/openai_compat.py``; keeping it inside the
integration package means the upstream ``agents/`` directory is untouched.
"""

from __future__ import annotations

import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from openai import OpenAI

# Imported after config.ensure_project_on_path() has run.
from agents.base import AsyncBaseAgent
from fantom_canonarc.config import load_env_files


class OpenAICompatAgent(AsyncBaseAgent):
    """OpenAI-compatible chat completions agent supporting DeepSeek, Gemini, OpenAI, and LM Studio."""

    def __init__(self, kwargs: dict):
        super().__init__()
        load_env_files()
        self.args = SimpleNamespace(**kwargs)
        self._set_default_args()

        model = self.args.model
        api_key = getattr(self.args, "api_key", None)
        base_url = getattr(self.args, "base_url", None)

        if model.startswith("deepseek"):
            api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        elif model.startswith("gemini"):
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            base_url = base_url or os.getenv(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            )
        elif model.startswith(("local/", "lmstudio/")):
            self.args.model = model.split("/", 1)[1]
            api_key = api_key or os.getenv("LMSTUDIO_API_KEY", "lm-studio")
            base_url = base_url or os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
        else:
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            base_url = base_url or os.getenv("OPENAI_BASE_URL")

        client_kwargs: dict = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)

        explicit_workers = getattr(self.args, "max_workers", None)
        if explicit_workers is not None:
            max_workers = max(1, int(explicit_workers))
        elif model.startswith(("local/", "lmstudio/")):
            max_workers = 2
        else:
            max_workers = 8
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self._usage_lock = threading.Lock()
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_calls = 0

    def usage_summary(self) -> dict:
        with self._usage_lock:
            return {
                "llm_calls": self.total_calls,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "reasoning_tokens": self.total_reasoning_tokens,
                "total_tokens": self.total_prompt_tokens + self.total_completion_tokens,
            }

    def preprocess_input(self, text: str) -> str:
        return text

    def postprocess_output(self, output) -> str:
        content = output.choices[0].message.content or ""
        return content.strip()

    def postprocess_detailed(self, output) -> dict:
        choice = output.choices[0]
        msg = choice.message
        content = (msg.content or "").strip()
        reasoning = getattr(msg, "reasoning_content", None)
        if reasoning is None and getattr(msg, "model_extra", None):
            reasoning = msg.model_extra.get("reasoning_content") or msg.model_extra.get("reasoning")
        meta = getattr(output, "_fantom_meta", None) or {}
        usage = getattr(output, "usage", None)
        p_tok = meta.get("prompt_tokens")
        c_tok = meta.get("completion_tokens")
        r_tok = meta.get("reasoning_tokens")
        if p_tok is None:
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        if c_tok is None:
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        if r_tok is None:
            details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
            r_tok = int(getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0
        return {
            "content": content,
            "reasoning_content": (reasoning or "").strip(),
            "finish_reason": getattr(choice, "finish_reason", None),
            "prompt_tokens": int(p_tok),
            "completion_tokens": int(c_tok),
            "reasoning_tokens": int(r_tok),
            "total_tokens": int(p_tok) + int(c_tok),
            "attempts": int(meta.get("attempts", 1)),
            "latency_s": round(float(meta.get("latency_s", 0.0)), 3),
        }

    def generate(self, prompt: str, temperature=None, max_tokens=None, response_format=None):
        temp = self.args.temperature if temperature is None else temperature
        mtok = self.args.max_tokens if max_tokens is None else max_tokens
        last_err: Exception | None = None
        # /no_think is a Qwen3 chat-template control token. For other models the
        # thinking state is controlled by the server/LM Studio load config, so
        # appending the token would only inject arbitrary text into the prompt.
        if (
            getattr(self.args, "no_think", False)
            and "qwen" in str(self.args.model).lower()
            and "/no_think" not in prompt
        ):
            prompt = f"{prompt}\n/no_think"
        t_start = time.perf_counter()
        call_prompt_tokens = 0
        call_completion_tokens = 0
        call_reasoning_tokens = 0
        attempts = 0
        for attempt in range(8):
            attempts += 1
            try:
                req_kwargs: dict = {
                    "model": self.args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temp,
                    "max_tokens": mtok,
                }
                effort = getattr(self.args, "reasoning_effort", None)
                is_local = str(self.client.base_url).startswith(("http://localhost", "http://127.0.0.1"))
                if effort is not None:
                    # Send effort for local LM Studio too: its OpenAI-compatible
                    # surface accepts reasoning_effort and maps it to the model's
                    # supported reasoning setting (off/low/medium/xhigh/on).
                    req_kwargs["reasoning_effort"] = effort
                if response_format is not None and not is_local:
                    req_kwargs["response_format"] = response_format
                completion = self.client.chat.completions.create(**req_kwargs)
                usage = getattr(completion, "usage", None)
                p_tok = 0
                c_tok = 0
                r_tok = 0
                if usage is not None:
                    p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                    c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                    details = getattr(usage, "completion_tokens_details", None)
                    if details is not None:
                        r_tok = int(getattr(details, "reasoning_tokens", 0) or 0)
                call_prompt_tokens += p_tok
                call_completion_tokens += c_tok
                call_reasoning_tokens += r_tok
                with self._usage_lock:
                    self.total_prompt_tokens += p_tok
                    self.total_completion_tokens += c_tok
                    self.total_reasoning_tokens += r_tok
                    self.total_calls += 1
                content = (completion.choices[0].message.content or "").strip()
                if not content and attempt < 7:
                    mtok = min(mtok * 2, 8192)
                    print(
                        f"[OpenAICompatAgent] Empty content (reasoning budget hit); retrying with max_tokens={mtok}..."
                    )
                    continue
                try:
                    object.__setattr__(
                        completion,
                        "_fantom_meta",
                        {
                            "prompt_tokens": call_prompt_tokens,
                            "completion_tokens": call_completion_tokens,
                            "reasoning_tokens": call_reasoning_tokens,
                            "attempts": attempts,
                            "latency_s": time.perf_counter() - t_start,
                        },
                    )
                except Exception:  # noqa: BLE001,S110 - metadata is best-effort
                    pass
                return completion
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait_s = min(2**attempt, 20) + random.uniform(0.2, 1.5)
                print(f"[OpenAICompatAgent] Attempt {attempt + 1} failed ({exc}); retrying in {wait_s:.1f}s...")
                time.sleep(wait_s)
        raise RuntimeError(f"OpenAICompatAgent failed after retries: {last_err}") from last_err

    def interact(self, prompt, temperature=None, max_tokens=None, response_format=None):
        output = self.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        return self.postprocess_output(output)

    def interact_detailed(self, prompt, temperature=None, max_tokens=None, response_format=None) -> dict:
        output = self.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        return self.postprocess_detailed(output)
