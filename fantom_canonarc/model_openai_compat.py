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

# GPT-5/GPT-6/o-series chat-completions models reject the legacy ``max_tokens``
# parameter (they require ``max_completion_tokens``) and only accept the default
# temperature.  Older OpenAI models (gpt-4o, gpt-4.1, ...) keep the legacy API.
_NEW_PARAM_MODEL_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4", "chat-latest")

# Models documented to reject ``reasoning_effort="none"`` (and usually
# ``"minimal"`` too).  For these, the lowest supported effort is ``"low"``.
_NO_NONE_EFFORT_MODEL_PREFIXES = ("gpt-6.1-sol", "gpt-6-astra", "gpt-6.2")

_warned_effort_fallback = False


def _needs_new_token_params(model: str) -> bool:
    return str(model).lower().startswith(_NEW_PARAM_MODEL_PREFIXES)


def _normalize_reasoning_effort(model: str, effort):
    """Downgrade ``none``/``minimal`` to ``low`` for models that reject them."""
    global _warned_effort_fallback
    if effort in ("none", "minimal") and str(model).lower().startswith(
        _NO_NONE_EFFORT_MODEL_PREFIXES
    ):
        if not _warned_effort_fallback:
            print(
                f"[OpenAICompatAgent] {model} rejects reasoning_effort={effort!r}; "
                "using the lowest supported effort 'low' instead."
            )
            _warned_effort_fallback = True
        return "low"
    return effort


class OpenAICompatAgent(AsyncBaseAgent):
    """OpenAI-compatible chat completions agent supporting DeepSeek, Gemini, OpenAI, and LM Studio."""

    supports_messages = True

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
        cached_tok = meta.get("cached_prompt_tokens")
        if cached_tok is None and usage is not None:
            p_details = getattr(usage, "prompt_tokens_details", None)
            if p_details is not None:
                raw_cached = getattr(p_details, "cached_tokens", None)
                if raw_cached is not None:
                    cached_tok = int(raw_cached)
        return {
            "content": content,
            "reasoning_content": (reasoning or "").strip(),
            "finish_reason": getattr(choice, "finish_reason", None),
            "prompt_tokens": int(p_tok),
            "completion_tokens": int(c_tok),
            "reasoning_tokens": int(r_tok),
            "cached_prompt_tokens": int(cached_tok) if cached_tok is not None else None,
            "total_tokens": int(p_tok) + int(c_tok),
            "attempts": int(meta.get("attempts", 1)),
            "latency_s": round(float(meta.get("latency_s", 0.0)), 3),
            "response_model": getattr(output, "model", None),
            "completion_id": getattr(output, "id", None),
            "system_fingerprint": getattr(output, "system_fingerprint", None),
            "request_temperature": meta.get("request_temperature"),
            "request_max_tokens": meta.get("request_max_tokens"),
            "request_reasoning_effort": meta.get("request_reasoning_effort"),
            "retry_errors": meta.get("retry_errors", []),
        }

    def _build_messages(self, prompt: str | list[dict[str, str]]) -> list[dict[str, str]]:
        apply_no_think = getattr(self.args, "no_think", False) and "qwen" in str(self.args.model).lower()
        if isinstance(prompt, str):
            text = f"{prompt}\n/no_think" if (apply_no_think and "/no_think" not in prompt) else prompt
            return [{"role": "user", "content": text}]
        messages = [dict(m) for m in prompt]
        if apply_no_think and messages:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = str(msg.get("content", ""))
                    if "/no_think" not in content:
                        msg["content"] = f"{content}\n/no_think"
                    break
        return messages

    def _effective_response_format(self, response_format: dict | None, *, is_local: bool) -> dict | None:
        if response_format is None:
            return None
        fmt_type = response_format.get("type") if isinstance(response_format, dict) else None
        # DeepSeek's OpenAI-compatible API supports json_object but not json_schema.
        if fmt_type == "json_schema" and "deepseek" in str(self.args.model).lower():
            return {"type": "json_object"}
        # Local LM Studio supports json_schema grammar decoding, but older builds reject json_object.
        if is_local and fmt_type == "json_object":
            return None
        return response_format

    @staticmethod
    def _downgrade_response_format(response_format: dict | None, *, is_local: bool) -> dict | None:
        if not isinstance(response_format, dict):
            return None
        if response_format.get("type") == "json_schema" and not is_local:
            return {"type": "json_object"}
        return None

    def generate(
        self,
        prompt: str | list[dict[str, str]],
        temperature=None,
        max_tokens=None,
        response_format=None,
    ):
        temp = self.args.temperature if temperature is None else temperature
        mtok = self.args.max_tokens if max_tokens is None else max_tokens
        last_err: Exception | None = None
        # /no_think is a Qwen3 chat-template control token. For other models the
        # thinking state is controlled by the server/LM Studio load config, so
        # appending the token would only inject arbitrary text into the prompt.
        messages = self._build_messages(prompt)
        is_local = str(self.client.base_url).startswith(("http://localhost", "http://127.0.0.1"))
        active_response_format = self._effective_response_format(response_format, is_local=is_local)
        t_start = time.perf_counter()
        call_prompt_tokens = 0
        call_completion_tokens = 0
        call_reasoning_tokens = 0
        call_cached_tokens: int | None = None
        retry_errors: list[str] = []
        attempts = 0
        for attempt in range(8):
            attempts += 1
            try:
                req_kwargs: dict = {
                    "model": self.args.model,
                    "messages": messages,
                }
                if _needs_new_token_params(self.args.model):
                    # GPT-5/GPT-6/o-series: new completion-token budget name and
                    # default-only temperature.
                    req_kwargs["max_completion_tokens"] = mtok
                    sent_temperature = None
                else:
                    req_kwargs["temperature"] = temp
                    req_kwargs["max_tokens"] = mtok
                    sent_temperature = temp
                effort = _normalize_reasoning_effort(
                    self.args.model, getattr(self.args, "reasoning_effort", None)
                )
                if effort is not None:
                    # Send effort for local LM Studio too: its OpenAI-compatible
                    # surface accepts reasoning_effort and maps it to the model's
                    # supported reasoning setting (off/low/medium/xhigh/on).
                    req_kwargs["reasoning_effort"] = effort
                if active_response_format is not None:
                    req_kwargs["response_format"] = active_response_format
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
                    p_details = getattr(usage, "prompt_tokens_details", None)
                    if p_details is not None:
                        raw_cached = getattr(p_details, "cached_tokens", None)
                        if raw_cached is not None:
                            call_cached_tokens = (call_cached_tokens or 0) + int(raw_cached)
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
                    retry_errors.append(f"empty_content(max_tokens={mtok})")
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
                            "cached_prompt_tokens": call_cached_tokens,
                            "attempts": attempts,
                            "latency_s": time.perf_counter() - t_start,
                            "request_temperature": sent_temperature,
                            "request_max_tokens": mtok,
                            "request_reasoning_effort": effort,
                            "retry_errors": retry_errors,
                        },
                    )
                except Exception:  # noqa: BLE001,S110 - metadata is best-effort
                    pass
                return completion
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                err_text = str(exc)
                retry_errors.append(f"{type(exc).__name__}: {err_text}")
                # If the backend rejects response_format/json_schema (typically HTTP 400),
                # immediately downgrade response_format instead of retrying the same bad request.
                if active_response_format is not None and any(
                    tok in err_text.lower() for tok in ("response_format", "json_schema", "structured output")
                ):
                    downgraded = self._downgrade_response_format(active_response_format, is_local=is_local)
                    print(
                        f"[OpenAICompatAgent] response_format rejected ({exc}); "
                        f"downgrading to {downgraded} and retrying..."
                    )
                    active_response_format = downgraded
                    continue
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
