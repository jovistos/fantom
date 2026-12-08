"""Select the embedder used inside CanonArc's World/Timeline.

CanonArc defaults to ``OfflineNgramEmbedder`` — a non-neural signed n-gram
feature-hashing embedder.  This module lets the harness inject a neural
embedder instead via a single spec:

    (unset) / offline / offline-ngram -> CanonArc default OfflineNgramEmbedder
    lmstudio:<model>                  -> LM Studio /v1/embeddings
    local:<model>                     -> alias for lmstudio:
    openai:<model>                    -> OpenAI /v1/embeddings
    ollama:<model>                    -> Ollama /api/embed
    <model>                           -> treated as an LM Studio model

The embedder feeds CanonArc's episode / voice retrieval rankers; it is unrelated
to the harness's belief-distance scorer (which stays all-roberta-large-v1).
"""

from __future__ import annotations

import os
import re

from fantom_canonarc.config import load_env_files

_OFFLINE = {"", "offline", "offline-ngram", "default", "ngram"}

_PREFIXES = (
    ("lmstudio:", "lmstudio"),
    ("local:", "lmstudio"),
    ("openai:", "openai"),
    ("ollama:", "ollama"),
)


def parse_canonarc_embedder_spec(spec: str | None) -> tuple[str, str]:
    """Return ``(provider, model)`` for a CanonArc embedder spec."""
    if not spec:
        return "offline", ""
    text = str(spec).strip()
    lowered = text.lower()
    if lowered in _OFFLINE:
        return "offline", ""
    for prefix, provider in _PREFIXES:
        if lowered.startswith(prefix):
            return provider, text[len(prefix):].strip()
    return "lmstudio", text


def canonarc_embedder_suffix(spec: str | None) -> str:
    """Filename suffix for a non-default CanonArc embedder (``""`` for offline)."""
    provider, model = parse_canonarc_embedder_spec(spec)
    if provider == "offline":
        return ""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")
    safe = safe.replace("text-embedding-", "")
    return f"_arc-emb-{safe}" if safe else "_arc-emb"


def build_canonarc_embedder(spec: str | None):
    """Build the CanonArc embedder for ``spec`` (``None`` -> CanonArc default)."""
    provider, model = parse_canonarc_embedder_spec(spec)
    if provider == "offline":
        return None

    load_env_files()
    from canonarc.embedders import OllamaEmbedder, OpenAICompatibleEmbedder

    if provider == "ollama":
        return OllamaEmbedder(
            model=model,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    if provider == "openai":
        return OpenAICompatibleEmbedder(
            model=model,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    return OpenAICompatibleEmbedder(
        model=model,
        api_key=os.getenv("LMSTUDIO_API_KEY", "lm-studio"),
        base_url=os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1"),
    )
