"""Unit tests for CanonArc runtime embedder selection (neural vs offline n-gram)."""

from __future__ import annotations

from canonarc.embedders import OfflineNgramEmbedder, OpenAICompatibleEmbedder

from fantom_canonarc.embeddings import (
    build_canonarc_embedder,
    canonarc_embedder_suffix,
    parse_canonarc_embedder_spec,
)


def test_parse_embedder_spec_and_suffix():
    assert parse_canonarc_embedder_spec(None) == ("offline", "")
    assert parse_canonarc_embedder_spec("offline") == ("offline", "")
    assert parse_canonarc_embedder_spec("lmstudio:text-embedding-nomic-embed-text-v1.5") == (
        "lmstudio",
        "text-embedding-nomic-embed-text-v1.5",
    )
    assert parse_canonarc_embedder_spec("local:nomic-embed-text") == ("lmstudio", "nomic-embed-text")
    assert parse_canonarc_embedder_spec("openai:text-embedding-3-small") == ("openai", "text-embedding-3-small")
    assert parse_canonarc_embedder_spec("ollama:nomic-embed-text") == ("ollama", "nomic-embed-text")
    assert parse_canonarc_embedder_spec("nomic-embed-text") == ("lmstudio", "nomic-embed-text")

    assert canonarc_embedder_suffix(None) == ""
    assert canonarc_embedder_suffix("offline") == ""
    assert canonarc_embedder_suffix("lmstudio:text-embedding-nomic-embed-text-v1.5") == (
        "_arc-emb-nomic-embed-text-v1.5"
    )


def test_build_embedder_routes_providers():
    # Offline -> CanonArc's own default (None means "let World pick OfflineNgramEmbedder").
    assert build_canonarc_embedder(None) is None
    assert build_canonarc_embedder("offline") is None

    lm = build_canonarc_embedder("lmstudio:text-embedding-nomic-embed-text-v1.5")
    assert isinstance(lm, OpenAICompatibleEmbedder)
    assert lm.model == "text-embedding-nomic-embed-text-v1.5"
    assert "1234" in lm.base_url

    ollama = build_canonarc_embedder("ollama:nomic-embed-text")
    assert ollama.model == "nomic-embed-text"


def test_offline_ngram_embedder_still_works():
    ngram = OfflineNgramEmbedder(dim=64)
    assert ngram.embed_text("hello world").shape == (64,)
