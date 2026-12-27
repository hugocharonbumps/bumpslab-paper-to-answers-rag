"""Model providers: selection by name, embedder identity, reranker calibration.

No model is loaded and no network call leaves here: the hosted and local
providers are exercised through fakes that record what they were asked.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from atlas_rag.config.settings import Settings
from atlas_rag.ingestion import Chunk, EmbeddingError, embed_chunks, embed_query
from atlas_rag.ingestion.chunker import ChunkMetadata
from atlas_rag.providers import (
    ProviderError,
    clear_provider_cache,
    get_embedder,
    get_reranker,
    register_embedder,
    register_reranker,
    reranker_is_calibrated,
)
from atlas_rag.providers import base as provider_base
from atlas_rag.providers.local import LocalEmbedder, LocalReranker
from atlas_rag.providers.openai_compatible import OpenAICompatibleEmbedder
from atlas_rag.retrieval import rerank_hits
from atlas_rag.retrieval.coverage import assess_coverage
from atlas_rag.retrieval.reranker import RerankError
from atlas_rag.storage import SearchHit


@pytest.fixture(autouse=True)
def _fresh_cache() -> Any:
    clear_provider_cache()
    yield
    clear_provider_cache()


def _chunk(chunk_id: str, chunk_type: str = "text", image_path: str | None = None) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text=f"text for {chunk_id}",
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            document_id="doc-x",
            document_filename="x.pdf",
            page_number=1,
            chunk_type=chunk_type,
            language="fr",
            token_count=5,
            image_path=image_path,
            created_at=now,
            updated_at=now,
            ingestion_id="test",
        ),
    )


class _TextOnlyEmbedder:
    identity = "fake:text-only:3"
    multimodal = False
    dimensions = 3

    def __init__(self) -> None:
        self.documents: list[str] = []
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [[float(len(t)), 0.0, 1.0] for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        self.queries.extend(texts)
        return [[0.0, float(len(t)), 2.0] for t in texts]

    def embed_page(self, text: str, image_data_url: str) -> list[float]:  # noqa: ARG002
        raise AssertionError("a text-only embedder must never be handed a page image")


# --- Registry ---


def test_the_shipped_providers_are_selectable_by_name() -> None:
    provider_base._load_builtins()
    assert {"cohere", "local", "openai_compatible"} <= set(provider_base._EMBEDDERS)
    assert {"cohere", "local"} <= set(provider_base._RERANKERS)


def test_cohere_stays_the_default() -> None:
    settings = Settings()
    assert settings.embedding_provider == "cohere"
    assert settings.rerank_provider == "cohere"
    assert settings.vision_provider == "anthropic"


def test_an_unknown_provider_names_the_available_ones() -> None:
    with pytest.raises(ProviderError, match=r"cohere.*local"):
        get_embedder(Settings(embedding_provider="nope"))
    with pytest.raises(ProviderError, match=r"cohere.*local"):
        get_reranker(Settings(rerank_provider="nope"))


def test_an_unknown_provider_surfaces_as_the_callers_own_error() -> None:
    """Callers catch EmbeddingError / RerankError; the rerank fail-open path
    in particular only knows RerankError."""
    with pytest.raises(EmbeddingError, match="unknown embedding provider"):
        embed_query("q", Settings(embedding_provider="nope"))
    hit = SearchHit(chunk_id="a", score=0.1, payload={"text": "t"})
    with pytest.raises(RerankError, match="unknown rerank provider"):
        rerank_hits("q", [hit], Settings(rerank_provider="nope"))


def test_a_provider_is_built_once_and_reused() -> None:
    """A local model takes seconds and gigabytes to load: never per call."""
    built: list[int] = []

    def _factory(_settings: Settings) -> Any:
        built.append(1)
        return _TextOnlyEmbedder()

    register_embedder("counted", _factory)
    settings = Settings(embedding_provider="counted")
    assert get_embedder(settings) is get_embedder(Settings(embedding_provider="counted"))
    embed_query("a", settings)
    embed_query("b", settings)
    assert built == [1]


def test_another_model_is_another_embedder() -> None:
    register_embedder("by_model", lambda _s: _TextOnlyEmbedder())
    a = get_embedder(Settings(embedding_provider="by_model", embedding_model="m1"))
    b = get_embedder(Settings(embedding_provider="by_model", embedding_model="m2"))
    assert a is not b


def test_a_registered_embedder_serves_documents_and_queries_differently() -> None:
    fake = _TextOnlyEmbedder()
    register_embedder("fake_text", lambda _s: fake)
    settings = Settings(embedding_provider="fake_text")

    embedded = embed_chunks([_chunk("c1"), _chunk("c2")], settings)
    assert [e.chunk.metadata.chunk_id for e in embedded] == ["c1", "c2"]
    assert all(e.vector[2] == 1.0 for e in embedded), "documents go through embed_documents"
    assert embed_query("où est la vanne", settings)[2] == 2.0, "a query goes through embed_queries"
    assert fake.queries == ["où est la vanne"]


# --- Text-only embedder and visual extracts ---


def test_a_text_only_embedder_embeds_a_visual_chunk_from_its_text(tmp_path: Any) -> None:
    """Never dropped, never sent as an image: found through its text."""
    image = tmp_path / "page.png"
    image.write_bytes(b"not read")
    fake = _TextOnlyEmbedder()
    chunks = [
        _chunk("t1"),
        _chunk("p1", "image_page", str(image)),
        _chunk("m1", "mixed", str(image)),
    ]
    embedded = embed_chunks(chunks, Settings(), embedder=fake)
    assert [e.chunk.metadata.chunk_id for e in embedded] == ["t1", "p1", "m1"]
    assert len(fake.documents) == 3


def test_the_explicit_embedder_wins_over_the_settings() -> None:
    fake = _TextOnlyEmbedder()
    assert embed_query("q", Settings(embedding_provider="nope"), embedder=fake)[2] == 2.0


# --- Local provider (sentence-transformers), through a fake model ---


class _FakeSentenceTransformer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str], bool]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode_document(self, texts: list[str], *, normalize_embeddings: bool) -> list[Any]:
        self.calls.append(("document", texts, normalize_embeddings))
        return [[1, 0, 0, 0] for _ in texts]

    def encode_query(self, texts: list[str], *, normalize_embeddings: bool) -> list[Any]:
        self.calls.append(("query", texts, normalize_embeddings))
        return [[0, 1, 0, 0] for _ in texts]


def test_the_local_embedder_uses_the_query_and_document_entry_points() -> None:
    """The e5 family is trained with "query: " / "passage: " prefixes that only
    `encode_query` / `encode_document` apply; plain `encode` would be silently
    worse on those models."""
    model = _FakeSentenceTransformer()
    embedder = LocalEmbedder(Settings(embedding_model="org/some-model"), model=model)
    assert embedder.identity == "local:org/some-model:4"
    assert embedder.dimensions == 4
    assert embedder.multimodal is False
    assert embedder.embed_documents(["a"]) == [[1.0, 0.0, 0.0, 0.0]]
    assert embedder.embed_queries(["b"]) == [[0.0, 1.0, 0.0, 0.0]]
    assert model.calls == [("document", ["a"], True), ("query", ["b"], True)]
    with pytest.raises(ProviderError, match="text-only"):
        embedder.embed_page("t", "data:image/png;base64,AAAA")


class _FakeCrossEncoder:
    def rank(self, query: str, documents: list[str], top_k: int) -> list[dict[str, Any]]:
        scored = sorted(
            ({"corpus_id": i, "score": float(query in d)} for i, d in enumerate(documents)),
            key=lambda r: -r["score"],
        )
        return scored[:top_k]


def test_the_local_reranker_reorders_hits() -> None:
    hits = [
        SearchHit(chunk_id="a", score=0.9, payload={"text": "rien à voir"}),
        SearchHit(chunk_id="b", score=0.1, payload={"text": "couple de serrage 12 Nm"}),
        SearchHit(chunk_id="c", score=0.5, payload={"text": "autre"}),
    ]
    reranker = LocalReranker(Settings(rerank_model="org/ce"), model=_FakeCrossEncoder())
    assert reranker.identity == "local:org/ce"
    out = rerank_hits("serrage", hits, Settings(), top_n=2, reranker=reranker)
    assert [h.chunk_id for h in out] == ["b", "a"]
    assert out[0].score == 1.0
    assert out[0].payload == hits[1].payload


# --- OpenAI-compatible embeddings, through a fake transport ---


def _server(seen: list[dict[str, Any]], *, shuffle: bool = False) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"url": str(request.url), "auth": request.headers.get("authorization"), **body})
        data = [
            {"index": i, "embedding": [float(len(text)), float(i)]}
            for i, text in enumerate(body["input"])
        ]
        if shuffle:
            data.reverse()
        return httpx.Response(200, json={"data": data})

    return httpx.MockTransport(handler)


def _http_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "embedding_provider": "openai_compatible",
        "embedding_base_url": "http://localhost:11434/v1/",
        "embedding_model": "bge-m3",
    }
    base.update(overrides)
    return Settings(**base)


def test_the_http_embedder_posts_to_the_embeddings_route() -> None:
    seen: list[dict[str, Any]] = []
    embedder = OpenAICompatibleEmbedder(_http_settings(), transport=_server(seen))
    assert embedder.embed_documents(["ab", "abcd"]) == [[2.0, 0.0], [4.0, 1.0]]
    assert seen[0]["url"] == "http://localhost:11434/v1/embeddings"
    assert seen[0]["model"] == "bge-m3"
    assert seen[0]["auth"] is None, "a local server needs no key: none must be sent"


def test_the_http_embedder_sends_the_key_when_there_is_one() -> None:
    seen: list[dict[str, Any]] = []
    settings = _http_settings(embedding_api_key=SecretStr("k-123"))
    OpenAICompatibleEmbedder(settings, transport=_server(seen)).embed_queries(["a"])
    assert seen[0]["auth"] == "Bearer k-123"


def test_the_http_embedder_restores_the_order_the_server_scrambled() -> None:
    """The route promises `index`, not the order of `data`. Trusting the order
    would attach each vector to another text, with no error."""
    seen: list[dict[str, Any]] = []
    embedder = OpenAICompatibleEmbedder(_http_settings(), transport=_server(seen, shuffle=True))
    assert embedder.embed_documents(["a", "abc", "ab"]) == [[1.0, 0.0], [3.0, 1.0], [2.0, 2.0]]


def test_the_http_embedder_applies_the_prefixes_to_the_right_side() -> None:
    seen: list[dict[str, Any]] = []
    settings = _http_settings(
        embedding_query_prefix="query: ", embedding_document_prefix="passage: "
    )
    embedder = OpenAICompatibleEmbedder(settings, transport=_server(seen))
    embedder.embed_documents(["vanne"])
    embedder.embed_queries(["vanne"])
    assert [s["input"] for s in seen] == [["passage: vanne"], ["query: vanne"]]


def test_the_http_embedder_asks_the_server_for_its_dimensions_once() -> None:
    seen: list[dict[str, Any]] = []
    embedder = OpenAICompatibleEmbedder(_http_settings(), transport=_server(seen))
    assert embedder.dimensions == 2
    assert embedder.identity == "openai_compatible:bge-m3:2"
    assert embedder.dimensions == 2
    assert len(seen) == 1


def test_declared_dimensions_cost_no_call() -> None:
    seen: list[dict[str, Any]] = []
    settings = _http_settings(embedding_dimensions=768)
    embedder = OpenAICompatibleEmbedder(settings, transport=_server(seen))
    assert embedder.identity == "openai_compatible:bge-m3:768"
    assert seen == []


def test_the_http_embedder_batches_large_inputs() -> None:
    seen: list[dict[str, Any]] = []
    embedder = OpenAICompatibleEmbedder(_http_settings(), transport=_server(seen))
    vectors = embedder.embed_documents([f"t{i:03d}" for i in range(70)])
    assert len(vectors) == 70
    assert [len(s["input"]) for s in seen] == [32, 32, 6]


def test_a_server_that_returns_too_few_vectors_is_refused() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    embedder = OpenAICompatibleEmbedder(_http_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderError, match="1 vectors for 2 texts"):
        embedder.embed_documents(["a", "b"])


def test_an_incomplete_http_configuration_says_what_is_missing() -> None:
    with pytest.raises(ProviderError, match=r"EMBEDDING_BASE_URL.*EMBEDDING_MODEL"):
        OpenAICompatibleEmbedder(_http_settings(embedding_base_url=""))
    with pytest.raises(ProviderError, match=r"EMBEDDING_BASE_URL.*EMBEDDING_MODEL"):
        OpenAICompatibleEmbedder(_http_settings(embedding_model=""))


# --- Coverage thresholds belong to the reranker they were calibrated on ---


def _hits(*scores: float) -> list[SearchHit]:
    return [
        SearchHit(chunk_id=f"c{i}", score=s, payload={"document_filename": "a.pdf"})
        for i, s in enumerate(scores)
    ]


def test_only_the_default_reranker_is_calibrated() -> None:
    assert reranker_is_calibrated(Settings()) is True
    assert reranker_is_calibrated(Settings(rerank_provider="local")) is False
    assert reranker_is_calibrated(Settings(rerank_provider="nope")) is False
    register_reranker("third_party", lambda _s: LocalReranker(_s, model=_FakeCrossEncoder()))
    assert reranker_is_calibrated(Settings(rerank_provider="third_party")) is False


def test_asking_whether_a_reranker_is_calibrated_loads_no_model() -> None:
    def _never(_settings: Settings) -> Any:
        raise AssertionError("the reranker must not be built to answer this")

    register_reranker("lazy", _never)
    assert reranker_is_calibrated(Settings(rerank_provider="lazy")) is False


def test_uncalibrated_scores_give_an_unknown_coverage_not_a_guess() -> None:
    settings = Settings(rerank_provider="local")
    calibrated = assess_coverage(_hits(0.9, 0.8), settings)
    assert calibrated.level == "HIGH"
    unknown = assess_coverage(_hits(0.9, 0.8), settings, scores_calibrated=False)
    assert unknown.level == "UNKNOWN"
    assert "local" in unknown.reason
    assert unknown.top_score == 0.9


def test_a_degraded_rerank_keeps_its_own_reason() -> None:
    info = assess_coverage(
        _hits(0.03, 0.02), Settings(), rerank_degraded=True, scores_calibrated=False
    )
    assert info.level == "UNKNOWN"
    assert "reranker unavailable" in info.reason


# --- Retries ---


@pytest.mark.parametrize(("status", "attempts"), [(401, 1), (400, 1), (429, 4), (503, 4)])
def test_cohere_sends_again_only_what_may_pass(
    monkeypatch: pytest.MonkeyPatch, status: int, attempts: int
) -> None:
    from atlas_rag.providers.cohere import CohereEmbedder

    calls: list[int] = []

    class _Failure(Exception):
        status_code = status

    class _Client:
        def embed(self, **_kwargs: Any) -> Any:
            calls.append(1)
            raise _Failure("no")

    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _s: None)
    with pytest.raises(_Failure):
        CohereEmbedder(Settings(), client=_Client()).embed_queries(["flange"])
    assert len(calls) == attempts


def test_a_dropped_connection_is_transient_and_a_bad_value_is_not() -> None:
    import httpx

    from atlas_rag.providers.base import is_transient

    assert is_transient(httpx.ConnectError("down"))
    assert is_transient(TimeoutError())
    assert not is_transient(ValueError("bad input"))
