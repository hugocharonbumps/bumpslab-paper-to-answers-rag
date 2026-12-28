"""Retrieval: search mode, deduplication, rerank fallback and coverage."""

from __future__ import annotations

from typing import Any

import pytest

from atlas_rag.config.settings import Settings
from atlas_rag.ingestion.sparse import HashedBM25
from atlas_rag.retrieval import pipeline as pipeline_module
from atlas_rag.retrieval.pipeline import dedupe_by_text, retrieve
from atlas_rag.retrieval.reranker import RerankError
from atlas_rag.storage import SearchHit


def _hit(chunk_id: str, text: str | None, score: float = 0.03) -> SearchHit:
    payload: dict[str, Any] = {"document_filename": f"{chunk_id}.pdf"}
    if text is not None:
        payload["text"] = text
    return SearchHit(chunk_id=chunk_id, score=score, payload=payload)


class FakeStore:
    """A store that returns fixed hits and records how it was queried."""

    def __init__(self, hits: list[SearchHit], *, with_sparse: bool = False) -> None:
        self.hits = hits
        self.with_sparse = with_sparse
        self.calls: list[dict[str, Any]] = []

    def search(
        self, query_vector: list[float], top_k: int = 20, filters: Any = None
    ) -> list[SearchHit]:
        assert query_vector
        self.calls.append({"mode": "dense", "top_k": top_k, "filters": filters})
        return self.hits[:top_k]

    def hybrid_search(
        self, *, dense_vector: list[float], sparse_vector: Any, top_k: int, filters: Any = None
    ) -> list[SearchHit]:
        assert dense_vector
        self.calls.append(
            {"mode": "hybrid", "top_k": top_k, "filters": filters, "sparse": sparse_vector}
        )
        return self.hits[:top_k]


def _embed(_query: str, settings: Settings) -> list[float]:
    return [0.1] * settings.cohere_embed_dimensions


def _rerank_down(*_args: Any, **_kwargs: Any) -> list[SearchHit]:
    raise RerankError("simulated outage")


def _rerank_high(_query: str, hits: list[SearchHit], *_args: Any, **kwargs: Any) -> list[SearchHit]:
    scored = [SearchHit(chunk_id=h.chunk_id, score=0.93, payload=h.payload) for h in hits]
    return scored[: kwargs.get("top_n", len(scored))]


def _retrieve(store: FakeStore, **kwargs: Any) -> Any:
    kwargs.setdefault("settings", Settings())
    return retrieve("flange torque?", store=store, embed_query_fn=_embed, **kwargs)


TWO_HITS = [_hit("a", "first"), _hit("b", "second")]


# ── Search mode ──────────────────────────────────────────────────────


def test_without_a_sparse_encoder_the_search_is_dense() -> None:
    store = FakeStore(TWO_HITS, with_sparse=True)
    result = _retrieve(store, use_rerank=False)
    assert [call["mode"] for call in store.calls] == ["dense"]
    assert result.used_hybrid is False


def test_with_a_sparse_encoder_and_a_sparse_collection_the_search_is_hybrid() -> None:
    store = FakeStore(TWO_HITS, with_sparse=True)
    result = _retrieve(store, use_rerank=False, sparse_encoder=HashedBM25())
    (call,) = store.calls
    assert call["mode"] == "hybrid"
    expected = HashedBM25().encode("flange torque?")
    assert call["sparse"] == (expected.indices, expected.values)
    assert result.used_hybrid is True


def test_a_collection_without_sparse_vectors_is_searched_dense() -> None:
    store = FakeStore(TWO_HITS, with_sparse=False)
    _retrieve(store, use_rerank=False, sparse_encoder=HashedBM25())
    assert store.calls[0]["mode"] == "dense"


def test_widths_and_filters_reach_the_store() -> None:
    store = FakeStore([_hit(str(i), f"text {i}") for i in range(10)])
    result = _retrieve(store, use_rerank=False, top_k=6, top_n=2, filters={"doc_slug": "pump"})
    assert store.calls[0]["top_k"] == 6
    assert store.calls[0]["filters"] == {"doc_slug": "pump"}
    assert [hit.chunk_id for hit in result.hits] == ["0", "1"]
    assert len(result.candidates) == 6


def test_widths_default_to_the_settings() -> None:
    settings = Settings(retrieval_top_k_initial=4, retrieval_top_k_reranked=3)
    store = FakeStore([_hit(str(i), f"text {i}") for i in range(10)])
    result = _retrieve(store, use_rerank=False, settings=settings)
    assert store.calls[0]["top_k"] == 4 and store.calls[0]["filters"] is None
    assert len(result.hits) == 3


# ── Deduplication ────────────────────────────────────────────────────


def test_copies_of_a_text_keep_one_place_the_best_ranked() -> None:
    table = "| Part | Qty |\n|---|---|\n| Bolt | 4 |"
    kept, dropped = dedupe_by_text([_hit("a", table), _hit("b", table), _hit("c", "other")])
    assert [hit.chunk_id for hit in kept] == ["a", "c"]
    assert dropped == 1


def test_whitespace_alone_does_not_make_a_text_different() -> None:
    kept, dropped = dedupe_by_text([_hit("a", "torque  24 Nm"), _hit("b", "torque\n24 Nm")])
    assert [hit.chunk_id for hit in kept] == ["a"] and dropped == 1


def test_case_and_punctuation_do_make_a_text_different() -> None:
    kept, dropped = dedupe_by_text([_hit("a", "Torque 24 Nm"), _hit("b", "torque 24 Nm.")])
    assert len(kept) == 2 and dropped == 0


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_hits_without_text_are_never_merged(empty: str | None) -> None:
    kept, dropped = dedupe_by_text([_hit("a", empty), _hit("b", empty)])
    assert len(kept) == 2 and dropped == 0


def test_the_places_freed_by_duplicates_go_to_other_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_high)
    copies = [_hit(f"copy-{i}", "same table") for i in range(3)]
    others = [_hit(f"other-{i}", f"text {i}") for i in range(3)]
    result = _retrieve(FakeStore([*copies, *others]), top_n=3)
    assert [hit.chunk_id for hit in result.hits] == ["copy-0", "other-0", "other-1"]


# ── Rerank and coverage ──────────────────────────────────────────────


def test_a_reranker_outage_keeps_the_search_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_down)
    result = _retrieve(FakeStore(TWO_HITS))
    assert [hit.chunk_id for hit in result.hits] == ["a", "b"]
    assert result.rerank_degraded is True and result.used_rerank is False
    assert "rerank_s" in result.timings


def test_after_an_outage_coverage_is_unknown_not_low(monkeypatch: pytest.MonkeyPatch) -> None:
    # Search scores are not on the scale the thresholds are set for.
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_down)
    coverage = _retrieve(FakeStore(TWO_HITS)).coverage
    assert coverage.level == "UNKNOWN"


def test_skipping_rerank_is_not_an_outage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_down)
    result = _retrieve(FakeStore(TWO_HITS), use_rerank=False)
    assert result.rerank_degraded is False and result.used_rerank is False
    # Search scores are not rerank scores: no level is claimed, HIGH least of all.
    assert result.coverage.level == "UNKNOWN"
    assert "no rerank" in result.coverage.reason


def test_the_query_is_normalised_for_every_caller() -> None:
    """HTTP, the CLI and ``atlas evaluate`` search the way the MCP tool does."""
    seen: list[str] = []

    def embed(query: str, settings: Settings) -> list[float]:
        seen.append(query)
        return [0.1] * settings.cohere_embed_dimensions

    store = FakeStore(TWO_HITS, with_sparse=True)
    retrieve(
        "10\u201320\u00a0kV AB\u00ad12",
        settings=Settings(),
        store=store,
        sparse_encoder=HashedBM25(),
        embed_query_fn=embed,
        use_rerank=False,
    )
    assert seen == ["10-20 kV AB-12"]
    expected = HashedBM25().encode("10-20 kV AB-12")
    assert store.calls[0]["sparse"] == (expected.indices, expected.values)


def test_a_search_without_rerank_never_claims_a_strong_match() -> None:
    """The best hit of a fused search scores 0.5: that is not a HIGH coverage."""
    hits = [_hit("a", "first", score=0.5), _hit("b", "second", score=0.33)]
    result = _retrieve(FakeStore(hits), settings=Settings(rerank_provider="none"), use_rerank=False)
    assert result.coverage.level == "UNKNOWN"


def test_the_default_reranker_gives_a_calibrated_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_high)
    result = _retrieve(FakeStore(TWO_HITS), settings=Settings(rerank_provider="cohere"))
    assert result.used_rerank is True
    assert result.coverage.level == "HIGH"


def test_another_reranker_gives_an_unknown_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    # The thresholds were set on the default reranker's scores only.
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_high)
    result = _retrieve(FakeStore(TWO_HITS), settings=Settings(rerank_provider="local"))
    assert result.used_rerank is True and result.rerank_degraded is False
    assert result.coverage.level == "UNKNOWN"
    assert "local" in result.coverage.reason


def test_no_candidate_means_no_rerank_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_down)
    result = _retrieve(FakeStore([]))
    assert result.hits == [] and result.rerank_degraded is False


def test_the_summary_reports_the_path_taken(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline_module, "rerank_hits", _rerank_high)
    summary = _retrieve(FakeStore(TWO_HITS)).summary()
    assert summary["coverage"] == "HIGH" and summary["rerank"] is True
    assert summary["hybrid"] is False and summary["rerank_degraded"] is False
    assert set(summary["timings_s"]) == {"embed_s", "search_s", "rerank_s"}
