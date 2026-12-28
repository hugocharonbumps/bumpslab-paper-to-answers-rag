"""The reranker, driven through a fake Cohere client."""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from atlas_rag.config.settings import Settings
from atlas_rag.retrieval import rerank_hits
from atlas_rag.storage import SearchHit


class _RerankResult:
    def __init__(self, index: int, relevance_score: float) -> None:
        self.index = index
        self.relevance_score = relevance_score


class _RerankResponse:
    def __init__(self, results: list[_RerankResult]) -> None:
        self.results = results


class _FakeCohereClient:
    """Records the rerank calls and returns a fixed ordering."""

    def __init__(self, ordering: list[tuple[int, float]]) -> None:
        self._ordering = ordering
        self.calls: list[dict[str, Any]] = []

    def rerank(self, **kwargs: Any) -> _RerankResponse:
        self.calls.append(kwargs)
        return _RerankResponse([_RerankResult(idx, score) for idx, score in self._ordering])


def _settings(top_k_reranked: int = 3) -> Settings:
    return Settings(
        cohere_api_key=SecretStr("fake"),
        cohere_rerank_model="rerank-v3.5",
        retrieval_top_k_reranked=top_k_reranked,
    )


def _hit(chunk_id: str, text: str, score: float = 0.5) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        score=score,
        payload={"text": text, "document_filename": "x.pdf", "page_number": 1},
    )


def test_rerank_reorders_and_truncates() -> None:
    """The reranker returns indices in their new order."""
    hits = [
        _hit("c0", "intro générale"),
        _hit("c1", "diamètre 20.09 mm"),
        _hit("c2", "bibliographie"),
        _hit("c3", "courant max 580 A"),
    ]
    # The fake ranks #1 (diameter) and #3 (current) first.
    fake = _FakeCohereClient(ordering=[(1, 0.92), (3, 0.71), (0, 0.12)])

    out = rerank_hits("quel est le diamètre", hits, _settings(top_k_reranked=3), client=fake)
    assert [h.chunk_id for h in out] == ["c1", "c3", "c0"]
    assert out[0].score == 0.92


def test_rerank_preserves_payload() -> None:
    hits = [_hit("c0", "foo bar"), _hit("c1", "baz")]
    fake = _FakeCohereClient(ordering=[(1, 0.9), (0, 0.1)])
    out = rerank_hits("baz", hits, _settings(), client=fake)
    assert out[0].payload["text"] == "baz"
    assert out[0].payload["document_filename"] == "x.pdf"


def test_rerank_call_uses_configured_model() -> None:
    hits = [_hit("c0", "x"), _hit("c1", "y")]
    fake = _FakeCohereClient(ordering=[(0, 0.9), (1, 0.5)])
    rerank_hits("q", hits, _settings(), client=fake)
    assert fake.calls[0]["model"] == "rerank-v3.5"
    assert fake.calls[0]["query"] == "q"
    assert fake.calls[0]["documents"] == ["x", "y"]


def test_rerank_top_n_caps_to_candidates_length() -> None:
    """A ``top_n`` above the number of candidates is capped to it."""
    hits = [_hit("c0", "a"), _hit("c1", "b")]
    fake = _FakeCohereClient(ordering=[(0, 0.9), (1, 0.5)])
    rerank_hits("q", hits, _settings(top_k_reranked=10), client=fake)
    assert fake.calls[0]["top_n"] == 2  # capped to len(hits)


def test_rerank_empty_input_returns_empty() -> None:
    fake = _FakeCohereClient(ordering=[])
    assert rerank_hits("q", [], _settings(), client=fake) == []
    assert fake.calls == []


def test_a_described_page_is_ranked_on_its_description_too() -> None:
    """The description is not served, yet a drawing must not lose its rank for it."""
    described = _hit("a", "")
    described.payload["vision_description"] = "Relay K3 wired to terminal X1."
    client = _FakeCohereClient([(0, 0.9), (1, 0.1)])
    rerank_hits("relay K3", [described, _hit("b", "Torque 24 Nm")], _settings(), client=client)
    assert client.calls[0]["documents"] == ["Relay K3 wired to terminal X1.", "Torque 24 Nm"]
