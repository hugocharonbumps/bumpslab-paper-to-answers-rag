"""Coverage levels computed from score distributions."""

from __future__ import annotations

from atlas_rag.config.settings import Settings
from atlas_rag.retrieval import assess_coverage
from atlas_rag.storage import SearchHit


def _hit(score: float, doc: str = "x.pdf") -> SearchHit:
    return SearchHit(
        chunk_id=f"c-{score}",
        score=score,
        payload={"document_filename": doc, "page_number": 1, "text": "..."},
    )


def _settings() -> Settings:
    return Settings(coverage_high_threshold=0.50, coverage_medium_threshold=0.25)


def test_no_hits_is_low() -> None:
    info = assess_coverage([], _settings())
    assert info.level == "LOW"
    assert info.n_hits == 0
    assert info.distinct_docs == 0


def test_high_coverage() -> None:
    hits = [_hit(0.92), _hit(0.78), _hit(0.65)]
    info = assess_coverage(hits, _settings())
    assert info.level == "HIGH"
    assert info.top_score == 0.92
    assert info.is_low is False


def test_medium_coverage() -> None:
    hits = [_hit(0.42), _hit(0.30), _hit(0.20)]
    info = assess_coverage(hits, _settings())
    assert info.level == "MEDIUM"


def test_low_coverage() -> None:
    hits = [_hit(0.18), _hit(0.12), _hit(0.05)]
    info = assess_coverage(hits, _settings())
    assert info.level == "LOW"
    assert info.is_low is True
    assert "no strong match" in info.reason


def test_distinct_docs_counted() -> None:
    hits = [_hit(0.6, "a.pdf"), _hit(0.5, "b.pdf"), _hit(0.4, "a.pdf")]
    info = assess_coverage(hits, _settings())
    assert info.distinct_docs == 2


def test_threshold_boundary_is_inclusive_high() -> None:
    hits = [_hit(0.50)]
    info = assess_coverage(hits, _settings())
    assert info.level == "HIGH"


def test_threshold_boundary_is_inclusive_medium() -> None:
    hits = [_hit(0.25)]
    info = assess_coverage(hits, _settings())
    assert info.level == "MEDIUM"


def test_rerank_degraded_is_unknown_whatever_the_score() -> None:
    """Raw search scores are not on the scale of the thresholds."""
    hits = [_hit(0.92), _hit(0.03)]
    info = assess_coverage(hits, _settings(), rerank_degraded=True)
    assert info.level == "UNKNOWN"
    assert info.is_low is False
    assert info.is_high is False
    assert info.is_unknown is True
    # The score is still reported.
    assert info.top_score == 0.92


def test_rerank_degraded_no_hits_is_still_low() -> None:
    """No hits is LOW on any score scale."""
    info = assess_coverage([], _settings(), rerank_degraded=True)
    assert info.level == "LOW"


def test_rerank_degraded_defaults_to_false() -> None:
    hits = [_hit(0.92)]
    info = assess_coverage(hits, _settings())
    assert info.level == "HIGH"
    assert info.is_unknown is False
