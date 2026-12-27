"""Retrieval coverage: how confident a retrieval was.

The rerank scores of the returned hits are summarised as a level, against two
thresholds from the settings. HIGH is a direct match, MEDIUM is on topic but
partial, and LOW means no strong match: the caller should consider refusing to
answer or asking for a more precise question. UNKNOWN means the scores are not
on the scale the thresholds were set for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from atlas_rag.config import Settings
    from atlas_rag.storage import SearchHit

CoverageLevel = Literal["HIGH", "MEDIUM", "LOW", "UNKNOWN"]


@dataclass
class CoverageInfo:
    """Coverage of one retrieval."""

    level: CoverageLevel
    top_score: float
    n_hits: int
    distinct_docs: int
    reason: str


def assess_coverage(
    hits: list[SearchHit],
    settings: Settings,
    *,
    rerank_degraded: bool = False,
    scores_calibrated: bool = True,
    reranked: bool = True,
) -> CoverageInfo:
    """Compute the coverage level of a list of reranked hits.

    Args:
        hits: The hits to assess, in any order.
        settings: Provides the HIGH and MEDIUM thresholds.
        rerank_degraded: The reranker was asked and failed, so ``hits`` carry
            raw search scores. The thresholds do not apply to them and the
            level is UNKNOWN.
        scores_calibrated: False when the hits were scored by a reranker the
            thresholds were not set for. The level is UNKNOWN as well.
        reranked: False when no reranker was asked. ``hits`` carry raw search
            scores, as after a failure, and the level is UNKNOWN.

    Returns:
        The coverage. LOW when there are no hits.
    """
    if not hits:
        return CoverageInfo(
            level="LOW",
            top_score=0.0,
            n_hits=0,
            distinct_docs=0,
            reason="no hits returned",
        )

    scores = sorted([h.score for h in hits], reverse=True)
    top = scores[0]
    docs = {h.payload.get("document_filename") for h in hits}

    if not reranked and not rerank_degraded:
        # The best hit of a fused search scores 0.5 or more whatever the
        # question: read against the thresholds, every search would be HIGH.
        return CoverageInfo(
            level="UNKNOWN",
            top_score=round(top, 4),
            n_hits=len(hits),
            distinct_docs=len(docs),
            reason=(
                "no rerank: the scores are search scores, which the coverage "
                "thresholds do not apply to"
            ),
        )

    if not scores_calibrated and not rerank_degraded:
        # The thresholds were set on one reranker's score distribution; they
        # mean nothing on another's.
        return CoverageInfo(
            level="UNKNOWN",
            top_score=round(top, 4),
            n_hits=len(hits),
            distinct_docs=len(docs),
            reason=(
                f"reranker '{settings.rerank_provider}' has no calibrated coverage "
                "thresholds — HIGH/MEDIUM/LOW don't apply to its scores"
            ),
        )

    if rerank_degraded:
        return CoverageInfo(
            level="UNKNOWN",
            top_score=round(top, 4),
            n_hits=len(hits),
            distinct_docs=len(docs),
            reason=(
                "reranker unavailable: the scores are search scores, which the "
                "coverage thresholds do not apply to"
            ),
        )

    high = settings.coverage_high_threshold
    medium = settings.coverage_medium_threshold

    if top >= high:
        level: CoverageLevel = "HIGH"
        reason = f"top score {top:.3f} ≥ {high} (strong match)"
    elif top >= medium:
        level = "MEDIUM"
        reason = (
            f"top score {top:.3f} between {medium}-{high} (on-topic but partial or paraphrased)"
        )
    else:
        level = "LOW"
        reason = (
            f"top score {top:.3f} < {medium} "
            "(no strong match — likely off-corpus or under-specified query)"
        )

    return CoverageInfo(
        level=level,
        top_score=round(top, 4),
        n_hits=len(hits),
        distinct_docs=len(docs),
        reason=reason,
    )
