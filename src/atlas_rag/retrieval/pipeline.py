"""Retrieval: hybrid search, deduplication, rerank, coverage.

One call to :func:`retrieve` runs, in order:

1. **Search.** The query is embedded and sent to the store. When the
   collection holds sparse vectors and a sparse encoder is given, the dense and
   keyword rankings are fused by the store (hybrid search); otherwise the
   search is dense only.
2. **Deduplication.** Candidates carrying the same text keep a single place,
   so a passage filed in several documents does not fill the result.
3. **Rerank.** A cross-encoder reorders the candidates and the best ``top_n``
   are kept. If the reranker is unavailable the search order is kept and the
   result is flagged ``rerank_degraded``.
4. **Coverage.** The score distribution of the hits is summarised as a
   confidence level the caller can show or act on.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from atlas_rag.providers import reranker_is_calibrated
from atlas_rag.retrieval.coverage import CoverageInfo, assess_coverage
from atlas_rag.retrieval.reranker import RerankError, rerank_hits
from atlas_rag.utils.logging import get_logger
from atlas_rag.utils.text import normalize_text

if TYPE_CHECKING:
    from collections.abc import Callable

    from atlas_rag.config import Settings
    from atlas_rag.ingestion.sparse import SparseEncoder
    from atlas_rag.storage import QdrantStore, SearchHit, TenantScopedStore

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """What one retrieval produced, and how."""

    query: str
    #: Search results after deduplication, before rerank.
    candidates: list[SearchHit] = field(default_factory=list)
    #: The ``top_n`` extracts to hand to the caller, best first.
    hits: list[SearchHit] = field(default_factory=list)
    coverage: CoverageInfo | None = None
    used_hybrid: bool = False
    used_rerank: bool = False
    #: The reranker was asked and failed: ``hits`` are in search order.
    rerank_degraded: bool = False
    #: Seconds spent per stage (``embed_s``, ``search_s``, ``rerank_s``).
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def total_time_s(self) -> float:
        """Seconds spent across all stages."""
        return round(sum(self.timings.values()), 3)

    def summary(self) -> dict[str, Any]:
        """A compact, serialisable view of the path taken, for logs."""
        return {
            "coverage": self.coverage.level if self.coverage else None,
            "hybrid": self.used_hybrid,
            "rerank": self.used_rerank,
            "rerank_degraded": self.rerank_degraded,
            "timings_s": {name: round(value, 3) for name, value in self.timings.items()},
            "total_s": self.total_time_s,
        }


def retrieve(
    query: str,
    *,
    settings: Settings,
    store: QdrantStore | TenantScopedStore,
    sparse_encoder: SparseEncoder | None = None,
    use_rerank: bool = True,
    top_k: int | None = None,
    top_n: int | None = None,
    filters: dict[str, Any] | None = None,
    embed_query_fn: Callable[[str, Settings], list[float]] | None = None,
) -> RetrievalResult:
    """Find the extracts of the corpus that best answer ``query``.

    Args:
        query: The question, in any language.
        settings: Application settings.
        store: Where to search. Pass a tenant-scoped store whenever the
            collection is shared between tenants: an unscoped store reads all
            of it.
        sparse_encoder: Encodes the query for keyword search. ``None`` makes
            the search dense only.
        use_rerank: Rerank the candidates. ``False`` keeps the search order.
        top_k: Candidates to fetch. Defaults to
            ``settings.retrieval_top_k_initial``.
        top_n: Extracts to return. Defaults to
            ``settings.retrieval_top_k_reranked``.
        filters: Exact-match conditions on the payload, ``{field: value}``.
        embed_query_fn: Replaces the configured embedder, for tests.

    Returns:
        The hits with the candidates, the coverage and the timings.
    """
    if embed_query_fn is None:
        from atlas_rag.ingestion import embed_query

        embed_query_fn = embed_query

    # The same normalisation as at ingestion, for every caller: a query and an
    # extract must agree on soft hyphens, no-break spaces and en dashes.
    query = normalize_text(query)
    top_k = top_k or settings.retrieval_top_k_initial
    top_n = top_n or settings.retrieval_top_k_reranked
    timings: dict[str, float] = {}

    started = time.perf_counter()
    vector = embed_query_fn(query, settings)
    timings["embed_s"] = time.perf_counter() - started

    sparse_vector = None
    if sparse_encoder is not None and store.with_sparse:
        from atlas_rag.ingestion import embed_query_sparse

        sparse_vector = embed_query_sparse(query, sparse_encoder)

    started = time.perf_counter()
    if sparse_vector is not None:
        found = store.hybrid_search(
            dense_vector=vector,
            sparse_vector=sparse_vector,
            top_k=top_k,
            filters=filters or None,
        )
    else:
        found = store.search(vector, top_k=top_k, filters=filters or None)
    timings["search_s"] = time.perf_counter() - started

    candidates, dropped = dedupe_by_text(found)
    if dropped:
        logger.bind(dropped=dropped, kept=len(candidates)).info("retrieve_deduped_candidates")

    hits, used_rerank, degraded = _rerank(query, candidates, settings, top_n, use_rerank, timings)
    coverage = assess_coverage(
        hits,
        settings,
        rerank_degraded=degraded,
        scores_calibrated=reranker_is_calibrated(settings),
        reranked=used_rerank,
    )

    result = RetrievalResult(
        query=query,
        candidates=candidates,
        hits=hits,
        coverage=coverage,
        used_hybrid=sparse_vector is not None,
        used_rerank=used_rerank,
        rerank_degraded=degraded,
        timings=timings,
    )
    logger.bind(candidates=len(candidates), hits=len(hits), **result.summary()).info(
        "retrieve_done"
    )
    return result


def dedupe_by_text(candidates: list[SearchHit]) -> tuple[list[SearchHit], int]:
    """Keep the best-ranked candidate of each distinct text.

    Two candidates are the same text when they differ only by whitespace. Case
    and punctuation are compared as they are: passages that differ by more than
    layout may say different things. A candidate without text is never a
    duplicate, since it may stand for an image.

    This runs before rerank, so the places freed are filled by other content
    and the reranker does not score the same text twice.

    Returns:
        The candidates kept, in their original order, and how many were dropped.
    """
    seen: set[str] = set()
    kept: list[SearchHit] = []
    for hit in candidates:
        text = " ".join((hit.payload.get("text") or "").split())
        if text and text in seen:
            continue
        if text:
            seen.add(text)
        kept.append(hit)
    return kept, len(candidates) - len(kept)


def _rerank(
    query: str,
    candidates: list[SearchHit],
    settings: Settings,
    top_n: int,
    use_rerank: bool,
    timings: dict[str, float],
) -> tuple[list[SearchHit], bool, bool]:
    """Rerank ``candidates``, or keep the search order if the reranker fails.

    Returns:
        ``(hits, used_rerank, degraded)``. ``degraded`` is true only when the
        reranker was asked and failed, never when the caller skipped it.
    """
    if not (use_rerank and candidates):
        return candidates[:top_n], False, False
    started = time.perf_counter()
    try:
        hits = rerank_hits(query, candidates, settings, top_n=top_n)
    except RerankError as exc:
        logger.bind(candidates=len(candidates), top_n=top_n).warning(
            "rerank_unavailable_search_order_kept", error=str(exc)
        )
        return candidates[:top_n], False, True
    finally:
        timings["rerank_s"] = time.perf_counter() - started
    return hits, True, False
