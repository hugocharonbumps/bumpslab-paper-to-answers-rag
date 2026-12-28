"""Rerank search candidates with the configured reranker.

A cross-encoder scores each ``(query, document)`` pair jointly, reorders the
candidates and keeps the best ``top_n``. Its scores are not comparable to the
similarity scores of the vector search.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atlas_rag.providers import ProviderError, Reranker, get_reranker
from atlas_rag.storage import SearchHit
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.config import Settings

logger = get_logger(__name__)


class RerankError(RuntimeError):
    """The reranker failed, after its own retries."""


def _ranked_text(payload: dict[str, Any]) -> str:
    """The text a hit is ranked on: what is served, then the vision description.

    The description is ranked on and not served, so a drawing found by its
    description is not dropped at rerank for having no text.
    """
    parts = (payload.get("text"), payload.get("vision_description"))
    return "\n\n".join(str(part) for part in parts if part)


def rerank_hits(
    query: str,
    hits: list[SearchHit],
    settings: Settings,
    top_n: int | None = None,
    client: Any | None = None,
    *,
    reranker: Reranker | None = None,
) -> list[SearchHit]:
    """Return ``hits`` reordered by relevance to ``query`` and cut to ``top_n``.

    Args:
        query: The user question.
        hits: Candidate hits. The reranker reads their text and, for a page
            a vision model described, that description.
        settings: Selects the reranker and the default ``top_n``.
        top_n: Number of hits kept. Defaults to
            ``settings.retrieval_top_k_reranked``.
        client: Optional Cohere client; forces the Cohere reranker.
        reranker: Optional reranker; wins over ``client`` and the settings.

    Raises:
        RerankError: The reranker could not be built or its call failed.
    """
    if not hits:
        return []

    top_n = top_n or settings.retrieval_top_k_reranked

    try:
        if reranker is None and client is not None:
            from atlas_rag.providers.cohere import CohereReranker

            reranker = CohereReranker(settings, client=client)
        reranker = reranker or get_reranker(settings)
    except ProviderError as exc:
        raise RerankError(str(exc)) from exc

    documents = [_ranked_text(h.payload) for h in hits]

    log = logger.bind(reranker=reranker.identity, candidates=len(hits))
    log.info("rerank_start", query_len=len(query), top_n=top_n)
    try:
        results = reranker.rerank(query, documents, min(top_n, len(documents)))
    except Exception as exc:
        raise RerankError(f"rerank failed ({reranker.identity}): {exc}") from exc

    reranked: list[SearchHit] = []
    for index, score in results:
        original = hits[index]
        reranked.append(
            SearchHit(chunk_id=original.chunk_id, score=score, payload=original.payload)
        )

    log.info("rerank_done", returned=len(reranked))
    return reranked
