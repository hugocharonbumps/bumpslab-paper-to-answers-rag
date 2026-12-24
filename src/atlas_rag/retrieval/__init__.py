"""Retrieval: search, rerank, coverage, and locating a quote on its page."""

from atlas_rag.retrieval.coverage import CoverageInfo, CoverageLevel, assess_coverage
from atlas_rag.retrieval.pipeline import RetrievalResult, dedupe_by_text, retrieve
from atlas_rag.retrieval.reranker import RerankError, rerank_hits

__all__ = [
    "CoverageInfo",
    "CoverageLevel",
    "RerankError",
    "RetrievalResult",
    "assess_coverage",
    "dedupe_by_text",
    "rerank_hits",
    "retrieve",
]
