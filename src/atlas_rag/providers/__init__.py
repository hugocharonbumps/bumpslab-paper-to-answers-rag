"""Model providers: embeddings and rerank behind interfaces."""

from atlas_rag.providers.base import (
    Embedder,
    ProviderError,
    Reranker,
    clear_provider_cache,
    get_embedder,
    get_reranker,
    register_embedder,
    register_reranker,
    reranker_is_calibrated,
)

__all__ = [
    "Embedder",
    "ProviderError",
    "Reranker",
    "clear_provider_cache",
    "get_embedder",
    "get_reranker",
    "register_embedder",
    "register_reranker",
    "reranker_is_calibrated",
]
