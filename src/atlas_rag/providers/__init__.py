"""Model providers: embeddings and rerank behind interfaces."""

from atlas_rag.providers.base import (
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_RERANK_PROVIDER,
    Embedder,
    ProviderError,
    Reranker,
    clear_provider_cache,
    embedder_names,
    get_embedder,
    get_reranker,
    register_embedder,
    register_reranker,
    reranker_is_calibrated,
    reranker_names,
)

__all__ = [
    "DEFAULT_EMBEDDING_PROVIDER",
    "DEFAULT_RERANK_PROVIDER",
    "Embedder",
    "ProviderError",
    "Reranker",
    "clear_provider_cache",
    "embedder_names",
    "get_embedder",
    "get_reranker",
    "register_embedder",
    "register_reranker",
    "reranker_is_calibrated",
    "reranker_names",
]
