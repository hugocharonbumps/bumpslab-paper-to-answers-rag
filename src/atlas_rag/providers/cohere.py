"""Cohere: Embed v4 (text and page images in one space) and Rerank v3.5.

The default. Embed v4 is the only embedder here that reads a page image: with
any other, a drawing is found through its vision description, not its pixels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from atlas_rag.providers.base import (
    ProviderError,
    is_transient,
    register_embedder,
    register_reranker,
)

if TYPE_CHECKING:
    from atlas_rag.config import Settings

_retry = retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1.5, min=1, max=20),
    retry=retry_if_exception(is_transient),
    reraise=True,
)


def _client(settings: Settings) -> Any:
    import cohere

    api_key = settings.cohere_api_key.get_secret_value()
    if not api_key:
        raise ProviderError(
            "COHERE_API_KEY is empty — set it, or choose another provider "
            "(EMBEDDING_PROVIDER / RERANK_PROVIDER)."
        )
    return cohere.ClientV2(api_key=api_key)


class CohereEmbedder:
    """Cohere Embed: text, and the page image itself for visual pages."""

    multimodal = True

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._client = client if client is not None else _client(settings)
        self._model = settings.cohere_embed_model
        self._dimensions = settings.cohere_embed_dimensions
        #: Embed v4 takes at most 96 texts per call.
        self._batch_size = settings.cohere_embed_batch_size
        self.identity = f"cohere:{self._model}:{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @_retry
    def _embed(self, input_type: str, **inputs: Any) -> list[list[float]]:
        response = self._client.embed(
            model=self._model,
            input_type=input_type,
            output_dimension=self._dimensions,
            embedding_types=["float"],
            **inputs,
        )
        embeddings: Any = response.embeddings  # cohere union type lacks .float in stubs
        return [list(vector) for vector in embeddings.float]

    def _batched(self, texts: list[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            out.extend(self._embed(input_type, texts=texts[start : start + self._batch_size]))
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._batched(texts, "search_document")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._batched(texts, "search_query")

    def embed_page(self, text: str, image_data_url: str) -> list[float]:
        content = [
            {"type": "text", "text": text or " "},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]
        return self._embed("search_document", inputs=[{"content": content}])[0]


class CohereReranker:
    """Cohere Rerank."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self._client = client if client is not None else _client(settings)
        self._model = settings.cohere_rerank_model
        self.identity = f"cohere:{self._model}"

    @_retry
    def _call(self, query: str, documents: list[str], top_n: int) -> Any:
        return self._client.rerank(model=self._model, query=query, documents=documents, top_n=top_n)

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        response = self._call(query, documents, top_n)
        return [(int(r.index), float(r.relevance_score)) for r in response.results]


register_embedder("cohere", CohereEmbedder)
#: The coverage thresholds in the settings were calibrated on Rerank v3.5 scores.
register_reranker("cohere", CohereReranker, calibrated=True)
