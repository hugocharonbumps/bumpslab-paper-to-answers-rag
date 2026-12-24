"""Embeddings from any server that speaks the OpenAI ``/embeddings`` route.

That is most of them: Ollama, vLLM, llama.cpp, LM Studio, Text Embeddings
Inference, and hosted APIs (OpenAI, Mistral...). The model runs
wherever the server runs — on the same machine for a fully local install.

There is no rerank counterpart here: rerank has no route the servers agree on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx

from atlas_rag.providers.base import ProviderError, register_embedder

if TYPE_CHECKING:
    from atlas_rag.config import Settings

_TIMEOUT_S = 120.0
#: Small on purpose: a local server on CPU chokes on a 96-text request.
_BATCH_SIZE = 32


class OpenAICompatibleEmbedder:
    """Embeddings from any server with the OpenAI ``/embeddings`` route. Text only."""

    multimodal = False

    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        if not settings.embedding_base_url or not settings.embedding_model:
            raise ProviderError(
                "EMBEDDING_PROVIDER=openai_compatible needs EMBEDDING_BASE_URL "
                "(for instance http://localhost:11434/v1) and EMBEDDING_MODEL."
            )
        self._url = settings.embedding_base_url.rstrip("/") + "/embeddings"
        self._model = settings.embedding_model
        self._query_prefix = settings.embedding_query_prefix
        self._document_prefix = settings.embedding_document_prefix
        api_key = settings.embedding_api_key.get_secret_value()
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
            timeout=_TIMEOUT_S,
            transport=transport,
        )
        self._dimensions = settings.embedding_dimensions
        self._identity: str | None = None

    @property
    def dimensions(self) -> int:
        """Size of the vectors, asked from the server when not set."""
        if not self._dimensions:
            # Not declared: ask the server once. A wrong guess here would
            # create a collection of the wrong size.
            self._dimensions = len(self._embed(["dimension probe"])[0])
        return self._dimensions

    @property
    def identity(self) -> str:
        """What a collection records to refuse another embedder: provider, model, size."""
        if self._identity is None:
            self._identity = f"openai_compatible:{self._model}:{self.dimensions}"
        return self._identity

    def _embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = texts[start : start + _BATCH_SIZE]
            response = self._client.post(self._url, json={"model": self._model, "input": batch})
            response.raise_for_status()
            data: list[dict[str, Any]] = response.json()["data"]
            if len(data) != len(batch):
                raise ProviderError(
                    f"{self._url} returned {len(data)} vectors for {len(batch)} texts"
                )
            # The route does not promise the order of `data`; `index` does.
            data.sort(key=lambda item: int(item["index"]))
            out.extend([float(x) for x in item["embedding"]] for item in data)
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._document_prefix + text for text in texts])

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self._query_prefix + text for text in texts])

    def embed_page(self, text: str, image_data_url: str) -> list[float]:  # noqa: ARG002
        raise ProviderError("this embedder is text-only: it cannot embed a page image")


register_embedder("openai_compatible", OpenAICompatibleEmbedder)
