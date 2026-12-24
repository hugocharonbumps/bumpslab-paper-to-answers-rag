"""Local models through sentence-transformers: nothing leaves the machine.

Needs the ``local`` extra (``pip install 'atlas-industrial-rag[local]'``). The
library is imported when a local provider is built, never when this module is
imported, so the default install does not pay for it.

Text only: a page image is not embedded. A drawing is then found through the
text of its vision description — or not at all if vision is disabled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atlas_rag.providers.base import ProviderError, register_embedder, register_reranker

if TYPE_CHECKING:
    from atlas_rag.config import Settings

#: Multilingual (French, German, English, Italian among a hundred languages),
#: 1024 dimensions, MIT licence. A default to start from, not a measured choice:
#: the benchmark decides.
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
#: Multilingual cross-encoder, Apache-2.0. Same caveat.
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def _library() -> Any:
    try:
        import sentence_transformers
    except ImportError as exc:
        raise ProviderError(
            "the local provider needs sentence-transformers — install the 'local' extra"
        ) from exc
    return sentence_transformers


class LocalEmbedder:
    """A sentence-transformers embedding model run on this machine. Text only."""

    multimodal = False

    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        name = settings.embedding_model or DEFAULT_EMBEDDING_MODEL
        self._model = model if model is not None else _library().SentenceTransformer(name)
        # Renamed in sentence-transformers 6; the old name still answers in 5.
        dimension = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension
        )
        self._dimensions = int(dimension())
        self.identity = f"local:{name}:{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # `encode_document` / `encode_query` apply the prefix the model was
        # trained with ("passage: " / "query: " for the e5 family) when its
        # card declares one. Calling plain `encode` for both would be silently
        # worse on those models.
        vectors = self._model.encode_document(texts, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectors]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode_query(texts, normalize_embeddings=True)
        return [[float(x) for x in vector] for vector in vectors]

    def embed_page(self, text: str, image_data_url: str) -> list[float]:  # noqa: ARG002
        raise ProviderError("the local embedder is text-only: it cannot embed a page image")


class LocalReranker:
    """A sentence-transformers cross-encoder run on this machine."""

    def __init__(self, settings: Settings, model: Any | None = None) -> None:
        name = settings.rerank_model or DEFAULT_RERANK_MODEL
        self._model = model if model is not None else _library().CrossEncoder(name)
        self.identity = f"local:{name}"

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        ranked = self._model.rank(query, documents, top_k=top_n)
        return [(int(r["corpus_id"]), float(r["score"])) for r in ranked]


register_embedder("local", LocalEmbedder)
# Not calibrated: the coverage thresholds were not calibrated on these scores.
register_reranker("local", LocalReranker)
