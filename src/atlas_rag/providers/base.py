"""Embeddings and rerank behind interfaces, chosen by name.

The retrieval core does not depend on one vendor: an embedder turns text into
vectors, a reranker scores ``(query, document)`` pairs, and which one runs is a
setting. Three embedders and two rerankers ship here; a third party registers
its own with :func:`register_embedder` / :func:`register_reranker`.

Two things do not travel from one model to another, and the code checks them
instead of letting them fail silently:

* A collection belongs to the embedder that filled it. Two models can
  share a vector size (Cohere Embed v4 and bge-m3 are both 1024) and still live
  in unrelated spaces: a query embedded by one against vectors written by the
  other returns confident nonsense, with no error. ``Embedder.identity`` is
  stored on the collection and checked (see ``QdrantStore.verify_embedder``).
* Coverage thresholds belong to the reranker they were calibrated on.
  A reranker registered with ``calibrated=False`` gets an ``UNKNOWN`` coverage
  instead of a HIGH/MEDIUM/LOW read off someone else's score distribution.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from atlas_rag.config import Settings


class ProviderError(RuntimeError):
    """An unknown provider name, or a provider that cannot be built."""


class Embedder(Protocol):
    """Turns text (and, when ``multimodal``, a page image) into dense vectors."""

    #: Whether :meth:`embed_page` exists. When False, a visual extract is
    #: embedded from its text alone (which carries its vision description).
    multimodal: bool

    @property
    def identity(self) -> str:
        """``provider:model:dimensions`` — what a collection is tied to."""
        ...

    @property
    def dimensions(self) -> int:
        """Size of the vectors this embedder returns."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed extracts to be stored, one vector per text."""

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Embed questions to be searched, one vector per text."""

    def embed_page(self, text: str, image_data_url: str) -> list[float]:
        """Embed a page from its text and its image (multimodal embedders only)."""


class Reranker(Protocol):
    """Scores documents against a query; higher is more relevant."""

    identity: str

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """Return ``(index in documents, score)``, best first, at most ``top_n``."""
        ...


EmbedderFactory = Callable[["Settings"], Embedder]
RerankerFactory = Callable[["Settings"], Reranker]

DEFAULT_EMBEDDING_PROVIDER = "cohere"
DEFAULT_RERANK_PROVIDER = "cohere"

_EMBEDDERS: dict[str, EmbedderFactory] = {}
_RERANKERS: dict[str, tuple[RerankerFactory, bool]] = {}
_embedder_cache: dict[tuple[object, ...], Embedder] = {}
_reranker_cache: dict[tuple[object, ...], Reranker] = {}


def register_embedder(name: str, factory: EmbedderFactory) -> None:
    """Make an embedder selectable with ``EMBEDDING_PROVIDER=name``."""
    _EMBEDDERS[name] = factory


def register_reranker(name: str, factory: RerankerFactory, *, calibrated: bool = False) -> None:
    """Make a reranker selectable with ``RERANK_PROVIDER=name``.

    Args:
        name: The provider name.
        factory: Builds the reranker from the settings.
        calibrated: True only if ``coverage_high_threshold`` and
            ``coverage_medium_threshold`` were calibrated on this reranker's
            scores. Left False, coverage is reported as ``UNKNOWN``.
    """
    _RERANKERS[name] = (factory, calibrated)


def embedder_names() -> list[str]:
    """The names ``EMBEDDING_PROVIDER`` accepts."""
    _load_builtins()
    return sorted(_EMBEDDERS)


def reranker_names() -> list[str]:
    """The names ``RERANK_PROVIDER`` accepts."""
    _load_builtins()
    return sorted(_RERANKERS)


def _load_builtins() -> None:
    """Register the providers shipped here. Importing them imports no model."""
    from atlas_rag.providers import cohere, local, openai_compatible  # noqa: F401


def _embedder_key(settings: Settings) -> tuple[object, ...]:
    return (
        settings.embedding_provider,
        settings.embedding_model,
        settings.embedding_base_url,
        settings.embedding_dimensions,
        settings.embedding_query_prefix,
        settings.embedding_document_prefix,
        settings.cohere_embed_model,
        settings.cohere_embed_dimensions,
        settings.cohere_embed_batch_size,
    )


def get_embedder(settings: Settings) -> Embedder:
    """The embedder the settings name, built once and reused.

    Reused because a local model takes seconds and gigabytes to load.
    """
    _load_builtins()
    name = settings.embedding_provider
    if name not in _EMBEDDERS:
        raise ProviderError(
            f"unknown embedding provider {name!r} — available: {', '.join(sorted(_EMBEDDERS))}"
        )
    key = _embedder_key(settings)
    if key not in _embedder_cache:
        _embedder_cache[key] = _EMBEDDERS[name](settings)
    return _embedder_cache[key]


def get_reranker(settings: Settings) -> Reranker:
    """The reranker the settings name, built once and reused."""
    _load_builtins()
    name = settings.rerank_provider
    if name not in _RERANKERS:
        raise ProviderError(
            f"unknown rerank provider {name!r} — available: {', '.join(sorted(_RERANKERS))}"
        )
    key = (name, settings.rerank_model, settings.cohere_rerank_model)
    if key not in _reranker_cache:
        _reranker_cache[key] = _RERANKERS[name][0](settings)
    return _reranker_cache[key]


def reranker_is_calibrated(settings: Settings) -> bool:
    """Whether the coverage thresholds apply to the configured reranker's scores.

    Read from the registration, without building the reranker: asking must not
    load a model. An unknown name is not calibrated.
    """
    _load_builtins()
    entry = _RERANKERS.get(settings.rerank_provider)
    return entry is not None and entry[1]


def clear_provider_cache() -> None:
    """Forget the built providers (tests, or a settings change at runtime)."""
    _embedder_cache.clear()
    _reranker_cache.clear()
