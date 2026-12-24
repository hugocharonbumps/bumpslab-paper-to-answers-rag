"""Dense embedding of chunks and queries, through the configured embedder.

Produces one float vector per chunk. Text/table chunks go through the
standard text mode; ``image_page`` and ``mixed`` chunks go through the
multimodal mode (text + base64 image) so the page's visual content lands in
the same vector space as the prose.

Which model runs is a setting (see :mod:`atlas_rag.providers`). Only a
multimodal embedder sees the page image; with a text-only one a visual chunk is
embedded from its text.
"""

from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from atlas_rag.ingestion.chunker import VISUAL_CHUNK_TYPES, Chunk, embedding_text
from atlas_rag.providers import Embedder, ProviderError, get_embedder
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.config import Settings
    from atlas_rag.ingestion.sparse import SparseEncoder

logger = get_logger(__name__)


# Hosted embedders cap the size of an image (about 5 MB once base64-encoded).
# Larger renders are downscaled to stay under it.
MAX_IMAGE_DIMENSION_PX = 1600
MAX_IMAGE_BYTES = 4_500_000


@dataclass
class EmbeddedChunk:
    """A chunk with its dense vector attached.

    ``sparse`` is set when a sparse encoder is given to :func:`embed_chunks`;
    it holds ``(indices, values)``.
    """

    chunk: Chunk
    vector: list[float]
    sparse: tuple[list[int], list[float]] | None = None


class EmbeddingError(RuntimeError):
    """Raised when the embedder fails (after its own retries)."""


def _is_multimodal(chunk: Chunk) -> bool:
    return chunk.metadata.chunk_type in VISUAL_CHUNK_TYPES


def _image_to_data_url(path: Path) -> str:
    """Load, downscale if needed, and base64-encode an image as a data URL.

    The image is encoded as PNG, or as JPEG when the PNG is still too large.
    """
    with Image.open(path) as src:
        img = src.convert("RGB")
        if max(img.size) > MAX_IMAGE_DIMENSION_PX:
            img.thumbnail((MAX_IMAGE_DIMENSION_PX, MAX_IMAGE_DIMENSION_PX))
        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
    if len(data) > MAX_IMAGE_BYTES:
        with Image.open(path) as src:
            img = src.convert("RGB")
            if max(img.size) > MAX_IMAGE_DIMENSION_PX:
                img.thumbnail((MAX_IMAGE_DIMENSION_PX, MAX_IMAGE_DIMENSION_PX))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85, optimize=True)
            data = buf.getvalue()
        return f"data:image/jpeg;base64,{base64.b64encode(data).decode('ascii')}"
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def _resolve_embedder(
    settings: Settings, client: Any | None, embedder: Embedder | None
) -> Embedder:
    """The embedder to use: the one given, a Cohere client given, or the settings'."""
    if embedder is not None:
        return embedder
    try:
        if client is not None:
            from atlas_rag.providers.cohere import CohereEmbedder

            return CohereEmbedder(settings, client=client)
        return get_embedder(settings)
    except ProviderError as exc:
        raise EmbeddingError(str(exc)) from exc


def embed_chunks(
    chunks: list[Chunk],
    settings: Settings,
    client: Any | None = None,
    sparse_encoder: SparseEncoder | None = None,
    *,
    embedder: Embedder | None = None,
) -> list[EmbeddedChunk]:
    """Embed chunks as dense vectors, and as sparse vectors when asked.

    Args:
        chunks: Chunks produced by the chunker.
        settings: Application settings; ``embedding_provider`` names the embedder.
        client: Cohere client to use; forces the Cohere embedder.
        sparse_encoder: When given, each chunk also gets a sparse vector for
            hybrid search.
        embedder: Embedder to use; wins over ``client`` and the settings.

    Returns:
        One :class:`EmbeddedChunk` per chunk, in input order.

    Raises:
        EmbeddingError: If the embedder fails or a page image is missing.
    """
    if not chunks:
        return []

    embedder = _resolve_embedder(settings, client, embedder)

    text_chunks: list[Chunk] = []
    page_chunks: list[Chunk] = []
    blind = 0
    for c in chunks:
        if not _is_multimodal(c):
            text_chunks.append(c)
        elif not embedder.multimodal:
            # A text-only embedder cannot see the page: the extract is found
            # through its text, which carries the vision description when
            # there is one. The count is logged.
            text_chunks.append(c)
            blind += 1
        elif not c.metadata.image_path:
            logger.warning("multimodal_chunk_no_image", chunk_id=c.metadata.chunk_id)
            text_chunks.append(c)
        else:
            page_chunks.append(c)

    log = logger.bind(text=len(text_chunks), multimodal=len(page_chunks))
    log.info("embed_start", embedder=embedder.identity)
    if blind:
        log.warning("visual_chunks_embedded_from_text_only", count=blind)
    started = time.perf_counter()

    embedded: dict[str, list[float]] = {}

    try:
        vectors = embedder.embed_documents([embedding_text(c) or " " for c in text_chunks])
    except Exception as exc:
        raise EmbeddingError(f"text embedding failed ({embedder.identity}): {exc}") from exc
    for chunk, vec in zip(text_chunks, vectors, strict=True):
        embedded[chunk.metadata.chunk_id] = vec

    for chunk in page_chunks:
        image_path = Path(chunk.metadata.image_path or "")
        if not image_path.exists():
            raise EmbeddingError(
                f"image_path missing on disk for chunk {chunk.metadata.chunk_id}: {image_path}"
            )
        data_url = _image_to_data_url(image_path)
        try:
            vec = embedder.embed_page(embedding_text(chunk), data_url)
        except Exception as exc:
            raise EmbeddingError(
                f"page embedding failed for {chunk.metadata.chunk_id}: {exc}"
            ) from exc
        embedded[chunk.metadata.chunk_id] = vec

    duration = round(time.perf_counter() - started, 2)
    log.info("embed_done", duration_s=duration, total=len(embedded))

    out: list[EmbeddedChunk] = []
    for c in chunks:
        sparse = None
        if sparse_encoder is not None:
            sv = sparse_encoder.encode(embedding_text(c))
            sparse = (sv.indices, sv.values) if sv.indices else None
        out.append(EmbeddedChunk(chunk=c, vector=embedded[c.metadata.chunk_id], sparse=sparse))
    return out


def embed_query(
    query: str,
    settings: Settings,
    client: Any | None = None,
    *,
    embedder: Embedder | None = None,
) -> list[float]:
    """Embed one query string as a dense vector.

    Raises:
        EmbeddingError: If the query is empty or blank.
    """
    if not query or not query.strip():
        raise EmbeddingError("query is empty — provide a non-blank string")
    return _resolve_embedder(settings, client, embedder).embed_queries([query])[0]


def embed_queries(
    queries: list[str],
    settings: Settings,
    client: Any | None = None,
    *,
    embedder: Embedder | None = None,
) -> list[list[float]]:
    """Embed several query strings as dense vectors, in batches.

    Args:
        queries: The query strings; none may be empty or blank.
        settings: Application settings.
        client: Cohere client to use; forces the Cohere embedder.
        embedder: Embedder to use; wins over ``client`` and the settings.

    Raises:
        EmbeddingError: If a query is empty or blank.
    """
    if not queries:
        return []
    if any(not q or not q.strip() for q in queries):
        raise EmbeddingError("embed_queries received an empty query string")

    embedder = _resolve_embedder(settings, client, embedder)
    out: list[list[float]] = []
    bs = settings.cohere_embed_batch_size
    for start in range(0, len(queries), bs):
        out.extend(embedder.embed_queries(queries[start : start + bs]))
    return out


def embed_query_sparse(
    query: str, sparse_encoder: SparseEncoder
) -> tuple[list[int], list[float]] | None:
    """Encode a query as a sparse vector, or ``None`` when it has no token."""
    if not query or not query.strip():
        return None
    sv = sparse_encoder.encode(query)
    if not sv.indices:
        return None
    return sv.indices, sv.values
