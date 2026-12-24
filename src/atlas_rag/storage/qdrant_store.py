"""Qdrant vector store adapter.

A collection holds a named dense vector (``dense``) and, optionally, a sparse
keyword vector (``bm25``). Hybrid search runs both queries and merges their
rankings with Reciprocal Rank Fusion, which does not depend on the two score
scales being comparable. The sparse branch catches exact references that dense
vectors blur.
"""

from __future__ import annotations

import uuid
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Condition,
    Distance,
    FieldCondition,
    Filter,
    Fusion,
    FusionQuery,
    KeywordIndexParams,
    KeywordIndexType,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.config import Settings

logger = get_logger(__name__)


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

#: Payload field that names the tenant of a point. It is written and filtered
#: on by ``atlas_rag.storage.TenantScopedStore``.
TENANT_ID_FIELD = "tenant_id"


@dataclass
class SearchHit:
    """One result returned by a similarity search."""

    chunk_id: str
    score: float
    payload: dict[str, Any]


# Qdrant point ids must be UUIDs or unsigned ints. Chunk ids are slugs, so a
# UUID is derived from them and the slug is kept in the payload.
_UUID_NAMESPACE = uuid.UUID("00000000-0000-0000-0000-00000000c0c0")


def _slug_to_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(_UUID_NAMESPACE, chunk_id))


def build_client(settings: Settings) -> QdrantClient:
    """Build the Qdrant client the settings describe (embedded or remote)."""
    if settings.qdrant_is_embedded:
        path = settings.qdrant_embedded_path
        path.mkdir(parents=True, exist_ok=True)
        logger.info("qdrant_client_init", mode="embedded", path=str(path))
        return QdrantClient(path=str(path))

    api_key = settings.qdrant_api_key.get_secret_value() or None
    logger.info("qdrant_client_init", mode="remote", url=settings.qdrant_url)
    # No keep-alive: an idle pooled connection still exchanges packets, which
    # keeps a host that sleeps when idle awake.
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=0),
    )


_PAYLOAD_INDEXES: list[tuple[str, PayloadSchemaType | KeywordIndexParams]] = [
    ("document_id", PayloadSchemaType.KEYWORD),
    ("doc_slug", PayloadSchemaType.KEYWORD),
    ("language", PayloadSchemaType.KEYWORD),
    ("chunk_type", PayloadSchemaType.KEYWORD),
    ("ingestion_id", PayloadSchemaType.KEYWORD),
    ("page_number", PayloadSchemaType.INTEGER),
    # ``is_tenant=True`` tells Qdrant to co-locate a tenant's points, which
    # keeps tenant-filtered queries cheap. It is an optimisation: isolation
    # comes from the filter ``TenantScopedStore`` always applies.
    (TENANT_ID_FIELD, KeywordIndexParams(type=KeywordIndexType.KEYWORD, is_tenant=True)),
]


#: Points fetched per request by :meth:`QdrantStore.scroll_all`.
_SCROLL_PAGE = 1000

#: Key of the collection metadata that names the embedder.
_EMBEDDER_KEY = "embedder"


class EmbedderMismatchError(RuntimeError):
    """The collection was filled by another embedder than the configured one."""


class QdrantStore:
    """One Qdrant collection: setup, upsert, search, count, delete.

    Not tenant-aware. Wrap it in ``TenantScopedStore`` to serve a tenant.
    """

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        vector_size: int,
        with_sparse: bool = True,
        embedder_identity: str | None = None,
    ) -> None:
        self.client = client
        self.collection = collection
        self.vector_size = vector_size
        self.with_sparse = with_sparse
        #: ``provider:model:dimensions`` of the embedder that fills and queries
        #: this collection. None means it is not checked.
        self.embedder_identity = embedder_identity
        self.log = logger.bind(collection=collection)

    def ensure_collection(self) -> None:
        """Create the collection and its payload indexes if they are missing."""
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            create_kwargs: dict[str, Any] = {
                "collection_name": self.collection,
                "vectors_config": {
                    DENSE_VECTOR_NAME: VectorParams(
                        size=self.vector_size,
                        distance=Distance.COSINE,
                    ),
                },
            }
            if self.with_sparse:
                create_kwargs["sparse_vectors_config"] = {
                    SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF),
                }
            if self.embedder_identity:
                create_kwargs["metadata"] = {_EMBEDDER_KEY: self.embedder_identity}
            self.client.create_collection(**create_kwargs)
            self.log.info(
                "collection_created",
                vector_size=self.vector_size,
                with_sparse=self.with_sparse,
            )
        else:
            self.log.info("collection_exists")
            self.verify_embedder()

        with warnings.catch_warnings():
            # Embedded Qdrant ignores payload indexes and says so on every call.
            warnings.filterwarnings("ignore", message="Payload indexes have no effect")
            for field, schema in _PAYLOAD_INDEXES:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection,
                        field_name=field,
                        field_schema=schema,
                    )
                except Exception as exc:
                    self.log.debug("payload_index_skip", field=field, reason=str(exc))

    def verify_embedder(self) -> None:
        """Refuse to use a collection another embedder filled.

        Two models can share a vector size and live in unrelated spaces (Cohere
        Embed v4 and bge-m3 are both 1024-dimensional): Qdrant would accept the
        query and return confident nonsense. The embedder is written on the
        collection at creation and compared here.

        A collection that carries no embedder is used as is, with a warning.

        Raises:
            EmbedderMismatchError: The collection was filled by another embedder.
        """
        if not self.embedder_identity:
            return
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            return
        metadata = getattr(self.client.get_collection(self.collection).config, "metadata", None)
        recorded = (metadata or {}).get(_EMBEDDER_KEY)
        if recorded is None:
            self.log.warning("collection_embedder_unknown", configured=self.embedder_identity)
            return
        if recorded != self.embedder_identity:
            raise EmbedderMismatchError(
                f"collection '{self.collection}' was filled by '{recorded}', and the "
                f"configured embedder is '{self.embedder_identity}'. Their vectors are not "
                "comparable: re-ingest into a new collection, or restore the original setting."
            )

    def upsert_chunks(
        self,
        embedded: list[
            tuple[
                str,  # chunk_id (slug)
                list[float],  # dense vector
                tuple[list[int], list[float]] | None,  # sparse (indices, values), or None
                dict[str, Any],  # payload
            ]
        ],
        batch_size: int = 64,
    ) -> int:
        """Upsert ``(chunk_id, dense, sparse or None, payload)`` tuples in batches.

        The point id is derived from the chunk id alone, with no tenant in it.
        ``TenantScopedStore.upsert_chunks`` derives a tenant-scoped id and
        calls :meth:`upsert_points` instead.

        Returns:
            The number of points written.
        """
        rows = [
            (_slug_to_uuid(chunk_id), chunk_id, dense, sparse, payload)
            for chunk_id, dense, sparse, payload in embedded
        ]
        return self.upsert_points(rows, batch_size=batch_size)

    def upsert_points(
        self,
        points: list[
            tuple[
                str,  # point_id (a UUID string)
                str,  # chunk_id (slug, kept in the payload)
                list[float],  # dense vector
                tuple[list[int], list[float]] | None,  # sparse (indices, values), or None
                dict[str, Any],  # payload
            ]
        ],
        batch_size: int = 64,
    ) -> int:
        """Upsert ``(point_id, chunk_id, dense, sparse or None, payload)`` tuples in batches.

        The caller derives ``point_id``, which lets a tenant-scoped caller fold
        the tenant into it.

        Returns:
            The number of points written.
        """
        total = 0
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]
            structs = []
            for point_id, chunk_id, dense, sparse, payload in batch:
                vector_dict: dict[str, Any] = {DENSE_VECTOR_NAME: dense}
                if sparse is not None and self.with_sparse:
                    indices, values = sparse
                    if indices:
                        vector_dict[SPARSE_VECTOR_NAME] = SparseVector(
                            indices=indices, values=values
                        )
                structs.append(
                    PointStruct(
                        id=point_id,
                        vector=vector_dict,
                        payload={**payload, "chunk_id": chunk_id},
                    )
                )
            self.client.upsert(collection_name=self.collection, points=structs)
            total += len(structs)
            self.log.info("upsert_batch", batch_size=len(structs), total=total)
        return total

    def delete(self, points_filter: dict[str, Any]) -> None:
        """Delete every point matching ``points_filter`` (a ``{field: value}`` dict)."""
        from qdrant_client.models import FilterSelector

        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(filter=_build_filter(points_filter)),
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Dense-only vector search."""
        qdrant_filter = _build_filter(filters) if filters else None
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        ).points
        return _hits_from_results(results)

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: tuple[list[int], list[float]] | None,
        top_k: int = 20,
        prefetch_multiplier: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Hybrid search: dense and sparse rankings merged by Reciprocal Rank Fusion.

        Falls back to dense-only when the collection has no sparse vectors or
        the sparse query vector is missing or empty.

        Args:
            dense_vector: Dense query vector.
            sparse_vector: ``(indices, values)`` sparse query vector, or None.
            top_k: Number of results returned after fusion.
            prefetch_multiplier: Each branch fetches
                ``top_k * prefetch_multiplier`` candidates for the fusion.
            filters: Payload filter applied to both branches.
        """
        qdrant_filter = _build_filter(filters) if filters else None

        if not self.with_sparse or sparse_vector is None or not sparse_vector[0]:
            return self.search(dense_vector, top_k=top_k, filters=filters)

        prefetch_limit = top_k * prefetch_multiplier
        sparse_indices, sparse_values = sparse_vector

        prefetch = [
            Prefetch(
                query=dense_vector,
                using=DENSE_VECTOR_NAME,
                limit=prefetch_limit,
                filter=qdrant_filter,
            ),
            Prefetch(
                query=SparseVector(indices=sparse_indices, values=sparse_values),
                using=SPARSE_VECTOR_NAME,
                limit=prefetch_limit,
                filter=qdrant_filter,
            ),
        ]
        results = self.client.query_points(
            collection_name=self.collection,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=top_k,
            with_payload=True,
        ).points
        return _hits_from_results(results)

    def count(self, filters: dict[str, Any] | None = None) -> int:
        """Number of points, optionally restricted by ``filters``."""
        qdrant_filter = _build_filter(filters) if filters else None
        return self.client.count(
            collection_name=self.collection, exact=True, count_filter=qdrant_filter
        ).count

    def scroll(self, filters: dict[str, Any], limit: int = 200) -> list[SearchHit]:
        """Return the points matching ``filters``, without similarity ranking.

        ``SearchHit.score`` is always ``0.0``. ``filters`` is required so that
        a scroll never walks the whole collection. A single page is fetched:
        at most ``limit`` points are returned, with no pagination.
        """
        results, _next_offset = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=_build_filter(filters),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        hits = []
        for r in results:
            payload = dict(r.payload or {})
            hits.append(
                SearchHit(chunk_id=str(payload.get("chunk_id") or r.id), score=0.0, payload=payload)
            )
        return hits

    def scroll_all(self, filters: dict[str, Any], max_points: int = 100_000) -> list[SearchHit]:
        """Return every point matching ``filters``, page after page, unranked.

        Unlike :meth:`scroll` it follows the cursor until the matches are
        exhausted or ``max_points`` is reached. Points come in storage order,
        which is not reading order: the caller sorts them.
        """
        hits: list[SearchHit] = []
        offset: Any = None
        while len(hits) < max_points:
            results, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=_build_filter(filters),
                limit=min(_SCROLL_PAGE, max_points - len(hits)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for r in results:
                payload = dict(r.payload or {})
                hits.append(
                    SearchHit(
                        chunk_id=str(payload.get("chunk_id") or r.id), score=0.0, payload=payload
                    )
                )
            if offset is None or not results:
                break
        return hits


def _hits_from_results(results: list[Any]) -> list[SearchHit]:
    return [
        SearchHit(
            chunk_id=str(r.payload.get("chunk_id") or r.id),
            score=float(r.score),
            payload=dict(r.payload or {}),
        )
        for r in results
    ]


def _build_filter(filters: dict[str, Any]) -> Filter:
    """Translate a flat ``{field: value}`` dict into a Qdrant ``Filter``."""
    must: list[Condition] = [
        FieldCondition(key=k, match=MatchValue(value=v)) for k, v in filters.items()
    ]
    return Filter(must=must)
