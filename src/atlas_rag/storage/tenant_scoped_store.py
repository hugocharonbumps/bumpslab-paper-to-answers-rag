"""Tenant-scoped wrapper around a ``QdrantStore``.

All tenants share one collection and are told apart by a ``tenant_id`` payload
field. ``TenantScopedStore`` makes the tenant filter impossible to forget:

- It cannot be built without a ``tenant_id``.
- Every read adds the tenant condition to the filter last, so a caller's
  filter can narrow the tenant's data but never replace the tenant.
- Every write stamps ``tenant_id`` on the payload and derives the point id
  from the tenant, so two tenants never share or overwrite a point.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from atlas_rag.storage.qdrant_store import TENANT_ID_FIELD, QdrantStore
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.storage.qdrant_store import SearchHit

logger = get_logger(__name__)

# Namespace of the tenant-scoped point ids. Changing it changes the id of
# every stored point.
_TENANT_POINT_NAMESPACE = uuid.UUID("d3f0d661-8f36-4b21-9e6a-2a1f7c9d9b40")

# U+001F cannot appear in a tenant id or a chunk id, so joining the two with
# it before hashing is unambiguous.
_SEPARATOR = "\x1f"


def _tenant_point_id(tenant_id: str, chunk_id: str) -> str:
    return str(uuid.uuid5(_TENANT_POINT_NAMESPACE, f"{tenant_id}{_SEPARATOR}{chunk_id}"))


#: Isolation by payload filter in a shared collection. The only mode available.
ISOLATION_MODE_PAYLOAD = "payload"
_IMPLEMENTED_MODES = frozenset({ISOLATION_MODE_PAYLOAD})


class TenantScopedStore:
    """A ``QdrantStore`` restricted to one tenant.

    The wrapped store is never exposed. Every read goes through
    :meth:`_scoped`, which sets the tenant condition after the caller's filter.

    Raises:
        ValueError: ``tenant_id`` is empty or blank.
    """

    def __init__(self, store: QdrantStore, tenant_id: str) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("TenantScopedStore requires a non-empty tenant_id.")
        self._store = store
        self.tenant_id = tenant_id
        self.log = logger.bind(tenant_id=tenant_id, collection=store.collection)

    @property
    def with_sparse(self) -> bool:
        """Whether the collection holds sparse vectors."""
        return self._store.with_sparse

    # --- Writes ---

    def upsert_chunks(
        self,
        embedded: list[
            tuple[
                str,
                list[float],
                tuple[list[int], list[float]] | None,
                dict[str, Any],
            ]
        ],
        batch_size: int = 64,
    ) -> int:
        """Upsert chunks for this tenant.

        Each payload is stamped with this store's ``tenant_id``, overwriting
        any value already there. The point id is derived from the tenant and
        the chunk id, so the same chunk id written by two tenants gives two
        points.

        Args:
            embedded: ``(chunk_id, dense, sparse or None, payload)`` tuples.
            batch_size: Points sent per request.

        Returns:
            The number of points written.
        """
        points = [
            (
                _tenant_point_id(self.tenant_id, chunk_id),
                chunk_id,
                dense,
                sparse,
                {**payload, TENANT_ID_FIELD: self.tenant_id},
            )
            for chunk_id, dense, sparse, payload in embedded
        ]
        return self._store.upsert_points(points, batch_size=batch_size)

    def replace_document(
        self,
        document_id: str,
        embedded: list[
            tuple[str, list[float], tuple[list[int], list[float]] | None, dict[str, Any]]
        ],
        batch_size: int = 64,
    ) -> int:
        """Write the extracts of ``document_id`` and drop those it no longer has.

        The new extracts are written first and the leftovers of the previous
        reading deleted after: the document stays searchable all along, and a
        write that fails leaves the previous reading in place.

        Args:
            document_id: Value of the ``document_id`` payload field.
            embedded: ``(chunk_id, dense, sparse or None, payload)`` tuples.
            batch_size: Points sent per request.

        Returns:
            The number of points written.
        """
        written = self.upsert_chunks(embedded, batch_size=batch_size)
        kept = {chunk_id for chunk_id, _dense, _sparse, _payload in embedded}
        stale = [
            _tenant_point_id(self.tenant_id, hit.chunk_id)
            for hit in self.scroll_all({"document_id": document_id})
            if hit.chunk_id not in kept
        ]
        self._store.delete_points(stale)
        return written

    def delete_by_document(self, document_id: str, *, dry_run: bool = False) -> int:
        """Delete every point of ``document_id`` within this tenant.

        Args:
            document_id: Value of the ``document_id`` payload field.
            dry_run: Count the matching points without deleting them.

        Returns:
            The number of points that matched.
        """
        scoped = self._scoped({"document_id": document_id})
        count = self._store.count(filters=scoped)
        if not dry_run and count:
            self._store.delete(scoped)
        return count

    # --- Reads ---

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Dense search within this tenant."""
        return self._store.search(query_vector, top_k=top_k, filters=self._scoped(filters))

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: tuple[list[int], list[float]] | None,
        top_k: int = 20,
        prefetch_multiplier: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Hybrid dense and sparse search within this tenant."""
        return self._store.hybrid_search(
            dense_vector=dense_vector,
            sparse_vector=sparse_vector,
            top_k=top_k,
            prefetch_multiplier=prefetch_multiplier,
            filters=self._scoped(filters),
        )

    def count(self, filters: dict[str, Any] | None = None) -> int:
        """Count the points matching ``filters`` within this tenant."""
        return self._store.count(filters=self._scoped(filters))

    def scroll(self, filters: dict[str, Any] | None = None, limit: int = 200) -> list[SearchHit]:
        """Return the points matching ``filters`` within this tenant, unranked.

        At most ``limit`` points are returned; there is no pagination.
        """
        return self._store.scroll(filters=self._scoped(filters), limit=limit)

    def scroll_all(
        self, filters: dict[str, Any] | None = None, max_points: int = 100_000
    ) -> list[SearchHit]:
        """Return every point matching ``filters`` within this tenant, unranked."""
        return self._store.scroll_all(filters=self._scoped(filters), max_points=max_points)

    # --- Internals ---

    def _scoped(self, filters: dict[str, Any] | None) -> dict[str, Any]:
        """Return ``filters`` with this store's tenant condition set last.

        A ``tenant_id`` passed by the caller is replaced, and logged when it
        names another tenant.
        """
        merged = dict(filters or {})
        if TENANT_ID_FIELD in merged and merged[TENANT_ID_FIELD] != self.tenant_id:
            self.log.warning(
                "tenant_filter_override_attempted",
                attempted=merged[TENANT_ID_FIELD],
            )
        merged[TENANT_ID_FIELD] = self.tenant_id
        return merged


def build_tenant_store(
    store: QdrantStore,
    tenant_id: str,
    *,
    mode: str = ISOLATION_MODE_PAYLOAD,
) -> TenantScopedStore:
    """Build the tenant-scoped store for ``tenant_id``.

    Args:
        store: The shared store to wrap.
        tenant_id: The tenant the returned store is restricted to.
        mode: Isolation mode. Only ``"payload"`` (shared collection, filtered
            by ``tenant_id``) exists.

    Raises:
        NotImplementedError: ``mode`` is not an implemented isolation mode.
    """
    if mode not in _IMPLEMENTED_MODES:
        raise NotImplementedError(
            f"tenant isolation mode {mode!r} is not implemented; "
            f"available: {sorted(_IMPLEMENTED_MODES)}."
        )
    return TenantScopedStore(store, tenant_id)
