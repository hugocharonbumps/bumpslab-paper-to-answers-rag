"""Tenant isolation of ``TenantScopedStore``, against an embedded Qdrant.

A real store is used so that the tests show Qdrant receives the tenant filter
on every call.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import pytest
from qdrant_client import QdrantClient

from atlas_rag.ingestion import HashedBM25
from atlas_rag.storage import QdrantStore, TenantScopedStore, build_tenant_store
from atlas_rag.storage.tenant_scoped_store import ISOLATION_MODE_PAYLOAD

if TYPE_CHECKING:
    from pathlib import Path


def _rand_vector(dim: int = 1024, seed: int | None = None) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


@pytest.fixture
def raw_store(tmp_path: Path) -> QdrantStore:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    store = QdrantStore(client=client, collection="atlas_tenant_test", vector_size=1024)
    store.ensure_collection()
    return store


# --- Construction ---


@pytest.mark.parametrize("bad_tenant", ["", "   ", None])
def test_cannot_construct_without_a_tenant_id(
    raw_store: QdrantStore, bad_tenant: str | None
) -> None:
    """A missing or blank tenant is refused: there is no default."""
    with pytest.raises(ValueError):
        TenantScopedStore(raw_store, bad_tenant)  # type: ignore[arg-type]


def test_build_tenant_store_rejects_unimplemented_isolation_modes(raw_store: QdrantStore) -> None:
    """An unimplemented mode is refused, not replaced by the shared collection."""
    build_tenant_store(raw_store, "tenant-a", mode=ISOLATION_MODE_PAYLOAD)  # accepted
    with pytest.raises(NotImplementedError):
        build_tenant_store(raw_store, "tenant-a", mode="dedicated_collection")


# --- Seeding: two tenants, each written through its own scoped store ---


def _seed_two_tenants(raw_store: QdrantStore) -> HashedBM25:
    """Seed tenant A with 3 chunks and tenant B with 1 chunk holding a unique term.

    The term ``GIZMO7742`` appears nowhere in tenant A's chunks.
    """
    corpus_a = {
        "a-1": "procédure de contrôle dimensionnel standard",
        "a-2": "gamme d'usinage pour une pièce en inox 316L",
        "a-3": "fiche de non-conformité, retouche autorisée",
    }
    corpus_b = {"b-1": "spécification confidentielle GIZMO7742 réservée au projet B"}

    bm25 = HashedBM25()

    def _rows(
        docs: dict[str, str], seed_offset: int
    ) -> list[tuple[str, list[float], tuple[list[int], list[float]] | None, dict]]:
        rows = []
        for i, (chunk_id, text) in enumerate(docs.items()):
            sv = bm25.encode(text)
            sparse = (sv.indices, sv.values) if sv.indices else None
            rows.append((chunk_id, _rand_vector(seed=seed_offset + i), sparse, {"text": text}))
        return rows

    build_tenant_store(raw_store, "tenant-a").upsert_chunks(_rows(corpus_a, seed_offset=100))
    build_tenant_store(raw_store, "tenant-b").upsert_chunks(_rows(corpus_b, seed_offset=200))
    return bm25


# --- Isolation ---


def test_tenant_a_never_sees_tenant_b_unique_term(raw_store: QdrantStore) -> None:
    """Tenant A searching a term only tenant B holds never gets B's chunk."""
    bm25 = _seed_two_tenants(raw_store)
    store_a = build_tenant_store(raw_store, "tenant-a")
    store_b = build_tenant_store(raw_store, "tenant-b")

    query_sparse = bm25.encode("GIZMO7742")
    query_dense = _rand_vector(seed=999)  # unrelated to any seeded vector

    hits_a = store_a.hybrid_search(
        dense_vector=query_dense,
        sparse_vector=(query_sparse.indices, query_sparse.values),
        top_k=10,
    )
    chunk_ids_a = [h.chunk_id for h in hits_a]
    assert "b-1" not in chunk_ids_a, f"tenant A must never see tenant B's data, got: {chunk_ids_a}"
    assert set(chunk_ids_a) <= {"a-1", "a-2", "a-3"}, chunk_ids_a

    hits_b = store_b.hybrid_search(
        dense_vector=query_dense,
        sparse_vector=(query_sparse.indices, query_sparse.values),
        top_k=10,
    )
    assert [h.chunk_id for h in hits_b] == ["b-1"], "tenant B must still find its own chunk"


def test_isolation_holds_for_dense_search(raw_store: QdrantStore) -> None:
    _seed_two_tenants(raw_store)
    target_vector = _rand_vector(seed=42)
    # Give b-1 the query vector itself, through tenant B's scoped store, so
    # that an unscoped dense search would return it first.
    build_tenant_store(raw_store, "tenant-b").upsert_chunks(
        [("b-1", target_vector, None, {"text": "spécification confidentielle GIZMO7742"})]
    )

    store_a = build_tenant_store(raw_store, "tenant-a")
    hits_a = store_a.search(target_vector, top_k=10)
    assert all(h.chunk_id != "b-1" for h in hits_a), f"tenant A must not retrieve b-1: {hits_a}"

    store_b = build_tenant_store(raw_store, "tenant-b")
    hits_b = store_b.search(target_vector, top_k=1)
    assert hits_b[0].chunk_id == "b-1"


def test_count_is_scoped_per_tenant(raw_store: QdrantStore) -> None:
    _seed_two_tenants(raw_store)
    assert build_tenant_store(raw_store, "tenant-a").count() == 3
    assert build_tenant_store(raw_store, "tenant-b").count() == 1


# --- A caller's filter cannot replace the tenant ---


def test_caller_supplied_tenant_id_filter_cannot_override_the_scope(raw_store: QdrantStore) -> None:
    """A ``tenant_id`` in the caller's filter is replaced by the store's own."""
    bm25 = _seed_two_tenants(raw_store)
    store_a = build_tenant_store(raw_store, "tenant-a")

    query_sparse = bm25.encode("GIZMO7742")
    hits = store_a.hybrid_search(
        dense_vector=_rand_vector(seed=999),
        sparse_vector=(query_sparse.indices, query_sparse.values),
        top_k=10,
        filters={"tenant_id": "tenant-b"},  # tries to read another tenant
    )
    chunk_ids = [h.chunk_id for h in hits]
    assert "b-1" not in chunk_ids, (
        f"a caller-supplied tenant_id must never override the store's own: {chunk_ids}"
    )
    assert set(chunk_ids) <= {"a-1", "a-2", "a-3"}, chunk_ids

    # count() ignores the passed tenant_id as well: tenant A's 3 points, not
    # tenant B's 1.
    assert store_a.count(filters={"tenant_id": "tenant-b"}) == 3


# --- Point ids are tenant-scoped ---


def test_two_tenants_same_chunk_id_never_collide(raw_store: QdrantStore) -> None:
    """Two tenants writing the same chunk id keep one point each.

    The same relative path gives the same chunk id for both tenants. Each must
    read back its own content.
    """
    shared_chunk_id = "shared-doc-p001-c000"
    store_a = build_tenant_store(raw_store, "tenant-a")
    store_b = build_tenant_store(raw_store, "tenant-b")

    vector_a = _rand_vector(seed=11)
    vector_b = _rand_vector(seed=22)
    store_a.upsert_chunks([(shared_chunk_id, vector_a, None, {"text": "tenant A content"})])
    store_b.upsert_chunks([(shared_chunk_id, vector_b, None, {"text": "tenant B content"})])

    # The second write did not overwrite the first.
    assert store_a.count() == 1
    assert store_b.count() == 1

    hit_a = store_a.search(vector_a, top_k=1)[0]
    assert hit_a.chunk_id == shared_chunk_id
    assert hit_a.payload["text"] == "tenant A content"

    hit_b = store_b.search(vector_b, top_k=1)[0]
    assert hit_b.chunk_id == shared_chunk_id
    assert hit_b.payload["text"] == "tenant B content"


def test_two_tenants_same_chunk_id_produce_different_point_ids() -> None:
    """The point id depends on the tenant, not on the chunk id alone."""
    from atlas_rag.storage.tenant_scoped_store import _tenant_point_id

    shared_chunk_id = "shared-doc-p001-c000"
    assert _tenant_point_id("tenant-a", shared_chunk_id) != _tenant_point_id(
        "tenant-b", shared_chunk_id
    )


# --- delete_by_document ---


def test_delete_by_document_dry_run_counts_without_deleting(raw_store: QdrantStore) -> None:
    store_a = build_tenant_store(raw_store, "tenant-a")
    rows = [
        (f"doc-x-p{i:03d}-c000", _rand_vector(seed=i), None, {"document_id": "doc-x"})
        for i in range(3)
    ]
    store_a.upsert_chunks(rows)

    counted = store_a.delete_by_document("doc-x", dry_run=True)
    assert counted == 3
    assert store_a.count() == 3  # nothing was deleted


def test_delete_by_document_removes_only_that_document(raw_store: QdrantStore) -> None:
    store_a = build_tenant_store(raw_store, "tenant-a")
    rows_x = [
        (f"doc-x-p{i:03d}-c000", _rand_vector(seed=i), None, {"document_id": "doc-x"})
        for i in range(3)
    ]
    rows_y = [("doc-y-p000-c000", _rand_vector(seed=99), None, {"document_id": "doc-y"})]
    store_a.upsert_chunks(rows_x)
    store_a.upsert_chunks(rows_y)

    deleted = store_a.delete_by_document("doc-x")
    assert deleted == 3
    assert store_a.count() == 1
    remaining = store_a.search(_rand_vector(seed=99), top_k=1)[0]
    assert remaining.payload["document_id"] == "doc-y"


def test_delete_by_document_is_tenant_scoped(raw_store: QdrantStore) -> None:
    """Tenant A deleting a document id leaves tenant B's points with the same id."""
    store_a = build_tenant_store(raw_store, "tenant-a")
    store_b = build_tenant_store(raw_store, "tenant-b")
    store_a.upsert_chunks(
        [("a-shared-p000-c000", _rand_vector(seed=1), None, {"document_id": "shared"})]
    )
    store_b.upsert_chunks(
        [("b-shared-p000-c000", _rand_vector(seed=2), None, {"document_id": "shared"})]
    )

    deleted = store_a.delete_by_document("shared")
    assert deleted == 1
    assert store_a.count() == 0
    assert store_b.count() == 1, "tenant A's delete must never remove tenant B's point"
