"""The Qdrant store, against an embedded Qdrant in a temporary directory."""

from __future__ import annotations

import random
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from qdrant_client import QdrantClient

from atlas_rag.ingestion import (
    Chunk,
    ChunkMetadata,
    HashedBM25,
    embedding_text,
)
from atlas_rag.storage import EmbedderMismatchError, QdrantStore

if TYPE_CHECKING:
    from pathlib import Path


def _rand_vector(dim: int = 1024, seed: int | None = None) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


def _upsert(store: QdrantStore, rows: list[Any]) -> int:
    """Write ``(chunk_id, dense, sparse, payload)`` rows; a point id must be a UUID."""
    return store.upsert_points(
        [
            (str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)), chunk_id, dense, sparse, payload)
            for chunk_id, dense, sparse, payload in rows
        ]
    )


@pytest.fixture
def store(tmp_path: Path) -> QdrantStore:
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    s = QdrantStore(client=client, collection="atlas_test", vector_size=1024)
    s.ensure_collection()
    return s


def test_collection_is_idempotent(tmp_path: Path) -> None:
    """Calling ``ensure_collection`` twice does not raise."""
    client = QdrantClient(path=str(tmp_path / "qdrant"))
    s = QdrantStore(client=client, collection="atlas_test", vector_size=1024)
    s.ensure_collection()
    s.ensure_collection()
    assert s.count() == 0


def test_upsert_and_search_round_trip(store: QdrantStore) -> None:
    """A stored vector is the best match of itself."""
    target = _rand_vector(seed=1)
    rows = [
        (
            "doc-aaaa-p001-c000",
            target,
            None,  # no sparse vector: the search is dense only
            {
                "document_filename": "fiche_a.pdf",
                "page_number": 1,
                "chunk_type": "text",
                "language": "fr",
                "text": "fiche A page 1",
            },
        ),
        (
            "doc-bbbb-p001-c000",
            _rand_vector(seed=2),
            None,
            {
                "document_filename": "fiche_b.pdf",
                "page_number": 1,
                "chunk_type": "table",
                "language": "fr",
                "text": "fiche B page 1",
            },
        ),
    ]
    n = _upsert(store, rows)
    assert n == 2
    assert store.count() == 2

    hits = store.search(target, top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == "doc-aaaa-p001-c000"
    assert hits[0].score >= hits[1].score


def test_filter_narrows_results(store: QdrantStore) -> None:
    """A filter restricts the search to matching payloads."""
    rows = [
        (
            f"doc-x-p001-c00{i}",
            _rand_vector(seed=10 + i),
            None,
            {
                "document_filename": "fiche.pdf",
                "page_number": 1,
                "chunk_type": "table" if i % 2 == 0 else "text",
                "language": "fr",
            },
        )
        for i in range(6)
    ]
    _upsert(store, rows)

    table_only = store.search(
        _rand_vector(seed=99),
        top_k=10,
        filters={"chunk_type": "table"},
    )
    assert table_only, "expected at least one table hit"
    assert all(h.payload["chunk_type"] == "table" for h in table_only)


def test_chunk_id_preserved_across_upsert(store: QdrantStore) -> None:
    """The slug chunk id is returned although Qdrant point ids are UUIDs."""
    chunk_id = "doc-zzz-p007-c003"
    _upsert(
        store, [(chunk_id, _rand_vector(seed=42), None, {"chunk_type": "text", "language": "fr"})]
    )
    hits = store.search(_rand_vector(seed=42), top_k=1)
    assert hits[0].chunk_id == chunk_id


def test_hybrid_search_uses_both_branches(store: QdrantStore) -> None:
    """Hybrid search returns the best hit of each branch.

    Chunk A matches the query by its dense vector. Chunk B has an unrelated
    dense vector but carries the rare sparse term of the query.
    """
    target_dense = _rand_vector(seed=100)
    rows = [
        (
            "chunk-a",
            target_dense,
            None,
            {
                "document_filename": "a.pdf",
                "page_number": 1,
                "chunk_type": "text",
                "text": "match A",
            },
        ),
        (
            "chunk-b",
            _rand_vector(seed=200),
            ([42], [5.0]),  # rare sparse term
            {
                "document_filename": "b.pdf",
                "page_number": 1,
                "chunk_type": "text",
                "text": "match B",
            },
        ),
    ]
    _upsert(store, rows)

    hits = store.hybrid_search(
        dense_vector=target_dense,
        sparse_vector=([42], [3.0]),
        top_k=5,
    )
    chunk_ids = [h.chunk_id for h in hits]
    assert "chunk-a" in chunk_ids
    assert "chunk-b" in chunk_ids


def _visual_chunk(chunk_id: str, *, reference: str) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text="<!-- image -->",
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            document_id="d",
            document_filename=f"04-plan-{reference}.pdf",
            doc_slug=f"s-{reference.lower()}",
            page_number=1,
            chunk_type="image_page",
            language="fr",
            token_count=4,
            image_path="/tmp/page_001.png",
            created_at=now,
            updated_at=now,
            ingestion_id="i",
        ),
    )


def _text_chunk(chunk_id: str, text: str) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            document_id="d",
            document_filename="notes.pdf",
            doc_slug="s-notes",
            page_number=1,
            chunk_type="text",
            language="fr",
            token_count=max(1, len(text) // 4),
            created_at=now,
            updated_at=now,
            ingestion_id="i",
        ),
    )


def test_image_page_is_found_by_its_reference_through_the_sparse_branch(store: QdrantStore) -> None:
    """A drawing page is found by its part reference through the sparse branch.

    The page text is only ``<!-- image -->``; the reference reaches the sparse
    vocabulary through the header ``embedding_text`` adds. The dense vector of
    the page is unrelated to the query, so only the sparse branch can find it.
    """
    plan = _visual_chunk("plan-0142", reference="D-2024-0142")
    noise = [_text_chunk(f"noise-{i}", f"paragraphe technique numéro {i}") for i in range(8)]
    corpus = [plan, *noise]

    bm25 = HashedBM25()

    rows = []
    for _i, c in enumerate(corpus):
        sv = bm25.encode(embedding_text(c))
        sparse = (sv.indices, sv.values) if sv.indices else None
        # The plan's dense vector is far from the query and the noise is near
        # it, so the dense branch alone ranks the plan last.
        dense = _rand_vector(seed=999) if c is plan else _rand_vector(seed=1)
        rows.append(
            (
                c.metadata.chunk_id,
                dense,
                sparse,
                {**c.metadata.model_dump(mode="json"), "text": embedding_text(c)},
            )
        )
    _upsert(store, rows)

    query_dense = _rand_vector(seed=1)  # close to the noise, far from the plan
    sv_q = bm25.encode("plan D-2024-0142 cotes tolérances")
    hits = store.hybrid_search(
        dense_vector=query_dense,
        sparse_vector=(sv_q.indices, sv_q.values),
        top_k=5,
    )
    chunk_ids = [h.chunk_id for h in hits]
    assert "plan-0142" in chunk_ids, f"plan not surfaced by hybrid: {chunk_ids}"


def test_hybrid_search_falls_back_to_dense_when_sparse_empty(store: QdrantStore) -> None:
    """Without a sparse vector, hybrid search behaves like dense search."""
    target = _rand_vector(seed=50)
    _upsert(
        store,
        [
            (
                "c-only",
                target,
                None,
                {"document_filename": "x.pdf", "page_number": 1, "chunk_type": "text"},
            )
        ],
    )
    hits = store.hybrid_search(
        dense_vector=target,
        sparse_vector=None,
        top_k=5,
    )
    assert hits and hits[0].chunk_id == "c-only"


# --- A collection belongs to the embedder that filled it ---


def _store_for(client: QdrantClient, identity: str | None) -> QdrantStore:
    return QdrantStore(
        client=client, collection="atlas_embedder", vector_size=1024, embedder_identity=identity
    )


def test_a_collection_refuses_another_embedder_of_the_same_size() -> None:
    """Two embedders of the same size are told apart by the recorded identity."""
    client = QdrantClient(":memory:")
    _store_for(client, "cohere:embed-v4.0:1024").ensure_collection()

    _store_for(client, "cohere:embed-v4.0:1024").verify_embedder()
    with pytest.raises(EmbedderMismatchError, match=r"cohere:embed-v4\.0:1024.*local:BAAI/bge-m3"):
        _store_for(client, "local:BAAI/bge-m3:1024").verify_embedder()
    with pytest.raises(EmbedderMismatchError):
        _store_for(client, "local:BAAI/bge-m3:1024").ensure_collection()


def test_a_collection_without_a_recorded_embedder_is_used_as_is() -> None:
    """With no recorded embedder nothing can be compared, so nothing is refused."""
    client = QdrantClient(":memory:")
    _store_for(client, None).ensure_collection()
    _store_for(client, "local:BAAI/bge-m3:1024").verify_embedder()


def test_verifying_a_missing_collection_is_not_an_error() -> None:
    _store_for(QdrantClient(":memory:"), "cohere:embed-v4.0:1024").verify_embedder()
