"""The document catalogue: rows, listing, search and tenant isolation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from atlas_rag.catalog import (
    DocumentCatalogStore,
    DocumentFilters,
    DocumentStatus,
    build_search_blob,
    document_id,
    escape_like,
    path_to_slug,
)

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import async_sessionmaker


async def _add(store: DocumentCatalogStore, path: str, **fields: object) -> uuid.UUID:
    filename = path.rsplit("/", 1)[-1]
    values: dict[str, object] = {
        "storage_key": f"tenants/{store.tenant_id}/documents/{path}",
        "file_path": path,
        "filename": filename,
        "title": filename.rsplit(".", 1)[0],
    }
    return await store.upsert_document(**{**values, **fields})  # type: ignore[arg-type]


# ── Slugs and search blobs ───────────────────────────────────────────


def test_a_slug_uses_the_whole_path_and_folds_accents() -> None:
    assert path_to_slug("Pompes/Série 200/Manuel d'entretien.PDF") == (
        "pompes-serie-200-manuel-d-entretien"
    )
    assert path_to_slug("a/datasheet.pdf") != path_to_slug("b/datasheet.pdf")
    assert path_to_slug("README") == "readme"
    assert path_to_slug("archive.v2/notes") == "archive-v2-notes"


def test_the_search_blob_is_lower_cased_and_skips_empty_fields() -> None:
    assert build_search_blob(filename="Pump.PDF", title="Pump Manual") == "pump.pdf ¦ pump manual"
    assert build_search_blob(filename="pump.pdf", title="  ") == "pump.pdf"


def test_like_wildcards_are_escaped() -> None:
    assert escape_like("50%_a\\b") == "50\\%\\_a\\\\b"


# ── Rows ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tenant", ["", "   "])
def test_a_store_needs_a_tenant(catalog_session_factory: async_sessionmaker, tenant: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        DocumentCatalogStore(catalog_session_factory, tenant)


async def test_a_document_is_created_pending_and_read_back(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    doc_id = await _add(store, "manuals/pump.pdf", content_sha256="a" * 64, byte_size=10)
    assert doc_id == document_id("acme", "tenants/acme/documents/manuals/pump.pdf")

    document = await store.get_document("manuals-pump")
    assert document is not None
    assert (document.filename, document.title, document.file_path) == (
        "pump.pdf",
        "pump",
        "manuals/pump.pdf",
    )
    assert document.status is DocumentStatus.PENDING
    assert document.created_at is not None

    record = await store.get_by_id(doc_id)
    assert record is not None and record == await store.get_document_record("manuals-pump")
    assert record.content_sha256 == "a" * 64
    assert record.storage_key == "tenants/acme/documents/manuals/pump.pdf"


async def test_an_unknown_document_is_none(catalog_session_factory: async_sessionmaker) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    assert await store.get_document("nope") is None
    assert await store.get_document_record("nope") is None


async def test_depositing_again_updates_the_same_row(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    first = await _add(store, "pump.pdf", content_sha256="a" * 64)
    await store.update_status(first, status=DocumentStatus.FAILED, error="parse: boom")
    created = (await store.get_document("pump")).created_at  # type: ignore[union-attr]

    second = await _add(store, "pump.pdf", content_sha256="b" * 64)
    assert second == first
    assert (await store.list_documents()).total == 1
    document = await store.get_document("pump")
    assert document is not None
    assert document.status is DocumentStatus.PENDING and document.error is None
    assert document.created_at == created
    assert (await store.get_by_id(first)).content_sha256 == "b" * 64  # type: ignore[union-attr]


async def test_status_changes_are_recorded(catalog_session_factory: async_sessionmaker) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    doc_id = await _add(store, "pump.pdf")
    before = (await store.get_document("pump")).updated_at  # type: ignore[union-attr]

    await store.update_status(doc_id, status=DocumentStatus.FAILED, error="embed: down")
    failed = await store.get_document("pump")
    assert failed is not None
    assert (failed.status, failed.error) == (DocumentStatus.FAILED, "embed: down")

    await store.update_status(
        doc_id, status=DocumentStatus.INDEXED, chunk_count=12, indexed_at=datetime.now(UTC)
    )
    indexed = await store.get_document("pump")
    assert indexed is not None
    assert (indexed.status, indexed.error, indexed.chunk_count) == (
        DocumentStatus.INDEXED,
        None,
        12,
    )
    assert indexed.updated_at is not None and before is not None
    assert indexed.updated_at >= before


async def test_describe_records_what_parsing_learnt(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    doc_id = await _add(store, "doc-0042.pdf")
    await store.describe(doc_id, title="Centrifugal pump manual", language="en", page_count=18)
    document = await store.get_document("doc-0042")
    assert document is not None
    assert (document.title, document.language, document.page_count) == (
        "Centrifugal pump manual",
        "en",
        18,
    )
    # The new title is searchable, and so is the file name still.
    assert (await store.list_documents(query="centrifugal")).total == 1
    assert (await store.list_documents(query="doc-0042")).total == 1

    # Empty values keep what is stored.
    await store.describe(doc_id, title="  ", language=None, page_count=None)
    assert await store.get_document("doc-0042") == document


async def test_delete_removes_the_row(catalog_session_factory: async_sessionmaker) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    doc_id = await _add(store, "pump.pdf")
    assert await store.delete_by_id(doc_id) is True
    assert await store.delete_by_id(doc_id) is False
    assert await store.get_document("pump") is None


# ── Listing ──────────────────────────────────────────────────────────


async def test_the_listing_is_sorted_by_path_and_paginated(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    for path in ("b/2.pdf", "a/1.pdf", "c/3.pdf"):
        await _add(store, path)
    first = await store.list_documents(page=1, page_size=2)
    assert [d.file_path for d in first.items] == ["a/1.pdf", "b/2.pdf"]
    assert (first.total, first.pages, first.page, first.page_size) == (3, 2, 1, 2)
    second = await store.list_documents(page=2, page_size=2)
    assert [d.file_path for d in second.items] == ["c/3.pdf"]


async def test_the_query_matches_name_and_title_whatever_the_case(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    await _add(store, "manuals/Pump_100%.pdf", title="Installation Guide")
    await _add(store, "manuals/valve.pdf", title="Valve data sheet")
    assert [d.filename for d in (await store.list_documents(query="GUIDE")).items] == [
        "Pump_100%.pdf"
    ]
    assert (await store.list_documents(query="valve")).total == 1
    # Wildcards in the query are matched literally.
    assert (await store.list_documents(query="100%")).total == 1
    assert (await store.list_documents(query="%")).total == 1
    assert (await store.list_documents(query="_")).total == 1


async def test_the_listing_filters_on_language_and_status(
    catalog_session_factory: async_sessionmaker,
) -> None:
    store = DocumentCatalogStore(catalog_session_factory, "acme")
    german = await _add(store, "de.pdf")
    await store.describe(german, language="de")
    failed = await _add(store, "bad.pdf")
    await store.update_status(failed, status=DocumentStatus.FAILED, error="parse: x")
    await _add(store, "new.pdf")

    by_language = await store.list_documents(filters=DocumentFilters(language="de"))
    assert [d.filename for d in by_language.items] == ["de.pdf"]
    by_status = await store.list_documents(
        filters=DocumentFilters(statuses=(DocumentStatus.FAILED,))
    )
    assert [d.filename for d in by_status.items] == ["bad.pdf"]


# ── Tenants ──────────────────────────────────────────────────────────


async def test_two_tenants_never_see_each_other(
    catalog_session_factory: async_sessionmaker,
) -> None:
    acme = DocumentCatalogStore(catalog_session_factory, "acme")
    globex = DocumentCatalogStore(catalog_session_factory, "globex")
    acme_id = await _add(acme, "pump.pdf")
    globex_id = await _add(globex, "pump.pdf")
    assert acme_id != globex_id

    assert (await acme.list_documents()).total == 1
    assert await globex.get_by_id(acme_id) is None
    await globex.update_status(acme_id, status=DocumentStatus.FAILED, error="x")
    await globex.describe(acme_id, title="taken over")
    assert await globex.delete_by_id(acme_id) is False

    untouched = await acme.get_document("pump")
    assert untouched is not None
    assert (untouched.status, untouched.title) == (DocumentStatus.PENDING, "pump")
