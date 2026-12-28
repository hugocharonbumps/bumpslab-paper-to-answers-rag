"""The catalogue of one tenant's documents.

:class:`DocumentCatalogStore` reads and writes the ``documents`` table for a
single tenant, fixed at construction. Every statement filters on that tenant,
so no method can reach another tenant's rows.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, cast

import sqlalchemy as sa

from atlas_rag.catalog.identity import document_id as compute_document_id
from atlas_rag.catalog.identity import path_to_slug
from atlas_rag.catalog.models import (
    CorpusOverview,
    DocumentFilters,
    DocumentOut,
    PaginatedDocuments,
)
from atlas_rag.catalog.schema import documents_table
from atlas_rag.catalog.search import build_search_blob, escape_like
from atlas_rag.catalog.states import DocumentStatus

if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy import CursorResult
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

# Columns an upsert never overwrites on an existing row.
_IMMUTABLE_ON_CONFLICT = frozenset({"id", "tenant_id", "storage_key", "created_at"})


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """A document with its internal fields, for the ingestion pipeline.

    Unlike :class:`~atlas_rag.catalog.models.DocumentOut` it carries the id,
    the storage key and the content hash, which are not shown to API callers.
    """

    id: uuid.UUID
    tenant_id: str
    storage_key: str
    file_path: str
    doc_slug: str
    filename: str
    title: str
    content_sha256: str | None
    status: DocumentStatus
    chunk_count: int | None


def _to_document_out(row: sa.RowMapping) -> DocumentOut:
    return DocumentOut(
        doc_slug=row["doc_slug"],
        file_path=row["file_path"],
        filename=row["filename"],
        title=row["title"],
        language=row["language"],
        page_count=row["page_count"],
        status=DocumentStatus(row["status"]),
        error=row["error"],
        chunk_count=row["chunk_count"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _to_record(row: sa.RowMapping) -> DocumentRecord:
    return DocumentRecord(
        id=row["id"],
        tenant_id=row["tenant_id"],
        storage_key=row["storage_key"],
        file_path=row["file_path"],
        doc_slug=row["doc_slug"],
        filename=row["filename"],
        title=row["title"],
        content_sha256=row["content_sha256"],
        status=DocumentStatus(row["status"]),
        chunk_count=row["chunk_count"],
    )


class DocumentCatalogStore:
    """Reads and writes the documents of one tenant.

    Args:
        session_factory: Opens the database sessions.
        tenant_id: The tenant every statement is restricted to.

    Raises:
        ValueError: If ``tenant_id`` is empty.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], tenant_id: str) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("DocumentCatalogStore requires a non-empty tenant_id.")
        self._session_factory = session_factory
        self.tenant_id = tenant_id

    def _mine(self) -> sa.ColumnElement[bool]:
        return documents_table.c.tenant_id == self.tenant_id

    async def list_documents(
        self,
        *,
        filters: DocumentFilters | None = None,
        query: str | None = None,
        page: int = 1,
        page_size: int = 50,
    ) -> PaginatedDocuments:
        """List documents by path, filtered and paginated.

        Args:
            filters: Conditions on language and status.
            query: Case-insensitive text matched against file name and title.
            page: Page to return, from 1.
            page_size: Documents per page.
        """
        table = documents_table
        conditions = [self._mine()]
        filters = filters or DocumentFilters()
        if filters.language:
            conditions.append(table.c.language == filters.language)
        if filters.statuses:
            conditions.append(table.c.status.in_([str(status) for status in filters.statuses]))
        needle = (query or "").strip().lower()
        if needle:
            conditions.append(table.c.search_blob.like(f"%{escape_like(needle)}%", escape="\\"))

        async with self._session_factory() as session:
            total = (
                await session.execute(
                    sa.select(sa.func.count()).select_from(table).where(*conditions)
                )
            ).scalar_one()
            # Byte order on PostgreSQL, whose default collation depends on the
            # database locale: the listing must not change between servers.
            dialect = session.bind.dialect.name if session.bind is not None else ""
            by_path = (
                table.c.file_path.collate("C") if dialect == "postgresql" else table.c.file_path
            )
            rows = (
                (
                    await session.execute(
                        sa.select(table)
                        .where(*conditions)
                        .order_by(by_path, table.c.id)
                        .offset((page - 1) * page_size)
                        .limit(page_size)
                    )
                )
                .mappings()
                .all()
            )
        return PaginatedDocuments(
            items=[_to_document_out(row) for row in rows],
            total=total,
            page=page,
            page_size=page_size,
            pages=math.ceil(total / page_size) if page_size else 0,
        )

    async def overview(self) -> CorpusOverview:
        """Count this tenant's documents, pages and extracts, by status, language and type."""
        table = documents_table
        async with self._session_factory() as session:
            rows = (
                await session.execute(
                    sa.select(
                        table.c.filename,
                        table.c.language,
                        table.c.status,
                        table.c.page_count,
                        table.c.chunk_count,
                        table.c.updated_at,
                    ).where(self._mine())
                )
            ).all()
        updates = [row.updated_at for row in rows if row.updated_at is not None]
        return CorpusOverview(
            documents=len(rows),
            pages=sum(row.page_count or 0 for row in rows),
            extracts=sum(row.chunk_count or 0 for row in rows),
            by_status=_counted(str(row.status) for row in rows),
            by_language=_counted(row.language or "unknown" for row in rows),
            by_file_type=_counted(
                PurePath(row.filename).suffix.lstrip(".").lower() or "none" for row in rows
            ),
            last_updated_at=max(updates) if updates else None,
        )

    async def _one(self, condition: sa.ColumnElement[bool]) -> sa.RowMapping | None:
        async with self._session_factory() as session:
            return (
                (await session.execute(sa.select(documents_table).where(self._mine(), condition)))
                .mappings()
                .first()
            )

    async def get_document(self, doc_slug: str) -> DocumentOut | None:
        """The document with this slug, or ``None``."""
        row = await self._one(documents_table.c.doc_slug == doc_slug)
        return _to_document_out(row) if row is not None else None

    async def get_document_record(self, doc_slug: str) -> DocumentRecord | None:
        """The internal record of the document with this slug, or ``None``."""
        row = await self._one(documents_table.c.doc_slug == doc_slug)
        return _to_record(row) if row is not None else None

    async def get_by_id(self, document_id: uuid.UUID) -> DocumentRecord | None:
        """The internal record of the document with this id, or ``None``."""
        row = await self._one(documents_table.c.id == document_id)
        return _to_record(row) if row is not None else None

    async def upsert_document(
        self,
        *,
        storage_key: str,
        file_path: str,
        filename: str,
        title: str,
        media_type: str | None = None,
        byte_size: int | None = None,
        content_sha256: str | None = None,
        status: DocumentStatus = DocumentStatus.PENDING,
    ) -> uuid.UUID:
        """Create the document stored at ``storage_key``, or replace its row.

        The id is derived from the tenant and the storage key, so depositing
        the same file again updates the same row.

        Returns:
            The id of the document.
        """
        doc_id = compute_document_id(self.tenant_id, storage_key)
        filename = await self._cited_name_for(doc_id, file_path, filename)
        now = datetime.now(UTC)
        values: dict[str, Any] = {
            "id": doc_id,
            "tenant_id": self.tenant_id,
            "storage_key": storage_key,
            "file_path": file_path,
            "doc_slug": await self._slug_for(doc_id, file_path),
            "filename": filename,
            "title": title,
            "media_type": media_type,
            "byte_size": byte_size,
            "content_sha256": content_sha256,
            "search_blob": build_search_blob(filename=filename, title=title),
            "status": str(status),
            "error": None,
            "created_at": now,
            "updated_at": now,
        }
        async with self._session_factory() as session:
            dialect = session.bind.dialect.name if session.bind is not None else ""
            await session.execute(_upsert_statement(dialect, values))
            await session.commit()
        return doc_id

    async def _cited_name_for(self, doc_id: uuid.UUID, file_path: str, filename: str) -> str:
        """The name document ``doc_id`` is cited by: the one it has, else a free one.

        A citation is ``[file, page N]``: two files of the same name in two
        folders would be cited alike, and a reader could not tell which one a
        value comes from. The second one is cited by its path in the corpus.
        """
        own = await self._one(documents_table.c.id == doc_id)
        if own is not None:
            return str(own.filename)
        if await self._one(documents_table.c.filename == filename) is None:
            return filename
        return file_path

    async def _slug_for(self, doc_id: uuid.UUID, file_path: str) -> str:
        """The slug of document ``doc_id``: the one it has, else a free one.

        ``path_to_slug`` drops the extension and folds punctuation, so
        ``pump.pdf`` and ``pump.docx`` map to the same slug, and a name without
        a Latin letter or digit maps to none. The second document then takes
        the slug followed by the start of its id, which never changes.
        """
        own = await self._one(documents_table.c.id == doc_id)
        if own is not None:
            return str(own.doc_slug)
        slug = path_to_slug(file_path)
        if slug and await self._one(documents_table.c.doc_slug == slug) is None:
            return slug
        return f"{slug}-{doc_id.hex[:8]}".lstrip("-")

    async def update_status(
        self,
        document_id: uuid.UUID,
        *,
        status: DocumentStatus,
        error: str | None = None,
        chunk_count: int | None = None,
        indexed_at: datetime | None = None,
    ) -> None:
        """Move a document to ``status``."""
        table = documents_table
        async with self._session_factory() as session:
            await session.execute(
                table.update()
                .where(self._mine(), table.c.id == document_id)
                .values(
                    status=str(status),
                    error=error,
                    chunk_count=chunk_count,
                    indexed_at=indexed_at,
                    updated_at=datetime.now(UTC),
                )
            )
            await session.commit()

    async def describe(
        self,
        document_id: uuid.UUID,
        *,
        title: str | None = None,
        language: str | None = None,
        page_count: int | None = None,
    ) -> None:
        """Record what parsing learnt about a document.

        Arguments left to ``None`` or empty keep the stored value.
        """
        table = documents_table
        async with self._session_factory() as session:
            row = (
                (
                    await session.execute(
                        sa.select(table).where(self._mine(), table.c.id == document_id)
                    )
                )
                .mappings()
                .first()
            )
            if row is None:
                return
            values: dict[str, Any] = {}
            title = (title or "").strip()
            if title and title != row["title"]:
                values["title"] = title
                values["search_blob"] = build_search_blob(filename=row["filename"], title=title)
            if language:
                values["language"] = language
            if page_count:
                values["page_count"] = page_count
            if values:
                await session.execute(
                    table.update().where(self._mine(), table.c.id == document_id).values(**values)
                )
                await session.commit()

    async def delete_by_id(self, document_id: uuid.UUID) -> bool:
        """Delete a document's row. Returns whether a row was deleted."""
        table = documents_table
        async with self._session_factory() as session:
            result = await session.execute(
                table.delete().where(self._mine(), table.c.id == document_id)
            )
            await session.commit()
        return bool(cast("CursorResult[Any]", result).rowcount)


def _counted(values: Iterable[str]) -> dict[str, int]:
    """Occurrences of each value, the most frequent first, then by name."""
    counts = Counter(values)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _upsert_statement(dialect: str, values: dict[str, Any]) -> Any:
    """An insert that updates the existing row of ``(tenant_id, storage_key)``."""
    statement: Any
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as postgresql_insert

        statement = postgresql_insert(documents_table).values(**values)
    else:
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        statement = sqlite_insert(documents_table).values(**values)
    return statement.on_conflict_do_update(
        index_elements=[documents_table.c.tenant_id, documents_table.c.storage_key],
        set_={
            column: getattr(statement.excluded, column)
            for column in values
            if column not in _IMMUTABLE_ON_CONFLICT
        },
    )
