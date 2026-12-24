"""The ``documents`` table.

Defined with SQLAlchemy Core so that it can be created on PostgreSQL and on
SQLite alike. Every row belongs to one tenant, and every query of
:class:`~atlas_rag.catalog.store.DocumentCatalogStore` filters on it.
"""

from __future__ import annotations

import sqlalchemy as sa

from atlas_rag.catalog.states import DocumentStatus

CATALOG_METADATA = sa.MetaData()

documents_table = sa.Table(
    "documents",
    CATALOG_METADATA,
    # Derived from (tenant_id, storage_key): see atlas_rag.catalog.identity.
    sa.Column("id", sa.Uuid(), primary_key=True),
    sa.Column("tenant_id", sa.Text(), nullable=False),
    # Where the file is stored. Never changes once the row exists.
    sa.Column("storage_key", sa.Text(), nullable=False),
    # The path of the document relative to the corpus: its identity for users.
    sa.Column("file_path", sa.Text(), nullable=False),
    sa.Column("doc_slug", sa.Text(), nullable=False),
    sa.Column("filename", sa.Text(), nullable=False),
    sa.Column("title", sa.Text(), nullable=False),
    sa.Column("media_type", sa.Text(), nullable=True),
    sa.Column("byte_size", sa.BigInteger(), nullable=True),
    sa.Column("content_sha256", sa.CHAR(64), nullable=True),
    sa.Column("page_count", sa.Integer(), nullable=True),
    sa.Column("language", sa.Text(), nullable=True),
    sa.Column("search_blob", sa.Text(), nullable=False, server_default=""),
    sa.Column("status", sa.Text(), nullable=False, server_default=DocumentStatus.PENDING.value),
    sa.Column("error", sa.Text(), nullable=True),
    sa.Column("chunk_count", sa.Integer(), nullable=True),
    sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=True),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    sa.UniqueConstraint("tenant_id", "storage_key", name="uq_documents_tenant_storage_key"),
    sa.UniqueConstraint("tenant_id", "doc_slug", name="uq_documents_tenant_doc_slug"),
    sa.Index("ix_documents_tenant_path", "tenant_id", "file_path"),
)
