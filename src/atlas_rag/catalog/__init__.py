"""The document catalogue: which documents a tenant has, and their state."""

from __future__ import annotations

from atlas_rag.catalog.identity import (
    DOCUMENT_NAMESPACE,
    chunk_id,
    document_id,
    normalise_key,
    path_to_slug,
)
from atlas_rag.catalog.models import (
    CorpusOverview,
    DocumentFilters,
    DocumentOut,
    PaginatedDocuments,
)
from atlas_rag.catalog.schema import CATALOG_METADATA, documents_table
from atlas_rag.catalog.search import build_search_blob, escape_like
from atlas_rag.catalog.states import DocumentStatus
from atlas_rag.catalog.store import DocumentCatalogStore, DocumentRecord

__all__ = [
    "CATALOG_METADATA",
    "DOCUMENT_NAMESPACE",
    "CorpusOverview",
    "DocumentCatalogStore",
    "DocumentFilters",
    "DocumentOut",
    "DocumentRecord",
    "DocumentStatus",
    "PaginatedDocuments",
    "build_search_blob",
    "chunk_id",
    "document_id",
    "documents_table",
    "escape_like",
    "normalise_key",
    "path_to_slug",
]
