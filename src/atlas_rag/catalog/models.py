"""What the catalogue returns to its callers."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from atlas_rag.catalog.states import DocumentStatus


class DocumentOut(BaseModel):
    """One document of the catalogue, as the HTTP API and the MCP tools show it."""

    doc_slug: str = Field(..., description="URL-safe identifier, unique in the corpus.")
    file_path: str = Field(..., description="Path relative to the corpus.")
    filename: str
    title: str = Field(..., description="First heading of the document, else its file stem.")
    language: str | None = Field(default=None, description="ISO 639-1 code, when detected.")
    page_count: int | None = None
    status: DocumentStatus = DocumentStatus.PENDING
    error: str | None = Field(default=None, description="Cause, when status is failed.")
    chunk_count: int | None = Field(default=None, description="Extracts indexed.")
    created_at: datetime | None = None
    updated_at: datetime | None = Field(
        default=None, description="Last change of status or content."
    )


class PaginatedDocuments(BaseModel):
    """One page of documents."""

    items: list[DocumentOut]
    total: int = Field(..., ge=0, description="Documents matching, across all pages.")
    page: int = Field(..., ge=1)
    page_size: int = Field(..., ge=1)
    pages: int = Field(..., ge=0)


class CorpusOverview(BaseModel):
    """What a corpus holds, in counts."""

    documents: int = Field(..., ge=0)
    pages: int = Field(..., ge=0, description="Pages of the documents whose count is known.")
    extracts: int = Field(..., ge=0, description="Extracts indexed.")
    by_status: dict[str, int] = Field(default_factory=dict)
    by_language: dict[str, int] = Field(
        default_factory=dict, description="Documents per language; 'unknown' when not detected."
    )
    by_file_type: dict[str, int] = Field(
        default_factory=dict, description="Documents per file extension, lower case."
    )
    last_updated_at: datetime | None = None


class DocumentFilters(BaseModel):
    """Conditions a listing can be restricted by. ``None`` means no condition."""

    model_config = ConfigDict(extra="forbid")

    language: str | None = None
    statuses: tuple[DocumentStatus, ...] | None = None
