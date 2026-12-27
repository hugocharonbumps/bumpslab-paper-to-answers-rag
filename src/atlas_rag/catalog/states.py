"""The ingestion states of a document."""

from __future__ import annotations

from enum import StrEnum


class DocumentStatus(StrEnum):
    """Where a document stands in its ingestion.

    A document goes ``pending`` → ``parsing`` → ``indexed``. Any stage can end in ``failed``; the cause is then stored in
    the document's ``error``.
    """

    PENDING = "pending"
    PARSING = "parsing"
    INDEXED = "indexed"
    FAILED = "failed"
