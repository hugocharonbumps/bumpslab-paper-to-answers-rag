"""Tenant-scoped wrapper around a ``CorpusStorage``.

Every key of a tenant lives under ``tenants/<tenant_id>/``. The wrapper cannot
be built without a tenant, builds that prefix itself, and checks it again on
every read, write and delete. A key that belongs to another tenant, or that
carries a ``..`` or empty path segment, is refused before the wrapped storage
is touched.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from atlas_rag.storage.corpus_storage import CorpusStorageError

if TYPE_CHECKING:
    from atlas_rag.storage.corpus_storage import CorpusStorage

#: Top-level folder under which every tenant-scoped key lives.
TENANT_STORAGE_PREFIX = "tenants"


def _segments(key: str) -> list[str]:
    return key.strip().replace("\\", "/").split("/")


def _has_unsafe_segment(segments: list[str]) -> bool:
    return any(seg in ("", ".", "..") for seg in segments)


def page_raster_relative_path(document_id: str, page_number: int) -> str:
    """Return the relative key of a rendered page image.

    The key is ``pages/<document_id>/page_042.png``. It is deterministic, so
    ingesting a document again overwrites its page images instead of adding
    copies.

    Raises:
        CorpusStorageError: ``document_id`` is empty or carries an unsafe path
            segment, or ``page_number`` is below 1.
    """
    if page_number < 1:
        raise CorpusStorageError(f"page numbers start at 1, got {page_number}")
    return f"{page_raster_relative_folder(document_id)}/page_{page_number:03d}.png"


def page_raster_relative_folder(document_id: str) -> str:
    """Return the relative folder of a document's page images: ``pages/<document_id>``.

    Raises:
        CorpusStorageError: ``document_id`` is empty or carries an unsafe path
            segment.
    """
    segments = _segments(document_id)
    if not document_id.strip() or _has_unsafe_segment(segments):
        raise CorpusStorageError(f"invalid document_id for a page raster: {document_id!r}")
    return f"pages/{'/'.join(segments)}"


class TenantScopedCorpusStorage:
    """A ``CorpusStorage`` that can only reach one tenant's keys.

    Every method validates its key with :meth:`_own` before calling the
    wrapped storage.

    Raises:
        ValueError: ``tenant_id`` is empty or blank.
    """

    def __init__(self, storage: CorpusStorage, tenant_id: str) -> None:
        if not tenant_id or not tenant_id.strip():
            raise ValueError("TenantScopedCorpusStorage requires a non-empty tenant_id.")
        self._storage = storage
        self.tenant_id = tenant_id
        self._prefix = f"{TENANT_STORAGE_PREFIX}/{tenant_id}/"

    def scoped_key(self, relative_key: str) -> str:
        """Return the full key of ``relative_key`` inside this tenant's prefix.

        This is the only place the tenant prefix is built, so callers never
        assemble it themselves.

        Raises:
            CorpusStorageError: ``relative_key`` is empty or carries a ``.``,
                ``..`` or empty path segment.
        """
        segments = _segments(relative_key)
        if not relative_key.strip() or _has_unsafe_segment(segments):
            raise CorpusStorageError(f"invalid relative storage key: {relative_key!r}")
        return f"{self._prefix}{'/'.join(segments)}"

    def _own(self, key: str) -> str:
        """Return ``key`` normalised, or raise if it is outside this tenant's prefix.

        Unsafe path segments are refused here because the wrapped storage only
        guards its own root (and S3 guards nothing): ``tenants/a/../b/x`` stays
        under the root while leaving tenant ``a``.
        """
        segments = _segments(key)
        if _has_unsafe_segment(segments):
            raise CorpusStorageError(f"invalid storage key: {key!r}")
        normalised = "/".join(segments)
        if not normalised.startswith(self._prefix):
            raise CorpusStorageError(
                f"key {key!r} is outside tenant {self.tenant_id!r}'s storage prefix"
            )
        return normalised

    def exists(self, key: str) -> bool:
        return self._storage.exists(self._own(key))

    def read_bytes(self, key: str) -> bytes:
        return self._storage.read_bytes(self._own(key))

    def write_bytes(self, key: str, data: bytes) -> None:
        self._storage.write_bytes(self._own(key), data)

    def delete(self, key: str) -> None:
        self._storage.delete(self._own(key))

    def delete_prefix(self, prefix: str) -> None:
        self._storage.delete_prefix(self._own(prefix))
