"""Corpus file storage, and its tenant-scoped wrapper.

The wrapper must not read, write or delete outside ``tenants/<tenant_id>/``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from atlas_rag.storage.corpus_storage import (
    CorpusStorageError,
    LocalCorpusStorage,
    build_corpus_storage,
)
from atlas_rag.storage.tenant_scoped_corpus_storage import (
    TENANT_STORAGE_PREFIX,
    TenantScopedCorpusStorage,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture()
def corpus(tmp_path: Path) -> Path:
    (tmp_path / "index.json").write_text('{"documents": []}')
    pdf_dir = tmp_path / "projects" / "a1"
    pdf_dir.mkdir(parents=True)
    (pdf_dir / "doc.pdf").write_bytes(b"%PDF-1.4 hello")
    return tmp_path


class TestLocalCorpusStorage:
    def test_exists_and_read_bytes(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        assert store.exists("index.json")
        assert store.read_bytes("projects/a1/doc.pdf") == b"%PDF-1.4 hello"

    def test_missing_key(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        assert not store.exists("nope.pdf")
        with pytest.raises(CorpusStorageError):
            store.read_bytes("nope.pdf")

    def test_open_stream_chunks(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        with store.open_stream("projects/a1/doc.pdf") as stream:
            assert stream.read().startswith(b"%PDF-")

    def test_path_traversal_is_blocked(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        with pytest.raises(CorpusStorageError):
            store.exists("../../../etc/passwd")

    def test_write_then_read_round_trips(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        store.write_bytes("uploads/abc/report.pdf", b"%PDF-1.4 fresh upload")
        assert store.exists("uploads/abc/report.pdf")
        assert store.read_bytes("uploads/abc/report.pdf") == b"%PDF-1.4 fresh upload"

    def test_write_creates_parent_directories(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        store.write_bytes("uploads/new/nested/dir/file.pdf", b"data")
        assert (corpus / "uploads" / "new" / "nested" / "dir" / "file.pdf").is_file()

    def test_delete_removes_the_file(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        store.write_bytes("uploads/x/file.pdf", b"data")
        store.delete("uploads/x/file.pdf")
        assert not store.exists("uploads/x/file.pdf")

    def test_delete_is_a_noop_when_missing(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        store.delete("uploads/never-existed.pdf")  # must not raise


class _S3Settings:
    """Settings stub with the attributes ``build_corpus_storage`` reads."""

    def __init__(self, **kw: object) -> None:
        self.corpus_storage_backend = kw.get("corpus_storage_backend", "local")
        self.corpus_path = kw.get("corpus_path")
        self.s3_endpoint_url = kw.get("s3_endpoint_url")
        self.s3_bucket = kw.get("s3_bucket")
        self.s3_region = kw.get("s3_region")
        self.s3_prefix = kw.get("s3_prefix", "")


class TestBuildCorpusStorage:
    def test_local_with_path(self, tmp_path: Path) -> None:
        store = build_corpus_storage(_S3Settings(corpus_path=tmp_path))  # type: ignore[arg-type]
        assert isinstance(store, LocalCorpusStorage)

    def test_local_without_path_is_none(self) -> None:
        assert build_corpus_storage(_S3Settings()) is None  # type: ignore[arg-type]

    def test_s3_misconfigured_is_none(self) -> None:
        s = _S3Settings(corpus_storage_backend="s3")  # no bucket, no endpoint
        assert build_corpus_storage(s) is None  # type: ignore[arg-type]


# --- TenantScopedCorpusStorage ---


class TestTenantScopedCorpusStorageConstruction:
    @pytest.mark.parametrize("bad_tenant", ["", "   "])
    def test_cannot_construct_without_a_tenant_id(self, corpus: Path, bad_tenant: str) -> None:
        raw = LocalCorpusStorage(corpus)
        with pytest.raises(ValueError, match="tenant_id"):
            TenantScopedCorpusStorage(raw, bad_tenant)


class TestScopedKey:
    def test_adds_the_tenant_prefix(self, corpus: Path) -> None:
        scoped = TenantScopedCorpusStorage(LocalCorpusStorage(corpus), "tenant-a")
        key = scoped.scoped_key("uploads/abc/file.pdf")
        assert key == f"{TENANT_STORAGE_PREFIX}/tenant-a/uploads/abc/file.pdf"

    @pytest.mark.parametrize(
        "relative", ["", "  ", "../escape.pdf", "uploads/../../escape.pdf", "uploads//file.pdf"]
    )
    def test_rejects_unsafe_relative_keys(self, corpus: Path, relative: str) -> None:
        scoped = TenantScopedCorpusStorage(LocalCorpusStorage(corpus), "tenant-a")
        with pytest.raises(CorpusStorageError):
            scoped.scoped_key(relative)


class TestTenantScopedCorpusStorageRoundTrip:
    def test_write_then_read_round_trips(self, corpus: Path) -> None:
        scoped = TenantScopedCorpusStorage(LocalCorpusStorage(corpus), "tenant-a")
        key = scoped.scoped_key("uploads/x/report.pdf")
        scoped.write_bytes(key, b"%PDF-1.4 tenant a report")
        assert scoped.exists(key)
        assert scoped.read_bytes(key) == b"%PDF-1.4 tenant a report"
        with scoped.open_stream(key) as f:
            assert f.read() == b"%PDF-1.4 tenant a report"

    def test_delete_removes_the_object(self, corpus: Path) -> None:
        scoped = TenantScopedCorpusStorage(LocalCorpusStorage(corpus), "tenant-a")
        key = scoped.scoped_key("uploads/x/report.pdf")
        scoped.write_bytes(key, b"data")
        scoped.delete(key)
        assert not scoped.exists(key)

    def test_two_uploads_land_in_distinct_files(self, corpus: Path) -> None:
        scoped = TenantScopedCorpusStorage(LocalCorpusStorage(corpus), "tenant-a")
        key_1 = scoped.scoped_key("documents/a/report.pdf")
        key_2 = scoped.scoped_key("documents/b/report.pdf")
        scoped.write_bytes(key_1, b"first")
        scoped.write_bytes(key_2, b"second")
        assert scoped.read_bytes(key_1) == b"first"
        assert scoped.read_bytes(key_2) == b"second"


class TestTenantScopedCorpusStorageIsolation:
    """Tenant A cannot reach anything under tenant B's prefix."""

    def test_cannot_read_a_key_under_another_tenants_prefix(self, corpus: Path) -> None:
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        scoped_b = TenantScopedCorpusStorage(raw, "tenant-b")
        secret_key = scoped_b.scoped_key("uploads/x/secret.pdf")
        scoped_b.write_bytes(secret_key, b"tenant B secret content")

        with pytest.raises(CorpusStorageError):
            scoped_a.read_bytes(secret_key)

    def test_cannot_write_into_another_tenants_prefix(self, corpus: Path) -> None:
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        other_tenants_key = f"{TENANT_STORAGE_PREFIX}/tenant-b/uploads/x/injected.pdf"
        with pytest.raises(CorpusStorageError):
            scoped_a.write_bytes(other_tenants_key, b"malicious payload")
        assert not raw.exists(other_tenants_key)

    def test_cannot_delete_a_key_under_another_tenants_prefix(self, corpus: Path) -> None:
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        scoped_b = TenantScopedCorpusStorage(raw, "tenant-b")
        secret_key = scoped_b.scoped_key("uploads/x/secret.pdf")
        scoped_b.write_bytes(secret_key, b"tenant B secret content")

        with pytest.raises(CorpusStorageError):
            scoped_a.delete(secret_key)
        assert raw.exists(secret_key), "the refused delete must not touch tenant B's object"

    def test_traversal_cannot_escape_into_another_tenants_prefix(self, corpus: Path) -> None:
        """A key that starts with tenant A's prefix but walks into B's with ``..``."""
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        scoped_b = TenantScopedCorpusStorage(raw, "tenant-b")
        secret_key = scoped_b.scoped_key("uploads/x/secret.pdf")
        scoped_b.write_bytes(secret_key, b"tenant B secret content")

        escaping_key = f"{TENANT_STORAGE_PREFIX}/tenant-a/../tenant-b/uploads/x/secret.pdf"
        with pytest.raises(CorpusStorageError):
            scoped_a.read_bytes(escaping_key)

    def test_windows_separator_traversal_cannot_escape_either(self, corpus: Path) -> None:
        """Backslashes are normalised, so the same check catches them."""
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        scoped_b = TenantScopedCorpusStorage(raw, "tenant-b")
        secret_key = scoped_b.scoped_key("uploads/x/secret.pdf")
        scoped_b.write_bytes(secret_key, b"tenant B secret content")

        escaping_key = f"{TENANT_STORAGE_PREFIX}\\tenant-a\\..\\tenant-b\\uploads\\x\\secret.pdf"
        with pytest.raises(CorpusStorageError):
            scoped_a.read_bytes(escaping_key)

    def test_two_tenants_can_use_the_same_relative_key_independently(self, corpus: Path) -> None:
        """Two distinct objects, each readable only by its own tenant."""
        raw = LocalCorpusStorage(corpus)
        scoped_a = TenantScopedCorpusStorage(raw, "tenant-a")
        scoped_b = TenantScopedCorpusStorage(raw, "tenant-b")
        relative = "uploads/fixed-id/report.pdf"
        key_a = scoped_a.scoped_key(relative)
        key_b = scoped_b.scoped_key(relative)
        assert key_a != key_b

        scoped_a.write_bytes(key_a, b"tenant A content")
        scoped_b.write_bytes(key_b, b"tenant B content")

        assert scoped_a.read_bytes(key_a) == b"tenant A content"
        assert scoped_b.read_bytes(key_b) == b"tenant B content"
        with pytest.raises(CorpusStorageError):
            scoped_a.read_bytes(key_b)
