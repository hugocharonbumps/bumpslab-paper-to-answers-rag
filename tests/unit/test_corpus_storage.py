"""Corpus file storage, and its tenant-scoped wrapper.

The wrapper must not read, write or delete outside ``tenants/<tenant_id>/``.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest
from botocore.exceptions import ClientError

from atlas_rag.config import Settings
from atlas_rag.storage.corpus_storage import (
    CorpusStorageError,
    LocalCorpusStorage,
    S3CorpusStorage,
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


class TestDeletePrefix:
    def test_removes_the_folder_and_nothing_else(self, corpus: Path) -> None:
        store = LocalCorpusStorage(corpus)
        store.write_bytes("pages/doc-1/page_001.png", b"a")
        store.write_bytes("pages/doc-1/page_002.png", b"b")
        store.write_bytes("pages/doc-10/page_001.png", b"c")
        store.delete_prefix("pages/doc-1")
        assert not store.exists("pages/doc-1/page_001.png")
        assert not store.exists("pages/doc-1/page_002.png")
        assert store.exists("pages/doc-10/page_001.png")
        store.delete_prefix("pages/doc-1")  # nothing left: not an error

    def test_never_the_whole_corpus(self, corpus: Path) -> None:
        with pytest.raises(CorpusStorageError):
            LocalCorpusStorage(corpus).delete_prefix("")

    def test_a_tenant_cannot_delete_under_another(self, corpus: Path) -> None:
        raw = LocalCorpusStorage(corpus)
        other = TenantScopedCorpusStorage(raw, "tenant-b")
        key = other.scoped_key("pages/doc-1/page_001.png")
        other.write_bytes(key, b"a")
        mine = TenantScopedCorpusStorage(raw, "tenant-a")
        with pytest.raises(CorpusStorageError):
            mine.delete_prefix(other.scoped_key("pages/doc-1"))
        assert other.exists(key)


class TestBuildCorpusStorage:
    def test_local_with_path(self, tmp_path: Path) -> None:
        store = build_corpus_storage(_S3Settings(corpus_path=tmp_path))
        assert isinstance(store, LocalCorpusStorage)

    def test_local_without_path_is_none(self) -> None:
        assert build_corpus_storage(_S3Settings()) is None

    def test_s3_without_a_bucket_is_refused(self) -> None:
        """Never the local disk in place of the bucket the operator asked for."""
        s = _S3Settings(corpus_storage_backend="s3", s3_endpoint_url="http://minio:9000")
        with pytest.raises(ValueError, match="S3_BUCKET"):
            build_corpus_storage(s)

    def test_s3_without_an_endpoint_is_aws(self) -> None:
        s = Settings(
            _env_file=None, corpus_storage_backend="s3", s3_bucket="corpus", s3_region="eu-west-1"
        )
        assert isinstance(build_corpus_storage(s), S3CorpusStorage)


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


# --- S3, against an in-memory bucket ---


class _Bucket:
    """The calls ``S3CorpusStorage`` makes, on a dictionary."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def _missing(self, operation: str) -> ClientError:
        return ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, operation)

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        assert Bucket == "corpus"
        if Key not in self.objects:
            raise self._missing("HeadObject")
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        assert Bucket == "corpus"
        if Key not in self.objects:
            raise self._missing("GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
        assert Bucket == "corpus"
        self.objects[Key] = Body

    def delete_object(self, *, Bucket: str, Key: str) -> None:
        assert Bucket == "corpus"
        self.objects.pop(Key, None)

    def get_paginator(self, name: str) -> _Bucket:
        assert name == "list_objects_v2"
        return self

    def paginate(self, *, Bucket: str, Prefix: str) -> list[dict[str, object]]:
        assert Bucket == "corpus"
        found = [{"Key": key} for key in sorted(self.objects) if key.startswith(Prefix)]
        # Two pages, as a real listing of a large folder.
        return [{"Contents": found[:1]}, {"Contents": found[1:]}]

    def delete_objects(self, *, Bucket: str, Delete: dict[str, list[dict[str, str]]]) -> None:
        assert Bucket == "corpus"
        for item in Delete["Objects"]:
            self.objects.pop(item["Key"], None)


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> _Bucket:
    fake = _Bucket()
    monkeypatch.setattr("boto3.client", lambda *_args, **_kwargs: fake)
    return fake


def _s3(prefix: str = "atlas") -> S3CorpusStorage:
    return S3CorpusStorage(
        endpoint_url=None,
        bucket="corpus",
        access_key_id="id",
        secret_access_key="secret",
        prefix=prefix,
    )


def test_s3_writes_under_its_prefix_and_reads_back(bucket: _Bucket) -> None:
    store = _s3(prefix="/atlas/")
    store.write_bytes("tenants/a/documents/note.md", b"hello")
    assert list(bucket.objects) == ["atlas/tenants/a/documents/note.md"]
    assert store.exists("tenants/a/documents/note.md")
    assert store.read_bytes("tenants/a/documents/note.md") == b"hello"

    store.delete("tenants/a/documents/note.md")
    assert not store.exists("tenants/a/documents/note.md")
    with pytest.raises(CorpusStorageError, match="S3 get failed"):
        store.read_bytes("tenants/a/documents/note.md")


def test_s3_without_a_prefix_uses_the_key_as_it_is(bucket: _Bucket) -> None:
    _s3(prefix="").write_bytes("tenants/a/x.pdf", b"x")
    assert list(bucket.objects) == ["tenants/a/x.pdf"]


def test_s3_delete_prefix_removes_that_folder_only(bucket: _Bucket) -> None:
    store = _s3()
    for key in (
        "pages/doc-1/page_001.png",
        "pages/doc-1/page_002.png",
        "pages/doc-10/page_001.png",
    ):
        store.write_bytes(key, b"png")
    store.delete_prefix("pages/doc-1")
    assert list(bucket.objects) == ["atlas/pages/doc-10/page_001.png"]


def test_the_s3_backend_is_built_from_the_settings(bucket: _Bucket) -> None:
    settings = Settings(
        _env_file=None, corpus_storage_backend="s3", s3_bucket="corpus", s3_prefix="atlas"
    )
    store = build_corpus_storage(settings)
    assert isinstance(store, S3CorpusStorage)
    store.write_bytes("a.txt", b"a")
    assert list(bucket.objects) == ["atlas/a.txt"]
