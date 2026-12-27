"""End-to-end ingestion, command line and HTTP API.

Everything runs on a deterministic fake embedder and an embedded Qdrant: the
tests check the sequence (catalogue, storage, index, search), not the quality
of a model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Iterator  # noqa: TC003 — used in a nested annotation
from pathlib import Path  # noqa: TC003 — pytest resolves the fixture annotations

import pytest
from PIL import Image
from starlette.testclient import TestClient

from atlas_rag.__main__ import collect, is_loopback, main
from atlas_rag.api import build_app
from atlas_rag.catalog.states import DocumentStatus
from atlas_rag.config import Settings
from atlas_rag.ingestion import pipeline, vision
from atlas_rag.ingestion.pipeline import (
    IngestionError,
    IngestReport,
    delete_document,
    document_path,
    ingest_file,
    open_workspace,
    process_document,
    register_document,
    search,
)
from atlas_rag.ingestion.sparse import HashedBM25, SparseVec, tokenize
from atlas_rag.providers import clear_provider_cache, register_embedder
from atlas_rag.storage.corpus_storage import CorpusStorageError
from atlas_rag.storage.tenant_scoped_corpus_storage import page_raster_relative_path

NOTE = """# Pompe P-200

## Couple de serrage

Les vis M8 du carter se serrent à 24 Nm, en croix.

## Entretien

Remplacer le joint torique réf. JT-4471 toutes les 2000 heures.
"""
PIECES = "reference;designation;tension\nKX-100;Condensateur film;400 V\nKX-220;Céramique;63 V\n"


class FakeEmbedder:
    identity = "fake/64"
    dimensions = 64
    multimodal = False

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 64
        for word in tokenize(text):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    register_embedder("fake", lambda _settings: FakeEmbedder())
    clear_provider_cache()
    monkeypatch.setattr(pipeline, "DEFAULT_FILES_DIR", tmp_path / "files")
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/atlas.db",
        embedding_provider="fake",
        rerank_provider="none",
        qdrant_url=f"embedded:{tmp_path}/qdrant",
        ingestion_vision_enabled=False,
    )


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "atelier").mkdir(parents=True)
    (root / "note.md").write_text(NOTE, encoding="utf-8")
    (root / "atelier" / "pieces.csv").write_text(PIECES, encoding="utf-8")
    (root / "atelier" / "ignore.bin").write_bytes(b"\x00\x01")
    return root


def _first(result: dict) -> dict:
    assert result["hits"], result
    return result["hits"][0]


# --- BM25 without a vocabulary ---


def test_hashed_bm25_agrees_between_indexing_and_query() -> None:
    bm25 = HashedBM25()
    document = bm25.encode("Joint torique JT-4471, joint de rechange")
    query = bm25.encode("jt-4471")
    assert set(query.indices) <= set(document.indices)
    # Un indice par terme distinct : joint, torique, jt, 4471, de, rechange.
    assert len(document.indices) == len(set(tokenize("Joint torique JT-4471, joint de rechange")))
    assert document.indices == sorted(document.indices)
    assert len(document.indices) == len(document.values)


def test_hashed_bm25_saturates_repeated_terms_and_penalises_length() -> None:
    bm25 = HashedBM25()
    once = _weights(bm25.encode("vanne"))
    thrice = _weights(bm25.encode("vanne vanne vanne"))
    (index,) = once
    assert once[index] < thrice[index] < 3 * once[index]
    diluted = _weights(bm25.encode("vanne " + "x " * 600))
    assert diluted[index] < once[index]
    assert bm25.encode("").indices == []


def _weights(vector: SparseVec) -> dict[int, float]:
    return dict(zip(vector.indices, vector.values, strict=True))


# --- Document path ---


def test_document_path_normalises_and_refuses_traversal() -> None:
    assert document_path("./atelier\\pieces.csv") == "atelier/pieces.csv"
    assert document_path("note.md") == "note.md"
    for bad in ("../secret.pdf", "a/../../b.pdf", "", "/"):
        with pytest.raises(ValueError):
            document_path(bad)


# --- Ingestion ---


async def test_ingest_search_reingest_delete(settings: Settings, corpus: Path) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        note = await ingest_file(corpus / "note.md", ws, isolated=False)
        pieces = await ingest_file(
            corpus / "atelier" / "pieces.csv", ws, name="atelier/pieces.csv", isolated=False
        )
        assert note.chunks >= 1 and pieces.chunks >= 2
        assert ws.store.count() == note.chunks + pieces.chunks

        hit = _first(search("JT-4471", ws))
        assert hit["citation"] == "[note.md, page 1]"
        assert "JT-4471" in hit["text"]
        assert len(search("condensateur", ws)["hits"]) > 1
        assert len(search("condensateur", ws, top_n=1)["hits"]) == 1
        row = _first(search("KX-220", ws))
        assert row["filename"] == "pieces.csv" and "KX-220" in row["text"]

        # The catalogue reflects each document.
        listed = {d.file_path: d for d in (await ws.catalog.list_documents()).items}
        assert set(listed) == {"note.md", "atelier/pieces.csv"}
        assert listed["note.md"].status == DocumentStatus.INDEXED
        assert listed["note.md"].chunk_count == note.chunks

        # Depositing again replaces: no duplicate extract, no second document.
        (corpus / "note.md").write_text(NOTE.replace("JT-4471", "JT-9000"), encoding="utf-8")
        await ingest_file(corpus / "note.md", ws, isolated=False)
        assert ws.store.count() == note.chunks + pieces.chunks
        assert len((await ws.catalog.list_documents()).items) == 2
        assert "JT-9000" in _first(search("JT-9000", ws))["text"]
        assert all("JT-4471" not in h["text"] for h in search("JT-4471", ws)["hits"])

        # A shorter new version keeps no extract of the old one.
        shorter = corpus / "atelier" / "pieces.csv"
        shorter.write_text(PIECES.rsplit("KX-220", 1)[0], encoding="utf-8")
        again = await ingest_file(shorter, ws, name="atelier/pieces.csv", isolated=False)
        assert again.chunks < pieces.chunks
        assert ws.store.count() == note.chunks + again.chunks
        pieces = again

        # Deleting removes the extracts, the file and the catalogue row.
        assert await delete_document(note.doc_slug, ws) is True
        assert ws.store.count() == pieces.chunks
        assert await ws.catalog.get_document(note.doc_slug) is None
        assert not ws.storage.exists(ws.storage.scoped_key("documents/note.md"))
        assert await delete_document(note.doc_slug, ws) is False
    finally:
        await ws.close()


async def test_a_failed_write_leaves_the_previous_reading_searchable(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new extracts are written before the old ones go, never the other way."""
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        note = await ingest_file(corpus / "note.md", ws, isolated=False)

        def store_is_down(*_a: object, **_k: object) -> int:
            raise RuntimeError("store is down")

        monkeypatch.setattr(ws.store, "upsert_chunks", store_is_down)
        (corpus / "note.md").write_text(NOTE.replace("JT-4471", "JT-9000"), encoding="utf-8")
        with pytest.raises(IngestionError):
            await ingest_file(corpus / "note.md", ws, isolated=False)
        assert ws.store.count() == note.chunks
        assert "JT-4471" in _first(search("JT-4471", ws))["text"]
    finally:
        await ws.close()


async def test_two_files_of_the_same_name_are_cited_apart(settings: Settings, corpus: Path) -> None:
    """A citation names one document: the second ``note.md`` is cited by its path."""
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        (corpus / "site-b").mkdir()
        other = corpus / "site-b" / "note.md"
        other.write_text(NOTE.replace("JT-4471", "JT-9000"), encoding="utf-8")
        await ingest_file(corpus / "note.md", ws, isolated=False)
        await ingest_file(other, ws, name="site-b/note.md", isolated=False)

        assert _first(search("JT-4471", ws))["citation"] == "[note.md, page 1]"
        assert _first(search("JT-9000", ws))["citation"] == "[site-b/note.md, page 1]"

        # Ingested again, each keeps the name it is already cited by.
        again = await ingest_file(other, ws, name="site-b/note.md", isolated=False, force=True)
        assert again.filename == "site-b/note.md"
        assert _first(search("JT-9000", ws))["citation"] == "[site-b/note.md, page 1]"
    finally:
        await ws.close()


async def test_deleting_a_document_removes_its_page_images(
    settings: Settings, corpus: Path
) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        note = await ingest_file(corpus / "note.md", ws, isolated=False)
        record = await ws.catalog.get_document_record(note.doc_slug)
        assert record is not None
        image = ws.storage.scoped_key(page_raster_relative_path(str(record.id), 1))
        ws.storage.write_bytes(image, b"png")

        assert await delete_document(note.doc_slug, ws) is True
        assert not ws.storage.exists(image)
    finally:
        await ws.close()


async def test_a_document_whose_file_cannot_be_deleted_stays_in_the_catalogue(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row is the only handle on the files: it goes last, and only if they went."""
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        note = await ingest_file(corpus / "note.md", ws, isolated=False)

        def refuse(_key: str) -> None:
            raise CorpusStorageError("disk says no")

        monkeypatch.setattr(ws.storage, "delete", refuse)
        with pytest.raises(CorpusStorageError):
            await delete_document(note.doc_slug, ws)
        assert await ws.catalog.get_document(note.doc_slug) is not None
    finally:
        await ws.close()


async def test_a_deletion_waits_for_the_ingestion_in_progress(settings: Settings) -> None:
    """Deleted while it is being read, a document leaves no extract behind."""
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        document_id = await register_document(NOTE.encode(), "note.md", ws)
        await ws.lock.acquire()  # stands for the ingestion that is running
        deletion = asyncio.create_task(delete_document("note", ws))
        await asyncio.sleep(0.05)
        assert not deletion.done(), "the deletion must wait for the lock"
        ws.lock.release()
        assert await deletion is True

        # The ingestion that was queued behind the deletion finds no document.
        with pytest.raises(IngestionError):
            await process_document(document_id, ws, isolated=False)
        assert ws.store.count() == 0
    finally:
        await ws.close()


async def test_tenants_do_not_see_each_other(settings: Settings, corpus: Path) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        await ingest_file(corpus / "note.md", ws, isolated=False)
    finally:
        await ws.close()
    other = await open_workspace(settings, tenant_id="other")
    try:
        assert search("JT-4471", other)["hits"] == []
        assert (await other.catalog.list_documents()).items == []
    finally:
        await other.close()


async def test_failure_is_written_on_the_catalogue(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = await open_workspace(settings, tenant_id="acme")

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("model down")

    monkeypatch.setattr(pipeline, "embed_chunks", boom)
    try:
        with pytest.raises(IngestionError) as caught:
            await ingest_file(corpus / "note.md", ws, isolated=False)
        assert caught.value.stage == "embed"
        (document,) = (await ws.catalog.list_documents()).items
        assert document.status == DocumentStatus.FAILED
        assert document.error and "embed" in document.error
        assert ws.store.count() == 0
    finally:
        await ws.close()


async def test_unreadable_document_fails_at_parse(settings: Settings, tmp_path: Path) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    try:
        with pytest.raises(IngestionError) as caught:
            await ingest_file(broken, ws, isolated=False)
        assert caught.value.stage == "parse"
        (document,) = (await ws.catalog.list_documents()).items
        assert document.status == DocumentStatus.FAILED
    finally:
        await ws.close()


# --- Command line ---


def test_collect_walks_folders_and_keeps_relative_paths(corpus: Path) -> None:
    assert [name for _path, name in collect([corpus])] == ["atelier/pieces.csv", "note.md"]
    assert collect([corpus / "note.md"]) == [(corpus / "note.md", "note.md")]
    with pytest.raises(SystemExit):
        collect([corpus / "absent.pdf"])


def test_is_loopback() -> None:
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("192.168.1.10")
    assert not is_loopback("example.org")


def test_serve_refuses_the_network_without_a_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: Settings(_env_file=None))
    # configure_logging would bind structlog to the captured stdout, closed after this test.
    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("uvicorn.run", lambda *_a, **_k: pytest.fail("must not start"))
    assert main(["serve", "--host", "0.0.0.0"]) == 2
    assert "ATLAS_API_KEY" in capsys.readouterr().err


def test_serve_protects_the_api_with_the_key_of_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key written in ``.env`` is the key the served application demands."""
    env_file = tmp_path / ".env"
    env_file.write_text("ATLAS_API_KEY=s3cret\n", encoding="utf-8")
    monkeypatch.delenv("ATLAS_API_KEY", raising=False)
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: Settings(_env_file=env_file))
    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    served: list[object] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **_k: served.append(app))
    assert main(["serve", "--host", "0.0.0.0"]) == 0
    # No ``with``: the workspace is not opened, the key is checked before it is used.
    client = TestClient(served[0])
    assert client.get("/documents").status_code == 401


async def test_the_tenant_and_the_database_are_read_from_the_env_file(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    database = tmp_path / "elsewhere" / "catalogue.db"
    env_file.write_text(
        f"ATLAS_TENANT_ID=client-a\nDATABASE_URL=sqlite+aiosqlite:///{database}\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("ATLAS_TENANT_ID", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from_file = Settings(_env_file=env_file)
    ws = await open_workspace(
        settings.model_copy(
            update={
                "atlas_tenant_id": from_file.atlas_tenant_id,
                "database_url": from_file.database_url,
            }
        )
    )
    try:
        assert ws.tenant_id == "client-a"
        assert database.is_file()
    finally:
        await ws.close()


# --- HTTP API ---


def _wait_indexed(client: TestClient, slug: str, headers: dict | None = None) -> dict:
    for _ in range(200):
        document = client.get(f"/documents/{slug}", headers=headers).json()
        if document["status"] in ("indexed", "failed"):
            return document
        asyncio.run(asyncio.sleep(0.05))
    raise AssertionError("ingestion did not finish")


def test_api_deposit_follow_search_delete(settings: Settings) -> None:
    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        sent = client.post(
            "/documents", files={"file": ("note.md", NOTE.encode(), "text/markdown")}
        )
        assert sent.status_code == 202
        slug = sent.json()["document"]
        assert _wait_indexed(client, slug)["status"] == "indexed"

        listed = client.get("/documents").json()
        assert [d["doc_slug"] for d in listed["items"]] == [slug]

        found = client.post("/search", json={"query": "couple de serrage M8", "top_n": 3}).json()
        assert found["hits"][0]["citation"] == "[note.md, page 1]"
        assert len(found["hits"]) <= 3

        assert client.delete(f"/documents/{slug}").status_code == 200
        assert client.get(f"/documents/{slug}").status_code == 404
        assert client.delete(f"/documents/{slug}").status_code == 404
        assert client.post("/search", json={"query": "JT-4471"}).json()["hits"] == []


def test_api_refuses_bad_requests(settings: Settings) -> None:
    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as client:
        assert client.post("/documents", files={"file": ("x.exe", b"MZ", "x")}).status_code == 415
        assert client.post("/documents", files={"file": ("x.md", b"", "x")}).status_code == 400
        assert client.post("/documents", data={"file": "text"}).status_code == 400
        # A path that leaves the corpus is a bad request, not a server error.
        escape = {"file": ("..\\x.md", b"text", "text/markdown")}
        assert client.post("/documents", files=escape).status_code == 400
        assert client.post("/search", json={"query": "  "}).status_code == 400
        assert client.post("/search", json={"query": None}).status_code == 400
        assert client.post("/search", json={"q": "x"}).status_code == 400
        assert client.post("/search", json={"query": "x", "top_n": 500}).status_code == 400
        assert client.post("/search", content=b"not json").status_code == 400
        assert client.get("/documents?page=abc").status_code == 400
        assert client.get("/documents").json()["items"] == []


def test_a_key_with_a_character_outside_ascii_is_a_wrong_key(settings: Settings) -> None:
    app = build_app(settings, api_key="s3cret", tenant_id="acme", isolated=False)
    with TestClient(app) as client:
        response = client.get(
            "/documents", headers={"Authorization": "Bearer cl\u00e9".encode("latin-1")}
        )
        assert response.status_code == 401


def test_api_key_guards_every_route_but_health(settings: Settings) -> None:
    app = build_app(settings, api_key="s3cret", tenant_id="acme", isolated=False)
    good = {"Authorization": "Bearer s3cret"}
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        calls = [
            ("GET", "/documents", {}),
            ("GET", "/documents/x", {}),
            ("DELETE", "/documents/x", {}),
            ("POST", "/search", {"json": {"query": "x"}}),
            ("POST", "/documents", {"files": {"file": ("n.md", b"# t", "text/markdown")}}),
        ]
        for method, path, extra in calls:
            assert client.request(method, path, **extra).status_code == 401, path
            wrong = {"Authorization": "Bearer nope"}
            assert client.request(method, path, headers=wrong, **extra).status_code == 401, path
        assert client.get("/documents", headers=good).json()["items"] == []


# --- Unchanged files and folder sync ---


async def test_an_unchanged_file_is_not_processed_again(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        first = await ingest_file(corpus / "note.md", ws, isolated=False)
        assert first.unchanged is False

        def must_not_run(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("an unchanged file was processed again")

        monkeypatch.setattr(pipeline, "_run_stages", must_not_run)
        again = await ingest_file(corpus / "note.md", ws, isolated=False)
        assert again.unchanged is True
        assert (again.doc_slug, again.chunks) == (first.doc_slug, first.chunks)

        # Different bytes, the force flag, or another path: all are processed.
        monkeypatch.undo()
        forced = await ingest_file(corpus / "note.md", ws, isolated=False, force=True)
        assert forced.unchanged is False
        (corpus / "note.md").write_text(NOTE + "\nAjout.\n", encoding="utf-8")
        assert (await ingest_file(corpus / "note.md", ws, isolated=False)).unchanged is False
        copy = await ingest_file(corpus / "note.md", ws, name="copie/note.md", isolated=False)
        assert copy.unchanged is False
    finally:
        await ws.close()


async def test_a_failed_ingestion_is_retried_even_if_the_file_is_the_same(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = await open_workspace(settings, tenant_id="acme")

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("model down")

    try:
        monkeypatch.setattr(pipeline, "embed_chunks", boom)
        with pytest.raises(IngestionError):
            await ingest_file(corpus / "note.md", ws, isolated=False)
        monkeypatch.undo()
        retried = await ingest_file(corpus / "note.md", ws, isolated=False)
        assert retried.unchanged is False and retried.chunks >= 1
    finally:
        await ws.close()


def _run_cli(*args: str) -> int:
    return main(list(args))


def test_sync_reports_then_prunes_what_left_the_folder(
    settings: Settings,
    corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: settings)
    monkeypatch.setattr(
        "atlas_rag.__main__.ingest_file",
        lambda path, ws, **kw: ingest_file(path, ws, isolated=False, **kw),
    )
    assert _run_cli("--tenant", "acme", "sync", str(corpus)) == 0
    assert "2 ingested, 0 unchanged, 0 failed" in capsys.readouterr().out

    (corpus / "note.md").unlink()
    assert _run_cli("--tenant", "acme", "sync", str(corpus)) == 0
    out = capsys.readouterr().out
    assert "0 ingested, 1 unchanged, 0 failed" in out
    assert "no longer in the folder: note.md" in out and "--prune" in out

    assert _run_cli("--tenant", "acme", "sync", str(corpus), "--prune") == 0
    assert "removed: note.md" in capsys.readouterr().out
    assert _run_cli("--tenant", "acme", "sync", str(corpus), "--prune") == 0
    assert "note.md" not in capsys.readouterr().out

    assert _run_cli("sync", str(corpus / "atelier" / "pieces.csv")) == 2


def test_sync_prune_removes_nothing_when_the_folder_is_empty(
    settings: Settings,
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An empty folder (a share that is not mounted) does not empty the corpus."""
    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: settings)
    monkeypatch.setattr(
        "atlas_rag.__main__.ingest_file",
        lambda path, ws, **kw: ingest_file(path, ws, isolated=False, **kw),
    )
    assert _run_cli("--tenant", "acme", "sync", str(corpus)) == 0
    empty = tmp_path / "empty"
    empty.mkdir()
    capsys.readouterr()

    assert _run_cli("--tenant", "acme", "sync", str(empty), "--prune") == 1
    captured = capsys.readouterr()
    assert "nothing is removed" in captured.err
    assert "removed:" not in captured.out
    assert _run_cli("--tenant", "acme", "sync", str(corpus)) == 0
    assert "0 ingested, 2 unchanged, 0 failed" in capsys.readouterr().out


async def test_files_that_differ_only_by_extension_are_two_documents(
    settings: Settings, tmp_path: Path
) -> None:
    """``pump.md`` and ``pump.txt`` share a slug stem: both are ingested and found."""
    (tmp_path / "pump.md").write_text("# Pump\n\nThe pump runs at 1450 rpm.", encoding="utf-8")
    (tmp_path / "pump.txt").write_text("The pump weighs 82 kg.", encoding="utf-8")
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        first = await ingest_file(tmp_path / "pump.md", ws, isolated=False)
        second = await ingest_file(tmp_path / "pump.txt", ws, isolated=False)
        assert first.doc_slug == "pump"
        assert second.doc_slug.startswith("pump-") and second.doc_slug != first.doc_slug
        assert (await ws.catalog.list_documents()).total == 2
        # The slug of a document does not change when it is ingested again.
        again = await ingest_file(tmp_path / "pump.txt", ws, isolated=False)
        assert again.unchanged and again.doc_slug == second.doc_slug
        forced = await ingest_file(tmp_path / "pump.txt", ws, isolated=False, force=True)
        assert forced.doc_slug == second.doc_slug
    finally:
        await ws.close()


def test_api_refuses_an_upload_over_the_limit_whatever_it_declares(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atlas_rag.api.MAX_UPLOAD_BYTES", 300)
    body = (
        b"--frontier\r\n"
        b'Content-Disposition: form-data; name="file"; filename="big.md"\r\n'
        b"Content-Type: text/markdown\r\n\r\n" + b"x" * 1000 + b"\r\n--frontier--\r\n"
    )
    headers = {"content-type": "multipart/form-data; boundary=frontier"}

    def in_pieces() -> Iterator[bytes]:
        # A generator is sent chunked: the request carries no Content-Length.
        for start in range(0, len(body), 100):
            yield body[start : start + 100]

    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as client:
        assert client.post("/documents", content=body, headers=headers).status_code == 413
        chunked = client.post("/documents", content=in_pieces(), headers=headers)
        assert chunked.status_code == 413
        assert client.get("/documents").json()["total"] == 0
        small = {"file": ("note.md", NOTE.encode(), "text/markdown")}
        monkeypatch.setattr("atlas_rag.api.MAX_UPLOAD_BYTES", 10_000)
        assert client.post("/documents", files=small).status_code == 202


def test_api_answers_at_once_for_an_unchanged_file(settings: Settings) -> None:
    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as client:
        files = {"file": ("note.md", NOTE.encode(), "text/markdown")}
        slug = client.post("/documents", files=files).json()["document"]
        _wait_indexed(client, slug)
        again = client.post("/documents", files=files)
        assert again.status_code == 200
        assert again.json() == {"document": slug, "status": "indexed", "unchanged": True}
        changed = {"file": ("note.md", (NOTE + "x").encode(), "text/markdown")}
        assert client.post("/documents", files=changed).status_code == 202


async def test_the_pdf_engine_setting_reaches_the_parser(
    settings: Settings, corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real = pipeline.parse_document

    def spy(source: Path, **kwargs: object) -> object:
        seen.append(str(kwargs.pop("pdf_engine")))
        return real(source, **kwargs)

    monkeypatch.setattr(pipeline, "parse_document", spy)
    ws = await open_workspace(
        settings.model_copy(update={"pdf_engine": "mineru"}), tenant_id="acme"
    )
    try:
        await ingest_file(corpus / "note.md", ws, isolated=False)
    finally:
        await ws.close()
    assert seen == ["mineru"]


def test_ingest_prints_each_warning(
    settings: Settings,
    corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def with_warning(_path: Path, _ws: object, *, name: str, **_: object) -> IngestReport:
        return IngestReport(
            doc_slug="note", filename=name, warnings=["page 2: vision failed (401)"]
        )

    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: settings)
    monkeypatch.setattr("atlas_rag.__main__.ingest_file", with_warning)
    assert main(["ingest", str(corpus / "note.md")]) == 0
    assert "warning: page 2: vision failed (401)" in capsys.readouterr().out


# --- Tenants, through the HTTP API and the command line ---


def test_api_tenants_do_not_see_each_other(settings: Settings) -> None:
    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as acme:
        sent = acme.post("/documents", files={"file": ("note.md", NOTE.encode(), "text/markdown")})
        slug = sent.json()["document"]
        assert _wait_indexed(acme, slug)["status"] == "indexed"

    with TestClient(build_app(settings, tenant_id="other", isolated=False)) as other:
        assert other.get("/documents").json()["items"] == []
        assert other.get(f"/documents/{slug}").status_code == 404
        assert other.post("/search", json={"query": "JT-4471"}).json()["hits"] == []
        assert other.get(f"/documents/{slug}/pages/1").status_code == 404
        assert other.delete(f"/documents/{slug}").status_code == 404

    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as acme:
        assert acme.get(f"/documents/{slug}").json()["status"] == "indexed"
        assert acme.post("/search", json={"query": "JT-4471"}).json()["hits"]


def test_cli_search_stays_in_its_tenant(
    settings: Settings,
    corpus: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("atlas_rag.__main__.configure_logging", lambda: None)
    monkeypatch.setattr("atlas_rag.__main__.get_settings", lambda: settings)
    monkeypatch.setattr(
        "atlas_rag.__main__.ingest_file",
        lambda path, ws, **kw: ingest_file(path, ws, isolated=False, **kw),
    )
    assert _run_cli("--tenant", "acme", "ingest", str(corpus / "note.md")) == 0
    capsys.readouterr()
    assert _run_cli("--tenant", "acme", "search", "JT-4471") == 0
    assert "[note.md, page 1]" in capsys.readouterr().out
    assert _run_cli("--tenant", "other", "search", "JT-4471") == 0
    out = capsys.readouterr().out
    assert out.splitlines()[-1] == "no result"
    assert "note.md" not in out


# --- A model's reading finds the page and is never served ---


async def test_a_vision_description_finds_the_page_and_is_not_served(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Reading:
        def to_embedding_text(self) -> str:
            return "Relais K3 raccordé à la borne X1"

    monkeypatch.setattr(vision, "describe_schema", lambda *_args, **_kwargs: Reading())
    drawing = tmp_path / "plan.png"
    Image.new("RGB", (200, 200), "white").save(drawing)
    ws = await open_workspace(
        settings.model_copy(update={"ingestion_vision_enabled": True}), tenant_id="acme"
    )
    try:
        report = await ingest_file(drawing, ws, isolated=False)
        assert report.vision_pages == 1
        # A text that shares one word with the question: without the
        # description, it would come first.
        other = tmp_path / "terre.md"
        other.write_text("La borne de terre est verte.\n", encoding="utf-8")
        await ingest_file(other, ws, isolated=False)
        result = search("relais K3 borne X1", ws)
        hit = _first(result)
        assert hit["citation"] == "[plan.png, page 1]"
        assert "K3" not in json.dumps(result["hits"], ensure_ascii=False)
        (stored,) = ws.store.scroll({"doc_slug": hit["document"]})
        assert "K3" not in stored.payload["text"]
        assert stored.payload["vision_description"] == "Relais K3 raccordé à la borne X1"
    finally:
        await ws.close()
