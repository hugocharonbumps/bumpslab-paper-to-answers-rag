"""Ingest a document end to end, in one process.

``parse → chunk → page images → vision → embed → index``, with the catalogue
row following each stage. This is what makes the core usable on its own: the
command line and the HTTP API both call it.

One document at a time, no retry, no lease, and no queue: enough for a single
machine, not for a deployment that ingests for many tenants at once.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from atlas_rag.catalog import DocumentCatalogStore
from atlas_rag.catalog.identity import document_id as compute_document_id
from atlas_rag.catalog.schema import CATALOG_METADATA
from atlas_rag.catalog.states import DocumentStatus
from atlas_rag.ingestion.chunker import (
    VISUAL_CHUNK_TYPES,
    Chunk,
    DocumentMeta,
    chunk_document,
    chunk_document_as_images,
    fill_language,
    served_text,
)
from atlas_rag.ingestion.embedder import embed_chunks
from atlas_rag.ingestion.isolated_parse import parse_document_isolated
from atlas_rag.ingestion.parser import parse_document
from atlas_rag.ingestion.sparse import HashedBM25
from atlas_rag.providers import get_embedder
from atlas_rag.retrieval.locate import Box, best_passage, locate_in_pdf
from atlas_rag.storage import QdrantStore, build_client, build_tenant_store
from atlas_rag.storage.corpus_storage import LocalCorpusStorage, build_corpus_storage
from atlas_rag.storage.tenant_scoped_corpus_storage import (
    TenantScopedCorpusStorage,
    page_raster_relative_folder,
    page_raster_relative_path,
)
from atlas_rag.utils.citations import format_citation
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncEngine

    from atlas_rag.config import Settings
    from atlas_rag.storage import TenantScopedStore

logger = get_logger(__name__)

DEFAULT_FILES_DIR = Path("./atlas_data/files")

#: What ``ingest`` picks up when handed a directory.
INGESTIBLE_SUFFIXES = frozenset(
    {".pdf", ".docx", ".doc", ".pptx", ".xlsx", ".xlsm", ".csv", ".tsv", ".txt", ".md"}
    | {".html", ".htm", ".eml", ".png", ".jpg", ".jpeg"}
)


class IngestionError(RuntimeError):
    """A document could not be ingested; ``stage`` says where it stopped."""

    def __init__(self, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.stage = stage


def to_async_url(url: str) -> str:
    """Rewrite a libpq ``postgresql://`` URL to its asyncpg form."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


@dataclass
class Workspace:
    """Everything one tenant's ingestion and search need, opened once."""

    settings: Settings
    tenant_id: str
    store: TenantScopedStore
    storage: TenantScopedCorpusStorage
    catalog: DocumentCatalogStore
    sparse: HashedBM25
    qdrant: QdrantStore
    engine: AsyncEngine
    #: One ingestion at a time: parsing and embedding are memory-bound.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def close(self) -> None:
        """Close the vector store client and the database engine."""
        self.qdrant.client.close()
        await self.engine.dispose()


async def open_workspace(settings: Settings, *, tenant_id: str | None = None) -> Workspace:
    """Open the vector store, the catalogue and the file storage, creating them.

    Refuses a collection another embedder filled (see
    ``QdrantStore.verify_embedder``).
    """
    tenant_id = tenant_id or settings.atlas_tenant_id or settings.default_tenant_id
    embedder = get_embedder(settings)
    qdrant = QdrantStore(
        client=build_client(settings),
        collection=settings.qdrant_collection,
        vector_size=embedder.dimensions,
        with_sparse=True,
        embedder_identity=embedder.identity,
    )
    qdrant.ensure_collection()
    qdrant.verify_embedder()

    url = to_async_url(settings.database_url)
    if url.startswith("sqlite") and ":///" in url:
        Path(url.split(":///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(url)
    async with engine.begin() as connection:
        await connection.run_sync(CATALOG_METADATA.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    files = build_corpus_storage(settings)
    if files is None:
        DEFAULT_FILES_DIR.mkdir(parents=True, exist_ok=True)
        files = LocalCorpusStorage(DEFAULT_FILES_DIR)

    return Workspace(
        settings=settings,
        tenant_id=tenant_id,
        store=build_tenant_store(qdrant, tenant_id),
        storage=TenantScopedCorpusStorage(files, tenant_id),
        catalog=DocumentCatalogStore(sessions, tenant_id),
        sparse=HashedBM25(),
        qdrant=qdrant,
        engine=engine,
    )


@dataclass
class IngestReport:
    """What one ingestion did: counts, warnings and what was learnt of the document."""

    doc_slug: str
    filename: str
    pages: int = 0
    chunks: int = 0
    vision_pages: int = 0
    vision_failures: int = 0
    vision_skipped: int = 0
    warnings: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    #: The same bytes were already indexed under this path: nothing was redone.
    unchanged: bool = False
    #: First heading of the document, when it has one.
    title: str | None = None
    #: ISO 639-1 code of the document's language, when detected.
    language: str | None = None


def document_path(name: str) -> str:
    """The identity of a deposited document: its relative path, normalised.

    Depositing the same path again replaces the document; two files of the same
    name in different folders stay two documents.
    """
    parts = [part for part in name.replace("\\", "/").split("/") if part not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"not a usable document path: {name!r}")
    return "/".join(parts)


async def register_document(data: bytes, name: str, ws: Workspace) -> uuid.UUID:
    """Store the file and create its catalogue row (status ``pending``).

    Args:
        data: The file's bytes.
        name: Its path relative to the corpus (``manuals/pump.pdf``) or its
            bare name. See :func:`document_path`.
        ws: The open workspace.

    Raises:
        IngestionError: If the catalogue refuses the row (stage ``register``).
    """
    relative = document_path(name)
    filename = relative.rsplit("/", 1)[-1]
    key = ws.storage.scoped_key(f"documents/{relative}")
    await asyncio.to_thread(ws.storage.write_bytes, key, data)
    try:
        return await ws.catalog.upsert_document(
            storage_key=key,
            file_path=relative,
            filename=filename,
            title=Path(filename).stem,
            media_type=mimetypes.guess_type(filename)[0],
            byte_size=len(data),
            content_sha256=hashlib.sha256(data).hexdigest(),
            status=DocumentStatus.PENDING,
        )
    except SQLAlchemyError as exc:
        # One document that cannot be registered fails alone, not the whole run.
        raise IngestionError(f"cannot register {relative}: {exc}", stage="register") from exc


def _persist_page_images(chunks: list[Chunk], ws: Workspace, report: IngestReport) -> None:
    """Save the page renders before the working directory disappears."""
    keys: dict[int, str] = {}
    for chunk in chunks:
        meta = chunk.metadata
        if not meta.image_path or meta.chunk_type not in VISUAL_CHUNK_TYPES:
            continue
        if meta.page_number in keys:
            continue
        try:
            key = ws.storage.scoped_key(
                page_raster_relative_path(meta.document_id, meta.page_number)
            )
            ws.storage.write_bytes(key, Path(meta.image_path).read_bytes())
        except Exception as exc:
            report.warnings.append(f"page {meta.page_number}: image not stored ({exc})")
            continue
        keys[meta.page_number] = key
    for chunk in chunks:
        chunk.metadata.image_key = chunk.metadata.image_key or keys.get(chunk.metadata.page_number)


def pages_to_describe(chunks: list[Chunk], settings: Settings) -> list[Chunk]:
    """The visual extracts a vision model is asked to describe.

    A visual extract exists because its page carries a figure, a drawing or a
    scan, and the text layer never says what a figure shows, however much text
    surrounds it. So every one of them is described, unless
    ``ingestion_vision_max_text_chars`` is set to spare the pages that already
    carry that much text; drawings are then still described when
    ``ingestion_vision_drawings`` is on.
    """
    limit = settings.ingestion_vision_max_text_chars
    return [
        c
        for c in chunks
        if c.metadata.chunk_type in VISUAL_CHUNK_TYPES
        and c.metadata.image_path
        and not c.metadata.vision_description
        and (
            limit <= 0
            or len(c.text or "") < limit
            or (settings.ingestion_vision_drawings and c.metadata.is_drawing)
        )
    ]


def _describe_visual_pages(chunks: list[Chunk], settings: Settings, report: IngestReport) -> None:
    """Give a readable text to the pages that have none: drawings, schematics.

    A page that fails is indexed without a description and counted — one
    unreadable page must not lose the document.
    """
    if not settings.ingestion_vision_enabled:
        return
    from atlas_rag.ingestion.vision import describe_schema

    candidates = pages_to_describe(chunks, settings)
    cap = max(0, settings.ingestion_vision_max_pages)
    report.vision_skipped = max(0, len(candidates) - cap)
    if report.vision_skipped:
        report.warnings.append(
            f"{report.vision_skipped} visual page(s) beyond the cap of {cap} were not described"
        )

    def describe(chunk: Chunk) -> None:
        """Describe one visual page and add the description to its chunk."""
        try:
            description = describe_schema(
                Path(chunk.metadata.image_path or ""),
                settings,
                page_text=chunk.text,
                zone=chunk.metadata.table_zone,
            )
        except Exception as exc:
            report.vision_failures += 1
            report.warnings.append(
                f"page {chunk.metadata.page_number}: vision failed ({exc})"[:300]
            )
            return
        chunk.metadata.vision_description = description.to_embedding_text()
        report.vision_pages += 1

    with ThreadPoolExecutor(max(1, settings.ingestion_vision_concurrency)) as pool:
        list(pool.map(describe, candidates[:cap]))


def _run_stages(
    source: Path, doc_meta: DocumentMeta, ws: Workspace, report: IngestReport, *, isolated: bool
) -> list[tuple[str, list[float], tuple[list[int], list[float]] | None, dict[str, Any]]]:
    """The CPU- and network-bound part, run off the event loop."""
    settings = ws.settings
    with tempfile.TemporaryDirectory(prefix="atlas-ingest-") as workdir:
        images = Path(workdir) / "images"
        try:
            if isolated:
                parsed = parse_document_isolated(
                    source,
                    image_out_dir=images,
                    pdf_engine=settings.pdf_engine,
                    timeout_s=settings.ingestion_parse_timeout_s or None,
                )
            else:
                parsed = parse_document(
                    source, image_out_dir=images, pdf_engine=settings.pdf_engine
                )
        except Exception as exc:
            raise IngestionError(f"parse failed: {exc}", stage="parse") from exc
        report.pages = parsed.metadata.total_pages
        report.warnings.extend(parsed.metadata.parser_warnings)

        try:
            chunks = chunk_document(parsed, doc_meta=doc_meta)
            if not chunks:
                chunks = chunk_document_as_images(
                    parsed, doc_meta=doc_meta, max_pages=settings.ingestion_vision_max_pages
                )
        except Exception as exc:
            raise IngestionError(f"chunk failed: {exc}", stage="chunk") from exc
        if not chunks:
            raise IngestionError("no extract could be produced (empty document?)", stage="chunk")

        _persist_page_images(chunks, ws, report)
        _describe_visual_pages(chunks, settings, report)
        report.language = fill_language(chunks) or chunks[0].metadata.language
        report.title = chunks[0].metadata.document_title

        try:
            embedded = embed_chunks(chunks, settings, sparse_encoder=ws.sparse)
        except Exception as exc:
            raise IngestionError(f"embed failed: {exc}", stage="embed") from exc

    rows = []
    for item in embedded:
        payload = item.chunk.metadata.model_dump(mode="json")
        # What is served. The vision description stays in its own field, where
        # the reranker reads it and no interface does.
        payload["text"] = served_text(item.chunk)
        rows.append((item.chunk.metadata.chunk_id, item.vector, item.sparse, payload))
    return rows


async def process_document(
    document_id: uuid.UUID, ws: Workspace, *, source: Path | None = None, isolated: bool = True
) -> IngestReport:
    """Run every stage for a registered document and index it.

    Args:
        document_id: The row :func:`register_document` created.
        ws: The open workspace.
        source: The file on disk when the caller has it; otherwise it is read
            back from storage.
        isolated: Parse in a child process (protects the caller's memory).

    Raises:
        IngestionError: At the stage that failed; the catalogue row is marked
            ``failed`` with the cause.
    """
    started = time.perf_counter()
    async with ws.lock:
        # Read under the lock: the document may have been deleted while this
        # call waited for its turn.
        record = await ws.catalog.get_by_id(document_id)
        if record is None:
            raise IngestionError(
                f"document {document_id} is not in the catalogue", stage="register"
            )
        report = IngestReport(doc_slug=record.doc_slug, filename=record.filename)
        doc_meta = DocumentMeta(
            document_id=str(record.id),
            doc_slug=record.doc_slug,
            filename=record.filename,
            file_path=record.file_path,
        )
        await ws.catalog.update_status(record.id, status=DocumentStatus.PARSING)
        with tempfile.TemporaryDirectory(prefix="atlas-source-") as holder:
            if source is None:
                source = Path(holder) / f"source{Path(record.filename).suffix.lower()}"
                source.write_bytes(
                    await asyncio.to_thread(ws.storage.read_bytes, record.storage_key)
                )
            try:
                rows = await asyncio.to_thread(
                    _run_stages, source, doc_meta, ws, report, isolated=isolated
                )
                # Replace, never add: a re-ingested document must not keep the
                # extracts of its previous reading. Off the event loop, like
                # every other blocking call: a large document takes a while.
                report.chunks = await asyncio.to_thread(
                    ws.store.replace_document, str(record.id), rows
                )
            except Exception as exc:
                stage = exc.stage if isinstance(exc, IngestionError) else "store"
                await ws.catalog.update_status(
                    record.id, status=DocumentStatus.FAILED, error=f"{stage}: {exc}"[:500]
                )
                if isinstance(exc, IngestionError):
                    raise
                raise IngestionError(f"store failed: {exc}", stage="store") from exc
        await ws.catalog.update_status(
            record.id,
            status=DocumentStatus.INDEXED,
            chunk_count=report.chunks,
            indexed_at=datetime.now(UTC),
        )
        await ws.catalog.describe(
            record.id, title=report.title, language=report.language, page_count=report.pages
        )
    report.duration_s = round(time.perf_counter() - started, 2)
    logger.info(
        "document_ingested",
        doc_slug=report.doc_slug,
        pages=report.pages,
        chunks=report.chunks,
        vision_pages=report.vision_pages,
        duration_s=report.duration_s,
    )
    return report


async def indexed_copy(data: bytes, name: str, ws: Workspace) -> IngestReport | None:
    """The report of the indexed document at ``name`` if it holds these bytes.

    ``None`` when the path is new, when its content differs, or when its last
    ingestion did not finish: all three need the document to be processed.
    """
    relative = document_path(name)
    # By id, not by slug: two paths can share a slug stem (see ``_slug_for``).
    key = ws.storage.scoped_key(f"documents/{relative}")
    record = await ws.catalog.get_by_id(compute_document_id(ws.tenant_id, key))
    if record is None:
        return None
    if record.status != DocumentStatus.INDEXED:
        return None
    if record.content_sha256 != hashlib.sha256(data).hexdigest():
        return None
    return IngestReport(
        doc_slug=record.doc_slug,
        filename=record.filename,
        chunks=record.chunk_count or 0,
        unchanged=True,
    )


async def ingest_file(
    path: Path,
    ws: Workspace,
    *,
    name: str | None = None,
    isolated: bool = True,
    force: bool = False,
) -> IngestReport:
    """Register and process ``path`` under ``name`` (default: its file name).

    A file whose bytes are already indexed under that name is left alone unless
    ``force`` is set (after a change of model or of chunking, for instance).
    """
    data = await asyncio.to_thread(path.read_bytes)
    if not force:
        already = await indexed_copy(data, name or path.name, ws)
        if already is not None:
            return already
    document_id = await register_document(data, name or path.name, ws)
    return await process_document(document_id, ws, source=path, isolated=isolated)


def collect_files(paths: list[Path]) -> list[tuple[Path, str]]:
    """The ingestible files under ``paths`` with the name each is stored under.

    A folder is walked and its files keep their path relative to it, so two
    ``datasheet.pdf`` in different sub-folders stay two documents.

    Raises:
        FileNotFoundError: If a path does not exist.
    """
    found: list[tuple[Path, str]] = []
    for path in paths:
        if path.is_dir():
            found.extend(
                (p, p.relative_to(path).as_posix())
                for p in sorted(path.rglob("*"))
                if p.is_file() and p.suffix.lower() in INGESTIBLE_SUFFIXES
            )
        elif path.is_file():
            found.append((path, path.name))
        else:
            raise FileNotFoundError(path)
    return found


async def documents_outside(names: set[str], ws: Workspace) -> list[tuple[str, str]]:
    """``(doc_slug, file_path)`` of every catalogue document not in ``names``."""
    outside: list[tuple[str, str]] = []
    page = 1
    while True:
        listed = await ws.catalog.list_documents(page=page, page_size=200)
        outside.extend((d.doc_slug, d.file_path) for d in listed.items if d.file_path not in names)
        if page * 200 >= listed.total:
            return outside
        page += 1


async def delete_document(doc_slug: str, ws: Workspace) -> bool:
    """Remove a document everywhere: extracts, file, page images, catalogue row.

    Waits for the ingestion in progress, so that a document deleted while it is
    being read does not come back once its extracts are written.

    Returns:
        False when no document has this slug.

    Raises:
        CorpusStorageError: If a file cannot be deleted. The catalogue row is
            kept, so the deletion can be asked again.
    """
    async with ws.lock:
        record = await ws.catalog.get_document_record(doc_slug)
        if record is None:
            return False
        await asyncio.to_thread(ws.store.delete_by_document, str(record.id))
        await asyncio.to_thread(ws.storage.delete, record.storage_key)
        images = ws.storage.scoped_key(page_raster_relative_folder(str(record.id)))
        await asyncio.to_thread(ws.storage.delete_prefix, images)
        return await ws.catalog.delete_by_id(record.id)


def read_source(file_path: str, ws: Workspace) -> bytes:
    """The deposited file behind ``file_path`` (as stored on a hit or a row)."""
    return ws.storage.read_bytes(ws.storage.scoped_key(f"documents/{file_path}"))


def locate_hit(payload: dict[str, Any], query: str, ws: Workspace) -> dict[str, Any]:
    """Narrow a hit down to a sentence and, for a PDF, to where it is drawn.

    ``quote`` is the sentence of the extract closest to the question, or
    ``None``. ``boxes`` are page fractions ``(left, top, right, bottom)``; they
    cover the quote when there is one, the whole extract otherwise, and are
    empty when the words are not found on the page. Never raises: a location
    that cannot be computed is a missing detail, not a failed search.
    """
    text = str(payload.get("text") or "")
    quote = best_passage(text, query)
    boxes: list[Box] = []
    file_path = str(payload.get("file_path") or "")
    page = payload.get("page_number")
    if file_path.lower().endswith(".pdf") and isinstance(page, int):
        try:
            boxes = locate_in_pdf(read_source(file_path, ws), page, quote or text)
        except Exception as exc:
            logger.warning("hit_not_located", file_path=file_path, page=page, error=str(exc))
    return {"quote": quote, "boxes": [list(box) for box in boxes]}


def search(
    query: str, ws: Workspace, *, top_n: int | None = None, locate: bool = True
) -> dict[str, Any]:
    """Hybrid search + rerank for ``query``; every hit carries its citation.

    With ``locate``, each hit also says which sentence and where on the page
    (see :func:`locate_hit`).
    """
    from atlas_rag.retrieval.pipeline import retrieve

    result = retrieve(
        query,
        settings=ws.settings,
        store=ws.store,
        sparse_encoder=ws.sparse,
        use_rerank=ws.settings.rerank_provider != "none",
        top_n=top_n,
    )
    hits = []
    for hit in result.hits:
        payload = hit.payload
        filename = payload.get("document_filename")
        page = payload.get("page_number")
        hits.append(
            {
                "citation": format_citation(filename, page),
                "document": payload.get("doc_slug"),
                "filename": filename,
                "page": page,
                "score": round(float(hit.score), 4),
                "kind": payload.get("chunk_type"),
                "section": payload.get("section_path") or [],
                "sheet": payload.get("sheet_name"),
                "row": payload.get("row_start"),
                "text": payload.get("text") or "",
                "location": locate_hit(payload, query, ws) if locate else None,
            }
        )
    coverage = result.coverage
    return {
        "query": query,
        "hits": hits,
        "coverage": coverage.level if coverage else None,
        "reranked": result.used_rerank,
        "rerank_degraded": result.rerank_degraded,
    }
