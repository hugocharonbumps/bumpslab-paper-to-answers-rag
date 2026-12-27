"""The HTTP API: deposit documents, follow their ingestion, search.

A few routes over the same functions the command line calls
(:mod:`atlas_rag.ingestion.pipeline`). The MCP server remains the way an AI
client reads the corpus; this is how a program fills it.

    GET    /health
    POST   /documents          multipart `file` → 202, ingestion runs behind
                               (200, nothing redone, if the file is unchanged)
    GET    /documents          the catalogue, with each document's status
    GET    /documents/{slug}
    DELETE /documents/{slug}
    GET    /documents/{slug}/pages/{n}?quote=...   the page as PNG, quote outlined
    POST   /search             {"query": "...", "top_n": 7}

One tenant per process (``ATLAS_TENANT_ID``). When ``ATLAS_API_KEY`` is set,
every route but ``/health`` requires ``Authorization: Bearer <key>``.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
from pathlib import Path
from typing import TYPE_CHECKING, Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from atlas_rag.ingestion.pipeline import (
    INGESTIBLE_SUFFIXES,
    IngestionError,
    Workspace,
    delete_document,
    document_path,
    indexed_copy,
    open_workspace,
    process_document,
    register_document,
    search,
)
from atlas_rag.retrieval.locate import locate_in_pdf, render_page
from atlas_rag.storage.corpus_storage import CorpusStorageError
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from atlas_rag.config import Settings

logger = get_logger(__name__)

#: Refuse a deposit larger than this before reading it into memory.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


class _BodyTooLarge(Exception):
    """The request body went over the limit while it was being received."""


def _capped(request: Request, limit: int) -> Request:
    """``request``, whose body stops being read once it is over ``limit`` bytes.

    The declared ``Content-Length`` is no proof of size: a chunked body has
    none. The bytes are counted as they arrive, before anything is kept.
    """
    received = 0

    async def receive() -> Any:
        nonlocal received
        message = await request.receive()
        if message["type"] == "http.request":
            received += len(message.get("body", b""))
            if received > limit:
                raise _BodyTooLarge
        return message

    return Request(request.scope, receive)


def build_app(
    settings: Settings,
    *,
    api_key: str | None = None,
    tenant_id: str | None = None,
    workspace: Workspace | None = None,
    isolated: bool = True,
) -> Starlette:
    """Build the application. ``workspace`` is injected by tests."""
    state: dict[str, Any] = {"ws": workspace, "tasks": set()}

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        """Open the workspace on start and close it on stop, unless one was passed in."""
        owned = state["ws"] is None
        if owned:
            state["ws"] = await open_workspace(settings, tenant_id=tenant_id)
        try:
            yield
        finally:
            if state["tasks"]:
                await asyncio.gather(*state["tasks"], return_exceptions=True)
            if owned:
                await state["ws"].close()

    def authorised(request: Request) -> bool:
        """Whether the request carries the API key. Always true when no key is set."""
        if not api_key:
            return True
        given = request.headers.get("authorization", "")
        # As bytes: compare_digest refuses a str with a non-ASCII character.
        return hmac.compare_digest(given.encode(), f"Bearer {api_key}".encode())

    def guarded(handler: Any) -> Any:
        """Wrap a route: refuse a request without the key, pass the workspace to the rest."""

        async def wrapper(request: Request) -> Response:
            if not authorised(request):
                return _error(401, "missing or wrong API key")
            response: Response = await handler(request, state["ws"])
            return response

        return wrapper

    async def health(_request: Request) -> JSONResponse:
        """``GET /health``: the process answers. No key needed."""
        return JSONResponse({"status": "ok"})

    async def deposit(request: Request, ws: Workspace) -> JSONResponse:
        """``POST /documents``: store the uploaded file and ingest it in the background."""
        too_large = _error(413, f"file larger than {MAX_UPLOAD_BYTES} bytes")
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            return too_large
        try:
            form = await _capped(request, MAX_UPLOAD_BYTES).form()
        except _BodyTooLarge:
            return too_large
        upload = form.get("file")
        if upload is None or isinstance(upload, str) or not upload.filename:
            return _error(400, "send the document as multipart field 'file'")
        name = Path(upload.filename).name
        try:
            document_path(name)
        except ValueError:
            return _error(400, "not a usable file name")
        if Path(name).suffix.lower() not in INGESTIBLE_SUFFIXES:
            return _error(415, f"unsupported file type: {Path(name).suffix or name}")
        data = await upload.read()
        if not data:
            return _error(400, "the file is empty")
        already = await indexed_copy(data, name, ws)
        if already is not None:
            return JSONResponse(
                {"document": already.doc_slug, "status": "indexed", "unchanged": True}
            )
        try:
            document_id = await register_document(data, name, ws)
        except IngestionError as exc:
            logger.warning("registration_failed", file=name, error=str(exc))
            return _error(409, f"{name} could not be registered")
        record = await ws.catalog.get_by_id(document_id)
        assert record is not None

        async def run() -> None:
            try:
                await process_document(document_id, ws, isolated=isolated)
            except IngestionError as exc:
                # Already written on the catalogue row; the caller polls it.
                logger.warning("ingestion_failed", doc_slug=record.doc_slug, error=str(exc))

        task = asyncio.create_task(run())
        state["tasks"].add(task)
        task.add_done_callback(state["tasks"].discard)
        return JSONResponse({"document": record.doc_slug, "status": "pending"}, status_code=202)

    async def list_documents(request: Request, ws: Workspace) -> JSONResponse:
        """``GET /documents``: one page of the catalogue (``q``, ``page``, ``page_size``)."""
        try:
            page = max(1, int(request.query_params.get("page", "1")))
            size = min(200, max(1, int(request.query_params.get("page_size", "50"))))
        except ValueError:
            return _error(400, "page and page_size must be integers")
        found = await ws.catalog.list_documents(
            query=request.query_params.get("q"), page=page, page_size=size
        )
        return JSONResponse(found.model_dump(mode="json"))

    async def get_document(request: Request, ws: Workspace) -> JSONResponse:
        """``GET /documents/{slug}``: one document and its ingestion status."""
        document = await ws.catalog.get_document(request.path_params["slug"])
        if document is None:
            return _error(404, "no such document")
        return JSONResponse(document.model_dump(mode="json"))

    async def remove_document(request: Request, ws: Workspace) -> JSONResponse:
        """``DELETE /documents/{slug}``: remove the extracts, the file and the catalogue row."""
        try:
            deleted = await delete_document(request.path_params["slug"], ws)
        except CorpusStorageError as exc:
            logger.warning("deletion_failed", doc_slug=request.path_params["slug"], error=str(exc))
            return _error(500, "the files of the document could not be deleted; ask again")
        if not deleted:
            return _error(404, "no such document")
        return JSONResponse({"deleted": request.path_params["slug"]})

    async def page_image(request: Request, ws: Workspace) -> Response:
        """``GET /documents/{slug}/pages/{n}``: the PDF page as a PNG, ``quote`` outlined."""
        record = await ws.catalog.get_document_record(request.path_params["slug"])
        if record is None:
            return _error(404, "no such document")
        if not record.filename.lower().endswith(".pdf"):
            return _error(415, "page images exist for PDF documents only")
        number = request.path_params["number"]
        quote = request.query_params.get("quote", "")

        def render() -> bytes:
            data = ws.storage.read_bytes(record.storage_key)
            boxes = locate_in_pdf(data, number, quote) if quote else []
            return render_page(data, number, boxes)

        try:
            image = await asyncio.to_thread(render)
        except IndexError:
            return _error(404, "no such page")
        return Response(image, media_type="image/png")

    async def run_search(request: Request, ws: Workspace) -> JSONResponse:
        """``POST /search``: the extracts that answer ``query``, each with its citation."""
        try:
            body = await request.json()
            if not isinstance(body["query"], str):
                raise TypeError("query")
            query = body["query"].strip()
            top_n = int(body["top_n"]) if body.get("top_n") is not None else None
        except (ValueError, KeyError, TypeError):
            return _error(400, 'send {"query": "...", "top_n": 7}')
        if not query:
            return _error(400, "the query is empty")
        if top_n is not None and not 1 <= top_n <= 50:
            return _error(400, "top_n must be between 1 and 50")
        return JSONResponse(await asyncio.to_thread(search, query, ws, top_n=top_n))

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/health", health),
            Route("/documents", guarded(deposit), methods=["POST"]),
            Route("/documents", guarded(list_documents), methods=["GET"]),
            Route("/documents/{slug}", guarded(get_document), methods=["GET"]),
            Route("/documents/{slug}", guarded(remove_document), methods=["DELETE"]),
            Route("/documents/{slug}/pages/{number:int}", guarded(page_image), methods=["GET"]),
            Route("/search", guarded(run_search), methods=["POST"]),
        ],
    )
