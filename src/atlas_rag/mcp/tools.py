"""The retrieval tools of the MCP server.

``search_corpus`` finds extracts, ``fetch_document`` reads a document or one of
its pages, ``list_documents`` browses the catalogue. Every handler receives a
:class:`~atlas_rag.mcp.context.TenantContext` built by the transport: no tool
accepts a tenant as an argument, so a model cannot ask for another tenant's
data.

Each extract is served under its ``[file, page N]`` citation. That literal is
what :mod:`atlas_rag.mcp.verify` later checks an answer against.
"""

from __future__ import annotations

import asyncio
import base64
import io
import re
from typing import TYPE_CHECKING, Any

import mcp_types as types

from atlas_rag.ingestion.chunker import VISUAL_CHUNK_TYPES
from atlas_rag.mcp.resources import build_resource_uri
from atlas_rag.retrieval import retrieve
from atlas_rag.utils.citations import format_citation
from atlas_rag.utils.logging import get_logger
from atlas_rag.utils.text import normalize_text

if TYPE_CHECKING:
    from atlas_rag.config import Settings
    from atlas_rag.ingestion.sparse import SparseEncoder
    from atlas_rag.mcp.context import TenantContext
    from atlas_rag.retrieval.pipeline import RetrievalResult
    from atlas_rag.storage import SearchHit

logger = get_logger(__name__)

TOOL_SEARCH_CORPUS = "search_corpus"
TOOL_FETCH_DOCUMENT = "fetch_document"
TOOL_LIST_DOCUMENTS = "list_documents"
TOOL_FETCH_PAGE_IMAGE = "fetch_page_image"
TOOL_CORPUS_OVERVIEW = "corpus_overview"

#: Stands for the text of an extract that has none: a page that is only an image.
NO_TEXT = "(visual content: see the page image)"

DEFAULT_SEARCH_TOP_K = 8
MAX_SEARCH_TOP_K = 20
#: Extracts returned by one ``fetch_document`` call. A longer document is
#: read in several calls, with ``offset``.
FETCH_DOCUMENT_PAGE_SIZE = 300
#: Extracts of one document read from the index to order and count them.
FETCH_DOCUMENT_SCAN_CAP = 100_000
#: The kinds of extract ``search_corpus`` can be restricted to.
CONTENT_TYPES = ("text", "table", "image_page", "mixed")
DEFAULT_LIST_PAGE_SIZE = 25
MAX_LIST_PAGE_SIZE = 100
#: A page image heavier than this as PNG is sent as JPEG instead.
IMAGE_BYTES_BUDGET = 300_000
IMAGE_JPEG_QUALITY = 85

SEARCH_CORPUS_DESCRIPTION = (
    "Hybrid search (meaning and keywords) over the documents of this corpus: "
    "drawings, data sheets, manuals, spreadsheets, e-mails. Call it before answering "
    "any question about what the documents say (a dimension, a rating, a part number, "
    "a procedure) instead of answering from memory. Each extract comes under its "
    "source, written [file, page N]: quote that literal unchanged for every fact you "
    "state. Give `doc_slug` to search inside one document, `language` or "
    "`content_type` to narrow the search. A search returns a handful of extracts: "
    "never compute a total from it, read the document with fetch_document instead."
)

FETCH_DOCUMENT_DESCRIPTION = (
    "Return the text of one document of the corpus, or of a single page when `page` "
    "is given, rebuilt from its indexed extracts. Get `doc_slug` from search_corpus "
    "or list_documents. Use it when you need the full context of a document you "
    "have already identified, rather than searching for it piece by piece. A long "
    f"document comes {FETCH_DOCUMENT_PAGE_SIZE} extracts at a time: the result gives the total "
    "and the `offset` of the next call. Read every part before computing a sum, a "
    "count or a ranking over a spreadsheet."
)

FETCH_PAGE_IMAGE_DESCRIPTION = (
    "Return the image of one page of a document, as it was rendered at ingestion. "
    "Use it to read a drawing, a wiring diagram, a chart or a scanned page yourself "
    "when the text of an extract is not enough. Get `doc_slug` and `page` from a "
    "citation returned by search_corpus or fetch_document."
)

CORPUS_OVERVIEW_DESCRIPTION = (
    "Describe the corpus in counts: documents, pages, extracts, languages, file "
    "types and the date of the last update. Use it once, to know what you can "
    "search, before listing or searching."
)

LIST_DOCUMENTS_DESCRIPTION = (
    "List the documents of the corpus, optionally filtered by language or by a "
    "free-text query on their name and title. Use it to see what exists before a "
    "targeted search or read."
)

SEARCH_CORPUS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "The question, in natural language."},
        "top_k": {
            "type": "integer",
            "description": f"Most extracts to return (default {DEFAULT_SEARCH_TOP_K}).",
            "minimum": 1,
            "maximum": MAX_SEARCH_TOP_K,
        },
        "doc_slug": {
            "type": "string",
            "description": "Search inside this document only (from list_documents).",
        },
        "language": {
            "type": "string",
            "description": "Keep extracts in this language only (for example fr, de, en).",
        },
        "content_type": {
            "type": "string",
            "enum": list(CONTENT_TYPES),
            "description": (
                "Keep one kind of extract only: text, table, image_page (a drawing or "
                "a scanned page) or mixed (text with a figure)."
            ),
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

FETCH_DOCUMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_slug": {
            "type": "string",
            "description": "The document identifier, from search_corpus or list_documents.",
        },
        "page": {
            "type": "integer",
            "description": "Return this page only (all pages when omitted).",
            "minimum": 1,
        },
        "offset": {
            "type": "integer",
            "description": "Extracts to skip, in reading order (default 0).",
            "minimum": 0,
        },
        "limit": {
            "type": "integer",
            "description": f"Most extracts to return (default {FETCH_DOCUMENT_PAGE_SIZE}).",
            "minimum": 1,
            "maximum": FETCH_DOCUMENT_PAGE_SIZE,
        },
    },
    "required": ["doc_slug"],
    "additionalProperties": False,
}

FETCH_PAGE_IMAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_slug": {
            "type": "string",
            "description": "The document identifier, from search_corpus or list_documents.",
        },
        "page": {"type": "integer", "description": "The page number, from 1.", "minimum": 1},
    },
    "required": ["doc_slug", "page"],
    "additionalProperties": False,
}

CORPUS_OVERVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {},
    "additionalProperties": False,
}

LIST_DOCUMENTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Optional free-text filter."},
        "language": {
            "type": "string",
            "description": "Optional language filter (for example fr, de, en).",
        },
        "page": {"type": "integer", "description": "Result page (default 1).", "minimum": 1},
        "page_size": {
            "type": "integer",
            "description": (
                f"Documents per page (default {DEFAULT_LIST_PAGE_SIZE}, "
                f"at most {MAX_LIST_PAGE_SIZE})."
            ),
            "minimum": 1,
            "maximum": MAX_LIST_PAGE_SIZE,
        },
    },
    "additionalProperties": False,
}


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )


def source_block(filename: str, page: int, text: str) -> str:
    """One extract as the host reads it: its citation, then its text."""
    return f"{format_citation(filename, page)}\n{text}"


def _hit_page(hit: SearchHit) -> int:
    try:
        return max(int(hit.payload.get("page_number", 1)), 1)
    except (TypeError, ValueError):
        return 1


_CHUNK_INDEX = re.compile(r"-c(\d+)$")


def reading_order(hit: SearchHit) -> tuple[int, int, str]:
    """Sort key that puts the extracts of a document back in reading order.

    The index of an extract ends its identifier (``…-c0012``). It is compared
    as a number: as text, extract 1000 would come before extract 999.
    """
    match = _CHUNK_INDEX.search(hit.chunk_id)
    return (_hit_page(hit), int(match.group(1)) if match else 0, hit.chunk_id)


async def search_corpus(
    arguments: dict[str, Any],
    ctx: TenantContext,
    *,
    settings: Settings,
    sparse_encoder: SparseEncoder | None,
) -> types.CallToolResult:
    """Search the tenant's corpus and return the extracts under their citations.

    The page image of a hit is attached when the tenant has file storage and
    ``settings.mcp_return_page_images`` is set, so the host can read a drawing
    itself rather than rely on its description.
    """
    # The same normalisation as at ingestion: a query and an extract must agree
    # on soft hyphens, non-breaking spaces and the like to match.
    raw_query = arguments.get("query", "")
    query = normalize_text(raw_query).strip() if isinstance(raw_query, str) else ""
    if not query:
        return _error("The query is empty: say what you are looking for.")

    top_k = arguments.get("top_k") or DEFAULT_SEARCH_TOP_K
    if not isinstance(top_k, int) or not (1 <= top_k <= MAX_SEARCH_TOP_K):
        return _error(f"'top_k' must be an integer between 1 and {MAX_SEARCH_TOP_K}.")

    filters: dict[str, Any] = {}
    doc_slug = str(arguments.get("doc_slug") or "").strip()
    if doc_slug:
        if await ctx.catalog.get_document(doc_slug) is None:
            return _error(f"No document '{doc_slug}' in this corpus.")
        filters["doc_slug"] = doc_slug
    language = str(arguments.get("language") or "").strip().lower()
    if language:
        filters["language"] = language
    content_type = arguments.get("content_type")
    if content_type:
        if content_type not in CONTENT_TYPES:
            return _error(f"'content_type' must be one of: {', '.join(CONTENT_TYPES)}.")
        filters["chunk_type"] = content_type

    result = await asyncio.to_thread(
        retrieve,
        query,
        settings=settings,
        store=ctx.store,
        sparse_encoder=sparse_encoder,
        use_rerank=settings.rerank_provider != "none",
        top_n=top_k,
        filters=filters,
    )
    hits = result.hits
    if not hits:
        message = "No relevant extract found."
        if filters:
            message += " The search was restricted: try again without the filters."
        return types.CallToolResult(content=[types.TextContent(type="text", text=message)])

    images = await page_images_for(hits, ctx, settings)
    content: list[
        types.TextContent
        | types.ImageContent
        | types.AudioContent
        | types.ResourceLink
        | types.EmbeddedResource
    ] = [types.TextContent(type="text", text=_found_line(len(hits), result))]
    citations: list[dict[str, Any]] = []
    for hit in hits:
        doc_slug = str(hit.payload.get("doc_slug") or "")
        filename = str(hit.payload.get("document_filename") or doc_slug or "?")
        page = _hit_page(hit)
        text = str(hit.payload.get("text") or NO_TEXT)
        content.append(types.TextContent(type="text", text=source_block(filename, page, text)))
        image = images.pop(str(hit.payload.get("image_key") or ""), None)
        if image is not None:
            content.append(image)
        if doc_slug:
            uri = build_resource_uri(doc_slug, page)
            content.append(types.ResourceLink(name=f"{filename} (p. {page})", uri=uri))
            citations.append(
                {
                    "doc_slug": doc_slug,
                    "filename": filename,
                    "page": page,
                    "resource_uri": uri,
                    "score": hit.score,
                }
            )

    return types.CallToolResult(
        content=content,
        structured_content={
            "citations": citations,
            "coverage": result.coverage.level if result.coverage else None,
            "rerank_degraded": result.rerank_degraded,
        },
    )


def _found_line(count: int, result: RetrievalResult) -> str:
    """The first line of a search result: how many extracts, and how far to trust them.

    The coverage is said in the text because a host reads the text: it is what
    tells it that the corpus may not hold the answer, or that the reranker was
    down and the order is the raw search order.
    """
    line = f"{count} extract(s) found."
    if result.coverage is not None:
        line += f" Coverage {result.coverage.level}: {result.coverage.reason}."
    return line


async def page_images_for(
    hits: list[SearchHit], ctx: TenantContext, settings: Settings
) -> dict[str, types.ImageContent]:
    """The page images to attach to ``hits``, by storage key.

    A page is sent once however many of its extracts were found, visual
    extracts are served first, and at most ``settings.mcp_max_page_images``
    images are returned. An image that cannot be read is left out: the extract
    is then served as text only.
    """
    if not settings.mcp_return_page_images or ctx.storage is None:
        return {}

    keys: list[str] = []
    visual_first = sorted(
        hits, key=lambda hit: str(hit.payload.get("chunk_type")) not in VISUAL_CHUNK_TYPES
    )
    for hit in visual_first:
        key = str(hit.payload.get("image_key") or "")
        if key and key not in keys:
            keys.append(key)
    keys = keys[: max(0, settings.mcp_max_page_images)]
    if not keys:
        return {}

    loaded = await asyncio.gather(
        *(asyncio.to_thread(load_page_image, key, ctx, settings) for key in keys)
    )
    return {key: image for key, image in zip(keys, loaded, strict=True) if image is not None}


def load_page_image(key: str, ctx: TenantContext, settings: Settings) -> types.ImageContent | None:
    """Read, downscale and encode one page image, or ``None`` if it cannot be read.

    The image is downscaled to ``settings.mcp_page_image_max_px`` on its longest
    side and sent as PNG, or as JPEG when the PNG exceeds
    :data:`IMAGE_BYTES_BUDGET`.
    """
    from PIL import Image

    try:
        storage = ctx.storage
        assert storage is not None
        with Image.open(io.BytesIO(storage.read_bytes(key))) as source:
            image = source.convert("RGB")
        limit = max(256, settings.mcp_page_image_max_px)
        if max(image.size) > limit:
            image.thumbnail((limit, limit))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        data, media_type = buffer.getvalue(), "image/png"
        if len(data) > IMAGE_BYTES_BUDGET:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY, optimize=True)
            data, media_type = buffer.getvalue(), "image/jpeg"
    except Exception as exc:
        logger.warning(
            "mcp_page_image_unavailable",
            tenant_id=ctx.tenant_id,
            error=f"{type(exc).__name__}: {exc}"[:200],
        )
        return None
    return types.ImageContent(
        type="image", data=base64.b64encode(data).decode("ascii"), mime_type=media_type
    )


async def fetch_document(arguments: dict[str, Any], ctx: TenantContext) -> types.CallToolResult:
    """Return a document's text, or one page of it, from its indexed extracts.

    Extracts are served in reading order, ``limit`` at a time from ``offset``.
    The result states how many the document has and where the next call starts,
    so a host can read a long spreadsheet to the end before computing over it.
    """
    doc_slug = str(arguments.get("doc_slug", "")).strip()
    if not doc_slug:
        return _error("'doc_slug' is required.")
    page = arguments.get("page")
    if page is not None and (not isinstance(page, int) or page < 1):
        return _error("'page' must be an integer of at least 1.")
    offset = arguments.get("offset") or 0
    if not isinstance(offset, int) or offset < 0:
        return _error("'offset' must be an integer of at least 0.")
    limit = arguments.get("limit") or FETCH_DOCUMENT_PAGE_SIZE
    if not isinstance(limit, int) or not (1 <= limit <= FETCH_DOCUMENT_PAGE_SIZE):
        return _error(f"'limit' must be an integer between 1 and {FETCH_DOCUMENT_PAGE_SIZE}.")

    document = await ctx.catalog.get_document(doc_slug)
    if document is None:
        return _error(f"No document '{doc_slug}' in this corpus.")

    filters: dict[str, Any] = {"doc_slug": doc_slug}
    if page is not None:
        filters["page_number"] = page
    found = await asyncio.to_thread(ctx.store.scroll_all, filters, FETCH_DOCUMENT_SCAN_CAP)
    scope = f"page {page}" if page is not None else "this document"
    if not found:
        return _error(f"'{doc_slug}' is in the catalogue but nothing is indexed for {scope}.")
    total = len(found)
    if offset >= total:
        return _error(f"'offset' is {offset} but {scope} has {total} extract(s).")

    hits = sorted(found, key=reading_order)[offset : offset + limit]
    next_offset = offset + len(hits) if offset + len(hits) < total else None
    blocks = [
        types.TextContent(
            type="text",
            text=source_block(
                str(hit.payload.get("document_filename") or document.filename),
                _hit_page(hit),
                str(hit.payload.get("text") or NO_TEXT),
            ),
        )
        for hit in hits
    ]
    header = (
        f"{document.title} ({document.filename}), "
        f"extracts {offset + 1} to {offset + len(hits)} of {total}."
    )
    if next_offset is not None:
        header += f" Not the whole of it: call again with offset={next_offset} to read on."
    if total >= FETCH_DOCUMENT_SCAN_CAP:
        header += f" Only the first {FETCH_DOCUMENT_SCAN_CAP} extracts were counted."
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=header), *blocks],
        structured_content={
            "doc_slug": doc_slug,
            "resource_uri": build_resource_uri(doc_slug, page),
            "chunk_count": len(hits),
            "total": total,
            "offset": offset,
            "next_offset": next_offset,
            "truncated": next_offset is not None,
        },
    )


async def fetch_page_image(
    arguments: dict[str, Any], ctx: TenantContext, *, settings: Settings
) -> types.CallToolResult:
    """Return the stored image of one page, under its citation."""
    doc_slug = str(arguments.get("doc_slug", "")).strip()
    if not doc_slug:
        return _error("'doc_slug' is required.")
    page = arguments.get("page")
    if not isinstance(page, int) or page < 1:
        return _error("'page' must be an integer of at least 1.")
    if ctx.storage is None or not settings.mcp_return_page_images:
        return _error("Page images are not served by this server.")

    document = await ctx.catalog.get_document(doc_slug)
    if document is None:
        return _error(f"No document '{doc_slug}' in this corpus.")

    hits = await asyncio.to_thread(
        ctx.store.scroll, {"doc_slug": doc_slug, "page_number": page}, FETCH_DOCUMENT_PAGE_SIZE
    )
    key = next((str(hit.payload["image_key"]) for hit in hits if hit.payload.get("image_key")), "")
    image = await asyncio.to_thread(load_page_image, key, ctx, settings) if key else None
    if image is None:
        return _error(f"No image is stored for page {page} of '{doc_slug}'.")

    filename = str(hits[0].payload.get("document_filename") or document.filename)
    return types.CallToolResult(
        content=[
            types.TextContent(type="text", text=source_block(filename, page, "(page image)")),
            image,
        ],
        structured_content={
            "doc_slug": doc_slug,
            "page": page,
            "resource_uri": build_resource_uri(doc_slug, page),
        },
    )


async def corpus_overview(_arguments: dict[str, Any], ctx: TenantContext) -> types.CallToolResult:
    """Describe the tenant's corpus in counts."""
    overview = await ctx.catalog.overview()
    if not overview.documents:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="The corpus is empty.")],
            structured_content=overview.model_dump(mode="json"),
        )

    def listed(counts: dict[str, int]) -> str:
        return ", ".join(f"{name} {count}" for name, count in counts.items())

    lines = [
        f"{overview.documents} document(s), {overview.pages} page(s), "
        f"{overview.extracts} extract(s).",
        f"File types: {listed(overview.by_file_type)}.",
        f"Languages: {listed(overview.by_language)}.",
        f"Status: {listed(overview.by_status)}.",
    ]
    if overview.last_updated_at is not None:
        lines.append(f"Last update: {overview.last_updated_at.date().isoformat()}.")
    return types.CallToolResult(
        content=[types.TextContent(type="text", text="\n".join(lines))],
        structured_content=overview.model_dump(mode="json"),
    )


async def list_documents(arguments: dict[str, Any], ctx: TenantContext) -> types.CallToolResult:
    """List the tenant's documents, filtered and paginated."""
    from atlas_rag.catalog import DocumentFilters

    page = arguments.get("page") or 1
    page_size = arguments.get("page_size") or DEFAULT_LIST_PAGE_SIZE
    if not isinstance(page, int) or page < 1:
        return _error("'page' must be an integer of at least 1.")
    if not isinstance(page_size, int) or not (1 <= page_size <= MAX_LIST_PAGE_SIZE):
        return _error(f"'page_size' must be an integer between 1 and {MAX_LIST_PAGE_SIZE}.")

    raw_query = arguments.get("query")
    result = await ctx.catalog.list_documents(
        filters=DocumentFilters(language=arguments.get("language") or None),
        query=normalize_text(str(raw_query)) if raw_query else None,
        page=page,
        page_size=page_size,
    )
    if not result.items:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="No document matches.")]
        )

    lines = [f"{result.total} document(s), page {result.page}/{max(result.pages, 1)}."]
    lines.extend(f"- {doc.doc_slug}: {doc.title} ({doc.filename})" for doc in result.items)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text="\n".join(lines))],
        structured_content={
            "items": [item.model_dump(mode="json") for item in result.items],
            "total": result.total,
            "page": result.page,
            "pages": result.pages,
        },
    )
