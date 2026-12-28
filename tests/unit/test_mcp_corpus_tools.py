"""The MCP server read through a real client: tools, prompts and house rules.

The corpus is a real catalogue (SQLite) and a real vector store (in-memory
Qdrant) holding one long spreadsheet and one drawing, so the paging and the
ordering are the ones a host meets.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any

import mcp_types as types
import pytest
from mcp import Client
from mcp.shared.exceptions import MCPError
from PIL import Image
from qdrant_client import QdrantClient

from atlas_rag.catalog import DocumentCatalogStore, DocumentStatus
from atlas_rag.config import Settings
from atlas_rag.mcp import build_server, tools
from atlas_rag.mcp.context import TenantContext
from atlas_rag.mcp.resources import build_resource_uri
from atlas_rag.mcp.server import CITATION_RULE
from atlas_rag.providers import clear_provider_cache, register_embedder
from atlas_rag.storage import QdrantStore
from atlas_rag.storage.tenant_scoped_store import build_tenant_store

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.ext.asyncio import async_sessionmaker

ROWS = 1205
SHEET = "prices.xlsx"
DRAWING = "wiring.pdf"
OTHER_IMAGE_KEY = "tenants/other/pages/wiring/page_001.png"
IMAGE_KEY = "tenants/acme/pages/wiring/page_002.png"


class _Storage:
    """Serves one page image and nothing else, and records what it was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def read_bytes(self, key: str) -> bytes:
        self.asked.append(key)
        if key != IMAGE_KEY:
            raise FileNotFoundError(key)
        buffer = io.BytesIO()
        Image.new("RGB", (40, 60), (200, 200, 200)).save(buffer, format="PNG")
        return buffer.getvalue()


def _point(
    doc: str, slug: str, index: int, text: str, **payload: Any
) -> tuple[str, list[float], None, dict[str, Any]]:
    fields = {
        "doc_slug": slug,
        "document_filename": doc,
        "page_number": 1,
        "chunk_type": "table",
        "language": "en",
        "text": text,
        **payload,
    }
    return (f"{slug}-p{fields['page_number']:03d}-c{index:03d}", [1.0, 0.0], None, fields)


@pytest.fixture
async def context(catalog_session_factory: async_sessionmaker) -> TenantContext:
    catalog = DocumentCatalogStore(catalog_session_factory, "acme")
    for path, pages, chunks, language in (
        (SHEET, 1, ROWS, "en"),
        (DRAWING, 2, 2, "de"),
    ):
        doc_id = await catalog.upsert_document(
            storage_key=f"tenants/acme/documents/{path}",
            file_path=path,
            filename=path,
            title=path.rsplit(".", 1)[0],
        )
        await catalog.update_status(doc_id, status=DocumentStatus.INDEXED, chunk_count=chunks)
        await catalog.describe(doc_id, page_count=pages, language=language)

    # Another tenant's document: it must not be counted.
    await DocumentCatalogStore(catalog_session_factory, "other").upsert_document(
        storage_key="tenants/other/documents/theirs.docx",
        file_path="theirs.docx",
        filename="theirs.docx",
        title="theirs",
    )

    shared = QdrantStore(QdrantClient(":memory:"), "test", vector_size=2, with_sparse=False)
    shared.ensure_collection()
    store = build_tenant_store(shared, "acme")
    store.upsert_chunks(
        [_point(SHEET, "prices", row, f"row {row}: amount {row}") for row in range(ROWS)]
        + [
            _point(DRAWING, "wiring", 0, "Terminal list", chunk_type="text", language="de"),
            _point(
                DRAWING,
                "wiring",
                1,
                "",
                page_number=2,
                chunk_type="image_page",
                language="de",
                image_key=IMAGE_KEY,
            ),
        ]
    )
    # Another tenant's extract of the same document name: it must never be read.
    # Nor is its image of a page of the same document name, a page of which
    # this tenant holds no image.
    build_tenant_store(shared, "other").upsert_chunks(
        [
            _point(SHEET, "prices", 0, "not yours"),
            _point(
                DRAWING,
                "wiring",
                0,
                "",
                chunk_type="image_page",
                image_key=OTHER_IMAGE_KEY,
            ),
        ]
    )
    return TenantContext(tenant_id="acme", store=store, catalog=catalog, storage=_Storage())


def _client(context: TenantContext, **overrides: Any) -> Client:
    settings = Settings(_env_file=None, rerank_provider="none", **overrides)
    server = build_server(resolve_tenant=lambda: context, settings=settings, sparse_encoder=None)
    return Client(server, raise_exceptions=True)


def _texts(result: types.CallToolResult) -> list[str]:
    return [block.text for block in result.content if isinstance(block, types.TextContent)]


# ── The tool list ────────────────────────────────────────────────────


async def test_the_server_lists_six_tools_and_four_prompts(context: TenantContext) -> None:
    async with _client(context) as client:
        listed = await client.list_tools()
        prompts = await client.list_prompts()
    assert [tool.name for tool in listed.tools] == [
        "search_corpus",
        "fetch_document",
        "fetch_page_image",
        "list_documents",
        "corpus_overview",
        "verify_answer",
    ]
    assert [prompt.name for prompt in prompts.prompts] == [
        "answer_with_citations",
        "summarize_document",
        "compare_documents",
        "compute_over_spreadsheet",
    ]


# ── fetch_document: a long document is read to the end ───────────────


async def test_a_long_document_is_read_in_order_page_after_page(context: TenantContext) -> None:
    seen: list[str] = []
    offset: int | None = 0
    calls = 0
    async with _client(context) as client:
        while offset is not None:
            result = await client.call_tool(
                "fetch_document", {"doc_slug": "prices", "offset": offset}
            )
            assert not result.is_error
            structured = result.structured_content
            assert structured is not None
            assert structured["total"] == ROWS
            blocks = _texts(result)[2:]
            # Every extract comes under the citation of its own page.
            assert {block.split("\n", 1)[0] for block in blocks} == {f"[{SHEET}, page 1]"}
            seen.extend(block.split("\n", 1)[1] for block in blocks)
            offset = structured["next_offset"]
            calls += 1

    assert calls == 5
    # Row 1000 comes after row 999: the order is numeric, and no row is read
    # twice or skipped, nor is the other tenant's row.
    assert seen == [f"row {row}: amount {row}" for row in range(ROWS)]


async def test_the_header_says_what_was_read_and_where_to_go_on(context: TenantContext) -> None:
    async with _client(context) as client:
        first = await client.call_tool("fetch_document", {"doc_slug": "prices", "limit": 10})
        last = await client.call_tool("fetch_document", {"doc_slug": "prices", "offset": 1200})
    assert "extracts 1 to 10 of 1205" in _texts(first)[1]
    assert "offset=10" in _texts(first)[1]
    assert first.structured_content is not None
    assert first.structured_content["truncated"] is True
    assert "extracts 1201 to 1205 of 1205" in _texts(last)[1]
    assert "offset=" not in _texts(last)[1]
    assert last.structured_content is not None
    assert last.structured_content["next_offset"] is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"doc_slug": "prices", "offset": 1205}, "'offset' is 1205"),
        ({"doc_slug": "prices", "offset": -1}, "'offset' must be"),
        ({"doc_slug": "prices", "limit": 301}, "'limit' must be"),
        ({"doc_slug": "nope"}, "No document 'nope'"),
    ],
)
async def test_fetch_document_refuses_what_it_cannot_serve(
    context: TenantContext, arguments: dict[str, Any], message: str
) -> None:
    async with _client(context) as client:
        result = await client.call_tool("fetch_document", arguments)
    assert result.is_error
    assert message in _texts(result)[0]


# ── fetch_page_image ─────────────────────────────────────────────────


async def test_a_page_image_comes_under_its_citation(context: TenantContext) -> None:
    async with _client(context) as client:
        result = await client.call_tool("fetch_page_image", {"doc_slug": "wiring", "page": 2})
        # The citation was served, so an answer may quote it.
        verdict = await client.call_tool(
            "verify_answer", {"text": f"L1 goes to U1 [{DRAWING}, page 2]."}
        )
    assert not result.is_error
    assert _texts(result) == [
        f"Citation rule for this result: {CITATION_RULE}",
        f"[{DRAWING}, page 2]\n(page image)",
    ]
    images = [block for block in result.content if isinstance(block, types.ImageContent)]
    assert len(images) == 1
    assert images[0].mime_type == "image/png"
    assert verdict.structured_content is not None
    assert [c["status"] for c in verdict.structured_content["citations"]] == ["verified"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"doc_slug": "wiring", "page": 1}, "No image is stored for page 1"),
        ({"doc_slug": "wiring", "page": 9}, "No image is stored for page 9"),
        ({"doc_slug": "nope", "page": 1}, "No document 'nope'"),
        ({"doc_slug": "wiring", "page": 0}, "'page' must be"),
    ],
)
async def test_fetch_page_image_says_why_there_is_no_image(
    context: TenantContext, arguments: dict[str, Any], message: str
) -> None:
    async with _client(context) as client:
        result = await client.call_tool("fetch_page_image", arguments)
    assert result.is_error
    assert message in _texts(result)[0]


async def test_page_images_can_be_switched_off(context: TenantContext) -> None:
    async with _client(context, mcp_return_page_images=False) as client:
        result = await client.call_tool("fetch_page_image", {"doc_slug": "wiring", "page": 2})
    assert result.is_error
    assert "not served" in _texts(result)[0]


# ── corpus_overview ──────────────────────────────────────────────────


async def test_the_overview_counts_the_tenant_s_corpus(context: TenantContext) -> None:
    async with _client(context) as client:
        result = await client.call_tool("corpus_overview", {})
    text = _texts(result)[1]
    assert "2 document(s), 3 page(s), 1207 extract(s)." in text
    assert "File types: pdf 1, xlsx 1." in text
    assert "Languages: de 1, en 1." in text
    assert result.structured_content is not None
    assert result.structured_content["by_status"] == {"indexed": 2}


async def test_an_empty_corpus_says_so(catalog_session_factory: async_sessionmaker) -> None:
    empty = TenantContext(
        tenant_id="nobody",
        store=object(),
        catalog=DocumentCatalogStore(catalog_session_factory, "nobody"),
    )
    async with _client(empty) as client:
        result = await client.call_tool("corpus_overview", {})
    assert _texts(result)[1] == "The corpus is empty."


# ── search_corpus filters ────────────────────────────────────────────


@pytest.fixture
def searched(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the retrieval by a recorder: the filters are what is under test."""
    calls: list[dict[str, Any]] = []

    class _Nothing:
        hits: list[Any] = []  # noqa: RUF012
        coverage = None

    def fake_retrieve(query: str, **kwargs: Any) -> _Nothing:
        calls.append({"query": query, "filters": kwargs.get("filters")})
        return _Nothing()

    monkeypatch.setattr(tools, "retrieve", fake_retrieve)
    return calls


async def test_search_filters_reach_the_store(
    context: TenantContext, searched: list[dict[str, Any]]
) -> None:
    async with _client(context) as client:
        plain = await client.call_tool("search_corpus", {"query": "terminal"})
        narrowed = await client.call_tool(
            "search_corpus",
            {"query": "terminal", "doc_slug": "wiring", "language": "DE", "content_type": "table"},
        )
    assert searched[0]["filters"] == {}
    assert searched[1]["filters"] == {
        "doc_slug": "wiring",
        "language": "de",
        "chunk_type": "table",
    }
    assert "without the filters" not in _texts(plain)[1]
    assert "without the filters" in _texts(narrowed)[1]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"query": "x", "doc_slug": "nope"}, "No document 'nope'"),
        ({"query": "x", "content_type": "picture"}, "'content_type' must be one of"),
    ],
)
async def test_a_wrong_filter_is_refused_before_searching(
    context: TenantContext,
    searched: list[dict[str, Any]],
    arguments: dict[str, Any],
    message: str,
) -> None:
    async with _client(context) as client:
        result = await client.call_tool("search_corpus", arguments)
    assert result.is_error
    assert message in _texts(result)[0]
    assert searched == []


# ── Prompts and house rules ──────────────────────────────────────────


async def test_a_prompt_expands_with_its_arguments(context: TenantContext) -> None:
    async with _client(context) as client:
        result = await client.get_prompt(
            "compute_over_spreadsheet", {"doc_slug": "prices", "question": "total of Amount"}
        )
    text = result.messages[0].content.text
    assert "'prices': total of Amount" in text
    assert "until no offset is given" in text
    assert "House rules" not in text


async def test_house_rules_are_read_from_the_environment(
    context: TenantContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = tmp_path / "our-rules.md"
    rules.write_text("<!-- for the author only -->\n- Torques are in N·m.\n", encoding="utf-8")
    monkeypatch.setenv("HOUSE_RULES_PATH", str(rules))
    server = build_server(
        resolve_tenant=lambda: context,
        settings=Settings(_env_file=None),
        sparse_encoder=None,
    )
    assert server.instructions is not None
    assert CITATION_RULE in server.instructions
    assert server.instructions.endswith("- Torques are in N·m.")
    assert "author only" not in server.instructions

    async with Client(server, raise_exceptions=True) as client:
        prompt = await client.get_prompt("answer_with_citations", {"question": "torque?"})
    assert prompt.messages[0].content.text.endswith("- Torques are in N·m.")


async def test_without_a_rules_file_the_instructions_are_the_citation_rule(
    context: TenantContext, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None, house_rules_path=str(tmp_path / "absent.md"))
    server = build_server(resolve_tenant=lambda: context, settings=settings, sparse_encoder=None)
    assert server.instructions is not None
    assert "House rules" not in server.instructions


# ── Tenants and citations, against a real store ──────────────────────


async def test_a_page_image_is_never_read_from_another_tenant_s_extract(
    context: TenantContext,
) -> None:
    """Another tenant holds an image of page 1 of a document of the same name."""
    async with _client(context) as client:
        mine = await client.call_tool("fetch_page_image", {"doc_slug": "wiring", "page": 2})
        theirs = await client.call_tool("fetch_page_image", {"doc_slug": "wiring", "page": 1})
    assert not mine.is_error
    assert theirs.is_error
    assert context.storage is not None
    assert context.storage.asked == [IMAGE_KEY]


class _QueryEmbedder:
    """Every query is the vector the other tenant's extract was indexed under."""

    identity = "query/2"
    dimensions = 2
    multimodal = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    embed_queries = embed_documents


async def test_search_corpus_serves_only_the_tenant_s_extracts_under_their_citation(
    catalog_session_factory: async_sessionmaker,
) -> None:
    shared = QdrantStore(QdrantClient(":memory:"), "test", vector_size=2, with_sparse=False)
    shared.ensure_collection()
    store = build_tenant_store(shared, "acme")
    store.upsert_chunks(
        [("ours", [0.6, 0.8], None, _point("pump.pdf", "pump", 0, "Torque 24 Nm")[3])]
    )
    # The closest extract to any query, in another tenant.
    build_tenant_store(shared, "other").upsert_chunks(
        [("theirs", [1.0, 0.0], None, _point("secret.pdf", "secret", 0, "not yours")[3])]
    )
    context = TenantContext(
        tenant_id="acme",
        store=store,
        catalog=DocumentCatalogStore(catalog_session_factory, "acme"),
        storage=None,
    )
    register_embedder("query", lambda _settings: _QueryEmbedder())
    clear_provider_cache()
    async with _client(context, embedding_provider="query") as client:
        result = await client.call_tool("search_corpus", {"query": "torque"})
    assert not result.is_error
    texts = _texts(result)
    assert texts[-1] == "[pump.pdf, page 1]\nTorque 24 Nm"
    assert "not yours" not in "\n".join(texts)


async def test_list_documents_lists_the_tenant_s_catalogue(context: TenantContext) -> None:
    async with _client(context) as client:
        everything = await client.call_tool("list_documents", {})
        german = await client.call_tool("list_documents", {"language": "de"})
        named = await client.call_tool("list_documents", {"query": "prices"})
        nothing = await client.call_tool("list_documents", {"query": "theirs"})

    def slugs(result: types.CallToolResult) -> list[str]:
        assert result.structured_content is not None
        return sorted(item["doc_slug"] for item in result.structured_content["items"])

    assert slugs(everything) == ["prices", "wiring"]
    assert "- prices: prices (prices.xlsx)" in _texts(everything)[-1]
    assert slugs(german) == ["wiring"]
    assert slugs(named) == ["prices"]
    assert _texts(nothing)[-1] == "No document matches."


async def test_a_resource_is_the_text_of_a_page_under_its_citation(context: TenantContext) -> None:
    async with _client(context) as client:
        read = await client.read_resource(build_resource_uri("wiring", 1))
        # Reading a resource serves its citation, so an answer may quote it.
        verdict = await client.call_tool(
            "verify_answer", {"text": f"See the terminal list [{DRAWING}, page 1]."}
        )
        with pytest.raises(MCPError, match="No document 'nope'"):
            await client.read_resource(build_resource_uri("nope", None))
    (content,) = read.contents
    assert isinstance(content, types.TextResourceContents)
    assert f"[{DRAWING}, page 1]\nTerminal list" in content.text
    assert verdict.structured_content is not None
    assert [c["status"] for c in verdict.structured_content["citations"]] == ["verified"]
