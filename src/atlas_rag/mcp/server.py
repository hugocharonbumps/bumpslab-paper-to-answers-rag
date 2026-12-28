"""The MCP server: tools, prompts and one resource over a tenant's corpus.

Tools: ``search_corpus``, ``fetch_document``, ``fetch_page_image``,
``list_documents``, ``corpus_overview`` (see :mod:`atlas_rag.mcp.tools`) and
``verify_answer`` (see :mod:`atlas_rag.mcp.verify`). Prompts: see
:mod:`atlas_rag.mcp.prompts`. Resource: ``atlas://doc/{doc_slug}``, the text of
a document or of one of its pages.

Three things push the host model towards grounded answers:

- the server instructions state the citation rule once, at connection;
- every successful tool result is prefixed with that rule, because a host may
  drop the instructions from its context during a long conversation;
- every ``[file, page N]`` literal served is recorded, so ``verify_answer`` can
  tell a citation that was served from one that was made up.

The operator's house rules (:mod:`atlas_rag.mcp.house_rules`) are stated after
the citation rule, in the instructions and in every prompt.

The server never resolves a tenant itself. The transport passes
``resolve_tenant``, which returns the tenant of the call being served.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mcp_types as types
from mcp.server.lowlevel.server import Server
from mcp.shared.exceptions import MCPError

from atlas_rag import __version__
from atlas_rag.mcp import prompts, tools, verify
from atlas_rag.mcp.citation_registry import CitationRegistry
from atlas_rag.mcp.house_rules import load_house_rules
from atlas_rag.mcp.resources import SCHEME, build_resource_uri, parse_resource_uri

if TYPE_CHECKING:
    from atlas_rag.config import Settings
    from atlas_rag.ingestion.sparse import SparseEncoder
    from atlas_rag.mcp.context import TenantContextResolver

SERVER_NAME = "atlas"
SERVER_VERSION = __version__

CITATION_RULE = (
    "State no technical value (dimension, tolerance, material, rating, price, lead "
    "time, quantity) that does not appear literally in an extract returned by this "
    "server. If the information is not there, say so plainly instead of inferring or "
    "estimating it. Quote every [file, page N] citation exactly as received and never "
    "make one up."
)

INSTRUCTIONS = (
    "This server gives access to a corpus of documents. Every piece of sourced "
    "content it returns carries its reference, written [file, page N]. "
    f"{CITATION_RULE}"
)

RULES_HEADER = f"Citation rule for this result: {CITATION_RULE}"

RESOURCE_TEMPLATE_URI = f"{SCHEME}://doc/{{doc_slug}}"

#: The tools whose result is served content: their citations are recorded for
#: ``verify_answer``.
CITING_TOOLS = frozenset(
    {tools.TOOL_SEARCH_CORPUS, tools.TOOL_FETCH_DOCUMENT, tools.TOOL_FETCH_PAGE_IMAGE}
)


def build_instructions(house_rules: str = "") -> str:
    """The instructions stated at connection: the citation rule, then the house rules."""
    if not house_rules:
        return INSTRUCTIONS
    return (
        f"{INSTRUCTIONS}\n\nHouse rules set by the operator of this corpus. They add to "
        f"the citation rule and never relax it:\n{house_rules}"
    )


def tool_definitions() -> list[types.Tool]:
    """The tools the server exposes. All are read-only."""
    read_only = types.ToolAnnotations(
        read_only_hint=True, destructive_hint=False, idempotent_hint=True
    )
    return [
        types.Tool(
            name=tools.TOOL_SEARCH_CORPUS,
            description=tools.SEARCH_CORPUS_DESCRIPTION,
            input_schema=tools.SEARCH_CORPUS_SCHEMA,
            annotations=read_only,
        ),
        types.Tool(
            name=tools.TOOL_FETCH_DOCUMENT,
            description=tools.FETCH_DOCUMENT_DESCRIPTION,
            input_schema=tools.FETCH_DOCUMENT_SCHEMA,
            annotations=read_only,
        ),
        types.Tool(
            name=tools.TOOL_FETCH_PAGE_IMAGE,
            description=tools.FETCH_PAGE_IMAGE_DESCRIPTION,
            input_schema=tools.FETCH_PAGE_IMAGE_SCHEMA,
            annotations=read_only,
        ),
        types.Tool(
            name=tools.TOOL_LIST_DOCUMENTS,
            description=tools.LIST_DOCUMENTS_DESCRIPTION,
            input_schema=tools.LIST_DOCUMENTS_SCHEMA,
            annotations=read_only,
        ),
        types.Tool(
            name=tools.TOOL_CORPUS_OVERVIEW,
            description=tools.CORPUS_OVERVIEW_DESCRIPTION,
            input_schema=tools.CORPUS_OVERVIEW_SCHEMA,
            annotations=read_only,
        ),
        types.Tool(
            name=verify.TOOL_VERIFY_ANSWER,
            description=verify.VERIFY_ANSWER_DESCRIPTION,
            input_schema=verify.VERIFY_ANSWER_SCHEMA,
            annotations=read_only,
        ),
    ]


def session_key(ctx: Any, tenant_id: str) -> str:
    """The key under which this call's citations are recorded.

    Over HTTP it is the ``mcp-session-id`` header, so two conversations of the
    same tenant do not share a pool. Over stdio there is one conversation per
    process and the tenant id is enough.
    """
    request = getattr(ctx, "request", None)
    headers = getattr(request, "headers", None)
    session_id = headers.get("mcp-session-id") if headers is not None else None
    return str(session_id) if session_id else tenant_id


def text_blocks(result: types.CallToolResult) -> list[str]:
    """The text of every text block of ``result``, in order."""
    return [block.text for block in result.content if isinstance(block, types.TextContent)]


def with_rules_header(result: types.CallToolResult) -> types.CallToolResult:
    """Prefix a successful result with the citation rule. Errors are left as is."""
    if result.is_error:
        return result
    header = types.TextContent(type="text", text=RULES_HEADER)
    return result.model_copy(update={"content": [header, *result.content]})


def build_server(
    *,
    resolve_tenant: TenantContextResolver,
    settings: Settings,
    sparse_encoder: SparseEncoder | None,
    citation_registry: CitationRegistry | None = None,
) -> Server:
    """Build the MCP server.

    Args:
        resolve_tenant: Returns the tenant of the call being served.
        settings: Application settings.
        sparse_encoder: Encodes queries for keyword search; ``None`` makes
            ``search_corpus`` dense only.
        citation_registry: Where served citations are recorded. A new one is
            created when omitted; pass a shared one to keep the pool across
            server instances.
    """
    registry = citation_registry if citation_registry is not None else CitationRegistry()
    house_rules = load_house_rules(settings.house_rules_path)
    definitions = tool_definitions()
    names = {tool.name for tool in definitions}

    async def on_list_tools(_ctx: Any, _params: Any) -> types.ListToolsResult:
        """List the tools of this server."""
        return types.ListToolsResult(tools=definitions)

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        """Run one tool for the tenant of this server."""
        if params.name not in names:
            raise MCPError(code=types.INVALID_PARAMS, message=f"Unknown tool: {params.name!r}")
        tenant = resolve_tenant()
        key = session_key(ctx, tenant.tenant_id)
        arguments = params.arguments or {}

        if params.name == tools.TOOL_SEARCH_CORPUS:
            result = await tools.search_corpus(
                arguments, tenant, settings=settings, sparse_encoder=sparse_encoder
            )
        elif params.name == tools.TOOL_FETCH_DOCUMENT:
            result = await tools.fetch_document(arguments, tenant)
        elif params.name == tools.TOOL_FETCH_PAGE_IMAGE:
            result = await tools.fetch_page_image(arguments, tenant, settings=settings)
        elif params.name == tools.TOOL_LIST_DOCUMENTS:
            result = await tools.list_documents(arguments, tenant)
        elif params.name == tools.TOOL_CORPUS_OVERVIEW:
            result = await tools.corpus_overview(arguments, tenant)
        else:
            result = await verify.verify_answer(
                arguments, tenant_id=tenant.tenant_id, session_key=key, registry=registry
            )

        if params.name in CITING_TOOLS and not result.is_error:
            registry.record(tenant.tenant_id, key, text_blocks(result))
        return with_rules_header(result)

    async def on_list_resources(_ctx: Any, _params: Any) -> types.ListResourcesResult:
        """List no resource: documents are reached through the template."""
        # Documents are reached through the template below, not enumerated. The
        # handler must exist all the same: hosts call it at connection.
        return types.ListResourcesResult(resources=[])

    async def on_list_resource_templates(
        _ctx: Any, _params: Any
    ) -> types.ListResourceTemplatesResult:
        """Declare the URI template a document's text is read through."""
        return types.ListResourceTemplatesResult(
            resource_templates=[
                types.ResourceTemplate(
                    name="document",
                    uri_template=RESOURCE_TEMPLATE_URI,
                    description=(
                        "A document of the corpus (atlas://doc/{doc_slug}), or one of its "
                        "pages (atlas://doc/{doc_slug}#page=N)."
                    ),
                    mime_type="text/plain",
                )
            ]
        )

    async def on_read_resource(
        ctx: Any, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        """Return the text of the document, or of the page, a resource URI names."""
        ref = parse_resource_uri(str(params.uri))
        if ref is None:
            raise MCPError(
                code=types.INVALID_PARAMS, message=f"Invalid resource URI: {params.uri!r}"
            )
        tenant = resolve_tenant()
        result = await tools.fetch_document({"doc_slug": ref.doc_slug, "page": ref.page}, tenant)
        blocks = text_blocks(result)
        if result.is_error:
            raise MCPError(
                code=types.INVALID_PARAMS,
                message=blocks[0] if blocks else "Resource not found.",
            )
        text = "\n\n".join(blocks)
        registry.record(tenant.tenant_id, session_key(ctx, tenant.tenant_id), [text])
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=build_resource_uri(ref.doc_slug, ref.page),
                    mime_type="text/plain",
                    text=text,
                )
            ]
        )

    async def on_list_prompts(_ctx: Any, _params: Any) -> types.ListPromptsResult:
        """List the prompts of this server."""
        return types.ListPromptsResult(prompts=prompts.prompt_definitions())

    async def on_get_prompt(
        _ctx: Any, params: types.GetPromptRequestParams
    ) -> types.GetPromptResult:
        """Expand one prompt into the message the host model receives."""
        try:
            text = prompts.render_prompt(params.name, params.arguments, house_rules=house_rules)
        except KeyError:
            raise MCPError(
                code=types.INVALID_PARAMS, message=f"Unknown prompt: {params.name!r}"
            ) from None
        except ValueError as exc:
            raise MCPError(code=types.INVALID_PARAMS, message=str(exc)) from None
        return types.GetPromptResult(
            messages=[
                types.PromptMessage(role="user", content=types.TextContent(type="text", text=text))
            ]
        )

    return Server(
        SERVER_NAME,
        version=SERVER_VERSION,
        instructions=build_instructions(house_rules),
        on_list_prompts=on_list_prompts,
        on_get_prompt=on_get_prompt,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        on_list_resources=on_list_resources,
        on_list_resource_templates=on_list_resource_templates,
        on_read_resource=on_read_resource,
    )
