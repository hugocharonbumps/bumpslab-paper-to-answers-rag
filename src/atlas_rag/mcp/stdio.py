"""The stdio transport: one process serves one tenant."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mcp.server.stdio import stdio_server

from atlas_rag.mcp.server import build_server
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.config import Settings
    from atlas_rag.ingestion.sparse import SparseEncoder
    from atlas_rag.mcp.context import TenantContext

logger = get_logger(__name__)


async def serve_stdio(
    context: TenantContext, *, settings: Settings, sparse_encoder: SparseEncoder | None
) -> None:
    """Serve ``context``'s corpus over stdin and stdout until the host disconnects."""
    server = build_server(
        resolve_tenant=lambda: context, settings=settings, sparse_encoder=sparse_encoder
    )
    logger.info("mcp_stdio_starting", tenant_id=context.tenant_id)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())
