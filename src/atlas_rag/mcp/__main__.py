"""``python -m atlas_rag.mcp``: the MCP server over stdio.

This is the command an MCP host is configured to launch. It serves the tenant
named by ``ATLAS_TENANT_ID``, or ``Settings.default_tenant_id`` when unset.
"""

from __future__ import annotations

import asyncio

from atlas_rag.config import get_settings
from atlas_rag.ingestion.pipeline import open_workspace
from atlas_rag.mcp.context import TenantContext
from atlas_rag.mcp.stdio import serve_stdio
from atlas_rag.utils.logging import configure_logging


async def main() -> None:
    """Open the workspace and serve it until the host disconnects."""
    configure_logging()
    settings = get_settings()
    ws = await open_workspace(settings)
    context = TenantContext(
        tenant_id=ws.tenant_id, store=ws.store, catalog=ws.catalog, storage=ws.storage
    )
    try:
        await serve_stdio(context, settings=settings, sparse_encoder=ws.sparse)
    finally:
        await ws.close()


if __name__ == "__main__":
    asyncio.run(main())
