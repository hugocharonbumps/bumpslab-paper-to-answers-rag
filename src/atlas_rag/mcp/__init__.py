"""The MCP server: search, read and list a corpus, and check citations."""

from atlas_rag.mcp.context import TenantContext
from atlas_rag.mcp.resources import DocumentResourceRef, build_resource_uri, parse_resource_uri
from atlas_rag.mcp.server import build_server

__all__ = [
    "DocumentResourceRef",
    "TenantContext",
    "build_resource_uri",
    "build_server",
    "parse_resource_uri",
]
