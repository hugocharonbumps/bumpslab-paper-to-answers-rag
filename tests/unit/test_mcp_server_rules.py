"""The MCP server's tool surface, citation rule and session keys."""

from __future__ import annotations

from types import SimpleNamespace

import mcp_types as types

from atlas_rag.mcp import tools, verify
from atlas_rag.mcp.server import (
    CITATION_RULE,
    INSTRUCTIONS,
    RULES_HEADER,
    session_key,
    text_blocks,
    tool_definitions,
    with_rules_header,
)


def _result(*texts: str, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text) for text in texts],
        is_error=is_error,
        structured_content={"citations": []},
    )


def test_every_tool_is_read_only() -> None:
    definitions = tool_definitions()
    assert [tool.name for tool in definitions] == [
        tools.TOOL_SEARCH_CORPUS,
        tools.TOOL_FETCH_DOCUMENT,
        tools.TOOL_FETCH_PAGE_IMAGE,
        tools.TOOL_LIST_DOCUMENTS,
        tools.TOOL_CORPUS_OVERVIEW,
        verify.TOOL_VERIFY_ANSWER,
    ]
    for tool in definitions:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False


def test_no_tool_takes_a_tenant() -> None:
    assert tool_definitions()
    for tool in tool_definitions():
        assert not [name for name in tool.input_schema["properties"] if "tenant" in name]
        assert tool.input_schema["additionalProperties"] is False


def test_the_instructions_and_the_header_state_the_same_rule() -> None:
    assert CITATION_RULE in INSTRUCTIONS
    assert CITATION_RULE in RULES_HEADER
    assert "[file, page N]" in CITATION_RULE
    assert "never make one up" in CITATION_RULE


def test_a_successful_result_is_prefixed_with_the_rule() -> None:
    wrapped = with_rules_header(_result("1 extract(s) found.", "[pump.pdf, page 2]\nText"))
    assert text_blocks(wrapped) == [RULES_HEADER, "1 extract(s) found.", "[pump.pdf, page 2]\nText"]
    assert wrapped.structured_content == {"citations": []}


def test_an_error_result_is_left_as_it_is() -> None:
    error = _result("'doc_slug' is required.", is_error=True)
    assert with_rules_header(error) is error


def test_text_blocks_skips_other_content() -> None:
    result = types.CallToolResult(
        content=[
            types.TextContent(type="text", text="first"),
            types.ImageContent(type="image", data="AAAA", mime_type="image/png"),
            types.TextContent(type="text", text="second"),
        ]
    )
    assert text_blocks(result) == ["first", "second"]


def test_the_session_key_is_the_http_session_when_there_is_one() -> None:
    ctx = SimpleNamespace(request=SimpleNamespace(headers={"mcp-session-id": "session-1"}))
    assert session_key(ctx, "acme") == "session-1"


def test_the_session_key_falls_back_to_the_tenant() -> None:
    assert session_key(SimpleNamespace(request=None), "acme") == "acme"
    assert session_key(SimpleNamespace(request=SimpleNamespace(headers={})), "acme") == "acme"
    assert session_key(SimpleNamespace(), "acme") == "acme"
