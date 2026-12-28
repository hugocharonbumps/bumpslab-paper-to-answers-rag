"""``verify_answer``: check an answer's citations against what was served.

The tool takes the text of an answer, finds every ``[file, page N]`` literal in
it and reports, for each, whether an extract with that citation was returned
by ``search_corpus`` or ``fetch_document`` earlier in the same session.

It checks that a citation exists, not that the sentence around it is true: a
correct citation can still support a wrong claim. An ``unresolved`` citation,
on the other hand, is a strong sign that the reference was made up.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mcp_types as types

if TYPE_CHECKING:
    from atlas_rag.mcp.citation_registry import CitationRegistry, CitationVerdict

TOOL_VERIFY_ANSWER = "verify_answer"

#: Longest text accepted. The limit is declared in the schema and enforced by
#: the handler, since a host is free not to validate against the schema.
_MAX_TEXT_LENGTH = 32_768

VERIFY_ANSWER_DESCRIPTION = (
    "Check that every [file, page N] citation in `text` matches an extract actually "
    "returned by search_corpus or fetch_document in this session. It does not check "
    "that the claim around the citation is true. Call it just before sending an "
    "answer that carries citations: an 'unresolved' citation is a strong sign of a "
    "made-up reference, to fix before answering."
)

VERIFY_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {
            "type": "string",
            "description": "The answer to check; it may hold any number of citations.",
            "maxLength": _MAX_TEXT_LENGTH,
        }
    },
    "required": ["text"],
    "additionalProperties": False,
}


def _summarize(
    pool_available: bool,
    checked: list[CitationVerdict],
    unresolved: list[CitationVerdict],
    undetermined: list[CitationVerdict],
) -> str:
    if not checked:
        return "No [file, page N] citation found in this text."
    if not pool_available:
        return (
            f"{len(checked)} citation(s) found, but no extract has been served in this "
            "session yet: the verdict is UNDETERMINED, not valid. Call search_corpus or "
            "fetch_document in this session before citing."
        )
    if unresolved:
        listed = ", ".join(c.literal for c in unresolved)
        return (
            f"{len(unresolved)} of {len(checked)} citation(s) match NO extract served in "
            f"this session: {listed}."
        )
    if undetermined:
        listed = ", ".join(c.literal for c in undetermined)
        return (
            f"{len(undetermined)} of {len(checked)} citation(s) are UNDETERMINED, not "
            "invented: this session was served more extracts than the server remembers. "
            f"Read the page again with fetch_document, then check again: {listed}."
        )
    return f"{len(checked)} citation(s) checked: all match an extract served in this session."


async def verify_answer(
    arguments: dict[str, Any],
    *,
    tenant_id: str,
    session_key: str,
    registry: CitationRegistry,
) -> types.CallToolResult:
    """Check the citations of ``arguments["text"]`` against the session's pool."""
    text = str(arguments.get("text", ""))
    if not text.strip():
        return _error("'text' is empty: nothing to check.")
    if len(text) > _MAX_TEXT_LENGTH:
        return _error(
            f"'text' is {len(text)} characters long, over the limit of {_MAX_TEXT_LENGTH}: "
            "check a shorter passage."
        )

    result = registry.verify(tenant_id, session_key, text)
    return types.CallToolResult(
        content=[
            types.TextContent(
                type="text",
                text=_summarize(
                    result.pool_available, result.checked, result.unresolved, result.undetermined
                ),
            )
        ],
        structured_content={
            "pool_available": result.pool_available,
            "citations": [
                {"literal": c.literal, "filename": c.filename, "page": c.page, "status": c.status}
                for c in result.checked
            ],
        },
    )


def _error(message: str) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=message)], is_error=True
    )
