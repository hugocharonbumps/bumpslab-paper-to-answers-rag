"""No MCP tool schema exposes a tenant argument.

Every declared tool schema is walked recursively, so a tool added later is
checked as well once it is listed in ``_ALL_SCHEMAS``.
"""

from __future__ import annotations

from typing import Any

from atlas_rag.mcp import tools, verify

_FORBIDDEN_SUBSTRINGS = ("tenant", "org_id", "organization_id")

_ALL_SCHEMAS = (
    tools.SEARCH_CORPUS_SCHEMA,
    tools.FETCH_DOCUMENT_SCHEMA,
    tools.LIST_DOCUMENTS_SCHEMA,
    tools.FETCH_PAGE_IMAGE_SCHEMA,
    tools.CORPUS_OVERVIEW_SCHEMA,
    verify.VERIFY_ANSWER_SCHEMA,
)


def _iter_property_names(schema: dict[str, Any]) -> set[str]:
    """Every JSON-schema property name declared anywhere in ``schema``."""
    names: set[str] = set()
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for name, sub in properties.items():
            names.add(name)
            if isinstance(sub, dict):
                names |= _iter_property_names(sub)
    return names


def test_no_tool_schema_declares_a_tenant_argument() -> None:
    assert _ALL_SCHEMAS
    for schema in _ALL_SCHEMAS:
        names = _iter_property_names(schema)
        for name in names:
            lowered = name.lower()
            assert not any(bad in lowered for bad in _FORBIDDEN_SUBSTRINGS), (
                f"tool schema exposes a tenant-shaped argument {name!r}: {schema}"
            )


def test_tool_schemas_reject_additional_properties() -> None:
    """A closed schema lets a strict client refuse an extra key before sending it."""
    for schema in _ALL_SCHEMAS:
        assert schema.get("additionalProperties") is False


def test_handlers_never_read_a_tenant_from_the_arguments() -> None:
    """The handlers' source never reads a tenant key off the tool arguments."""
    import inspect

    source = inspect.getsource(tools) + inspect.getsource(verify)
    # ``tenant`` appears in these modules only as the context type and as the
    # parameter ``verify_answer`` receives from the server.
    assert 'arguments.get("tenant' not in source
    assert 'arguments["tenant' not in source
