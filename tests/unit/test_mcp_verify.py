"""``verify_answer`` called directly, with a real ``CitationRegistry``."""

from __future__ import annotations

import pytest

from atlas_rag.mcp.citation_registry import CitationRegistry
from atlas_rag.mcp.verify import _MAX_TEXT_LENGTH, verify_answer

_TENANT = "tenant-a"
_SESSION = "session-1"


async def test_verified_citation_is_reported_verified() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT, _SESSION, ["[devis.pdf, page 1]\nLe prix est de 366,50 CHF."])

    result = await verify_answer(
        {"text": "Le prix est de 366,50 CHF [devis.pdf, page 1]."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    assert result.is_error is False
    citations = result.structured_content["citations"]
    assert citations == [
        {"literal": "[devis.pdf, page 1]", "filename": "devis.pdf", "page": 1, "status": "verified"}
    ]
    assert result.structured_content["pool_available"] is True
    summary = result.content[0].text
    assert "1 citation(s) checked" in summary
    assert "all match" in summary


async def test_fabricated_citation_is_reported_unresolved() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT, _SESSION, ["[devis.pdf, page 1]\nLe prix est de 366,50 CHF."])

    result = await verify_answer(
        {"text": "Le prix est de 366,50 CHF [ghost.pdf, page 9]."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    citations = result.structured_content["citations"]
    assert citations[0]["status"] == "unresolved"
    assert result.is_error is False  # a finding, not a protocol error
    summary = result.content[0].text
    assert "match NO extract" in summary
    assert "[ghost.pdf, page 9]" in summary


async def test_a_citation_the_server_forgot_is_not_called_made_up() -> None:
    registry = CitationRegistry(max_per_session=1)
    registry.record(_TENANT, _SESSION, ["[devis.pdf, page 1]", "[devis.pdf, page 2]"])

    result = await verify_answer(
        {"text": "Prix [devis.pdf, page 1], délai [devis.pdf, page 2]."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    statuses = [c["status"] for c in result.structured_content["citations"]]
    assert statuses == ["undetermined", "verified"]
    summary = result.content[0].text
    assert "UNDETERMINED" in summary and "match NO extract" not in summary


async def test_empty_pool_is_reported_undetermined() -> None:
    """A session that was served nothing gets neither "all match" nor "no match"."""
    registry = CitationRegistry()

    result = await verify_answer(
        {"text": "Cote 22,09 mm [devis.pdf, page 1]."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    assert result.structured_content["pool_available"] is False
    summary = result.content[0].text
    assert "UNDETERMINED" in summary
    assert "not valid" in summary
    # Not the message of a citation that was compared and did not match.
    assert "match NO extract" not in summary


async def test_no_citation_in_text_is_reported_as_nothing_to_check() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT, _SESSION, ["[devis.pdf, page 1]\ntexte"])

    result = await verify_answer(
        {"text": "Aucune affirmation sourcée ici."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    assert result.structured_content["citations"] == []
    assert "No [file, page N] citation" in result.content[0].text


async def test_empty_text_is_a_tool_error_not_a_verdict() -> None:
    registry = CitationRegistry()

    result = await verify_answer(
        {"text": "   "}, tenant_id=_TENANT, session_key=_SESSION, registry=registry
    )

    assert result.is_error is True


async def test_text_over_the_max_length_is_a_tool_error() -> None:
    registry = CitationRegistry()
    too_long = "x" * (_MAX_TEXT_LENGTH + 1)

    result = await verify_answer(
        {"text": too_long}, tenant_id=_TENANT, session_key=_SESSION, registry=registry
    )

    assert result.is_error is True
    assert str(_MAX_TEXT_LENGTH) in result.content[0].text


async def test_text_at_exactly_the_max_length_is_accepted() -> None:
    registry = CitationRegistry()
    exactly_at_cap = "x" * _MAX_TEXT_LENGTH

    result = await verify_answer(
        {"text": exactly_at_cap}, tenant_id=_TENANT, session_key=_SESSION, registry=registry
    )

    assert result.is_error is False


async def test_missing_text_argument_is_a_tool_error() -> None:
    registry = CitationRegistry()

    result = await verify_answer({}, tenant_id=_TENANT, session_key=_SESSION, registry=registry)

    assert result.is_error is True


async def test_mixed_verified_and_unresolved_citations_are_both_reported() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT, _SESSION, ["[devis.pdf, page 1]\ntexte"])

    result = await verify_answer(
        {"text": "A [devis.pdf, page 1] mais aussi B [invente.pdf, page 2]."},
        tenant_id=_TENANT,
        session_key=_SESSION,
        registry=registry,
    )

    citations = result.structured_content["citations"]
    assert {c["filename"]: c["status"] for c in citations} == {
        "devis.pdf": "verified",
        "invente.pdf": "unresolved",
    }
    summary = result.content[0].text
    assert "1 of 2 citation(s)" in summary


@pytest.mark.parametrize("session_key", ["session-1", "session-2"])
async def test_verify_answer_only_reads_the_session_it_is_given(session_key: str) -> None:
    registry = CitationRegistry()
    registry.record(_TENANT, "session-1", ["[devis.pdf, page 1]\ntexte"])

    result = await verify_answer(
        {"text": "[devis.pdf, page 1]"},
        tenant_id=_TENANT,
        session_key=session_key,
        registry=registry,
    )

    expected_status = "verified" if session_key == "session-1" else "unresolved"
    assert result.structured_content["citations"][0]["status"] == expected_status
