"""A citation to any ingestible document type must be recognised."""

from __future__ import annotations

import pytest

from atlas_rag.ingestion import parser
from atlas_rag.mcp.citation_registry import CitationRegistry
from atlas_rag.utils.citations import CITABLE_EXTENSIONS, CITATION_RE


def _ingestible_suffixes() -> set[str]:
    """Read from the parser, so the list cannot drift from it."""
    return (
        {".pdf", parser._DOC_SUFFIX}
        | parser._TEXT_SUFFIXES
        | parser._OFFICE_SUFFIXES
        | parser._HTML_SUFFIXES
        | parser._EMAIL_SUFFIXES
        | parser._IMAGE_SUFFIXES
        | parser._SPREADSHEET_SUFFIXES
    )


def test_every_ingestible_type_is_citable() -> None:
    missing = {s.lstrip(".") for s in _ingestible_suffixes()} - set(CITABLE_EXTENSIONS)
    assert not missing, f"ingestible but not citable: {sorted(missing)}"


@pytest.mark.parametrize("suffix", sorted(_ingestible_suffixes()))
def test_citation_is_matched_for(suffix: str) -> None:
    match = CITATION_RE.search(f"voir [rapport{suffix}, page 3] pour le détail")
    assert match is not None
    assert match.group(1) == f"rapport{suffix}"
    assert int(match.group(2)) == 3


def test_docx_is_not_cut_down_to_doc() -> None:
    match = CITATION_RE.search("[note.docx, page 2]")
    assert match is not None and match.group(1) == "note.docx"


def test_adjacent_citations_stay_separate() -> None:
    found = CITATION_RE.findall("[a.xlsx, page 1][b.pdf, p.2]")
    assert found == [("a.xlsx", "1"), ("b.pdf", "2")]


def test_spreadsheet_citation_is_verified_once_served() -> None:
    registry = CitationRegistry()
    registry.record("tenant", "session", ['[inventaire.xlsx, page 2]\nSheet "Budget"'])
    result = registry.verify("tenant", "session", "Loyer 4200 [inventaire.xlsx, page 2].")
    assert [v.status for v in result.checked] == ["verified"]
    other = registry.verify("tenant", "session", "[inventaire.xlsx, page 9]")
    assert [v.status for v in other.checked] == ["unresolved"]
