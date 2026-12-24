"""Letterhead lines: which repeated lines are kept, and how extracts carry them.

The line is returned as printed and is never labelled as the issuer: a repeated
line can also be a version stamp or a confidentiality notice.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from atlas_rag.ingestion.chunker import ChunkMetadata, build_visual_header
from atlas_rag.ingestion.letterhead import shared_lines

_LETTERHEAD = "ACME KABEL AG | MUSTERSTRASSE 7 | 3000 BERN | +41 00 000 00 00"


def _page(*lines: str) -> str:
    return "\n".join(lines)


def test_line_repeated_on_every_page_is_returned() -> None:
    pages = [
        _page(_LETTERHEAD, "Strombelastbarkeit", "| Artikelnummer | Produktname |"),
        _page(_LETTERHEAD, "990078201Fca GKN flex 1x95/35"),
        _page(_LETTERHEAD, "Leiterwiderstand, Reaktanz, Impedanz"),
    ]
    assert shared_lines(pages) == [_LETTERHEAD]


def test_line_missing_from_one_page_is_not_kept() -> None:
    """The rule is every page, not most pages."""
    pages = [_page(_LETTERHEAD, "body"), _page(_LETTERHEAD, "body"), _page("something else")]
    assert shared_lines(pages) == []


def test_repeated_page_label_is_not_kept() -> None:
    pages = [_page("Page", "body one"), _page("Page", "body two")]
    assert shared_lines(pages) == []


@pytest.mark.parametrize(
    "noise",
    [
        "1 / 4",  # too short, and no letters
        "— 3 —",
        "________________________",  # a rule drawn with characters
        "2026",
    ],
)
def test_furniture_without_words_is_dropped(noise: str) -> None:
    assert shared_lines([_page(noise, "a"), _page(noise, "b")]) == []


def test_single_page_document_returns_nothing() -> None:
    assert shared_lines([_page(_LETTERHEAD, "body")]) == []


def test_whitespace_differences_do_not_make_two_lines() -> None:
    assert shared_lines(
        [_page(f"  {_LETTERHEAD}  "), _page(_LETTERHEAD.replace(" | ", "  |  "))]
    ) == [_LETTERHEAD]


def test_overlong_line_is_not_kept() -> None:
    """Repeated body text, such as a legal notice, is not a letterhead."""
    block = "Conditions générales de vente. " * 12
    assert shared_lines([_page(block, "a"), _page(block, "b")]) == []


def test_at_most_two_lines_longest_first() -> None:
    a, b, c = _LETTERHEAD, "Documentation technique ACME Kabel AG", "Service technique Suisse"
    result = shared_lines([_page(a, b, c, "x"), _page(a, b, c, "y")])
    assert result == [a, b]


# --- The header of an extract ---


def _meta(**kw: object) -> ChunkMetadata:
    base: dict[str, object] = {
        "chunk_id": "c1",
        "document_id": "d1",
        "doc_slug": "gkngkz",
        "document_filename": "ACME_Strombelastb.pdf",
        "page_number": 4,
        "chunk_type": "table",
        "char_count": 120,
        "token_count": 30,
        "created_at": datetime(2026, 10, 5, tzinfo=UTC),
        "updated_at": datetime(2026, 10, 5, tzinfo=UTC),
        "ingestion_id": "t",
    }
    base.update(kw)
    return ChunkMetadata(**base)  # type: ignore[arg-type]


def test_extract_header_carries_the_line() -> None:
    header = build_visual_header(_meta(letterhead=[_LETTERHEAD]))
    assert _LETTERHEAD in header


def test_line_is_not_labelled_as_an_issuer() -> None:
    header = build_visual_header(_meta(letterhead=[_LETTERHEAD]))
    for word in ("Émetteur", "Fabricant", "Fournisseur", "Marque"):
        assert word not in header, f"'{word}' is an interpretation of the line"
    assert "Letterhead" in header


def test_header_gains_no_line_without_a_letterhead() -> None:
    with_line = build_visual_header(_meta(letterhead=[_LETTERHEAD]))
    without = build_visual_header(_meta())
    assert "Letterhead" not in without
    assert len(with_line.splitlines()) == len(without.splitlines()) + 1
