"""Table headers across page breaks, and the document title.

A table that continues on the next page comes without its header: the parser
does not repeat it. The chunker puts the header back in the chunk text, so the
reader of the chunk can name its columns.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas_rag.ingestion import (
    DocumentMeta,
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    build_visual_header,
    chunk_document,
    embedding_text,
)
from atlas_rag.ingestion.chunker import (
    Chunk,
    TableHeaderTracker,
    _header_rows,
    _is_data_row,
    _is_separator,
    find_document_title,
    has_header,
)

# A table whose header and separator are on page 1 and whose rows go on page 2.
_HEADER_BLOCK = (
    "| Artikelnummer | Produktname | 20°C R(1) | 90°C R(1) |\n"
    "|---|---|---|---|\n"
    "| 700000101Tst | GKN 3x6/6 LNPE hf schwarz | 3.08 | 3.93 |\n"
    "| 700000102Tst | GKN 3x10/10 LNPE hf schwarz | 1.83 | 2.33 |"
)
_CONTINUATION = (
    "| 700000103Tst | GKN flex 1x150/50 LPEN hf schwarz | 0.129 | 0.169 |\n"
    "| 700000104Tst | GKN 1x150/50 LPEN hf schwarz | 0.124 | 0.162 |\n"
    "| 700000105Tst | GKN 1x185/61.6 LPE hf schwarz | 0.0991 | 0.131 |"
)


def _doc(pages: list[str]) -> ParsedDocument:
    parsed_pages = [ParsedPage(page_number=i, text=t) for i, t in enumerate(pages, 1)]
    return ParsedDocument(
        source_path=Path("/tmp/fiche.pdf"),
        markdown="\n".join(pages),
        pages=parsed_pages,
        metadata=ParsedMetadata(
            title="fiche",
            language_detected="de",
            total_pages=len(parsed_pages),
            parsing_duration_s=0.1,
        ),
    )


def _meta() -> DocumentMeta:
    return DocumentMeta(document_id="doc-acme-kabel", doc_slug="acme-kabel")


def _tables(pages: list[str]) -> list[Chunk]:
    chunks = chunk_document(_doc(pages), doc_meta=_meta(), ingestion_id="test")
    return [c for c in chunks if c.metadata.chunk_type == "table"]


# --- Continuation across a page break ---


def test_a_continuation_gets_the_header_of_the_previous_page() -> None:
    pages = [f"## Leiterwiderstand\n\n{_HEADER_BLOCK}", _CONTINUATION]
    tables = _tables(pages)
    assert len(tables) == 2, "one table per page expected"

    continuation = tables[1]
    assert continuation.metadata.page_number == 2
    assert "90°C R(1)" in continuation.text, "the page 2 extract lacks its column headers"
    assert "1x150" in continuation.text, "the data rows must still be there"
    assert continuation.text.endswith(_CONTINUATION), "the header is prefixed, nothing is replaced"


def test_a_page_that_has_its_own_header_is_left_alone() -> None:
    tables = _tables([f"## Leiterwiderstand\n\n{_HEADER_BLOCK}", _CONTINUATION])
    assert tables[0].text == f"## Leiterwiderstand\n\n{_HEADER_BLOCK}"


def test_row_label_and_column_name_end_up_in_the_same_extract() -> None:
    """A question naming a row and a column must have an extract holding both."""
    tables = _tables([f"## Leiterwiderstand\n\n{_HEADER_BLOCK}", _CONTINUATION])
    holders = [t for t in tables if "1x150" in t.text and "90°C" in t.text]
    assert holders, "no extract holds both '1x150' and '90°C'"


# --- Guards: a wrong header costs more than a missing one ---


@pytest.mark.parametrize(
    ("case", "next_section", "next_page", "next_block"),
    [
        ("different section", ["Autre"], 2, _CONTINUATION),
        ("earlier page", ["Leiterwiderstand"], 1, _CONTINUATION),
        ("pages later", ["Leiterwiderstand"], 4, _CONTINUATION),
        ("different column count", ["Leiterwiderstand"], 2, "| a | b |\n| c | d |"),
    ],
)
def test_no_inheritance_outside_the_guards(
    case: str, next_section: list[str], next_page: int, next_block: str
) -> None:
    tracker = TableHeaderTracker()
    tracker.complete(_HEADER_BLOCK, ["Leiterwiderstand"], 1)
    result = tracker.complete(next_block, next_section, next_page)
    assert result == next_block, f"header inherited despite: {case}"


def test_a_table_that_runs_over_three_pages_keeps_its_header() -> None:
    tracker = TableHeaderTracker()
    tracker.complete(_HEADER_BLOCK, ["Leiterwiderstand"], 1)
    for page in (2, 3):
        assert "90°C R(1)" in tracker.complete(_CONTINUATION, ["Leiterwiderstand"], page)


def test_nothing_happens_without_a_remembered_header() -> None:
    assert TableHeaderTracker().complete(_CONTINUATION, ["X"], 2) == _CONTINUATION


# --- Building blocks ---


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("|---|---|", True),
        ("| --- | --- |", True),
        ("|:---|---:|", True),
        ("| Artikelnummer | Produktname |", False),
        ("| 0.124 | 0.162 |", False),
        ("| | |", False),  # empty cells are not a separator
    ],
)
def test_is_separator(line: str, expected: bool) -> None:
    assert _is_separator(line) is expected


def test_header_rows_go_up_to_the_separator_included() -> None:
    assert _header_rows(_HEADER_BLOCK) == _HEADER_BLOCK.splitlines()[:2]


def test_header_rows_are_empty_on_a_continuation() -> None:
    assert _header_rows(_CONTINUATION) == []


def test_a_long_table_always_gets_the_document_header() -> None:
    """The length threshold applies to text chunks only."""
    assert has_header("table", "x" * 5000) is True
    assert has_header("text", "x" * 5000) is False
    assert has_header("text", "court") is True


# --- Document title ---


def test_the_document_title_is_the_first_heading_met() -> None:
    parsed = _doc(["## XKDT Câble MT à isolation XLPE 1x300 Cu/35\n\ntexte", "## CARACTÉRISTIQUES"])
    assert find_document_title(parsed) == "XKDT Câble MT à isolation XLPE 1x300 Cu/35"


def test_the_title_is_found_after_a_first_page_without_heading() -> None:
    assert find_document_title(_doc(["page de garde", "# Fiche produit"])) == "Fiche produit"


def test_a_document_without_heading_has_no_title() -> None:
    assert find_document_title(_doc(["que du texte"])) is None


def test_the_title_reaches_the_indexed_text() -> None:
    """A file name that does not name the product: the title makes it findable."""
    pages = ["## XKDT Câble MT à isolation XLPE 1x300 Cu/35\n\n" + _HEADER_BLOCK, _CONTINUATION]
    parsed = ParsedDocument(
        source_path=Path("/tmp/Globex_10152579_FR.pdf"),
        markdown="\n".join(pages),
        pages=[ParsedPage(page_number=i, text=t) for i, t in enumerate(pages, 1)],
        metadata=ParsedMetadata(
            title="x", language_detected="fr", total_pages=2, parsing_duration_s=0.1
        ),
    )
    chunks = chunk_document(
        parsed,
        doc_meta=DocumentMeta(document_id="d", doc_slug="s", filename="Globex_10152579_FR.pdf"),
        ingestion_id="test",
    )
    tables = [c for c in chunks if c.metadata.chunk_type == "table"]
    assert tables, "no table extract"
    for table in tables:
        assert "XKDT" in embedding_text(table), "the product name is missing from the indexed text"


def test_without_a_title_the_header_is_the_file_name_alone() -> None:
    chunks = chunk_document(
        _doc(["que du texte, sans titre\n\n" + _HEADER_BLOCK]),
        doc_meta=DocumentMeta(document_id="d", doc_slug="s"),
        ingestion_id="test",
    )
    table = next(c for c in chunks if c.metadata.chunk_type == "table")
    assert table.metadata.document_title is None
    assert build_visual_header(table.metadata) == "File: fiche.pdf"


# --- Tables as the PDF parser renders them ---

# The parser emits a separator for every block, a continuation included, and
# lays a two-level header out with its second level after the separator.
_PARSER_HEADER_BLOCK = (
    "| Artikelnummer   | Produktname   | Leiterwiderstand   | Leiterwiderstand   |\n"
    "|-----------------|---------------|--------------------|--------------------|\n"
    "| Artikelnummer   | Produktname   | 20°C R(1) Ω/km DC  | 90°C R(1) Ω/km AC  |\n"
    "| 700000101Tst    | GKN 3x6/6     |   3.08             |   3.93             |"
)
_PARSER_CONTINUATION = (
    "| 700000106Tst   | GKN flex 1x95/35 LPEN   |   0.206 |   0.267 |\n"
    "|----------------|-------------------------|---------|---------|\n"
    "| 700000104Tst   | GKN 1x150/50 LPEN       |   0.124 |   0.162 |"
)


def test_a_continuation_with_its_own_separator_still_inherits() -> None:
    tables = _tables(
        [f"## Leiterwiderstand, Reaktanz, Impedanz\n\n{_PARSER_HEADER_BLOCK}", _PARSER_CONTINUATION]
    )
    continuation = tables[1]
    assert "90°C R(1)" in continuation.text, "the continuation did not inherit the header"
    assert "0.162" in continuation.text, "the rows of the continuation must still be there"
    separators = [line for line in continuation.text.splitlines() if _is_separator(line)]
    assert len(separators) == 1, "only the separator of the inherited header must remain"


def test_a_two_level_header_is_inherited_whole() -> None:
    """The second header level comes after the separator and is kept too."""
    tables = _tables(
        [f"## Leiterwiderstand, Reaktanz, Impedanz\n\n{_PARSER_HEADER_BLOCK}", _PARSER_CONTINUATION]
    )
    assert "20°C R(1)" in tables[1].text and "90°C R(1)" in tables[1].text


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("| 700000106Tst | GKN flex 1x95/35 | 0.206 | 0.267 |", True),
        ("| Artikelnummer | Produktname | 20°C R(1) Ω/km DC |", False),
        ("| Flexibilité du conducteur | Classe 2 |", False),
        ("|---|---|", False),
        ("| 11'363 | 8 kg |", True),
    ],
)
def test_is_data_row(line: str, expected: bool) -> None:
    assert _is_data_row(line) is expected


# --- The title must name the document, not one of its sections ---


@pytest.mark.parametrize(
    "name",
    [
        "XKDT Câble MT à isolation XLPE",
        "H-LINE 450 CÂBLE DATA UIUTP 4X2XO.54",
        "CARACTERISTIQUES TECHNIQUES DES TRANSFORMATEURS",
        "GKN flex 1x240/80 LPEN noir sans halogène",
        "Declaration of Conformity",
    ],
)
def test_a_heading_that_names_the_document_is_kept(name: str) -> None:
    parsed = _doc([f"## {name}\n\ntexte"])
    assert find_document_title(parsed) == name


@pytest.mark.parametrize("noise", ["Contact", "Mittolbundaniralo", "Sommaire", "Index"])
def test_a_section_heading_or_noise_is_rejected(noise: str) -> None:
    assert find_document_title(_doc([f"## {noise}\n\ntexte"])) is None


def test_single_word_titles_are_rejected_even_when_real() -> None:
    """The rule errs on the side of rejecting: the file name is then used."""
    assert find_document_title(_doc(["## Starkstromkabel\n\ntexte"])) is None
    assert find_document_title(_doc(["## EU-Konformitätserklärung\n\ntexte"])) is None
