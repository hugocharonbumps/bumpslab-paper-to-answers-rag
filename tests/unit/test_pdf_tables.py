"""PDF tables: continuation across pages, header bounds, merged cells from MinerU."""

from __future__ import annotations

from pathlib import Path

from atlas_rag.ingestion.chunker import (
    Chunk,
    DocumentMeta,
    _header_rows,
    _is_separator,
    chunk_document,
)
from atlas_rag.ingestion.mineru_engine import html_table_to_markdown, pages_from_structured
from atlas_rag.ingestion.parser import ParsedDocument, ParsedMetadata, ParsedPage

_HEADER = "| Repère | Désignation | Matière | Qté | Prix unitaire (CHF) |"
_SEP = "|--------|-------------|---------|-----|---------------------|"


def _row(i: int) -> str:
    material = ["Inox 316L", "Laiton", "POM-C", "Titane gr.5"][i % 4]
    return f"| R-{i:03d} | Pièce type {i} | {material} | {5 * i} | {1.25 * i:.2f} |"


def _first_page(start: int, end: int) -> str:
    return "\n".join([_HEADER, _SEP, *(_row(i) for i in range(start, end))])


def _continuation_page(start: int, end: int) -> str:
    """What both engines emit on a continuation page: a data row, then a separator."""
    return "\n".join([_row(start), _SEP, *(_row(i) for i in range(start + 1, end))])


def _tables(pages: list[str]) -> list[Chunk]:
    parsed = ParsedDocument(
        source_path=Path("/tmp/nomenclature.pdf"),
        markdown="\n".join(pages),
        pages=[ParsedPage(page_number=i, text=t) for i, t in enumerate(pages, 1)],
        metadata=ParsedMetadata(total_pages=len(pages)),
    )
    chunks = chunk_document(
        parsed,
        doc_meta=DocumentMeta(document_id="d", doc_slug="s", filename="nomenclature.pdf"),
        ingestion_id="t",
    )
    return _one_per_page([c for c in chunks if c.metadata.chunk_type == "table"])


def _one_per_page(pieces: list[Chunk]) -> list[Chunk]:
    """Rejoin the pieces a long table was cut into, one table per page.

    Each piece repeats the header; the copies after the first are dropped, so
    the tests below read a page's table as the parser produced it.
    """
    tables: list[Chunk] = []
    for piece in pieces:
        last = tables[-1] if tables else None
        if last is None or last.metadata.page_number != piece.metadata.page_number:
            tables.append(piece.model_copy(deep=True))
            continue
        first, rows = last.text.splitlines(), piece.text.splitlines()
        shared = 0
        while shared < min(len(first), len(rows)) and first[shared] == rows[shared]:
            shared += 1
        last.text = "\n".join([*first, *rows[shared:]])
    return tables


def test_header_is_two_lines_not_the_whole_table() -> None:
    """Rows with two numeric cells out of five are still recognised as data."""
    assert _header_rows(_first_page(1, 36)) == [_HEADER, _SEP]


def test_continuation_pages_inherit_the_header() -> None:
    tables = _tables(
        [
            f"## Nomenclature\n\n{_first_page(1, 36)}",
            _continuation_page(36, 74),
            _continuation_page(74, 80),
        ]
    )
    assert [t.metadata.page_number for t in tables] == [1, 2, 3]
    for table in tables[1:]:
        lines = table.text.splitlines()
        assert lines[0] == _HEADER
        assert sum(_is_separator(line) for line in lines) == 1
    # Nothing lost, nothing doubled, order kept, and each row stays on its page.
    assert tables[1].text.splitlines()[2:] == [_row(i) for i in range(36, 74)]
    assert tables[2].text.splitlines()[2:] == [_row(i) for i in range(74, 80)]


def test_a_new_table_on_the_next_page_keeps_its_own_header() -> None:
    """Same width, but text where the first table always has numbers."""
    other = "\n".join(
        [
            "| Poste | Responsable | Atelier | Équipe | Remarque |",
            _SEP,
            "| Tournage | M. Durand | A | Matin | RAS |",
            "| Fraisage | Mme Roy | B | Soir | RAS |",
        ]
    )
    tables = _tables([f"## Nomenclature\n\n{_first_page(1, 36)}", other])
    assert tables[1].text == other


def test_a_dash_in_a_numeric_column_is_still_a_data_row() -> None:
    continuation = "\n".join(
        ["| R-036 | Pièce type 36 | Inox 316L | - | 45.00 |", _SEP, _row(37), _row(38)]
    )
    tables = _tables([f"## Nomenclature\n\n{_first_page(1, 36)}", continuation])
    assert tables[1].text.splitlines()[0] == _HEADER
    assert "| R-036 | Pièce type 36 | Inox 316L | - | 45.00 |" in tables[1].text


def test_a_table_without_numbers_inherits_nothing() -> None:
    """No numeric column, no signature: guessing a header is worse than none."""
    first = "\n".join(
        [
            "| Propriété | Valeur |",
            "|-----------|--------|",
            "| Isolation | XLPE |",
            "| Gaine | PVC |",
            "| Couleur | Noir |",
        ]
    )
    continuation = "\n".join(["| Norme | IEC 60502 |", "|-------|-----------|", "| Classe | 2 |"])
    tables = _tables([f"## Caractéristiques\n\n{first}", continuation])
    assert tables[1].text == continuation


def test_merged_cells_are_repeated_on_every_row_they_cover() -> None:
    html = (
        "<table><tbody>"
        '<tr><td rowspan="2">Famille</td><td rowspan="2">Référence</td>'
        '<td colspan="2">Résistance (ohm/km)</td></tr>'
        "<tr><td>20 °C</td><td>90 °C</td></tr>"
        '<tr><td rowspan="2">Série GKN</td><td>GKN-095</td><td>0.193</td><td>0.247</td></tr>'
        "<tr><td>GKN-150</td><td>0.124</td><td>0.159</td></tr>"
        "</tbody></table>"
    )
    assert html_table_to_markdown(html).splitlines() == [
        "| Famille | Référence | Résistance (ohm/km) | Résistance (ohm/km) |",
        "| --- | --- | --- | --- |",
        "| Famille | Référence | 20 °C | 90 °C |",
        "| Série GKN | GKN-095 | 0.193 | 0.247 |",
        "| Série GKN | GKN-150 | 0.124 | 0.159 |",
    ]


def test_pipes_and_line_breaks_inside_a_cell_do_not_break_the_row() -> None:
    html = "<table><tr><th>a|b</th><th>c<br>d</th></tr><tr><td>1</td><td>&lt;2</td></tr></table>"
    assert html_table_to_markdown(html).splitlines() == [
        "| a\\|b | c d |",
        "| --- | --- |",
        "| 1 | <2 |",
    ]


def test_unreadable_html_is_kept_rather_than_dropped() -> None:
    assert html_table_to_markdown("<table></table>") == ""
    structured = {
        "pages": [{"page_idx": 0, "blocks": [{"type": "table", "content": "<table></table>"}]}]
    }
    assert pages_from_structured(structured)[0].text == "<table></table>"


def test_a_mineru_html_table_reaches_the_chunker_as_a_table() -> None:
    """Left as HTML it would be cut like prose, in the middle of a row."""
    html = (
        '<table><tr><td rowspan="2">Série</td><td>Réf</td><td>Qté</td></tr>'
        "<tr><td>A-1</td><td>10</td></tr></table>"
    )
    structured = {"pages": [{"page_idx": 0, "blocks": [{"type": "table", "content": html}]}]}
    page = pages_from_structured(structured)[0]
    (table,) = _tables([page.text])
    assert table.text.splitlines()[-1] == "| Série | A-1 | 10 |"


def test_header_never_exceeds_four_lines_even_without_numbers() -> None:
    """An all-text table is not returned whole as its own header."""
    lines = ["| Propriété | Valeur |", "|-----------|--------|"]
    lines += [f"| Propriété {i} | Valeur {i} |" for i in range(10)]
    assert len(_header_rows("\n".join(lines))) <= 4


def test_second_header_level_does_not_vote_on_what_a_data_row_is() -> None:
    """Short table, one numeric column out of four, a two-level header.

    If the second level counted among the data rows, the column would be 75 %
    numeric, below the bar: no signature, and the first data row would be
    swallowed into the header.
    """
    block = "\n".join(
        [
            "| Repère | Désignation | Matière | Quantité |",
            "|--------|-------------|---------|----------|",
            "| Repère | Désignation | Matière | pièces |",
            "| R-001 | Axe | Inox 316L | 5 |",
            "| R-002 | Bague | Laiton | 10 |",
            "| R-003 | Cale | POM-C | 15 |",
        ]
    )
    assert _header_rows(block) == block.splitlines()[:3]
