"""Spreadsheets: one page per sheet, one self-contained extract per row."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from openpyxl import Workbook

from atlas_rag.ingestion.chunker import DocumentMeta, chunk_document, embedding_text
from atlas_rag.ingestion.parser import parse_document
from atlas_rag.ingestion.spreadsheet import (
    column_letter,
    format_cell,
    read_delimited,
    read_workbook,
    render_rows,
)

if TYPE_CHECKING:
    from pathlib import Path


def _workbook(folder: Path) -> Path:
    """Two sheets: a title above the header, a merged category, a date, a float."""
    workbook = Workbook()
    stock = workbook.active
    stock.title = "Stock"
    stock.append(["Inventaire au 30 novembre"])
    stock.append([])
    stock.append(["Famille", "Référence", "Désignation", "Qté", "Prix unitaire", "Reçu le"])
    stock.append(["Condensateurs", "C-100", "Condensateur 100 nF", 1200, 0.1 + 0.2, None])
    stock.append([None, "C-220", "Condensateur 220 nF", 300, 0.45, datetime(2026, 11, 3)])
    stock.append(["Convertisseurs", "DC-12", "Convertisseur 12 V", 40, 18.0, None])
    stock.merge_cells("A4:A5")
    budget = workbook.create_sheet("Budget")
    budget.append(["Poste", "Montant"])
    budget.append(["Loyer", 4200])
    workbook.create_sheet("Vide")
    path = folder / "inventaire.xlsx"
    workbook.save(path)
    return path


def _meta(filename: str) -> DocumentMeta:
    return DocumentMeta(document_id="d", doc_slug="s", filename=filename)


def test_header_is_found_below_a_title(tmp_path: Path) -> None:
    stock = read_workbook(_workbook(tmp_path))[0]
    assert stock.header == [
        "Famille",
        "Référence",
        "Désignation",
        "Qté",
        "Prix unitaire",
        "Reçu le",
    ]
    assert stock.header_row == 3
    assert stock.preamble == ["Inventaire au 30 novembre"]
    assert [row.number for row in stock.rows] == [4, 5, 6]


def test_merged_cell_value_reaches_every_row_it_covers(tmp_path: Path) -> None:
    stock = read_workbook(_workbook(tmp_path))[0]
    assert stock.rows[1].values[0] == "Condensateurs"


def test_empty_sheet_is_skipped_but_positions_are_kept(tmp_path: Path) -> None:
    sheets = read_workbook(_workbook(tmp_path))
    assert [(s.name, s.index, s.sheet_count) for s in sheets] == [
        ("Stock", 1, 3),
        ("Budget", 2, 3),
    ]


def test_cells_read_the_way_a_person_reads_them() -> None:
    assert format_cell(0.1 + 0.2) == "0.3"
    assert format_cell(18.0) == "18"
    assert format_cell(datetime(2026, 11, 3)) == "2026-11-03"
    assert format_cell(datetime(2026, 11, 3, 14, 5)) == "2026-11-03 14:05"
    assert format_cell("  deux\nlignes ") == "deux lignes"
    assert format_cell(None) == ""
    assert format_cell(True) == "true"


def test_column_letters() -> None:
    assert [column_letter(i) for i in (0, 25, 26, 27)] == ["A", "Z", "AA", "AB"]


def test_a_row_extract_carries_sheet_row_and_columns(tmp_path: Path) -> None:
    stock = read_workbook(_workbook(tmp_path))[0]
    text = render_rows(stock, [stock.rows[1]])
    assert text.splitlines()[0] == 'Sheet "Stock", row 5'
    assert "Famille: Condensateurs" in text
    assert "Référence: C-220" in text
    assert "Qté: 300" in text
    assert "Reçu le: 2026-11-03" in text


def test_empty_cells_are_left_out_of_a_row(tmp_path: Path) -> None:
    stock = read_workbook(_workbook(tmp_path))[0]
    assert "Reçu le" not in render_rows(stock, [stock.rows[0]])


def test_one_chunk_per_row_plus_one_card_per_sheet(tmp_path: Path) -> None:
    parsed = parse_document(_workbook(tmp_path))
    assert [page.page_number for page in parsed.pages] == [1, 2]

    chunks = chunk_document(parsed, doc_meta=_meta("inventaire.xlsx"), ingestion_id="t")
    stock = [c for c in chunks if c.metadata.page_number == 1]
    assert len(stock) == 4  # the card + three rows
    card, *rows = stock
    assert card.metadata.row_start is None
    assert "Columns: Famille, Référence" in card.text
    assert "Data rows: 3" in card.text
    assert [(c.metadata.row_start, c.metadata.row_end) for c in rows] == [(4, 4), (5, 5), (6, 6)]
    assert {c.metadata.sheet_name for c in stock} == {"Stock"}
    assert {c.metadata.chunk_type for c in chunks} == {"table"}
    assert len({c.metadata.chunk_id for c in chunks}) == len(chunks)

    budget = [c for c in chunks if c.metadata.page_number == 2]
    assert "Poste: Loyer" in budget[1].text


def test_every_row_is_findable_by_its_file_name(tmp_path: Path) -> None:
    """The indexed text of a row names its document, not only its values."""
    parsed = parse_document(_workbook(tmp_path))
    chunks = chunk_document(parsed, doc_meta=_meta("inventaire.xlsx"), ingestion_id="t")
    for chunk in chunks:
        assert "inventaire.xlsx" in embedding_text(chunk)


def test_rows_can_be_grouped(tmp_path: Path) -> None:
    parsed = parse_document(_workbook(tmp_path))
    chunks = chunk_document(
        parsed,
        doc_meta=_meta("inventaire.xlsx"),
        ingestion_id="t",
        spreadsheet_rows_per_chunk=2,
    )
    stock = [c for c in chunks if c.metadata.page_number == 1 and c.metadata.row_start]
    assert [(c.metadata.row_start, c.metadata.row_end) for c in stock] == [(4, 5), (6, 6)]
    assert stock[0].text.splitlines()[0] == 'Sheet "Stock", rows 4 to 5'
    assert "Row 5\n" in stock[0].text


def test_truncation_is_announced_not_silent(tmp_path: Path) -> None:
    parsed = parse_document(_workbook(tmp_path), spreadsheet_max_rows=2)
    assert any("first 2 of 3 rows" in w for w in parsed.metadata.parser_warnings)
    assert "only the first 2 rows of 3" in parsed.pages[0].text
    chunks = chunk_document(parsed, doc_meta=_meta("inventaire.xlsx"), ingestion_id="t")
    assert max(c.metadata.row_end or 0 for c in chunks if c.metadata.page_number == 1) == 5


def test_semicolon_csv_in_windows_encoding(tmp_path: Path) -> None:
    path = tmp_path / "achats.csv"
    path.write_bytes("Référence;Qté;Libellé\nC-100;12;Condensateur, 100 nF\n".encode("cp1252"))
    (sheet,) = read_delimited(path)
    assert sheet.header == ["Référence", "Qté", "Libellé"]
    assert sheet.rows[0].values == ["C-100", "12", "Condensateur, 100 nF"]
    assert sheet.rows[0].number == 2


def test_sheet_without_a_header_names_columns_by_letter(tmp_path: Path) -> None:
    path = tmp_path / "mesures.csv"
    path.write_text("1,2,3\n4,5,6\n", encoding="utf-8")
    (sheet,) = read_delimited(path)
    assert sheet.header == ["Column A", "Column B", "Column C"]
    assert sheet.header_row is None
    assert len(sheet.rows) == 2


def test_duplicate_and_blank_column_names_stay_distinct(tmp_path: Path) -> None:
    path = tmp_path / "doublons.csv"
    path.write_text("Prix,Prix,,Note\n1,2,3,ok\n", encoding="utf-8")
    (sheet,) = read_delimited(path)
    assert sheet.header == ["Prix", "Prix (2)", "Column C", "Note"]


def test_workbook_can_be_parsed_as_one_table_page(tmp_path: Path) -> None:
    parsed = parse_document(_workbook(tmp_path), spreadsheet_by_rows=False)
    assert len(parsed.pages) == 1
    assert parsed.pages[0].sheet is None
