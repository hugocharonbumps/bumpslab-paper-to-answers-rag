"""DOCX, XLSX and PPTX: the dispatch, and what Docling returns.

The files are real ones, built with ``python-docx``, ``openpyxl`` and
``python-pptx``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    parse_document,
    parse_office_document,
)

_STUB = ParsedDocument(
    source_path=Path("/tmp/x"),
    markdown="",
    pages=[ParsedPage(page_number=1, text="")],
    metadata=ParsedMetadata(total_pages=1),
)


def _xlsx_with_merged_cell(folder: Path) -> Path:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.append(["Ensemble", "Repère", "Désignation", "Matière"])
    ws.append(["ENS-100", "10", "Flasque avant", "AlMg4,5"])
    ws.append([None, "20", "Axe principal", "42CrMo4"])
    ws.append([None, "30", "Bague bronze", "CuSn12"])
    ws.merge_cells(start_row=2, start_column=1, end_row=4, end_column=1)
    path = folder / "parts_list.xlsx"
    wb.save(path)
    return path


def test_merged_cell_is_repeated_on_every_row(tmp_path: Path) -> None:
    """Without it, a row would be read without the assembly it belongs to."""
    parsed = parse_office_document(_xlsx_with_merged_cell(tmp_path))

    assert parsed.markdown.count("ENS-100") == 3, (
        f"the anchor value must be on the 3 merged rows:\n{parsed.markdown}"
    )
    assert "Axe principal" in parsed.markdown
    assert parsed.metadata.table_count >= 1


def test_docx_text_is_read(tmp_path: Path) -> None:
    from docx import Document

    doc = Document()
    doc.add_heading("Devis Q-2026-004", level=1)
    doc.add_paragraph("Tolérance générale ISO 2768-mK, matière 42CrMo4.")
    path = tmp_path / "quote.docx"
    doc.save(path)

    parsed = parse_office_document(path)

    assert "Q-2026-004" in parsed.markdown
    assert "2768" in parsed.markdown
    assert parsed.metadata.total_pages == 1
    assert len(parsed.pages) == 1


def test_pptx_text_is_read(tmp_path: Path) -> None:
    from pptx import Presentation

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[5])
    slide.shapes.title.text = "Gamme de fabrication"
    path = tmp_path / "routing.pptx"
    deck.save(path)

    parsed = parse_office_document(path)

    assert "Gamme de fabrication" in parsed.markdown


# ``.xlsx`` is not here: a workbook is read sheet by sheet by
# ``parse_spreadsheet`` (tests/unit/test_spreadsheet.py), not by Docling.
@pytest.mark.parametrize("suffix", [".docx", ".pptx"])
def test_parse_document_routes_office_formats(
    tmp_path: Path, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []
    monkeypatch.setattr(
        "atlas_rag.ingestion.parser.parse_office_document",
        lambda p: calls.append(p) or _STUB,
    )
    path = tmp_path / f"x{suffix}"
    path.write_bytes(b"anything, the parser is replaced")

    parse_document(path)

    assert calls == [path]


def test_unknown_extension_is_refused(tmp_path: Path) -> None:
    """``.msg`` (Outlook) is not supported, unlike ``.eml``."""
    path = tmp_path / "letter.msg"
    path.write_bytes(b"\xd0\xcf\x11\xe0")

    with pytest.raises(ParserError, match="unsupported document type"):
        parse_document(path)


def test_missing_office_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ParserError, match="File not found"):
        parse_office_document(tmp_path / "never-written.docx")
