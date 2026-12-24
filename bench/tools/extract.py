"""Text extraction used by the question checker and by the corpus search.

One function per container, each returning plain text for one location:
a PDF page, a spreadsheet row, a slide, or a whole HTML file.
"""

from __future__ import annotations

import csv
import functools
import re
from html.parser import HTMLParser
from pathlib import Path

_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    """Collapse whitespace; drop the line-break hyphen markers PDF extraction leaves.

    pdfium emits U+FFFE (and some files U+00AD or U+0002) where a word was
    hyphenated at a line end; they are removed so "Verbes\ufffeserung" reads
    "Verbesserung". Typographic apostrophes are folded to the ASCII one.
    """
    for ch in ("\ufffe", "\u00ad", "\u0002"):
        text = text.replace(ch, "")
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return _WS.sub(" ", text).strip()


@functools.lru_cache(maxsize=8)
def _pdf(path: str):
    import pypdfium2 as pdfium

    return pdfium.PdfDocument(path)


def pdf_page_count(path: Path) -> int:
    return len(_pdf(str(path)))


def pdf_page_text(path: Path, page: int) -> str:
    return _pdf(str(path))[page - 1].get_textpage().get_text_range()


@functools.lru_cache(maxsize=8)
def _xlsx(path: str):
    import openpyxl

    return openpyxl.load_workbook(path, read_only=True, data_only=True)


def xlsx_sheet_rows(path: Path, sheet: int) -> list[list[str]]:
    ws = _xlsx(str(path)).worksheets[sheet - 1]
    return [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]


@functools.lru_cache(maxsize=64)
def _rows(path: str, sheet: int) -> tuple[tuple[str, ...], ...]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        delimiter = ";" if text.count(";") > text.count(",") else ","
        return tuple(tuple(r) for r in csv.reader(text.splitlines(), delimiter=delimiter))
    return tuple(tuple(r) for r in xlsx_sheet_rows(p, sheet))


def sheet_rows(path: Path, sheet: int = 1) -> tuple[tuple[str, ...], ...]:
    return _rows(str(path), sheet)


def sheet_row_text(path: Path, sheet: int, row: int) -> str:
    """Row as Excel shows it: 1-based, header row included."""
    return " | ".join(c for c in sheet_rows(path, sheet)[row - 1] if c != "")


def _shape_texts(shapes) -> list[str]:
    out: list[str] = []
    for sh in shapes:
        if sh.shape_type == 6:  # group
            out.extend(_shape_texts(sh.shapes))
        if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
            out.append(sh.text_frame.text)
        if getattr(sh, "has_table", False) and sh.has_table:
            for r in sh.table.rows:
                out.append(" | ".join(c.text for c in r.cells))
    return out


@functools.lru_cache(maxsize=8)
def _pptx(path: str):
    from pptx import Presentation

    return Presentation(path)


def pptx_slide_count(path: Path) -> int:
    return len(_pptx(str(path)).slides)


def pptx_slide_text(path: Path, slide: int) -> str:
    s = _pptx(str(path)).slides[slide - 1]
    texts = _shape_texts(s.shapes)
    if s.has_notes_slide:
        texts.append(s.notes_slide.notes_text_frame.text)
    return "\n".join(texts)


class _Text(HTMLParser):
    SKIP = frozenset({"script", "style", "noscript", "template", "svg", "head"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.depth = 0

    def handle_starttag(self, tag, attrs):  # noqa: ARG002 (HTMLParser signature)
        if tag in self.SKIP:
            self.depth += 1
        elif tag in {"p", "br", "div", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "section"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1

    def handle_data(self, data):
        if not self.depth:
            self.parts.append(data)


def html_text(path: Path) -> str:
    parser = _Text()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    return "".join(parser.parts)


def locations(path: Path):
    """Yield (page, row, text) for every searchable location of a file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        for p in range(1, pdf_page_count(path) + 1):
            yield p, None, pdf_page_text(path, p)
    elif ext == ".pptx":
        for s in range(1, pptx_slide_count(path) + 1):
            yield s, None, pptx_slide_text(path, s)
    elif ext == ".xlsx":
        for sheet in range(1, len(_xlsx(str(path)).worksheets) + 1):
            for i, row in enumerate(sheet_rows(path, sheet), 1):
                yield sheet, i, " | ".join(c for c in row if c != "")
    elif ext == ".csv":
        for i, row in enumerate(sheet_rows(path, 1), 1):
            yield 1, i, " | ".join(c for c in row if c != "")
    elif ext in {".html", ".htm"}:
        yield 1, None, html_text(path)
