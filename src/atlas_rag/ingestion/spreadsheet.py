"""Read a workbook sheet by sheet, and render rows that stand on their own.

A spreadsheet is a document like any other here: it is indexed and retrieved,
never computed over. It is indexed in a shape that lets a single row be found
and read on its own:

- one page per sheet, numbered by the sheet's position in the workbook, so
  ``[file.xlsx, page 2]`` is the second tab;
- every data row is rendered as ``column: value`` pairs under its sheet name and
  row number, so the extract is self-contained — the header travels with it;
- one "sheet card" per sheet (name, columns, row count, first rows) answers
  "which workbook holds X" without having to hit a particular row.

There is no sum, no ranking and no "all rows where": retrieval returns a
handful of rows, and a total computed from a handful of rows is wrong.
Formulas are read as their last computed value (``data_only``); a workbook that
was never opened in a spreadsheet application has no cached values and its
formula cells read as empty.

Pure module: it reads a file and returns data. Chunking lives in
:mod:`atlas_rag.ingestion.chunker`.
"""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from datetime import date, datetime, time
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from atlas_rag.utils.text import decode_text

if TYPE_CHECKING:
    from pathlib import Path

#: Above this many data rows a sheet is truncated, and says so on its card and
#: in the parser warnings.
DEFAULT_MAX_ROWS = 20_000

#: How many leading rows are inspected to find the header row.
_HEADER_SCAN_ROWS = 30
#: Whole numbers in this range are accepted as column names (a year).
_FIRST_YEAR, _LAST_YEAR = 1900, 2100

#: How many rows the sheet card shows as a sample.
_CARD_SAMPLE_ROWS = 3

_DELIMITERS = (";", ",", "\t", "|")


class SpreadsheetError(RuntimeError):
    """The file could not be read as a spreadsheet."""


class SheetRow(BaseModel):
    """One data row, with the row number the user sees in their spreadsheet."""

    number: int = Field(..., ge=1)
    values: list[str]


class SheetData(BaseModel):
    """One sheet, reduced to what indexing needs."""

    name: str
    #: 1-based position in the workbook — the "page" this sheet is cited as.
    index: int = Field(..., ge=1)
    sheet_count: int = Field(..., ge=1)
    #: Column names, one per column, never empty and never duplicated.
    header: list[str]
    #: The row the header was read from; ``None`` when no row looked like one
    #: and the columns were named by position.
    header_row: int | None = None
    #: Non-empty rows found above the header (a title, a date, a unit note).
    preamble: list[str] = Field(default_factory=list)
    rows: list[SheetRow] = Field(default_factory=list)
    #: Data rows in the file, before any truncation.
    total_rows: int = 0
    truncated: bool = False


# --- Cell values ---


def format_cell(value: Any) -> str:
    """Render one cell the way a person reads it, as a single-line string."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        if value.time() == time(0, 0):
            return value.date().isoformat()
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.strftime("%H:%M")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        if value.is_integer():
            return str(int(value))
        # 15 significant digits is what a float holds exactly: an amount keeps
        # its cents and binary noise is hidden (0.1 + 0.2 reads 0.3, not
        # 0.30000000000000004). Written in full, never as 1.2e+10.
        return format(Decimal(format(value, ".15g")), "f")
    return " ".join(str(value).split())


def column_letter(index: int) -> str:
    """The name a spreadsheet gives a column: 0 is A, 25 is Z, 26 is AA."""
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def _name_columns(cells: list[str], width: int) -> list[str]:
    """Column names that are never empty and never collide."""
    names: list[str] = []
    seen: dict[str, int] = {}
    for position in range(width):
        name = cells[position] if position < len(cells) else ""
        if not name:
            name = f"Column {column_letter(position)}"
        count = seen.get(name, 0) + 1
        seen[name] = count
        names.append(name if count == 1 else f"{name} ({count})")
    return names


def _is_text(value: Any) -> bool:
    """A non-empty string that is not a number written as text.

    A CSV has no types: every cell is a string, and a first row of ``1,2,3``
    would otherwise pass for column names.
    """
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        float(value.strip().replace(",", ".").replace("'", "").replace(" ", ""))
    except ValueError:
        return True
    return False


def _is_year(value: Any) -> bool:
    """A whole number a column can be named after: ``2024``, as a number or as text."""
    if isinstance(value, bool):
        return False
    if isinstance(value, str):
        value = int(value) if value.strip().isdigit() else None
    if isinstance(value, float):
        value = int(value) if value.is_integer() else None
    return isinstance(value, int) and _FIRST_YEAR <= value <= _LAST_YEAR


def _names_columns(filled: list[Any]) -> bool:
    """Whether the filled cells of a row read as column names.

    Text, and years: a table of figures per year is headed ``Item, 2023,
    2024``. The years must differ, since two columns do not share a name, and
    one cell at least must be text, or a row of figures would pass. One value
    repeated on every cell is a title merged across the table, not its header.
    """
    if len(filled) > 1 and len({str(v) for v in filled}) == 1:
        return False
    years = [v for v in filled if _is_year(v)]
    texts = [v for v in filled if _is_text(v)]
    if not texts or len(texts) + len(years) != len(filled):
        return False
    return len({int(float(str(y))) for y in years}) == len(years)


def _find_header(raw_rows: list[tuple[int, list[Any]]]) -> int | None:
    """Position, in ``raw_rows``, of the row that names the columns.

    A header row is mostly filled and holds column names. "Mostly filled" is
    measured against the widest of the first rows, and is never one cell when
    the table has several columns: a title sitting alone in A1 is not the
    header of the two columns below it.
    """
    scanned = raw_rows[:_HEADER_SCAN_ROWS]
    if not scanned:
        return None
    widest = max(sum(1 for v in values if v not in (None, "")) for _, values in scanned)
    needed = max(min(2, widest), math.ceil(widest / 2))
    for position, (_, values) in enumerate(scanned):
        filled = [v for v in values if v not in (None, "")]
        if len(filled) >= needed and _names_columns(filled):
            return position
    return None


def _build_sheet(
    *,
    name: str,
    index: int,
    sheet_count: int,
    raw_rows: list[tuple[int, list[Any]]],
    max_rows: int,
) -> SheetData | None:
    """Turn raw ``(row number, cells)`` pairs into a :class:`SheetData`.

    Returns ``None`` for a sheet with no content at all.
    """
    raw_rows = [(n, values) for n, values in raw_rows if any(v not in (None, "") for v in values)]
    if not raw_rows:
        return None
    width = max(len(values) for _, values in raw_rows)

    header_position = _find_header(raw_rows)
    if header_position is None:
        header = _name_columns([], width)
        header_row = None
        preamble: list[str] = []
        data = raw_rows
    else:
        number, values = raw_rows[header_position]
        header = _name_columns([format_cell(v) for v in values], width)
        header_row = number
        # A cell merged across the row is read once per column: say it once.
        preamble = [
            " ".join(dict.fromkeys(c for c in (format_cell(v) for v in values) if c))
            for _, values in raw_rows[:header_position]
        ]
        data = raw_rows[header_position + 1 :]

    rows = [
        SheetRow(
            number=number,
            values=[format_cell(v) for v in values] + [""] * (width - len(values)),
        )
        for number, values in data[:max_rows]
    ]
    return SheetData(
        name=name,
        index=index,
        sheet_count=sheet_count,
        header=header,
        header_row=header_row,
        preamble=[line for line in preamble if line],
        rows=rows,
        total_rows=len(data),
        truncated=len(data) > max_rows,
    )


# --- Readers ---


def read_workbook(path: Path, *, max_rows: int = DEFAULT_MAX_ROWS) -> list[SheetData]:
    """Read every non-empty sheet of an ``.xlsx`` / ``.xlsm`` workbook.

    Merged cells carry their anchor value on every cell they cover: a category
    written once and merged over ten rows must still be found on the tenth.
    """
    try:
        from openpyxl import load_workbook

        # Not `read_only`: that mode does not expose merged ranges.
        workbook = load_workbook(path, data_only=True)
    except Exception as exc:
        raise SpreadsheetError(f"cannot open workbook {path.name}: {exc}") from exc

    sheets: list[SheetData] = []
    worksheets = workbook.worksheets
    for position, worksheet in enumerate(worksheets, start=1):
        grid: list[list[Any]] = [list(row) for row in worksheet.iter_rows(values_only=True)]
        for merged in worksheet.merged_cells.ranges:
            if merged.min_row > len(grid):
                continue
            anchor = grid[merged.min_row - 1][merged.min_col - 1]
            for row in range(merged.min_row, min(merged.max_row, len(grid)) + 1):
                for col in range(merged.min_col, merged.max_col + 1):
                    if col <= len(grid[row - 1]):
                        grid[row - 1][col - 1] = anchor
        sheet = _build_sheet(
            name=worksheet.title,
            index=position,
            sheet_count=len(worksheets),
            raw_rows=[(number, values) for number, values in enumerate(grid, start=1)],
            max_rows=max_rows,
        )
        if sheet is not None:
            sheets.append(sheet)
    workbook.close()
    return sheets


def _sniff_delimiter(text: str) -> str:
    """The delimiter that gives the same column count on most of the first lines.

    Not ``csv.Sniffer``, which is fooled by a comma inside a value: a constant
    width is the property a table actually has. Most lines, not all: a title
    above the table or a total below it has its own width.
    """
    sample = [line for line in text.splitlines() if line.strip()][:20]
    best, best_score = ",", (0, 1)
    for delimiter in _DELIMITERS:
        widths = Counter(len(row) for row in csv.reader(sample, delimiter=delimiter))
        width, lines = widths.most_common(1)[0]
        if width > 1 and lines * 2 > len(sample) and (lines, width) > best_score:
            best, best_score = delimiter, (lines, width)
    return best


def read_delimited(path: Path, *, max_rows: int = DEFAULT_MAX_ROWS) -> list[SheetData]:
    """Read a ``.csv`` / ``.tsv`` file as a one-sheet workbook."""
    try:
        text = decode_text(path.read_bytes())
    except OSError as exc:
        raise SpreadsheetError(f"cannot read {path.name}: {exc}") from exc
    delimiter = "\t" if path.suffix.lower() == ".tsv" else _sniff_delimiter(text)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    raw_rows: list[tuple[int, list[Any]]] = [
        (number, list(values)) for number, values in enumerate(reader, start=1)
    ]
    sheet = _build_sheet(
        name=path.stem, index=1, sheet_count=1, raw_rows=raw_rows, max_rows=max_rows
    )
    return [sheet] if sheet is not None else []


# --- Rendering ---


def render_row(sheet: SheetData, row: SheetRow) -> str:
    """One row as ``column: value`` lines. Empty cells are left out."""
    return "\n".join(
        f"{name}: {value}" for name, value in zip(sheet.header, row.values, strict=False) if value
    )


def render_rows(sheet: SheetData, rows: list[SheetRow]) -> str:
    """The indexed text of one extract: where it is, then what it says.

    The sheet name and row numbers are in the text, not only in the citation
    label: a host may rewrite the label, but it reads the text and can repeat
    the location from it.
    """
    if len(rows) == 1:
        location = f'Sheet "{sheet.name}", row {rows[0].number}'
        return f"{location}\n{render_row(sheet, rows[0])}"
    location = f'Sheet "{sheet.name}", rows {rows[0].number} to {rows[-1].number}'
    blocks = [f"Row {row.number}\n{render_row(sheet, row)}" for row in rows]
    return location + "\n\n" + "\n\n".join(blocks)


def render_card(sheet: SheetData) -> str:
    """The card of a sheet: its name, its columns, its size, its first rows."""
    lines = [f'Sheet "{sheet.name}" (sheet {sheet.index} of {sheet.sheet_count})']
    lines.extend(sheet.preamble)
    lines.append("Columns: " + ", ".join(sheet.header))
    if sheet.rows:
        lines.append(
            f"Data rows: {sheet.total_rows} "
            f"(rows {sheet.rows[0].number} to {sheet.rows[-1].number} indexed)"
        )
    else:
        lines.append("Data rows: 0")
    if sheet.truncated:
        lines.append(
            f"Warning: only the first {len(sheet.rows)} rows of {sheet.total_rows} are indexed."
        )
    for row in sheet.rows[:_CARD_SAMPLE_ROWS]:
        lines.append("")
        lines.append(f"Row {row.number}")
        lines.append(render_row(sheet, row))
    return "\n".join(lines)
