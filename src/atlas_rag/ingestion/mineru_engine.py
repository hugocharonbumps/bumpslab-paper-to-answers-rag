"""MinerU as an optional PDF engine, run as an external command.

MinerU is not a dependency of this package. The adapter shells out to its
``mineru-kit`` command, which has to be installed separately (its own virtual
environment is fine)::

    uv pip install -U "mineru>=4.0,<5"

Two reasons to keep it outside:

- Licence. MinerU is Apache-2.0 *with additional terms* (attribution in any
  online service built on it, and a revenue / audience ceiling). Importing it
  would make those terms a condition of installing this package; running it as
  a command the operator chose to install keeps the choice theirs.
- Weight. It brings its own model runtimes. Nobody who stays on the default
  engine should download them.

Written against MinerU 4.4.6. The format read here is the
``structured_content.json`` member of its ``--format zip`` output::

    {
        "pages": [
            {
                "page_idx": 0,  # 0-based
                "blocks": [
                    {
                        "type": "paragraph_title",
                        "level": 2,
                        "bbox": [x0, y0, x1, y1],  # fractions of the page
                        "content": "...",
                    },
                    {"type": "table", "content": "| a | b |\\n| --- |..."},
                    {"type": "page_number", "content": "Page 1/5"},
                ],
            }
        ],
        "metadata": {"document": {"page_count": 5}},
    }

A table is Markdown when it is a plain grid and an HTML ``<table>`` as soon as
one cell is merged; :func:`html_table_to_markdown` brings the second to the
first. Block types beyond those seen are handled by rule, not by list: a block whose
``content`` is text is kept, see :func:`_block_text`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    describe_pdf_source,
    detect_language,
    render_pdf_pages,
)
from atlas_rag.utils.logging import get_logger

logger = get_logger(__name__)

#: Environment variables read when the caller passes nothing.
ENV_EXECUTABLE = "ATLAS_MINERU_BIN"
ENV_TIER = "ATLAS_MINERU_TIER"

_DEFAULT_EXECUTABLE = "mineru-kit"
_STRUCTURED = "structured_content.json"
_ERROR_TAIL = 500
#: Seconds MinerU may take on one document. It is a separate program: stopping
#: the process that started it would leave it running.
_TIMEOUT_S = 3600

#: Page furniture: repeated on every page, never part of the content.
_FURNITURE = frozenset({"page_number", "header", "footer", "page_header", "page_footer"})
_PICTURE_WORDS = ("image", "figure", "picture", "chart")


def _find_executable(executable: str | None) -> str:
    wanted = executable or os.environ.get(ENV_EXECUTABLE) or _DEFAULT_EXECUTABLE
    found = shutil.which(wanted)
    if found is None:
        raise ParserError(
            f"MinerU engine selected but '{wanted}' was not found. Install it with "
            f'`uv pip install -U "mineru>=4.0,<5"` and put `mineru-kit` on the PATH, '
            f"or set {ENV_EXECUTABLE} to its full path."
        )
    return found


def _is_picture(block_type: str) -> bool:
    return any(word in block_type for word in _PICTURE_WORDS)


class _TableReader(HTMLParser):
    """Collect ``(text, rowspan, colspan)`` for every cell of an HTML table."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._spans = (1, 1)

    @staticmethod
    def _span(attrs: list[tuple[str, str | None]], name: str) -> int:
        value = dict(attrs).get(name) or "1"
        return max(1, int(value)) if value.isdigit() else 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._cell = []
            self._spans = (self._span(attrs, "rowspan"), self._span(attrs, "colspan"))
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None:
            text = " ".join("".join(self._cell).split())
            self.rows[-1].append((text, *self._spans))
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_markdown(html: str) -> str:
    """Convert an HTML table to a Markdown pipe table, merged cells repeated.

    MinerU writes a table as Markdown when it is a plain grid and as HTML as
    soon as a cell is merged. Left as HTML it is not a table for the chunker,
    which recognises pipe rows: it would be cut like prose, in the middle of
    a row.

    A merged cell's value is written in every cell it covers, as Docling's
    Markdown does, so each row can be read alone.

    Returns ``""`` when no cell could be read.
    """
    reader = _TableReader()
    reader.feed(html)
    reader.close()

    grid: list[list[str | None]] = []
    for row_index, row in enumerate(reader.rows):
        while len(grid) <= row_index:
            grid.append([])
        column = 0
        for text, rowspan, colspan in row:
            while column < len(grid[row_index]) and grid[row_index][column] is not None:
                column += 1
            for target in range(row_index, row_index + rowspan):
                while len(grid) <= target:
                    grid.append([])
                line = grid[target]
                line.extend([None] * (column + colspan - len(line)))
                for offset in range(colspan):
                    line[column + offset] = text
            column += colspan

    rows = [line for line in grid if any(cell for cell in line)]
    if not rows:
        return ""
    width = max(len(line) for line in rows)

    def render(line: list[str | None]) -> str:
        """One Markdown table row, padded to the table width."""
        cells = [(cell or "").replace("|", "\\|") for cell in line]
        cells += [""] * (width - len(cells))
        return "| " + " | ".join(cells) + " |"

    separator = "| " + " | ".join(["---"] * width) + " |"
    return "\n".join([render(rows[0]), separator, *(render(line) for line in rows[1:])])


def _block_text(block: dict[str, Any]) -> str:
    """The Markdown of one block; ``""`` for furniture and for non-text content."""
    block_type = str(block.get("type") or "")
    if block_type in _FURNITURE:
        return ""
    content = block.get("content")
    if not isinstance(content, str) or not content.strip():
        return ""
    if block_type == "table" and "<table" in content.lower():
        # Fall back to the raw content rather than drop a table we could not read.
        return html_table_to_markdown(content) or content.strip()
    if block_type.endswith("title"):
        level = block.get("level")
        depth = level if isinstance(level, int) and 1 <= level <= 6 else 2
        return f"{'#' * depth} {content.strip()}"
    return content.strip()


def _bbox_area(block: dict[str, Any]) -> float:
    """Share of the page a block covers. Its bbox is already in page fractions."""
    bbox = block.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return 0.0
    try:
        x0, y0, x1, y1 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, abs(x1 - x0) * abs(y1 - y0)))


def pages_from_structured(structured: dict[str, Any]) -> list[ParsedPage]:
    """Turn MinerU's ``structured_content.json`` into one :class:`ParsedPage` per page.

    Every page of the document gets an entry, including one MinerU returned no
    block for, so that a page without text is not mistaken for a page that
    was never read.
    """
    by_number: dict[int, list[dict[str, Any]]] = {}
    for page in structured.get("pages") or []:
        index = page.get("page_idx")
        if isinstance(index, int) and index >= 0:
            by_number[index + 1] = [b for b in (page.get("blocks") or []) if isinstance(b, dict)]

    declared = ((structured.get("metadata") or {}).get("document") or {}).get("page_count")
    last = max([*by_number, declared if isinstance(declared, int) else 0], default=0)

    pages: list[ParsedPage] = []
    for number in range(1, last + 1):
        blocks = by_number.get(number, [])
        texts = [text for text in (_block_text(b) for b in blocks) if text]
        pictures = [_bbox_area(b) for b in blocks if _is_picture(str(b.get("type") or ""))]
        pages.append(
            ParsedPage(
                page_number=number,
                text="\n\n".join(texts),
                has_tables=any(b.get("type") == "table" for b in blocks),
                has_images=bool(pictures),
                image_count=len(pictures),
                largest_image_area_ratio=round(max(pictures, default=0.0), 4),
                total_image_area_ratio=round(min(1.0, sum(pictures)), 4),
            )
        )
    return pages


def _run_mineru(path: Path, executable: str, tier: str | None) -> dict[str, Any]:
    """Run ``mineru-kit parse`` on ``path`` and return its structured content."""
    with tempfile.TemporaryDirectory(prefix="atlas-mineru-") as workdir:
        archive = Path(workdir) / "out.zip"
        argv = [executable, "parse", str(path), "-o", str(archive), "-f", "zip"]
        if tier:
            argv += ["--tier", tier]
        try:
            done = subprocess.run(
                argv, capture_output=True, text=True, check=False, timeout=_TIMEOUT_S
            )
        except subprocess.TimeoutExpired as exc:
            raise ParserError(
                f"MinerU stopped after {_TIMEOUT_S} s without a result on {path.name}"
            ) from exc
        if done.returncode != 0 or not archive.exists():
            detail = (done.stderr or done.stdout or "").strip()[-_ERROR_TAIL:]
            raise ParserError(
                f"MinerU failed on {path.name} (exit {done.returncode})"
                + (f": {detail}" if detail else "")
            )
        try:
            # Read the one member we need; nothing is extracted to disk.
            with zipfile.ZipFile(archive) as bundle:
                member = next((n for n in bundle.namelist() if Path(n).name == _STRUCTURED), None)
                if member is None:
                    raise ParserError(f"MinerU output for {path.name} has no {_STRUCTURED}")
                loaded = json.loads(bundle.read(member))
        except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
            raise ParserError(f"MinerU output for {path.name} is unreadable: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ParserError(f"MinerU output for {path.name} is not an object")
    return loaded


def parse_pdf_mineru(
    path: Path,
    image_out_dir: Path | None = None,
    *,
    executable: str | None = None,
    tier: str | None = None,
) -> ParsedDocument:
    """Parse a PDF with MinerU and return the same model as the Docling path.

    Page images are rendered here, from the source PDF, at the scale the
    Docling path uses: MinerU returns crops of tables and figures, not pages.

    Args:
        path: The PDF.
        image_out_dir: Where ``page_NNN.png`` files go; no image when ``None``.
        executable: ``mineru-kit`` path. Defaults to ``$ATLAS_MINERU_BIN``,
            then to ``mineru-kit`` on the PATH.
        tier: MinerU quality tier (``flash``, ``basic``, ``standard``,
            ``advanced``). Defaults to ``$ATLAS_MINERU_TIER``, then to MinerU's
            own choice for the machine.

    Raises:
        ParserError: MinerU not installed, failed, or returned unreadable output.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")
    binary = _find_executable(executable)
    tier = tier or os.environ.get(ENV_TIER) or None

    log = logger.bind(file=path.name)
    log.info("mineru_parse_start", tier=tier)
    started = time.perf_counter()
    structured = _run_mineru(path, binary, tier)
    duration = time.perf_counter() - started

    pages = pages_from_structured(structured)
    warnings: list[str] = []
    if not pages:
        warnings.append("mineru_returned_no_page")
    if image_out_dir is not None:
        try:
            images = render_pdf_pages(path, image_out_dir)
        except Exception as exc:
            warnings.append(f"page_render_failed: {exc}")
            images = {}
        for page in pages:
            page.image_path = images.get(page.page_number)
    letterhead = describe_pdf_source(path, pages)

    markdown = "\n\n".join(page.text for page in pages if page.text)
    producer = ((structured.get("metadata") or {}).get("producer") or {}).get("version")
    used_tier = ((structured.get("extensions") or {}).get("mineru") or {}).get("tier")
    log.info(
        "mineru_parse_done",
        pages=len(pages),
        duration_s=round(duration, 3),
        mineru_version=producer,
        tier=used_tier,
    )
    return ParsedDocument(
        source_path=path,
        markdown=markdown,
        pages=pages,
        metadata=ParsedMetadata(
            title=path.stem,
            language_detected=detect_language(markdown),
            letterhead=letterhead,
            total_pages=len(pages),
            parsing_duration_s=round(duration, 3),
            parser_warnings=warnings,
            table_count=sum(
                1
                for page in structured.get("pages") or []
                for block in page.get("blocks") or []
                if isinstance(block, dict) and block.get("type") == "table"
            ),
            image_count=sum(page.image_count for page in pages),
        ),
    )
