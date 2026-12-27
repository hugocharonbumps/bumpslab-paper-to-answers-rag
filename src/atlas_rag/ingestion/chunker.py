"""Layout-aware chunker.

Turns a parsed document into chunks ready for embedding. A page that is mostly
a picture or a drawing becomes one ``image_page`` chunk, so the multimodal
embedder receives text and image together. Other pages are cut into ``table``
chunks (one per Markdown table, split between rows when too large) and
size-bounded ``text`` chunks cut at headings.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from atlas_rag.ingestion.parser import detect_language
from atlas_rag.ingestion.spreadsheet import render_rows
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from atlas_rag.ingestion.parser import ParsedDocument, ParsedPage

logger = get_logger(__name__)

ChunkType = Literal["text", "table", "image_page", "mixed"]

#: Chunk types whose indexed text does not fully represent them: part of their
#: information is in the pixels of the page. Everything that handles visual
#: content (multimodal embedding, vision reading, page image storage) keys on
#: this set.
VISUAL_CHUNK_TYPES: frozenset[str] = frozenset({"image_page", "mixed"})


CHUNK_SIZE_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100
#: A page with a significant visual becomes a single ``image_page`` chunk only
#: if its text is shorter than this. A text-heavy page that also carries a
#: picture is still chunked finely, and gets one extra ``mixed`` chunk.
IMAGE_PAGE_TEXT_THRESHOLD_CHARS = 500

#: A page is a drawing when it holds at least ``DRAWING_MIN_STROKES`` vector
#: paths and they make up at least ``DRAWING_MIN_STROKE_SHARE`` of its objects.
#: The share is what discriminates: a drawing is almost only strokes, while a
#: dense bordered table has many strokes and as much text. The minimum count is
#: a noise floor for pages with very few objects.
DRAWING_MIN_STROKES = 300
DRAWING_MIN_STROKE_SHARE = 0.85


def is_drawing_page(page: ParsedPage) -> bool:
    """True if the page is a vector drawing, to be looked at rather than read.

    A CAD drawing holds no embedded image, so ``has_images`` is ``False`` on
    it, and its text layer is a flattened stream where the values of the title
    block and parts list lose their labels. A page whose stroke count is
    unknown (``0``) is never reported as a drawing.
    """
    if page.vector_path_count < DRAWING_MIN_STROKES or page.page_object_count <= 0:
        return False
    return page.vector_path_count / page.page_object_count >= DRAWING_MIN_STROKE_SHARE


#: Pages whose pictures cover at least this fraction of the page carry visual
#: content the text does not capture: a product photo, a schema, a wiring
#: diagram. The value is low enough to catch a small product photo and high
#: enough to ignore logos and footer marks. Pictograms with labels need no
#: gate of their own: their values are in the page text.
MIXED_PAGE_MIN_TOTAL_IMAGE_AREA_RATIO = 0.05
#: Minimum number of consecutive ``|``-prefixed lines that make a Markdown
#: table block: a header line and its separator.
TABLE_BLOCK_MIN_LINES = 2


class DocumentMeta(BaseModel):
    """Identity of a document, stamped on each of its chunks."""

    document_id: str
    doc_slug: str
    #: The name the document is known by. When absent, the name of the parsed
    #: file is used. A caller that parses a temporary copy must set it: the
    #: name is part of the indexed text and of every citation.
    filename: str | None = None
    file_path: str | None = None
    #: When set, wins over the language detected at parse time.
    language: str | None = None


class ChunkMetadata(BaseModel):
    """Metadata stored with a chunk in the vector database payload."""

    chunk_id: str
    document_id: str
    document_filename: str
    doc_slug: str | None = None
    file_path: str | None = None
    page_number: int = Field(..., ge=1)
    #: The area of the page image to crop before a vision reading, as
    #: ``(left, top, right, bottom)`` fractions of the page with the origin at
    #: the top left. ``None`` when the page has no ruled table: the whole page
    #: is then read.
    table_zone: tuple[float, float, float, float] | None = None
    #: The page is a vector drawing (:func:`is_drawing_page`). Such a page can
    #: hold a lot of text and still need a vision reading.
    is_drawing: bool = False
    #: The first heading of the document, when it names the document
    #: (:func:`find_document_title`). It comes from the content, so it is
    #: available when the file name says nothing about the subject. It cannot
    #: be read from :attr:`section_path`, where a later heading of the same
    #: level replaces it.
    document_title: str | None = None
    #: The lines repeated on every page of the document, kept as found and
    #: never interpreted. See :mod:`atlas_rag.ingestion.letterhead`.
    letterhead: list[str] = Field(default_factory=list)
    #: The headings in force where the chunk starts, from the most general to
    #: the most specific, e.g. ``["Specifications", "Dimensions"]``. A heading
    #: stays in force across pages until a heading of the same or a higher
    #: level. Empty when no heading precedes the chunk.
    section_path: list[str] = Field(default_factory=list)
    chunk_type: ChunkType
    language: str | None = None
    #: The vision model's reading of a visual chunk, as a paragraph. ``None``
    #: until a vision stage sets it. Part of the indexed text
    #: (:func:`embedding_text`), never of the served text (:func:`served_text`).
    vision_description: str | None = None
    token_count: int
    #: The page image on the local disk. Valid only during the ingestion run
    #: that produced it; use :attr:`image_key` to find the image afterwards.
    image_path: str | None = None
    #: The key of the page image in durable storage, or ``None`` if the image
    #: was not kept.
    image_key: str | None = None
    #: Spreadsheet extracts only: the sheet, and the first and last row the
    #: extract covers, numbered as the user sees them. ``row_start`` is ``None``
    #: on the sheet card, which describes the sheet rather than a row.
    sheet_name: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    created_at: datetime
    updated_at: datetime
    ingestion_id: str


class Chunk(BaseModel):
    """A chunk ready for embedding."""

    text: str
    metadata: ChunkMetadata


# --- Indexed text ---
#
# ``Chunk.text`` is what is served to the reader. The text that is embedded,
# keyword-indexed and reranked is derived from it by :func:`embedding_text`,
# which adds the lines that identify the document where the chunk says too
# little by itself.

_IMAGE_PLACEHOLDER_RE = re.compile(r"<!--\s*image\s*-->")


def build_visual_header(meta: ChunkMetadata) -> str:
    """The lines that tell which document an extract belongs to.

    An extract that says little by itself (a drawing, a table, a short
    fragment) is embedded and reranked with these lines in front of its text:
    the title of the document, its file name and the letterhead lines found on
    its pages.
    """
    lines: list[str] = []
    if meta.document_title:
        lines.append(meta.document_title)
    if meta.document_filename:
        lines.append(f"File: {meta.document_filename}")
    lines.extend(f"Letterhead: {line}" for line in meta.letterhead)
    return "\n".join(lines)


#: A ``text`` chunk shorter than this is indexed with the document header: a
#: fragment such as a totals line names neither its document nor its subject.
_SHORT_FRAGMENT_CHARS = 200


def has_header(chunk_type: str, text: str) -> bool:
    """True if a chunk of this type and text is indexed with its document header.

    Visual chunks and tables always are: a table is long by its number of rows
    and still does not name what it describes. Text chunks are only when
    shorter than :data:`_SHORT_FRAGMENT_CHARS`.
    """
    if chunk_type in VISUAL_CHUNK_TYPES:
        return True
    if chunk_type == "table":
        return True
    return len(text or "") < _SHORT_FRAGMENT_CHARS


def embedding_text(chunk: Chunk) -> str:
    """Return the text an extract is found by: embedding and keyword indexing.

    It is not what an interface serves: see :func:`served_text`.

    Visual chunks get the document header, then the vision description when
    there is one, then the page text without the image placeholders. Tables
    and short text chunks get the document header in front of their text. A
    long text chunk is returned unchanged. ``chunk.text`` itself is never
    modified.
    """
    if chunk.metadata.chunk_type not in VISUAL_CHUNK_TYPES:
        if not has_header(chunk.metadata.chunk_type, chunk.text or ""):
            return chunk.text
        header = build_visual_header(chunk.metadata)
        return f"{header}\n\n{chunk.text}" if header and chunk.text else (chunk.text or header)

    header = build_visual_header(chunk.metadata)
    body = _IMAGE_PLACEHOLDER_RE.sub("", chunk.text or "").strip()
    parts = [p for p in (header, chunk.metadata.vision_description, body) if p and p.strip()]
    if parts:
        return "\n\n".join(parts)
    return chunk.text or ""


def served_text(chunk: Chunk) -> str:
    """Return the text an interface serves as the content of the extract.

    It is :func:`embedding_text` without the vision description. A model's
    reading of a page can be wrong, so it helps to find the page and is never
    given as content: the host reads the page image. A described page with no
    text of its own has no served text.
    """
    if not chunk.metadata.vision_description:
        return embedding_text(chunk)
    body = _IMAGE_PLACEHOLDER_RE.sub("", chunk.text or "").strip()
    if not body:
        return ""
    header = build_visual_header(chunk.metadata)
    return f"{header}\n\n{body}" if header else body


#: Minimum number of characters before a language is detected. Below roughly
#: one sentence, a detector returns a confident guess.
_LANGUAGE_MIN_CHARS = 40


def fill_language(chunks: list[Chunk]) -> str | None:
    """Detect the language of a document that had none at parse time.

    A document made only of images or drawings has no text when it is parsed;
    its text is the vision description added later. Call this after the vision
    stage.

    Nothing changes if any chunk already has a language: detection at parse
    time sees the whole document and is the better one.

    Args:
        chunks: All the chunks of one document.

    Returns:
        The language code set on every chunk, or ``None`` if nothing was set.
    """
    if not chunks or any(c.metadata.language for c in chunks):
        return None
    # Only the document's own words: the header added by `embedding_text` is
    # in a fixed language and would be detected instead.
    own_text = "\n".join(
        part
        for chunk in chunks
        for part in (chunk.text, chunk.metadata.vision_description)
        if part and part.strip()
    )[:5000]
    if len(own_text.strip()) < _LANGUAGE_MIN_CHARS:
        return None
    language = detect_language(own_text)
    if language:
        for chunk in chunks:
            chunk.metadata.language = language
    return language


@lru_cache(maxsize=1)
def _token_encoder() -> Any | None:
    """The ``cl100k_base`` encoder, or ``None`` when it cannot be loaded.

    Loaded once: tiktoken fetches its vocabulary on first use, and a machine
    without network must not try again for every piece of text.
    """
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        logger.warning("token_encoder_unavailable", error=str(exc), fallback="characters / 4")
        return None


def _count_tokens(text: str) -> int:
    """Approximate token count (tiktoken ``cl100k_base``, else characters / 4)."""
    encoder = _token_encoder()
    if encoder is None:
        return max(1, len(text) // 4)
    return len(encoder.encode(text))


def _is_table_line(line: str) -> bool:
    return line.lstrip().startswith("|")


def _has_table_block(text: str) -> bool:
    """True if ``text`` contains at least one Markdown table block."""
    consecutive = 0
    for line in text.splitlines():
        if _is_table_line(line):
            consecutive += 1
            if consecutive >= TABLE_BLOCK_MIN_LINES:
                return True
        else:
            consecutive = 0
    return False


#: A table header never spans more lines than this, separator included.
_MAX_HEADER_LINES = 4


def _is_separator(line: str) -> bool:
    """True if ``line`` is the ``|---|---|`` line of a Markdown table."""
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(c and set(c) <= set("-:") for c in cells)


def _column_count(line: str) -> int:
    return len(line.strip().strip("|").split("|"))


#: A number as written in a datasheet: apostrophe or space thousands
#: separators (``11'363``), decimal comma or point, optional percent sign.
_NUMBER_RE = re.compile(r"[-+]?[\d\s'\u2019]*[\d][\d\s'\u2019]*(?:[.,]\d+)?\s*%?")


def _is_data_row(line: str) -> bool:
    """True if at least half of the filled cells of ``line`` are numbers.

    The parser emits a separator under the first line of every table block,
    including one that continues a table from the previous page, so the
    separator does not tell a header from data; the cells do. A row of labels
    and words reads as a header.
    """
    if _is_separator(line):
        return False
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    filled = [c for c in cells if c]
    if not filled:
        return False
    numeric = sum(1 for c in filled if _NUMBER_RE.fullmatch(c))
    return numeric * 2 >= len(filled)


#: Cell contents that mean "nothing".
_EMPTY_CELLS = frozenset({"", "-", "–", "—", "n/a", "nd", "n.d."})  # noqa: RUF001


def _cells(line: str) -> list[str]:
    """The cells of a table line, with dashes and "n/a" read as empty."""
    raw = [c.strip() for c in line.strip().strip("|").split("|")]
    return ["" if c.lower() in _EMPTY_CELLS else c for c in raw]


#: Share of the filled cells of a column that must be numbers for the column
#: to count as numeric.
_NUMERIC_COLUMN_SHARE = 0.8
#: Minimum number of rows needed to tell which columns are numeric.
_MIN_ROWS_FOR_PROFILE = 2


def _numeric_columns(data_lines: list[str], columns: int) -> frozenset[int]:
    """Indexes of the columns that hold numbers in nearly every row.

    This is the profile of a table: a parts list has its quantities and prices
    in the same columns on every row. A line with text in those columns is a
    header, not a row of the table.
    """
    rows = [c for c in (_cells(line) for line in data_lines) if len(c) == columns]
    if len(rows) < _MIN_ROWS_FOR_PROFILE:
        return frozenset()
    numeric: set[int] = set()
    for index in range(columns):
        filled = [r[index] for r in rows if r[index]]
        if not filled:
            continue
        share = sum(1 for c in filled if _NUMBER_RE.fullmatch(c)) / len(filled)
        if share >= _NUMERIC_COLUMN_SHARE:
            numeric.add(index)
    return frozenset(numeric)


def _matches_profile(line: str, profile: frozenset[int], columns: int) -> bool:
    """True if ``line`` has numbers where the table always has them.

    Every numeric column must hold a number or be empty, and at least one must
    be filled.
    """
    if not profile or _is_separator(line):
        return False
    cells = _cells(line)
    if len(cells) != columns:
        return False
    filled = [cells[i] for i in profile if cells[i]]
    return bool(filled) and all(_NUMBER_RE.fullmatch(c) for c in filled)


def _header_rows(block: str) -> list[str]:
    """The header lines of a table block, or ``[]`` if the block starts with data.

    A header can span several lines, some of them after the separator. After
    the separator it ends at the first line that has numbers where the body of
    the table has them (:func:`_matches_profile`). When the table is too short
    to have such a profile, it ends at the first data row
    (:func:`_is_data_row`). It never exceeds :data:`_MAX_HEADER_LINES` lines.
    """
    lines = block.splitlines()
    if not lines or _is_data_row(lines[0]):
        return []
    separator = next(
        (i for i, line in enumerate(lines[:_MAX_HEADER_LINES]) if _is_separator(line)),
        None,
    )
    if separator is None:
        header: list[str] = []
        for line in lines[:_MAX_HEADER_LINES]:
            if _is_data_row(line):
                break
            header.append(line)
        return header

    columns = _column_count(lines[separator])
    rest = lines[separator + 1 :]
    # The profile is read on the body: the first lines after the separator may
    # be a second header level, so they are left out when enough rows remain.
    levels = _MAX_HEADER_LINES - 2
    body = rest[levels:] if len(rest) >= levels + _MIN_ROWS_FOR_PROFILE else rest
    profile = _numeric_columns(body, columns)
    header = lines[: separator + 1]
    for line in rest:
        if len(header) >= _MAX_HEADER_LINES:
            break
        is_data = _matches_profile(line, profile, columns) if profile else _is_data_row(line)
        if is_data:
            break
        header.append(line)
    return header


def _reference_column_count(lines: list[str]) -> int:
    """The number of columns, read on the separator when there is one."""
    for line in lines:
        if _is_separator(line):
            return _column_count(line)
    return _column_count(lines[0]) if lines else 0


class TableHeaderTracker:
    """Carries the header of a table across page breaks.

    Pages are chunked one at a time and the parser does not repeat the header
    of a table that continues on the next page, so the continuation would be
    rows of values with no column names. The tracker remembers the last header
    seen and puts it in front of a continuation. The header goes into the chunk
    text itself, because the reader of the chunk needs the column names as
    much as the search does.

    A block inherits the header only if all of these hold: a header is
    remembered, the block is on the page right after the last page of that
    table, in the same section, and has the same number of columns. A table
    met pages later is another table, even with as many columns. A block whose first line reads as a header is
    still a continuation when that line has numbers in the columns that are
    numeric in the remembered table. A table with no numeric column gives
    nothing to compare with, so its continuation inherits only if it starts
    with a data row.
    """

    def __init__(self) -> None:
        self._header: list[str] = []
        self._columns = 0
        self._section: tuple[str, ...] = ()
        self._page: int | None = None
        self._profile: frozenset[int] = frozenset()

    def _can_inherit(self, lines: list[str], section_path: list[str], page_number: int) -> bool:
        return bool(
            self._header
            and self._page is not None
            and page_number == self._page + 1
            and tuple(section_path) == self._section
            and lines
            and _reference_column_count(lines) == self._columns
        )

    def complete(self, block: str, section_path: list[str], page_number: int) -> str:
        """Return ``block``, with the inherited header in front if it is a continuation.

        Args:
            block: A Markdown table block.
            section_path: The section the block belongs to.
            page_number: The page the block is on.
        """
        lines = block.splitlines()
        inheritable = self._can_inherit(lines, section_path, page_number)
        own_header = _header_rows(block)
        if (
            own_header
            and inheritable
            and _matches_profile(own_header[0], self._profile, self._columns)
        ):
            own_header = []
        if own_header:
            self._header = own_header
            self._columns = _reference_column_count(own_header)
            self._section = tuple(section_path)
            self._page = page_number
            data = [line for line in lines[len(own_header) :] if not _is_separator(line)]
            self._profile = _numeric_columns(data, self._columns)
            return block

        if not inheritable:
            return block

        self._page = page_number
        # The separator the parser emitted when reopening the table is dropped:
        # the inherited header brings its own, and two separators break the
        # Markdown table.
        body = [line for line in lines if not _is_separator(line)]
        return "\n".join([*self._header, *body])


def _split_table_aware(text: str) -> list[tuple[str, str]]:
    """Split Markdown ``text`` into ordered ``(kind, content)`` segments.

    ``kind`` is ``"table"`` for a run of at least ``TABLE_BLOCK_MIN_LINES``
    consecutive pipe-prefixed lines, ``"prose"`` otherwise. Empty segments are
    dropped.
    """
    lines = text.splitlines()
    segments: list[tuple[str, str]] = []
    prose_buf: list[str] = []
    i = 0
    while i < len(lines):
        if _is_table_line(lines[i]):
            j = i
            while j < len(lines) and _is_table_line(lines[j]):
                j += 1
            block_size = j - i
            if block_size >= TABLE_BLOCK_MIN_LINES:
                if prose_buf:
                    segments.append(("prose", "\n".join(prose_buf)))
                    prose_buf = []
                segments.append(("table", "\n".join(lines[i:j])))
                i = j
                continue
        prose_buf.append(lines[i])
        i += 1
    if prose_buf:
        segments.append(("prose", "\n".join(prose_buf)))
    return [(k, c) for k, c in segments if c.strip()]


#: A table over this many tokens is cut between rows, its header repeated.
TABLE_MAX_TOKENS = CHUNK_SIZE_TOKENS


def split_table(table: str, max_tokens: int = TABLE_MAX_TOKENS) -> list[str]:
    """Cut an oversized Markdown table into pieces that each carry the header.

    Rows are never cut: a single row larger than the budget stays whole.
    """
    if _count_tokens(table) <= max_tokens:
        return [table]
    header = _header_rows(table)
    rows = table.splitlines()[len(header) :]
    if not rows:
        return [table]
    header_tokens = _count_tokens("\n".join(header)) if header else 0
    # A header that eats the whole budget must not reduce pieces to one row.
    budget = max(max_tokens - header_tokens, max_tokens // 4)
    pieces: list[str] = []
    current: list[str] = []
    used = 0
    for row in rows:
        cost = _count_tokens(row)
        if current and used + cost > budget:
            pieces.append("\n".join([*header, *current]))
            current, used = [], 0
        current.append(row)
        used += cost
    if current:
        pieces.append("\n".join([*header, *current]))
    return pieces


def head_of(text: str, max_tokens: int = CHUNK_SIZE_TOKENS) -> str:
    """The first whole lines of ``text`` that fit in ``max_tokens``."""
    if _count_tokens(text) <= max_tokens:
        return text
    kept: list[str] = []
    used = 0
    for line in text.splitlines():
        cost = _count_tokens(line) + 1
        if kept and used + cost > max_tokens:
            break
        kept.append(line)
        used += cost
    return "\n".join(kept)


_LETTER_RE = re.compile(r"[^\W\d_]")


#: A piece without a letter is a page number up to this many digits ("12",
#: "3/40"). With more it is data: a reference, a dimension, a row of values.
_PAGE_NUMBER_MAX_DIGITS = 4


def has_no_content(piece: str) -> bool:
    """True for a piece that says nothing: a page number, a rule, a placeholder.

    A piece of digits alone is kept once it is longer than a page number:
    ``4471-2290`` is a reference, and dropping it would lose it for good.
    """
    said = _IMAGE_PLACEHOLDER_RE.sub("", piece)
    if _LETTER_RE.search(said):
        return False
    return sum(char.isdigit() for char in said) <= _PAGE_NUMBER_MAX_DIGITS


def is_only_headings(piece: str) -> bool:
    """True when every line of ``piece`` that says something is a Markdown heading."""
    lines = [
        line
        for line in _IMAGE_PLACEHOLDER_RE.sub("", piece).splitlines()
        if _LETTER_RE.search(line)
    ]
    return bool(lines) and all(line.lstrip().startswith("#") for line in lines)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


class SectionTracker:
    """The headings in force while a document is read in order.

    A heading opens a section that runs until the next heading of the same or
    a higher level, across chunks and pages. One tracker is used for the whole
    document, so a table or a page that holds no heading still gets the
    section it belongs to.
    """

    def __init__(self) -> None:
        self._stack: list[tuple[int, str]] = []

    def push(self, level: int, title: str) -> None:
        """Open a section of the given level (1 for ``#``, 2 for ``##``)."""
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))

    def consume(self, text: str) -> None:
        """Apply every heading of ``text``, in reading order."""
        for match in _HEADING_RE.finditer(text):
            self.push(len(match.group(1)), match.group(2).strip())

    def enter(self, text: str) -> list[str]:
        """Return the section path of a chunk whose content is ``text``.

        Only the headings at the start of the chunk are applied. A heading
        that comes after content belongs to what follows it, not to this
        chunk. The caller then passes the whole text to :meth:`consume`.
        """
        for match in _HEADING_RE.finditer(text):
            # Headings are not content: consecutive headings all open before
            # the first paragraph.
            if _HEADING_RE.sub("", text[: match.start()]).strip():
                break
            self.push(len(match.group(1)), match.group(2).strip())
        return self.path

    @property
    def path(self) -> list[str]:
        """The current headings, from the most general to the most specific."""
        return [title for _, title in self._stack]


#: A section shorter than this travels with the next one, so that a page of
#: short headed paragraphs does not become as many extracts too thin to be
#: found.
MIN_SECTION_TOKENS = 150


def split_at_headings(text: str) -> list[str]:
    """Cut ``text`` before its Markdown headings, so an extract is one section.

    Sections under :data:`MIN_SECTION_TOKENS` are packed with what follows (a
    title alone, a chapter heading right above its first sub-heading).
    """
    starts = [0] + [m.start() for m in _HEADING_RE.finditer(text) if m.start() > 0]
    sections: list[str] = []
    pending = ""
    for start, end in zip(starts, [*starts[1:], len(text)], strict=True):
        pending += text[start:end]
        if _count_tokens(pending) >= MIN_SECTION_TOKENS:
            sections.append(pending)
            pending = ""
    if pending.strip():
        # A short tail has nothing after it to travel with: it stays with what
        # precedes rather than become a fragment.
        if sections:
            sections[-1] += pending
        else:
            sections.append(pending)
    return sections


def _split_text_page(page_text: str, *, by_section: bool = True) -> list[str]:
    """Split prose into size-bounded pieces that end on sentence boundaries.

    With ``by_section`` the text is first cut at its headings.
    """
    if not page_text or not page_text.strip():
        return []
    if by_section:
        sections = split_at_headings(page_text)
        if len(sections) > 1:
            return [
                piece
                for section in sections
                for piece in _split_text_page(section, by_section=False)
            ]

    # Imported here to keep the module import fast.
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter

    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
    )
    nodes = splitter.get_nodes_from_documents([Document(text=page_text)])
    return [n.get_content() for n in nodes if n.get_content().strip()]


def _build_chunk(
    *,
    text: str,
    page: ParsedPage,
    parsed: ParsedDocument,
    document_id: str,
    chunk_index: int,
    chunk_type: ChunkType,
    ingestion_id: str,
    now: datetime,
    doc_meta: DocumentMeta,
    section_path: list[str],
    document_title: str | None = None,
    is_drawing: bool = False,
) -> Chunk:
    chunk_id = f"{document_id}-p{page.page_number:03d}-c{chunk_index:03d}"
    # The language given for the document wins over the detected one.
    language = doc_meta.language or parsed.metadata.language_detected
    metadata = ChunkMetadata(
        chunk_id=chunk_id,
        document_id=document_id,
        # The given name first: the parsed file may be a temporary copy.
        document_filename=doc_meta.filename or parsed.source_path.name,
        doc_slug=doc_meta.doc_slug,
        file_path=doc_meta.file_path,
        page_number=page.page_number,
        document_title=document_title,
        letterhead=list(parsed.metadata.letterhead),
        is_drawing=is_drawing,
        table_zone=(
            (
                page.table_zone.left,
                page.table_zone.top,
                page.table_zone.right,
                page.table_zone.bottom,
            )
            if page.table_zone is not None
            else None
        ),
        section_path=list(section_path),
        chunk_type=chunk_type,
        language=language,
        token_count=_count_tokens(text),
        image_path=(
            str(page.image_path)
            if chunk_type in VISUAL_CHUNK_TYPES and page.image_path is not None
            else None
        ),
        created_at=now,
        updated_at=now,
        ingestion_id=ingestion_id,
    )
    return Chunk(text=text, metadata=metadata)


def chunk_document(
    parsed: ParsedDocument,
    *,
    doc_meta: DocumentMeta,
    ingestion_id: str | None = None,
) -> list[Chunk]:
    """Turn a parsed document into chunks ready for embedding.

    Each page goes one of these ways:

    - a page with a significant picture or drawing and little text becomes one
      ``image_page`` chunk;
    - any other page becomes one ``table`` chunk per Markdown table (several
      when the table is large) and ``text`` chunks for the prose around them,
      plus one ``mixed`` chunk when it also carries a significant visual;
    - a spreadsheet sheet becomes a card and one ``table`` chunk per row, so
      that every row can be retrieved on its own.

    Args:
        parsed: Output of ``parse_document``.
        doc_meta: Identity of the document. ``document_id`` is stamped on every
            chunk and prefixes every chunk id.
        ingestion_id: Identifier for this ingestion run; generated if ``None``.

    Returns:
        The chunks in reading order. Chunk ids are deterministic per document.
    """
    ingestion_id = ingestion_id or f"chunk-{uuid.uuid4().hex[:12]}"
    document_id = doc_meta.document_id
    now = datetime.now(UTC)

    log = logger.bind(document=doc_meta.filename or parsed.source_path.name)
    log.info("chunking_start", pages=parsed.metadata.total_pages)

    # One tracker of each kind for the whole document: sections and table
    # headers both run across page breaks.
    tracker = SectionTracker()
    table_headers = TableHeaderTracker()
    document_title = find_document_title(parsed)

    chunks: list[Chunk] = []
    for page in parsed.pages:
        if page.sheet is not None:
            chunks.extend(
                _chunk_sheet(
                    page=page,
                    parsed=parsed,
                    document_id=document_id,
                    ingestion_id=ingestion_id,
                    now=now,
                    doc_meta=doc_meta,
                    document_title=document_title,
                )
            )
            continue
        page_chunks = _chunk_page(
            page=page,
            parsed=parsed,
            document_id=document_id,
            ingestion_id=ingestion_id,
            now=now,
            doc_meta=doc_meta,
            tracker=tracker,
            table_headers=table_headers,
            document_title=document_title,
        )
        chunks.extend(page_chunks)
        # Whatever branch `_chunk_page` took, the next page inherits the last
        # heading of this one. Replaying headings is idempotent.
        tracker.consume(page.text or "")

    log.info(
        "chunking_done",
        total_chunks=len(chunks),
        image_page=sum(1 for c in chunks if c.metadata.chunk_type == "image_page"),
        table=sum(1 for c in chunks if c.metadata.chunk_type == "table"),
        text=sum(1 for c in chunks if c.metadata.chunk_type == "text"),
        with_section=sum(1 for c in chunks if c.metadata.section_path),
    )
    return chunks


def _chunk_sheet(
    *,
    page: ParsedPage,
    parsed: ParsedDocument,
    document_id: str,
    ingestion_id: str,
    now: datetime,
    doc_meta: DocumentMeta,
    document_title: str | None,
) -> list[Chunk]:
    """Chunk one spreadsheet sheet: its card, then one extract per row.

    Every extract is a ``table`` chunk, so it is indexed with the document
    header (:func:`has_header`). Its text starts with the sheet name, the row
    numbers and the column names.
    """
    sheet = page.sheet
    assert sheet is not None

    def build(text: str, index: int) -> Chunk:
        """Build the chunk of one sheet block."""
        chunk = _build_chunk(
            text=text,
            page=page,
            parsed=parsed,
            document_id=document_id,
            chunk_index=index,
            chunk_type="table",
            ingestion_id=ingestion_id,
            now=now,
            doc_meta=doc_meta,
            section_path=[sheet.name],
            document_title=document_title,
        )
        chunk.metadata.sheet_name = sheet.name
        return chunk

    chunks = [build(page.text, 0)]
    for row in sheet.rows:
        chunk = build(render_rows(sheet, [row]), len(chunks))
        chunk.metadata.row_start = chunk.metadata.row_end = row.number
        chunks.append(chunk)
    return chunks


def chunk_document_as_images(
    parsed: ParsedDocument,
    *,
    doc_meta: DocumentMeta,
    ingestion_id: str | None = None,
    max_pages: int | None = None,
) -> list[Chunk]:
    """Make one ``image_page`` chunk per rendered page.

    Fallback for a document on which :func:`chunk_document` produced nothing:
    pages with no text and no picture the parser recognised, such as a pure
    vector drawing. The page image exists even then, so the page can still be
    embedded and read by the vision stage.

    Args:
        parsed: Output of ``parse_document``. Only pages with an
            ``image_path`` are used.
        doc_meta: Identity of the document, as for :func:`chunk_document`.
        ingestion_id: Identifier for this ingestion run; generated if ``None``.
        max_pages: Upper bound on the number of pages turned into chunks, which
            bounds the vision and embedding cost. ``None`` means no bound.

    Returns:
        One chunk per page kept, in page order. Empty if no page has an image;
        the caller should treat that as a failure.
    """
    ingestion_id = ingestion_id or f"chunk-{uuid.uuid4().hex[:12]}"
    document_id = doc_meta.document_id
    now = datetime.now(UTC)

    pages = [p for p in parsed.pages if p.image_path is not None]
    if max_pages is not None:
        pages = pages[: max(0, max_pages)]

    log = logger.bind(document=doc_meta.filename or parsed.source_path.name)
    if not pages:
        log.warning("chunk_fallback_no_raster_available", total_pages=len(parsed.pages))
        return []

    tracker = SectionTracker()
    document_title = find_document_title(parsed)
    chunks: list[Chunk] = []
    for page in pages:
        page_path = tracker.enter(page.text or "")
        chunks.append(
            _build_chunk(
                text=page.text or "",
                page=page,
                parsed=parsed,
                document_id=document_id,
                chunk_index=0,
                chunk_type="image_page",
                ingestion_id=ingestion_id,
                now=now,
                doc_meta=doc_meta,
                document_title=document_title,
                is_drawing=is_drawing_page(page),
                section_path=page_path,
            )
        )
        tracker.consume(page.text or "")

    log.warning(
        "chunk_fallback_images_built",
        pages_used=len(chunks),
        total_pages=len(parsed.pages),
    )
    return chunks


def _names_a_document(title: str) -> bool:
    """True if the heading can name a document: it has at least two words.

    A single word is usually a section heading ("Contact", "Index") or OCR
    noise. A wrong title is shown with every result from the document, while
    a rejected one only falls back to the file name, so the rule errs on the
    side of rejecting.
    """
    return len(title.split()) >= 2


def find_document_title(parsed: ParsedDocument) -> str | None:
    """Return the first Markdown heading of the document, if it names it.

    Returns ``None`` when the document has no heading, or when its first
    heading is a single word (:func:`_names_a_document`).
    """
    for page in parsed.pages:
        match = _HEADING_RE.search(page.text or "")
        if match:
            title = match.group(2).strip()
            return title if _names_a_document(title) else None
    return None


def _chunk_page(
    *,
    page: ParsedPage,
    parsed: ParsedDocument,
    document_id: str,
    ingestion_id: str,
    now: datetime,
    doc_meta: DocumentMeta,
    tracker: SectionTracker,
    table_headers: TableHeaderTracker,
    document_title: str | None,
) -> list[Chunk]:
    """Chunk a single page.

    1. A page with a significant visual, little text and no table becomes one
       ``image_page`` chunk.
    2. An empty page gives no chunk.
    3. Otherwise the text is walked in order: one ``table`` chunk per Markdown
       table block (cut between rows when too large) and size-bounded ``text``
       chunks for the prose around them.
    4. A page with a significant visual also gets one ``mixed`` chunk holding
       the start of the page, so the visual content can be found.

    ``tracker`` and ``table_headers`` carry state across pages; see
    :func:`chunk_document`.
    """
    text_len = len(page.text or "")
    # A visual extract is earned by embedded pictures or by a vector drawing,
    # which holds none.
    is_drawing = is_drawing_page(page)
    has_significant_visual = (
        page.has_images and page.total_image_area_ratio >= MIXED_PAGE_MIN_TOTAL_IMAGE_AREA_RATIO
    ) or is_drawing
    is_schema_page = (
        has_significant_visual
        and text_len < IMAGE_PAGE_TEXT_THRESHOLD_CHARS
        and not _has_table_block(page.text or "")
    )

    # The section of the page as a whole, used by the two full-page chunk
    # types: the one open where the page starts.
    page_path = tracker.enter(page.text or "")

    if is_schema_page:
        return [
            _build_chunk(
                text=page.text or "",
                page=page,
                parsed=parsed,
                document_id=document_id,
                chunk_index=0,
                chunk_type="image_page",
                ingestion_id=ingestion_id,
                now=now,
                doc_meta=doc_meta,
                document_title=document_title,
                is_drawing=is_drawing,
                section_path=page_path,
            )
        ]

    if not page.text or not page.text.strip():
        return []

    chunks: list[Chunk] = []
    # Headings met with nothing under them yet: they open the next extract
    # instead of becoming an extract of their own. Those still waiting at the
    # end of the page become one, so that no heading is lost.
    pending: list[str] = []
    pending_path: list[str] = []

    def emit(text: str, chunk_type: Literal["text", "table"], section_path: list[str]) -> None:
        """Append one chunk, prefixed with the headings waiting for content."""
        chunks.append(
            _build_chunk(
                text="\n\n".join([*pending, text]),
                page=page,
                parsed=parsed,
                document_id=document_id,
                chunk_index=len(chunks),
                chunk_type=chunk_type,
                ingestion_id=ingestion_id,
                now=now,
                doc_meta=doc_meta,
                document_title=document_title,
                section_path=section_path,
            )
        )
        pending.clear()

    for kind, content in _split_table_aware(page.text):
        if kind == "table":
            table_path = tracker.enter(content)
            content = table_headers.complete(content, table_path, page.page_number)
            for piece in split_table(content):
                emit(piece, "table", table_path)
            tracker.consume(content)
            continue
        for piece in _split_text_page(content):
            path = tracker.enter(piece)
            tracker.consume(piece)
            if has_no_content(piece):
                continue
            if is_only_headings(piece):
                pending.append(_IMAGE_PLACEHOLDER_RE.sub("", piece).strip())
                pending_path = path
                continue
            emit(piece, "text", path)
    if pending:
        emit(pending.pop(), "text", pending_path)
    chunk_idx = len(chunks)

    if has_significant_visual:
        chunks.append(
            _build_chunk(
                text=head_of(page.text),
                page=page,
                parsed=parsed,
                document_id=document_id,
                chunk_index=chunk_idx,
                chunk_type="mixed",
                ingestion_id=ingestion_id,
                now=now,
                doc_meta=doc_meta,
                document_title=document_title,
                is_drawing=is_drawing,
                section_path=page_path,
            )
        )

    return chunks
