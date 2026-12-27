"""Where on the page an extract comes from.

A citation says ``[file, page]``; on a dense datasheet that still leaves the
reader a page to scan. This module narrows it down to the sentence that best
answers the question and, for a PDF with a text layer, to the rectangles that
sentence occupies on the page.

Nothing here is inferred by a model: the quote is a sentence of the extract,
and the rectangles are where the PDF itself says those words are drawn. When
the words cannot be found on the page (a scan, a table rebuilt by the parser)
there is no rectangle rather than an approximate one.
"""

from __future__ import annotations

import difflib
import re
import threading
import unicodedata
from dataclasses import dataclass

from atlas_rag.utils.page_frame import upright_box

#: Rectangle on a page, as fractions of its width and height, origin top-left:
#: ``(left, top, right, bottom)``. Independent of the size it is rendered at.
Box = tuple[float, float, float, float]

#: PDFium is not thread-safe, and searches and page renders run in worker
#: threads: every call into it from this module is made under this lock.
_PDFIUM_LOCK = threading.Lock()

#: Below this share of the passage's words found on the page, in order, the
#: match is not trusted and no rectangle is returned.
MIN_MATCHED_SHARE = 0.6
#: A run of fewer matched words than this is a coincidence, not a hit.
MIN_RUN = 2

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")
_MARKUP = re.compile(r"^[#>\-*|\s]+|[|*\s]+$")


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def words(text: str) -> list[str]:
    """The comparable words of ``text``: case, accents and ligatures folded."""
    return _WORD.findall(_fold(text))


def best_passage(text: str, query: str) -> str | None:
    """The sentence of ``text`` sharing the most words with ``query``.

    Returns ``None`` when no sentence shares a word with the question (a
    question in another language, typically): choosing one anyway would
    present an arbitrary sentence as the evidence.
    """
    wanted = {w for w in words(query) if len(w) > 1}
    best: tuple[int, str] | None = None
    for raw in _SENTENCE_END.split(text):
        sentence = _MARKUP.sub("", raw).strip()
        if not sentence:
            continue
        score = len(wanted & set(words(sentence)))
        if score and (best is None or score > best[0]):
            best = (score, sentence)
    return best[1] if best else None


@dataclass(frozen=True)
class _PageWord:
    token: str
    box: tuple[float, float, float, float]  # left, bottom, right, top, in PDF points


def _page_words(textpage: object, count: int) -> list[_PageWord]:
    """The words of a PDF page with the box each one is drawn in."""
    text = textpage.get_text_range(0, count)  # type: ignore[attr-defined]
    found: list[_PageWord] = []
    for match in _WORD.finditer(text):
        boxes = [
            textpage.get_charbox(i)  # type: ignore[attr-defined]
            for i in range(match.start(), min(match.end(), count))
        ]
        boxes = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
        token = "".join(words(match.group()))
        if not boxes or not token:
            continue
        found.append(
            _PageWord(
                token,
                (
                    min(b[0] for b in boxes),
                    min(b[1] for b in boxes),
                    max(b[2] for b in boxes),
                    max(b[3] for b in boxes),
                ),
            )
        )
    return found


def _merge_lines(boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, ...]]:
    """One rectangle per line of text instead of one per word."""
    lines: list[list[float]] = []
    for left, bottom, right, top in boxes:
        last = lines[-1] if lines else None
        # Same line when the vertical ranges overlap by more than half a word.
        if last and min(top, last[3]) - max(bottom, last[1]) > 0.5 * (top - bottom):
            last[0], last[1] = min(last[0], left), min(last[1], bottom)
            last[2], last[3] = max(last[2], right), max(last[3], top)
        else:
            lines.append([left, bottom, right, top])
    return [tuple(line) for line in lines]


def locate_in_pdf(data: bytes, page_number: int, passage: str) -> list[Box]:
    """The rectangles ``passage`` occupies on page ``page_number`` (1-based).

    Returns an empty list when the page has no text layer, when the page does
    not exist, or when too few of the passage's words are found in order.
    """
    import pypdfium2 as pdfium

    wanted = words(passage)
    if not wanted:
        return []
    with _PDFIUM_LOCK:
        document = pdfium.PdfDocument(data)
        try:
            if not 1 <= page_number <= len(document):
                return []
            page = document[page_number - 1]
            width, height = page.get_size()
            rotation = page.get_rotation()
            textpage = page.get_textpage()
            on_page = _page_words(textpage, textpage.count_chars())
        finally:
            document.close()
    if not on_page or not width or not height:
        return []

    matcher = difflib.SequenceMatcher(None, wanted, [w.token for w in on_page], autojunk=False)
    runs = [block for block in matcher.get_matching_blocks() if block.size >= MIN_RUN]
    if sum(block.size for block in runs) < MIN_MATCHED_SHARE * len(wanted):
        return []
    matched = [on_page[i].box for block in runs for i in range(block.b, block.b + block.size)]
    # Lines are merged in the frame the text was drawn in, where they are
    # horizontal, then moved into the frame the page is shown in.
    lines = [
        upright_box((left, bottom, right, top), (width, height), rotation)
        for left, bottom, right, top in _merge_lines(matched)
    ]
    return [
        (
            round(left / width, 4),
            round(1 - top / height, 4),
            round(right / width, 4),
            round(1 - bottom / height, 4),
        )
        for left, bottom, right, top in lines
    ]


def render_page(data: bytes, page_number: int, boxes: list[Box], *, scale: float = 1.5) -> bytes:
    """Page ``page_number`` as a PNG, ``boxes`` outlined and tinted.

    Raises:
        IndexError: If the page does not exist.
    """
    import io

    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    with _PDFIUM_LOCK:
        document = pdfium.PdfDocument(data)
        try:
            if not 1 <= page_number <= len(document):
                raise IndexError(page_number)
            image = document[page_number - 1].render(scale=scale).to_pil().convert("RGBA")
        finally:
            document.close()
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for left, top, right, bottom in boxes:
        draw.rectangle(
            (
                left * image.width - 2,
                top * image.height - 2,
                right * image.width + 2,
                bottom * image.height + 2,
            ),
            fill=(255, 196, 0, 70),
            outline=(200, 120, 0, 255),
            width=2,
        )
    buffer = io.BytesIO()
    Image.alpha_composite(image, overlay).convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()
