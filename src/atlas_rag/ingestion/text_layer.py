"""Find the PDF pages whose text layer is corrupted, and re-read them by OCR.

A born-digital PDF carries its text next to its drawing instructions, and every
engine prefers that text to OCR: it is exact and free. When the font's
character table is missing or wrong, the page looks perfect and its text layer
is garbage, which the engines index as is.

No statistic of the text alone separates garbage from a sound technical table,
so the text statistics only screen (:func:`suspect_reason`, cheap and wide) and
the verdict comes from the page itself, in two steps:

1. Confirm on a band. The first lines of the page are read by OCR
   (:func:`ocr_bands`) and the words OCR sees are looked up in the text layer
   (:func:`overlap`). A sound layer contains what is printed on the page, a
   corrupted one does not.
2. Re-read only what failed. A page whose band disagrees with its layer is read
   again in full from its pixels (:func:`ocr_pages`) and that text replaces the
   layer. A sound page keeps its text layer, which is better than any OCR.

The check does not depend on the engine that parsed the document.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

from atlas_rag.utils.logging import get_logger
from atlas_rag.utils.page_frame import upright_box

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from atlas_rag.ingestion.parser import ParsedDocument

logger = get_logger(__name__)

#: Function words in French, German, English and Italian. A screen, not a
#: language detector: a page of prose with none of these is worth a second look.
_FUNCTION_WORDS = frozenset(
    [
        "de",
        "la",
        "le",
        "les",
        "des",
        "du",
        "un",
        "une",
        "et",
        "en",
        "à",
        "au",
        "aux",
        "est",
        "que",
        "qui",
        "pour",
        "par",
        "sur",
        "dans",
        "avec",
        "ne",
        "pas",
        "ou",
        "ce",
        "se",
        "son",
        "sa",
        "il",
        "elle",
        "der",
        "die",
        "das",
        "und",
        "ist",
        "von",
        "mit",
        "den",
        "dem",
        "ein",
        "eine",
        "nicht",
        "auf",
        "für",
        "im",
        "zu",
        "bei",
        "als",
        "wird",
        "sind",
        "oder",
        "nach",
        "the",
        "of",
        "and",
        "to",
        "in",
        "is",
        "for",
        "on",
        "with",
        "that",
        "this",
        "be",
        "are",
        "as",
        "by",
        "or",
        "at",
        "from",
        "it",
        "an",
        "not",
        "di",
        "il",
        "che",
        "per",
        "con",
        "non",
        "una",
        "del",
        "della",
        "si",
        "è",
        "da",
    ]
)

_WORD_RE = re.compile(r"[^\W\d_]{2,}")
#: Words long enough that OCR and the text layer agreeing on them is not chance.
_LONG_WORD_RE = re.compile(r"[^\W\d_]{4,}")
#: What text extractors write for a glyph they could not map to a character.
_UNMAPPED_RE = re.compile(r"\(cid:\d+\)|GLYPH<[^>]*>")

#: Below this many words a page is not screened. Low on purpose: the screen
#: only decides which pages get the band check, and short pages can be
#: corrupted too.
MIN_WORDS = 15
#: Share of function words under which a page is screened in. Clean prose is
#: well above it. Clean tables are below it, and so is corrupted text, which
#: can still hit a function word by coincidence.
MAX_FUNCTION_WORD_RATE = 0.10
#: Unreadable characters (control, private use, U+FFFD, unmapped glyphs) that
#: screen a page in, whatever its words say. A sound page has none.
MIN_UNREADABLE = 2
#: Words OCR must have read for the comparison to mean anything. Low enough
#: for a band over the head of a table.
MIN_OCR_WORDS = 8
#: Share of OCR's words found in the text layer under which the layer is
#: declared corrupted. A sound page is close to 1 and a wrong character table
#: close to 0, so a low bar leaves OCR room to misread.
MIN_OVERLAP = 0.3
#: The bar when the layer also holds unreadable characters, a second and
#: independent sign of damage. With a missing character table the words are
#: mostly there and their accents are not, which the bar above would keep.
MIN_OVERLAP_WHEN_UNREADABLE = 0.9
#: How many text lines, from the top of the page, the confirmation band covers.
BAND_LINES = 10
_BAND_SCALE = 2.0
_BAND_MARGIN_PT = 4.0

#: pdfium writes U+0002 where a word is hyphenated at a line end: not damage.
_HARMLESS_CONTROLS = frozenset("\t\n\r\f\x02")


def unreadable_count(text: str) -> int:
    """Count characters that should never be in a text layer, plus unmapped glyphs."""
    controls = sum(
        1
        for char in text
        if char == "\ufffd"
        or (unicodedata.category(char) in ("Cc", "Co") and char not in _HARMLESS_CONTROLS)
    )
    return controls + len(_UNMAPPED_RE.findall(text))


def suspect_reason(text: str) -> str | None:
    """Return why a text layer deserves a second look, or ``None`` if it does not.

    Deliberately wide: it screens in clean tables too, which have no function
    words either. That is the price of not missing a corrupted page, and it
    costs one OCR pass, never a wrong text: see :func:`verify_text_layer`.
    """
    if unreadable_count(text) >= MIN_UNREADABLE:
        return "unreadable_characters"
    words = [word.lower() for word in _WORD_RE.findall(text)]
    if len(words) < MIN_WORDS:
        return None
    rate = sum(word in _FUNCTION_WORDS for word in words) / len(words)
    return "no_function_words" if rate < MAX_FUNCTION_WORD_RATE else None


def overlap(ocr_text: str, layer_text: str) -> tuple[float, int]:
    """Return the share of OCR's long words found in the text layer, and their count."""
    seen = [word.lower() for word in _LONG_WORD_RE.findall(ocr_text)]
    if not seen:
        return 0.0, 0
    layer = {word.lower() for word in _LONG_WORD_RE.findall(layer_text)}
    return sum(word in layer for word in seen) / len(seen), len(seen)


def read_text_layer(path: Path) -> dict[int, str]:
    """Return ``{page: raw text layer}`` for a PDF, or ``{}`` on failure."""
    try:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(path))
    except Exception:
        return {}
    try:
        layers: dict[int, str] = {}
        for index in range(len(document)):
            page = document[index]
            textpage = page.get_textpage()
            layers[index + 1] = textpage.get_text_range()
            textpage.close()
            page.close()
        return layers
    except Exception:
        return {}
    finally:
        document.close()


#: Two rectangles whose tops are closer than this are on the same line.
_SAME_LINE_PT = 3.0

Rect = tuple[float, float, float, float]


def first_lines(rects: list[Rect], lines: int) -> list[Rect]:
    """Return the rectangles of the first ``lines`` text lines, from the top of the page.

    pdfium returns one rectangle per run of text, so a table row is as many
    rectangles as it has cells. Lines are counted, not rectangles: otherwise
    the band over a table would be a couple of rows, too few words to judge.
    """
    kept: list[Rect] = []
    seen = 0
    line_top: float | None = None
    for rect in sorted(rects, key=lambda r: -r[3]):
        if line_top is None or line_top - rect[3] > _SAME_LINE_PT:
            seen += 1
            if seen > lines:
                break
            line_top = rect[3]
        kept.append(rect)
    return kept


_reader: Any = None


def _ocr_reader() -> Any:
    """One EasyOCR reader per process: loading it takes seconds."""
    global _reader
    if _reader is None:
        import easyocr

        from atlas_rag.ingestion.parser import _OCR_LANGS

        _reader = easyocr.Reader(_OCR_LANGS, gpu=False, verbose=False)
    return _reader


def ocr_bands(path: Path, page_numbers: list[int]) -> dict[int, str]:
    """OCR the first :data:`BAND_LINES` text lines of each page.

    The band is where the text layer says there is text, so OCR and the layer
    are compared on the same lines. A page with no text rectangle is skipped.
    """
    import numpy as np
    import pypdfium2 as pdfium

    texts: dict[int, str] = {}
    document = pdfium.PdfDocument(str(path))
    try:
        for number in page_numbers:
            page = document[number - 1]
            textpage = page.get_textpage()
            width, height = page.get_size()
            rotation = page.get_rotation()
            # (left, bottom, right, top) in points, origin at the bottom left
            # of the page as shown: the band is cropped from its image.
            rects = first_lines(
                [
                    upright_box(textpage.get_rect(i), (width, height), rotation)
                    for i in range(textpage.count_rects())
                ],
                BAND_LINES,
            )
            textpage.close()
            if not rects:
                page.close()
                continue
            left = max(0.0, min(r[0] for r in rects) - _BAND_MARGIN_PT)
            right = min(width, max(r[2] for r in rects) + _BAND_MARGIN_PT)
            top = max(0.0, height - max(r[3] for r in rects) - _BAND_MARGIN_PT)
            bottom = min(height, height - min(r[1] for r in rects) + _BAND_MARGIN_PT)
            image = page.render(scale=_BAND_SCALE).to_pil()
            page.close()
            band = image.crop(tuple(int(v * _BAND_SCALE) for v in (left, top, right, bottom)))
            texts[number] = " ".join(_ocr_reader().readtext(np.array(band), detail=0))
    finally:
        document.close()
    return texts


def ocr_pages(path: Path, page_numbers: list[int]) -> dict[int, str]:
    """Re-read ``page_numbers`` of ``path`` from their pixels, ignoring the text layer."""
    from atlas_rag.ingestion.parser import _build_converter, export_markdown

    converter = _build_converter(force_full_page_ocr=True)
    texts: dict[int, str] = {}
    for number in page_numbers:
        document = converter.convert(str(path), page_range=(number, number)).document
        texts[number] = export_markdown(document, page_no=number)
    return texts


def verify_text_layer(
    path: Path,
    parsed: ParsedDocument,
    *,
    confirm: Callable[[Path, list[int]], dict[int, str]] = ocr_bands,
    reread: Callable[[Path, list[int]], dict[int, str]] = ocr_pages,
) -> list[int]:
    """Replace, in ``parsed``, the text of pages whose text layer is corrupted.

    Screened pages are confirmed on a band (``confirm``); only those whose band
    disagrees with the layer are read again in full (``reread``) and replaced.
    Every decision is written to ``parsed.metadata.parser_warnings``, replaced
    or not: a page that was checked and kept is not a page nobody looked at.

    Returns:
        The page numbers whose text was replaced.
    """
    layers = read_text_layer(path)
    suspects = {
        page.page_number: reason
        for page in parsed.pages
        if (reason := suspect_reason(layers.get(page.page_number, ""))) is not None
    }
    if not suspects:
        return []

    log = logger.bind(file=path.name)
    warnings = parsed.metadata.parser_warnings
    try:
        bands = confirm(path, sorted(suspects))
    except Exception as exc:
        warnings.append(
            f"text_layer_check_failed: pages {sorted(suspects)} looked suspect "
            f"and could not be checked ({exc})"
        )
        log.warning("text_layer_check_failed", pages=sorted(suspects), error=str(exc))
        return []

    corrupted: dict[int, str] = {}
    for number, reason in sorted(suspects.items()):
        share, ocr_words = overlap(bands.get(number, ""), layers[number])
        bar = MIN_OVERLAP_WHEN_UNREADABLE if reason == "unreadable_characters" else MIN_OVERLAP
        detail = f"(screen={reason}, ocr_words={ocr_words}, overlap={share:.2f})"
        if ocr_words >= MIN_OCR_WORDS and share < bar:
            corrupted[number] = detail
        else:
            warnings.append(f"text_layer_page_{number}: kept {detail}")
    if not corrupted:
        log.info("text_layer_checked", screened=sorted(suspects), replaced=[])
        return []

    try:
        texts = reread(path, sorted(corrupted))
    except Exception as exc:
        warnings.append(
            f"text_layer_reread_failed: pages {sorted(corrupted)} have a corrupted "
            f"text layer and could not be re-read ({exc})"
        )
        log.warning("text_layer_reread_failed", pages=sorted(corrupted), error=str(exc))
        return []

    replaced: list[int] = []
    for page in parsed.pages:
        detail = corrupted.get(page.page_number, "")
        if not detail:
            continue
        text = texts.get(page.page_number, "")
        if text.strip():
            page.text = text
            replaced.append(page.page_number)
            warnings.append(f"text_layer_page_{page.page_number}: replaced_by_ocr {detail}")
        else:
            warnings.append(f"text_layer_page_{page.page_number}: corrupted, ocr_empty {detail}")

    if replaced:
        from atlas_rag.ingestion.parser import detect_language

        parsed.markdown = "\n\n".join(page.text for page in parsed.pages if page.text)
        parsed.metadata.language_detected = detect_language(parsed.markdown)
    log.info("text_layer_checked", screened=sorted(suspects), replaced=replaced)
    return replaced
