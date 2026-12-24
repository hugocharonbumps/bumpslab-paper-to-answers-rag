"""Recover the letterhead line that the PDF engine drops.

A line printed identically on every page is page furniture, and the engine
removes it from the body. It is also often the only place that names the issuer
of the document. This module returns such lines as they are printed, without
labelling them: a repeated line can be a letterhead, but also a version stamp
or a confidentiality notice.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["letterhead_lines", "shared_lines"]

#: Below two pages, "repeated on every page" means nothing.
_MIN_PAGES = 2

#: A useful furniture line holds words. This rules out "1 / 4", "— 3 —" and
#: rules drawn with characters.
_MIN_LETTERS = 8

#: Length bounds. Too short is a number. Too long is repeated body text (terms
#: of sale, a legal notice), not worth copying into every extract.
_MIN_LENGTH = 12
_MAX_LENGTH = 200

#: At most this many lines: a document has a header and a footer.
_MAX_LINES = 2

#: A page label alone on its line ("Page", "Seite 3/4") can repeat identically.
_PAGINATION = re.compile(r"^(page|seite|p\.)\s*[\d/ ]*$", re.IGNORECASE)

_WHITESPACE = re.compile(r"\s+")


def _normalize(line: str) -> str:
    return _WHITESPACE.sub(" ", line).strip()


def _is_candidate(line: str) -> bool:
    if not (_MIN_LENGTH <= len(line) <= _MAX_LENGTH):
        return False
    if _PAGINATION.match(line):
        return False
    return sum(1 for c in line if c.isalpha()) >= _MIN_LETTERS


def shared_lines(pages: list[str]) -> list[str]:
    """Return the lines present on every page, the longest first.

    Whitespace is normalised before lines are compared.

    Args:
        pages: The text of each page.

    Returns:
        At most two lines, or an empty list when there are fewer than two
        pages or nothing repeats.
    """
    if len(pages) < _MIN_PAGES:
        return []
    common: set[str] | None = None
    for text in pages:
        lines = {clean for raw in text.splitlines() if _is_candidate(clean := _normalize(raw))}
        common = lines if common is None else (common & lines)
        if not common:
            return []
    return sorted(common or (), key=len, reverse=True)[:_MAX_LINES]


def letterhead_lines(path: Path) -> list[str]:
    """Return the lines identical on every page of a PDF, the longest first.

    The list is empty when the document has fewer than two pages, when nothing
    repeats, or when the PDF cannot be read. Never raises: a missing letterhead
    must not fail the ingestion.
    """
    try:
        import pypdfium2 as pdfium
    except Exception:  # pragma: no cover - dependency missing
        return []

    try:
        doc = pdfium.PdfDocument(path)
        return shared_lines([doc[i].get_textpage().get_text_range() for i in range(len(doc))])
    except Exception:  # pragma: no cover - PDF unreadable by pdfium
        return []
