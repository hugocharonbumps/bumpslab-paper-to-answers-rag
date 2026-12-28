"""The ``[file, page]`` citation literal: one pattern and one comparison key.

Every module that records or checks citations uses this pattern, so they agree
on what a citation is. The module only depends on ``re``.
"""

from __future__ import annotations

import re

#: Every file extension a citation can carry. It must cover every ingestible
#: document type: a citation to a missing one would not be recognised.
CITABLE_EXTENSIONS: tuple[str, ...] = (
    "pdf",
    "docx",
    "doc",
    "pptx",
    "xlsx",
    "xlsm",
    "csv",
    "tsv",
    "txt",
    "md",
    "log",
    "json",
    "png",
    "jpg",
    "jpeg",
    "html",
    "htm",
    "eml",
)

# Matches ``[file.pdf, page X]``, ``[file.pdf, p.X]``, ``[file.pdf page X]`` and
# ``[file.pdf, pages X-Y]``, with optional text before the closing bracket. The
# filename is non-greedy, ends on a known extension and excludes brackets, so
# that adjacent citations stay separate. It may hold a comma: file names do.
CITATION_RE = re.compile(
    r"\[([^\[\]]+?\.(?:"
    + "|".join(CITABLE_EXTENSIONS)
    + r")),?\s*p(?:ages?|\.)?\s*(\d+)(?:\s*[-\u2013]\s*(\d+))?[^\]]*\]",
    re.IGNORECASE,
)

#: Longest page range read as a range. A longer one is read as its first page.
MAX_CITED_RANGE = 50


def cited_pages(match: re.Match[str]) -> list[int]:
    """The pages a :data:`CITATION_RE` match names: one, or each of ``pages 3-5``."""
    first = int(match.group(2))
    last = int(match.group(3)) if match.group(3) else first
    if first <= last <= first + MAX_CITED_RANGE:
        return list(range(first, last + 1))
    return [first]


def format_citation(filename: object, page: object) -> str:
    """The literal every interface serves an extract under: ``[file, page N]``."""
    return f"[{filename}, page {page}]"


def citation_key(filename: str, page: int) -> tuple[str, int]:
    """Return the key under which a citation is stored and looked up.

    The filename is stripped of surrounding whitespace; the page is kept.
    """
    return (filename.strip(), page)
