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

# Matches ``[file.pdf, page X]``, ``[file.pdf, p.X]`` and ``[file.pdf page X]``,
# with optional text before the closing bracket. The filename is non-greedy,
# ends on a known extension and excludes ``]`` and ``,`` so that adjacent
# citations stay separate.
CITATION_RE = re.compile(
    r"\[([^\],]+?\.(?:" + "|".join(CITABLE_EXTENSIONS) + r")),?\s*p(?:age|\.)?\s*(\d+)[^\]]*\]",
    re.IGNORECASE,
)


def citation_key(filename: str, page: int) -> tuple[str, int]:
    """Return the key under which a citation is stored and looked up.

    The filename is stripped of surrounding whitespace; the page is kept.
    """
    return (filename.strip(), page)
