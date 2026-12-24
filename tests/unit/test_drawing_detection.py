"""Detection of vector drawing pages.

Only the detection is tested here, not the vision reading that follows it.
"""

from __future__ import annotations

import pytest

from atlas_rag.ingestion.chunker import (
    DRAWING_MIN_STROKE_SHARE,
    DRAWING_MIN_STROKES,
    is_drawing_page,
)
from atlas_rag.ingestion.parser import ParsedPage


def _page(strokes: int, total: int) -> ParsedPage:
    return ParsedPage(
        page_number=1, text="x" * 4000, vector_path_count=strokes, page_object_count=total
    )


@pytest.mark.parametrize(
    ("strokes", "total", "what"),
    [
        (19081, 19414, "layout drawing"),
        (22885, 23328, "layout drawing, second page"),
        (1914, 1995, "light drawing"),
        (310, 324, "dimensioned sketch, just above the minimum count"),
    ],
)
def test_a_drawing_is_detected(strokes: int, total: int, what: str) -> None:
    assert is_drawing_page(_page(strokes, total)) is True, what


@pytest.mark.parametrize(
    ("strokes", "total", "what"),
    [
        (944, 1656, "dense table: many strokes, but only 57 % of the objects"),
        (701, 1251, "dense table"),
        (48, 148, "ordinary datasheet page"),
        (8, 107, "ordinary datasheet page with few strokes"),
        (222, 244, "91 % of strokes, but under the minimum count"),
    ],
)
def test_an_ordinary_page_is_not_a_drawing(strokes: int, total: int, what: str) -> None:
    assert is_drawing_page(_page(strokes, total)) is False, what


def test_the_share_decides_not_the_count() -> None:
    """A huge table has many border strokes; their share of the page stays low."""
    many_strokes_but_mostly_text = _page(50_000, 120_000)  # 42 %
    assert is_drawing_page(many_strokes_but_mostly_text) is False


def test_a_page_without_counts_is_not_a_drawing() -> None:
    """``0`` means the strokes could not be counted, so nothing is claimed."""
    assert is_drawing_page(ParsedPage(page_number=1, text="x")) is False
    assert is_drawing_page(_page(19081, 0)) is False


def test_thresholds_are_pinned() -> None:
    assert (DRAWING_MIN_STROKES, DRAWING_MIN_STROKE_SHARE) == (300, 0.85)
