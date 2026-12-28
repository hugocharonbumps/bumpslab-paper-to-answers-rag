"""Table zones: cropping an image to a zone, and box overlap.

Reading the cropped zone needs a vision model and is not covered here.
"""

from __future__ import annotations

import pytest
from PIL import Image

from atlas_rag.ingestion.zones import RelativeZone, _overlap


def _zone(left: float, top: float, right: float, bottom: float) -> RelativeZone:
    return RelativeZone(left=left, top=top, right=right, bottom=bottom, text_count=1, rule_count=1)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ((0, 0, 10, 10), (5, 5, 15, 15), True),
        ((0, 0, 10, 10), (10, 10, 20, 20), True),  # touching boxes: same table
        ((0, 0, 10, 10), (11, 0, 20, 10), False),
        ((0, 0, 10, 10), (0, 11, 10, 20), False),
    ],
)
def test_overlap(a: tuple[int, ...], b: tuple[int, ...], expected: bool) -> None:
    assert _overlap(a, b) is expected


def test_tiny_zone_falls_back_to_the_whole_image() -> None:
    """A degenerate zone must not send a near-empty crop to the vision model."""
    import pathlib
    import tempfile

    from atlas_rag.ingestion.vision import _image_to_b64

    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "page.png"
        Image.new("RGB", (400, 400), "white").save(p)
        _, whole = _image_to_b64(p)
        _, degenerate = _image_to_b64(p, (0.5, 0.5, 0.51, 0.51))
        assert degenerate == whole, "a tiny zone must fall back to the whole image"


class _Object:
    def __init__(self, kind: int, bounds: tuple[float, float, float, float]) -> None:
        self.type = kind
        self._bounds = bounds

    def get_bounds(self) -> tuple[float, float, float, float]:
        return self._bounds


class _Page:
    """A 600 x 800 pt page holding the given objects."""

    def __init__(self, objects: list[_Object], rotation: int = 0) -> None:
        self._objects = objects
        self._rotation = rotation

    def get_size(self) -> tuple[float, float]:
        """The size as displayed: a quarter turn swaps width and height."""
        return (800.0, 600.0) if self._rotation in (90, 270) else (600.0, 800.0)

    def get_rotation(self) -> int:
        return self._rotation

    def get_objects(self, max_depth: int = 4) -> list[_Object]:
        assert max_depth
        return self._objects


def _ruled_table(rule_count: int, text_count: int) -> list[_Object]:
    """Horizontal rules from x=100 to x=500 in the top quarter, text between."""
    import pypdfium2.raw as pdfium_raw

    rules = [
        _Object(pdfium_raw.FPDF_PAGEOBJ_PATH, (100.0, 700.0 - 20 * i, 500.0, 700.5 - 20 * i))
        for i in range(rule_count)
    ]
    texts = [
        _Object(pdfium_raw.FPDF_PAGEOBJ_TEXT, (120.0 + 30 * i, 660.0, 140.0 + 30 * i, 670.0))
        for i in range(text_count)
    ]
    return [*rules, *texts]


def test_a_ruled_table_near_the_top_gives_a_zone_near_the_top() -> None:
    from atlas_rag.ingestion import zones

    objects = _ruled_table(zones._MIN_RULES + 1, zones._MIN_TEXTS + 1)
    (zone,) = zones.table_zones(_Page(objects))
    # The rules span PDF heights 540 to 700 on an 800 pt page, counted from the
    # bottom: the zone is in the top third of the image.
    assert 0.1 < zone.top < 0.15 and 0.3 < zone.bottom < 0.35
    assert 0.15 < zone.left < 0.17 and 0.83 < zone.right < 0.85
    assert zone.text_count == zones._MIN_TEXTS + 1
    assert zone.rule_count == zones._MIN_RULES + 1


def test_a_table_drawn_sideways_is_found_where_the_page_shows_it() -> None:
    """A landscape drawing is a portrait page with a rotation.

    Its rules are vertical as drawn and horizontal as shown: the zone is
    measured on the page as shown, which is what its image is.
    """
    import pypdfium2.raw as pdfium_raw

    from atlas_rag.ingestion import zones

    # Thin vertical strokes at the top of the page as drawn, text between
    # them. A quarter turn clockwise shows them as rules on the right side.
    rules = [
        _Object(pdfium_raw.FPDF_PAGEOBJ_PATH, (100.0 + 20 * i, 500.0, 100.5 + 20 * i, 750.0))
        for i in range(zones._MIN_RULES + 1)
    ]
    texts = [
        _Object(pdfium_raw.FPDF_PAGEOBJ_TEXT, (110.0, 510.0 + 20 * i, 118.0, 525.0 + 20 * i))
        for i in range(zones._MIN_TEXTS + 1)
    ]
    (zone,) = zones.table_zones(_Page([*rules, *texts], rotation=90))
    # Drawn heights 500 to 750 become widths 500 to 750 of an 800 pt image.
    assert 0.6 < zone.left < 0.63 and 0.94 < zone.right < 0.95
    assert zone.text_count == zones._MIN_TEXTS + 1


def test_too_few_rules_or_texts_give_no_zone() -> None:
    from atlas_rag.ingestion import zones

    few_rules = _ruled_table(zones._MIN_RULES - 1, zones._MIN_TEXTS + 1)
    few_texts = _ruled_table(zones._MIN_RULES + 1, zones._MIN_TEXTS - 1)
    assert zones.table_zones(_Page(few_rules)) == []
    assert zones.table_zones(_Page(few_texts)) == []


def test_unreadable_geometry_gives_no_zone() -> None:
    from atlas_rag.ingestion import zones

    class _Broken:
        def get_size(self) -> tuple[float, float]:
            raise RuntimeError("no size")

    assert zones.table_zones(_Broken()) == []
