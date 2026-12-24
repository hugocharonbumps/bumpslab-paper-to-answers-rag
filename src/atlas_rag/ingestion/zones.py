"""Find the zone of a ruled table on a PDF page from its geometry.

On a CAD drawing the parts list sits in a title block that the PDF engine does
not detect as a table: its structure is drawn, not logical. The grid exists in
the PDF as exact vector segments, so a stack of thin horizontal rules sharing
the same left edge and the same width is taken to be a table. Zones are ranked
by the number of text objects they hold, which separates a title block from the
empty frame of the drawing.
"""

from __future__ import annotations

import collections
from typing import Any, NamedTuple

#: Maximum thickness of a rule, in points. Thicker, it is a filled area.
_RULE_MAX_THICKNESS = 1.5

#: Minimum length of a rule, in points. Shorter, it is hatching or a fragment
#: of the drawing.
_RULE_MIN_LENGTH = 20.0

#: How many aligned rules make a table. Drawing noise aligns fewer, and those
#: groups hold almost no text.
_MIN_RULES = 8

#: Alignment tolerance, in points. Two rules of one table share their left edge
#: and their width to this precision.
_TOLERANCE_PT = 6.0

#: Margin added around the zone, in points. A table cropped flush loses its
#: last column when the detection is slightly too tight.
_MARGIN_PT = 6.0

#: Below this many text objects a zone is an empty frame, not a data table.
_MIN_TEXTS = 10


class RelativeZone(NamedTuple):
    """A page zone in fractions of the page, origin at the top left.

    The frame is that of PIL, not of the PDF, because a zone is used to crop
    an image. ``left``, ``top``, ``right`` and ``bottom`` are the left, top,
    right and bottom edges.
    """

    left: float
    top: float
    right: float
    bottom: float

    #: Number of text objects inside the zone, the ranking criterion.
    text_count: int
    #: Number of aligned rules, kept for diagnosis only.
    rule_count: int

    def crop(self, image: Any) -> Any:
        """Return ``image`` (PIL) cropped to this zone."""
        width, height = image.size
        return image.crop(
            (
                max(0, int(self.left * width)),
                max(0, int(self.top * height)),
                min(width, int(self.right * width)),
                min(height, int(self.bottom * height)),
            )
        )


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    """Whether two PDF boxes overlap or touch."""
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def table_zones(page: Any) -> list[RelativeZone]:
    """Return the table zones of a ``pypdfium2`` page, the densest first.

    The list is empty when the page has none, which is the usual case. Never
    raises: unreadable geometry costs a crop, not the ingestion.
    """
    try:
        import pypdfium2.raw as pdfium_raw
    except Exception:  # pragma: no cover - dependency missing
        return []

    try:
        page_width, page_height = page.get_size()
        if page_width <= 0 or page_height <= 0:
            return []

        rules: list[tuple[float, float, float, float]] = []
        texts: list[tuple[float, float, float, float]] = []
        for obj in page.get_objects(max_depth=4):
            try:
                x0, y0, x1, y1 = obj.get_bounds()
            except Exception:
                continue
            if obj.type == pdfium_raw.FPDF_PAGEOBJ_PATH:
                if (y1 - y0) <= _RULE_MAX_THICKNESS and (x1 - x0) >= _RULE_MIN_LENGTH:
                    rules.append((x0, y0, x1, y1))
            elif obj.type == pdfium_raw.FPDF_PAGEOBJ_TEXT:
                texts.append((x0, y0, x1, y1))

        # Same left edge and same width: same table.
        groups: dict[tuple[int, int], list[tuple[float, ...]]] = collections.defaultdict(list)
        for rule in rules:
            key = (round(rule[0] / _TOLERANCE_PT), round((rule[2] - rule[0]) / _TOLERANCE_PT))
            groups[key].append(rule)

        candidates: list[tuple[float, float, float, float, int, int]] = []
        for group in groups.values():
            if len(group) < _MIN_RULES:
                continue
            x0 = min(g[0] for g in group) - _MARGIN_PT
            x1 = max(g[2] for g in group) + _MARGIN_PT
            y0 = min(g[1] for g in group) - _MARGIN_PT
            y1 = max(g[3] for g in group) + _MARGIN_PT
            inside = sum(1 for t in texts if _overlap(t, (x0, y0, x1, y1)))
            if inside >= _MIN_TEXTS:
                candidates.append((x0, y0, x1, y1, inside, len(group)))

        # One table yields several groups (column sub-grids). They are merged,
        # so the same zone is not returned several times.
        merged: list[list[Any]] = []
        for zone in sorted(candidates, key=lambda z: -z[4]):
            for kept in merged:
                if _overlap(tuple(kept[:4]), zone[:4]):
                    kept[0] = min(kept[0], zone[0])
                    kept[1] = min(kept[1], zone[1])
                    kept[2] = max(kept[2], zone[2])
                    kept[3] = max(kept[3], zone[3])
                    kept[4] = max(kept[4], zone[4])
                    kept[5] = max(kept[5], zone[5])
                    break
            else:
                merged.append(list(zone))

        result = [
            RelativeZone(
                left=max(0.0, x0 / page_width),
                # PDF counts from the bottom, PIL from the top: the frame is
                # flipped here, once.
                top=max(0.0, 1.0 - y1 / page_height),
                right=min(1.0, x1 / page_width),
                bottom=min(1.0, 1.0 - y0 / page_height),
                text_count=text_count,
                rule_count=rule_count,
            )
            for x0, y0, x1, y1, text_count, rule_count in merged
        ]
        return sorted(result, key=lambda z: -z.text_count)
    except Exception:  # pragma: no cover - PDF unreadable by pdfium
        return []
