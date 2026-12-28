"""Boxes of a rotated PDF page, in the frame the page is displayed in.

A PDF page may carry a rotation: its content is drawn in one frame and shown
turned by 90, 180 or 270 degrees. PDFium gives the size of the page as shown,
but the boxes of its characters and objects in the frame they were drawn in.
Used together as they come, a highlight or a crop lands on the wrong part of a
landscape drawing. :func:`upright_box` moves a box into the displayed frame.
"""

from __future__ import annotations

#: ``(left, bottom, right, top)`` in points, origin at the bottom left.
PdfBox = tuple[float, float, float, float]


def upright_box(box: PdfBox, size: tuple[float, float], rotation: int) -> PdfBox:
    """Return ``box`` in the frame of the page as displayed.

    Args:
        box: ``(left, bottom, right, top)`` in the frame the page was drawn in.
        size: Width and height of the page as displayed, rotation applied.
        rotation: Clockwise rotation of the page, in degrees: 0, 90, 180 or
            270. Any other value is read as 0.

    Returns:
        ``(left, bottom, right, top)`` in the displayed frame, origin at its
        bottom left.
    """
    width, height = size
    x0, y0, x1, y1 = box
    if rotation == 90:
        corners = ((y0, height - x0), (y1, height - x1))
    elif rotation == 180:
        corners = ((width - x0, height - y0), (width - x1, height - y1))
    elif rotation == 270:
        corners = ((width - y0, x0), (width - y1, x1))
    else:
        return box
    (ax, ay), (bx, by) = corners
    return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
