"""Boxes of a rotated page, moved into the frame the page is displayed in."""

from __future__ import annotations

import pytest

from atlas_rag.utils.page_frame import upright_box

# A 600 x 800 page as drawn, with a box near its bottom-left corner.
BOX = (10.0, 20.0, 110.0, 40.0)


@pytest.mark.parametrize(
    ("rotation", "size", "expected"),
    [
        (0, (600, 800), (10, 20, 110, 40)),
        # A quarter turn clockwise: the bottom-left corner goes to the top left.
        (90, (800, 600), (20, 490, 40, 590)),
        # Half a turn: it goes to the top right.
        (180, (600, 800), (490, 760, 590, 780)),
        # Three quarters: to the bottom right.
        (270, (800, 600), (760, 10, 780, 110)),
    ],
)
def test_a_box_follows_the_rotation_of_its_page(
    rotation: int, size: tuple[float, float], expected: tuple[float, ...]
) -> None:
    assert upright_box(BOX, size, rotation) == expected


def test_an_unknown_rotation_leaves_the_box_alone() -> None:
    assert upright_box(BOX, (600, 800), 45) == BOX
