"""Look-alike characters are replaced so a typed query matches the indexed text."""

from __future__ import annotations

import pytest

from atlas_rag.ingestion.parser import ParsedPage
from atlas_rag.utils.text import has_confusable_character, normalize_text

_NBSP = "\u00a0"
_SOFT = "\u00ad"
_EN_DASH = "\u2013"
_EM_DASH = "\u2014"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # A soft hyphen stands for a real hyphen: replaced, not removed.
        (f"court{_SOFT}circuit", "court-circuit"),
        (f"60794{_SOFT}1{_SOFT}2{_SOFT}E3", "60794-1-2-E3"),
        (f"{_SOFT}5 °C", "-5 °C"),
        (f"5{_NBSP}°C", "5 °C"),
        (f"18,0{_NBSP}kN", "18,0 kN"),
        (f"10{_EN_DASH}20 kV", "10-20 kV"),
    ],
)
def test_look_alike_characters_are_replaced(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    "unchanged",
    [
        # No NFKC: this text is shown to the reader.
        "mm²",
        "½ pouce",
        "0,162 Ω/km",
        # The em dash is prose punctuation, not a hyphen.
        f"une incise {_EM_DASH} comme celle-ci",
    ],
)
def test_visible_forms_are_kept(unchanged: str) -> None:
    assert normalize_text(unchanged) == unchanged


def test_normalisation_is_idempotent() -> None:
    once = normalize_text(f"court{_SOFT}circuit et 5{_NBSP}°C")
    assert normalize_text(once) == once


def test_plain_text_is_unchanged() -> None:
    assert normalize_text("résistance du GKN 1x150 à 90 °C") == ("résistance du GKN 1x150 à 90 °C")


def test_detector_flags_only_replaced_characters() -> None:
    assert has_confusable_character(f"court{_SOFT}circuit") is True
    assert has_confusable_character(f"5{_NBSP}°C") is True
    assert has_confusable_character("court-circuit") is False
    assert has_confusable_character(f"incise {_EM_DASH} gardée") is False


# --- Applied at ingestion ---


def test_parsed_page_is_normalised_on_construction() -> None:
    """The model normalises, so every parser that builds a page is covered."""
    page = ParsedPage(
        page_number=1,
        text=f"| Courant de court{_SOFT}circuit admissible dans l'écran 1 sec | 4,7{_NBSP}kA |",
    )
    assert "court-circuit" in page.text
    assert "4,7 kA" in page.text
    assert not has_confusable_character(page.text)


def test_clean_parsed_page_is_unchanged() -> None:
    page = ParsedPage(page_number=1, text="Rayon de courbure en cours de pose 15 (xD)")
    assert page.text == "Rayon de courbure en cours de pose 15 (xD)"
