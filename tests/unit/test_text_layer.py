"""Text-layer check: screening, band confirmation and OCR replacement."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from atlas_rag.ingestion import text_layer
from atlas_rag.ingestion.parser import ParsedDocument, ParsedMetadata, ParsedPage
from atlas_rag.ingestion.text_layer import (
    first_lines,
    overlap,
    suspect_reason,
    unreadable_count,
    verify_text_layer,
)

if TYPE_CHECKING:
    import pytest

_NOTICE = (
    "Avant toute intervention, couper l'alimentation électrique et consigner le "
    "sectionneur. Le couple de serrage des vis de bride est de 45 Nm. La pression "
    "maximale de service est de 16 bar. Vérifier le niveau d'huile toutes les 500 "
    "heures de fonctionnement et remplacer le joint mécanique après 8000 heures. "
    "La température du palier ne doit pas dépasser 80 °C en régime permanent."
)
# The same notice through a font whose character table shifts every letter by
# seven.
_SHIFT = str.maketrans(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "hijklmnopqrstuvwxyzabcdefgHIJKLMNOPQRSTUVWXYZABCDEFG",
)
_GARBAGE = _NOTICE.translate(_SHIFT)
# A clean parts list: not one function word, and nothing wrong with it.
_PARTS = " ".join(
    f"R-{i:03d} Pièce type {i} {['Inox', 'Laiton', 'Titane'][i % 3]} {5 * i}" for i in range(1, 30)
)


def _parsed(texts: list[str]) -> ParsedDocument:
    return ParsedDocument(
        source_path=Path("/tmp/doc.pdf"),
        markdown="\n\n".join(texts),
        pages=[ParsedPage(page_number=i, text=t) for i, t in enumerate(texts, 1)],
        metadata=ParsedMetadata(total_pages=len(texts), language_detected="fr"),
    )


def _with_layers(monkeypatch: pytest.MonkeyPatch, layers: dict[int, str]) -> None:
    monkeypatch.setattr(text_layer, "read_text_layer", lambda _path: layers)


def test_healthy_prose_is_not_screened() -> None:
    assert suspect_reason(_NOTICE) is None


def test_shifted_letters_are_screened() -> None:
    assert suspect_reason(_GARBAGE) == "no_function_words"


def test_a_clean_parts_list_is_screened_too_and_that_is_expected() -> None:
    """The screen cannot tell it from garbage: only the band check can."""
    assert suspect_reason(_PARTS) == "no_function_words"


def test_a_short_page_is_not_judged() -> None:
    assert suspect_reason("Uvapjl kl thpualuhujl wvtwl") is None


def test_unreadable_characters_are_counted() -> None:
    assert unreadable_count("betr\x05gt \ufffd (cid:12) GLYPH<c=3,font=/F1> \ue000") == 5
    # pdfium's end-of-line hyphen marker and ordinary whitespace are not damage.
    assert unreadable_count("inter\x02vention\r\n\tfin") == 0
    assert suspect_reason("Den \x06lstand pr\x05fen") == "unreadable_characters"
    assert suspect_reason("un seul \x05 égaré") is None


def test_overlap_separates_a_sound_layer_from_a_corrupted_one() -> None:
    assert overlap(_NOTICE, _NOTICE)[0] == 1.0
    share, words = overlap(_NOTICE, _GARBAGE)
    assert share < 0.1
    assert words > 20


def _never(_path: Path, _pages: list[int]) -> dict[int, str]:
    raise AssertionError("this OCR step must not run")


def test_corrupted_page_takes_the_ocr_text(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_layers(monkeypatch, {1: _GARBAGE, 2: _NOTICE})
    parsed = _parsed([_GARBAGE, _NOTICE])
    asked: list[tuple[str, list[int]]] = []

    def confirm(_path: Path, pages: list[int]) -> dict[int, str]:
        asked.append(("band", pages))
        return {1: _NOTICE[:200]}

    def reread(_path: Path, pages: list[int]) -> dict[int, str]:
        asked.append(("page", pages))
        return {1: _NOTICE}

    replaced = verify_text_layer(Path("/tmp/doc.pdf"), parsed, confirm=confirm, reread=reread)
    assert replaced == [1]
    assert asked == [("band", [1]), ("page", [1])]  # the healthy page is never sent to OCR
    assert parsed.pages[0].text == _NOTICE
    assert parsed.pages[1].text == _NOTICE
    assert _GARBAGE not in parsed.markdown
    assert any(
        w.startswith("text_layer_page_1: replaced_by_ocr") for w in parsed.metadata.parser_warnings
    )


def test_a_clean_table_keeps_its_text_layer_and_costs_one_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Screened in, confirmed on a band, kept, and never re-read in full.

    The band text is deliberately imperfect: a text layer is better than OCR,
    and replacing it on a false alarm would degrade a healthy page.
    """
    _with_layers(monkeypatch, {1: _PARTS})
    parsed = _parsed([_PARTS])
    band = _PARTS[:300].replace("Laiton", "Lait0n").replace("Pièce", "Piece", 2)

    replaced = verify_text_layer(
        Path("/tmp/doc.pdf"), parsed, confirm=lambda _p, _n: {1: band}, reread=_never
    )
    assert replaced == []
    assert parsed.pages[0].text == _PARTS
    assert any(w.startswith("text_layer_page_1: kept") for w in parsed.metadata.parser_warnings)


def test_lost_accents_are_caught_only_with_unreadable_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing character table: words mostly there, accents gone.

    Alone, that overlap keeps the layer. With control characters in the layer,
    a second and independent sign, the page is re-read.
    """
    damaged = (
        "Das Anzugsmoment der Flanschschrauben betr\x05gt 45 Nm. Der maximale "
        "Betriebsdruck betr\x05gt 16 bar. Den \x06lstand alle 500 Betriebsstunden pr\x05fen."
    )
    printed = (
        "Das Anzugsmoment der Flanschschrauben beträgt 45 Nm. Der maximale "
        "Betriebsdruck beträgt 16 bar. Den Ölstand alle 500 Betriebsstunden prüfen."
    )
    share, _words = overlap(printed, damaged)
    assert 0.3 < share < 0.9

    _with_layers(monkeypatch, {1: damaged})
    parsed = _parsed([damaged])
    replaced = verify_text_layer(
        Path("/tmp/doc.pdf"),
        parsed,
        confirm=lambda _p, _n: {1: printed},
        reread=lambda _p, _n: {1: printed},
    )
    assert replaced == [1]
    assert parsed.pages[0].text == printed


def test_a_band_that_read_almost_nothing_condemns_no_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_layers(monkeypatch, {1: _GARBAGE})
    parsed = _parsed([_GARBAGE])
    replaced = verify_text_layer(
        Path("/tmp/doc.pdf"), parsed, confirm=lambda _p, _n: {1: "flou"}, reread=_never
    )
    assert replaced == []
    assert parsed.pages[0].text == _GARBAGE
    # Kept by decision, not because a later step failed and was swallowed.
    assert parsed.metadata.parser_warnings == [
        "text_layer_page_1: kept (screen=no_function_words, ocr_words=1, overlap=0.00)"
    ]


def test_a_short_corrupted_page_is_screened_too() -> None:
    """A page of 26 words is long enough to be screened."""
    page = (
        "Dhyabunzhuslpabun Rylpzlswbtwl HJTL Khz Hugbnztvtlua kly Mshuzjozjoyhbilu "
        "ilayäna Ut Kly thepthsl Ilayplizkybjr ilayäna ihy Klu Öszahuk hssl "
        "Ilayplizzabuklu wyümlu Kpl Shnlyaltwlyhaby khym pt Khblyilaypli upjoa ümlyzjoylpalu"
    )
    assert suspect_reason(page) == "no_function_words"


def test_a_failing_check_is_reported_and_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_layers(monkeypatch, {1: _GARBAGE})
    parsed = _parsed([_GARBAGE])

    def confirm(_path: Path, _pages: list[int]) -> dict[int, str]:
        raise RuntimeError("ocr model missing")

    assert verify_text_layer(Path("/tmp/doc.pdf"), parsed, confirm=confirm, reread=_never) == []
    assert parsed.pages[0].text == _GARBAGE
    assert "ocr model missing" in parsed.metadata.parser_warnings[0]


def test_a_failing_reread_leaves_the_page_and_says_it_is_corrupted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_layers(monkeypatch, {1: _GARBAGE})
    parsed = _parsed([_GARBAGE])

    def reread(_path: Path, _pages: list[int]) -> dict[int, str]:
        raise RuntimeError("out of memory")

    replaced = verify_text_layer(
        Path("/tmp/doc.pdf"), parsed, confirm=lambda _p, _n: {1: _NOTICE}, reread=reread
    )
    assert replaced == []
    assert parsed.pages[0].text == _GARBAGE
    assert "corrupted text layer" in parsed.metadata.parser_warnings[0]


def test_nothing_runs_when_no_page_is_suspect(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_layers(monkeypatch, {1: _NOTICE})
    parsed = _parsed([_NOTICE])
    assert verify_text_layer(Path("/tmp/doc.pdf"), parsed, confirm=_never, reread=_never) == []
    assert parsed.metadata.parser_warnings == []


def test_the_band_counts_lines_not_rectangles() -> None:
    """A table row is one rectangle per cell: five cells are still one line."""
    rows = [
        (float(x), 700.0 - 20 * row, float(x) + 50, 712.0 - 20 * row)
        for row in range(30)
        for x in (50, 110, 250, 340, 390)
    ]
    band = first_lines(rows, 10)
    assert len(band) == 50
    assert min(rect[1] for rect in band) == 700.0 - 20 * 9
    # Cells of one row sit at slightly different heights: still one line.
    wobbly = [(0.0, 700.0, 10.0, 712.0), (20.0, 699.0, 30.0, 710.5), (0.0, 680.0, 10.0, 692.0)]
    assert len(first_lines(wobbly, 1)) == 2
