"""Chunking follows the document's own structure: slides, sections, tables.

The deck and the Word file are built with python-pptx and python-docx, then
parsed for real.
"""

from __future__ import annotations

from pathlib import Path

import pytest  # noqa: TC002 (pytest resolves the fixture annotations)

from atlas_rag.ingestion import chunker
from atlas_rag.ingestion.chunker import (
    CHUNK_SIZE_TOKENS,
    MIN_SECTION_TOKENS,
    TABLE_MAX_TOKENS,
    Chunk,
    DocumentMeta,
    SectionTracker,
    _count_tokens,
    chunk_document,
    has_no_content,
    head_of,
    is_only_headings,
    split_at_headings,
    split_table,
)
from atlas_rag.ingestion.parser import ParsedDocument, ParsedMetadata, ParsedPage, parse_document

_META = DocumentMeta(document_id="d", doc_slug="x")
_PARAGRAPH = "Le technicien vérifie l'état du circuit et consigne la valeur relevée. " * 30


def _deck(tmp_path: Path) -> Path:
    from pptx import Presentation
    from pptx.util import Inches

    deck = Presentation()
    slides = [
        ("Revue de production", "Atelier d'usinage"),
        ("Taux de rebut", "Rebut global : 2,4 %"),
        ("Indicateurs", ""),
        ("Sécurité", "Aucun accident ce mois"),
    ]
    for index, (title, body) in enumerate(slides):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = body
        if index == 1:
            slide.notes_slide.notes_text_frame.text = "Le lot 4471 explique\nla moitié du rebut."
        if index == 2:
            table = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(6), Inches(1)).table
            for r, row in enumerate([("Indicateur", "Réalisé"), ("TRS", "81 %")]):
                for c, value in enumerate(row):
                    table.cell(r, c).text = value
    path = tmp_path / "revue.pptx"
    deck.save(str(path))
    return path


def test_a_deck_is_one_page_per_slide(tmp_path: Path) -> None:
    parsed = parse_document(_deck(tmp_path))
    assert [p.page_number for p in parsed.pages] == [1, 2, 3, 4]
    assert parsed.metadata.total_pages == 4
    assert "Taux de rebut" in parsed.pages[1].text
    assert "Taux de rebut" not in parsed.pages[0].text
    assert "Sécurité" not in parsed.pages[1].text
    assert [p.has_tables for p in parsed.pages] == [False, False, True, False]
    assert "Aucun accident" in parsed.markdown and "Atelier d'usinage" in parsed.markdown


def test_speaker_notes_are_indexed_with_their_slide(tmp_path: Path) -> None:
    parsed = parse_document(_deck(tmp_path))
    assert "Speaker notes: Le lot 4471 explique la moitié du rebut." in parsed.pages[1].text
    assert all("Speaker notes" not in p.text for i, p in enumerate(parsed.pages) if i != 1)
    assert "lot 4471" in parsed.markdown, "the whole-document text carries the notes too"


def test_an_extract_of_a_deck_cites_its_slide(tmp_path: Path) -> None:
    chunks = chunk_document(parse_document(_deck(tmp_path)), doc_meta=_META)
    by_text = {c.metadata.page_number for c in chunks if "2,4 %" in c.text}
    assert by_text == {2}
    assert {c.metadata.page_number for c in chunks if "81 %" in c.text} == {3}
    assert all(("2,4 %" in c.text) + ("Aucun accident" in c.text) < 2 for c in chunks)


def test_text_is_cut_at_its_headings() -> None:
    text = f"## 1. Sécurité\n\n{_PARAGRAPH}\n\n## 2. Vidange\n\n{_PARAGRAPH}\n"
    sections = split_at_headings(text)
    assert len(sections) == 2
    assert sections[0].startswith("## 1. Sécurité") and "## 2." not in sections[0]
    assert sections[1].startswith("## 2. Vidange")
    assert "".join(sections) == text, "nothing is lost or duplicated"


def test_a_short_section_travels_with_the_next_one() -> None:
    """A title alone, or a chapter heading right above its first sub-heading,
    is not an extract."""
    text = f"# Procédure\n\n## 1. Sécurité\n\nPorter les EPI.\n\n## 2. Vidange\n\n{_PARAGRAPH}"
    sections = split_at_headings(text)
    assert len(sections) == 1
    assert _count_tokens("# Procédure\n\n## 1. Sécurité\n\nPorter les EPI.") < MIN_SECTION_TOKENS


def test_a_short_last_section_stays_with_the_previous_one() -> None:
    text = f"## 1. Vidange\n\n{_PARAGRAPH}\n\n## 2. Fin\n\nRanger l'outillage."
    sections = split_at_headings(text)
    assert len(sections) == 1 and sections[0].endswith("Ranger l'outillage.")


def test_text_without_headings_is_left_whole() -> None:
    assert split_at_headings(_PARAGRAPH) == [_PARAGRAPH]


def test_consecutive_headings_both_open_before_the_first_paragraph() -> None:
    """A heading is not content: two headings in a row both apply to the extract."""
    tracker = SectionTracker()
    assert tracker.enter("# Procédure\n\n## 1. Sécurité\n\nPorter les EPI.") == [
        "Procédure",
        "1. Sécurité",
    ]
    assert SectionTracker().enter("Du contenu.\n\n## Suite\n\nAutre.") == []


def _procedure(tmp_path: Path) -> Path:
    from docx import Document

    document = Document()
    document.add_heading("Procédure de maintenance", 0)
    for title in ("1. Sécurité", "2. Vidange", "3. Remontage"):
        document.add_heading(title, 1)
        document.add_paragraph(f"Section {title}. " + _PARAGRAPH)
    path = tmp_path / "procedure.docx"
    document.save(str(path))
    return path


def test_no_extract_of_a_word_document_straddles_two_sections(tmp_path: Path) -> None:
    parsed = parse_document(_procedure(tmp_path))
    chunks = chunk_document(parsed, doc_meta=_META)
    for title in ("1. Sécurité", "2. Vidange", "3. Remontage"):
        own = [c for c in chunks if f"Section {title}." in c.text]
        assert own, title
        assert all(c.metadata.section_path[-1] == title for c in own)
    others = {"1. Sécurité", "2. Vidange", "3. Remontage"}
    for chunk in chunks:
        named = {t for t in others if f"Section {t}." in chunk.text or f"# {t}" in chunk.text}
        assert len(named) <= 1, f"an extract holds two sections: {named}"


# --- Extract size and orphan headings ---


def _page_chunks(text: str, **page: object) -> list[Chunk]:
    parsed = ParsedDocument(
        source_path=Path("/tmp/guide.pdf"),
        markdown=text,
        pages=[ParsedPage(page_number=1, text=text, **page)],
        metadata=ParsedMetadata(total_pages=1),
    )
    return chunk_document(
        parsed, doc_meta=DocumentMeta(document_id="d", doc_slug="s", filename="guide.pdf")
    )


_HEADER = "| Type | Frame | Input current (A) | Output current (A) |\n|---|---|---|---|"


def _rows(count: int) -> str:
    return "\n".join(
        f"| ACS-{i:03d} | R{i % 9} | {i * 1.5:.1f} | {i * 1.25:.2f} |" for i in range(count)
    )


def test_split_table_repeats_the_header_and_loses_no_row() -> None:
    table = f"{_HEADER}\n{_rows(120)}"
    pieces = split_table(table, max_tokens=400)
    assert len(pieces) > 2
    rows = []
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[:2] == _HEADER.splitlines()
        assert _count_tokens(piece) <= 400
        rows.extend(lines[2:])
    assert rows == _rows(120).splitlines()


def test_split_table_leaves_a_small_table_and_an_oversized_row_whole() -> None:
    small = f"{_HEADER}\n{_rows(3)}"
    assert split_table(small) == [small]
    wide = "| ACS-900 | R1 | " + " ".join(str(i) for i in range(400)) + " | 7.5 |"
    pieces = split_table(f"{_HEADER}\n{_rows(2)}\n{wide}\n{wide}", max_tokens=200)
    assert [p.splitlines()[-1] for p in pieces[-2:]] == [wide, wide]
    # An oversized first row does not leave a piece holding the header alone.
    first = split_table(f"{_HEADER}\n{wide}\n{_rows(2)}", max_tokens=200)
    assert all(len(piece.splitlines()) > 2 for piece in first)
    # A block whose every line reads as a header is returned as it is, not emptied.
    labels = "| Poste | Responsable |\n|---|---|\n| Tournage | Durand |"
    assert split_table(labels, max_tokens=5) == [labels]


def test_a_long_table_on_a_page_becomes_several_extracts() -> None:
    tables = [
        c
        for c in _page_chunks(f"## Ratings\n\n{_HEADER}\n{_rows(200)}")
        if c.metadata.chunk_type == "table"
    ]
    assert len(tables) > 1
    assert all(c.metadata.token_count <= TABLE_MAX_TOKENS + 20 for c in tables)
    assert all(_HEADER.splitlines()[0] in c.text for c in tables)
    assert len({c.metadata.chunk_id for c in tables}) == len(tables)


def test_a_heading_above_a_table_opens_the_table_extract() -> None:
    chunks = _page_chunks(
        f"## aR fuses\n\n{_HEADER}\n{_rows(4)}\n\n## Notes\n\nFuses must be of type aR."
    )
    assert [c.metadata.chunk_type for c in chunks] == ["table", "text"]
    assert chunks[0].text.startswith("## aR fuses\n\n| Type |")
    assert chunks[1].text.startswith("## Notes")


def test_pieces_without_content_are_not_extracts() -> None:
    assert has_no_content("12") and has_no_content("<!-- image -->\n\n— 4 —")
    assert not has_no_content("24 Nm") and not has_no_content("## Titre")
    # Digits alone, longer than a page number, are data.
    assert has_no_content("3/40") and has_no_content("— 2024 —")
    assert not has_no_content("4471-2290") and not has_no_content("230 / 400")
    assert is_only_headings("## A\n\n### B\n<!-- image -->") and not is_only_headings("## A\ntexte")
    assert not is_only_headings("<!-- image -->")
    assert _page_chunks("<!-- image -->\n\n— 12 —") == []


def test_headings_with_nothing_under_them_on_the_page_are_kept() -> None:
    """A heading is content: a title page, or a reference that is only in a heading."""
    (only,) = _page_chunks("# Pump X200 manual\n\n## Ref 4471-B")
    assert only.metadata.chunk_type == "text"
    assert "Pump X200 manual" in only.text and "Ref 4471-B" in only.text

    after_text = _page_chunks("Tighten to 24 Nm.\n\n## Maintenance")
    assert any("## Maintenance" in chunk.text for chunk in after_text)

    (contents,) = _page_chunks("## Table of contents\n\n<!-- image -->\n\n3")
    assert contents.text.startswith("## Table of contents")


def test_a_page_of_figures_alone_is_an_extract() -> None:
    (chunk,) = _page_chunks("4471-2290\n\n230 / 400")
    assert "4471-2290" in chunk.text and "230 / 400" in chunk.text


def test_the_page_extract_of_a_visual_page_is_capped() -> None:
    prose = "\n\n".join(
        f"## Step {i}\n\n" + "Tighten the terminal screws to the stated torque. " * 30
        for i in range(12)
    )
    chunks = _page_chunks(prose, has_images=True, total_image_area_ratio=0.4)
    (mixed,) = [c for c in chunks if c.metadata.chunk_type == "mixed"]
    assert mixed.metadata.token_count <= CHUNK_SIZE_TOKENS + 20
    assert mixed.text.startswith("## Step 0")
    assert head_of("a\nb") == "a\nb"
    # The rest of the page is still indexed, as text extracts.
    assert any("## Step 11" in c.text for c in chunks if c.metadata.chunk_type == "text")


def test_the_token_encoder_is_loaded_once_even_when_it_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without network the vocabulary cannot be fetched: one attempt, not one per text."""
    import tiktoken

    attempts: list[str] = []

    def unreachable(name: str) -> object:
        attempts.append(name)
        raise OSError("no network")

    chunker._token_encoder.cache_clear()
    monkeypatch.setattr(tiktoken, "get_encoding", unreachable)
    try:
        assert [_count_tokens("a" * 40) for _ in range(5)] == [10] * 5
        assert attempts == ["cl100k_base"]
    finally:
        chunker._token_encoder.cache_clear()
