"""Chunker: page routing, indexed text, sections and the image fallback.

Documents are built in memory; no parser runs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas_rag.ingestion import (
    Chunk,
    DocumentMeta,
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    build_visual_header,
    chunk_document,
    chunk_document_as_images,
    embedding_text,
    served_text,
)


def _make_parsed(pages: list[ParsedPage], lang: str = "fr") -> ParsedDocument:
    return ParsedDocument(
        source_path=Path("/tmp/fake.pdf"),
        markdown="\n".join(p.text for p in pages),
        pages=pages,
        metadata=ParsedMetadata(
            title="fake",
            language_detected=lang,
            total_pages=len(pages),
            parsing_duration_s=0.1,
        ),
    )


def _meta(**overrides: object) -> DocumentMeta:
    """A minimal ``DocumentMeta``, with overrides."""
    defaults: dict[str, object] = {"document_id": "test-doc-id", "doc_slug": "test-doc-slug"}
    defaults.update(overrides)
    return DocumentMeta(**defaults)


def test_schema_only_page_becomes_image_page() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                largest_image_area_ratio=0.85,
                total_image_area_ratio=0.85,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    assert len(chunks) == 1
    assert chunks[0].metadata.chunk_type == "image_page"
    assert chunks[0].metadata.image_path == "/tmp/page_001.png"


def test_text_heavy_page_with_logo_is_not_image_page() -> None:
    """A small logo on a text-heavy page triggers neither visual chunk type."""
    long_text = "## Section\n\n" + ("Lorem ipsum dolor sit amet. " * 200)
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=long_text,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                image_count=1,
                largest_image_area_ratio=0.015,
                total_image_area_ratio=0.02,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    assert all(c.metadata.chunk_type not in {"image_page", "mixed"} for c in chunks)


def test_mixed_page_dual_indexes_text_plus_supplementary_chunk() -> None:
    """A page with text and a significant figure gets text chunks and one mixed chunk."""
    long_text = "## Câblage connecteur X\n\n" + (
        "Le brun est la phase, le bleu est le neutre. " * 30
    )
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=long_text,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                image_count=2,
                largest_image_area_ratio=0.30,
                total_image_area_ratio=0.32,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert "text" in types, "expected granular text chunks for the prose"
    assert types.count("mixed") == 1, "expected exactly one supplementary mixed chunk"
    mixed = next(c for c in chunks if c.metadata.chunk_type == "mixed")
    assert mixed.metadata.image_path == "/tmp/page_001.png"
    assert mixed.metadata.page_number == 1


def test_table_page_with_real_figure_dual_indexes() -> None:
    """A table page that also carries a figure gets a table chunk and a mixed chunk."""
    table_md = "## Specs\n\n| Param | Value |\n|---|---|\n| diameter | 20 |\n| weight | 100 |\n"
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=table_md,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                image_count=2,
                largest_image_area_ratio=0.25,
                total_image_area_ratio=0.27,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert "table" in types
    assert "mixed" in types
    assert types.count("table") == 1
    assert types.count("mixed") == 1


def test_small_product_photo_with_pictograms_triggers_mixed() -> None:
    """A small product photo next to labelled pictograms is enough for a mixed chunk."""
    text = "## Datasheet\n\nForce de traction max. 60 daN\n" + ("Le câble est résistant. " * 50)
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=text,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                image_count=8,
                largest_image_area_ratio=0.046,
                total_image_area_ratio=0.068,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert types.count("mixed") == 1, (
        f"page with small product photo should dual-index, got types={types}"
    )


def test_logo_only_page_does_not_trigger_mixed() -> None:
    """A page whose only picture is a header logo gets no mixed chunk."""
    text = "## Specs\n\n" + ("Caractéristiques techniques. " * 100)
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=text,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                image_count=1,
                largest_image_area_ratio=0.015,
                total_image_area_ratio=0.015,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert "mixed" not in types, f"logo-only page should not dual-index, got {types}"


def test_table_aware_splitter_isolates_table_inside_prose() -> None:
    """A page with a title, a table and a footnote gives a table chunk and text chunks."""
    page_text = (
        "## Wetterschutzhose\n\n"
        "Maßtabelle | measurement table\n\n"
        "| Größe | XS | S | M | L |\n"
        "|---|---|---|---|---|\n"
        "| Bundumfang | 82 | 90 | 98 | 108 |\n"
        "| Hüftumfang | 102 | 110 | 118 | 126 |\n\n"
        "Alle Angaben können innerhalb handelsüblicher Toleranzen variieren.\n"
        "All measurements may vary within usual tolerance limits.\n"
    )
    parsed = _make_parsed([ParsedPage(page_number=2, text=page_text, has_images=False)])
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert "table" in types, f"table chunk not emitted, got: {types}"
    assert "text" in types, f"prose chunk(s) not emitted, got: {types}"
    table_chunk = next(c for c in chunks if c.metadata.chunk_type == "table")
    assert "Bundumfang" in table_chunk.text
    assert "82" in table_chunk.text  # value preserved
    # Prose chunk should carry the title or the tolerance note, not the table rows.
    text_chunks = [c for c in chunks if c.metadata.chunk_type == "text"]
    joined_prose = "\n".join(c.text for c in text_chunks)
    assert "Wetterschutzhose" in joined_prose or "Toleranzen" in joined_prose


def test_table_block_kept_whole_under_table_chunk() -> None:
    """A small table stays whole in one table chunk."""
    table_md = "## Specs\n\n| Param | Value |\n|---|---|\n| diameter | 20.09 mm |\n| weight | 669 kg/km |\n"
    parsed = _make_parsed([ParsedPage(page_number=1, text=table_md, has_images=False)])
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    types = [c.metadata.chunk_type for c in chunks]
    assert "table" in types
    table_chunk = next(c for c in chunks if c.metadata.chunk_type == "table")
    assert "20.09" in table_chunk.text
    assert "diameter" in table_chunk.text
    assert "weight" in table_chunk.text  # all rows kept together


def test_text_page_splits_when_long() -> None:
    """A long prose page should produce multiple text chunks within budget."""
    long_text = "## Intro\n\n" + ("This is a sentence that adds tokens. " * 400)
    parsed = _make_parsed([ParsedPage(page_number=1, text=long_text, has_images=False)])
    chunks = chunk_document(parsed, ingestion_id="test", doc_meta=_meta())
    assert len(chunks) >= 2
    assert all(c.metadata.chunk_type == "text" for c in chunks)
    assert all(c.metadata.token_count <= 1200 for c in chunks)


def test_chunk_ids_are_deterministic() -> None:
    page = ParsedPage(page_number=1, text="hello world", has_images=False)
    parsed = _make_parsed([page])
    a = chunk_document(parsed, ingestion_id="run-a", doc_meta=_meta())
    b = chunk_document(parsed, ingestion_id="run-b", doc_meta=_meta())
    assert a[0].metadata.chunk_id == b[0].metadata.chunk_id


def test_metadata_carries_language_and_filename() -> None:
    parsed = _make_parsed(
        [ParsedPage(page_number=1, text="Caractéristiques techniques.", has_images=False)],
        lang="fr",
    )
    chunks = chunk_document(parsed, ingestion_id="run-x", doc_meta=_meta())
    assert chunks
    md = chunks[0].metadata
    assert md.language == "fr"
    assert md.document_filename == "fake.pdf"
    assert md.ingestion_id == "run-x"
    assert isinstance(md, type(chunks[0].metadata))
    assert isinstance(chunks[0], Chunk)


# --- Document file name ---


def test_given_filename_wins_over_parsed_path() -> None:
    """The parsed file may be a temporary copy; the given name is the one kept."""
    parsed = ParsedDocument(
        source_path=Path("/tmp/ingest-xyz/source.pdf"),
        markdown="Caractéristiques techniques.",
        pages=[ParsedPage(page_number=1, text="Caractéristiques techniques.", has_images=False)],
        metadata=ParsedMetadata(title="source", language_detected="fr", total_pages=1),
    )
    chunks = chunk_document(
        parsed, ingestion_id="run-w", doc_meta=_meta(filename="04-drawing-2023-0184.pdf")
    )
    assert chunks
    assert chunks[0].metadata.document_filename == "04-drawing-2023-0184.pdf"


def test_parsed_path_name_is_the_fallback_filename() -> None:
    parsed = _make_parsed([ParsedPage(page_number=1, text="Texte.", has_images=False)])
    chunks = chunk_document(parsed, ingestion_id="run-m", doc_meta=_meta())
    assert chunks
    assert chunks[0].metadata.document_filename == "fake.pdf"


def test_given_filename_reaches_the_indexed_text() -> None:
    """The name is part of the text that is embedded, indexed and reranked."""
    parsed = ParsedDocument(
        source_path=Path("/tmp/ingest-xyz/source.pdf"),
        markdown="<!-- image -->",
        pages=[
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                has_images=True,
                image_count=1,
                largest_image_area_ratio=0.9,
                total_image_area_ratio=0.9,
            )
        ],
        metadata=ParsedMetadata(title="source", language_detected="fr", total_pages=1),
    )
    chunks = chunk_document(
        parsed, ingestion_id="run-v", doc_meta=_meta(filename="04-drawing-2023-0184.pdf")
    )
    assert chunks
    indexed = embedding_text(chunks[0])
    assert "File: 04-drawing-2023-0184.pdf" in indexed
    assert "source.pdf" not in indexed


def test_doc_meta_propagates_to_every_chunk() -> None:
    """The document's identity and language are stamped onto each extract."""
    long_text = "## Intro\n\n" + ("Une phrase qui ajoute des tokens. " * 400)
    parsed = _make_parsed([ParsedPage(page_number=1, text=long_text, has_images=False)], lang="en")
    meta = DocumentMeta(
        document_id="quotes-2025-001-quote-v1",
        doc_slug="quotes-2025-001-quote-v1",
        filename="quote-v1.pdf",
        file_path="quotes/2025-001/quote-v1.pdf",
        language="fr",
    )
    chunks = chunk_document(parsed, ingestion_id="run-meta", doc_meta=meta)
    assert len(chunks) >= 2
    for c in chunks:
        md = c.metadata
        assert md.document_id == "quotes-2025-001-quote-v1"
        assert md.chunk_id.startswith("quotes-2025-001-quote-v1-p001-c")
        assert md.doc_slug == meta.doc_slug
        assert md.document_filename == "quote-v1.pdf"
        assert md.file_path == "quotes/2025-001/quote-v1.pdf"
        # The language given for the document wins over per-page detection.
        assert md.language == "fr"


def test_chunk_document_requires_doc_meta() -> None:
    """``doc_meta`` is a mandatory keyword argument."""
    parsed = _make_parsed(
        [ParsedPage(page_number=1, text="Caractéristiques techniques.", has_images=False)]
    )
    with pytest.raises(TypeError):
        chunk_document(parsed, ingestion_id="run")


def test_chunk_document_needs_only_the_identity_fields() -> None:
    parsed = _make_parsed(
        [ParsedPage(page_number=1, text="Caractéristiques techniques.", has_images=False)]
    )
    chunks = chunk_document(parsed, ingestion_id="run", doc_meta=_meta())
    md = chunks[0].metadata
    assert md.document_id == "test-doc-id"
    assert md.doc_slug == "test-doc-slug"


@pytest.mark.parametrize("text", ["", "   ", "\n\n"])
def test_empty_text_page_yields_no_chunks(text: str) -> None:
    parsed = _make_parsed([ParsedPage(page_number=1, text=text, has_images=False)])
    assert chunk_document(parsed, ingestion_id="test", doc_meta=_meta()) == []


# --- Indexed text ---


def _drawing_meta() -> DocumentMeta:
    return DocumentMeta(
        document_id="drawings-housing-d-2024-0142",
        doc_slug="drawings-housing-d-2024-0142",
        filename="housing-D-2024-0142.pdf",
        file_path="drawings/housing-D-2024-0142.pdf",
        language="fr",
    )


def test_build_visual_header_is_metadata_driven() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.85,
            )
        ]
    )
    chunk = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]
    header = build_visual_header(chunk.metadata)
    # The file name gives dense search, keyword search and the reranker an
    # anchor for an extract that has no text of its own.
    assert header == "File: housing-D-2024-0142.pdf"


def test_embedding_text_enriches_image_page_and_drops_placeholder() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.85,
            )
        ]
    )
    chunk = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]
    assert chunk.metadata.chunk_type == "image_page"
    et = embedding_text(chunk)
    # Docling's placeholder is gone; metadata header is in.
    assert "<!-- image -->" not in et
    assert "D-2024-0142" in et
    # The chunk text itself is untouched.
    assert chunk.text == "<!-- image -->"


def test_embedding_text_folds_in_vision_description() -> None:
    """A vision description on a visual chunk lands in the indexed text."""
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.85,
            )
        ]
    )
    chunk = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]
    chunk.metadata.vision_description = (
        "Cotes principales : 22.000 +0.010/-0.010 ; tolérance Ra 0.4. Matière titane Ti-6Al-4V ELI."
    )
    et = embedding_text(chunk)
    assert "D-2024-0142" in et  # header still present
    assert "22.000 +0.010/-0.010" in et  # Vision content folded in
    assert "Ti-6Al-4V" in et
    assert "<!-- image -->" not in et
    # A text chunk ignores the vision description; being short, it still gets
    # the document header.
    chunk.metadata.chunk_type = "text"
    enriched = embedding_text(chunk)
    assert "22.000 +0.010/-0.010" not in enriched
    assert "D-2024-0142" in enriched


def test_embedding_text_keeps_mixed_body_after_header() -> None:
    # A figure-bearing page needs > IMAGE_PAGE_TEXT_THRESHOLD_CHARS of prose so
    # it is NOT collapsed to image_page but emits text + a supplementary mixed.
    body = "<!-- image -->\n\n## Rapport de contrôle\n\nCote 12.0 mm tolérance ±0.05. " + (
        "Mesure relevée conforme au plan de définition. " * 12
    )
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=body,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.30,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())
    mixed = next(c for c in chunks if c.metadata.chunk_type == "mixed")
    et = embedding_text(mixed)
    assert "D-2024-0142" in et  # header
    assert "Cote 12.0 mm" in et  # body preserved
    assert "<!-- image -->" not in et


def test_embedding_text_is_identity_for_long_text_chunks() -> None:
    """A long text chunk is indexed as it is, without the document header."""
    long_text = (
        "Section technique sans image. La présente notice décrit le mode "
        "opératoire complet, les contrôles intermédiaires, les moyens de mesure "
        "associés et les critères d'acceptation retenus pour chaque phase de la "
        "gamme, ainsi que les enregistrements à produire en fin de série."
    )
    assert len(long_text) >= 200
    parsed = _make_parsed([ParsedPage(page_number=1, text=long_text, has_images=False)])
    chunk = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]
    assert chunk.metadata.chunk_type == "text"
    assert embedding_text(chunk) == chunk.text


def test_embedding_text_adds_header_to_short_fragments() -> None:
    """A short fragment, such as a totals line, is indexed with the document header."""
    block = "| 47'127.50 | TVA 8.1% | 3'817.33 | Total TTC | 50'944.83 |"
    assert len(block) < 200
    parsed = _make_parsed([ParsedPage(page_number=1, text=block, has_images=False)])
    chunk = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]
    assert chunk.metadata.chunk_type == "text"

    enriched = embedding_text(chunk)
    assert block in enriched, "the original text must never be lost"
    assert "D-2024-0142" in enriched, "the document must become searchable"


def test_embedding_text_never_returns_a_header_alone() -> None:
    """A chunk without text is not indexed under its document header alone."""
    parsed = _make_parsed([ParsedPage(page_number=1, text="   ", has_images=False)])
    chunks = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())
    assert chunks == [], "a blank page gives no extract, so no header is indexed alone"


def test_visual_chunks_always_have_a_real_page_number() -> None:
    """Every visual chunk carries a page number a citation can point to."""
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="<!-- image -->",
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.85,
            )
        ]
    )
    chunks = chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())
    assert chunks
    for chunk in chunks:
        assert chunk.metadata.page_number >= 1


# --- Sections ---


def test_a_table_inherits_the_section_that_introduces_it() -> None:
    page_text = (
        "## Cotes fonctionnelles\n"
        "\n"
        "Les cotes ci-dessous sont critiques.\n"
        "\n"
        "| Cote | Valeur |\n"
        "| --- | --- |\n"
        "| Ø ext | 12.0 |\n"
        "\n"
        "## Matière\n"
        "\n"
        "Inox 316L.\n"
    )
    chunks = chunk_document(
        _make_parsed([ParsedPage(page_number=1, text=page_text, has_images=False)]),
        doc_meta=_meta(),
    )

    table = [c for c in chunks if c.metadata.chunk_type == "table"]
    assert len(table) == 1
    assert table[0].metadata.section_path == ["Cotes fonctionnelles"]


def test_a_heading_after_content_titles_the_next_chunk_not_this_one() -> None:
    """A heading at the end of a chunk does not name it; it names what follows.

    The page holds no table on purpose: a table would put the heading at the
    start of its own segment and the case would not occur.
    """
    chunks = chunk_document(
        _make_parsed(
            [
                ParsedPage(
                    page_number=1,
                    text="Le diamètre est de 12 mm.\n\n## Matière\n",
                    has_images=False,
                ),
                ParsedPage(page_number=2, text="Inox 316L, passivé.\n", has_images=False),
            ]
        ),
        doc_meta=_meta(),
    )

    page_one = [c for c in chunks if c.metadata.page_number == 1]
    page_two = [c for c in chunks if c.metadata.page_number == 2]
    assert page_one and page_two

    assert page_one[0].metadata.section_path == []
    assert page_two[0].metadata.section_path == ["Matière"]


def test_a_section_stays_in_force_on_the_following_page() -> None:
    """A page that starts in the middle of a section inherits it."""
    chunks = chunk_document(
        _make_parsed(
            [
                ParsedPage(
                    page_number=1,
                    text="# Spécifications\n\n## Cotes\n\nLe diamètre est de 12 mm.\n",
                    has_images=False,
                ),
                ParsedPage(
                    page_number=2,
                    text="La tolérance est de ±0.05 mm.\n",
                    has_images=False,
                ),
            ]
        ),
        doc_meta=_meta(),
    )

    page_two = [c for c in chunks if c.metadata.page_number == 2]
    assert page_two, "page 2 must produce at least one chunk"
    for chunk in page_two:
        assert chunk.metadata.section_path == ["Spécifications", "Cotes"]


def test_section_path_pops_back_to_the_right_level() -> None:
    """``##`` closes the previous ``##`` and its children, not the ``#``."""
    from atlas_rag.ingestion.chunker import SectionTracker

    tracker = SectionTracker()
    tracker.push(1, "Spécifications")
    tracker.push(2, "Cotes")
    tracker.push(3, "Tolérances")
    assert tracker.path == ["Spécifications", "Cotes", "Tolérances"]

    tracker.push(2, "Matière")
    assert tracker.path == ["Spécifications", "Matière"]

    tracker.push(1, "Annexes")
    assert tracker.path == ["Annexes"]


def test_a_document_without_headings_has_no_section() -> None:
    chunks = chunk_document(
        _make_parsed(
            [ParsedPage(page_number=1, text="Le diamètre est de 12 mm.\n", has_images=False)]
        ),
        doc_meta=_meta(),
    )
    assert chunks
    for chunk in chunks:
        assert chunk.metadata.section_path == []


# --- Image fallback ---


def test_fallback_makes_a_chunk_of_a_page_without_text_or_picture() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text="",
                image_path=Path("/tmp/page_001.png"),
                has_images=False,
                total_image_area_ratio=0.0,
            )
        ]
    )
    # Normal chunking produces nothing on this page.
    assert chunk_document(parsed, doc_meta=_meta()) == []

    chunks = chunk_document_as_images(parsed, doc_meta=_meta())

    assert len(chunks) == 1
    assert chunks[0].metadata.chunk_type == "image_page"
    assert chunks[0].metadata.image_path == "/tmp/page_001.png"
    assert chunks[0].metadata.page_number == 1


def test_fallback_returns_nothing_without_a_page_image() -> None:
    """With no page image the fallback returns an empty list and does not raise."""
    parsed = _make_parsed([ParsedPage(page_number=1, text="", image_path=None, has_images=False)])

    assert chunk_document_as_images(parsed, doc_meta=_meta()) == []


def test_fallback_is_bounded_by_max_pages() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=n,
                text="",
                image_path=Path(f"/tmp/page_{n:03d}.png"),
                has_images=False,
            )
            for n in range(1, 6)
        ]
    )

    chunks = chunk_document_as_images(parsed, doc_meta=_meta(), max_pages=2)

    assert len(chunks) == 2
    assert [c.metadata.page_number for c in chunks] == [1, 2]


def test_fallback_with_max_pages_zero_returns_nothing() -> None:
    parsed = _make_parsed(
        [ParsedPage(page_number=1, text="", image_path=Path("/tmp/page_001.png"))]
    )

    assert chunk_document_as_images(parsed, doc_meta=_meta(), max_pages=0) == []


def test_fallback_keeps_only_pages_with_an_image() -> None:
    parsed = _make_parsed(
        [
            ParsedPage(page_number=1, text="", image_path=Path("/tmp/page_001.png")),
            ParsedPage(page_number=2, text="", image_path=None),
            ParsedPage(page_number=3, text="", image_path=Path("/tmp/page_003.png")),
        ]
    )

    chunks = chunk_document_as_images(parsed, doc_meta=_meta())

    assert [c.metadata.page_number for c in chunks] == [1, 3]


# --- What is served: never a model's reading ---


def _visual_chunk(text: str) -> Chunk:
    parsed = _make_parsed(
        [
            ParsedPage(
                page_number=1,
                text=text,
                image_path=Path("/tmp/page_001.png"),
                has_images=True,
                total_image_area_ratio=0.85,
            )
        ]
    )
    return chunk_document(parsed, ingestion_id="run", doc_meta=_drawing_meta())[0]


def test_the_vision_description_is_indexed_and_not_served() -> None:
    chunk = _visual_chunk("<!-- image -->\n\nÉchelle 1:2")
    chunk.metadata.vision_description = "Relais K3 câblé sur la borne X1."
    assert "Relais K3" in embedding_text(chunk)
    served = served_text(chunk)
    assert "Relais K3" not in served
    assert "Échelle 1:2" in served, "the text read on the page is still served"
    assert "D-2024-0142" in served, "and so is the document header"


def test_a_described_page_without_text_serves_no_text() -> None:
    chunk = _visual_chunk("<!-- image -->")
    chunk.metadata.vision_description = "Relais K3 câblé sur la borne X1."
    assert served_text(chunk) == ""


def test_without_a_description_the_served_text_is_the_indexed_text() -> None:
    chunk = _visual_chunk("<!-- image -->\n\nÉchelle 1:2")
    assert served_text(chunk) == embedding_text(chunk)
