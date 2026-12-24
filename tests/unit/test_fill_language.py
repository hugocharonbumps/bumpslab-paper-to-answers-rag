"""Language of a document whose only text comes from the vision stage."""

from __future__ import annotations

from datetime import UTC, datetime

from atlas_rag.ingestion.chunker import Chunk, ChunkMetadata, fill_language


def _chunk(
    text: str, *, language: str | None = None, visual: bool = True, description: str | None = None
) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id="c1",
            document_id="d1",
            document_filename="plan.pdf",
            doc_slug="d1",
            page_number=1,
            chunk_type="image_page" if visual else "text",
            language=language,
            vision_description=description,
            char_count=len(text),
            token_count=max(1, len(text) // 4),
            created_at=now,
            updated_at=now,
            ingestion_id="i1",
        ),
    )


def test_language_is_read_from_the_vision_description() -> None:
    chunks = [
        _chunk(
            "",
            description=(
                "Plan technique d'un transformateur de distribution. Il présente trois "
                "vues cotées et une nomenclature des composants principaux."
            ),
        )
    ]
    assert fill_language(chunks) == "fr"
    assert chunks[0].metadata.language == "fr"


def test_a_language_already_set_is_never_overwritten() -> None:
    chunks = [
        _chunk("Technische Daten des Verteilungstransformators.", language="de"),
        _chunk("Seite 2", language="de"),
    ]
    assert fill_language(chunks) is None
    assert [c.metadata.language for c in chunks] == ["de", "de"]


def test_a_partly_filled_document_is_left_alone() -> None:
    """One chunk with a language is enough: nothing is detected for the others."""
    chunks = [_chunk("Fiche technique du câble.", language="fr"), _chunk("", description="")]
    assert fill_language(chunks) is None
    assert chunks[1].metadata.language is None


def test_no_text_gives_no_language() -> None:
    chunks = [_chunk("")]
    assert fill_language(chunks) is None
    assert chunks[0].metadata.language is None


def test_language_is_set_on_every_chunk_of_the_document() -> None:
    chunks = [
        _chunk("", description="Schéma de raccordement du tableau basse tension."),
        _chunk(""),
        _chunk(""),
    ]
    assert fill_language(chunks) == "fr"
    assert all(c.metadata.language == "fr" for c in chunks)


def test_an_empty_list_does_not_raise() -> None:
    assert fill_language([]) is None


def test_a_few_words_are_not_enough_to_name_a_language() -> None:
    """Under 40 characters nothing is detected; just above, a language is."""
    chunks = [_chunk("Seite 2")]
    assert fill_language(chunks) is None
    assert chunks[0].metadata.language is None

    enough = [_chunk("Fiche technique du cable moyenne tension pour reseau enterre.")]
    assert fill_language(enough) == "fr"
