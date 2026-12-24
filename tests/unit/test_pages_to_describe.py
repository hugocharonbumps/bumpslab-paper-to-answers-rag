"""Which visual extracts are sent to the vision model."""

from __future__ import annotations

from datetime import UTC, datetime

from atlas_rag.config import Settings
from atlas_rag.ingestion.chunker import Chunk, ChunkMetadata
from atlas_rag.ingestion.pipeline import pages_to_describe


def _chunk(
    chunk_type: str,
    text: str = "",
    *,
    image: str | None = "page.png",
    drawing: bool = False,
    described: bool = False,
) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=f"{chunk_type}-{len(text)}-{drawing}",
            document_id="doc",
            document_filename="manual.pdf",
            page_number=1,
            chunk_type=chunk_type,  # type: ignore[arg-type]
            language="en",
            char_count=len(text),
            token_count=1,
            has_image=image is not None,
            image_path=image,
            is_drawing=drawing,
            vision_description="already there" if described else None,
            created_at=now,
            updated_at=now,
            ingestion_id="test",
        ),
    )


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_a_figure_inside_a_page_of_text_is_described_by_default() -> None:
    page = _chunk("mixed", "x" * 5000)
    assert pages_to_describe([page], _settings()) == [page]


def test_only_visual_extracts_with_an_image_and_no_description_are_sent() -> None:
    chunks = [
        _chunk("text", "plain text"),
        _chunk("table", "a | b"),
        _chunk("image_page", image=None),
        _chunk("mixed", described=True),
    ]
    assert pages_to_describe(chunks, _settings()) == []


def test_a_text_limit_spares_the_pages_that_reach_it() -> None:
    short, long = _chunk("mixed", "x" * 499), _chunk("mixed", "x" * 500)
    assert pages_to_describe([short, long], _settings(ingestion_vision_max_text_chars=500)) == [
        short
    ]


def test_a_drawing_is_described_whatever_the_text_limit() -> None:
    drawing = _chunk("image_page", "x" * 5000, drawing=True)
    limited = _settings(ingestion_vision_max_text_chars=500)
    assert pages_to_describe([drawing], limited) == [drawing]
    without = _settings(ingestion_vision_max_text_chars=500, ingestion_vision_drawings=False)
    assert pages_to_describe([drawing], without) == []
