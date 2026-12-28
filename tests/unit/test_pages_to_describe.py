"""Which visual extracts are sent to the vision model."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 (used in a signature read at run time)

import pytest

from atlas_rag.config import Settings
from atlas_rag.ingestion import vision
from atlas_rag.ingestion.chunker import Chunk, ChunkMetadata
from atlas_rag.ingestion.pipeline import IngestReport, _describe_visual_pages, pages_to_describe
from atlas_rag.ingestion.vision import VisionError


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
            chunk_type=chunk_type,
            language="en",
            token_count=1,
            image_path=image,
            is_drawing=drawing,
            vision_description="already there" if described else None,
            created_at=now,
            updated_at=now,
            ingestion_id="test",
        ),
    )


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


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


# --- The vision stage of the pipeline ---


class _Reading:
    def to_embedding_text(self) -> str:
        return "a relay K3 and its terminals"


def test_the_vision_stage_describes_counts_and_survives_a_failed_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read: list[str] = []

    def describe(image_path: Path, _settings: Settings, **_kwargs: object) -> _Reading:
        read.append(image_path.name)
        if image_path.name == "broken.png":
            raise VisionError("the model returned an empty description")
        return _Reading()

    monkeypatch.setattr(vision, "describe_schema", describe)
    good, broken, beyond = (
        _chunk("image_page", "a", image="good.png"),
        _chunk("image_page", "bb", image="broken.png"),
        _chunk("image_page", "ccc", image="beyond.png"),
    )
    report = IngestReport(doc_slug="manual", filename="manual.pdf")
    _describe_visual_pages([good, broken, beyond], _settings(ingestion_vision_max_pages=2), report)

    assert sorted(read) == ["broken.png", "good.png"]
    assert good.metadata.vision_description == "a relay K3 and its terminals"
    assert broken.metadata.vision_description is None
    assert beyond.metadata.vision_description is None
    assert (report.vision_pages, report.vision_failures, report.vision_skipped) == (1, 1, 1)
    assert any("page 1: vision failed" in warning for warning in report.warnings)
    assert any("beyond the cap of 2" in warning for warning in report.warnings)


def test_the_vision_stage_calls_no_model_when_switched_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        vision, "describe_schema", lambda *_a, **_k: pytest.fail("must not be called")
    )
    chunk = _chunk("image_page", "a")
    report = IngestReport(doc_slug="manual", filename="manual.pdf")
    _describe_visual_pages([chunk], _settings(ingestion_vision_enabled=False), report)
    assert chunk.metadata.vision_description is None
    assert report.vision_pages == 0
