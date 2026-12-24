"""Standalone images (``.png``, ``.jpg``, ``.jpeg``).

An image becomes a single page with no text, fully covered by the image, which
the chunker turns into one ``image_page`` chunk, as it does for the same image
found on a PDF page.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atlas_rag.ingestion.chunker import DocumentMeta, chunk_document
from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    parse_document,
    parse_image_document,
)


def _png(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    from PIL import Image

    Image.new("RGB", size, color=(200, 30, 30)).save(path)
    return path


def _jpeg(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    from PIL import Image

    Image.new("RGB", size, color=(30, 200, 30)).save(path, format="JPEG")
    return path


def test_image_becomes_a_single_page_covered_by_the_image(tmp_path: Path) -> None:
    path = _png(tmp_path / "drawing.png")

    parsed = parse_image_document(path, image_out_dir=tmp_path / "renders")

    assert parsed.metadata.total_pages == 1
    assert len(parsed.pages) == 1
    page = parsed.pages[0]
    assert page.text == ""
    assert page.has_images is True
    assert page.total_image_area_ratio == 1.0
    assert page.image_path is not None
    assert page.image_path.exists()
    assert parsed.source_path == path


def test_no_file_is_written_without_an_output_directory(tmp_path: Path) -> None:
    path = _png(tmp_path / "drawing.png")

    parsed = parse_image_document(path, image_out_dir=None)

    assert parsed.pages[0].image_path is None


def test_missing_image_raises(tmp_path: Path) -> None:
    with pytest.raises(ParserError, match="File not found"):
        parse_image_document(tmp_path / "never-written.png")


def test_unreadable_image_raises(tmp_path: Path) -> None:
    fake = tmp_path / "fake.png"
    fake.write_bytes(b"not an image at all")

    with pytest.raises(ParserError, match="unreadable image"):
        parse_image_document(fake)


@pytest.mark.parametrize("suffix", [".png", ".jpg", ".jpeg"])
def test_parse_document_routes_images_to_parse_image_document(
    tmp_path: Path, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = ParsedDocument(
        source_path=Path("/tmp/x"),
        markdown="",
        pages=[ParsedPage(page_number=1, text="")],
        metadata=ParsedMetadata(total_pages=1),
    )
    calls: list[Path] = []
    monkeypatch.setattr(
        "atlas_rag.ingestion.parser.parse_image_document",
        lambda p, image_out_dir=None: calls.append(p) or stub,  # noqa: ARG005
    )
    path = tmp_path / f"x{suffix}"
    path.write_bytes(b"anything, the parser is replaced")

    parse_document(path)

    assert calls == [path]


def test_standalone_image_is_chunked_as_an_image_page(tmp_path: Path) -> None:
    path = _jpeg(tmp_path / "photo.jpg")
    parsed = parse_image_document(path, image_out_dir=tmp_path / "renders")
    doc_meta = DocumentMeta(document_id="doc-image", doc_slug="doc-image", filename="photo.jpg")

    chunks = chunk_document(parsed, doc_meta=doc_meta)

    assert len(chunks) == 1
    assert chunks[0].metadata.chunk_type == "image_page"
    assert chunks[0].metadata.image_path is not None
