"""PDF engine selection, and the MinerU adapter on the output format it reads."""

from __future__ import annotations

import json
import stat
import zipfile
from pathlib import Path

import pytest

from atlas_rag.ingestion import isolated_parse, mineru_engine, parser, text_layer
from atlas_rag.ingestion.mineru_engine import pages_from_structured, parse_pdf_mineru
from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    parse_document,
    parse_pdf,
    pdf_engine_names,
    register_pdf_engine,
)

_PDF = Path(__file__).parent.parent / "fixtures/workshop-order.pdf"

# Shaped like the `structured_content.json` of MinerU 4.4.6: 0-based
# `page_idx`, bbox in page fractions, tables as Markdown.
_STRUCTURED = {
    "pages": [
        {
            "page_idx": 0,
            "blocks": [
                {
                    "type": "paragraph_title",
                    "bbox": [0.0, 0.0, 0.5, 0.1],
                    "level": 2,
                    "content": "Commande atelier",
                },
                {"type": "text", "bbox": [0.0, 0.1, 0.5, 0.2], "content": "Client : ACME SA"},
                {
                    "type": "table",
                    "bbox": [0.0, 0.2, 1.0, 0.9],
                    "content": "| Désignation | Qté |\n| --- | --- |\n| Vis CHC | 1000 |",
                },
                {"type": "page_number", "bbox": [0.9, 0.95, 1.0, 1.0], "content": "Page 1/3"},
            ],
        },
        {
            "page_idx": 2,
            "blocks": [
                {"type": "image", "bbox": [0.1, 0.1, 0.6, 0.9], "content": {"path": "x.webp"}},
                {"type": "footer", "bbox": [0.0, 0.95, 1.0, 1.0], "content": "ACME SA"},
            ],
        },
    ],
    "metadata": {"producer": {"name": "mineru", "version": "4.4.6"}, "document": {"page_count": 3}},
    "extensions": {"mineru": {"tier": "standard"}},
}


@pytest.fixture(autouse=True)
def _no_text_layer_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the text-layer check out: left on, it would run a real OCR here."""
    monkeypatch.setattr(text_layer, "read_text_layer", lambda _path: {})


def _fake_mineru(folder: Path, structured: object = _STRUCTURED, *, exit_code: int = 0) -> Path:
    """A stand-in `mineru-kit` that writes the zip the real one writes."""
    payload = folder / "payload.json"
    payload.write_text(json.dumps(structured))
    script = folder / "mineru-kit"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import sys, zipfile\n"
        f"if {exit_code}:\n"
        "    sys.stderr.write('model download failed')\n"
        f"    sys.exit({exit_code})\n"
        "out = sys.argv[sys.argv.index('-o') + 1]\n"
        "with zipfile.ZipFile(out, 'w') as z:\n"
        f"    z.write({str(payload)!r}, 'structured_content.json')\n"
        "    z.writestr('markdown.md', 'ignored')\n"
        f"open({str(folder / 'argv.txt')!r}, 'w').write(' '.join(sys.argv[1:]))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_pages_are_one_based_and_complete() -> None:
    pages = pages_from_structured(_STRUCTURED)
    assert [p.page_number for p in pages] == [1, 2, 3]
    assert pages[1].text == ""  # page 2: MinerU returned no block, the page still exists


def test_title_text_and_table_are_kept_furniture_is_dropped() -> None:
    first = pages_from_structured(_STRUCTURED)[0]
    assert first.text.startswith("## Commande atelier\n\nClient : ACME SA\n\n| Désignation")
    assert "Page 1/3" not in first.text
    assert first.has_tables is True
    assert first.has_images is False


def test_picture_area_is_read_from_the_fractional_bbox() -> None:
    third = pages_from_structured(_STRUCTURED)[2]
    assert third.has_images is True
    assert third.image_count == 1
    assert third.largest_image_area_ratio == pytest.approx(0.4)
    assert third.text == ""  # a footer and a picture with non-text content


def test_mineru_engine_end_to_end_with_a_stand_in_command(tmp_path: Path) -> None:
    script = _fake_mineru(tmp_path)
    images = tmp_path / "images"
    parsed = parse_pdf_mineru(_PDF, images, executable=str(script), tier="basic")

    assert (tmp_path / "argv.txt").read_text().endswith("-f zip --tier basic")
    assert parsed.metadata.total_pages == 3
    assert parsed.metadata.table_count == 1
    assert "| Vis CHC | 1000 |" in parsed.markdown
    # Page images come from the source PDF, named like the Docling path names them.
    assert parsed.pages[0].image_path == images / "page_001.png"
    assert parsed.pages[0].image_path.exists()
    # Geometry is read from the source PDF whatever the engine.
    assert parsed.pages[0].page_object_count > 0


def test_engine_is_chosen_by_name_through_parse_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(mineru_engine.ENV_EXECUTABLE, str(_fake_mineru(tmp_path)))
    parsed = parse_document(_PDF, pdf_engine="mineru")
    assert parsed.pages[0].text.startswith("## Commande atelier")
    assert parsed.pages[0].image_path is None


def test_missing_mineru_says_how_to_install_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(mineru_engine.ENV_EXECUTABLE, "/nonexistent/mineru-kit")
    with pytest.raises(ParserError, match="uv pip install"):
        parse_pdf(_PDF, engine="mineru")


def test_a_failing_mineru_is_a_parser_error_with_its_message(tmp_path: Path) -> None:
    script = _fake_mineru(tmp_path, exit_code=3)
    with pytest.raises(ParserError, match=r"exit 3.*model download failed"):
        parse_pdf_mineru(_PDF, executable=str(script))


def test_output_without_structured_content_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "mineru-kit"
    script.write_text(
        "#!/usr/bin/env python3\nimport sys, zipfile\n"
        "with zipfile.ZipFile(sys.argv[sys.argv.index('-o') + 1], 'w') as z:\n"
        "    z.writestr('markdown.md', 'x')\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    with pytest.raises(ParserError, match=r"structured_content\.json"):
        parse_pdf_mineru(_PDF, executable=str(script))


def test_unknown_engine_lists_the_available_ones() -> None:
    with pytest.raises(ParserError, match=r"unknown PDF engine 'tesseract'.*docling.*mineru"):
        parse_pdf(_PDF, engine="tesseract")


def test_a_third_party_engine_can_be_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parser, "_PDF_ENGINES", {})
    seen: list[Path] = []

    def engine(path: Path, image_out_dir: Path | None) -> ParsedDocument:
        assert image_out_dir is None
        seen.append(path)
        return ParsedDocument(
            source_path=path,
            markdown="x",
            pages=[ParsedPage(page_number=1, text="x")],
            metadata=ParsedMetadata(total_pages=1),
        )

    register_pdf_engine("custom", engine)
    assert "custom" in pdf_engine_names()
    assert parse_document(_PDF, pdf_engine="custom").markdown == "x"
    assert seen == [_PDF]


def test_default_engine_is_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[Path] = []

    def docling(path: Path, image_out_dir: Path | None = None) -> None:
        assert image_out_dir is None
        called.append(path)

    monkeypatch.setattr(parser, "_parse_pdf_docling", docling)
    parse_pdf(_PDF, check_text_layer=False)
    assert called == [_PDF]


def test_the_isolated_child_receives_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(mineru_engine.ENV_EXECUTABLE, str(_fake_mineru(tmp_path)))
    source = tmp_path / "doc.pdf"
    source.write_bytes(_PDF.read_bytes())
    parsed = isolated_parse.parse_document_isolated(
        source, pdf_engine="mineru", check_text_layer=False
    )
    assert parsed.pages[0].text.startswith("## Commande atelier")


def test_zip_is_read_without_extracting(tmp_path: Path) -> None:
    """A hostile member name must not be written anywhere."""
    script = tmp_path / "mineru-kit"
    script.write_text(
        "#!/usr/bin/env python3\nimport sys, zipfile, json\n"
        "with zipfile.ZipFile(sys.argv[sys.argv.index('-o') + 1], 'w') as z:\n"
        "    z.writestr('../../evil.txt', 'x')\n"
        "    z.writestr('structured_content.json', json.dumps({'pages': []}))\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    parsed = parse_pdf_mineru(_PDF, executable=str(script))
    assert parsed.metadata.parser_warnings == ["mineru_returned_no_page"]
    assert not (tmp_path.parent / "evil.txt").exists()
    assert zipfile.is_zipfile(script) is False


def test_the_text_layer_check_is_on_by_default_and_can_be_switched_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checked: list[Path] = []
    monkeypatch.setattr(
        text_layer, "verify_text_layer", lambda path, _parsed: checked.append(path) or []
    )

    def engine(path: Path, image_out_dir: Path | None) -> ParsedDocument:
        assert image_out_dir is None
        return ParsedDocument(
            source_path=path,
            markdown="x",
            pages=[ParsedPage(page_number=1, text="x")],
            metadata=ParsedMetadata(total_pages=1),
        )

    monkeypatch.setattr(parser, "_PDF_ENGINES", {"custom": engine})
    parse_document(_PDF, pdf_engine="custom")
    assert checked == [_PDF]
    parse_document(_PDF, pdf_engine="custom", check_text_layer=False)
    assert checked == [_PDF]


def test_the_isolated_child_is_told_to_skip_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    class Done:
        returncode = 1
        stderr = "stop"
        stdout = ""

    def spy(argv: list[str], **_kwargs: object) -> Done:
        seen.append(argv)
        return Done()

    monkeypatch.setattr(isolated_parse.subprocess, "run", spy)
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"x")
    for check in (True, False):
        with pytest.raises(ParserError):
            isolated_parse.parse_document_isolated(source, check_text_layer=check)
    assert "--no-text-layer-check" not in seen[0]
    assert seen[1][-1] == "--no-text-layer-check"
