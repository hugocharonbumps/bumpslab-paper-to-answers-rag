"""``.doc`` files: LibreOffice conversion, then Docling.

``soffice`` is mocked here. The real binary is exercised in
``tests/integration/test_parse_doc_document_libreoffice.py``, skipped when it
is not installed. These tests cover the failure paths: a missing, slow or
failing ``soffice`` must raise, never index an empty document.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    parse_doc_document,
    parse_document,
)

_OLE2_BYTES = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1anything"


def _doc(tmp_path: Path, name: str = "x.doc") -> Path:
    path = tmp_path / name
    path.write_bytes(_OLE2_BYTES)
    return path


def test_missing_soffice_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _doc(tmp_path)

    def _run(*_a: Any, **_kw: Any) -> Any:
        raise FileNotFoundError("soffice")

    monkeypatch.setattr("subprocess.run", _run)

    with pytest.raises(ParserError, match="LibreOffice"):
        parse_doc_document(path)


def test_soffice_timeout_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _doc(tmp_path)

    def _run(*_a: Any, **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd="soffice", timeout=kw.get("timeout", 60))

    monkeypatch.setattr("subprocess.run", _run)

    with pytest.raises(ParserError, match="timed out"):
        parse_doc_document(path)


def test_nonzero_exit_code_raises_with_the_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _doc(tmp_path)

    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd, returncode=1, stdout="", stderr="source file could not be loaded"
        )

    monkeypatch.setattr("subprocess.run", _run)

    with pytest.raises(ParserError, match="source file could not be loaded"):
        parse_doc_document(path)


def test_zero_exit_code_without_output_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``soffice`` can exit 0 without writing anything: the output file decides."""
    path = _doc(tmp_path)

    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", _run)

    with pytest.raises(ParserError, match="failed"):
        parse_doc_document(path)


def test_missing_doc_raises(tmp_path: Path) -> None:
    with pytest.raises(ParserError, match="File not found"):
        parse_doc_document(tmp_path / "never-written.doc")


def test_converted_file_goes_to_docling_and_keeps_the_original_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _doc(tmp_path, "letter97.doc")

    captured_docx_path: list[Path] = []

    def _run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        outdir = Path(cmd[cmd.index("--outdir") + 1])
        docx_path = outdir / "letter97.docx"
        docx_path.write_bytes(b"anything, parse_office_document is replaced")
        captured_docx_path.append(docx_path)
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", _run)

    def _fake_office(docx_path: Path) -> ParsedDocument:
        assert docx_path == captured_docx_path[0]
        return ParsedDocument(
            source_path=docx_path,
            markdown="Tolérance générale ISO 2768-mK.",
            pages=[ParsedPage(page_number=1, text="Tolérance générale ISO 2768-mK.")],
            metadata=ParsedMetadata(total_pages=1, table_count=0),
        )

    monkeypatch.setattr("atlas_rag.ingestion.parser.parse_office_document", _fake_office)

    parsed = parse_doc_document(path)

    assert parsed.source_path == path, "the temporary .docx must not leak into the result"
    assert "2768" in parsed.markdown


def test_parse_document_routes_doc_to_parse_doc_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = ParsedDocument(
        source_path=Path("/tmp/x"),
        markdown="",
        pages=[ParsedPage(page_number=1, text="")],
        metadata=ParsedMetadata(total_pages=1),
    )
    calls: list[Path] = []
    monkeypatch.setattr(
        "atlas_rag.ingestion.parser.parse_doc_document",
        lambda p: calls.append(p) or stub,
    )
    path = tmp_path / "x.doc"
    path.write_bytes(b"anything, the parser is replaced")

    parse_document(path)

    assert calls == [path]
