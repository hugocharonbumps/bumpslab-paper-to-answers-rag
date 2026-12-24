"""``.doc`` to ``.docx`` conversion with the real LibreOffice binary.

Skipped when ``soffice`` is not on the PATH. ``tests/unit/test_parser_doc.py``
covers the failure paths with a mocked ``subprocess.run``. The ``.doc`` file is
produced by LibreOffice itself from a generated ``.docx``.
"""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from atlas_rag.ingestion.parser import parse_doc_document

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(
    shutil.which("soffice") is None, reason="soffice (LibreOffice) is not on the PATH"
)


def _make_doc(tmp_path: Path) -> Path:
    """Build a ``.docx`` and convert it to ``.doc`` with LibreOffice.

    No table: a minimal ``python-docx`` table does not survive this round trip
    as a table Docling recognises.
    """
    from docx import Document

    doc = Document()
    doc.add_heading("Fiche de test", level=1)
    doc.add_paragraph("Tolérance générale ISO 2768-mK, matière 42CrMo4.")
    docx_path = tmp_path / "fixture.docx"
    doc.save(docx_path)

    subprocess.run(
        [
            "soffice",
            "--headless",
            "--norestore",
            "--convert-to",
            "doc",
            "--outdir",
            str(tmp_path),
            str(docx_path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    doc_path = tmp_path / "fixture.doc"
    assert doc_path.exists(), "the .doc file was not produced: did soffice run?"
    return doc_path


def test_real_doc_is_converted_then_read_by_docling(tmp_path: Path) -> None:
    doc_path = _make_doc(tmp_path)

    parsed = parse_doc_document(doc_path)

    # The original name is kept, not the temporary .docx.
    assert parsed.source_path == doc_path
    assert "Fiche de test" in parsed.markdown
    assert "42CrMo4" in parsed.markdown
