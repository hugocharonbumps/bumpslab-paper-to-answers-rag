"""Parsing in a child process: the result crosses intact, failures are reported.

Memory is not asserted here: that would need a real OCR parse. What is tested
is the mechanism, a fresh interpreter being started, and the failure branches.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from atlas_rag.ingestion import isolated_parse, parse_document, parse_document_isolated
from atlas_rag.ingestion.parser import ParserError

if TYPE_CHECKING:
    from pathlib import Path

_TEXT = "Résistance du GKN 1x150 à 90 °C : 0,162 Ω/km\nCourant de court-circuit : 4,7 kA\n"


@pytest.fixture
def document(tmp_path: Path) -> Path:
    path = tmp_path / "datasheet.txt"
    path.write_text(_TEXT, encoding="utf-8")
    return path


def test_document_crosses_the_process_boundary_intact(document: Path) -> None:
    isolated = parse_document_isolated(document)
    direct = parse_document(document)
    assert isolated.markdown == direct.markdown
    assert isolated.metadata.total_pages == direct.metadata.total_pages
    assert [p.text for p in isolated.pages] == [p.text for p in direct.pages]
    assert "0,162 Ω/km" in isolated.markdown


def test_a_fresh_interpreter_is_started(document: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The spy records ``argv`` and then lets the real call run."""
    seen: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv, *_a, **_kw):
        seen.append(list(argv))
        return real_run(argv, *_a, **_kw)

    monkeypatch.setattr(isolated_parse.subprocess, "run", spy)
    parse_document_isolated(document)

    assert len(seen) == 1, "the parse must run in exactly one child process"
    argv = seen[0]
    assert argv[0] == sys.executable, "the child must be the current interpreter"
    assert argv[1:3] == ["-m", "atlas_rag.ingestion.isolated_parse"]


def test_image_directory_is_passed_to_the_child(
    document: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images = tmp_path / "images"
    images.mkdir()
    seen: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv, *_a, **_kw):
        seen.append(list(argv))
        return real_run(argv, *_a, **_kw)

    monkeypatch.setattr(isolated_parse.subprocess, "run", spy)
    parse_document_isolated(document, image_out_dir=images)
    assert str(images) in seen[0]


def test_refused_format_reports_its_reason(tmp_path: Path) -> None:
    unknown = tmp_path / "drawing.dwg"
    unknown.write_bytes(b"\x00\x01")
    with pytest.raises(ParserError, match="unsupported document type"):
        parse_document_isolated(unknown)


def test_child_killed_without_a_result_raises(
    document: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill for lack of memory raises nothing: it leaves an exit code and no result."""

    def killed(argv, *_a, **_kw):
        return subprocess.CompletedProcess(argv, -9, stdout="", stderr="")

    monkeypatch.setattr(isolated_parse.subprocess, "run", killed)
    with pytest.raises(ParserError, match="parsing stopped"):
        parse_document_isolated(document)


def test_dead_child_message_is_bounded_and_keeps_its_end(
    document: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The end is kept because a traceback names its cause last."""

    def verbose(argv, *_a, **_kw):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="x" * 10_000 + "THE_CAUSE")

    monkeypatch.setattr(isolated_parse.subprocess, "run", verbose)
    with pytest.raises(ParserError) as raised:
        parse_document_isolated(document)
    message = str(raised.value)
    assert "THE_CAUSE" in message, "the end of the output names the cause and must be kept"
    assert len(message) < 700, f"unbounded message ({len(message)} chars)"


def test_a_parse_that_runs_out_of_time_is_a_named_failure(
    document: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A parse that hangs must end: the documents after it wait for the same lock."""
    seen: list[object] = []

    def hangs(argv, *_a, **kw):
        seen.append(kw.get("timeout"))
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    monkeypatch.setattr(isolated_parse.subprocess, "run", hangs)
    with pytest.raises(ParserError, match="after 5 s"):
        parse_document_isolated(document, timeout_s=5)
    assert seen == [5]


def test_a_result_left_by_an_earlier_run_is_never_read(
    document: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead child is a failure, whatever an interrupted run left next to the file."""
    stale = document.parent / f".{document.stem}.parse.json"
    old = parse_document(document).model_dump(mode="json")
    stale.write_text(json.dumps({"ok": True, "document": old}), encoding="utf-8")

    def killed(argv, *_a, **_kw):
        return subprocess.CompletedProcess(argv, -9, stdout="", stderr="")

    monkeypatch.setattr(isolated_parse.subprocess, "run", killed)
    with pytest.raises(ParserError, match="parsing stopped"):
        parse_document_isolated(document)


def test_nothing_is_written_next_to_the_document(
    document: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder of the document may be the user's corpus, or read-only."""
    seen: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv, *_a, **_kw):
        seen.append(list(argv))
        return real_run(argv, *_a, **_kw)

    monkeypatch.setattr(isolated_parse.subprocess, "run", spy)
    parse_document_isolated(document)
    result_file = seen[0][4]
    assert not result_file.startswith(str(document.parent))


def test_no_result_file_is_left_behind(document: Path) -> None:
    parse_document_isolated(document)
    leftovers = list(document.parent.glob("*.parse.json")) + list(
        document.parent.glob(".*parse.json")
    )
    assert leftovers == [], f"result files left behind: {leftovers}"
