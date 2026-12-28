"""Parse a document in a child process that exits once it is done.

Loading the OCR stage allocates memory that the allocators underneath (torch,
OpenCV, the C allocator) never give back to the system: dropping the Python
references does not lower the resident size. Only the end of the process frees
it, so a long-lived worker parses in a child. A child killed for lack of memory
also becomes a named failure in the parent instead of taking the worker down.

The child writes its result to a file whose path the parent gives it, because
Docling prints progress and warnings on stdout. The file lives in a folder made
for this one parse: a result left by an earlier run cannot be read as this
one's, and nothing is written next to the document. The child is given a
time limit: ingestions run one at a time, so a parse that never ended would
block every document after it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from atlas_rag.ingestion.parser import (
    DEFAULT_PDF_ENGINE,
    ParsedDocument,
    ParserError,
    parse_document,
)

__all__ = ["parse_document_isolated"]

#: How many characters of the child's error output are reported when it dies
#: without writing a result. The end is kept, where a traceback names its cause.
_ERROR_TAIL = 500
_ENGINE_OPTION = "--pdf-engine="


def parse_document_isolated(
    path: Path,
    image_out_dir: Path | None = None,
    *,
    pdf_engine: str = DEFAULT_PDF_ENGINE,
    timeout_s: float | None = None,
) -> ParsedDocument:
    """Parse ``path`` in a child process and return its ``ParsedDocument``.

    Same contract as :func:`atlas_rag.ingestion.parser.parse_document`, except
    that the memory of the parse is returned to the system when the function
    returns. Page images are written to ``image_out_dir`` by the child and
    reach the parent as paths.

    Args:
        path: The document.
        image_out_dir: Where the child writes the page images.
        pdf_engine: Engine that reads PDFs.
        timeout_s: Seconds after which the child is killed. ``None`` waits
            for as long as it takes.

    Raises:
        ParserError: As ``parse_document``, and also when the child dies
            without a result (out of memory, signal) or runs out of time.
    """
    with tempfile.TemporaryDirectory(prefix="atlas-parse-") as holder:
        return _parse_in_child(
            path,
            Path(holder) / "result.json",
            image_out_dir,
            pdf_engine,
            timeout_s,
        )


def _parse_in_child(
    path: Path,
    result_file: Path,
    image_out_dir: Path | None,
    pdf_engine: str,
    timeout_s: float | None,
) -> ParsedDocument:
    """Run the child on ``path`` and read the result it wrote to ``result_file``."""
    argv = [sys.executable, "-m", __name__, str(path), str(result_file)]
    if image_out_dir is not None:
        argv.append(str(image_out_dir))
    if pdf_engine != DEFAULT_PDF_ENGINE:
        argv.append(f"{_ENGINE_OPTION}{pdf_engine}")

    try:
        done = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise ParserError(f"parsing stopped after {timeout_s:.0f} s without a result") from exc

    if not result_file.exists():
        # The child died before writing anything. A kill for lack of memory
        # raises no exception: it only leaves an exit code.
        detail = (done.stderr or done.stdout or "").strip()[-_ERROR_TAIL:]
        raise ParserError(
            f"parsing stopped (exit code {done.returncode})"
            + (f": {detail}" if detail else " without writing a result; out of memory?")
        )

    payload = json.loads(result_file.read_text())

    if not payload.get("ok"):
        raise ParserError(str(payload.get("message") or "parse failed"))
    return ParsedDocument.model_validate(payload["document"])


def _child(argv: list[str]) -> int:
    """Body of the child process. Never raises: a failure is written to the result file."""
    engine = DEFAULT_PDF_ENGINE
    positional: list[str] = []
    for argument in argv:
        if argument.startswith(_ENGINE_OPTION):
            engine = argument.removeprefix(_ENGINE_OPTION)
        else:
            positional.append(argument)
    source, result_file = Path(positional[0]), Path(positional[1])
    images = Path(positional[2]) if len(positional) > 2 else None
    try:
        document = parse_document(source, image_out_dir=images, pdf_engine=engine)
    except Exception as exc:  # every failure is reported to the parent
        result_file.write_text(
            json.dumps({"ok": False, "type": type(exc).__name__, "message": str(exc)})
        )
        return 1
    result_file.write_text(json.dumps({"ok": True, "document": document.model_dump(mode="json")}))
    return 0


if __name__ == "__main__":  # exercised through a real subprocess
    raise SystemExit(_child(sys.argv[1:]))
