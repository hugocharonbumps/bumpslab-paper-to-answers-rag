"""Parse a document in a child process that exits once it is done.

Loading the OCR stage allocates memory that the allocators underneath (torch,
OpenCV, the C allocator) never give back to the system: dropping the Python
references does not lower the resident size. Only the end of the process frees
it, so a long-lived worker parses in a child. A child killed for lack of memory
also becomes a named failure in the parent instead of taking the worker down.

The child writes its result to a file whose path the parent gives it, because
Docling prints progress and warnings on stdout. No time limit is set on the
child: a parse that never ends still blocks the caller.
"""

from __future__ import annotations

import json
import subprocess
import sys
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
_NO_CHECK_OPTION = "--no-text-layer-check"


def parse_document_isolated(
    path: Path,
    image_out_dir: Path | None = None,
    *,
    pdf_engine: str = DEFAULT_PDF_ENGINE,
    check_text_layer: bool = True,
) -> ParsedDocument:
    """Parse ``path`` in a child process and return its ``ParsedDocument``.

    Same contract as :func:`atlas_rag.ingestion.parser.parse_document`, except
    that the memory of the parse is returned to the system when the function
    returns. Page images are written to ``image_out_dir`` by the child and
    reach the parent as paths.

    Raises:
        ParserError: As ``parse_document``, and also when the child dies
            without a result (out of memory, signal).
    """
    result_file = path.parent / f".{path.stem}.parse.json"
    argv = [sys.executable, "-m", __name__, str(path), str(result_file)]
    if image_out_dir is not None:
        argv.append(str(image_out_dir))
    if pdf_engine != DEFAULT_PDF_ENGINE:
        argv.append(f"{_ENGINE_OPTION}{pdf_engine}")
    if not check_text_layer:
        argv.append(_NO_CHECK_OPTION)

    done = subprocess.run(argv, capture_output=True, text=True, check=False)

    if not result_file.exists():
        # The child died before writing anything. A kill for lack of memory
        # raises no exception: it only leaves an exit code.
        detail = (done.stderr or done.stdout or "").strip()[-_ERROR_TAIL:]
        raise ParserError(
            f"parsing stopped (exit code {done.returncode})"
            + (f": {detail}" if detail else " without writing a result; out of memory?")
        )

    try:
        payload = json.loads(result_file.read_text())
    finally:
        result_file.unlink(missing_ok=True)

    if not payload.get("ok"):
        raise ParserError(str(payload.get("message") or "parse failed"))
    return ParsedDocument.model_validate(payload["document"])


def _child(argv: list[str]) -> int:
    """Body of the child process. Never raises: a failure is written to the result file."""
    engine = DEFAULT_PDF_ENGINE
    positional: list[str] = []
    check = True
    for argument in argv:
        if argument == _NO_CHECK_OPTION:
            check = False
        elif argument.startswith(_ENGINE_OPTION):
            engine = argument.removeprefix(_ENGINE_OPTION)
        else:
            positional.append(argument)
    source, result_file = Path(positional[0]), Path(positional[1])
    images = Path(positional[2]) if len(positional) > 2 else None
    try:
        document = parse_document(
            source, image_out_dir=images, pdf_engine=engine, check_text_layer=check
        )
    except Exception as exc:  # every failure is reported to the parent
        result_file.write_text(
            json.dumps({"ok": False, "type": type(exc).__name__, "message": str(exc)})
        )
        return 1
    result_file.write_text(json.dumps({"ok": True, "document": document.model_dump(mode="json")}))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through a real subprocess
    raise SystemExit(_child(sys.argv[1:]))
