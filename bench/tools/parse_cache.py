"""Parse every corpus document once and keep the result.

Parsing is the slow part (minutes per long or scanned document on a CPU);
chunking is not. With the parsed documents on disk, a chunking change is
measured in seconds instead of an hour.

    uv run python bench/tools/parse_cache.py            # everything missing
    uv run python bench/tools/parse_cache.py --no-scans # skip documents that need OCR
    uv run python bench/tools/parse_cache.py --in-process # faster, less protected
    uv run python bench/tools/parse_cache.py --sample 25  # a mixed subset only

Output: ``bench/corpus/.parsed/<id>.json`` (a ``ParsedDocument``), page images
under ``.parsed/<id>/``, and ``.parsed/log.tsv`` (id, seconds, pages, error).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import yaml

from atlas_rag.ingestion.isolated_parse import parse_document_isolated
from atlas_rag.ingestion.parser import parse_document

CORPUS = Path(__file__).resolve().parents[1] / "corpus"
PARSED = CORPUS / ".parsed"


def sample(documents: list[dict], size: int) -> list[dict]:
    """A mixed subset: kinds taken in turn, shortest documents of each first.

    Only documents with a text layer and at least one mechanically verified
    question are eligible, so every document of the sample can be scored.
    """
    questions = yaml.safe_load((CORPUS.parent / "questions.yaml").read_text(encoding="utf-8"))
    scored = {q["document"] for q in questions if q.get("verified") == "text" and q.get("document")}
    by_kind: dict[str, list[dict]] = {}
    for document in documents:
        if document["id"] in scored and document.get("has_text_layer") is not False:
            by_kind.setdefault(document["kind"], []).append(document)
    picked: list[dict] = []
    while len(picked) < size and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < size:
                picked.append(by_kind[kind].pop(0))
    return picked


def main() -> int:
    skip_scans = "--no-scans" in sys.argv
    # In-process keeps the models loaded between documents (about 25 s saved
    # each); the default child process survives a document that crashes.
    parse = parse_document if "--in-process" in sys.argv else parse_document_isolated
    documents = yaml.safe_load((CORPUS / "manifest.yaml").read_text(encoding="utf-8"))
    PARSED.mkdir(exist_ok=True)
    # Short documents first: a usable sample exists long before the run ends.
    documents.sort(key=lambda d: (d.get("has_text_layer") is False, d.get("pages") or 0))
    if "--sample" in sys.argv:
        documents = sample(documents, int(sys.argv[sys.argv.index("--sample") + 1]))
        (PARSED / "sample.txt").write_text("\n".join(d["id"] for d in documents) + "\n")
    failed = 0
    for document in documents:
        target = PARSED / f"{document['id']}.json"
        if target.exists() or (skip_scans and document.get("has_text_layer") is False):
            continue
        started = time.perf_counter()
        error = ""
        try:
            parsed = parse(
                CORPUS / "files" / document["file"], image_out_dir=PARSED / document["id"]
            )
            target.write_text(parsed.model_dump_json(), encoding="utf-8")
        except Exception as exc:
            failed += 1
            error = f"{type(exc).__name__}: {exc}"[:300].replace("\n", " ")
        seconds = round(time.perf_counter() - started, 1)
        with (PARSED / "log.tsv").open("a", encoding="utf-8") as log:
            log.write(f"{document['id']}\t{seconds}\t{document.get('pages')}\t{error}\n")
        print(document["id"], seconds, error, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
