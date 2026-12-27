"""``atlas`` — ingest documents, search them, serve the HTTP API.

atlas ingest ./documents            a file or a folder (recursive)
atlas sync ./documents [--prune]    same, and report or drop what left the folder
atlas search "M8 tightening torque"
atlas evaluate questions.yaml       score the search on questions of known answer
atlas serve --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import sys
from pathlib import Path

from atlas_rag.config import get_settings
from atlas_rag.ingestion.pipeline import (
    IngestionError,
    collect_files,
    delete_document,
    documents_outside,
    ingest_file,
    open_workspace,
    search,
)
from atlas_rag.storage.corpus_storage import CorpusStorageError
from atlas_rag.utils.logging import configure_logging


def collect(paths: list[Path]) -> list[tuple[Path, str]]:
    """:func:`collect_files`, ending the command on a path that does not exist."""
    try:
        return collect_files(paths)
    except FileNotFoundError as exc:
        raise SystemExit(f"not found: {exc}") from exc


async def _ingest(
    paths: list[Path], tenant: str | None, *, force: bool = False, prune: bool | None = None
) -> int:
    """Ingest ``paths``.

    With ``prune`` set (the ``sync`` command), the documents of the corpus that
    are no longer among them are reported (``False``) or removed (``True``).
    """
    files = collect(paths)
    if not files and prune is None:
        print("nothing to ingest", file=sys.stderr)
        return 1
    if not files and prune:
        # An empty folder is more often a share that is not mounted than a
        # corpus to empty: removing every document on that evidence is refused.
        print("no file found: nothing is removed from the corpus", file=sys.stderr)
        return 1
    ws = await open_workspace(get_settings(), tenant_id=tenant)
    failed = unchanged = 0
    try:
        for index, (path, name) in enumerate(files, start=1):
            try:
                report = await ingest_file(path, ws, name=name, force=force)
            except IngestionError as exc:
                failed += 1
                print(f"[{index}/{len(files)}] FAILED {name} at {exc.stage}: {exc}")
                continue
            if report.unchanged:
                unchanged += 1
                print(f"[{index}/{len(files)}] {name}: unchanged")
                continue
            notes = f", {len(report.warnings)} warning(s)" if report.warnings else ""
            print(
                f"[{index}/{len(files)}] {name}: {report.pages} page(s), "
                f"{report.chunks} extract(s), {report.duration_s}s{notes}"
            )
            for warning in report.warnings:
                print(f"    warning: {warning}")
        print(f"{len(files) - failed - unchanged} ingested, {unchanged} unchanged, {failed} failed")
        if prune is not None:
            gone = await documents_outside({name for _path, name in files}, ws)
            for slug, file_path in gone:
                if prune:
                    try:
                        await delete_document(slug, ws)
                    except CorpusStorageError as exc:
                        failed += 1
                        print(f"NOT removed: {file_path} ({exc})")
                        continue
                print(f"{'removed' if prune else 'no longer in the folder'}: {file_path}")
            if gone and not prune:
                print(f"{len(gone)} document(s) kept; run again with --prune to remove them")
    finally:
        await ws.close()
    return 1 if failed else 0


async def _search(query: str, tenant: str | None, top_n: int | None, as_json: bool) -> int:
    ws = await open_workspace(get_settings(), tenant_id=tenant)
    try:
        result = await asyncio.to_thread(search, query, ws, top_n=top_n)
    finally:
        await ws.close()
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not result["hits"]:
        print("no result")
    for hit in result["hits"]:
        print(f"{hit['citation']}  score {hit['score']}")
        print("    " + " ".join(hit["text"].split())[:300])
    return 0


async def _evaluate(path: Path, tenant: str | None, top_n: int, as_json: bool) -> int:
    """Search every question of ``path`` and report where the answers rank."""
    from atlas_rag.evaluation import QuestionFileError, load_questions, score_question, summarize

    try:
        questions = load_questions(path)
    except (OSError, QuestionFileError, ValueError) as exc:
        print(f"cannot read the questions: {exc}", file=sys.stderr)
        return 2
    ws = await open_workspace(get_settings(), tenant_id=tenant)
    try:
        scores = []
        for question in questions:
            result = await asyncio.to_thread(
                search, question.question, ws, top_n=top_n, locate=False
            )
            scores.append(score_question(question, result["hits"]))
    finally:
        await ws.close()
    summary = summarize(scores, top_n)
    if as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    for name, label in (
        ("document_at_1", "right document first"),
        ("page_at_1", "right page first"),
        ("page_in_top", f"right page in the top {top_n}"),
        ("value_in_top", f"answer value in the top {top_n}"),
    ):
        print(f"{label}: {summary[name]['found']}/{summary[name]['of']}")
    for miss in summary["missed"]:
        print(f"  missed {miss['id']} ({', '.join(miss['missing'])}): {miss['question']}")
    return 0


def is_loopback(host: str) -> bool:
    """Whether ``host`` only accepts connections from this machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _serve(host: str, port: int, tenant: str | None) -> int:
    import uvicorn

    from atlas_rag.api import build_app

    settings = get_settings()
    api_key = settings.atlas_api_key.get_secret_value() or None
    if not api_key and not is_loopback(host):
        # Without a key the API is open: only listen on the local machine.
        print(
            f"refusing to listen on {host} without ATLAS_API_KEY: set it, or use --host 127.0.0.1",
            file=sys.stderr,
        )
        return 2
    uvicorn.run(build_app(settings, api_key=api_key, tenant_id=tenant), host=host, port=port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the ``atlas`` command line and return its exit code."""
    parser = argparse.ArgumentParser(prog="atlas", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tenant",
        default=None,
        help="tenant to work in (default: ATLAS_TENANT_ID, else the default tenant)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="ingest files or folders")
    ingest.add_argument("paths", nargs="+", type=Path, help="files, or folders read recursively")
    ingest.add_argument("--force", action="store_true", help="redo unchanged files too")
    sync = commands.add_parser("sync", help="make the corpus match a folder")
    sync.add_argument("folder", type=Path, help="the folder the corpus must match")
    sync.add_argument("--prune", action="store_true", help="remove documents gone from it")
    find = commands.add_parser("search", help="search the corpus")
    find.add_argument("query", help="the question, in any language")
    find.add_argument("--top", type=int, default=None, help="number of extracts returned")
    find.add_argument("--json", action="store_true", help="print the full result as JSON")
    evaluate = commands.add_parser("evaluate", help="score the search on a questions file")
    evaluate.add_argument("questions", type=Path, help="YAML or JSON file of questions")
    evaluate.add_argument("--top", type=int, default=7, help="extracts searched per question")
    evaluate.add_argument("--json", action="store_true", help="print the summary as JSON")
    serve = commands.add_parser("serve", help="serve the HTTP API")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on")
    serve.add_argument("--port", type=int, default=8000, help="port to listen on")
    args = parser.parse_args(argv)

    configure_logging()
    if args.command == "ingest":
        return asyncio.run(_ingest(args.paths, args.tenant, force=args.force))
    if args.command == "sync":
        if not args.folder.is_dir():
            print(f"not a folder: {args.folder}", file=sys.stderr)
            return 2
        return asyncio.run(_ingest([args.folder], args.tenant, prune=args.prune))
    if args.command == "search":
        return asyncio.run(_search(args.query, args.tenant, args.top, args.json))
    if args.command == "evaluate":
        return asyncio.run(_evaluate(args.questions, args.tenant, args.top, args.json))
    return _serve(args.host, args.port, args.tenant)


if __name__ == "__main__":
    raise SystemExit(main())
