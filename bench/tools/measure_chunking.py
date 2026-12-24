"""Measure the chunking on the parsed corpus, without any model.

For every text-verified question, asks: is there one extract, on the stated
page, that holds every value the answer needs? Retrieval can only return
extracts; an answer cut in two, or lost by the parser, cannot be found
whatever the embedding model.

    uv run python bench/tools/measure_chunking.py [--sample] [--failures] [--json out.json]

Needs ``bench/tools/parse_cache.py`` to have run. Documents not parsed yet are
left out and counted.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from atlas_rag.ingestion.chunker import DocumentMeta, chunk_document, embedding_text
from atlas_rag.ingestion.parser import ParsedDocument

BENCH = Path(__file__).resolve().parents[1]
PARSED = BENCH / "corpus" / ".parsed"

#: Under this many tokens an extract rarely stands on its own.
TINY = 25
#: Over this many, the answer is diluted and the embedding blurred.
HUGE = 900


def key(text: str) -> str:
    """Letters and digits only, folded: immune to markdown, spacing, accents."""
    folded = unicodedata.normalize("NFKD", text.casefold())
    return re.sub(r"[^0-9a-z]", "", "".join(c for c in folded if not unicodedata.combining(c)))


def chunks_of(document: dict) -> list | None:
    path = PARSED / f"{document['id']}.json"
    if not path.exists():
        return None
    parsed = ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))
    meta = DocumentMeta(
        document_id=document["id"],
        doc_slug=document["id"],
        filename=document["file"],
        file_path=document["file"],
    )
    return chunk_document(parsed, doc_meta=meta)


def main() -> int:
    documents = yaml.safe_load((BENCH / "corpus" / "manifest.yaml").read_text(encoding="utf-8"))
    questions = yaml.safe_load((BENCH / "questions.yaml").read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in documents}
    if "--sample" in sys.argv:
        wanted_ids = set((PARSED / "sample.txt").read_text(encoding="utf-8").split())
        documents = [d for d in documents if d["id"] in wanted_ids]
        questions = [q for q in questions if q.get("document") in wanted_ids]

    chunks: dict[str, list] = {}
    for document in documents:
        made = chunks_of(document)
        if made is not None:
            chunks[document["id"]] = made

    sizes = [c.metadata.token_count for made in chunks.values() for c in made]
    kinds = Counter(str(c.metadata.chunk_type) for made in chunks.values() for c in made)
    summary: dict = {
        "documents_parsed": len(chunks),
        "documents_total": len(documents),
        "chunks": len(sizes),
        "chunk_types": dict(kinds),
    }
    if sizes:
        ordered = sorted(sizes)
        summary["tokens"] = {
            "p10": ordered[len(ordered) // 10],
            "median": int(statistics.median(ordered)),
            "p90": ordered[len(ordered) * 9 // 10],
            "max": ordered[-1],
        }
        summary["tiny_share"] = round(sum(s < TINY for s in sizes) / len(sizes), 3)
        summary["huge_share"] = round(sum(s > HUGE for s in sizes) / len(sizes), 3)

    outcomes: dict[str, Counter] = defaultdict(Counter)
    failures = []
    holder_sizes = []
    for q in questions:
        if q.get("verified") != "text" or q["category"] == "absent":
            continue
        made = chunks.get(q["document"])
        if made is None:
            outcomes[q["category"]]["not_parsed"] += 1
            continue
        wanted = [key(v) for v in q["answer_values"]]
        paged = by_id[q["document"]]["file"].lower().endswith((".pdf", ".pptx"))
        holders = [c for c in made if all(w in key(embedding_text(c)) for w in wanted)]
        on_page = [c for c in holders if not paged or c.metadata.page_number in q["pages"]]
        whole = key("".join(embedding_text(c) for c in made))
        if on_page:
            smallest = min(c.metadata.token_count for c in on_page)
            outcome = "one_extract" if smallest <= HUGE else "oversized_extract"
            holder_sizes.append(smallest)
        elif holders:
            outcome = "other_page"
        elif all(w in whole for w in wanted):
            outcome = "split"
        else:
            outcome = "lost_by_parser"
        outcomes[q["category"]][outcome] += 1
        if outcome != "one_extract":
            failures.append(
                (q["id"], q["category"], outcome, q["document"], q["pages"], q["answer_values"])
            )

    total = Counter()
    for counter in outcomes.values():
        total.update(counter)
    summary["questions"] = {"all": dict(total), **{k: dict(v) for k, v in sorted(outcomes.items())}}
    if holder_sizes:
        summary["answer_extract_tokens_median"] = int(statistics.median(holder_sizes))

    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if "--failures" in sys.argv:
        for failure in failures:
            print(*failure, sep=" | ")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(
            json.dumps({"summary": summary, "failures": failures}, ensure_ascii=False, indent=1)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
