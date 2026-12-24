"""Check questions.yaml against the downloaded corpus.

Structure is checked for every question. For `verified: text` questions the
stated location (PDF page, sheet row, slide, HTML file) is re-extracted and
every answer_value must appear in it after collapsing whitespace.
`verified: visual` questions (scans, drawings) cannot be checked by text:
they are counted and listed, never reported as passed.
"""

from __future__ import annotations

import sys
import sys as _sys
from collections import Counter
from pathlib import Path as _Path

import yaml

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # lets the tool run under `python -I`

from common import FILES, MANIFEST, QUESTIONS
from extract import (
    html_text,
    norm,
    pdf_page_count,
    pdf_page_text,
    pptx_slide_count,
    pptx_slide_text,
    sheet_row_text,
    sheet_rows,
)

CATEGORIES = {
    "table_lookup",
    "prose",
    "multi_page_table",
    "drawing",
    "scan",
    "spreadsheet_row",
    "slide",
    "html",
    "cross_language",
    "absent",
}
REQUIRED = (
    "id",
    "question",
    "language",
    "document",
    "pages",
    "answer_values",
    "evidence",
    "category",
    "verified",
)


def location_text(doc: dict, q: dict) -> str:
    path = FILES / doc["file"]
    ext = path.suffix.lower()
    page = q["pages"][0]
    if ext == ".pdf":
        parts = []
        for p in q["pages"]:
            if not 1 <= p <= pdf_page_count(path):
                raise ValueError(f"page {p} out of range")
            parts.append(pdf_page_text(path, p))
        return "\n".join(parts)
    if ext in {".xlsx", ".csv"}:
        if "row" not in q:
            raise ValueError("spreadsheet question without `row`")
        if not 1 <= q["row"] <= len(sheet_rows(path, page)):
            raise ValueError(f"row {q['row']} out of range")
        return sheet_row_text(path, page, q["row"])
    if ext == ".pptx":
        if not 1 <= page <= pptx_slide_count(path):
            raise ValueError(f"slide {page} out of range")
        return "\n".join(pptx_slide_text(path, p) for p in q["pages"])
    return html_text(path)


def main() -> int:
    docs = {d["id"]: d for d in yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))}
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    errors: list[str] = []
    seen: set[str] = set()
    passed = visual = absent = 0
    for q in questions:
        qid = q.get("id", "?")
        missing = [k for k in REQUIRED if k not in q]
        if missing:
            errors.append(f"{qid}: missing fields {missing}")
            continue
        if qid in seen:
            errors.append(f"{qid}: duplicate id")
        seen.add(qid)
        if q["category"] not in CATEGORIES:
            errors.append(f"{qid}: unknown category {q['category']}")
        if q["category"] == "absent":
            if q["document"] is not None or q["pages"] or q["answer_values"]:
                errors.append(
                    f"{qid}: absent question must have document null, no pages, no answer_values"
                )
            absent += 1
            continue
        doc = docs.get(q["document"])
        if doc is None:
            errors.append(f"{qid}: unknown document {q['document']}")
            continue
        if not q["pages"] or not 1 <= len(q["answer_values"]) <= 3:
            errors.append(f"{qid}: needs pages and 1 to 3 answer_values")
            continue
        if q["language"] != doc["language"] and q["category"] != "cross_language":
            errors.append(
                f"{qid}: question language differs from the document's, category must be cross_language"
            )
        if q["verified"] == "visual":
            visual += 1
            continue
        if q["verified"] != "text":
            errors.append(f"{qid}: verified must be text or visual")
            continue
        try:
            text = norm(location_text(doc, q))
        except Exception as exc:
            errors.append(f"{qid}: {exc}")
            continue
        lost = [v for v in q["answer_values"] if norm(str(v)) not in text]
        if lost:
            errors.append(
                f"{qid}: not found in {q['document']} {q['pages']} row={q.get('row')}: {lost}"
            )
        else:
            passed += 1
    per_doc = Counter(q["document"] for q in questions if q.get("document"))
    without = [d for d in docs if d not in per_doc]
    cats = Counter(q.get("category") for q in questions)
    print(f"questions: {len(questions)}  documents: {len(docs)}")
    print("by category: " + ", ".join(f"{k}={v}" for k, v in sorted(cats.items())))
    print(f"text-verified and passing: {passed}")
    print(f"visual (not machine-checkable): {visual}")
    print(f"absent: {absent}")
    print(f"documents without any question: {len(without)}" + (f" -> {without}" if without else ""))
    low = [
        d
        for d, e in docs.items()
        if e["kind"] in {"scan", "drawing", "spreadsheet"} and per_doc.get(d, 0) < 3
    ]
    print(
        f"scan/drawing/spreadsheet documents with fewer than 3 questions: {len(low)}"
        + (f" -> {low}" if low else "")
    )
    print(f"errors: {len(errors)}")
    for e in errors:
        print("  " + e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
