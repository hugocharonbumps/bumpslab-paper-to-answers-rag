"""For each question, count the corpus locations that hold all its answer values.

Usage: uniqueness.py
A question is flagged when its answer values are found together somewhere else
than the stated document/page(s) (rows for spreadsheets). Visual questions are
included: for image-only pages nothing can be found, which is expected. Absent
questions are skipped. This is a help for the author, not a gate: a value can
legitimately recur (a table of contents, a second product in the question).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import yaml
from common import QUESTIONS
from extract import norm
from search_corpus import load


def main() -> None:
    locs = load()
    qs = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    flagged = 0
    for q in qs:
        if q["category"] == "absent":
            continue
        vals = [norm(v) for v in q["answer_values"]]
        hits = [(d, p, r) for d, p, r, t in locs if all(v in t for v in vals)]
        own = [
            (d, p, r)
            for d, p, r in hits
            if d == q["document"] and p in q["pages"] and (q.get("row") is None or r == q["row"])
        ]
        other = [h for h in hits if h not in own]
        if other:
            flagged += 1
            same_doc = sum(1 for h in other if h[0] == q["document"])
            print(
                f"{q['id']} [{q['verified']}] {q['document']} p{q['pages']}: {len(other)} other location(s), {same_doc} in the same document; e.g. {other[:4]}"
            )
    print(f"flagged: {flagged} of {sum(1 for q in qs if q['category'] != 'absent')}")


if __name__ == "__main__":
    main()
