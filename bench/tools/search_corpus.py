"""Search every location of the corpus for a string (after whitespace collapse).

Usage: search_corpus.py [-i] [-c N] <needle> [<needle> ...]
Prints, per needle, the number of matching locations and up to N of them
(document id, page / sheet+row / slide) with a snippet. Used to check that an
answer value is not spread over many places, and that an "absent" question
really has no answer in the set. The extracted text of the corpus is cached in
bench/corpus/.textcache.pkl (delete it after changing the manifest).
"""

from __future__ import annotations

import argparse
import pickle
import sys as _sys
from pathlib import Path as _Path

import yaml

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # lets the tool run under `python -I`

from common import CORPUS, FILES, MANIFEST
from extract import locations, norm

CACHE = CORPUS / ".textcache.pkl"


def load() -> list[tuple[str, int, int | None, str]]:
    docs = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    key = [(d["id"], d["sha256"]) for d in docs]
    if CACHE.exists():
        data = pickle.loads(CACHE.read_bytes())
        if data["key"] == key:
            return data["locs"]
    locs = []
    for d in docs:
        for page, row, text in locations(FILES / d["file"]):
            locs.append((d["id"], page, row, norm(text)))
    CACHE.write_bytes(pickle.dumps({"key": key, "locs": locs}))
    return locs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", action="store_true", help="case-insensitive")
    ap.add_argument("-c", type=int, default=6, help="max locations shown")
    ap.add_argument("needles", nargs="+")
    a = ap.parse_args()
    locs = load()
    for needle in a.needles:
        n = norm(needle)
        n_cmp = n.lower() if a.i else n
        hits = [(d, p, r, t) for d, p, r, t in locs if n_cmp in (t.lower() if a.i else t)]
        docs = sorted({h[0] for h in hits})
        print(f"### {needle!r}: {len(hits)} locations in {len(docs)} documents")
        for d, p, r, t in hits[: a.c]:
            i = (t.lower() if a.i else t).find(n_cmp)
            where = f"p{p}" + (f" r{r}" if r is not None else "")
            print(f"   {d} {where}: …{t[max(0, i - 70) : i + len(n) + 70]}…")


if __name__ == "__main__":
    main()
