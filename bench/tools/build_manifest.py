"""Build corpus/manifest.yaml from corpus/sources.tsv.

Downloads every source into corpus/files/ (skipped when the file is already
there, unless --refresh), then measures sha256, page count and text layer.
"""

from __future__ import annotations

import sys
import sys as _sys
from pathlib import Path as _Path

import yaml

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # lets the tool run under `python -I`

from common import CORPUS, FILES, MANIFEST, client, fetch, measure, sha256, sniff_ext


def main() -> None:
    refresh = "--refresh" in sys.argv
    FILES.mkdir(parents=True, exist_ok=True)
    entries = []
    with client() as c:
        for line in (CORPUS / "sources.tsv").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            doc_id, kind, lang, publisher, url, title, notes = line.split("\t")
            existing = list(FILES.glob(f"{doc_id}.*"))
            if existing and not refresh:
                path = existing[0]
                data = path.read_bytes()
            else:
                data = fetch(c, url)
                path = FILES / f"{doc_id}.{sniff_ext(data, url)}"
                path.write_bytes(data)
            facts = measure(path)
            entry = {
                "id": doc_id,
                "file": path.name,
                "url": url,
                "sha256": sha256(data),
                "publisher": publisher,
                "title": title,
                "language": lang,
                "kind": kind,
                "pages": facts.pop("pages"),
            }
            entry.update(facts)
            entry["notes"] = notes
            entries.append(entry)
            print(
                f"{doc_id}: {path.name} pages={entry['pages']} text={entry.get('has_text_layer')}",
                flush=True,
            )
    MANIFEST.write_text(
        yaml.safe_dump(entries, allow_unicode=True, sort_keys=False, width=200), encoding="utf-8"
    )
    print(f"{len(entries)} entries -> {MANIFEST}")


if __name__ == "__main__":
    main()
