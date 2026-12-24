"""Re-download every manifest entry into corpus/files/ and verify its sha256.

Usage: uv run python bench/tools/download.py [--only <id> ...]
Exit code 1 if any file is missing upstream or no longer matches the manifest.
HTML pages and open-data CSV files are live documents: a mismatch there means
the publisher changed the page, and the questions on it must be re-checked.
"""

from __future__ import annotations

import sys
import sys as _sys
from pathlib import Path as _Path

import yaml

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # lets the tool run under `python -I`

from common import FILES, MANIFEST, client, fetch, sha256


def main() -> int:
    only = set(sys.argv[sys.argv.index("--only") + 1 :]) if "--only" in sys.argv else None
    entries = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    FILES.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    with client() as c:
        for e in entries:
            if only and e["id"] not in only:
                continue
            try:
                data = fetch(c, e["url"])
            except Exception as exc:
                failures.append(f"{e['id']}: {exc}")
                print(f"FAIL  {e['id']}: download error")
                continue
            digest = sha256(data)
            if digest != e["sha256"]:
                failures.append(f"{e['id']}: sha256 {digest} != manifest {e['sha256']}")
                (FILES / (e["file"] + ".mismatch")).write_bytes(data)
                print(f"FAIL  {e['id']}: sha256 mismatch (saved as {e['file']}.mismatch)")
                continue
            (FILES / e["file"]).write_bytes(data)
            print(f"ok    {e['id']}")
    print(f"\n{len(failures)} failure(s)")
    for f in failures:
        print("  " + f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
