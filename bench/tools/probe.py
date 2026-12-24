"""Probe candidate URLs: download to a scratch dir, report type, size, pages, text density.

Usage: uv run python bench/tools/probe.py <outdir> <name>=<url> [...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


def pdf_stats(path: Path) -> str:
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(str(path))
    except Exception as exc:
        return f"not a readable pdf ({exc})"
    counts = []
    for i in range(len(pdf)):
        tp = pdf[i].get_textpage()
        counts.append(tp.count_chars())
    n = len(counts)
    avg = sum(counts) / n if n else 0
    low = sum(1 for c in counts if c < 50)
    head = " ".join(pdf[0].get_textpage().get_text_range().split())[:140] if n else ""
    return f"[{head}] pages={n} chars/page avg={avg:.0f} min={min(counts)} max={max(counts)} pages<50chars={low}"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=90, headers={"User-Agent": UA}) as client:
        for arg in sys.argv[2:]:
            name, url = arg.split("=", 1)
            try:
                r = client.get(url)
            except Exception as exc:
                print(f"{name}: ERROR {exc}")
                continue
            ctype = r.headers.get("content-type", "?")
            path = out / name
            path.write_bytes(r.content)
            info = ""
            if r.content[:5] == b"%PDF-":
                info = pdf_stats(path)
            print(
                f"{name}: {r.status_code} {ctype} {len(r.content) // 1024}KB final={r.url} {info}"
            )


if __name__ == "__main__":
    main()
