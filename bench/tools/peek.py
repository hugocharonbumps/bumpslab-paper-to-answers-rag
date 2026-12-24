"""Print a text excerpt of chosen locations. Usage: peek.py <maxchars> <id>:<page>[:<start>] ..."""

import sys
import sys as _sys
from pathlib import Path as _Path

import yaml

_sys.path.insert(0, str(_Path(__file__).resolve().parent))  # lets the tool run under `python -I`

from common import FILES, MANIFEST
from extract import html_text, norm, pdf_page_text, pptx_slide_text

docs = {d["id"]: d for d in yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))}
maxc = int(sys.argv[1])
for spec in sys.argv[2:]:
    parts = spec.split(":")
    doc, page = parts[0], int(parts[1])
    start = int(parts[2]) if len(parts) > 2 else 0
    p = FILES / docs[doc]["file"]
    ext = p.suffix.lower()
    text = (
        pdf_page_text(p, page)
        if ext == ".pdf"
        else pptx_slide_text(p, page)
        if ext == ".pptx"
        else html_text(p)
    )
    print(f"##### {doc} p{page} ({len(text)} chars)\n{norm(text)[start : start + maxc]}\n")
