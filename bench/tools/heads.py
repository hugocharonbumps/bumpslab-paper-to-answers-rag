"""Print a one-line preview of every manifest entry (used to write titles)."""

import re
import sys

import yaml

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import FILES, MANIFEST
from extract import html_text, norm, pdf_page_text, pptx_slide_text, sheet_rows

for e in yaml.safe_load(MANIFEST.read_text(encoding="utf-8")):
    p = FILES / e["file"]
    ext = p.suffix.lower()
    if ext == ".pdf":
        head = norm(pdf_page_text(p, 1))[:170] or norm(pdf_page_text(p, 2))[:170]
    elif ext == ".pptx":
        head = norm(pptx_slide_text(p, 1))[:170]
    elif ext == ".html":
        m = re.search(
            r"<title[^>]*>(.*?)</title>",
            p.read_text(encoding="utf-8", errors="replace"),
            re.S | re.I,
        )
        head = norm(m.group(1) if m else "")[:120] + f" || textlen={len(norm(html_text(p)))}"
    else:
        head = norm(" | ".join(sheet_rows(p, 1)[0]))[:170]
    print(
        f"{e['id']} [{e['kind']} {e['language']} p={e['pages']} t={e.get('has_text_layer')} med={e.get('chars_per_page_median')} notext={e.get('pages_without_text')}] {head}"
    )
