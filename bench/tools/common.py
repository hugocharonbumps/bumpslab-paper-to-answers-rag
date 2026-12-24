"""Shared helpers for the bench corpus tools."""

from __future__ import annotations

import hashlib
import statistics
from pathlib import Path

import httpx

BENCH = Path(__file__).resolve().parent.parent
CORPUS = BENCH / "corpus"
FILES = CORPUS / "files"
MANIFEST = CORPUS / "manifest.yaml"
QUESTIONS = BENCH / "questions.yaml"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
TEXT_LAYER_MIN_MEDIAN_CHARS = 50


def client() -> httpx.Client:
    return httpx.Client(follow_redirects=True, timeout=180, headers={"User-Agent": UA})


def fetch(c: httpx.Client, url: str, tries: int = 3) -> bytes:
    last: Exception | None = None
    for _ in range(tries):
        try:
            r = c.get(url)
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last = exc
    raise RuntimeError(f"download failed: {url}: {last}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sniff_ext(data: bytes, url: str) -> str:
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:2] == b"PK":
        if b"ppt/" in data[:4000] or b"ppt/" in data[-20000:]:
            return "pptx"
        return "xlsx"
    head = data[:2000].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<html" in head:
        return "html"
    if url.lower().split("?")[0].endswith(".csv"):
        return "csv"
    raise ValueError(f"unknown file type for {url}")


def pdf_char_counts(path: Path) -> list[int]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    return [pdf[i].get_textpage().count_chars() for i in range(len(pdf))]


def measure(path: Path) -> dict:
    """Return pages and, for PDFs, the measured text-layer facts."""
    ext = path.suffix.lower().lstrip(".")
    if ext == "pdf":
        counts = pdf_char_counts(path)
        median = statistics.median(counts)
        return {
            "pages": len(counts),
            "has_text_layer": bool(median >= TEXT_LAYER_MIN_MEDIAN_CHARS),
            "chars_per_page_median": int(median),
            "pages_without_text": sum(1 for c in counts if c < TEXT_LAYER_MIN_MEDIAN_CHARS),
        }
    if ext == "pptx":
        from pptx import Presentation

        return {"pages": len(Presentation(str(path)).slides)}
    if ext == "xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(str(path), read_only=True)
        return {
            "pages": len(wb.worksheets),
            "sheets": {ws.title: ws.max_row for ws in wb.worksheets},
        }
    return {"pages": 1}
