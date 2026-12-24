"""Render PDF pages to PNG for visual checking.

Usage: render.py <file.pdf> <outdir> <pages e.g. 1,3-5> [scale=1.5] [crop=l,t,r,b as fractions]
"""

import sys
from pathlib import Path

import pypdfium2 as pdfium


def parse_pages(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    src, outdir, spec = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
    crop = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else None
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = pdfium.PdfDocument(src)
    for p in parse_pages(spec):
        img = pdf[p - 1].render(scale=scale).to_pil()
        suffix = ""
        if crop:
            w, h = img.size
            img = img.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
            suffix = "_crop" + "-".join(str(int(c * 100)) for c in crop)
        dest = outdir / f"{Path(src).stem}_p{p:03d}{suffix}.png"
        img.save(dest)
        print(dest, img.size)


if __name__ == "__main__":
    main()
