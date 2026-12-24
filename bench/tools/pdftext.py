"""Print the text layer of PDF pages. Usage: pdftext.py <file.pdf> [first] [last] [maxchars]"""

import sys

import pypdfium2 as pdfium

pdf = pdfium.PdfDocument(sys.argv[1])
first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
last = int(sys.argv[3]) if len(sys.argv) > 3 else len(pdf)
maxc = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
for i in range(first, min(last, len(pdf)) + 1):
    text = pdf[i - 1].get_textpage().get_text_range()
    print(f"===== page {i} ({len(text)} chars)")
    print(text[:maxc])
