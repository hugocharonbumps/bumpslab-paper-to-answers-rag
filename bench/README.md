# Benchmark corpus

A public document set for measuring retrieval on industrial documents:
datasheets, manuals, scans without a text layer, drawings, spreadsheets,
presentations and HTML pages, in French, German and English.

The files are **not** redistributed. `corpus/manifest.yaml` lists each
document with its public URL and sha256; fetch them with:

```bash
uv run python -I bench/tools/download.py
```

`questions.yaml` holds the questions: for each, the document, the page(s), the
values an answer must contain and the evidence. `verified: text` means the
evidence was matched mechanically against the document; `verified: visual`
means a page image was read (scans, drawings) and nothing checks it
mechanically. `absent` questions have no answer in the corpus.

```bash
uv run python -I bench/tools/check_questions.py
```

Two tools help when writing or checking a question by hand: `peek.py` prints
the text of a location of the corpus, `render.py` writes PDF pages as PNG for
the pages that must be read as images.

```bash
uv run python -I bench/tools/peek.py <maxchars> <id>:<page>[:<start>] ...
```

```bash
uv run python -I bench/tools/render.py <file.pdf> <outdir> <pages, e.g. 1,3-5> [scale] [crop]
```

Known limits: live sources (the HTML pages, two CSV files) will drift and
`download.py` will then report a mismatch; some answer values also occur
elsewhere in the corpus and are told apart only by the entity the question
names (`tools/uniqueness.py` lists them); no reference figures are published yet.

`tools/measure_chunking.py` measures the chunking on the parsed corpus without
any model, and `atlas evaluate bench/questions.yaml` scores the search once
the corpus is ingested.
