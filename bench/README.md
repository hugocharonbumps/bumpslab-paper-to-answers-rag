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

Known limits: live sources (the HTML pages, two CSV files) will drift and
`download.py` will then report a mismatch; some answer values also occur
elsewhere in the corpus and are told apart only by the entity the question
names (`tools/uniqueness.py` lists them); no harness and no measurement yet.
