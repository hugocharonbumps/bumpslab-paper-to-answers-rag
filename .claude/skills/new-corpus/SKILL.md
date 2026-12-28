---
name: new-corpus
description: Ingests a folder of documents into Atlas with the user in control of the cost. Asks what the documents are, counts them, states what ingestion will cost before any paid call, ingests, and reports what was indexed and what failed. Use when the user says "ingest my documents", "index this folder", "add documents" or "load the corpus".
---

# New corpus

The goal: the user's documents are indexed, they know what it cost, and they
know which documents did not go in and why. Write what you learn in
`corpus-notes.md` at the root, so the next session does not ask again.

## 1. What are the documents?

Ask, one question at a time:

1. Which folder? (Its sub-folders are read too; the relative path of a file is
   its identity.)
2. What kinds of documents: manuals, data sheets, drawings, scans,
   spreadsheets, e-mails?
3. Which languages?
4. Are there drawings, wiring diagrams or scanned pages that people ask
   questions about? This decides whether vision is worth its cost.
5. Is anything in the folder confidential enough that it must not be sent to a
   hosted model? If so, stop and propose local models (`/setup`).

## 2. Count before spending

Count the files by extension (`find <folder> -type f | sed 's/.*\.//' | sort | uniq -c`)
and the PDF pages if `pdfinfo` is available. Report the count, and which files
Atlas will skip (it reads PDF, DOCX, DOC when LibreOffice is installed, PPTX, XLSX and XLSM, CSV and TSV,
HTML, Markdown, text, `.eml`, PNG and JPEG; not `.msg`, and not the
attachments of an e-mail).

## 3. State the cost, then wait

Read the providers from `.env` without printing keys. Then tell the user:

- **Local models**: no cost; expect minutes per document on a machine without
  a GPU.
- **Hosted embeddings**: paid per page, a fraction of a cent each.
- **Vision** (`INGESTION_VISION_ENABLED=true`): one paid call for every page
  that carries a figure, a drawing or a scan, a few cents each. On a mixed
  technical corpus roughly one page in eight is described; on a folder of
  drawings, nearly every page is.

Give a low and a high estimate from the page count, name what they depend on,
and point to the provider's price page for the exact rate. **Do not start a
paid ingestion until the user says to.** If they hesitate, propose a sample of
ten documents first.

## 4. Ingest

```bash
uv run atlas sync <folder>
```

`sync` ingests what is new or changed, skips what is unchanged, and lists the
documents that are in the corpus but no longer in the folder (`--prune`
removes them: ask before using it). For a large folder run it in the
background and report progress from its output.

## 5. Report

From the output and `uv run atlas search "<term>" --json`:

- how many documents went in, were unchanged, and failed, with the reason for
  each failure;
- every warning printed, grouped by kind;
- three searches on questions the user suggests, with the citations returned.

Do not call the corpus "ready" on a clean ingestion alone. Offer `/evaluate`
to measure it on real questions, and `/house-rules` if the answers will need
the company's vocabulary or units.
