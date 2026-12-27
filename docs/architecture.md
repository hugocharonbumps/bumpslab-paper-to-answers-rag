# Architecture

Atlas turns a folder of documents into extracts that can be searched and
cited. It has two paths: ingestion writes, retrieval reads. Both go through the
same tenant-scoped stores.

```
                 ┌──────────── ingestion ────────────┐
 file ──► parse ──► chunk ──► describe ──► embed ──► store
          pages     extracts   visual      dense +    Qdrant, files,
                               pages       sparse     catalogue

                 ┌──────────── retrieval ────────────┐
 question ──► embed ──► hybrid search ──► dedupe ──► rerank ──► extracts
                        dense + keyword                          + coverage
```

## Ingestion (`atlas_rag.ingestion`)

| Step | Module | What it does |
|---|---|---|
| Parse | `parser`, `mineru_engine`, `spreadsheet`, `email_message` | Turns a file into pages of Markdown text, with a page image for PDFs. Docling is the default PDF engine; MinerU is the alternative. Parsing runs in a child process (`isolated_parse`) so that a parser crash fails one document, not the server. |
| Check | `text_layer`, `zones`, `letterhead` | Detects a PDF text layer that cannot be trusted and falls back to OCR; finds table areas; finds the lines repeated on every page. |
| Chunk | `chunker` | Splits pages into extracts of bounded size. Headings stay with their content, a table is split on row boundaries and each part repeats the header rows. A page that is mostly an image becomes a visual extract. |
| Describe | `vision` | Optional. A vision model describes the pages that carry a figure, a drawing or a scan, so that what the figure shows can be found by text. The description is indexed and never served: the host reads the page image. One model call per page described. |
| Embed | `embedder`, `sparse` | One dense vector per extract (provider of your choice) and one sparse BM25 vector. |
| Store | `pipeline` | Writes the extracts, the original file and the page images, then marks the document as indexed. |

`pipeline.ingest_file` runs these steps for one document. A document is
identified by its path relative to the ingested folder; ingesting the same path
again replaces it, and a file whose bytes have not changed is skipped.

## Retrieval (`atlas_rag.retrieval`)

`pipeline.retrieve` embeds the question, runs a hybrid search (dense and
keyword results fused by Qdrant), drops extracts with the same text, reranks
what is left and reports a coverage level (`HIGH`, `MEDIUM`, `LOW` or
`UNKNOWN`) from the best rerank score. If the reranker is unavailable the
search order is kept and the result says so.

`locate` narrows a hit down from a page to a sentence and its rectangles on the
page, using the PDF's own text layer.

## Stores

| Store | Module | Holds |
|---|---|---|
| Vector store | `storage.qdrant_store`, `storage.tenant_scoped_store` | Extracts: vectors and payload (text, document, page, type). |
| File storage | `storage.corpus_storage`, `storage.tenant_scoped_corpus_storage` | Original files and page images, on disk or in an S3-compatible bucket. |
| Catalogue | `atlas_rag.catalog` | One row per document: path, title, language, status. SQLite by default, any SQLAlchemy database. |

Every store is opened for one tenant. The tenant-scoped wrappers add the tenant
to every read and write, so code above them cannot reach another tenant's data
by passing a different argument.

## Interfaces

| Interface | Module | |
|---|---|---|
| Command line | `atlas_rag.__main__` | `atlas ingest`, `atlas sync`, `atlas search`, `atlas evaluate`, `atlas serve` |
| HTTP API | `atlas_rag.api` | Documents and search, behind a bearer key |
| MCP server | `atlas_rag.mcp` | `search_corpus`, `fetch_document`, `fetch_page_image`, `list_documents`, `corpus_overview`, `verify_answer`, and four prompts, over stdio |

The MCP server never writes the answer. It returns extracts, each with its
`[file, page N]` citation, and `verify_answer` checks that the citations of a
drafted answer match extracts served in the same session
(`mcp.citation_registry`).

A search returns a handful of extracts, so nothing is computed from it. A host
that needs every row of a spreadsheet reads it with `fetch_document`, which
serves the extracts in reading order with an offset, and computes on its side.

The instructions stated at connection are the citation rule followed by the
operator's house rules (`mcp.house_rules`), read once at start from
`HOUSE_RULES_PATH`. The prompts (`mcp.prompts`) repeat them, because a host may
drop the instructions during a long conversation.

## Models

Embedding, rerank and vision models are chosen by settings
(`atlas_rag.providers`, `atlas_rag.config.settings`). A collection records the
embedder that filled it and refuses vectors from another one.
