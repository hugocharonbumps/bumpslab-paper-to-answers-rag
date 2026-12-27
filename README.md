# Atlas — industrial RAG core, served over MCP

> **Status: pre-alpha.** It ingests and searches; it is not measured yet. See
> "What is missing".

Atlas is a multi-tenant retrieval core for the documents an industrial company
actually has: technical datasheets, manuals, drawings and schematics, scanned
PDFs, DOCX/PPTX, spreadsheets, HTML pages and e-mails (`.eml`). It is exposed
as an **MCP server** and an HTTP API, not as a chat application: your AI client (Claude, or any MCP host) asks, Atlas returns
sourced extracts, and the host writes the answer.

Every extract carries its `[file, page]` reference. Atlas does not promise
"zero hallucination"; it promises sources that are verifiable and traceable.

## What is inside

| Package | Role |
|---|---|
| `atlas_rag.ingestion` | Parsing (Docling), chunking, vision description of visual pages, dense + sparse embedding |
| `atlas_rag.retrieval` | Hybrid search (dense + keyword), rerank, coverage level |
| `atlas_rag.storage` | Qdrant store and object storage, both tenant-scoped by construction |
| `atlas_rag.catalog` | Document catalog (SQLAlchemy) |
| `atlas_rag.mcp` | MCP server: six read-only tools, four prompts, the operator's house rules |
| `atlas_rag.evaluation` | Scores the search on your own questions of known answer |

Spreadsheets are indexed as documents: Atlas finds and cites a row or a cell.
It does not compute over a workbook itself. An MCP host can: `fetch_document`
serves a whole sheet, 300 rows a call, and the host does the sum or the
ranking on what it has read (see the `compute_over_spreadsheet` prompt).

## Install

With Docker (Qdrant and the API, data kept in volumes):

```bash
cp env.example .env        # set ATLAS_API_KEY and the model keys
docker compose up -d
```

The first build downloads the parsing dependencies and takes several minutes;
the parsing models are fetched on the first document and kept in the volume.
Word 97-2003 files (`.doc`) are converted by LibreOffice (`soffice` on the
`PATH`); the image does not ship it, so a `.doc` fails there with that reason.
House rules are read from the data volume:
`docker compose cp rules.md atlas:/data/rules.md`, then restart the service.

Without Docker (Python 3.11+, [uv](https://docs.astral.sh/uv/)), everything in
local files under `./atlas_data` and `./qdrant_data`:

```bash
uv sync
export COHERE_API_KEY=...      # or local models, see "Choosing the models"
uv run atlas ingest ./my-documents
uv run atlas search "tightening torque of the M8 housing screws"
uv run atlas serve             # http://127.0.0.1:8000
```

In this mode the vector store is a local folder that one process opens at a
time: stop `atlas serve` before running `atlas ingest` or the MCP server, or
point `QDRANT_URL` at a Qdrant server.

## Use

**Command line.** `atlas ingest <file-or-folder>...` walks folders and keeps
each file's relative path as its identity. `atlas search "<question>" [--top N]
[--json]`.

**When a document changes.** The path is the identity: ingesting a path again
replaces the document, and the previous version stays searchable until the new
one is indexed. A file whose bytes have not changed is skipped (`--force` to
redo it, after a change of model for instance). `atlas sync <folder>` does the
same for a whole folder and lists the documents that are no longer in it;
`--prune` removes them. A new version saved under another name
(`manual_v2.pdf` next to `manual_v1.pdf`) is a second document: both are
searched until the old one is removed.

**HTTP API.** Every route but `/health` takes `Authorization: Bearer
$ATLAS_API_KEY`. `atlas serve` refuses to listen on anything but localhost
without a key.

| Route | |
|---|---|
| `POST /documents` | multipart field `file`; answers `202` at once, ingestion runs behind |
| `GET /documents?q=...&page=1&page_size=50`, `GET /documents/{id}` | the catalogue, 50 documents a page (200 at most), filtered by `q`, with each document's `status` (`pending` → `indexed`, or `failed` with the cause) |
| `DELETE /documents/{id}` | removes the extracts, the file and the catalogue row |
| `POST /search` | `{"query": "...", "top_n": 7}` → extracts, each with its `citation` and its `location` |
| `GET /documents/{id}/pages/{n}?quote=...` | the PDF page as a PNG, the quote outlined |

```bash
curl -H "Authorization: Bearer $ATLAS_API_KEY" -F file=@pump-manual.pdf http://127.0.0.1:8000/documents
curl -H "Authorization: Bearer $ATLAS_API_KEY" -H 'content-type: application/json' \
     -d '{"query": "maximum operating pressure"}' http://127.0.0.1:8000/search
```

**Where on the page.** A hit's `location` narrows `[file, page]` down:
`quote` is the sentence of the extract closest to the question, and `boxes` are
the rectangles it occupies on the page, as fractions of the page
(`left, top, right, bottom`, origin top-left). The boxes come from the PDF's
own text layer, not from a model. When the words are not found on the page (a
scan, a table the parser rebuilt, a non-PDF file) `boxes` is empty, never
approximate; when the question shares no word with the extract (another
language) `quote` is `null` and the boxes cover the whole extract.

**Measure it on your documents.** Write a few questions whose answer you
know (`questions.example.yaml` shows the format) and run
`atlas evaluate questions.yaml`: it reports how often the right document and
the right page come first, and how often the expected value is in the extracts
returned.

**MCP.** The same corpus, for an AI client, over stdio:

```bash
claude mcp add atlas -- uv run --project /path/to/atlas python -m atlas_rag.mcp
# with Docker:
claude mcp add atlas -- docker compose -f /path/to/atlas/docker-compose.yml exec -T atlas python -m atlas_rag.mcp
```

One process serves one tenant (`ATLAS_TENANT_ID`); tenants never see each
other's documents.

| Tool | What it returns |
|---|---|
| `search_corpus` | The extracts that best answer a question, each under its `[file, page N]` citation. Can be narrowed to one document, one language or one kind of extract (`text`, `table`, `image_page`, `mixed`). |
| `fetch_document` | The text of a document or of one page, in reading order, 300 extracts a call, with the total and the offset of the next call. |
| `fetch_page_image` | The image of one page, for the host to read a drawing or a scan itself. |
| `list_documents` | The catalogue, filtered by name or language. |
| `corpus_overview` | Documents, pages, extracts, file types, languages, last update. |
| `verify_answer` | Whether each citation of a drafted answer was really served. |

Four **prompts** carry a method the user picks in their client:
`answer_with_citations`, `summarize_document`, `compare_documents` and
`compute_over_spreadsheet`.

**House rules.** A corpus has conventions no model can guess: the unit torques
are quoted in, what a product family is called, the format answers must take.
Write them in `rules.md` (copy `rules.example.md`) and the server states them
to every client at connection, after the citation rule, and again in every
prompt. They add to the citation rule; they cannot relax it. `HOUSE_RULES_PATH`
names another file.

## With an AI coding agent

The repository ships four skills for [Claude Code](https://claude.com/claude-code),
in `.claude/skills/`. Open the folder in Claude Code and type:

| Command | What it does |
|---|---|
| `/setup` | Checks Python and uv, has you choose hosted or local models, writes `.env`, runs a first ingestion and search. |
| `/new-corpus` | Asks what your documents are, states what ingestion will cost before any paid call, ingests, and reports what was indexed. |
| `/house-rules` | Interviews you about vocabulary, units and answer format, and writes `rules.md`. |
| `/evaluate` | Helps you write questions of known answer, runs `atlas evaluate`, and explains each miss. |

`CLAUDE.md` holds the rules an agent follows when it changes the code.

## What is missing

- **No published figures.** `bench/` holds a corpus and its questions, but no
  reference result yet, and the Docker setup
  was written without being run (`docker compose config` and a build are the
  first things to check).
- Ingestion is one document at a time, in the API process.
- The query is searched as written: no rewriting or expansion by a model.
- No MCP over HTTP: the MCP server is a local stdio process.
- `.msg` e-mails and e-mail attachments are not read.
- The local-model path is unmeasured: one toy run (see "Choosing the models").

## Choosing the models

Which model does what is a setting. The hosted defaults stay the defaults until
a benchmark says otherwise.

| Stage | Setting | Choices |
|---|---|---|
| PDF parsing | `PDF_ENGINE` | `docling` (default), `mineru` |
| Embeddings | `EMBEDDING_PROVIDER` | `cohere` (default), `local`, `openai_compatible` |
| Rerank | `RERANK_PROVIDER` | `cohere` (default), `local` |
| Vision | `VISION_PROVIDER` | `anthropic` (default), `openai_compatible` |

- `local` runs sentence-transformers models on the machine (install the `local`
  extra); `EMBEDDING_MODEL` and `RERANK_MODEL` name them.
- `openai_compatible` talks to any server with the OpenAI routes — Ollama, vLLM,
  llama.cpp, or a hosted API — through `EMBEDDING_BASE_URL` / `VISION_BASE_URL`.
- A third-party model registers itself with `atlas_rag.providers.register_embedder`
  or `register_reranker`.

Vision is the one stage that costs per page: with `INGESTION_VISION_ENABLED=true`
(the default) and a vision key set, each page that carries a figure, a drawing or a scan is
one model call at ingestion. Set it to `false` to ingest without it. The
description only helps to find the page: it is never returned as content, the
page image is.

Three things change when you leave the defaults:

1. **A collection belongs to the embedder that filled it.** Changing the embedder
   means re-ingesting; the store refuses to mix two rather than answer wrong.
2. **Only Cohere Embed v4 reads the page image.** With a text-only embedder, a
   drawing is found through its vision description.
3. **Coverage is reported as `UNKNOWN`** without a reranker, and with any
   reranker other than the default: its thresholds were measured on Cohere
   Rerank scores only.

## Development

```bash
uv sync --all-extras --all-groups
uv run python -m pytest tests -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src/
```

[docs/architecture.md](docs/architecture.md) describes how the pieces fit,
[docs/configuration.md](docs/configuration.md) lists every setting;
[CONTRIBUTING.md](CONTRIBUTING.md) lists the conventions.

## License

Apache-2.0. See [LICENSE](LICENSE).
