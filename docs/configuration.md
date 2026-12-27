# Configuration

Atlas is configured through environment variables, or the same names in a
`.env` file in the working directory. Every variable is optional: the default
is given in the tables below. Names are not case-sensitive.

`LOG_LEVEL`, `LOG_FORMAT`, `ATLAS_MINERU_BIN` and `ATLAS_MINERU_TIER` are read
from the environment only, not from `.env`.

`atlas_rag.config.Settings` is the source of this page; a test fails when a
setting is missing here.

## Process

| Variable | Default | Meaning |
|---|---|---|
| `ATLAS_API_KEY` | none | Secret every HTTP call sends as `Authorization: Bearer <key>`. Without it `atlas serve` only listens on localhost. |
| `ATLAS_TENANT_ID` | `DEFAULT_TENANT_ID` | Tenant the process works in. The `--tenant` option overrides it. |
| `DEFAULT_TENANT_ID` | `default` | Tenant used when none is named. |
| `DATABASE_URL` | `sqlite+aiosqlite:///./atlas_data/atlas.db` | Document catalogue. A PostgreSQL URL needs the `postgres` extra. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |
| `LOG_FORMAT` | `console` | `console` or `json`. |

## Parsing

| Variable | Default | Meaning |
|---|---|---|
| `PDF_ENGINE` | `docling` | Engine that reads PDFs: `docling` or `mineru`. |
| `INGESTION_PARSE_TIMEOUT_S` | `3600` | Seconds a document may take to parse before it fails. `0` waits for as long as it takes. |
| `ATLAS_MINERU_BIN` | `mineru-kit` | MinerU executable, when `PDF_ENGINE=mineru`. |
| `ATLAS_MINERU_TIER` | MinerU's choice | MinerU quality tier: `flash`, `basic`, `standard` or `advanced`. |

## Embeddings

| Variable | Default | Meaning |
|---|---|---|
| `EMBEDDING_PROVIDER` | `cohere` | `cohere`, `local` (sentence-transformers, needs the `local` extra) or `openai_compatible`. |
| `EMBEDDING_MODEL` | provider default | Model of the `local` and `openai_compatible` providers. |
| `EMBEDDING_BASE_URL` | none | Base URL of the `openai_compatible` server, up to and including `/v1`. |
| `EMBEDDING_API_KEY` | none | Key of the `openai_compatible` server. |
| `EMBEDDING_DIMENSIONS` | `0` | Vector size of the `openai_compatible` model. `0` asks the server. |
| `EMBEDDING_QUERY_PREFIX` | none | Text the model expects in front of a query. |
| `EMBEDDING_DOCUMENT_PREFIX` | none | Text the model expects in front of a document. |
| `COHERE_API_KEY` | none | Key for Cohere embeddings and rerank. |
| `COHERE_EMBED_MODEL` | `embed-v4.0` | Cohere embedding model. |
| `COHERE_EMBED_DIMENSIONS` | `1024` | Vector size asked from Cohere. |
| `COHERE_EMBED_BATCH_SIZE` | `96` | Texts sent per embedding request. |

A collection belongs to the embedder that filled it: changing any of these
means ingesting again.

## Rerank

| Variable | Default | Meaning |
|---|---|---|
| `RERANK_PROVIDER` | `cohere` | `cohere`, `local` (a cross-encoder) or `none`. |
| `RERANK_MODEL` | provider default | Model of the `local` provider. |
| `COHERE_RERANK_MODEL` | `rerank-v3.5` | Cohere rerank model. |

## Vision

| Variable | Default | Meaning |
|---|---|---|
| `INGESTION_VISION_ENABLED` | `true` | Describe the pages that carry a figure, a drawing or a scan at ingestion. One paid model call per page described. |
| `VISION_PROVIDER` | `anthropic` | `anthropic` or `openai_compatible`. |
| `VISION_MODEL` | `ANTHROPIC_MODEL_DEFAULT` | Vision model. Required for an `openai_compatible` server. |
| `VISION_BASE_URL` | none | Base URL of the `openai_compatible` server. |
| `VISION_API_KEY` | none | Key of the `openai_compatible` server. |
| `ANTHROPIC_API_KEY` | none | Key for Anthropic vision. Without a key no page is described. |
| `ANTHROPIC_MODEL_DEFAULT` | `claude-sonnet-4-6` | Anthropic model used when `VISION_MODEL` is empty. |
| `INGESTION_VISION_MAX_TEXT_CHARS` | `0` | `0` describes every page that carries a figure, a drawing or a scan. A positive value skips those with at least that many characters of text: cheaper, but the figures on such pages are not read. |
| `INGESTION_VISION_DRAWINGS` | `true` | With a positive `INGESTION_VISION_MAX_TEXT_CHARS`, still describe drawings. |
| `INGESTION_VISION_MAX_PAGES` | `100` | Most pages described per document. |
| `INGESTION_VISION_CONTEXT_CHARS` | `1500` | Characters of the page's own text given to the model as context. |
| `INGESTION_VISION_CONCURRENCY` | `4` | Pages described in parallel. |

## Vector store

| Variable | Default | Meaning |
|---|---|---|
| `QDRANT_URL` | `embedded:./qdrant_data` | `embedded:<folder>` runs Qdrant in-process, one process at a time; anything else is the URL of a Qdrant server. |
| `QDRANT_API_KEY` | none | Key of the Qdrant server. |
| `QDRANT_COLLECTION` | `atlas_docs` | Collection name. |

## Files

| Variable | Default | Meaning |
|---|---|---|
| `CORPUS_STORAGE_BACKEND` | `local` | `local` (a folder) or `s3` (needs the `s3` extra). |
| `CORPUS_PATH` | `./atlas_data/files` | Folder of the `local` backend. |
| `S3_ENDPOINT_URL` | none | Endpoint of an S3-compatible service. Empty for AWS. |
| `S3_BUCKET` | none | Bucket name. Required by the `s3` backend. |
| `S3_ACCESS_KEY_ID` | none | Access key. |
| `S3_SECRET_ACCESS_KEY` | none | Secret key. |
| `S3_REGION` | none | Region. |
| `S3_PREFIX` | none | Key prefix inside the bucket. |

## Retrieval

| Variable | Default | Meaning |
|---|---|---|
| `RETRIEVAL_TOP_K_INITIAL` | `20` | Candidates fetched from the store. |
| `RETRIEVAL_TOP_K_RERANKED` | `7` | Extracts kept after rerank. |
| `COVERAGE_HIGH_THRESHOLD` | `0.5` | Rerank score of the best hit from which coverage is `HIGH`. |
| `COVERAGE_MEDIUM_THRESHOLD` | `0.25` | Score from which coverage is `MEDIUM`; below it is `LOW`. |

## MCP

| Variable | Default | Meaning |
|---|---|---|
| `MCP_RETURN_PAGE_IMAGES` | `true` | Attach the page image of a hit to `search_corpus` results, and serve `fetch_page_image`. |
| `MCP_MAX_PAGE_IMAGES` | `3` | Most images attached to one result. |
| `MCP_PAGE_IMAGE_MAX_PX` | `1568` | Longest side of an attached image, in pixels. |
| `HOUSE_RULES_PATH` | `rules.md` | Text file of the operator's rules, stated to every MCP client after the citation rule. Relative to the directory the server starts in. Ignored when absent; cut at 4,000 characters. |
