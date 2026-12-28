"""Configuration, read from the environment.

Every field of :class:`Settings` is set by the environment variable of the same
name in upper case (``QDRANT_URL`` for ``qdrant_url``), or by a line of a
``.env`` file in the working directory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """The settings of one process."""

    model_config = SettingsConfigDict(
        env_file=(".env.local", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Parsing ---------------------------------------------------------
    #: Engine that reads PDFs: ``docling`` or ``mineru``.
    pdf_engine: str = "docling"

    #: Seconds a document may take to parse before it fails. Ingestions run
    #: one at a time, so a parse that hangs blocks the next ones. 0 waits
    #: for as long as it takes.
    ingestion_parse_timeout_s: int = 3600

    # --- Embeddings ------------------------------------------------------
    #: ``cohere``, ``local`` (sentence-transformers) or ``openai_compatible``.
    embedding_provider: str = "cohere"
    #: Model name for the ``local`` and ``openai_compatible`` providers. Empty
    #: selects the provider's default.
    embedding_model: str = ""
    #: Base URL of the ``openai_compatible`` server, up to and including ``/v1``.
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = Field(default=SecretStr(""))
    #: Vector size of the ``openai_compatible`` model. 0 asks the server.
    embedding_dimensions: int = 0
    #: Text some models expect in front of a query, and of a document.
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""

    cohere_api_key: SecretStr = Field(default=SecretStr(""))
    cohere_embed_model: str = "embed-v4.0"
    cohere_embed_dimensions: int = 1024
    #: Texts sent per embedding request.
    cohere_embed_batch_size: int = 96

    # --- Rerank ----------------------------------------------------------
    #: ``cohere``, ``local`` (a cross-encoder) or ``none``.
    rerank_provider: str = "cohere"
    #: Model name for the ``local`` provider. Empty selects its default.
    rerank_model: str = ""
    cohere_rerank_model: str = "rerank-v3.5"

    # --- Vision ----------------------------------------------------------
    #: Describe the pages that carry a figure, a drawing or a scan with a
    #: vision model at ingestion. Each page described is one model call.
    ingestion_vision_enabled: bool = True
    #: ``anthropic`` or ``openai_compatible``.
    vision_provider: Literal["anthropic", "openai_compatible"] = "anthropic"
    #: Model name. Empty selects ``anthropic_model_default`` for Anthropic; it
    #: is required for an ``openai_compatible`` server.
    vision_model: str = ""
    vision_base_url: str = ""
    vision_api_key: SecretStr = Field(default=SecretStr(""))
    anthropic_api_key: SecretStr = Field(default=SecretStr(""))
    anthropic_model_default: str = "claude-sonnet-4-6"
    #: 0 describes every page that carries a figure, a drawing or a scan. A
    #: positive value skips those with at least that many characters of text,
    #: to spend less: the figures on such pages are then not read.
    ingestion_vision_max_text_chars: int = 0
    #: With a positive ``ingestion_vision_max_text_chars``, still describe
    #: drawings: their text layer is a flat stream of labels.
    ingestion_vision_drawings: bool = True
    #: Most pages described per document. Pages beyond it are indexed without
    #: a description and the ingestion report says how many.
    ingestion_vision_max_pages: int = 100
    #: Characters of the page's own text given to the vision model as context.
    ingestion_vision_context_chars: int = 1500
    #: Pages described in parallel.
    ingestion_vision_concurrency: int = 4

    # --- Vector store ----------------------------------------------------
    #: ``embedded:<folder>`` runs Qdrant in-process and stores it in the
    #: folder; anything else is the URL of a Qdrant server.
    qdrant_url: str = "embedded:./qdrant_data"
    qdrant_api_key: SecretStr = Field(default=SecretStr(""))
    qdrant_collection: str = "atlas_docs"

    # --- Process ---------------------------------------------------------
    #: Secret every HTTP call sends as ``Authorization: Bearer <key>``. Empty
    #: leaves the API open, which ``atlas serve`` only allows on localhost.
    atlas_api_key: SecretStr = Field(default=SecretStr(""))
    #: Tenant the process works in. Empty selects ``default_tenant_id``.
    atlas_tenant_id: str = ""
    #: Document catalogue. A PostgreSQL URL needs the ``postgres`` extra.
    database_url: str = "sqlite+aiosqlite:///./atlas_data/atlas.db"

    # --- Tenancy and files -----------------------------------------------
    #: The tenant served when none is named.
    default_tenant_id: str = "default"
    #: Folder the ingested files are kept in. ``None`` selects
    #: ``./atlas_data/files``.
    corpus_path: Path | None = None
    #: Where ingested files are kept: on disk, or in an S3-compatible bucket.
    corpus_storage_backend: Literal["local", "s3"] = "local"
    s3_endpoint_url: str | None = None
    s3_bucket: str | None = None
    s3_access_key_id: SecretStr = Field(default=SecretStr(""))
    s3_secret_access_key: SecretStr = Field(default=SecretStr(""))
    s3_region: str | None = None
    #: Key prefix inside the bucket.
    s3_prefix: str = ""

    # --- Retrieval -------------------------------------------------------
    #: Candidates fetched from the store, and extracts kept after rerank.
    retrieval_top_k_initial: int = 20
    retrieval_top_k_reranked: int = 7
    #: Rerank score of the best hit from which coverage is HIGH, and MEDIUM.
    #: Below the second it is LOW.
    coverage_high_threshold: float = 0.5
    coverage_medium_threshold: float = 0.25

    # --- MCP -------------------------------------------------------------
    #: Attach the page image of a hit to ``search_corpus`` results.
    mcp_return_page_images: bool = True
    #: Most images attached to one result.
    mcp_max_page_images: int = 3
    #: Longest side of an attached image, in pixels.
    mcp_page_image_max_px: int = 1568
    #: A text file of rules the operator adds to the server instructions
    #: (vocabulary, units, answer format). Ignored when the file is absent.
    house_rules_path: str = "rules.md"

    @property
    def qdrant_is_embedded(self) -> bool:
        """Whether Qdrant runs in-process."""
        return self.qdrant_url.startswith("embedded:")

    @property
    def qdrant_embedded_path(self) -> Path:
        """The folder of the in-process Qdrant.

        Raises:
            ValueError: If Qdrant is a server.
        """
        if not self.qdrant_is_embedded:
            raise ValueError("qdrant_url is not embedded mode")
        return Path(self.qdrant_url.removeprefix("embedded:"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The settings of this process, read once."""
    return Settings()
