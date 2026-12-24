"""Ingestion sub-package: parsing, chunking, embedding."""

from atlas_rag.ingestion.chunker import (
    Chunk,
    ChunkMetadata,
    ChunkType,
    DocumentMeta,
    build_visual_header,
    chunk_document,
    chunk_document_as_images,
    embedding_text,
    fill_language,
    find_document_title,
)
from atlas_rag.ingestion.embedder import (
    EmbeddedChunk,
    EmbeddingError,
    embed_chunks,
    embed_queries,
    embed_query,
    embed_query_sparse,
)
from atlas_rag.ingestion.isolated_parse import parse_document_isolated
from atlas_rag.ingestion.parser import (
    ParsedDocument,
    ParsedMetadata,
    ParsedPage,
    ParserError,
    parse_doc_document,
    parse_document,
    parse_image_document,
    parse_pdf,
    parse_text_document,
)
from atlas_rag.ingestion.sparse import HashedBM25, SparseEncoder, SparseVec, tokenize
from atlas_rag.ingestion.vision import (
    SchemaDescription,
    VisionError,
    describe_schema,
)

__all__ = [
    "Chunk",
    "ChunkMetadata",
    "ChunkType",
    "DocumentMeta",
    "EmbeddedChunk",
    "EmbeddingError",
    "HashedBM25",
    "ParsedDocument",
    "ParsedMetadata",
    "ParsedPage",
    "ParserError",
    "SchemaDescription",
    "SparseEncoder",
    "SparseVec",
    "VisionError",
    "build_visual_header",
    "chunk_document",
    "chunk_document_as_images",
    "describe_schema",
    "embed_chunks",
    "embed_queries",
    "embed_query",
    "embed_query_sparse",
    "embedding_text",
    "fill_language",
    "find_document_title",
    "parse_doc_document",
    "parse_document",
    "parse_document_isolated",
    "parse_image_document",
    "parse_pdf",
    "parse_text_document",
    "tokenize",
]
