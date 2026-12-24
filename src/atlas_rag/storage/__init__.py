"""Storage adapters: the vector store and corpus file storage."""

from atlas_rag.storage.corpus_storage import (
    CorpusStorage,
    CorpusStorageError,
    LocalCorpusStorage,
    S3CorpusStorage,
    build_corpus_storage,
)
from atlas_rag.storage.qdrant_store import (
    TENANT_ID_FIELD,
    EmbedderMismatchError,
    QdrantStore,
    SearchHit,
    build_client,
)
from atlas_rag.storage.tenant_scoped_corpus_storage import (
    TENANT_STORAGE_PREFIX,
    TenantScopedCorpusStorage,
)
from atlas_rag.storage.tenant_scoped_store import (
    ISOLATION_MODE_PAYLOAD,
    TenantScopedStore,
    build_tenant_store,
)

__all__ = [
    "ISOLATION_MODE_PAYLOAD",
    "TENANT_ID_FIELD",
    "TENANT_STORAGE_PREFIX",
    "CorpusStorage",
    "CorpusStorageError",
    "EmbedderMismatchError",
    "LocalCorpusStorage",
    "QdrantStore",
    "S3CorpusStorage",
    "SearchHit",
    "TenantScopedCorpusStorage",
    "TenantScopedStore",
    "build_client",
    "build_corpus_storage",
    "build_tenant_store",
]
