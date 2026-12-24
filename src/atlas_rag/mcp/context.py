"""The tenant a tool call is served for."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from atlas_rag.catalog import DocumentCatalogStore
    from atlas_rag.storage import TenantScopedStore
    from atlas_rag.storage.tenant_scoped_corpus_storage import TenantScopedCorpusStorage


@dataclass(frozen=True)
class TenantContext:
    """Everything a tool handler needs to serve exactly one tenant.

    The transport builds it from the caller's credential. Every member is
    already scoped to ``tenant_id``, so a handler cannot read another tenant's
    data whatever arguments it receives.
    """

    tenant_id: str
    store: TenantScopedStore
    catalog: DocumentCatalogStore
    #: The tenant's files. ``None`` disables page images in search results.
    storage: TenantScopedCorpusStorage | None = None


if TYPE_CHECKING:
    TenantContextResolver = Callable[[], TenantContext]
    """Returns the tenant of the call being served. It takes no argument: the
    authenticated transport is the only source of a tenant."""
