"""In-memory record of the ``[file, page]`` citations served per session.

``search_corpus`` and ``fetch_document`` return extracts to the host, which
writes its answer later and may call ``verify_answer`` on it. The registry
remembers which citations each ``(tenant, session)`` was served, so that
``verify_answer`` can tell a citation the server returned from one it did not.

One registry is built per server, so per process. It is never persisted.

Memory is bounded by three LRU caps: citations per session, sessions per
tenant, and tenants per process. Eviction is partitioned by tenant: a tenant's
activity only evicts its own sessions and citations. An evicted citation later
reads as "unresolved", like one that was never served.

An empty pool is reported as ``pool_available=False``. The caller must present
that as an undetermined result, not as "no problem found".
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from atlas_rag.utils.citations import CITATION_RE, citation_key
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable

logger = get_logger(__name__)

MAX_CITATIONS_PER_SESSION = 200
"""Distinct ``(filename, page)`` pairs kept per session bucket."""

MAX_SESSIONS_PER_TENANT = 40
"""Distinct session buckets kept per tenant."""

MAX_TENANTS = 50
"""Distinct tenants kept per process."""

CitationStatus = Literal["verified", "unresolved"]


@dataclass(frozen=True)
class CitationVerdict:
    """One ``[filename, page]`` literal found in a checked text, and its verdict.

    ``status`` says whether the literal matches an extract served to this
    session. It says nothing about whether the surrounding sentence is true.
    """

    literal: str
    filename: str
    page: int
    status: CitationStatus


@dataclass(frozen=True)
class VerifyResult:
    """The outcome of checking a text's citations against one session's pool."""

    pool_available: bool
    checked: list[CitationVerdict]

    @property
    def unresolved(self) -> list[CitationVerdict]:
        """The citations that did not resolve."""
        return [c for c in self.checked if c.status == "unresolved"]


class CitationRegistry:
    """Bounded memory of the citations served to each ``(tenant, session)``.

    A two-level LRU: tenants, then sessions within a tenant. Methods are
    synchronous and never await, so no lock is needed under asyncio.
    """

    def __init__(
        self,
        *,
        max_per_session: int = MAX_CITATIONS_PER_SESSION,
        max_sessions_per_tenant: int = MAX_SESSIONS_PER_TENANT,
        max_tenants: int = MAX_TENANTS,
    ) -> None:
        if max_per_session < 1:
            raise ValueError("max_per_session must be >= 1.")
        if max_sessions_per_tenant < 1:
            raise ValueError("max_sessions_per_tenant must be >= 1.")
        if max_tenants < 1:
            raise ValueError("max_tenants must be >= 1.")
        self._max_per_session = max_per_session
        self._max_sessions_per_tenant = max_sessions_per_tenant
        self._max_tenants = max_tenants
        # tenant_id -> (session_key -> (filename, page) -> None), each level
        # its own recency-ordered OrderedDict.
        self._tenants: OrderedDict[str, OrderedDict[str, OrderedDict[tuple[str, int], None]]] = (
            OrderedDict()
        )

    def _tenant_bucket(
        self, tenant_id: str
    ) -> OrderedDict[str, OrderedDict[tuple[str, int], None]]:
        """Return the session table of ``tenant_id``, creating it if needed.

        Refreshes the tenant's recency. When a new tenant exceeds the cap, the
        least recently used tenant is evicted.
        """
        tenant_sessions = self._tenants.get(tenant_id)
        if tenant_sessions is not None:
            self._tenants.move_to_end(tenant_id)
            return tenant_sessions
        if len(self._tenants) >= self._max_tenants:
            evicted_tenant_id, _ = self._tenants.popitem(last=False)
            logger.info("mcp_citation_registry_tenant_evicted", tenant_id=evicted_tenant_id)
        tenant_sessions = OrderedDict()
        self._tenants[tenant_id] = tenant_sessions
        return tenant_sessions

    def _session_bucket(
        self,
        tenant_sessions: OrderedDict[str, OrderedDict[tuple[str, int], None]],
        session_key: str,
    ) -> OrderedDict[tuple[str, int], None]:
        """Return the citation bucket of ``session_key``, creating it if needed.

        When a new session exceeds the cap, the least recently used session of
        the same tenant is evicted.
        """
        bucket = tenant_sessions.get(session_key)
        if bucket is not None:
            tenant_sessions.move_to_end(session_key)
            return bucket
        if len(tenant_sessions) >= self._max_sessions_per_tenant:
            tenant_sessions.popitem(last=False)
        bucket = OrderedDict()
        tenant_sessions[session_key] = bucket
        return bucket

    def record(self, tenant_id: str, session_key: str, texts: Iterable[str]) -> int:
        """Record every ``[filename, page]`` literal found in ``texts`` as served.

        Call it with text the server just returned to a client. A citation
        already in the bucket has its recency refreshed.

        Returns:
            The number of citation literals matched in ``texts``, repeats
            included.
        """
        tenant_sessions = self._tenant_bucket(tenant_id)
        bucket = self._session_bucket(tenant_sessions, session_key)

        recorded = 0
        for text in texts:
            for match in CITATION_RE.finditer(text):
                key = citation_key(match.group(1), int(match.group(2)))
                bucket.pop(key, None)  # re-inserted below to refresh its recency
                bucket[key] = None
                recorded += 1
                if len(bucket) > self._max_per_session:
                    bucket.popitem(last=False)
        return recorded

    def verify(self, tenant_id: str, session_key: str, text: str) -> VerifyResult:
        """Check every ``[filename, page]`` literal in ``text`` against the pool.

        Read-only: it does not refresh recency and creates no tenant or
        session entry.

        Args:
            tenant_id: The calling tenant, as resolved by the server.
            session_key: The session bucket of this call.
            text: Text to scan for ``[filename, page]`` literals, typically
                the host's draft answer.

        Returns:
            One verdict per literal found, and whether the pool held anything.
        """
        tenant_sessions = self._tenants.get(tenant_id)
        bucket = tenant_sessions.get(session_key) if tenant_sessions is not None else None
        pool_available = bool(bucket)

        checked: list[CitationVerdict] = []
        for match in CITATION_RE.finditer(text):
            filename = match.group(1).strip()
            page = int(match.group(2))
            verified = bucket is not None and citation_key(filename, page) in bucket
            checked.append(
                CitationVerdict(
                    literal=match.group(0),
                    filename=filename,
                    page=page,
                    status="verified" if verified else "unresolved",
                )
            )
        return VerifyResult(pool_available=pool_available, checked=checked)
