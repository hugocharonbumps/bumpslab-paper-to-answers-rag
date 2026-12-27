"""The citation registry: matching, bounds, eviction, recency, empty pool."""

from __future__ import annotations

import pytest

from atlas_rag.mcp.citation_registry import CitationRegistry, CitationVerdict

_TENANT_A = "tenant-a"
_TENANT_B = "tenant-b"
_SESSION_1 = "session-1"
_SESSION_2 = "session-2"


def test_a_recorded_citation_verifies() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\nLe prix est de 366,50 CHF."])

    result = registry.verify(_TENANT_A, _SESSION_1, "Le prix est [devis.pdf, page 1].")

    assert result.pool_available is True
    assert result.checked == [CitationVerdict("[devis.pdf, page 1]", "devis.pdf", 1, "verified")]
    assert result.unresolved == []


def test_pool_available_is_false_when_nothing_was_ever_recorded() -> None:
    registry = CitationRegistry()

    result = registry.verify(_TENANT_A, _SESSION_1, "Cote 22,09 mm [devis.pdf, page 1].")

    assert result.pool_available is False
    assert len(result.checked) == 1
    assert result.checked[0].status == "unresolved"


def test_a_citation_absent_from_a_non_empty_pool_is_unresolved() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\nLe prix est de 366,50 CHF."])

    result = registry.verify(_TENANT_A, _SESSION_1, "Cote 22,09 mm [ghost.pdf, page 9].")

    assert result.pool_available is True  # the pool is not empty: this citation is absent
    assert result.checked[0].status == "unresolved"


def test_wrong_page_for_a_real_document_is_unresolved() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\nLe prix est de 366,50 CHF."])

    result = registry.verify(_TENANT_A, _SESSION_1, "Cote 22,09 mm [devis.pdf, page 4].")

    assert result.checked[0].status == "unresolved"


def test_text_without_citation_gives_an_empty_checked_list() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\ntexte"])

    result = registry.verify(_TENANT_A, _SESSION_1, "Aucune citation ici.")

    assert result.checked == []
    assert result.unresolved == []


def test_a_repeated_citation_gives_one_verdict_per_occurrence() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\ntexte"])

    result = registry.verify(
        _TENANT_A, _SESSION_1, "A [devis.pdf, page 1] et encore B [devis.pdf, page 1]."
    )

    assert len(result.checked) == 2
    assert all(c.status == "verified" for c in result.checked)


def test_accepts_the_citation_forms_of_the_shared_pattern() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[plan-cage.pdf, page 3]\ntexte"])

    result = registry.verify(_TENANT_A, _SESSION_1, "Cote [plan-cage.pdf, p.3 (vue de dessus)].")

    assert result.checked[0].status == "verified"


# --- Isolation between tenants and between sessions ---


def test_citation_does_not_verify_for_another_tenant_with_the_same_session_key() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[secret-a.pdf, page 1]\ntexte"])

    result = registry.verify(_TENANT_B, _SESSION_1, "Valeur [secret-a.pdf, page 1].")

    assert result.pool_available is False
    assert result.checked[0].status == "unresolved"

    # Tenant A, same session, still resolves it.
    own = registry.verify(_TENANT_A, _SESSION_1, "Valeur [secret-a.pdf, page 1].")
    assert own.checked[0].status == "verified"


def test_citation_does_not_verify_in_another_session_of_the_same_tenant() -> None:
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, ["[devis.pdf, page 1]\ntexte"])

    result = registry.verify(_TENANT_A, _SESSION_2, "Valeur [devis.pdf, page 1].")

    assert result.pool_available is False
    assert result.checked[0].status == "unresolved"


# --- Bounds ---


def test_per_session_cap_evicts_the_oldest_distinct_citation_first() -> None:
    registry = CitationRegistry(max_per_session=2, max_sessions_per_tenant=10, max_tenants=10)
    registry.record(_TENANT_A, _SESSION_1, ["[a.pdf, page 1]"])
    registry.record(_TENANT_A, _SESSION_1, ["[b.pdf, page 1]"])
    registry.record(_TENANT_A, _SESSION_1, ["[c.pdf, page 1]"])  # evicts a.pdf

    result = registry.verify(
        _TENANT_A, _SESSION_1, "[a.pdf, page 1] [b.pdf, page 1] [c.pdf, page 1]"
    )

    statuses = {c.filename: c.status for c in result.checked}
    # Dropped, not made up: the registry does not say "unresolved" of what it forgot.
    assert statuses == {"a.pdf": "undetermined", "b.pdf": "verified", "c.pdf": "verified"}
    assert result.unresolved == [] and len(result.undetermined) == 1


def test_the_cap_holds_a_long_document_read_whole() -> None:
    """A document of 1000 pages read through fetch_document stays verifiable."""
    registry = CitationRegistry()
    registry.record(_TENANT_A, _SESSION_1, [f"[long.pdf, page {n}]" for n in range(1, 1001)])
    result = registry.verify(_TENANT_A, _SESSION_1, "[long.pdf, page 1] [ghost.pdf, page 1]")
    assert [c.status for c in result.checked] == ["verified", "unresolved"]


def test_citing_an_entry_again_refreshes_its_recency() -> None:
    registry = CitationRegistry(max_per_session=2, max_sessions_per_tenant=10, max_tenants=10)
    registry.record(_TENANT_A, _SESSION_1, ["[a.pdf, page 1]"])
    registry.record(_TENANT_A, _SESSION_1, ["[b.pdf, page 1]"])
    registry.record(_TENANT_A, _SESSION_1, ["[a.pdf, page 1]"])  # refreshes a.pdf
    registry.record(_TENANT_A, _SESSION_1, ["[c.pdf, page 1]"])  # must evict b.pdf, not a.pdf

    result = registry.verify(
        _TENANT_A, _SESSION_1, "[a.pdf, page 1] [b.pdf, page 1] [c.pdf, page 1]"
    )

    statuses = {c.filename: c.status for c in result.checked}
    assert statuses == {"a.pdf": "verified", "b.pdf": "undetermined", "c.pdf": "verified"}


def test_session_cap_evicts_the_least_recent_session_of_the_tenant() -> None:
    registry = CitationRegistry(max_per_session=10, max_sessions_per_tenant=2, max_tenants=10)
    registry.record(_TENANT_A, "s1", ["[a.pdf, page 1]"])
    registry.record(_TENANT_A, "s2", ["[b.pdf, page 1]"])
    registry.record(_TENANT_A, "s3", ["[c.pdf, page 1]"])  # evicts s1

    evicted = registry.verify(_TENANT_A, "s1", "[a.pdf, page 1]")
    survivor = registry.verify(_TENANT_A, "s3", "[c.pdf, page 1]")

    assert evicted.pool_available is False
    assert survivor.pool_available is True
    assert survivor.checked[0].status == "verified"


def test_a_session_used_again_is_not_the_next_evicted() -> None:
    registry = CitationRegistry(max_per_session=10, max_sessions_per_tenant=2, max_tenants=10)
    registry.record(_TENANT_A, "s1", ["[a.pdf, page 1]"])
    registry.record(_TENANT_A, "s2", ["[b.pdf, page 1]"])
    registry.record(_TENANT_A, "s1", ["[a2.pdf, page 1]"])  # s2 is now the least recent
    registry.record(_TENANT_A, "s3", ["[c.pdf, page 1]"])  # must evict s2, not s1

    assert registry.verify(_TENANT_A, "s1", "[a.pdf, page 1]").checked[0].status == "verified"
    assert registry.verify(_TENANT_A, "s2", "[b.pdf, page 1]").pool_available is False
    assert registry.verify(_TENANT_A, "s3", "[c.pdf, page 1]").checked[0].status == "verified"


def test_tenant_cap_evicts_the_least_recent_tenant() -> None:
    registry = CitationRegistry(max_per_session=10, max_sessions_per_tenant=10, max_tenants=2)
    registry.record("t1", "s", ["[a.pdf, page 1]"])
    registry.record("t2", "s", ["[b.pdf, page 1]"])
    registry.record("t3", "s", ["[c.pdf, page 1]"])  # evicts t1

    evicted = registry.verify("t1", "s", "[a.pdf, page 1]")
    survivor = registry.verify("t3", "s", "[c.pdf, page 1]")

    assert evicted.pool_available is False
    assert survivor.checked[0].status == "verified"


def test_a_tenant_used_again_is_not_the_next_evicted() -> None:
    registry = CitationRegistry(max_per_session=10, max_sessions_per_tenant=10, max_tenants=2)
    registry.record("t1", "s", ["[a.pdf, page 1]"])
    registry.record("t2", "s", ["[b.pdf, page 1]"])
    registry.record("t1", "s2", ["[a2.pdf, page 1]"])  # t2 is now the least recent
    registry.record("t3", "s", ["[c.pdf, page 1]"])  # must evict t2, not t1

    assert registry.verify("t1", "s", "[a.pdf, page 1]").checked[0].status == "verified"
    assert registry.verify("t2", "s", "[b.pdf, page 1]").pool_available is False
    assert registry.verify("t3", "s", "[c.pdf, page 1]").checked[0].status == "verified"


def test_constructor_rejects_non_positive_bounds() -> None:
    with pytest.raises(ValueError):
        CitationRegistry(max_per_session=0)
    with pytest.raises(ValueError):
        CitationRegistry(max_sessions_per_tenant=0)
    with pytest.raises(ValueError):
        CitationRegistry(max_tenants=0)


def test_record_returns_the_count_of_literals_matched() -> None:
    registry = CitationRegistry()
    count = registry.record(
        _TENANT_A, _SESSION_1, ["[a.pdf, page 1]\ntexte", "[a.pdf, page 1] et [b.pdf, page 2]"]
    )
    assert count == 3  # matches are counted, not distinct citations


# --- Eviction never crosses tenants ---


def test_one_tenants_session_flood_does_not_evict_another_tenants_pool() -> None:
    """Tenant A opens far more sessions than its cap; tenant B's pool survives."""
    registry = CitationRegistry(max_per_session=10, max_sessions_per_tenant=5, max_tenants=10)

    registry.record(_TENANT_B, _SESSION_1, ["[victim.pdf, page 1]\ntexte"])

    for i in range(50):  # ten times tenant A's cap
        registry.record(_TENANT_A, f"flood-{i}", [f"[a{i}.pdf, page 1]\ntexte"])

    victim = registry.verify(_TENANT_B, _SESSION_1, "Valeur [victim.pdf, page 1].")
    assert victim.pool_available is True
    assert victim.checked[0].status == "verified"

    # Tenant A's own oldest sessions were evicted.
    oldest_a = registry.verify(_TENANT_A, "flood-0", "[a0.pdf, page 1]")
    newest_a = registry.verify(_TENANT_A, "flood-49", "[a49.pdf, page 1]")
    assert oldest_a.pool_available is False
    assert newest_a.checked[0].status == "verified"
