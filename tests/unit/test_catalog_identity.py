"""Deterministic, tenant-scoped document and chunk ids."""

from __future__ import annotations

import uuid

import pytest

from atlas_rag.catalog.identity import chunk_id, document_id, normalise_key


def test_document_id_is_deterministic() -> None:
    a = document_id("tenant-a", "projects/2025-001/quote.pdf")
    b = document_id("tenant-a", "projects/2025-001/quote.pdf")
    assert a == b


def test_document_id_is_a_uuid() -> None:
    assert isinstance(document_id("tenant-a", "x.pdf"), uuid.UUID)


def test_document_id_differs_across_tenants_for_the_same_key() -> None:
    a = document_id("tenant-a", "projects/2025-001/quote.pdf")
    b = document_id("tenant-b", "projects/2025-001/quote.pdf")
    assert a != b


def test_document_id_differs_across_storage_keys_for_the_same_tenant() -> None:
    a = document_id("tenant-a", "projects/2025-001/quote.pdf")
    b = document_id("tenant-a", "projects/2025-002/quote.pdf")
    assert a != b


@pytest.mark.parametrize("bad_tenant", ["", "   "])
def test_document_id_rejects_a_blank_tenant(bad_tenant: str) -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        document_id(bad_tenant, "x.pdf")


@pytest.mark.parametrize("bad_key", ["", "   "])
def test_document_id_rejects_a_blank_storage_key(bad_key: str) -> None:
    with pytest.raises(ValueError, match="storage_key"):
        document_id("tenant-a", bad_key)


def test_no_concatenation_ambiguity_across_the_separator() -> None:
    """('a', 'bc') and ('ab', 'c') must not collide: a separator joins the two parts."""
    assert document_id("a", "bc") != document_id("ab", "c")


def test_normalise_key_strips_and_folds_separators() -> None:
    assert normalise_key("  a/b/c  ") == "a/b/c"
    assert normalise_key("a\\b\\c") == "a/b/c"
    assert normalise_key("/a/b/") == "a/b"


def test_chunk_id_format() -> None:
    doc_id = document_id("tenant-a", "x.pdf")
    assert chunk_id(doc_id, page=1, index=0) == f"{doc_id}-p001-c000"
    assert chunk_id(doc_id, page=12, index=345) == f"{doc_id}-p012-c345"
