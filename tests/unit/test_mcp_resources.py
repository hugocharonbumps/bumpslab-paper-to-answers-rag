"""The ``atlas://doc/...`` resource URI scheme."""

from __future__ import annotations

import pytest

from atlas_rag.mcp.resources import DocumentResourceRef, build_resource_uri, parse_resource_uri


def test_build_resource_uri_without_page() -> None:
    assert build_resource_uri("manual-a") == "atlas://doc/manual-a"


def test_build_resource_uri_with_page() -> None:
    assert build_resource_uri("manual-a", 3) == "atlas://doc/manual-a#page=3"


def test_parse_round_trips_without_page() -> None:
    assert parse_resource_uri(build_resource_uri("manual-a")) == DocumentResourceRef(
        "manual-a", None
    )


def test_parse_round_trips_with_page() -> None:
    assert parse_resource_uri(build_resource_uri("manual-a", 7)) == DocumentResourceRef(
        "manual-a", 7
    )


@pytest.mark.parametrize(
    "uri",
    [
        "http://doc/manual-a",  # wrong scheme
        "atlas://document/manual-a",  # wrong authority
        "atlas://doc/",  # empty slug
        "atlas://doc/manual-a#page=zero",  # non-integer page
        "atlas://doc/manual-a#page=0",  # page must be >= 1
        "atlas://doc/manual-a#page=-1",
        "not-a-uri-at-all",
    ],
)
def test_parse_rejects_malformed_uris(uri: str) -> None:
    assert parse_resource_uri(uri) is None
