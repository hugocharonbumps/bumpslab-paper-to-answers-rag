"""The remote Qdrant client keeps no idle connection open."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import patch

from pydantic import SecretStr

from atlas_rag.storage import qdrant_store

if TYPE_CHECKING:
    from atlas_rag.config import Settings


def test_remote_client_disables_keepalive() -> None:
    settings = SimpleNamespace(
        qdrant_is_embedded=False,
        qdrant_url="https://qdrant.example",
        qdrant_api_key=SecretStr("key"),
    )

    with patch.object(qdrant_store, "QdrantClient") as client:
        qdrant_store.build_client(cast("Settings", settings))

    assert client.call_args.kwargs["limits"].max_keepalive_connections == 0
