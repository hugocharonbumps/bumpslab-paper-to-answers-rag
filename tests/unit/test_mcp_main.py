"""``python -m atlas_rag.mcp`` serves the whole workspace, files included."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from atlas_rag.mcp import __main__ as entry


async def test_the_server_gets_the_workspace_storage_and_sparse_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    workspace = SimpleNamespace(
        tenant_id="acme",
        store=object(),
        catalog=object(),
        storage=object(),
        sparse=object(),
        close=close,
    )
    served: dict[str, Any] = {}

    async def open_workspace(_settings: Any) -> Any:
        return workspace

    async def serve_stdio(context: Any, *, settings: Any, sparse_encoder: Any) -> None:
        served.update(context=context, sparse_encoder=sparse_encoder, settings=settings)
        raise ConnectionError("host went away")

    monkeypatch.setattr(entry, "configure_logging", lambda: None)
    monkeypatch.setattr(entry, "open_workspace", open_workspace)
    monkeypatch.setattr(entry, "serve_stdio", serve_stdio)

    with pytest.raises(ConnectionError):
        await entry.main()

    context = served["context"]
    assert context.tenant_id == "acme"
    assert context.store is workspace.store and context.catalog is workspace.catalog
    # Without the storage, page images are never attached to a result.
    assert context.storage is workspace.storage
    assert served["sparse_encoder"] is workspace.sparse
    # The workspace is closed even when serving fails.
    assert closed == [True]
