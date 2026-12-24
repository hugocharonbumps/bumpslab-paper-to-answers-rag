"""Shared fixtures for ``tests/unit``.

``catalog_session_factory`` gives a throwaway SQLite database holding the
catalog tables, created from the ORM metadata.
"""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from atlas_rag.catalog.schema import CATALOG_METADATA


@pytest.fixture
async def catalog_session_factory(tmp_path: Any) -> Any:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/catalog.db")
    async with engine.begin() as conn:
        await conn.run_sync(CATALOG_METADATA.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    yield factory
    await engine.dispose()
