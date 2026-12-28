"""Fixtures shared by every test."""

from __future__ import annotations

import pytest

from atlas_rag.config import Settings


@pytest.fixture(autouse=True)
def _no_developer_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's ``.env`` out of the tests.

    A ``Settings()`` built in a test reads the defaults and the environment
    only. A test that needs a file names it with ``_env_file``.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)
