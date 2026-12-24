"""Free-text search over the catalogue.

Each document stores a lower-cased blob of its searchable fields, and a query
is a ``LIKE`` on that blob. The same statement runs on PostgreSQL and SQLite.
"""

from __future__ import annotations

_JOIN = " ¦ "
_ESCAPE = "\\"


def build_search_blob(*, filename: str, title: str) -> str:
    """The text a catalogue query is matched against."""
    parts = [value.strip().lower() for value in (filename, title) if value and value.strip()]
    return _JOIN.join(parts)


def escape_like(needle: str) -> str:
    """Escape ``%``, ``_`` and ``\\`` for a ``LIKE ... ESCAPE '\\'`` clause."""
    return (
        needle.replace(_ESCAPE, _ESCAPE * 2).replace("%", f"{_ESCAPE}%").replace("_", f"{_ESCAPE}_")
    )
