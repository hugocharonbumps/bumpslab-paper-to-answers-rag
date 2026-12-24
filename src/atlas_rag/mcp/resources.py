"""``atlas://doc/{slug}#page=N`` resource URIs.

A URI is a reference, not a capability: parsing only returns the slug and page
it names. The server resolves them through the caller's tenant context, so a
resource read is scoped like a tool call. Slugs are URL-safe, so no
percent-encoding is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

SCHEME = "atlas"
_AUTHORITY = "doc"


@dataclass(frozen=True)
class DocumentResourceRef:
    """A parsed ``atlas://doc/{slug}[#page=N]`` reference."""

    doc_slug: str
    page: int | None = None


def build_resource_uri(doc_slug: str, page: int | None = None) -> str:
    """Build the resource URI of ``doc_slug``, optionally for one page."""
    uri = f"{SCHEME}://{_AUTHORITY}/{doc_slug}"
    return f"{uri}#page={page}" if page is not None else uri


def parse_resource_uri(uri: str) -> DocumentResourceRef | None:
    """Parse an ``atlas://doc/{slug}[#page=N]`` URI.

    Returns:
        The reference, or None when the URI does not have this exact shape
        (wrong scheme or authority, empty slug, ``page`` missing from the
        fragment, not an integer, or below 1).
    """
    parsed = urlparse(uri)
    if parsed.scheme != SCHEME or parsed.netloc != _AUTHORITY:
        return None
    doc_slug = parsed.path.lstrip("/")
    if not doc_slug:
        return None
    page: int | None = None
    if parsed.fragment:
        values = parse_qs(parsed.fragment).get("page")
        if not values:
            return None
        try:
            page = int(values[0])
        except ValueError:
            return None
        if page < 1:
            return None
    return DocumentResourceRef(doc_slug=doc_slug, page=page)
