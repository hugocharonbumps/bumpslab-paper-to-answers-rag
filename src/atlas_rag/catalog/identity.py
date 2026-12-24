"""Document and extract identifiers.

A document has two identifiers. Its **id** is a UUID derived from the tenant
and the storage key of its file: it is deterministic, so ingesting the same
file again lands on the same id, and it differs between tenants even for the
same path. Its **slug** is a readable form of its relative path, used in URLs
and in the MCP tools.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from pathlib import PurePosixPath

#: Namespace of every document id. Changing it changes every id already
#: written, and with them every point id in the vector store.
DOCUMENT_NAMESPACE = uuid.UUID("6f6e0a6c-6f78-4b78-9d4b-8f0a5a1e5c17")

# The unit separator cannot appear in a tenant id or a storage key, so joining
# with it keeps ("a", "bc") and ("ab", "c") apart.
_SEPARATOR = "\x1f"

_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")


def normalise_key(key: str) -> str:
    """Canonical form of a storage key: trimmed, ``/`` separators, no outer slash.

    Case is kept, since storage keys are case-sensitive.
    """
    return key.strip().replace("\\", "/").strip("/")


def document_id(tenant_id: str, storage_key: str) -> uuid.UUID:
    """The id of the document stored at ``storage_key`` for ``tenant_id``.

    Raises:
        ValueError: If either argument is empty.
    """
    if not tenant_id or not tenant_id.strip():
        raise ValueError("document_id requires a non-empty tenant_id.")
    if not storage_key or not storage_key.strip():
        raise ValueError("document_id requires a non-empty storage_key.")
    return uuid.uuid5(DOCUMENT_NAMESPACE, f"{tenant_id}{_SEPARATOR}{normalise_key(storage_key)}")


def chunk_id(document_id_: uuid.UUID, page: int, index: int) -> str:
    """The id of extract ``index`` of page ``page``: ``{document}-p001-c000``."""
    return f"{document_id_}-p{page:03d}-c{index:03d}"


def path_to_slug(file_path: str) -> str:
    """A URL-safe slug for a relative ``file_path``.

    The whole path is used, not the file name alone, so files of the same name
    in different folders get different slugs. The extension is dropped and
    accents are folded.

    Examples:
        >>> path_to_slug("drives/ACS 880/Manuel d'installation.pdf")
        'drives-acs-880-manuel-d-installation'
    """
    has_extension = "." in PurePosixPath(file_path).name
    stem = file_path.rsplit(".", 1)[0] if has_extension else file_path
    folded = "".join(
        char for char in unicodedata.normalize("NFKD", stem) if not unicodedata.combining(char)
    )
    return _NON_ALPHANUMERIC.sub("-", folded.lower()).strip("-")
