"""House rules: what the operator of a corpus adds to the server instructions.

A corpus has conventions no model can guess: the unit a workshop quotes
torques in, the name it gives a product family, the format it wants answers
in. The operator writes them in a text file (``HOUSE_RULES_PATH``, by default
``rules.md`` in the working directory) and the MCP server states them to every
host at connection, after the citation rule.

House rules add to the citation rule; they never replace it.
"""

from __future__ import annotations

from pathlib import Path

from atlas_rag.utils.logging import get_logger

logger = get_logger(__name__)

#: Longest text stated to a host. The instructions are read at every
#: connection: a long file costs every conversation.
MAX_HOUSE_RULES_CHARS = 4000


def load_house_rules(path: str) -> str:
    """Read the house rules file, or return ``""`` when there is none.

    HTML comments are dropped, so the file can explain itself to its author
    without that explanation reaching the model. A text longer than
    :data:`MAX_HOUSE_RULES_CHARS` is cut at the last full line that fits.
    """
    if not path:
        return ""
    file = Path(path)
    if not file.is_file():
        return ""
    try:
        text = file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("house_rules_unreadable", path=path, error=f"{type(exc).__name__}: {exc}")
        return ""

    text = _strip_comments(text).strip()
    if len(text) > MAX_HOUSE_RULES_CHARS:
        logger.warning("house_rules_truncated", path=path, chars=len(text))
        text = text[:MAX_HOUSE_RULES_CHARS].rsplit("\n", 1)[0].rstrip()
    return text


def _strip_comments(text: str) -> str:
    """Remove ``<!-- … -->`` blocks. An unclosed comment runs to the end."""
    kept: list[str] = []
    rest = text
    while True:
        before, opened, after = rest.partition("<!--")
        kept.append(before)
        if not opened:
            break
        rest = after.partition("-->")[2]
    return "".join(kept)
