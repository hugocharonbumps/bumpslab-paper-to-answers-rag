"""Replace characters that look alike on screen but differ in bytes.

Documents write a hyphen as a soft hyphen or an en dash, and a space as a
no-break space. A query typed on a keyboard then misses a value that is in the
index. :func:`normalize_text` maps those characters to their plain form.

Only characters whose visible form does not change are touched. Unicode NFKC
is not used: it would also turn ``²`` into ``2`` and ``½`` into ``1/2`` in text
that is shown to the reader. The em dash is kept: it is prose punctuation,
which nobody types in a query.

The same normalisation must apply to the indexed text and to the query.
"""

from __future__ import annotations

import codecs

# Written as escapes: an invisible character in a source file is easily lost
# when the line is copied.
_SUBSTITUTIONS = {
    "\u00a0": " ",  # NO-BREAK SPACE
    # SOFT HYPHEN: replaced, not removed. Documents use it as a real hyphen.
    "\u00ad": "-",
    "\u2013": "-",  # EN DASH, as in a range ("10-20 kV")
}

_TABLE = str.maketrans(_SUBSTITUTIONS)


def normalize_text(value: str) -> str:
    """Return ``value`` with its look-alike characters replaced.

    Idempotent, and a no-op on text that holds none of them.
    """
    return value.translate(_TABLE)


def decode_text(raw: bytes) -> str:
    """Decode a text file: by its byte-order mark, else UTF-8, else Windows-1252.

    Never a statistical guess: it would make the reading of a file depend on
    its content, and a wrongly decoded header is a wrong column name, not an
    error. The mark itself is not part of the text returned.
    """
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")
