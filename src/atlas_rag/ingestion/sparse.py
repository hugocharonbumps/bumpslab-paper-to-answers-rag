"""Sparse (keyword) vectors for hybrid search.

Dense embeddings match meaning; they are weak on exact tokens such as part
numbers, standard references or thread sizes. A sparse vector carries those
tokens, and the store fuses both rankings.

The encoding is BM25 split in two. This module computes the term-frequency
part of a text. The inverse document frequency is left to Qdrant, whose sparse
index is created with the IDF modifier and keeps it current as documents come
and go. Nothing is fitted on the corpus, so a document can be indexed the
moment it arrives.

Tokens are lower-cased and neither stemmed nor filtered: stemming is
language-specific and the corpus is multilingual.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import Protocol

# A token starts with a letter or digit and keeps inner hyphens, slashes and
# dots, so that references such as "XR-2400" or "12x9/125" stay whole. The
# pattern also takes the punctuation that follows a word: ``tokenize`` drops it.
_TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ0-9][\wÀ-ÿ\-/.]*", re.UNICODE)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_PART_SEPARATOR_RE = re.compile(r"[-/_.]+")

#: Document length the saturation is normalised against. A constant rather
#: than a corpus statistic, so that encoding needs no knowledge of the corpus.
AVERAGE_LENGTH = 256.0


def tokenize(text: str) -> list[str]:
    """Split ``text`` into lower-case tokens.

    A token made of several parts is followed by its parts, so that
    ``housing-D-2024-0142.pdf`` is also found by ``D-2024-0142`` or ``0142``.
    Numbers such as ``0.05`` are kept whole.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        # "pump." at the end of a sentence is the word "pump".
        token = match.group(0).lower().rstrip("-/.")
        tokens.append(token)
        if _NUMBER_RE.fullmatch(token):
            continue
        parts = [part for part in _PART_SEPARATOR_RE.split(token) if part]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


@dataclass
class SparseVec:
    """A sparse vector: parallel lists of term indices and weights."""

    indices: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)


class SparseEncoder(Protocol):
    """Turns a text, document or query, into a sparse vector."""

    def encode(self, text: str) -> SparseVec:
        """The sparse vector of ``text``."""


class HashedBM25:
    """BM25 term weights without a vocabulary.

    A term's index is the CRC-32 of the term, so indexing and querying agree
    without sharing any state. Its weight is the BM25 term-frequency
    saturation, normalised by the length of the text against
    :data:`AVERAGE_LENGTH`.

    Args:
        k1: Term-frequency saturation. Higher values let repeated terms weigh
            more.
        b: Length normalisation, from 0 (none) to 1 (full).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def encode(self, text: str) -> SparseVec:
        """Encode ``text``. A text without tokens yields an empty vector."""
        tokens = tokenize(text)
        if not tokens:
            return SparseVec()
        norm = 1 - self.b + self.b * len(tokens) / AVERAGE_LENGTH
        counts: dict[int, float] = {}
        for token in tokens:
            index = zlib.crc32(token.encode("utf-8"))
            counts[index] = counts.get(index, 0.0) + 1.0
        indices = sorted(counts)
        return SparseVec(
            indices=indices,
            values=[
                round(counts[i] * (self.k1 + 1) / (counts[i] + self.k1 * norm), 4) for i in indices
            ],
        )
