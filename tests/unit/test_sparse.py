"""Sparse encoding: tokens and BM25 term weights."""

from __future__ import annotations

import zlib

from atlas_rag.ingestion.sparse import AVERAGE_LENGTH, HashedBM25, tokenize


def test_tokenize_lowercases_and_keeps_references_whole() -> None:
    assert tokenize("Pump XR-2400, flange 12x9/125") == [
        "pump",
        "xr-2400",
        "xr",
        "2400",
        "flange",
        "12x9/125",
        "12x9",
        "125",
    ]


def test_a_reference_inside_a_file_name_is_reachable() -> None:
    name = tokenize("housing-D-2024-0142.pdf")
    assert name[0] == "housing-d-2024-0142.pdf"
    assert set(tokenize("D-2024-0142")) - {"d-2024-0142"} <= set(name)


def test_tokenize_keeps_decimals_and_accents() -> None:
    assert tokenize("Tolérance ±0.05 mm, IP65") == ["tolérance", "0.05", "mm", "ip65"]


def test_a_word_that_ends_a_sentence_is_the_word() -> None:
    """The full stop, slash or hyphen after a word is not part of it."""
    tokens = tokenize("Torque the pump. Step 12. Ref XR-2400. See A/B/ and pre-")
    assert "pump" in tokens and "12" in tokens and "xr-2400" in tokens
    assert not [token for token in tokens if token[-1] in "-/."]
    assert tokenize("pump") == tokenize("pump.")


def test_tokenize_of_nothing_is_empty() -> None:
    assert tokenize("") == []
    assert tokenize("  ¦ — ") == []


def test_a_term_is_indexed_by_its_hash() -> None:
    vector = HashedBM25().encode("flange")
    assert vector.indices == [zlib.crc32(b"flange")]


def test_document_and_query_agree_without_shared_state() -> None:
    document = HashedBM25().encode("Tighten the M8 flange bolts to 24 Nm")
    query = HashedBM25().encode("M8 torque")
    assert len(query.indices) == 2
    assert set(query.indices) & set(document.indices) == {zlib.crc32(b"m8")}


def test_indices_are_sorted_and_aligned_with_values() -> None:
    vector = HashedBM25().encode("valve valve pump seal")
    assert vector.indices == sorted(vector.indices)
    assert len(vector.indices) == len(vector.values) == 3
    weights = dict(zip(vector.indices, vector.values, strict=True))
    # A repeated term weighs more, but less than twice as much: it saturates.
    assert weights[zlib.crc32(b"pump")] < weights[zlib.crc32(b"valve")]
    assert weights[zlib.crc32(b"valve")] < 2 * weights[zlib.crc32(b"pump")]


def test_a_long_text_weighs_each_term_less() -> None:
    short = HashedBM25().encode("flange")
    long = HashedBM25().encode("flange " + "filler " * int(AVERAGE_LENGTH * 2))
    index = zlib.crc32(b"flange")
    assert dict(zip(long.indices, long.values, strict=True))[index] < short.values[0]


def test_without_length_normalisation_length_does_not_matter() -> None:
    encoder = HashedBM25(b=0.0)
    index = zlib.crc32(b"flange")
    long = encoder.encode("flange " + "filler " * 500)
    assert (
        dict(zip(long.indices, long.values, strict=True))[index]
        == (encoder.encode("flange").values[0])
    )


def test_a_text_without_token_is_an_empty_vector() -> None:
    vector = HashedBM25().encode(" — ")
    assert vector.indices == [] and vector.values == []
