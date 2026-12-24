"""Chunk embedding through a fake Cohere client: text batches, page images, order."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest
from PIL import Image
from pydantic import SecretStr

from atlas_rag.config.settings import Settings
from atlas_rag.ingestion import Chunk, EmbeddingError, embed_chunks
from atlas_rag.ingestion.chunker import ChunkMetadata

if TYPE_CHECKING:
    from pathlib import Path


class _FakeEmbeddings:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.float = vectors


class _FakeResponse:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.embeddings = _FakeEmbeddings(vectors)


class _FakeCohereClient:
    """Captures every embed call so the test can assert on it."""

    def __init__(self) -> None:
        self.text_calls: list[dict[str, Any]] = []
        self.multimodal_calls: list[dict[str, Any]] = []

    def embed(self, **kwargs: Any) -> _FakeResponse:
        if "texts" in kwargs:
            self.text_calls.append(kwargs)
            return _FakeResponse([[0.1] * 1024 for _ in kwargs["texts"]])
        if "inputs" in kwargs:
            self.multimodal_calls.append(kwargs)
            return _FakeResponse([[0.2] * 1024])
        raise AssertionError(f"unexpected embed call: {kwargs}")


def _settings() -> Settings:
    return Settings(
        cohere_api_key=SecretStr("fake-key"),
        cohere_embed_dimensions=1024,
        cohere_embed_batch_size=2,  # tiny batch so we can prove batching
    )


def _make_chunk(*, chunk_id: str, chunk_type: str, image_path: str | None = None) -> Chunk:
    now = datetime.now(UTC)
    return Chunk(
        text=f"text for {chunk_id}",
        metadata=ChunkMetadata(
            chunk_id=chunk_id,
            document_id="doc-x",
            document_filename="x.pdf",
            page_number=1,
            chunk_type=chunk_type,  # type: ignore[arg-type]
            language="fr",
            char_count=20,
            token_count=5,
            has_image=image_path is not None,
            image_path=image_path,
            created_at=now,
            updated_at=now,
            ingestion_id="test",
        ),
    )


def test_text_chunks_batched() -> None:
    chunks = [_make_chunk(chunk_id=f"c{i:03d}", chunk_type="text") for i in range(5)]
    fake = _FakeCohereClient()
    embedded = embed_chunks(chunks, _settings(), client=fake)
    assert len(embedded) == 5
    # 5 chunks, batch size 2 → 3 calls (2 + 2 + 1)
    assert len(fake.text_calls) == 3
    assert len(fake.multimodal_calls) == 0
    assert all(len(ec.vector) == 1024 for ec in embedded)


def test_image_page_chunk_uses_multimodal(tmp_path: Path) -> None:
    img = tmp_path / "page.png"
    Image.new("RGB", (200, 200), color="red").save(img)

    chunks = [_make_chunk(chunk_id="c000", chunk_type="image_page", image_path=str(img))]
    fake = _FakeCohereClient()
    embedded = embed_chunks(chunks, _settings(), client=fake)
    assert len(embedded) == 1
    assert len(fake.text_calls) == 0
    assert len(fake.multimodal_calls) == 1

    payload = fake.multimodal_calls[0]
    content = payload["inputs"][0]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/")


def test_mixed_chunk_uses_multimodal(tmp_path: Path) -> None:
    img = tmp_path / "p.png"
    Image.new("RGB", (300, 300), color="blue").save(img)
    chunks = [_make_chunk(chunk_id="m1", chunk_type="mixed", image_path=str(img))]
    fake = _FakeCohereClient()
    embed_chunks(chunks, _settings(), client=fake)
    assert len(fake.multimodal_calls) == 1


def test_order_preserved_with_mixed_types(tmp_path: Path) -> None:
    img = tmp_path / "p.png"
    Image.new("RGB", (100, 100), color="green").save(img)
    chunks = [
        _make_chunk(chunk_id="t1", chunk_type="text"),
        _make_chunk(chunk_id="i1", chunk_type="image_page", image_path=str(img)),
        _make_chunk(chunk_id="t2", chunk_type="text"),
        _make_chunk(chunk_id="m1", chunk_type="mixed", image_path=str(img)),
    ]
    fake = _FakeCohereClient()
    embedded = embed_chunks(chunks, _settings(), client=fake)
    ids = [ec.chunk.metadata.chunk_id for ec in embedded]
    assert ids == ["t1", "i1", "t2", "m1"]


def test_missing_image_raises(tmp_path: Path) -> None:
    chunks = [
        _make_chunk(
            chunk_id="i1",
            chunk_type="image_page",
            image_path=str(tmp_path / "does_not_exist.png"),
        )
    ]
    fake = _FakeCohereClient()
    with pytest.raises(EmbeddingError, match="image_path missing"):
        embed_chunks(chunks, _settings(), client=fake)


def test_empty_input_returns_empty() -> None:
    assert embed_chunks([], _settings(), client=_FakeCohereClient()) == []
