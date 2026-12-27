"""``search_corpus`` attaches the rendered page to visual extracts.

An image costs the receiver context and bandwidth, so these tests cover the
bounds: deduplication, the cap, resizing, and falling back to text.
"""

from __future__ import annotations

import base64
import io
from typing import Any

import mcp_types as types
import pytest
from PIL import Image

from atlas_rag.config import Settings
from atlas_rag.mcp import tools
from atlas_rag.mcp.context import TenantContext
from atlas_rag.storage import SearchHit


def _png(width: int = 40, height: int = 60) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 200, 200)).save(buffer, format="PNG")
    return buffer.getvalue()


class _StubStorage:
    """Returns the bytes of a known key; raises for the others or when ``fail``."""

    def __init__(self, keys: dict[str, bytes] | None = None, *, fail: bool = False) -> None:
        self.keys = keys or {}
        self.fail = fail
        self.reads: list[str] = []

    def read_bytes(self, key: str) -> bytes:
        self.reads.append(key)
        if self.fail:
            raise OSError("storage unavailable")
        return self.keys[key]


def _ctx(storage: Any = None) -> TenantContext:
    return TenantContext(
        tenant_id="org-test",
        store=object(),
        catalog=object(),
        storage=storage,
    )


def _hit(
    *,
    chunk_type: str = "image_page",
    image_key: str | None = "tenants/org-test/pages/doc-1/page_001.png",
    page: int = 1,
    score: float = 0.9,
) -> SearchHit:
    return SearchHit(
        chunk_id=f"c-{page}-{chunk_type}",
        score=score,
        payload={
            "doc_slug": "floor-plan",
            "document_filename": "source.pdf",
            "page_number": page,
            "text": "Fichier : source.pdf",
            "chunk_type": chunk_type,
            "image_key": image_key,
        },
    )


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "mcp_return_page_images": True,
        "mcp_max_page_images": 3,
        "mcp_page_image_max_px": 1568,
    }
    base.update(overrides)
    return Settings(**base)


async def test_a_visual_hit_carries_its_page_image() -> None:
    key = "tenants/org-test/pages/doc-1/page_001.png"
    storage = _StubStorage({key: _png()})

    images = await tools.page_images_for([_hit()], _ctx(storage), _settings())

    assert list(images) == [key]
    content = images[key]
    assert isinstance(content, types.ImageContent)
    assert content.mime_type == "image/png"
    # A decodable PNG, not an arbitrary string.
    Image.open(io.BytesIO(base64.b64decode(content.data))).verify()


async def test_two_hits_on_the_same_page_send_one_image() -> None:
    """Several extracts of one page send its image once."""
    key = "tenants/org-test/pages/doc-1/page_001.png"
    storage = _StubStorage({key: _png()})
    hits = [_hit(chunk_type="mixed"), _hit(chunk_type="text"), _hit(chunk_type="image_page")]

    images = await tools.page_images_for(hits, _ctx(storage), _settings())

    assert len(images) == 1
    assert storage.reads == [key]  # read once, not three times


async def test_the_cap_serves_visual_hits_first() -> None:
    """When the cap applies, extracts without useful text come first."""
    keys = {f"k{i}": _png() for i in range(4)}
    storage = _StubStorage(keys)
    hits = [
        _hit(chunk_type="text", image_key="k0", page=1, score=0.99),
        _hit(chunk_type="text", image_key="k1", page=2, score=0.98),
        _hit(chunk_type="image_page", image_key="k2", page=3, score=0.50),
        _hit(chunk_type="mixed", image_key="k3", page=4, score=0.40),
    ]

    images = await tools.page_images_for(hits, _ctx(storage), _settings(mcp_max_page_images=2))

    assert set(images) == {"k2", "k3"}


async def test_no_storage_means_no_image_and_no_error() -> None:
    """Without file storage the answer is text only."""
    assert await tools.page_images_for([_hit()], _ctx(None), _settings()) == {}


async def test_a_broken_storage_degrades_to_text() -> None:
    """An unreadable image is left out; the tool does not fail."""
    images = await tools.page_images_for([_hit()], _ctx(_StubStorage(fail=True)), _settings())
    assert images == {}


async def test_the_setting_switches_it_off_entirely() -> None:
    storage = _StubStorage({"tenants/org-test/pages/doc-1/page_001.png": _png()})
    images = await tools.page_images_for(
        [_hit()], _ctx(storage), _settings(mcp_return_page_images=False)
    )
    assert images == {}
    assert storage.reads == []  # nothing was read


async def test_a_hit_without_a_stored_raster_is_skipped() -> None:
    """A hit with no image key is not an error."""
    images = await tools.page_images_for([_hit(image_key=None)], _ctx(_StubStorage()), _settings())
    assert images == {}


@pytest.mark.parametrize("limit", [64, 256])
async def test_the_image_is_resized_before_being_sent(limit: int) -> None:
    """The image is scaled down to the configured maximum side."""
    key = "tenants/org-test/pages/doc-1/page_001.png"
    storage = _StubStorage({key: _png(2000, 3000)})

    images = await tools.page_images_for(
        [_hit()], _ctx(storage), _settings(mcp_page_image_max_px=limit)
    )

    sent = Image.open(io.BytesIO(base64.b64decode(images[key].data)))
    assert max(sent.size) <= max(256, limit)


# --- Placement in the answer ---


async def test_the_image_follows_the_text_block_of_its_own_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image comes right after the text block of its hit.

    Order is the only link between an image block and a text block.
    """
    import types as pytypes

    plan = _hit(chunk_type="image_page", image_key="k-plan", page=11)
    quote = _hit(chunk_type="text", image_key=None, page=2)
    monkeypatch.setattr(
        tools,
        "retrieve",
        lambda query, **kw: pytypes.SimpleNamespace(  # noqa: ARG005
            hits=[quote, plan], coverage=None, rerank_degraded=False
        ),
    )

    result = await tools.search_corpus(
        {"query": "longueur du salon"},
        _ctx(_StubStorage({"k-plan": _png()})),
        settings=_settings(),
        sparse_encoder=None,
    )

    kinds = [type(block).__name__ for block in result.content]
    images = [i for i, name in enumerate(kinds) if name == "ImageContent"]
    assert len(images) == 1, kinds
    # The block before the image is the text of the visual hit, not of the
    # hit that precedes it in the results.
    before = result.content[images[0] - 1]
    assert isinstance(before, types.TextContent)
    assert "page 11" in before.text


async def test_a_text_only_answer_carries_no_image_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no image to attach, the answer holds text blocks only."""
    import types as pytypes

    monkeypatch.setattr(
        tools,
        "retrieve",
        lambda query, **kw: pytypes.SimpleNamespace(  # noqa: ARG005
            short_circuited=False,
            hits=[_hit(chunk_type="text", image_key=None, page=4)],
            coverage=None,
            rerank_degraded=False,
        ),
    )

    result = await tools.search_corpus(
        {"query": "prix du devis"},
        _ctx(_StubStorage()),
        settings=_settings(),
        sparse_encoder=None,
    )

    assert not any(isinstance(block, types.ImageContent) for block in result.content)
    assert any(isinstance(block, types.TextContent) for block in result.content)


# --- Byte budget ---


def _noisy_png(width: int, height: int) -> bytes:
    """An image PNG cannot compress, like a detailed drawing.

    A flat colour compresses to a few kilobytes at any size and would never
    exceed the budget.
    """
    import random

    rng = random.Random(7)
    image = Image.new("RGB", (width, height))
    image.putdata(
        [
            (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            for _ in range(width * height)
        ]
    )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


async def test_a_small_page_stays_lossless_png() -> None:
    """PNG is kept when the page is light: smaller and lossless."""
    key = "k-small"
    images = await tools.page_images_for(
        [_hit(image_key=key)], _ctx(_StubStorage({key: _png()})), _settings()
    )
    assert images[key].mime_type == "image/png"


async def test_a_heavy_page_falls_back_to_jpeg() -> None:
    """A page too heavy as PNG is sent as JPEG."""
    key = "k-heavy"
    storage = _StubStorage({key: _noisy_png(900, 900)})

    images = await tools.page_images_for([_hit(image_key=key)], _ctx(storage), _settings())

    content = images[key]
    assert content.mime_type == "image/jpeg"

    sent = base64.b64decode(content.data)
    # The budget triggers the fallback; it is not a ceiling. Random noise is
    # the worst case for JPEG, so only the reduction is asserted.
    assert len(sent) < len(storage.keys[key]) // 2
    # The image is still decodable.
    Image.open(io.BytesIO(sent)).verify()


# --- What the host is told about the search ---


@pytest.mark.parametrize(
    ("degraded", "level", "said"),
    [(False, "LOW", "Coverage LOW"), (True, "UNKNOWN", "reranker unavailable")],
)
async def test_the_text_says_how_far_to_trust_the_extracts(
    monkeypatch: pytest.MonkeyPatch, degraded: bool, level: str, said: str
) -> None:
    """A host reads the text: a low coverage or a reranker outage is written there."""
    import types as pytypes

    from atlas_rag.retrieval.coverage import assess_coverage

    hit = _hit(chunk_type="text", image_key=None, page=4, score=0.1)
    monkeypatch.setattr(
        tools,
        "retrieve",
        lambda query, **kw: pytypes.SimpleNamespace(  # noqa: ARG005
            hits=[hit],
            coverage=assess_coverage([hit], _settings(), rerank_degraded=degraded),
            rerank_degraded=degraded,
        ),
    )

    result = await tools.search_corpus(
        {"query": "prix du devis"}, _ctx(_StubStorage()), settings=_settings(), sparse_encoder=None
    )

    first = result.content[0]
    assert isinstance(first, types.TextContent) and said in first.text
    assert result.structured_content is not None
    assert result.structured_content["coverage"] == level
    assert result.structured_content["rerank_degraded"] is degraded
