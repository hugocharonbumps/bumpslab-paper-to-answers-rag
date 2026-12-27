"""Locating a citation: the sentence, and where it is drawn on the page."""

from __future__ import annotations

import io
import threading
from collections.abc import Callable  # noqa: TC003 (used in a parametrized annotation)
from pathlib import Path  # noqa: TC003 (pytest resolves the fixture annotations)

import pytest
from PIL import Image
from starlette.testclient import TestClient

from atlas_rag.api import build_app
from atlas_rag.config import Settings
from atlas_rag.ingestion import pipeline
from atlas_rag.ingestion.pipeline import locate_hit, open_workspace, register_document
from atlas_rag.providers import clear_provider_cache, register_embedder
from atlas_rag.retrieval import locate
from atlas_rag.retrieval.locate import best_passage, locate_in_pdf, render_page, words

LINES = [
    "Pompe centrifuge P-200",
    "Le couple de serrage des vis M8 du carter est de 24 Nm.",
    "Remplacer le joint torique JT-4471 toutes les 2000 heures.",
    "Pression maximale de service : 16 bar.",
]


def make_pdf(pages: list[list[str]], *, rotate: int = 0) -> bytes:
    """A real PDF with a text layer: one line of Helvetica every 40 points.

    ``rotate`` is the rotation the pages are displayed with, in degrees.
    """
    objects: list[bytes] = []
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, lines in enumerate(pages):
        stream = "\n".join(
            f"BT /F1 12 Tf 72 {720 - 40 * n} Td ({line}) Tj ET" for n, line in enumerate(lines)
        ).encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate {rotate} "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * index} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n%s\nendobj\n" % (number, body))
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.write(b"%010d 00000 n \n" % offset)
    out.write(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    )
    return out.getvalue()


PDF = make_pdf([LINES, ["Annexe", "Liste des pieces de rechange."]])


# --- The sentence ---


def test_words_fold_case_accents_and_ligatures() -> None:
    assert words("Référence ﬁltre N°12") == ["reference", "filtre", "n", "12"]


def test_best_passage_picks_the_sentence_closest_to_the_question() -> None:
    text = "Titre\nFichier : pompe.pdf\n\n## Entretien\n\n" + " ".join(LINES[1:])
    assert best_passage(text, "quel couple de serrage pour les vis M8 ?") == LINES[1]
    assert best_passage(text, "joint JT-4471") == LINES[2]
    assert (
        best_passage("| Pression | 16 bar |\n| Débit | 40 l/min |", "débit") == "Débit | 40 l/min"
    )


def test_best_passage_refuses_to_guess() -> None:
    assert best_passage(" ".join(LINES), "maximum operating temperature") is None
    assert best_passage("", "couple") is None


# --- The place on the page ---


def test_locate_returns_the_line_the_words_are_drawn_on() -> None:
    tops = []
    for line in LINES:
        (box,) = locate_in_pdf(PDF, 1, line)
        left, top, right, bottom = box
        assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1
        assert left == pytest.approx(72 / 612, abs=0.01)
        tops.append(top)
    # Line n is drawn 40 points under line n-1, on a 792-point page.
    assert tops == sorted(tops)
    assert tops[1] - tops[0] == pytest.approx(40 / 792, abs=0.005)
    # A short line is narrower than a long one: the box follows the words.
    assert locate_in_pdf(PDF, 1, LINES[0])[0][2] < locate_in_pdf(PDF, 1, LINES[1])[0][2]


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_locate_follows_the_words_on_a_rotated_page(rotate: int) -> None:
    """The box is where the words are on the page as shown, not as it was drawn."""
    data = make_pdf([LINES], rotate=rotate)
    (box,) = locate_in_pdf(data, 1, LINES[1])
    left, top, right, bottom = box
    assert 0 <= left < right <= 1 and 0 <= top < bottom <= 1

    image = Image.open(io.BytesIO(render_page(data, 1, [], scale=1.0))).convert("L")
    ink = image.point(lambda value: 255 if value < 128 else 0)
    inside = (
        int(left * image.width),
        int(top * image.height),
        int(right * image.width) + 1,
        int(bottom * image.height) + 1,
    )
    # The box holds its own line, and nothing but it: the other lines are
    # 40 points away.
    assert ink.crop(inside).getbbox() is not None
    line_ink = sum(ink.crop(inside).histogram()[255:])
    assert line_ink < sum(ink.histogram()[255:]) / 2
    if rotate in (90, 270):
        # A line of a page turned a quarter runs down the image.
        assert (bottom - top) * image.height > (right - left) * image.width


def test_locate_tolerates_what_a_parser_changes() -> None:
    noisy = "## le  couple de serrage des vis **M8** du carter\nest de 24 nm"
    assert locate_in_pdf(PDF, 1, noisy) == locate_in_pdf(PDF, 1, LINES[1])


def test_locate_spans_several_lines() -> None:
    boxes = locate_in_pdf(PDF, 1, LINES[1] + " " + LINES[2])
    assert len(boxes) == 2


def test_locate_returns_nothing_rather_than_an_approximation() -> None:
    assert locate_in_pdf(PDF, 1, "Tension nominale 400 V triphase") == []
    # Half the words are on the page: below the trusted share.
    assert locate_in_pdf(PDF, 1, "couple de serrage du moteur electrique auxiliaire") == []
    # Isolated words scattered over the page do not add up to a match.
    scattered = "couple de serrage, vis, carter, joint, heures, bar, moteur, arbre, palier, cuve"
    assert locate_in_pdf(PDF, 1, scattered) == []
    assert locate_in_pdf(PDF, 2, LINES[1]) == []
    assert locate_in_pdf(PDF, 3, LINES[1]) == []
    assert locate_in_pdf(PDF, 0, LINES[1]) == []
    assert locate_in_pdf(PDF, 1, "  ") == []
    assert locate_in_pdf(make_pdf([[]]), 1, LINES[1]) == []


def test_locate_finds_the_right_page() -> None:
    assert len(locate_in_pdf(PDF, 2, "Liste des pieces de rechange")) == 1


@pytest.mark.parametrize(
    "call",
    [lambda: locate_in_pdf(PDF, 1, LINES[0]), lambda: render_page(PDF, 1, [])],
    ids=["locate_in_pdf", "render_page"],
)
def test_pdfium_is_entered_by_one_thread_at_a_time(call: Callable[[], object]) -> None:
    """PDFium is not thread-safe: a second caller waits for the first to leave."""
    done = threading.Event()

    def run() -> None:
        call()
        done.set()

    with locate._PDFIUM_LOCK:
        worker = threading.Thread(target=run)
        worker.start()
        assert not done.wait(0.2), "PDFium was entered while another thread held it"
    worker.join(timeout=10)
    assert done.is_set()


def test_render_page_tints_the_boxes_only() -> None:
    boxes = locate_in_pdf(PDF, 1, LINES[2])
    plain = Image.open(io.BytesIO(render_page(PDF, 1, [])))
    marked = Image.open(io.BytesIO(render_page(PDF, 1, boxes)))
    assert plain.size == marked.size == (918, 1188)
    left, top, right, bottom = boxes[0]
    inside = (int((left + right) / 2 * 918), int((top + bottom) / 2 * 1188))
    assert marked.getpixel(inside) != plain.getpixel(inside)
    assert marked.getpixel((10, 10)) == plain.getpixel((10, 10)) == (255, 255, 255)
    with pytest.raises(IndexError):
        render_page(PDF, 9, [])


# --- Through search and the HTTP API ---


class _Embedder:
    identity = "fake/8"
    dimensions = 8
    multimodal = False

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] * 8 for _ in texts]

    embed_queries = embed_documents


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    register_embedder("fake8", lambda _settings: _Embedder())
    clear_provider_cache()
    monkeypatch.setattr(pipeline, "DEFAULT_FILES_DIR", tmp_path / "files")
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{tmp_path}/atlas.db",
        embedding_provider="fake8",
        rerank_provider="none",
        qdrant_url=f"embedded:{tmp_path}/qdrant",
    )


async def test_locate_hit_reads_the_deposited_file(settings: Settings) -> None:
    ws = await open_workspace(settings, tenant_id="acme")
    try:
        await register_document(PDF, "manuels/pompe.pdf", ws)
        payload = {"text": " ".join(LINES), "file_path": "manuels/pompe.pdf", "page_number": 1}
        located = locate_hit(payload, "joint JT-4471", ws)
        assert located["quote"] == LINES[2]
        assert located["boxes"] == [list(box) for box in locate_in_pdf(PDF, 1, LINES[2])]

        # No shared word: no quote, and the boxes cover the whole extract.
        whole = locate_hit(payload, "operating temperature", ws)
        assert whole["quote"] is None and len(whole["boxes"]) == len(LINES)

        # Not a PDF, or a file that is gone: a missing detail, never an error.
        assert locate_hit({**payload, "file_path": "note.md"}, "joint", ws)["boxes"] == []
        gone = locate_hit({**payload, "file_path": "absent.pdf"}, "joint", ws)
        assert gone == {"quote": LINES[2], "boxes": []}
    finally:
        await ws.close()


async def _no_processing(*_args: object, **_kwargs: object) -> None:
    """Deposits are registered, not parsed: these tests read the stored file."""


def test_api_serves_the_page_with_the_quote_outlined(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atlas_rag.api.process_document", _no_processing)
    with TestClient(build_app(settings, tenant_id="acme", isolated=False)) as client:
        sent = client.post("/documents", files={"file": ("pompe.pdf", PDF, "application/pdf")})
        slug = sent.json()["document"]

        plain = client.get(f"/documents/{slug}/pages/1")
        assert plain.status_code == 200 and plain.headers["content-type"] == "image/png"
        marked = client.get(f"/documents/{slug}/pages/1", params={"quote": LINES[2]})
        assert marked.status_code == 200 and marked.content != plain.content
        absent = client.get(f"/documents/{slug}/pages/1", params={"quote": "tension 400 V"})
        assert absent.content == plain.content

        assert client.get(f"/documents/{slug}/pages/7").status_code == 404
        assert client.get("/documents/nope/pages/1").status_code == 404
        note = client.post("/documents", files={"file": ("n.md", b"# t", "text/markdown")})
        assert client.get(f"/documents/{note.json()['document']}/pages/1").status_code == 415


def test_api_page_image_requires_the_key(settings: Settings) -> None:
    with TestClient(build_app(settings, api_key="k", tenant_id="acme", isolated=False)) as client:
        assert client.get("/documents/x/pages/1").status_code == 401
