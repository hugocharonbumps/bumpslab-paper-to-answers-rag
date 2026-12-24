"""Parse documents into a typed :class:`ParsedDocument`.

PDFs go through a replaceable engine (Docling by default). Office files, HTML,
spreadsheets, e-mails, images and plain text each have their own reader, and
:func:`parse_document` dispatches on the file extension. This module only
parses: it does not chunk or embed.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from atlas_rag.ingestion.email_message import EmailError, read_eml, render_email
from atlas_rag.ingestion.letterhead import letterhead_lines
from atlas_rag.ingestion.spreadsheet import (
    DEFAULT_MAX_ROWS,
    SheetData,
    SpreadsheetError,
    read_delimited,
    read_workbook,
    render_card,
)
from atlas_rag.ingestion.zones import RelativeZone, table_zones
from atlas_rag.utils.logging import get_logger
from atlas_rag.utils.text import normalize_text

logger = get_logger(__name__)


class ParserError(RuntimeError):
    """Raised when Docling fails to parse a document."""


class ParsedPage(BaseModel):
    """One page of a parsed document."""

    page_number: int = Field(..., ge=1)
    text: str
    #: Set when this "page" is a spreadsheet sheet (:func:`parse_spreadsheet`).
    #: The chunker then emits one extract per row instead of walking ``text``.
    sheet: SheetData | None = None

    @field_validator("text")
    @classmethod
    def _normalize(cls, value: str) -> str:
        """Replace look-alike and invisible characters when the page is built.

        Done on the model rather than in each reader, so every producer of a
        page gets it. See :mod:`atlas_rag.utils.text` for the substitutions.
        """
        return normalize_text(value)

    image_path: Path | None = None
    ocr_confidence: float | None = None
    has_tables: bool = False
    has_images: bool = False
    image_count: int = 0  # Number of distinct picture elements on this page.
    vector_path_count: int = 0
    """Number of vector path objects on the page.

    A CAD drawing has no embedded picture: it is made of vector paths, so
    ``has_images`` is false on it. The share of paths among the page objects is
    what tells a drawing from a text page. ``0`` when the objects could not be
    counted.
    """
    page_object_count: int = 0
    """Total number of objects on the page, the denominator of :attr:`vector_path_count`."""
    table_zone: RelativeZone | None = None
    """Zone of the densest ruled table on the page, found from its rules.

    Used to crop the page image before the vision model reads it: a title block
    is read far better alone than on a full drawing sheet. See
    :mod:`atlas_rag.ingestion.zones`.
    """
    largest_image_area_ratio: float = 0.0
    """Largest picture's bbox area as a fraction of the page area (0..1).

    Kept for reporting. Small for logos and footer marks, large for real
    figures.
    """
    total_image_area_ratio: float = 0.0
    """Sum of all pictures' bbox areas over the page area.

    Stays within 0..1 unless bboxes overlap. This is the main signal for pages
    that mix text and pictures: a row of small pictograms carries information
    although no single picture is large. The sum catches that case and still
    ignores a page whose only picture is a small logo.
    """


class ParsedMetadata(BaseModel):
    """Document-level metadata captured during parsing."""

    title: str | None = None
    language_detected: str | None = None
    #: Lines printed identically on every page of a PDF: the letterhead.
    #:
    #: The PDF engine treats them as page furniture and drops them from the
    #: body, yet they are often the only place that names the issuer of the
    #: document. Empty when nothing repeats, when the document has fewer than
    #: two pages, and for every format other than PDF. See
    #: :mod:`atlas_rag.ingestion.letterhead`.
    letterhead: list[str] = Field(default_factory=list)
    total_pages: int = 0
    parsing_duration_s: float = 0.0
    parser_warnings: list[str] = Field(default_factory=list)
    table_count: int = 0
    image_count: int = 0


class ParsedDocument(BaseModel):
    """A parsed document: its Markdown, its pages and its metadata."""

    source_path: Path
    markdown: str
    pages: list[ParsedPage]
    metadata: ParsedMetadata


# Docling languages used for OCR. EasyOCR (Docling default) accepts ISO 639-1.
_OCR_LANGS = ["fr", "de", "en"]


def _build_converter(*, force_full_page_ocr: bool = False) -> Any:
    """Build a Docling ``DocumentConverter`` for PDFs.

    ``force_full_page_ocr`` makes Docling ignore the PDF's text layer and read
    every page from its pixels. It is used to re-read a page whose text layer
    is corrupted (:mod:`atlas_rag.ingestion.text_layer`).

    Docling is imported here so that importing this module does not pay its
    start-up cost.
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    ocr_options = EasyOcrOptions(lang=_OCR_LANGS, force_full_page_ocr=force_full_page_ocr)
    table_options = TableStructureOptions(
        mode=TableFormerMode.ACCURATE,
        do_cell_matching=True,
    )

    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        ocr_options=ocr_options,
        do_table_structure=True,
        table_structure_options=table_options,
        generate_page_images=True,
        images_scale=2.0,
    )

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


#: Counting stops here: such a page is a drawing, the exact figure adds nothing
#: and every object costs a call.
_MAX_COUNTED_OBJECTS = 40_000


def page_geometry(path: Path) -> dict[int, tuple[int, int, RelativeZone | None]]:
    """Return ``{page: (path objects, all objects, table zone)}`` for a PDF.

    Path density and table zone are read in one pass because both walk the same
    page objects. Never raises: on failure the result is empty or partial, so a
    missing count weakens drawing detection instead of failing the ingestion.
    """
    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_raw
    except Exception:  # pragma: no cover - dependency missing
        return {}

    counts: dict[int, tuple[int, int, RelativeZone | None]] = {}
    try:
        doc = pdfium.PdfDocument(path)
        for index in range(len(doc)):
            page = doc[index]
            path_count = total = 0
            for obj in page.get_objects(max_depth=4):
                total += 1
                if obj.type == pdfium_raw.FPDF_PAGEOBJ_PATH:
                    path_count += 1
                if total >= _MAX_COUNTED_OBJECTS:
                    break
            zones = table_zones(page)
            counts[index + 1] = (path_count, total, zones[0] if zones else None)
    except Exception:  # pragma: no cover - PDF unreadable by pdfium
        return counts
    return counts


def detect_language(text: str) -> str | None:
    """Return the ISO 639-1 code ``fr``, ``de`` or ``en``, or ``None`` if unsure.

    Uses ``lingua-language-detector`` restricted to these three languages,
    which improves accuracy on short snippets. Also called after the vision
    stage for documents that have no text at parse time: see
    :func:`atlas_rag.ingestion.chunker.fill_language`.
    """
    if not text or text.strip() == "":
        return None
    try:
        from lingua import Language, LanguageDetectorBuilder

        detector = (
            LanguageDetectorBuilder.from_languages(
                Language.FRENCH, Language.GERMAN, Language.ENGLISH
            )
            .with_preloaded_language_models()
            .build()
        )
        detected = detector.detect_language_of(text[:5000])
        if detected is None:
            return None
        return {
            Language.FRENCH: "fr",
            Language.GERMAN: "de",
            Language.ENGLISH: "en",
        }.get(detected)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("language_detection_failed", error=str(exc))
        return None


def _extract_pages(
    conv_result: Any,
    document: Any,
    image_out_dir: Path | None,
    warnings: list[str],
    source_path: Path | None = None,
) -> list[ParsedPage]:
    """Build one :class:`ParsedPage` per Docling page.

    Pages can live on ``conv_result.pages`` (rasterized) or on
    ``document.pages`` (the per-page index), depending on the Docling release.
    Both are read.
    """
    pages: list[ParsedPage] = []

    # Per-page indices: table presence, picture count and the bbox area of every
    # picture. The chunker needs the areas to tell a real figure from a logo.
    from collections import Counter, defaultdict

    table_pages: set[int] = set()
    picture_count: Counter[int] = Counter()
    picture_areas: dict[int, list[float]] = defaultdict(list)
    for table in getattr(document, "tables", []) or []:
        for prov in getattr(table, "prov", []) or []:
            page_no = getattr(prov, "page_no", None)
            if page_no:
                table_pages.add(int(page_no))
    for picture in getattr(document, "pictures", []) or []:
        for prov in getattr(picture, "prov", []) or []:
            page_no = getattr(prov, "page_no", None)
            if not page_no:
                continue
            page_no = int(page_no)
            picture_count[page_no] += 1
            bbox = getattr(prov, "bbox", None)
            if bbox is not None:
                w = abs(getattr(bbox, "r", 0) - getattr(bbox, "l", 0))
                h = abs(getattr(bbox, "t", 0) - getattr(bbox, "b", 0))
                picture_areas[page_no].append(w * h)

    raw_pages = getattr(conv_result, "pages", None) or []
    raw_by_no: dict[int, Any] = {}
    for p in raw_pages:
        page_no = getattr(p, "page_no", None)
        if page_no is None:
            continue
        # page_no is 1-based on raw pages.
        raw_by_no[int(page_no)] = p

    doc_pages = getattr(document, "pages", {}) or {}
    page_numbers = sorted(set(doc_pages.keys()) | set(raw_by_no.keys()))

    # Path density is read from the source PDF: Docling does not expose it.
    geometry = page_geometry(source_path) if source_path else {}
    for page_no in page_numbers:
        # Save rasterized image if available.
        image_path: Path | None = None
        if image_out_dir is not None and page_no in raw_by_no:
            raw_page = raw_by_no[page_no]
            pil_image = None
            page_image = getattr(raw_page, "image", None)
            if page_image is not None:
                pil_image = getattr(page_image, "pil_image", None) or page_image
            if pil_image is not None and hasattr(pil_image, "save"):
                image_path = image_out_dir / f"page_{page_no:03d}.png"
                try:
                    image_out_dir.mkdir(parents=True, exist_ok=True)
                    pil_image.save(image_path)
                except Exception as exc:  # pragma: no cover
                    warnings.append(f"page {page_no}: image save failed ({exc})")
                    image_path = None

        # Best-effort text extraction per page.
        text = ""
        try:
            text = document.export_to_markdown(page_no=page_no)
        except Exception:
            text = ""

        n_pics = picture_count.get(page_no, 0)

        # Compute largest picture area as a fraction of the page area.
        page_area = 0.0
        page_obj = doc_pages.get(page_no)
        sz = getattr(page_obj, "size", None) if page_obj is not None else None
        if sz is not None:
            page_area = float(getattr(sz, "width", 0)) * float(getattr(sz, "height", 0))
        page_pic_areas = picture_areas.get(page_no, [])
        largest_ratio = 0.0
        total_ratio = 0.0
        if page_area > 0 and page_pic_areas:
            largest_ratio = max(page_pic_areas) / page_area
            total_ratio = sum(page_pic_areas) / page_area

        pages.append(
            ParsedPage(
                page_number=page_no,
                text=text,
                image_path=image_path,
                ocr_confidence=None,  # Docling exposes no per-page confidence.
                has_tables=page_no in table_pages,
                has_images=n_pics > 0,
                image_count=n_pics,
                vector_path_count=geometry.get(page_no, (0, 0, None))[0],
                page_object_count=geometry.get(page_no, (0, 0, None))[1],
                table_zone=geometry.get(page_no, (0, 0, None))[2],
                largest_image_area_ratio=round(largest_ratio, 4),
                total_image_area_ratio=round(total_ratio, 4),
            )
        )

    if pages and all(p.ocr_confidence is None for p in pages):
        warnings.append(
            "ocr_confidence_unavailable: Docling does not surface per-page OCR confidence "
            "in this version; treat OCR quality as a manual-inspection signal for now"
        )

    return pages


#: A PDF engine: ``(path, image_out_dir) -> ParsedDocument``. It owns the
#: reading of the PDF: text, tables, pictures. What is read from the source
#: file whatever the engine (vector geometry, letterhead) is not its job: see
#: :func:`describe_pdf_source`.
PdfEngine = Callable[[Path, Path | None], ParsedDocument]

DEFAULT_PDF_ENGINE = "docling"

_PDF_ENGINES: dict[str, PdfEngine] = {}


def register_pdf_engine(name: str, engine: PdfEngine) -> None:
    """Make ``engine`` selectable as ``parse_pdf(..., engine=name)``."""
    _PDF_ENGINES[name] = engine


def pdf_engine_names() -> list[str]:
    """Every selectable engine, built-in ones included."""
    return sorted({DEFAULT_PDF_ENGINE, "mineru", *_PDF_ENGINES})


def _resolve_pdf_engine(name: str) -> PdfEngine:
    if name in _PDF_ENGINES:
        return _PDF_ENGINES[name]
    if name == DEFAULT_PDF_ENGINE:
        return _parse_pdf_docling
    if name == "mineru":
        # Imported on demand: the adapter imports this module, and nobody who
        # stays on the default engine should pay for it.
        from atlas_rag.ingestion.mineru_engine import parse_pdf_mineru

        return parse_pdf_mineru
    raise ParserError(f"unknown PDF engine '{name}' (available: {', '.join(pdf_engine_names())})")


def parse_pdf(
    path: Path,
    image_out_dir: Path | None = None,
    *,
    engine: str = DEFAULT_PDF_ENGINE,
    check_text_layer: bool = True,
) -> ParsedDocument:
    """Parse a single PDF with the chosen engine.

    Args:
        path: Absolute path to the PDF file.
        image_out_dir: If provided, rasterized page images are written here as
            `page_NNN.png`.
        engine: ``"docling"`` (default), ``"mineru"``, or a name passed to
            :func:`register_pdf_engine`.
        check_text_layer: Re-read by OCR the pages whose text layer looks
            corrupted, and replace their text when OCR disagrees with it
            (:mod:`atlas_rag.ingestion.text_layer`). Costs one OCR pass per
            screened page. ``False`` trusts the text layer.

    Raises:
        ParserError: Missing file, unknown engine, or a failed conversion.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")
    parsed = _resolve_pdf_engine(engine)(path, image_out_dir)
    if check_text_layer:
        # Imported here: the module imports this one.
        from atlas_rag.ingestion.text_layer import verify_text_layer

        verify_text_layer(path, parsed)
    return parsed


def describe_pdf_source(path: Path, pages: list[ParsedPage]) -> list[str]:
    """Stamp on ``pages`` what is read from the PDF itself, whatever the engine.

    Vector-path density and the table zone come from the source file, not from
    the engine's reading of it: a drawing must be recognised as a drawing even
    when the engine that parsed it has no notion of one. Returns the letterhead
    lines of the document.
    """
    geometry = page_geometry(path)
    for page in pages:
        path_count, total, zone = geometry.get(page.page_number, (0, 0, None))
        page.vector_path_count = path_count
        page.page_object_count = total
        page.table_zone = zone
    return letterhead_lines(path)


def render_pdf_pages(path: Path, image_out_dir: Path, *, scale: float = 2.0) -> dict[int, Path]:
    """Rasterize every page of ``path`` as ``page_NNN.png`` and return ``{page: file}``.

    For engines that do not hand back page images. Same naming and same scale
    as the Docling path, so the vision stage sees the same thing either way.
    """
    import pypdfium2 as pdfium

    image_out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[int, Path] = {}
    document = pdfium.PdfDocument(str(path))
    try:
        for index in range(len(document)):
            target = image_out_dir / f"page_{index + 1:03d}.png"
            document[index].render(scale=scale).to_pil().save(target)
            written[index + 1] = target
    finally:
        document.close()
    return written


def _parse_pdf_docling(path: Path, image_out_dir: Path | None = None) -> ParsedDocument:
    """Parse a single PDF with Docling and return a `ParsedDocument`.

    Args:
        path: Absolute path to the PDF file.
        image_out_dir: If provided, rasterized page images are written here as
            `page_NNN.png`. The directory is created on demand.

    Raises:
        ParserError: If Docling fails to convert the document.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    log = logger.bind(file=path.name)
    log.info("docling_parse_start")

    converter = _build_converter()
    started = time.perf_counter()
    try:
        conv_result = converter.convert(str(path))
    except Exception as exc:
        raise ParserError(f"Docling failed on {path.name}: {exc}") from exc

    document = conv_result.document
    duration = time.perf_counter() - started

    warnings: list[str] = []
    try:
        markdown = document.export_to_markdown()
    except Exception as exc:
        warnings.append(f"markdown_export_failed: {exc}")
        markdown = ""

    pages = _extract_pages(conv_result, document, image_out_dir, warnings, path)

    metadata = ParsedMetadata(
        title=getattr(document, "name", None) or path.stem,
        language_detected=detect_language(markdown),
        letterhead=letterhead_lines(path),
        total_pages=len(pages),
        parsing_duration_s=round(duration, 3),
        parser_warnings=warnings,
        table_count=len(getattr(document, "tables", []) or []),
        image_count=len(getattr(document, "pictures", []) or []),
    )

    log.info(
        "docling_parse_done",
        pages=metadata.total_pages,
        duration_s=metadata.parsing_duration_s,
        language=metadata.language_detected,
        tables=metadata.table_count,
        warnings=len(warnings),
    )

    return ParsedDocument(
        source_path=path,
        markdown=markdown,
        pages=pages,
        metadata=metadata,
    )


# Plain-text formats, read without Docling: they are already text.
_TEXT_SUFFIXES = {".txt", ".csv", ".md", ".tsv", ".log", ".json"}

# Office formats Docling reads without its PDF pipeline: no OCR, no table model
# and no rasterization, since the file already holds its structure.
_OFFICE_SUFFIXES = {".docx", ".xlsx", ".pptx"}

# HTML takes the same path: Docling reads it natively and keeps headings and
# tables.
_HTML_SUFFIXES = {".html", ".htm"}

_EMAIL_SUFFIXES = {".eml"}

# Word 97-2003 (OLE2). Docling only reads OOXML, so the file is first converted
# to ``.docx`` with LibreOffice: see `parse_doc_document`.
_DOC_SUFFIX = ".doc"

# Standalone images skip Docling: its OCR pass would cost time for nothing,
# since the vision stage reads the pixels anyway. See `parse_image_document`.
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def parse_text_document(path: Path) -> ParsedDocument:
    """Parse a plain-text document (``.txt``, ``.csv``, ...) as a single page.

    No OCR and no rasterization: the bytes are already text. The whole file
    becomes one page, chunked and embedded like any other document.

    Raises:
        ParserError: If the file is missing.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    log = logger.bind(file=path.name)
    log.info("text_parse_start")
    started = time.perf_counter()
    text = path.read_text(encoding="utf-8", errors="replace")
    duration = time.perf_counter() - started

    metadata = ParsedMetadata(
        title=path.stem,
        language_detected=detect_language(text),
        total_pages=1,
        parsing_duration_s=round(duration, 3),
    )
    log.info("text_parse_done", chars=len(text), language=metadata.language_detected)
    return ParsedDocument(
        source_path=path,
        markdown=text,
        pages=[ParsedPage(page_number=1, text=text, has_images=False)],
        metadata=metadata,
    )


# The `hidden` attribute of an opening tag: bare, or with any value
# (`hidden=""`, `hidden="until-found"`). `type="hidden"` is a value, not this
# attribute, and is left alone.
_HIDDEN_ATTRIBUTE_RE = re.compile(
    r"""(<[a-zA-Z][^<>]*?)\s+hidden(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'>]+))?(?=[\s/>])""",
    re.IGNORECASE,
)


def unfold_html(html: str) -> str:
    """Drop the ``hidden`` attribute so folded panels are read.

    An FAQ or a product page keeps its answers in accordion panels marked
    ``hidden`` until clicked, and the HTML reader skips hidden elements: the
    questions would be indexed without their answers.

    Unfolding everything also brings in what a site hides for good (a closed
    menu, a dialog). That noise is preferred to a missing answer.
    """
    previous = None
    while previous != html:  # one attribute per pass; a tag can only carry one
        previous = html
        html = _HIDDEN_ATTRIBUTE_RE.sub(r"\1", html)
    return html


def parse_html_document(path: Path) -> ParsedDocument:
    """Parse an HTML page, folded panels included (see :func:`unfold_html`)."""
    if not path.exists():
        raise ParserError(f"File not found: {path}")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    unfolded = unfold_html(text)
    if unfolded == text:
        return parse_office_document(path)
    with tempfile.TemporaryDirectory(prefix="atlas-html-") as workdir:
        copy = Path(workdir) / path.name
        copy.write_text(unfolded, encoding="utf-8")
        parsed = parse_office_document(copy)
    return parsed.model_copy(update={"source_path": path})


def parse_office_document(path: Path) -> ParsedDocument:
    """Read a DOCX, XLSX, PPTX or HTML file with Docling, without the PDF pipeline.

    These formats already hold their structure, so there is no OCR, no layout
    detection and no rasterization. The document comes out as a single page,
    which the chunker then splits (a table stays whole, prose is bounded in
    tokens). A PPTX gives one page per slide instead. Merged cells need no
    handling here: Docling's Markdown repeats the anchor value on every row the
    cell covers.

    A large workbook or a long text document is not split by sheet or section,
    so the boundaries of its extracts do not follow the document structure.

    Raises:
        ParserError: Missing file, or a conversion Docling refused.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    log = logger.bind(file=path.name)
    log.info("docling_office_parse_start", suffix=path.suffix.lower())

    started = time.perf_counter()
    try:
        from docling.document_converter import DocumentConverter

        document = DocumentConverter().convert(str(path)).document
        markdown = document.export_to_markdown()
    except Exception as exc:
        raise ParserError(f"Docling failed on {path.name}: {exc}") from exc
    duration = time.perf_counter() - started

    tables = list(getattr(document, "tables", []) or [])
    metadata = ParsedMetadata(
        title=getattr(document, "name", None) or path.stem,
        language_detected=detect_language(markdown),
        total_pages=1,
        parsing_duration_s=round(duration, 3),
        table_count=len(tables),
        image_count=0,
    )
    log.info(
        "docling_office_parse_done",
        duration_s=metadata.parsing_duration_s,
        chars=len(markdown),
        tables=len(tables),
    )
    pages = [ParsedPage(page_number=1, text=markdown, has_tables=bool(tables))]
    if path.suffix.lower() == ".pptx":
        slides = _slides_as_pages(document, path)
        if slides:
            pages = slides
            markdown = "\n\n".join(page.text for page in pages)
            metadata.total_pages = len(pages)
    return ParsedDocument(source_path=path, markdown=markdown, pages=pages, metadata=metadata)


def _speaker_notes(path: Path) -> dict[int, str]:
    """Speaker notes by slide number (1-based). Empty when they cannot be read.

    Docling does not export them, and the notes often hold what the slide only
    alludes to.
    """
    try:
        from pptx import Presentation

        slides = Presentation(str(path)).slides
        return {
            number: " ".join(slide.notes_slide.notes_text_frame.text.split())
            for number, slide in enumerate(slides, start=1)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None
        }
    except Exception as exc:
        logger.bind(file=path.name).warning("pptx_notes_unreadable", error=str(exc))
        return {}


def _slides_as_pages(document: Any, path: Path) -> list[ParsedPage]:
    """One page per slide, so that a citation names the slide.

    Read as a single page, a deck would cite everything as page 1 and mix
    unrelated slides in one extract.
    """
    notes = _speaker_notes(path)
    pages: list[ParsedPage] = []
    for number in sorted(getattr(document, "pages", None) or {}):
        text = document.export_to_markdown(page_no=number)
        if notes.get(number):
            text = f"{text}\n\nSpeaker notes: {notes[number]}".strip()
        has_table = any(line.lstrip().startswith("|") for line in text.splitlines())
        pages.append(ParsedPage(page_number=number, text=text, has_tables=has_table))
    return pages


# Time allowed for LibreOffice to convert one ``.doc``. Generous for a text
# document, yet bounded so that a corrupted file that makes ``soffice`` loop
# cannot block a job forever.
_LIBREOFFICE_TIMEOUT_S = 60.0


def _convert_doc_to_docx(path: Path, outdir: Path) -> Path:
    """Convert a ``.doc`` (OLE2, Word 97-2003) to ``.docx`` with headless LibreOffice.

    A conversion rather than a text extractor, because the ``.docx`` then goes
    through the full Docling reader and keeps its tables and headings.

    ``outdir`` must be writable. ``soffice`` also writes its user profile under
    ``$HOME`` and fails at start-up when that directory is read-only.

    Raises:
        ParserError: ``soffice`` is missing, the conversion timed out, or it
            failed (non-zero exit code or no output file).
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    import subprocess

    log = logger.bind(file=path.name)
    log.info("doc_to_docx_start")
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [
                "soffice",
                "--headless",
                "--norestore",
                "--convert-to",
                "docx",
                "--outdir",
                str(outdir),
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=_LIBREOFFICE_TIMEOUT_S,
        )
    except FileNotFoundError as exc:
        raise ParserError(
            f"LibreOffice (soffice) not found: cannot convert {path.name} to .docx"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ParserError(
            f"LibreOffice conversion of {path.name} timed out after {_LIBREOFFICE_TIMEOUT_S:.0f}s"
        ) from exc
    duration = time.perf_counter() - started

    docx_path = outdir / f"{path.stem}.docx"
    if result.returncode != 0 or not docx_path.exists():
        detail = (result.stderr or result.stdout or "").strip().replace("\n", " ")[:400]
        raise ParserError(
            f"LibreOffice conversion of {path.name} failed "
            f"(exit code {result.returncode})" + (f": {detail}" if detail else "")
        )
    log.info("doc_to_docx_done", duration_s=round(duration, 3))
    return docx_path


def parse_doc_document(path: Path) -> ParsedDocument:
    """Read a ``.doc`` (Word 97-2003): LibreOffice conversion, then Docling.

    The converted file lives in a temporary directory removed on return.
    ``source_path`` of the result is the original ``.doc``, the name a citation
    must carry.

    Raises:
        ParserError: Missing file, failed conversion (see
            :func:`_convert_doc_to_docx`), or a ``.docx`` Docling could not read.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    with tempfile.TemporaryDirectory(prefix="atlas-doc2docx-") as tmp_str:
        docx_path = _convert_doc_to_docx(path, Path(tmp_str))
        parsed = parse_office_document(docx_path)

    return parsed.model_copy(update={"source_path": path})


def parse_image_document(path: Path, image_out_dir: Path | None = None) -> ParsedDocument:
    """Read a standalone image (``.png``, ``.jpg``, ``.jpeg``) as a single page.

    Docling is not involved. The page has no text, ``has_images=True`` and
    ``total_image_area_ratio=1.0`` (the image is the page), so the chunker makes
    it one ``image_page`` chunk, as it does for the same image found on a PDF
    page.

    Raises:
        ParserError: Missing file, or an image PIL cannot read.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")

    from PIL import Image

    log = logger.bind(file=path.name)
    log.info("image_parse_start")
    started = time.perf_counter()
    image_path: Path | None = None
    try:
        with Image.open(path) as src:
            img = src.convert("RGB")
            if image_out_dir is not None:
                image_out_dir.mkdir(parents=True, exist_ok=True)
                image_path = image_out_dir / "page_001.png"
                img.save(image_path)
    except Exception as exc:
        raise ParserError(f"unreadable image ({path.name}): {exc}") from exc
    duration = time.perf_counter() - started

    metadata = ParsedMetadata(
        title=path.stem,
        total_pages=1,
        parsing_duration_s=round(duration, 3),
        image_count=1,
    )
    log.info("image_parse_done", duration_s=metadata.parsing_duration_s)
    return ParsedDocument(
        source_path=path,
        markdown="",
        pages=[
            ParsedPage(
                page_number=1,
                text="",
                image_path=image_path,
                has_images=True,
                image_count=1,
                largest_image_area_ratio=1.0,
                total_image_area_ratio=1.0,
            )
        ],
        metadata=metadata,
    )


#: Read sheet by sheet, one extract per row (:mod:`atlas_rag.ingestion.spreadsheet`).
_SPREADSHEET_SUFFIXES = {".xlsx", ".xlsm", ".csv", ".tsv"}


def parse_spreadsheet(path: Path, *, max_rows: int = DEFAULT_MAX_ROWS) -> ParsedDocument:
    """Read a workbook or a delimited file as one page per sheet.

    The page number is the sheet's position in the workbook, so a citation to
    ``[file.xlsx, page 2]`` points at the second tab. Each page carries its
    :class:`~atlas_rag.ingestion.spreadsheet.SheetData`; its ``text`` is the
    sheet card, which is also what the document-level Markdown is made of.

    Raises:
        ParserError: Missing file, or a file that cannot be read as a table.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")
    log = logger.bind(file=path.name)
    started = time.perf_counter()
    try:
        if path.suffix.lower() in {".csv", ".tsv"}:
            sheets = read_delimited(path, max_rows=max_rows)
        else:
            sheets = read_workbook(path, max_rows=max_rows)
    except SpreadsheetError as exc:
        raise ParserError(str(exc)) from exc

    warnings = [
        f"sheet '{s.name}': only the first {len(s.rows)} of {s.total_rows} rows are indexed"
        for s in sheets
        if s.truncated
    ]
    pages = [
        ParsedPage(page_number=s.index, text=render_card(s), has_tables=True, sheet=s)
        for s in sheets
    ]
    markdown = "\n\n".join(page.text for page in pages)
    duration = time.perf_counter() - started
    log.info(
        "spreadsheet_parse_done",
        sheets=len(sheets),
        rows=sum(len(s.rows) for s in sheets),
        truncated=len(warnings),
        duration_s=round(duration, 3),
    )
    return ParsedDocument(
        source_path=path,
        markdown=markdown,
        pages=pages,
        metadata=ParsedMetadata(
            title=path.stem,
            language_detected=detect_language(markdown),
            total_pages=len(pages),
            parsing_duration_s=duration,
            parser_warnings=warnings,
            table_count=len(sheets),
        ),
    )


def parse_email(path: Path) -> ParsedDocument:
    """Parse an ``.eml`` as one page: headers, attachment names, body.

    Raises:
        ParserError: File missing, or not an e-mail.
    """
    if not path.exists():
        raise ParserError(f"File not found: {path}")
    started = time.perf_counter()
    try:
        email = read_eml(path)
    except EmailError as exc:
        raise ParserError(str(exc)) from exc
    text = render_email(email)
    warnings = (
        [f"{len(email.attachments)} attachment(s) named but not ingested"]
        if email.attachments
        else []
    )
    logger.bind(file=path.name).info(
        "email_parse_done", chars=len(text), attachments=len(email.attachments)
    )
    return ParsedDocument(
        source_path=path,
        markdown=text,
        pages=[ParsedPage(page_number=1, text=text)],
        metadata=ParsedMetadata(
            title=email.subject or path.stem,
            language_detected=detect_language(email.body or text),
            total_pages=1,
            parsing_duration_s=round(time.perf_counter() - started, 3),
            parser_warnings=warnings,
        ),
    )


def parse_document(
    path: Path,
    image_out_dir: Path | None = None,
    *,
    pdf_engine: str = DEFAULT_PDF_ENGINE,
    check_text_layer: bool = True,
    spreadsheet_by_rows: bool = True,
    spreadsheet_max_rows: int = DEFAULT_MAX_ROWS,
) -> ParsedDocument:
    """Parse any supported document, dispatching on the file extension.

    PDFs go through the engine named by ``pdf_engine``, spreadsheets through
    :func:`parse_spreadsheet`, images through :func:`parse_image_document`,
    ``.doc`` through :func:`parse_doc_document`, HTML through
    :func:`parse_html_document`, other office files through
    :func:`parse_office_document`, ``.eml`` through :func:`parse_email` and
    text-like files through :func:`parse_text_document`.

    With ``spreadsheet_by_rows=False`` a workbook is read by Docling as one
    page and a CSV as plain text.

    Raises:
        ParserError: For an unsupported extension or a parse failure.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path, image_out_dir, engine=pdf_engine, check_text_layer=check_text_layer)
    if spreadsheet_by_rows and suffix in _SPREADSHEET_SUFFIXES:
        return parse_spreadsheet(path, max_rows=spreadsheet_max_rows)
    if suffix in _IMAGE_SUFFIXES:
        return parse_image_document(path, image_out_dir)
    if suffix == _DOC_SUFFIX:
        return parse_doc_document(path)
    if suffix in _HTML_SUFFIXES:
        return parse_html_document(path)
    if suffix in _OFFICE_SUFFIXES:
        return parse_office_document(path)
    if suffix in _EMAIL_SUFFIXES:
        return parse_email(path)
    if suffix in _TEXT_SUFFIXES:
        return parse_text_document(path)
    raise ParserError(f"unsupported document type: {path.suffix} ({path.name})")
