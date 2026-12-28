"""Structured description of visual pages by a vision model.

A drawing, a scanned plan or a schematic rasterises to a page whose content
lives in the pixels: views, dimensions, tolerances, material, title block. This
module asks a vision model to read such a page and return a structured
description, which is rendered as text and indexed with the page.

The model transcribes what is legible and leaves a field empty otherwise: a
wrong value on a technical document is worse than a missing one.
"""

from __future__ import annotations

import base64
import io
import json
import time
from typing import TYPE_CHECKING, Any

from PIL import Image
from pydantic import BaseModel, Field, model_validator
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from atlas_rag.providers.base import is_transient
from atlas_rag.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from atlas_rag.config import Settings

logger = get_logger(__name__)

#: Generous enough for a slow model, short enough not to hold a worker slot
#: on a stalled one.
_OPENAI_COMPATIBLE_TIMEOUT_S = 120.0

# Drawings carry fine dimension text, so the longest edge stays large before
# downscaling.
MAX_IMAGE_DIMENSION_PX = 2000
JPEG_QUALITY = 90


class VisionError(RuntimeError):
    """Raised when the vision description fails after retries."""


class SchemaDescription(BaseModel):
    """Structured reading of a visual page.

    Every field is best effort: empty means "not legible or not present on the
    page", never a guess.
    """

    designation: str | None = Field(default=None, description="Designation of the part")
    drawing_reference: str | None = Field(
        default=None, description="Reference read in the title block"
    )
    material: str | None = Field(default=None, description="Material and material standard")
    views: list[str] = Field(default_factory=list, description="Views shown")
    principal_dimensions: list[str] = Field(
        default_factory=list, description="Main dimensions with tolerances, verbatim"
    )
    tolerances: list[str] = Field(
        default_factory=list, description="General and geometric tolerances"
    )
    surface_finish: list[str] = Field(default_factory=list, description="Surface finish (Ra...)")
    treatments: list[str] = Field(
        default_factory=list, description="Treatments (passivation, anodising, heat treatment...)"
    )
    standards: list[str] = Field(default_factory=list, description="Standards cited")
    scale: str | None = Field(default=None, description="Scale of the drawing")
    revision: str | None = Field(default=None, description="Revision index")
    cartouche_notes: list[str] = Field(
        default_factory=list,
        description="Other title block information (customer, drafter, date...)",
    )
    #: Bill of materials of an assembly drawing. The quantity is part of each
    #: line: without it a line total reads as a unit value.
    nomenclature: list[str] = Field(
        default_factory=list,
        description=(
            "Lines of the bill of materials or component list, verbatim, one per "
            'entry, as "item | designation | quantity | value".'
        ),
    )
    summary: str = Field(default="", description="Summary paragraph, in the language of the page")

    @model_validator(mode="before")
    @classmethod
    def _null_means_default(cls, data: Any) -> Any:
        """Replace a ``null`` from the model with the field's declared default.

        Models answer ``null`` for fields a page does not carry. Empty and
        ``null`` mean the same thing here, so one must not fail validation and
        lose the whole description. The default is read from the field, so a
        field added later is covered.
        """
        if not isinstance(data, dict):
            return data
        for name, field_info in cls.model_fields.items():
            if name in data and data[name] is None:
                data[name] = field_info.get_default(call_default_factory=True)
        return data

    def to_embedding_text(self) -> str:
        """Render the fields as the text indexed for the page.

        The result is normalised like parsed text: for a visual page it is the
        only text the index holds, so a typographic dash or a non-breaking
        space in it would hide the page from a plain-keyboard query.
        """
        from atlas_rag.utils.text import normalize_text

        lines: list[str] = []
        head: list[str] = []
        if self.designation:
            head.append(self.designation)
        if self.drawing_reference:
            head.append(f"reference {self.drawing_reference}")
        if head:
            lines.append("Technical drawing: " + " — ".join(head) + ".")
        if self.summary:
            lines.append(self.summary)
        if self.views:
            lines.append("Views: " + ", ".join(self.views) + ".")
        if self.principal_dimensions:
            lines.append("Main dimensions: " + "; ".join(self.principal_dimensions) + ".")
        if self.nomenclature:
            # One line per component: flattening them into a sentence loses
            # which quantity and value belong to which item.
            lines.append("Bill of materials:\n" + "\n".join(f"- {e}" for e in self.nomenclature))
        if self.tolerances:
            lines.append("Tolerances: " + "; ".join(self.tolerances) + ".")
        if self.surface_finish:
            lines.append("Surface finish: " + "; ".join(self.surface_finish) + ".")
        if self.material:
            lines.append(f"Material: {self.material}.")
        if self.treatments:
            lines.append("Treatments: " + "; ".join(self.treatments) + ".")
        if self.standards:
            lines.append("Standards: " + ", ".join(self.standards) + ".")
        if self.scale:
            lines.append(f"Scale: {self.scale}.")
        if self.revision:
            lines.append(f"Revision: {self.revision}.")
        if self.cartouche_notes:
            lines.append("Title block: " + "; ".join(self.cartouche_notes) + ".")
        return normalize_text("\n".join(lines).strip())


# The prompt claims no domain of expertise on purpose: a model told it is a
# specialist of technical drawings refuses the pages that are not drawings.
# Rule 1 states it explicitly.
_VISION_SYSTEM = """\
You read the image of one page of a document and produce a structured, faithful \
description of it. The page can be of any kind: technical or architectural \
drawing, map, diagram, chart, photo, table, form, administrative or legal page.

Rules:
1. Never refuse a page. No page is outside your scope: if it is not a technical \
drawing, fill `summary` and the fields that apply, and leave the others empty.
2. Transcribe legible values verbatim: dimensions, amounts, dates, tolerances, \
units, references, standards, revision indices. Do not convert or rephrase numbers.
3. Invent nothing. If a piece of information is illegible or absent, leave the \
field empty (empty list or null). An invented value is a serious error.
4. Describe what is not written out and only the image carries: what a drawing \
shows, what a map delimits, what a chart plots, where a marker sits relative to \
the drawn areas.
5. For a technical drawing, read the title block (designation, reference, \
material, scale, revision, date) and list the views as they are titled.
6. If the page carries a bill of materials (a table listing item numbers with \
quantity and weight), transcribe it line by line into `nomenclature` and never \
omit the quantity: a line weight taken for a unit weight is wrong by a factor \
equal to the quantity.
7. Write in the language of the page. Documents may mix languages: copy terms, \
labels and values exactly as written, without translating them.
8. `summary` is a paragraph of 3 to 5 sentences in the language of the page: \
what kind of page it is, what it shows and its salient elements, from what is \
visible only.

Answer by calling the tool `record_schema_description` with the fields filled in."""

_TOOL_SCHEMA: dict[str, Any] = {
    "name": "record_schema_description",
    "description": "Record the structured reading of the page.",
    "input_schema": {
        "type": "object",
        "properties": {
            "designation": {"type": ["string", "null"], "description": "Designation of the part"},
            "drawing_reference": {
                "type": ["string", "null"],
                "description": "Reference in the title block",
            },
            "material": {
                "type": ["string", "null"],
                "description": "Material and material standard",
            },
            "views": {"type": "array", "items": {"type": "string"}},
            "nomenclature": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "If the page carries a bill of materials or component list "
                    "(a table listing item numbers with quantities and weights), "
                    "transcribe one entry per table line, verbatim, as "
                    '"item | designation | quantity | value". Never omit the '
                    "quantity: without it a line total reads as a unit value. "
                    "Include the subtotal and total lines. Empty list if the "
                    "page carries no bill of materials."
                ),
            },
            "principal_dimensions": {
                "type": "array",
                "items": {"type": "string"},
                # Each entry must name what it measures: a bare number cannot
                # be tied to anything by whoever reads the description.
                "description": (
                    "Each entry names what it measures, then gives the value verbatim: "
                    '"<measured element>: <value> <unit>". A bare number is unusable: '
                    '"6.09" does not say what it is, "Living room (width): 6.09 m" does. '
                    "List first the dimensions drawn on the views (dimension lines, "
                    "annotations, markers), then those printed in a table or a bill of "
                    "materials, saying where each comes from. Keep tolerances as written."
                ),
            },
            "tolerances": {"type": "array", "items": {"type": "string"}},
            "surface_finish": {"type": "array", "items": {"type": "string"}},
            "treatments": {"type": "array", "items": {"type": "string"}},
            "standards": {"type": "array", "items": {"type": "string"}},
            "scale": {"type": ["string", "null"]},
            "revision": {"type": ["string", "null"]},
            "cartouche_notes": {"type": "array", "items": {"type": "string"}},
            "summary": {
                "type": "string",
                "description": "Summary of 3 to 5 sentences, in the language of the page",
            },
        },
        "required": ["summary"],
    },
}

_USER_INSTRUCTION = "Read this page and call the tool record_schema_description."


def _image_to_b64(
    path: Path, zone: tuple[float, float, float, float] | None = None
) -> tuple[str, str]:
    """Load, crop, downscale and JPEG-encode an image.

    The crop comes before the downscale, so a small table on a large page
    keeps its native resolution.

    Args:
        path: The image on disk.
        zone: ``(left, top, right, bottom)`` as fractions of the page, origin
            at the top left. ``None`` keeps the whole image.

    Returns:
        ``(media_type, base64_data)``.
    """
    with Image.open(path) as src:
        img = src.convert("RGB")
        if zone is not None:
            width, height = img.size
            left, top, right, bottom = zone
            box = (
                max(0, int(left * width)),
                max(0, int(top * height)),
                min(width, int(right * width)),
                min(height, int(bottom * height)),
            )
            # A degenerate zone falls back to the whole image rather than an
            # empty crop.
            if box[2] - box[0] >= 32 and box[3] - box[1] >= 32:
                img = img.crop(box)
        if max(img.size) > MAX_IMAGE_DIMENSION_PX:
            img.thumbnail((MAX_IMAGE_DIMENSION_PX, MAX_IMAGE_DIMENSION_PX))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
        data = buf.getvalue()
    return "image/jpeg", base64.b64encode(data).decode("ascii")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1.5, min=1, max=20),
    retry=retry_if_exception(is_transient),
    reraise=True,
)
def _call_vision(client: Any, **kwargs: Any) -> Any:
    return client.messages.create(**kwargs)


def _extract_tool_input(response: Any) -> dict[str, Any]:
    """Pull the forced tool-call input from the response; fall back to JSON text."""
    for block in response.content:
        if (
            getattr(block, "type", None) == "tool_use"
            and getattr(block, "name", "") == _TOOL_SCHEMA["name"]
        ):
            return dict(block.input)
    # Defensive: some responses may inline JSON as text.
    for block in response.content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "") or ""
            try:
                start, end = text.index("{"), text.rindex("}") + 1
                return dict(json.loads(text[start:end]))
            except (ValueError, json.JSONDecodeError):
                continue
    raise VisionError("no structured tool output in Vision response")


def context_blocks(page_text: str | None, budget: int) -> list[str]:
    """The text blocks sent with the image.

    The text found on the page tells the model what the image illustrates. The
    block says in so many words that it is not a reading of the image, so the
    model does not copy values from it as if it had read them there.

    Args:
        page_text: Text parsed from the same page, if any.
        budget: Maximum number of characters of ``page_text`` to send; ``0``
            sends none.
    """
    blocks: list[str] = []
    if page_text and budget > 0:
        excerpt = page_text.strip()[:budget]
        if excerpt:
            blocks.append(
                "Text found on the same page, to situate what the image illustrates. "
                "It helps you understand what the page is about; it is not a reading of "
                "the image. Do not copy any value from it as if you had read it in the "
                f"image:\n{excerpt}"
            )
    return blocks


_TRUNCATED = "the description was cut at the output limit: a partial reading is not kept"


def _refuse_empty(description: SchemaDescription) -> None:
    """Raise when the model described nothing: that is a failed page, not a read one."""
    if not description.to_embedding_text().strip():
        raise VisionError("the model returned an empty description")


def describe_schema(
    image_path: Path,
    settings: Settings,
    *,
    page_text: str | None = None,
    zone: tuple[float, float, float, float] | None = None,
    client: Any | None = None,
) -> SchemaDescription:
    """Return a structured reading of the page image at ``image_path``.

    Args:
        image_path: Rasterised page (PNG or JPEG) on disk.
        settings: Application settings (provider, model, keys).
        page_text: Text parsed from the same page, sent as context.
        zone: Region of the image to read, as ``(left, top, right, bottom)``
            fractions; ``None`` reads the whole image.
        client: Anthropic client to use. When given it is always used,
            whatever ``settings.vision_provider`` says.

    Raises:
        VisionError: If the image is missing, the provider is not configured,
            the call fails after retries or the output does not validate.
    """
    if not image_path.exists():
        raise VisionError(f"image not found: {image_path}")

    if client is None and settings.vision_provider == "openai_compatible":
        return _describe_via_openai_compatible(image_path, settings, page_text=page_text, zone=zone)

    if client is None:
        import anthropic

        api_key = settings.anthropic_api_key.get_secret_value()
        if not api_key:
            raise VisionError("ANTHROPIC_API_KEY is empty.")
        client = anthropic.Anthropic(api_key=api_key)

    model = settings.vision_model or settings.anthropic_model_default
    media_type, b64 = _image_to_b64(image_path, zone)

    user_blocks: list[dict[str, Any]] = [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": b64},
        }
    ]
    for block in context_blocks(page_text, settings.ingestion_vision_context_chars):
        user_blocks.append({"type": "text", "text": block})
    user_blocks.append({"type": "text", "text": _USER_INSTRUCTION})

    log = logger.bind(model=model, image=image_path.name)
    log.info("vision_start")
    started = time.perf_counter()
    try:
        response = _call_vision(
            client,
            model=model,
            max_tokens=2000,
            temperature=0.0,
            system=_VISION_SYSTEM,
            tools=[_TOOL_SCHEMA],
            tool_choice={"type": "tool", "name": _TOOL_SCHEMA["name"]},
            messages=[{"role": "user", "content": user_blocks}],
        )
    except Exception as exc:
        raise VisionError(f"Vision call failed: {exc}") from exc

    if getattr(response, "stop_reason", None) == "max_tokens":
        raise VisionError(_TRUNCATED)
    data = _extract_tool_input(response)
    try:
        description = SchemaDescription.model_validate(data)
    except Exception as exc:
        raise VisionError(f"Vision output failed validation: {exc}") from exc
    _refuse_empty(description)

    usage = getattr(response, "usage", None)
    log.info(
        "vision_done",
        duration_s=round(time.perf_counter() - started, 2),
        dims=len(description.principal_dimensions),
        views=len(description.views),
        standards=len(description.standards),
        in_tokens=getattr(usage, "input_tokens", None),
        out_tokens=getattr(usage, "output_tokens", None),
    )
    return description


def _openai_tool_schema() -> dict[str, Any]:
    """The same tool in the shape an OpenAI-compatible API expects.

    Derived from :data:`_TOOL_SCHEMA` rather than copied, so both providers
    are asked exactly the same question.
    """
    return {
        "type": "function",
        "function": {
            "name": _TOOL_SCHEMA["name"],
            "description": _TOOL_SCHEMA["description"],
            "parameters": _TOOL_SCHEMA["input_schema"],
        },
    }


def _describe_via_openai_compatible(
    image_path: Path,
    settings: Settings,
    *,
    page_text: str | None = None,
    zone: tuple[float, float, float, float] | None = None,
) -> SchemaDescription:
    """Read the page through any OpenAI-compatible server, local or hosted.

    The server needs a ``/chat/completions`` route that accepts an image and a
    forced tool call.
    """
    import httpx

    model = settings.vision_model
    if not settings.vision_base_url or not model:
        raise VisionError(
            "vision_provider='openai_compatible' needs VISION_BASE_URL and VISION_MODEL."
        )

    # No key is a valid configuration: a local server usually asks for none.
    api_key = settings.vision_api_key.get_secret_value()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    media_type, b64 = _image_to_b64(image_path, zone)

    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}}
    ]
    for block in context_blocks(page_text, settings.ingestion_vision_context_chars):
        content.append({"type": "text", "text": block})
    content.append({"type": "text", "text": _USER_INSTRUCTION})

    url = settings.vision_base_url.rstrip("/") + "/chat/completions"
    log = logger.bind(model=model, image=image_path.name, provider="openai_compatible")
    log.info("vision_start")
    started = time.perf_counter()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.5, min=1, max=20),
        retry=retry_if_exception(is_transient),
        reraise=True,
    )
    def _post() -> Any:
        """One request, with the same retry policy as :func:`_call_vision`."""
        response = httpx.post(
            url,
            headers=headers,
            json={
                "model": model,
                # Low rather than zero: open models drift more at their
                # default temperature.
                "temperature": 0.15,
                "max_tokens": 2000,
                "tools": [_openai_tool_schema()],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": _TOOL_SCHEMA["name"]},
                },
                "messages": [
                    {"role": "system", "content": _VISION_SYSTEM},
                    {"role": "user", "content": content},
                ],
            },
            timeout=_OPENAI_COMPATIBLE_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json()

    try:
        payload = _post()
    except Exception as exc:
        raise VisionError(f"Vision call failed (openai_compatible): {exc}") from exc

    choice = (payload.get("choices") or [{}])[0]
    if choice.get("finish_reason") == "length":
        raise VisionError(_TRUNCATED)
    message = choice.get("message") or {}
    calls = message.get("tool_calls") or []
    if not calls:
        # Quote what the model said instead: a refusal explains itself.
        reply = (message.get("content") or "").strip().replace("\n", " ")
        detail = f' Model reply: "{reply[:300]}"' if reply else ""
        raise VisionError(f"{model} did not call the tool despite the forced tool_choice.{detail}")
    try:
        data = json.loads(calls[0]["function"]["arguments"])
        description = SchemaDescription.model_validate(data)
    except Exception as exc:
        raise VisionError(f"Vision output failed validation (openai_compatible): {exc}") from exc
    _refuse_empty(description)

    usage = payload.get("usage") or {}
    log.info(
        "vision_done",
        duration_s=round(time.perf_counter() - started, 2),
        dims=len(description.principal_dimensions),
        views=len(description.views),
        standards=len(description.standards),
        in_tokens=usage.get("prompt_tokens"),
        out_tokens=usage.get("completion_tokens"),
    )
    return description
