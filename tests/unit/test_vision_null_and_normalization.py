"""Vision descriptions: ``null`` fields and normalisation of the rendered text."""

from __future__ import annotations

from atlas_rag.ingestion.vision import SchemaDescription

# Written as escapes: an invisible character in a source file is easily lost.
_EN_DASH = "\u2013"
_NBSP = "\u00a0"


def test_null_on_list_fields_does_not_lose_the_description() -> None:
    description = SchemaDescription.model_validate(
        {
            "designation": "Transformateur 1000 kVA",
            "principal_dimensions": ["1627 mm", "970 mm", "1711 mm"],
            "nomenclature": ["8 | plaque signalétique | 1"],
            "tolerances": None,
            "surface_finish": None,
            "treatments": None,
            "standards": None,
            "summary": "Plan coté du transformateur.",
        }
    )
    assert description.tolerances == []
    assert description.standards == []
    text = description.to_embedding_text()
    assert "1627 mm" in text
    assert "plaque signalétique" in text


def test_null_becomes_the_default_declared_by_each_field() -> None:
    description = SchemaDescription.model_validate(
        {"designation": None, "summary": None, "views": None, "scale": None}
    )
    assert description.designation is None
    assert description.summary == ""
    assert description.views == []
    assert description.scale is None


def test_empty_description_renders_as_empty_text() -> None:
    assert SchemaDescription.model_validate({}).to_embedding_text() == ""


def test_rendered_text_is_normalised() -> None:
    description = SchemaDescription.model_validate(
        {
            "summary": f"Sectionneurs DIN 2{_EN_DASH}3, calibre 160{_NBSP}A.",
            "standards": [f"IEC 60947{_EN_DASH}3"],
        }
    )
    text = description.to_embedding_text()
    assert "DIN 2-3" in text
    assert "160 A" in text
    assert "IEC 60947-3" in text
    assert _EN_DASH not in text and _NBSP not in text


def test_normalisation_leaves_clean_text_unchanged() -> None:
    description = SchemaDescription.model_validate(
        {"summary": "Cotes en mm², tolérance ±0,5 — vue de face."}
    )
    assert description.to_embedding_text() == "Cotes en mm², tolérance ±0,5 — vue de face."
