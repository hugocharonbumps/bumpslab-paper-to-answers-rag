"""E-mails (.eml) and HTML are documents like the others.

The e-mails are built with the standard library, so what is read back is a
real RFC 5322 message, not a hand-written string. The HTML test runs Docling
for real.
"""

from __future__ import annotations

from email.message import EmailMessage
from typing import TYPE_CHECKING

import pytest

from atlas_rag.ingestion.chunker import DocumentMeta, chunk_document
from atlas_rag.ingestion.email_message import html_to_text, read_eml
from atlas_rag.ingestion.parser import ParserError, parse_document

if TYPE_CHECKING:
    from pathlib import Path


def _message(**headers: str) -> EmailMessage:
    message = EmailMessage()
    base = {
        "From": "Élodie Martin <elodie.martin@atelier.example>",
        "To": "achats@fournisseur.example",
        "Subject": "Réclamation — vérin Ø50 hors tolérance",
        "Date": "Thu, 12 Mar 2026 14:05:00 +0100",
    }
    for name, value in (base | headers).items():
        message[name] = value
    return message


def _write(tmp_path: Path, message: EmailMessage, name: str = "reclamation.eml") -> Path:
    path = tmp_path / name
    path.write_bytes(message.as_bytes())
    return path


def test_an_email_is_one_page_with_its_headers_and_body(tmp_path: Path) -> None:
    message = _message(Cc="qualite@atelier.example")
    message.set_content("Bonjour,\n\nLe lot 4471 présente un alésage à 50,08 mm.\n")
    parsed = parse_document(_write(tmp_path, message))

    assert len(parsed.pages) == 1
    text = parsed.pages[0].text
    # The accented subject and sender travel RFC 2047-encoded on the wire.
    assert "Subject: Réclamation — vérin Ø50 hors tolérance" in text
    assert "From: Élodie Martin <elodie.martin@atelier.example>" in text
    assert "To: achats@fournisseur.example" in text
    assert "Cc: qualite@atelier.example" in text
    assert "Date: 2026-03-12 14:05 +0100" in text
    assert "alésage à 50,08 mm" in text
    assert text.index("Subject") < text.index("alésage"), "headers come before the body"
    assert parsed.metadata.title == "Réclamation — vérin Ø50 hors tolérance"
    assert parsed.metadata.language_detected == "fr"
    assert "Attachments" not in text
    assert parsed.metadata.parser_warnings == []


def test_attachments_are_named_and_reported_as_not_ingested(tmp_path: Path) -> None:
    message = _message()
    message.set_content("Voir le plan joint.")
    message.add_attachment(b"%PDF-1.4", maintype="application", subtype="pdf", filename="plan.pdf")
    message.add_attachment(b"a;b", maintype="text", subtype="csv", filename="mesures.csv")
    parsed = parse_document(_write(tmp_path, message))

    assert "Attachments: plan.pdf, mesures.csv" in parsed.pages[0].text
    assert "%PDF" not in parsed.pages[0].text, "an attachment's bytes are not the body"
    assert parsed.metadata.parser_warnings == ["2 attachment(s) named but not ingested"]


def test_plain_text_is_preferred_and_html_only_mail_is_still_read(tmp_path: Path) -> None:
    html = (
        "<html><head><style>p{color:red}</style></head><body>"
        "<p>Bonjour,</p><p>Couple de serrage&nbsp;: <b>25 Nm</b></p>"
        "<table><tr><td>M8</td><td>25</td></tr><tr><td>M10</td><td>49</td></tr></table>"
        "<script>track()</script></body></html>"
    )
    both = _message()
    both.set_content("VERSION TEXTE")
    both.add_alternative(html, subtype="html")
    text = parse_document(_write(tmp_path, both, "both.eml")).pages[0].text
    assert "VERSION TEXTE" in text
    assert "25 Nm" not in text

    only_html = _message()
    only_html.set_content(html, subtype="html")
    text = parse_document(_write(tmp_path, only_html, "html.eml")).pages[0].text
    assert "Bonjour,\nCouple de serrage : 25 Nm" in text
    assert "color:red" not in text
    assert "track()" not in text
    assert "<" not in text.split("\n\n", 1)[1]


def test_html_blocks_and_cells_do_not_merge() -> None:
    """ "M8</td><td>25" read as "M825" would be a wrong value, not a typo."""
    text = html_to_text("<table><tr><td>M8</td><td>25</td></tr><tr><td>M10</td><td>49</td></tr>")
    assert text.splitlines() == ["| M8 | 25", "| M10 | 49"]
    assert html_to_text("<p>a</p><p>b</p>") == "a\nb"
    assert html_to_text("<div>a</div>b") == "a\nb", "text after a closed block starts a line"


def test_a_head_that_is_never_closed_does_not_hide_the_body() -> None:
    html = "<html><head><meta charset=utf-8><body><p>Délai : 6 semaines</p></body></html>"
    assert html_to_text(html) == "Délai : 6 semaines"


def test_an_empty_text_part_gives_way_to_the_html_part(tmp_path: Path) -> None:
    message = _message(Subject="Offre", From="a@example.com")
    message.set_content("\n")
    message.add_alternative("<p>Délai : 6 semaines</p>", subtype="html")
    assert read_eml(_write(tmp_path, message)).body == "Délai : 6 semaines"


def test_a_latin1_body_keeps_its_accents(tmp_path: Path) -> None:
    raw = (
        b"From: a@b.example\r\nSubject: =?iso-8859-1?Q?D=E9lai?=\r\n"
        b"Content-Type: text/plain; charset=iso-8859-1\r\n"
        b"Content-Transfer-Encoding: 8bit\r\n\r\nLivraison retard\xe9e \xe0 la semaine 14.\r\n"
    )
    path = tmp_path / "latin.eml"
    path.write_bytes(raw)
    email = read_eml(path)
    assert email.subject == "Délai"
    assert email.body == "Livraison retardée à la semaine 14."


def test_an_unknown_charset_falls_back_to_windows_1252(tmp_path: Path) -> None:
    raw = (
        b"From: a@b.example\r\nSubject: Offre\r\n"
        b"Content-Type: text/plain; charset=x-inconnu\r\n"
        b"Content-Transfer-Encoding: 8bit\r\n\r\nPrix r\xe9vis\xe9 : 1250 \x80\r\n"
    )
    path = tmp_path / "charset.eml"
    path.write_bytes(raw)
    assert read_eml(path).body == "Prix révisé : 1250 €"


def test_a_file_that_is_not_an_email_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "faux.eml"
    path.write_bytes(b"\xff\xd8\xff\xe0 not an e-mail at all")
    with pytest.raises(ParserError, match="From, To, Subject, Date"):
        parse_document(path)


def test_an_email_is_chunked_and_cited_like_any_document(tmp_path: Path) -> None:
    from atlas_rag.utils.citations import CITATION_RE

    message = _message()
    message.set_content("Le lot 4471 présente un alésage à 50,08 mm.")
    parsed = parse_document(_write(tmp_path, message))
    chunks = chunk_document(parsed, doc_meta=DocumentMeta(document_id="d", doc_slug="mail"))
    assert chunks
    assert all(c.metadata.page_number == 1 for c in chunks)
    assert any("50,08 mm" in c.text and "Subject" in c.text for c in chunks)
    assert CITATION_RE.search("[reclamation.eml, page 1]")
    assert CITATION_RE.search("[notice.html, page 1]")


def test_html_keeps_headings_and_tables(tmp_path: Path) -> None:
    path = tmp_path / "notice.html"
    path.write_text(
        "<html><head><title>Notice</title><style>h1{color:red}</style></head><body>"
        "<h1>Maintenance de la pompe</h1><p>Vidanger toutes les 2000 heures.</p>"
        "<table><tr><th>Vis</th><th>Couple</th></tr><tr><td>M8</td><td>25 Nm</td></tr></table>"
        "<script>track()</script></body></html>",
        encoding="utf-8",
    )
    parsed = parse_document(path)
    text = parsed.pages[0].text
    assert "Maintenance de la pompe" in text
    assert "2000 heures" in text
    assert "| M8" in text and "25 Nm" in text
    assert "track()" not in text and "color:red" not in text
    assert parsed.pages[0].has_tables is True
    assert parse_document(path.rename(tmp_path / "notice.htm")).pages[0].text == text


# --- Folded panels ---


def test_a_reference_keeps_its_own_characters(tmp_path: Path) -> None:
    """Underscores, ``<`` and ``&`` are indexed as written, not Markdown-escaped."""
    path = tmp_path / "ref.html"
    path.write_text("<html><body><p>REF_123_B R&amp;D &lt;5 mm</p></body></html>", encoding="utf-8")
    text = parse_document(path).pages[0].text
    assert "REF_123_B R&D <5 mm" in text
    assert "\\_" not in text and "&amp;" not in text and "&lt;" not in text


def test_unfold_html_drops_the_hidden_attribute_in_every_form() -> None:
    from atlas_rag.ingestion.parser import unfold_html

    assert unfold_html('<div id="p" hidden>x</div>') == '<div id="p">x</div>'
    assert unfold_html("<div hidden class='c'>x</div>") == "<div class='c'>x</div>"
    assert unfold_html('<div\n   hidden="until-found">x</div>') == "<div>x</div>"
    assert unfold_html("<section hidden=''/>") == "<section/>"
    assert unfold_html("<p HIDDEN>x</p>") == "<p>x</p>"


def test_unfold_html_leaves_everything_else_alone() -> None:
    from atlas_rag.ingestion.parser import unfold_html

    for kept in (
        '<input type="hidden" name="token">',
        '<span aria-hidden="true"></span>',
        '<div class="hidden">x</div>',
        "<p>the hidden cost of hidden=defects</p>",
        '<div data-hidden="1">x</div>',
    ):
        assert unfold_html(kept) == kept


def test_html_folded_answer_is_parsed(tmp_path: Path) -> None:
    page = tmp_path / "faq.html"
    page.write_text(
        "<html><body><h1>FAQ</h1>"
        '<button aria-expanded="false">Quelle périodicité de recyclage ?</button>'
        '<div class="panneau" hidden><p>Le recyclage est recommandé tous les trois ans.</p></div>'
        "</body></html>",
        encoding="utf-8",
    )
    parsed = parse_document(page)
    text = parsed.markdown
    assert "Quelle périodicité de recyclage" in text
    assert "tous les trois ans" in text
    assert parsed.source_path == page
