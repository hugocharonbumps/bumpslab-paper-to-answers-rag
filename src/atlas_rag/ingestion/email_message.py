"""Read an e-mail (``.eml``) as a document.

An e-mail is indexed as one page: its headers a reader needs to judge it (who,
to whom, when, about what), the names of its attachments, then its body.

Attachments are named, not read: reading one means ingesting it as a document
of its own, which is not a parser's job. An attached file is found only if it
was also deposited.

Outlook ``.msg`` files are not read; Outlook exports ``.eml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from email.message import EmailMessage
    from pathlib import Path


class EmailError(ValueError):
    """The file is not a readable e-mail."""


@dataclass
class Email:
    """The parts of an e-mail that are indexed."""

    subject: str
    sender: str
    to: str
    cc: str
    date: str
    body: str
    attachments: list[str] = field(default_factory=list)


#: Tags whose content is never text a reader sees.
_HIDDEN = {"script", "style", "head", "title"}
#: Tags that end a line. Without them "Bonjour,</p><p>Le plan" reads
#: "Bonjour,Le plan" and two table cells merge into one number.
_BREAKING = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "blockquote", "hr"}


class _Text(HTMLParser):
    """Collects the visible text of an HTML body, with line breaks at blocks."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        if tag == "body":
            # Nothing above the body hides it: a head that was never closed
            # would otherwise swallow the whole message.
            self._hidden = 0
        elif tag in _HIDDEN:
            self._hidden += 1
        elif tag in _BREAKING:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _HIDDEN:
            self._hidden = max(0, self._hidden - 1)
        elif tag in _BREAKING:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    """The text a reader sees in an HTML e-mail body, one block per line."""
    reader = _Text()
    reader.feed(html)
    reader.close()
    lines = (" ".join(line.split()) for line in "".join(reader.parts).splitlines())
    return "\n".join(line for line in lines if line.strip(" |"))


def _date(message: EmailMessage) -> str:
    raw = message.get("Date")
    if not raw:
        return ""
    try:
        return parsedate_to_datetime(str(raw)).strftime("%Y-%m-%d %H:%M %z").strip()
    except (TypeError, ValueError):
        # An unparseable date is still information: keep what was written.
        return str(raw).strip()


def read_eml(path: Path) -> Email:
    """Read ``path`` as an RFC 5322 message.

    Raises:
        EmailError: The file has no header an e-mail must have.
    """
    message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
    # The parser accepts anything: a JPEG renamed .eml yields an empty message.
    if not any(message.get(name) for name in ("From", "Subject", "Date", "To")):
        raise EmailError(f"{path.name} has none of the From, To, Subject, Date headers")

    # Plain text first, then HTML: some mailers send an empty text part beside
    # the HTML one that holds the message.
    body = ""
    for subtype in ("plain", "html"):
        part = message.get_body(preferencelist=(subtype,))
        if part is None:
            continue
        try:
            content = part.get_content()
        except (LookupError, UnicodeDecodeError):
            # Undeclared or wrong charset: Windows-1252 is what such mail is.
            raw = part.get_payload(decode=True)
            content = raw.decode("cp1252", errors="replace") if isinstance(raw, bytes) else ""
        body = html_to_text(content) if subtype == "html" else content
        if body.strip():
            break
    attachments = [name for a in message.iter_attachments() if (name := a.get_filename())]

    def header(name: str) -> str:
        """The header ``name`` on one line, empty when absent."""
        return " ".join(str(message.get(name) or "").split())

    return Email(
        subject=header("Subject"),
        sender=header("From"),
        to=header("To"),
        cc=header("Cc"),
        date=_date(message),
        body=body.strip(),
        attachments=attachments,
    )


def render_email(email: Email) -> str:
    """The text indexed for an e-mail: labelled headers, then the body."""
    lines = [
        f"{label}: {value}"
        for label, value in (
            ("Subject", email.subject),
            ("From", email.sender),
            ("To", email.to),
            ("Cc", email.cc),
            ("Date", email.date),
            ("Attachments", ", ".join(email.attachments)),
        )
        if value
    ]
    return "\n".join(lines) + ("\n\n" + email.body if email.body else "")
