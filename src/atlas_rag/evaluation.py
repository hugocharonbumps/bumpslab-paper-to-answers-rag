"""Score retrieval on a file of questions whose answers are known.

A question names the document and the page that hold its answer, and the
value an answer must contain. Scoring looks at where the search ranks them:

- ``document``: rank of the first extract from the expected document;
- ``page``: rank of the first extract from one of the expected pages;
- ``value``: rank by which every expected value has been found in the text of
  the extracts.

This measures retrieval, not the answer a model writes from it: a value found
at rank 3 is available to the host, nothing more is claimed.

The file is YAML or JSON, a list of::

    - id: q1
      question: "What is the rated current of the K3 contactor?"
      document: wiring-cabinet-a      # the slug, or the file name
      pages: [4]
      answer_values: ["32 A"]

``document``, ``pages`` and ``answer_values`` are each optional; a criterion
that is not given is not scored for that question.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atlas_rag.utils.text import normalize_text

if TYPE_CHECKING:
    from pathlib import Path


class QuestionFileError(ValueError):
    """The questions file cannot be used; the message says which entry and why."""


@dataclass(frozen=True)
class Question:
    """One question and what a correct retrieval must return."""

    id: str
    question: str
    document: str | None = None
    pages: tuple[int, ...] = ()
    answer_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuestionScore:
    """Ranks, from 1, at which each criterion was met; ``None`` when it was not.

    A criterion the question does not state is ``None`` too: see ``scored``.
    """

    question: Question
    document_rank: int | None
    page_rank: int | None
    value_rank: int | None


#: Dashes and minus signs that a document and a keyboard write differently.
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_SPACES = re.compile(r"\s+")


def fold(text: str) -> str:
    """Reduce ``text`` to what two writings of the same value have in common.

    Case, the kind of dash or minus sign, compatibility forms (a superscript
    two, a ligature, full-width digits) and the amount of white space are
    ignored, so a value written with a minus sign and a no-break space in a
    document matches the same value typed on a keyboard in a questions file.
    Used for comparison only, never shown.
    """
    folded = unicodedata.normalize("NFKC", normalize_text(text)).translate(_DASHES)
    return _SPACES.sub(" ", folded).strip().casefold()


def load_questions(path: Path) -> list[Question]:
    """Read a questions file (YAML, or JSON when the name ends in ``.json``).

    Raises:
        QuestionFileError: The file is not a list of questions, or an entry is
            missing its question, repeats an id, or has a field of the wrong
            type.
    """
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        entries = json.loads(raw)
    else:
        import yaml

        entries = yaml.safe_load(raw)
    if not isinstance(entries, list) or not entries:
        raise QuestionFileError(f"{path}: expected a non-empty list of questions")

    questions: list[Question] = []
    seen: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        question = _question(entry, index)
        if question.id in seen:
            raise QuestionFileError(f"question {index}: id '{question.id}' is used twice")
        seen.add(question.id)
        questions.append(question)
    return questions


def _question(entry: Any, index: int) -> Question:
    if not isinstance(entry, dict) or not str(entry.get("question") or "").strip():
        raise QuestionFileError(f"question {index}: 'question' is missing")
    pages = entry.get("pages") or []
    values = entry.get("answer_values") or []
    if not isinstance(pages, list) or not all(
        isinstance(page, int) and page >= 1 for page in pages
    ):
        raise QuestionFileError(f"question {index}: 'pages' must be a list of page numbers")
    if not isinstance(values, list) or not all(str(value).strip() for value in values):
        raise QuestionFileError(f"question {index}: 'answer_values' must be a list of values")
    document = str(entry.get("document") or "").strip()
    return Question(
        id=str(entry.get("id") or f"q{index}"),
        question=str(entry["question"]).strip(),
        document=document or None,
        pages=tuple(pages),
        answer_values=tuple(str(value) for value in values),
    )


def score_question(question: Question, hits: list[dict[str, Any]]) -> QuestionScore:
    """Rank at which ``hits`` meet each criterion of ``question``.

    Args:
        question: The question and its expected document, pages and values.
        hits: The extracts in rank order, each with ``document`` (slug),
            ``filename``, ``page`` and ``text``, as ``atlas search --json``
            returns them.
    """
    expected = fold(question.document) if question.document else None

    def from_document(hit: dict[str, Any]) -> bool:
        return expected is None or expected in (
            fold(str(hit.get("document") or "")),
            fold(str(hit.get("filename") or "")),
        )

    document_rank = page_rank = value_rank = None
    wanted = [fold(value) for value in question.answer_values]
    read = ""
    for rank, hit in enumerate(hits, start=1):
        if expected is not None and document_rank is None and from_document(hit):
            document_rank = rank
        if (
            question.pages
            and page_rank is None
            and from_document(hit)
            and hit.get("page") in question.pages
        ):
            page_rank = rank
        read += " " + fold(str(hit.get("text") or ""))
        if wanted and value_rank is None and all(value in read for value in wanted):
            value_rank = rank
    return QuestionScore(question, document_rank, page_rank, value_rank)


def summarize(scores: list[QuestionScore], top: int) -> dict[str, Any]:
    """Count the questions that meet each criterion, at rank 1 and within ``top``.

    Each count comes with ``of``, the number of questions that state the
    criterion: a file with no ``pages`` reports ``0 of 0``, not a failure.
    """

    def count(rank_of: str, stated: str, limit: int) -> dict[str, int]:
        asked = [score for score in scores if getattr(score.question, stated)]
        found = [score for score in asked if (getattr(score, rank_of) or limit + 1) <= limit]
        return {"found": len(found), "of": len(asked)}

    return {
        "questions": len(scores),
        "top": top,
        "document_at_1": count("document_rank", "document", 1),
        "page_at_1": count("page_rank", "pages", 1),
        "page_in_top": count("page_rank", "pages", top),
        "value_in_top": count("value_rank", "answer_values", top),
        "missed": [
            {
                "id": score.question.id,
                "question": score.question.question,
                "missing": [
                    name
                    for name, stated, rank in (
                        ("document", score.question.document, score.document_rank),
                        ("page", score.question.pages, score.page_rank),
                        ("value", score.question.answer_values, score.value_rank),
                    )
                    if stated and rank is None
                ],
            }
            for score in scores
            if (score.question.document and score.document_rank is None)
            or (score.question.pages and score.page_rank is None)
            or (score.question.answer_values and score.value_rank is None)
        ],
    }
