"""Scoring retrieval on questions of known answer."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from atlas_rag import __main__ as cli
from atlas_rag.evaluation import (
    Question,
    QuestionFileError,
    fold,
    load_questions,
    score_question,
    summarize,
)

if TYPE_CHECKING:
    from pathlib import Path


def _hit(document: str, page: int, text: str) -> dict[str, Any]:
    return {"document": document, "filename": f"{document}.pdf", "page": page, "text": text}


HITS = [
    _hit("pump", 2, "Rated flow 12 l/min"),
    _hit("valve", 4, "Operating range \u221240 \u00b0C to +80 \u00b0C"),
    _hit("valve", 5, "Mass 2 kg"),
]


def test_fold_ignores_how_a_value_is_typed() -> None:
    assert fold("\u221240\u00a0\u00b0C") == fold("-40 \u00b0c")
    assert fold("10\u201320 kV") == fold("10-20  KV")
    assert fold("12 mm\u00b2") == fold("12 MM2")
    assert fold("12 mm") != fold("21 mm")


def test_ranks_are_those_of_the_first_match() -> None:
    question = Question("q", "?", document="valve", pages=(5,), answer_values=("2 kg",))
    score = score_question(question, HITS)
    assert (score.document_rank, score.page_rank, score.value_rank) == (2, 3, 3)


def test_a_document_is_named_by_its_slug_or_its_file_name() -> None:
    by_file = Question("q", "?", document="Valve.PDF")
    assert score_question(by_file, HITS).document_rank == 2


def test_the_right_page_number_in_another_document_does_not_count() -> None:
    question = Question("q", "?", document="valve", pages=(2,))
    assert score_question(question, HITS).page_rank is None


def test_every_value_must_be_found_and_a_minus_sign_matches_a_hyphen() -> None:
    both = Question("q", "?", answer_values=("-40 \u00b0C", "2 kg"))
    assert score_question(both, HITS).value_rank == 3
    assert score_question(both, HITS[:2]).value_rank is None


def test_what_a_question_does_not_state_is_not_scored() -> None:
    bare = score_question(Question("q", "?"), HITS)
    assert (bare.document_rank, bare.page_rank, bare.value_rank) == (None, None, None)
    summary = summarize([bare], top=7)
    assert summary["page_in_top"] == {"found": 0, "of": 0}
    assert summary["missed"] == []


def test_the_summary_counts_and_names_the_misses() -> None:
    found = score_question(Question("a", "?", document="pump", pages=(2,)), HITS)
    late = score_question(Question("b", "?", document="valve", pages=(5,)), HITS)
    lost = score_question(Question("c", "where?", document="motor", answer_values=("9 kW",)), HITS)
    summary = summarize([found, late, lost], top=2)
    assert summary["document_at_1"] == {"found": 1, "of": 3}
    assert summary["page_at_1"] == {"found": 1, "of": 2}
    assert summary["page_in_top"] == {"found": 1, "of": 2}
    assert summary["value_in_top"] == {"found": 0, "of": 1}
    assert summary["missed"] == [
        {"id": "c", "question": "where?", "missing": ["document", "value"]}
    ]


def test_questions_are_read_from_yaml_and_json(tmp_path: Path) -> None:
    entries = [
        {"id": "q1", "question": "Flow?", "document": "pump", "pages": [2], "answer_values": [12]},
        {"question": "Mass?"},
    ]
    as_yaml = tmp_path / "questions.yaml"
    as_yaml.write_text(
        "- id: q1\n  question: Flow?\n  document: pump\n  pages: [2]\n  answer_values: [12]\n"
        "- question: Mass?\n",
        encoding="utf-8",
    )
    as_json = tmp_path / "questions.json"
    as_json.write_text(json.dumps(entries), encoding="utf-8")
    expected = [
        Question("q1", "Flow?", document="pump", pages=(2,), answer_values=("12",)),
        Question("q2", "Mass?"),
    ]
    assert load_questions(as_yaml) == expected
    assert load_questions(as_json) == expected


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[]", "non-empty list"),
        ("- id: a\n", "question 1: 'question' is missing"),
        ("- question: a\n  pages: [0]\n", "'pages' must be"),
        ("- question: a\n  answer_values: ['']\n", "'answer_values' must be"),
        ("- {id: a, question: x}\n- {id: a, question: y}\n", "id 'a' is used twice"),
    ],
)
def test_a_wrong_questions_file_says_what_is_wrong(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "questions.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(QuestionFileError, match=message):
        load_questions(path)


async def test_the_command_reports_an_unreadable_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Called below ``main`` on purpose: ``main`` configures logging on the
    # captured stderr, which is closed when this test ends.
    assert await cli._evaluate(tmp_path / "absent.yaml", None, 7, False) == 2
    assert "cannot read the questions" in capsys.readouterr().err
