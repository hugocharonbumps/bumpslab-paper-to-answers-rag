"""Prompts: every one renders, and none references an undeclared argument."""

from __future__ import annotations

import re
import string

import pytest

from atlas_rag.mcp import tools, verify
from atlas_rag.mcp.house_rules import MAX_HOUSE_RULES_CHARS, load_house_rules
from atlas_rag.mcp.prompts import PROMPTS, prompt_definitions, render_prompt
from atlas_rag.mcp.server import tool_definitions


@pytest.mark.parametrize("spec", PROMPTS, ids=lambda spec: spec.name)
def test_a_template_uses_exactly_its_declared_arguments(spec: object) -> None:
    fields = {name for _, name, _, _ in string.Formatter().parse(spec.template) if name}  # type: ignore[attr-defined]
    assert fields == {argument.name for argument in spec.arguments}  # type: ignore[attr-defined]


def test_prompts_only_name_tools_the_server_has() -> None:
    names = {tool.name for tool in tool_definitions()}
    known = {
        tools.TOOL_SEARCH_CORPUS,
        tools.TOOL_FETCH_DOCUMENT,
        tools.TOOL_FETCH_PAGE_IMAGE,
        tools.TOOL_LIST_DOCUMENTS,
        tools.TOOL_CORPUS_OVERVIEW,
        verify.TOOL_VERIFY_ANSWER,
    }
    assert names == known
    for spec in PROMPTS:
        mentioned = set(re.findall(r"\b[a-z]+_[a-z_]+\b", spec.template))
        arguments = {argument.name for argument in spec.arguments} | {"doc_slug"}
        assert mentioned - arguments <= names, spec.name


def test_every_prompt_is_declared_with_a_description() -> None:
    declared = prompt_definitions()
    assert len(declared) == len(PROMPTS)
    assert all(prompt.description and prompt.title for prompt in declared)


def test_a_missing_required_argument_is_named() -> None:
    with pytest.raises(ValueError, match="doc_b, topic"):
        render_prompt("compare_documents", {"doc_a": "a", "doc_b": " "})


def test_an_optional_argument_can_be_left_out() -> None:
    text = render_prompt("summarize_document", {"doc_slug": "pump-manual"})
    assert "'pump-manual'" in text


def test_an_unknown_prompt_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        render_prompt("nope", {})


def test_house_rules_drop_comments_and_stop_at_a_full_line(tmp_path: object) -> None:
    path = tmp_path / "rules.md"  # type: ignore[operator]
    lines = [f"- rule number {index} " + "x" * 80 for index in range(100)]
    path.write_text("<!-- note\nto self -->\n" + "\n".join(lines), encoding="utf-8")
    rules = load_house_rules(str(path))
    assert "note" not in rules
    assert len(rules) <= MAX_HOUSE_RULES_CHARS
    assert rules.splitlines()[-1] in lines


def test_no_file_means_no_rules(tmp_path: object) -> None:
    assert load_house_rules("") == ""
    assert load_house_rules(str(tmp_path / "absent.md")) == ""  # type: ignore[operator]
