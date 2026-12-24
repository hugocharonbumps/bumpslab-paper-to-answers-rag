"""The skills and example files shipped for users name only what exists.

A skill is a text an agent follows to the letter: a command that was renamed
or a setting that was removed sends the user's agent down a dead end.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from atlas_rag.config import Settings
from atlas_rag.evaluation import load_questions
from atlas_rag.ingestion.pipeline import INGESTIBLE_SUFFIXES
from atlas_rag.mcp.house_rules import MAX_HOUSE_RULES_CHARS, load_house_rules

ROOT = Path(__file__).resolve().parents[2]
SKILLS = sorted((ROOT / ".claude" / "skills").glob("*/SKILL.md"))
COMMANDS = {"ingest", "sync", "search", "evaluate", "serve"}
#: Variables read outside ``Settings`` (see docs/configuration.md).
OTHER_VARIABLES = {"ATLAS_API_KEY", "ATLAS_TENANT_ID"}


def test_the_four_skills_are_there() -> None:
    assert [path.parent.name for path in SKILLS] == [
        "evaluate",
        "house-rules",
        "new-corpus",
        "setup",
    ]


@pytest.mark.parametrize("path", SKILLS, ids=lambda path: path.parent.name)
def test_a_skill_is_named_after_its_folder_and_says_when_to_use_it(path: Path) -> None:
    header = path.read_text(encoding="utf-8").split("---")[1]
    assert f"name: {path.parent.name}\n" in header
    description = re.search(r"^description: (.+)$", header, re.MULTILINE)
    assert description is not None
    assert "Use " in description.group(1)


@pytest.mark.parametrize("path", SKILLS, ids=lambda path: path.parent.name)
def test_a_skill_names_only_commands_settings_and_files_that_exist(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert set(re.findall(r"uv run atlas (\w+)", text)) <= COMMANDS
    known = {name.upper() for name in Settings.model_fields} | OTHER_VARIABLES
    assert set(re.findall(r"`([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)(?:=[^`]*)?`", text)) <= known
    for name in re.findall(r"`([\w./-]+\.(?:md|yaml|example))`", text):
        if name not in {".env", "rules.md", "questions.yaml", "corpus-notes.md"}:
            assert (ROOT / name).is_file(), name


def test_the_new_corpus_skill_lists_the_formats_the_pipeline_reads() -> None:
    text = (ROOT / ".claude/skills/new-corpus/SKILL.md").read_text(encoding="utf-8").lower()
    spelled = {".htm": "html", ".jpg": "jpeg", ".jpeg": "jpeg", ".md": "markdown", ".txt": "text"}
    for suffix in INGESTIBLE_SUFFIXES:
        assert spelled.get(suffix, suffix.lstrip(".")) in text, suffix


def test_the_example_files_load() -> None:
    assert len(load_questions(ROOT / "questions.example.yaml")) == 3
    rules = load_house_rules(str(ROOT / "rules.example.md"))
    assert rules.startswith("## Vocabulary")
    assert len(rules) < MAX_HOUSE_RULES_CHARS
