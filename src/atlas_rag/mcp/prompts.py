"""The prompts of the MCP server: ways of working a host can offer its user.

A prompt is a message the user picks in their client (a slash command in most
of them). It tells the host model which tools to call, in which order, and
what the answer must look like. The tools stay usable without any prompt; a
prompt saves the user from spelling the method out each time.
"""

from __future__ import annotations

from dataclasses import dataclass

import mcp_types as types


@dataclass(frozen=True)
class PromptSpec:
    """One prompt: its declaration and the text it expands to.

    ``template`` is a :meth:`str.format` string whose fields are the names of
    ``arguments``. An optional argument left out is replaced by ``""``.
    """

    name: str
    title: str
    description: str
    arguments: tuple[types.PromptArgument, ...]
    template: str


def _argument(name: str, description: str, *, required: bool = True) -> types.PromptArgument:
    return types.PromptArgument(name=name, description=description, required=required)


_CLOSING = (
    "Answer in the language of the question. Quote the [file, page N] citation of every "
    "fact, exactly as the tools returned it. Before you answer, pass your draft to "
    "verify_answer and correct what it flags. If the documents do not hold the "
    "information, say so instead of estimating it."
)

PROMPTS: tuple[PromptSpec, ...] = (
    PromptSpec(
        name="answer_with_citations",
        title="Answer from the documents",
        description="Answer a question from the corpus, every fact under its citation.",
        arguments=(_argument("question", "The question to answer."),),
        template=(
            "Answer this question from the documents of the corpus: {question}\n\n"
            "1. Call search_corpus with the question. If the coverage is low or the "
            "extracts miss the point, search again with other words (a part number, a "
            "synonym, the term in another language of the corpus).\n"
            "2. When an extract points to a drawing, a diagram or a scanned page, call "
            "fetch_page_image and read the page yourself.\n"
            "3. When an extract is cut short, call fetch_document on its page.\n\n"
            f"{_CLOSING}"
        ),
    ),
    PromptSpec(
        name="summarize_document",
        title="Summarise a document",
        description="Summarise one document, section by section, with citations.",
        arguments=(
            _argument("doc_slug", "The document identifier, from list_documents."),
            _argument("focus", "What the summary should dwell on.", required=False),
        ),
        template=(
            "Summarise the document '{doc_slug}'. {focus}\n\n"
            "1. Call fetch_document. If the result says there is more, call it again "
            "with the offset it gives until you have read the whole document.\n"
            "2. Follow the order of the document: one short paragraph per section, with "
            "the values that matter (ratings, dimensions, limits, dates) and their "
            "citations.\n"
            "3. End with what the document does not say and a reader would expect.\n\n"
            f"{_CLOSING}"
        ),
    ),
    PromptSpec(
        name="compare_documents",
        title="Compare two documents",
        description="Compare two documents on a topic, in a table, with citations.",
        arguments=(
            _argument("doc_a", "Identifier of the first document."),
            _argument("doc_b", "Identifier of the second document."),
            _argument("topic", "What to compare (for example: operating temperature)."),
        ),
        template=(
            "Compare the documents '{doc_a}' and '{doc_b}' on: {topic}\n\n"
            "1. Call search_corpus twice with the topic, once with doc_slug='{doc_a}' "
            "and once with doc_slug='{doc_b}'.\n"
            "2. Build a table: one row per characteristic, one column per document, "
            "each cell with its value and its citation. Write 'not stated' where a "
            "document is silent; never fill a cell from the other document.\n"
            "3. Under the table, list the differences that matter and the units that "
            "differ between the two.\n\n"
            f"{_CLOSING}"
        ),
    ),
    PromptSpec(
        name="compute_over_spreadsheet",
        title="Compute over a spreadsheet",
        description="Compute a total, a count or a ranking over a whole spreadsheet.",
        arguments=(
            _argument("doc_slug", "Identifier of the spreadsheet, from list_documents."),
            _argument("question", "What to compute (for example: total of column Amount)."),
        ),
        template=(
            "Compute over the spreadsheet '{doc_slug}': {question}\n\n"
            "A search returns a handful of rows, and a total computed from a handful of "
            "rows is wrong. Read every row first.\n"
            "1. Call fetch_document. Note the total number of extracts it states.\n"
            "2. Call it again with the offset it gives, until no offset is given.\n"
            "3. Compute with a code tool if you have one, otherwise step by step. "
            "Empty cells and rows you could not parse are listed, never guessed.\n"
            "4. State the result, the sheet and the columns used, how many rows you "
            "read out of how many, and the citation of the sheet. If you could not "
            "read every row, say so and give no total.\n\n"
            "A formula cell holds the value the workbook last computed; it is empty "
            "when the workbook was never opened in a spreadsheet application.\n\n"
            f"{_CLOSING}"
        ),
    ),
)

_BY_NAME = {spec.name: spec for spec in PROMPTS}


def prompt_definitions() -> list[types.Prompt]:
    """The prompts the server declares."""
    return [
        types.Prompt(
            name=spec.name,
            title=spec.title,
            description=spec.description,
            arguments=list(spec.arguments),
        )
        for spec in PROMPTS
    ]


def render_prompt(name: str, arguments: dict[str, str] | None, *, house_rules: str = "") -> str:
    """Expand a prompt into the message sent to the host model.

    Args:
        name: A name from :data:`PROMPTS`.
        arguments: The values the user gave.
        house_rules: The operator's rules, appended so they hold for this task
            even if the host has dropped the server instructions.

    Raises:
        KeyError: ``name`` is not a prompt of this server.
        ValueError: A required argument is missing or empty.
    """
    spec = _BY_NAME[name]
    given = {key: str(value).strip() for key, value in (arguments or {}).items()}
    missing = [
        argument.name
        for argument in spec.arguments
        if argument.required and not given.get(argument.name)
    ]
    if missing:
        raise ValueError(f"Missing argument(s) for '{name}': {', '.join(missing)}.")
    values = {argument.name: given.get(argument.name, "") for argument in spec.arguments}
    text = spec.template.format(**values)
    if house_rules:
        text += f"\n\nHouse rules of this corpus:\n{house_rules}"
    return text
