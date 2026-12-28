# Atlas — rules for an AI coding agent

Read this before changing the code. [CONTRIBUTING.md](CONTRIBUTING.md) states
the same conventions for people; [docs/architecture.md](docs/architecture.md)
says where things are.

## What this is

A retrieval core for industrial documents, served over MCP and HTTP. It
returns extracts under `[file, page N]` citations; the host model writes the
answer. It is not a chat application and does not generate answers.

## Checks

A change is finished when all four pass. Run them; do not report a result you
did not see.

```bash
uv sync --all-extras --all-groups
uv run ruff format --check .
uv run ruff check .
uv run mypy src/
uv run python -m pytest tests -q
```

One test is skipped without LibreOffice. Count the skips before saying the
suite is green: more than one means something was not tested.

## Rules that are not negotiable

1. **Tenant isolation.** Extracts, files and catalogue rows are read and
   written through `TenantScopedStore`, `TenantScopedCorpusStorage` and
   `DocumentCatalogStore` only. No tool or route takes a tenant as an
   argument: the tenant comes from the transport.
2. **No value without a source.** Whatever an interface returns as content
   carries its `[file, page N]` citation. A reading that may be wrong (a
   model's interpretation of a wiring diagram) is not served as content: it
   only helps to find the page, whose image is served and read by the host.
3. **Nothing computed from a search.** A search returns a handful of extracts.
   A sum, a count or a ranking is computed by the host over the whole document,
   read with `fetch_document`.
4. **No model call in tests.** Embedders, rerankers and vision models are
   replaced by fakes. No test needs a key or a network.
5. **No customer data.** No real document, name or configuration of a company
   in the repository, the tests or the fixtures.
6. **Paid calls are announced.** Before running anything that calls a hosted
   model, say what it will call and roughly what it costs, and wait.

## How to work

- **English** everywhere: code, comments, tests, commits.
- **Comments say what the code does** and the constraint behind a choice. The
  story of a change goes in the commit message, not in the code.
- **Google-style docstrings** on public functions and classes.
- **A new setting** goes in `Settings` and in `docs/configuration.md`; a test
  compares the two.
- **A new guard is proven by breaking it.** After writing a test for a rule,
  break the rule in the code and check that the test fails. Restore the file
  from a copy, not with `git checkout`, which also discards unrelated edits.
- **Measure before tuning.** A change meant to improve retrieval comes with
  counts from `atlas evaluate` or `bench/`, before and after, on the same
  questions.
- **Small, pure functions.** Keep I/O at the edges. Do not add a dependency or
  an option nobody asked for.
- **Conventional Commits** (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`,
  `chore:`), paths staged explicitly, never `git add -A`.

## Skills

`.claude/skills/` holds four skills for the people who use Atlas, not for its
development: `/setup`, `/new-corpus`, `/house-rules`, `/evaluate`. When you
change a command, a setting or a tool they mention, update them in the same
change.
