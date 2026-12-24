# Contributing

## Setup

Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras --all-groups
```

## Checks

A change is ready when these four pass:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src/
uv run python -m pytest tests -q
```

The tests need no service and no API key: the vector store runs in-process,
the catalogue is SQLite, and models are replaced by fakes. One test is skipped
when LibreOffice is not installed.

## Conventions

- **English**, in code, comments, tests and commit messages.
- **Comments say what the code does** and the constraint behind a choice that
  is not obvious. The history of a change belongs in the commit message.
- **Google-style docstrings** on public functions and classes.
  A method that implements a protocol (`Embedder`, `CorpusStorage`…) is
  documented once, on the protocol.
- **A new setting goes in `docs/configuration.md`**; a test compares the page
  with `Settings`.
- **No model call in tests.** A test that needs an embedder, a reranker or a
  vision model uses a fake.
- **Measure before tuning.** A change meant to improve retrieval comes with a
  number from `bench/`, on a set of documents anyone can download.
- **Tenant isolation is not optional.** Anything that reads or writes extracts,
  files or catalogue rows goes through the tenant-scoped stores.
- [Conventional Commits](https://www.conventionalcommits.org/) for commit
  messages (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).

## Working with an agent

[CLAUDE.md](CLAUDE.md) gives an AI coding agent the same rules in the form it
reads at the start of a session. Keep the two files in agreement.

## Where things are

See [docs/architecture.md](docs/architecture.md).
