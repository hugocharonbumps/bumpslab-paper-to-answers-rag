---
name: setup
description: Installs Atlas on this machine and proves it works. Checks Python and uv, has the user choose hosted or local models, writes .env, then ingests and searches one document. Use at the very start, when .env is missing, or when the user says "install", "set up", "get started" or "it does not run".
---

# Setup

The goal: in ten minutes the user has searched one of their own documents and
seen a `[file, page N]` citation come back. Ask one question at a time and act
on each answer before asking the next.

## 0. If it is already set up

If `.env` exists and `uv run atlas search "test"` runs without error, do not
start again. Say what is configured (providers, tenant, whether a corpus
exists) and ask what the user wants to change.

## 1. Check the machine

Run `python3 --version` (3.11 or later) and `uv --version`. If uv is missing,
give the install command from <https://docs.astral.sh/uv/> and wait; do not
install system software without the user's go-ahead.

## 2. Choose the models

Ask which the user wants, and say what each costs:

| Choice | What it needs | What it costs |
|---|---|---|
| Hosted (default) | A Cohere key; an Anthropic key for vision | Paid per use. Embedding a page costs a fraction of a cent. Vision costs a few cents per page described. |
| Local | About 5 GB of disk, no key | Free, and no data leaves the machine. Slow without a GPU: a search can take tens of seconds. No vision. |
| Your own server | An OpenAI-compatible endpoint (Ollama, vLLM…) | Whatever that server costs. |

Do not guess prices beyond these orders of magnitude: send the user to the
provider's price page for exact figures.

## 3. Write `.env`

Copy `env.example` to `.env` and set only what the choice requires
(`docs/configuration.md` lists every setting):

- Hosted: `COHERE_API_KEY`, and `ANTHROPIC_API_KEY` or `INGESTION_VISION_ENABLED=false`.
- Local: `EMBEDDING_PROVIDER=local`, `RERANK_PROVIDER=local`, `INGESTION_VISION_ENABLED=false`.
- Own server: `EMBEDDING_PROVIDER=openai_compatible`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`.

**Never ask the user to paste a key into the chat.** Tell them which line of
`.env` to fill in their editor, and wait until they say it is done. Never print
`.env`.

## 4. Install

`uv sync` for hosted models, `uv sync --extra local` for local ones. The first
run downloads the parsing dependencies and takes several minutes: say so
before starting.

## 5. Prove it

Ask for **one** document of theirs (a short PDF is best) and run:

```bash
uv run atlas ingest <path>
uv run atlas search "<a question the document answers>"
```

With hosted models this is the first paid call: say so, and that one document
costs well under a cent without vision. Show the citation that came back. If
the ingestion printed warnings, read them out; do not hide them.

## 6. Hand over

Say what exists now (`.env`, `./atlas_data`, `./qdrant_data`) and offer the
next step: `/new-corpus` to ingest the real documents, or the MCP command from
the README to connect an AI client. Remind them that with local files one
process opens the vector store at a time.
