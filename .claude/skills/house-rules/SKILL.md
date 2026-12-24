---
name: house-rules
description: Writes rules.md, the rules of the user's corpus that Atlas states to every AI client (vocabulary, units, answer format, what must never be asserted). Interviews the user, drafts the file, and checks the MCP server serves it. Use when the user says "our rules", "house rules", "customise the answers", "the assistant should always…" or "it uses the wrong unit / term".
---

# House rules

`rules.md` is read by the MCP server at start and stated to every client after
the citation rule, then repeated in every prompt. It is the one place where a
company's conventions reach the model. It is read in every conversation, so
each line must earn its place: 4,000 characters at most, and shorter is
better.

## 0. If rules.md exists

Read it, summarise it in a few lines, and ask what to add, change or remove.
Do not rewrite what the user did not ask to change.

## 1. Interview, one question at a time

Skip a question whose answer is "nothing special". Keep the user's words.

1. **Vocabulary.** Words that mean something particular here: product
   families, machine nicknames, abbreviations, what "the line" or "the plant"
   refers to.
2. **Identifiers.** How part numbers, drawing numbers and order numbers are
   written, and whether a reader may reformat them (usually not).
3. **Units and currency.** Which units answers use; what to do when a document
   uses another one.
4. **When documents disagree.** Which source wins: the most recent, the
   manufacturer's, the internal procedure?
5. **Answer format.** Value first or context first; length; language when the
   question and the document differ.
6. **Never.** What an answer must not do: recommend a setting outside stated
   limits, quote a price without its date, give a safety instruction without
   its source.

If the corpus is ingested, run two or three searches on their documents and
show how a term or a unit actually appears: rules written against real
extracts are better than rules written from memory.

## 2. Draft

Start from `rules.example.md`. Write short imperative lines under a few
headings. Leave out:

- anything the citation rule already says (cite sources, do not invent
  values): it is always stated, and repeating it costs every conversation;
- general advice ("be precise", "be helpful");
- anything that would relax the citation rule. A rule such as "estimate when
  the value is missing" is refused by design: say so and propose "say the
  value is not in the documents, and name the document where one would expect
  it".

Show the draft and ask for corrections before writing the file.

## 3. Write and check

Write `rules.md` at the root (it is git-ignored: it describes one company).
Then check what the server will state:

```bash
uv run python -c "from atlas_rag.mcp.house_rules import load_house_rules; r = load_house_rules('rules.md'); print(len(r), 'characters'); print(r)"
```

If the length is close to 4,000, cut: text beyond the limit is dropped at the
last full line. Tell the user the rules take effect when the MCP server
restarts, which in most clients means reconnecting it.

## 4. Try it

Ask one question that a rule should change (a unit, a term) through the
connected client, or read the instructions with the user. If the rule did not
take, tighten its wording rather than adding a second rule.
