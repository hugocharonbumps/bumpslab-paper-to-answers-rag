---
name: evaluate
description: Measures how well Atlas finds answers in the user's own documents. Helps write questions of known answer in questions.yaml, runs atlas evaluate, and explains each miss with its likely cause. Use when the user says "is it any good", "measure", "evaluate", "benchmark", "it gives wrong answers" or before and after changing a model or a setting.
---

# Evaluate

A corpus that ingests cleanly is not a corpus that answers well. This skill
gives the user a number on their own documents, and a list of what was missed.
It measures retrieval: whether the right page and the expected value are among
the extracts returned. It does not grade the sentence a model writes from
them, and you must not present it as if it did.

## 1. Write the questions

`questions.example.yaml` shows the format. Aim for ten to thirty questions.

- Ask the user for **real questions**: what colleagues ask, what they searched
  for last week. Do not invent questions from the documents yourself: a
  question written while looking at the answer reuses its words and flatters
  the score. If the user has none, propose candidates and let them rewrite
  each in their own words.
- For each, find where the answer is: `uv run atlas search "<question>" --json`
  helps, but confirm the page with the user or in the document. Write the
  expected `document`, `pages` and `answer_values` exactly as the document
  writes them.
- Mix the kinds: a value in prose, a value in a table, a spreadsheet cell, a
  question in another language than the document, a value that is only on a
  drawing.
- Include two or three questions whose answer is **not** in the corpus, with
  no `document`: they are not scored, but read their results to see what the
  search returns when it should return nothing.

Save the file as `questions.yaml` (git-ignored).

## 2. Run

```bash
uv run atlas evaluate questions.yaml --top 7
```

With hosted models each question is one embedding call and one rerank call: a
fraction of a cent each. Say so before running more than a hundred.

## 3. Read the result with the user

Report the four counts as counts ("17 of 20"), not as a percentage of a small
sample. Then take the misses one by one, using
`uv run atlas search "<question>" --json`:

| What is missing | Usual cause | What to check |
|---|---|---|
| document | The words of the question are not in the document (synonym, other language) | Search with the document's own term; if that works, it is a vocabulary gap, a candidate for `rules.md` |
| page | The right document, but the answer sits in a table continued over pages, or on a drawing | Whether vision described that page; `fetch_page_image` shows what the host can read |
| value | The page is found but the value is written differently, or is only in the image | Compare `answer_values` with the extract text character by character before blaming the search |

Before calling something a search failure, rule out a wrong expectation: a
page number off by one, a value copied with a different separator. Say which
misses are real and which were errors in the questions file, and fix the file.

## 4. Decide

Do not tune a setting on this file and then report the score on the same
file as proof. If the user changes something (a model, a chunking setting,
vision), keep `questions.yaml` unchanged, run again, and report both counts
side by side with the questions that flipped in each direction.

Keep the file: it is the user's regression test for every later change.
