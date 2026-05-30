---
name: feedback-triage
description: Turn a CSV/JSONL of reviews, support tickets or survey responses into a structured triage report - aspect sentiment, clustered topics, a volume-x-pain issue ranking, representative quotes and version trends. Crunch the data locally and read back only a compact digest. Use when the user has an App Store / Play Store / support / survey export and wants to know the top complaints, whether a release improved things, or wants a release-notes / triage summary written from real feedback.
---

# feedback-triage

## What this skill does

`feedback-triage` is a local-first CLI that converts raw feedback into a
structured report. The point of using it as a skill is **token economy and
privacy**: the crunching (sentiment, clustering, ranking) happens on the
user's machine, and only a small digest comes back into the conversation. Do
not paste raw exports into the prompt - run the tool and read the digest.

## When to use

- The user has a file of reviews / tickets / survey responses (CSV or JSONL).
- They ask: "what are people complaining about?", "did version X improve
  things?", "summarize this feedback", "write release notes from these
  reviews", or "triage these tickets".

## Workflow

1. **Locate the input.** Ask for the path to the CSV/JSONL if not given. It
   needs a free-text column; `rating`, `date`, `version` are optional bonuses.

2. **Crunch locally and read back only the digest:**

   ```bash
   python -m feedback_triage.cli digest path/to/export.csv
   ```

   This prints a few-hundred-token markdown digest: overall sentiment, the
   ranked issue list (`volume x negativity`), per-aspect sentiment, version
   trends, and a couple of representative quotes per issue. That digest is what
   you reason over - it already contains the signal without the raw data.

3. **For a full breakdown** (e.g. the user wants every topic cluster, or wants
   the structured data for a chart), use the report subcommand:

   ```bash
   python -m feedback_triage.cli report path/to/export.csv          # readable
   python -m feedback_triage.cli report path/to/export.csv --json   # structured
   ```

4. **Write the deliverable** the user asked for from the digest: a prioritized
   bug list, release-notes draft, a support reply template for the top issue,
   or a "what changed between versions" note. Quote the representative lines
   the tool surfaced rather than inventing examples.

## No data to test with?

Generate the bundled sample first, then run any command against it:

```bash
python -m feedback_triage.cli sample --kind csv -o reviews.csv
python -m feedback_triage.cli digest reviews.csv
```

## Options worth knowing

- `--text-field NAME` - if the text column is not auto-detected.
- `--format csv|jsonl` - if the extension is unusual.
- `--no-rating` - judge sentiment from text only, ignoring stars.
- `--backend transformer` - use a fine-tuned model instead of the built-in
  lexicon (requires `pip install -e ".[transformers]"`; falls back to the
  lexicon if unavailable).

## What stays local

Everything except the digest and the handful of quotes it contains. The full
text of every other review never enters the conversation.
