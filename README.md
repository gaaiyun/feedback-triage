# feedback-triage

Turn a pile of reviews, support tickets or survey responses into a structured
triage report: aspect-based sentiment, auto-clustered topics, a `volume x pain`
issue ranking, representative quotes, and version-over-version trends.

The heavy lifting runs locally with **zero dependencies** (Python standard
library only). Nothing is uploaded. When you want a written summary, hand the
compact digest to Claude instead of the raw export, so you save tokens and keep
private feedback on your machine.

## Why

App Store / Play Store / support exports pile up faster than anyone can read
them. The recurring questions are always the same:

- What are people actually complaining about, ranked by how much it hurts?
- Did the last release make things better or worse?
- What does a representative complaint sound like, in the user's own words?

`feedback-triage` answers those three questions from a CSV or JSONL file in one
command, offline.

## 30-second start

No install needed beyond Python 3.10+:

```bash
# 1. write the bundled sample so you have something to run against
python -m feedback_triage.cli sample --kind csv -o reviews.csv

# 2. build the triage report
python -m feedback_triage.cli report reviews.csv
```

Or install the `feedback-triage` command:

```bash
pip install -e .
feedback-triage report reviews.csv
```

Point it at your own export instead. Any CSV or JSONL with a free-text column
works; `rating`, `date` and `version` columns are optional and unlock the
average-rating and version-trend sections when present. Common column names
(`review`, `body`, `stars`, `app_version`, ...) are auto-detected; override the
text column with `--text-field`.

## What the report looks like

Run against the bundled 40-review sample:

```
============================================================
FEEDBACK TRIAGE REPORT
============================================================
Reviews analyzed : 40
Sentiment split  : +42% / ~6% / -52%  (pos/neu/neg)
Negative share   : 52%
Average rating   : 2.92 (40 rated)
Topics / issues  : 8 topics, 5 issues

------------------------------------------------------------
TOP ISSUES (ranked by volume x negativity)
------------------------------------------------------------
1. subscription  [6 reviews, 100% negative, priority 0.15]
     - "Still way too expensive. The subscription model pushes everything behind a paywall."
     - "Premium subscription is still overpriced for what you get. Cancelled my trial."
2. ads  [4 reviews, 75% negative, priority 0.075]
     - "Too many ads now. Every tap triggers an intrusive popup ad. Unusable."
3. crashes  [3 reviews, 100% negative, priority 0.075]
     - "Crashes constantly on my phone. I lose my work every time it freezes."

------------------------------------------------------------
ASPECT BREAKDOWN
------------------------------------------------------------
performance      16 mentions  +50% / ~6% / -44%  (neg 44%)
pricing          10 mentions  +20% / ~0% / -80%  (neg 80%)
ads               5 mentions  +0% / ~20% / -80%  (neg 80%)

------------------------------------------------------------
VERSION TRENDS
------------------------------------------------------------
3.1.0        20 reviews  +35% / ~0% / -65%  avg score -0.12
3.2.0        20 reviews  +50% / ~10% / -40%  avg score +0.11
============================================================
```

(Output trimmed for the README; the real run prints every topic cluster and
aspect.)

## Subcommands

| Command | What it does |
| --- | --- |
| `report <file>` | Full triage report. Add `--json` for machine-readable output, `-o FILE` to write to disk. |
| `digest <file>` | Compact markdown digest meant to be pasted into Claude (a 10k-review export becomes a few hundred tokens). |
| `sample [--kind csv\|jsonl]` | Print the bundled sample data so you can try the tool offline. |

Useful flags on `report` / `digest`:

- `--format csv|jsonl` - override format detection
- `--text-field NAME` - name of the free-text column
- `--no-rating` - ignore the rating column and judge sentiment from text only
- `--max-clusters N` / `--min-cluster-size N` - tune topic clustering
- `--backend lexicon|transformer` - choose the sentiment engine (see below)

## Use with Claude

`feedback-triage` ships as a Claude skill (see `SKILL.md`). The pattern is:

1. Claude runs `feedback-triage digest your_export.csv` locally.
2. Only the small digest (counts, ranked issues, a few hand-picked quotes) is
   read back into the conversation.
3. Claude writes the release-notes summary / bug triage / response draft from
   that digest.

The raw export never leaves your machine, and the prompt stays small.

## How it works

- **Sentiment** - a self-contained, VADER-style lexicon scorer with negation,
  intensifiers, all-caps and exclamation handling. When a star rating is
  present it drives the headline label; the continuous text score is still used
  for ranking. No model download, no GPU.
- **Aspects** - keyword membership against curated aspect vocabularies
  (performance, pricing, UI/UX, support, login, ...).
- **Topics** - a deterministic TF-IDF-style clusterer: distinctive unigram and
  bigram seeds are chosen greedily, then each review is assigned to its
  strongest seed. The seed phrase is the cluster label.
- **Issue ranking** - `priority = (cluster share of all reviews) x (negative
  share)`, so a problem has to be both common and disliked to rise to the top.

## Optional accuracy upgrade

The defaults are intentionally dependency-free so the pipeline runs anywhere.
If you want a fine-tuned model instead of the lexicon:

```bash
pip install -e ".[transformers]"
feedback-triage report reviews.csv --backend transformer
```

This uses a HuggingFace text-classification model (DistilBERT SST-2 by
default). If the package or model is unavailable, the tool prints a warning and
falls back to the lexicon so the run still completes. The `keybert` clustering
backend is wired the same way (`--cluster-backend keybert`) and likewise falls
back.

## Tests

```bash
pip install pytest
python -m pytest tests/ -q
```

## Roadmap

These are not implemented yet; the items above are. Listed honestly so the
scope is clear:

- Embedding-based topic clustering (KeyBERT/sentence-transformers) instead of
  the fallback notice.
- Per-aspect representative quotes (currently quotes are attached to topic
  clusters and issues).
- Month-over-month trend view alongside the version view.
- Non-English lexicons.
- HTML / Markdown report export.

## License

MIT
