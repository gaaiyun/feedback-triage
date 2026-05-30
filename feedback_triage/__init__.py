"""feedback-triage: turn raw feedback into a structured triage report.

Local-first CLI and Claude skill that crunches reviews, support tickets and
survey responses into aspect-based sentiment, auto-clustered topics, a
volume x pain issue ranking, representative quotes and version trends.

The default engine is a self-contained lexicon scorer (stdlib only, no GPU,
no model download). Optional transformer / KeyBERT backends are available via
the ``transformers`` extra and degrade gracefully to the lexicon when missing.
"""

__version__ = "0.3.0"

__all__ = ["__version__"]
