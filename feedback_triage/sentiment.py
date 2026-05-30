"""Sentiment engine: score reviews, with optional transformer backend.

The default backend is the bundled lexicon scorer (``lexicon.py``) so the
pipeline runs with zero extra dependencies. A transformer backend is selected
with ``backend="transformer"`` and requires the ``transformers`` extra; if the
library or model is unavailable it logs a warning and falls back to the
lexicon so the run still completes.

When a numeric ``rating`` is present we trust it for the headline label
(stars are a direct signal) but keep the lexicon's continuous score for
ranking and aspect breakdowns.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

from .aspects import detect_aspects
from .lexicon import SentimentResult, label_from_rating, score_text
from .loader import Review

VALID_BACKENDS = ("lexicon", "transformer")


@dataclass
class ScoredReview:
    """A review annotated with sentiment and aspects."""

    review: Review
    label: str                  # final headline label
    score: float                # continuous sentiment in [-1, 1]
    text_label: str             # label from text alone (ignores rating)
    aspects: list[str]

    @property
    def text(self) -> str:
        return self.review.text


class _TransformerBackend:
    """Lazy wrapper around a HuggingFace text-classification pipeline."""

    def __init__(self, model: str):
        from transformers import pipeline  # imported lazily

        self._pipe = pipeline("sentiment-analysis", model=model,
                              truncation=True)

    def score(self, text: str) -> SentimentResult:
        out = self._pipe(text[:512])[0]
        label_raw = out["label"].lower()
        conf = float(out["score"])
        if "pos" in label_raw or label_raw in ("label_1", "5 stars", "4 stars"):
            return SentimentResult("positive", conf, conf, 1 - conf)
        if "neg" in label_raw or label_raw in ("label_0", "1 star", "2 stars"):
            return SentimentResult("negative", -conf, 1 - conf, conf)
        return SentimentResult("neutral", 0.0, 0.0, 0.0)


def _make_backend(backend: str, model: str):
    """Return a callable ``text -> SentimentResult`` for ``backend``.

    Falls back to the lexicon scorer if the transformer stack is unavailable.
    """
    if backend == "transformer":
        try:
            tb = _TransformerBackend(model)
            return tb.score
        except Exception as exc:  # pragma: no cover - depends on optional dep
            warnings.warn(
                "Transformer backend unavailable "
                f"({exc.__class__.__name__}: {exc}); falling back to lexicon. "
                "Install the extra with: pip install feedback-triage[transformers]",
                RuntimeWarning,
                stacklevel=2,
            )
    return score_text


def score_reviews(reviews: list[Review], backend: str = "lexicon",
                  model: str = "distilbert-base-uncased-finetuned-sst-2-english",
                  use_rating: bool = True,
                  max_rating: float = 5.0) -> list[ScoredReview]:
    """Score every review and attach detected aspects.

    Parameters
    ----------
    backend:
        ``"lexicon"`` (default, zero-dependency) or ``"transformer"``.
    use_rating:
        When ``True`` and a review has a numeric rating, the headline label is
        taken from the rating; the text-derived score is still computed.
    """
    if backend not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")

    scorer = _make_backend(backend, model)
    scored: list[ScoredReview] = []
    for rev in reviews:
        result = scorer(rev.text)
        text_label = result.label
        if use_rating and rev.rating is not None:
            label = label_from_rating(rev.rating, max_rating)
        else:
            label = text_label
        scored.append(ScoredReview(
            review=rev,
            label=label,
            score=result.score,
            text_label=text_label,
            aspects=detect_aspects(rev.text),
        ))
    return scored
