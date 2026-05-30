"""Tests for the sentiment engine (scoring + aspects + rating logic)."""

import pytest

from feedback_triage.loader import Review
from feedback_triage.sentiment import score_reviews


def test_scores_and_attaches_aspects():
    reviews = [Review(text="The app is slow and keeps crashing.")]
    scored = score_reviews(reviews)
    assert len(scored) == 1
    assert scored[0].label == "negative"
    assert "performance" in scored[0].aspects


def test_rating_overrides_text_label():
    # Text reads positive, but a 1-star rating should drive the headline.
    reviews = [Review(text="I love this app, it is great!", rating=1)]
    scored = score_reviews(reviews, use_rating=True)
    assert scored[0].label == "negative"        # from rating
    assert scored[0].text_label == "positive"   # from text


def test_no_rating_uses_text():
    reviews = [Review(text="I love this app, it is great!", rating=1)]
    scored = score_reviews(reviews, use_rating=False)
    assert scored[0].label == "positive"


def test_missing_rating_uses_text():
    reviews = [Review(text="Terrible and broken.", rating=None)]
    scored = score_reviews(reviews, use_rating=True)
    assert scored[0].label == "negative"


def test_invalid_backend_raises():
    with pytest.raises(ValueError):
        score_reviews([Review(text="hi")], backend="nope")


def test_transformer_backend_falls_back(recwarn):
    # Force the unavailable path with a bogus model id. Whether or not the
    # transformers package is installed, loading must fail and fall back to
    # the lexicon scorer with a warning, so the run still completes.
    reviews = [Review(text="This app is amazing!")]
    scored = score_reviews(
        reviews, backend="transformer",
        model="feedback-triage/__definitely_not_a_real_model__",
    )
    assert scored[0].label == "positive"
    assert any("lexicon" in str(w.message).lower() for w in recwarn.list)
