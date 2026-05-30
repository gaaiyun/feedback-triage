"""Tests for the lexicon sentiment scorer."""

from feedback_triage.lexicon import (
    label_from_rating,
    score_text,
    tokenize,
)


def test_clear_positive():
    r = score_text("This app is amazing and I love it!")
    assert r.label == "positive"
    assert r.score > 0.4
    assert r.positive > r.negative


def test_clear_negative():
    r = score_text("Terrible app, it keeps crashing and is completely useless.")
    assert r.label == "negative"
    assert r.score < -0.4
    assert r.negative > r.positive


def test_neutral_when_no_sentiment_words():
    r = score_text("I opened the menu and looked at the list of items.")
    assert r.label == "neutral"
    assert r.score == 0.0


def test_empty_text_is_neutral():
    assert score_text("").label == "neutral"
    assert score_text("    ").score == 0.0


def test_negation_flips_polarity():
    pos = score_text("The app is good.")
    neg = score_text("The app is not good.")
    assert pos.score > 0
    assert neg.score < pos.score
    assert neg.label in ("negative", "neutral")


def test_intensifier_increases_magnitude():
    plain = score_text("The app is good.")
    strong = score_text("The app is very good.")
    assert strong.score > plain.score


def test_exclamation_amplifies():
    plain = score_text("This is great")
    loud = score_text("This is great!!!")
    assert loud.score > plain.score


def test_all_caps_emphasis():
    plain = score_text("this app is awful")
    caps = score_text("this app is AWFUL")
    assert caps.score < plain.score


def test_score_bounded():
    r = score_text("amazing awesome excellent fantastic perfect wonderful brilliant")
    assert -1.0 <= r.score <= 1.0


def test_tokenize_keeps_apostrophes():
    assert tokenize("don't won't can't") == ["don't", "won't", "can't"]


def test_label_from_rating():
    assert label_from_rating(5) == "positive"
    assert label_from_rating(1) == "negative"
    assert label_from_rating(3) == "neutral"
    assert label_from_rating(4) == "positive"
    assert label_from_rating(2) == "negative"
