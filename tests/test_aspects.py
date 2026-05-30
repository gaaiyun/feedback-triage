"""Tests for aspect detection."""

from feedback_triage.aspects import aspect_names, detect_aspects


def test_detects_performance():
    aspects = detect_aspects("The app is really slow and keeps crashing.")
    assert "performance" in aspects


def test_detects_pricing():
    aspects = detect_aspects("The subscription is too expensive and overpriced.")
    assert "pricing" in aspects


def test_detects_multiple_aspects():
    aspects = detect_aspects(
        "The login keeps failing and customer support never replied."
    )
    assert "login_account" in aspects
    assert "support" in aspects


def test_no_aspect_for_unrelated_text():
    assert detect_aspects("I went for a walk in the park today.") == []


def test_empty_text():
    assert detect_aspects("") == []


def test_result_is_sorted():
    aspects = detect_aspects(
        "Slow performance, expensive subscription, confusing interface."
    )
    assert aspects == sorted(aspects)


def test_aspect_names_stable():
    names = aspect_names()
    assert "performance" in names
    assert "pricing" in names
    assert len(names) == len(set(names))
