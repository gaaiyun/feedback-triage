"""Tests for loading and normalizing reviews from CSV and JSONL."""

import json

import pytest

from feedback_triage.loader import LoaderError, Review, load_reviews


def _write(tmp_path, name, content):
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_load_csv_basic(tmp_path):
    p = _write(tmp_path, "r.csv",
               "text,rating,date,version\n"
               "Great app,5,2026-04-01,1.0\n"
               "Bad app,1,2026-04-02,1.0\n")
    reviews = load_reviews(p)
    assert len(reviews) == 2
    assert reviews[0].text == "Great app"
    assert reviews[0].rating == 5.0
    assert reviews[0].version == "1.0"


def test_load_jsonl_basic(tmp_path):
    lines = [
        json.dumps({"text": "Nice", "rating": 4, "version": "2.0"}),
        json.dumps({"text": "Awful", "rating": 1, "version": "2.0"}),
    ]
    p = _write(tmp_path, "r.jsonl", "\n".join(lines) + "\n")
    reviews = load_reviews(p)
    assert len(reviews) == 2
    assert reviews[1].text == "Awful"
    assert reviews[1].rating == 1.0


def test_column_aliases(tmp_path):
    p = _write(tmp_path, "r.csv",
               "review,stars,created_at,app_version\n"
               "Works well,5,2026-01-01,3.0\n")
    reviews = load_reviews(p)
    assert reviews[0].text == "Works well"
    assert reviews[0].rating == 5.0
    assert reviews[0].date == "2026-01-01"
    assert reviews[0].version == "3.0"


def test_text_field_override(tmp_path):
    p = _write(tmp_path, "r.csv",
               "body,note\nfirst,second\n")
    reviews = load_reviews(p, text_field="note")
    assert reviews[0].text == "second"


def test_missing_text_column_raises(tmp_path):
    p = _write(tmp_path, "r.csv", "foo,bar\n1,2\n")
    with pytest.raises(LoaderError):
        load_reviews(p)


def test_blank_text_rows_skipped(tmp_path):
    p = _write(tmp_path, "r.csv",
               "text,rating\nGood,5\n,3\n   ,2\nBad,1\n")
    reviews = load_reviews(p)
    assert len(reviews) == 2


def test_rating_from_messy_string(tmp_path):
    p = _write(tmp_path, "r.csv", 'text,rating\n"ok","4 stars"\n')
    reviews = load_reviews(p)
    assert reviews[0].rating == 4.0


def test_missing_optional_fields(tmp_path):
    p = _write(tmp_path, "r.csv", "text\njust text\n")
    reviews = load_reviews(p)
    assert reviews[0].rating is None
    assert reviews[0].date is None
    assert reviews[0].version is None


def test_extra_columns_preserved(tmp_path):
    p = _write(tmp_path, "r.csv", "text,country\nhi,US\n")
    reviews = load_reviews(p)
    assert reviews[0].extra.get("country") == "US"


def test_format_override(tmp_path):
    # File has a .txt suffix but is really CSV.
    p = _write(tmp_path, "r.txt", "text,rating\nhello,5\n")
    reviews = load_reviews(p, fmt="csv")
    assert reviews[0].text == "hello"


def test_invalid_jsonl_raises(tmp_path):
    p = _write(tmp_path, "r.jsonl", '{"text": "ok"}\nnot json\n')
    with pytest.raises(LoaderError):
        load_reviews(p)


def test_missing_file_raises():
    with pytest.raises(LoaderError):
        load_reviews("does_not_exist_12345.csv")


def test_month_property():
    r = Review(text="x", date="2026-04-15")
    assert r.month == "2026-04"
    assert Review(text="x", date=None).month is None
    assert Review(text="x", date="garbage").month is None
