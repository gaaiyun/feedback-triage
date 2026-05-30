"""End-to-end CLI tests against the bundled sample data."""

import json
from importlib import resources

import pytest

from feedback_triage.cli import main


@pytest.fixture
def sample_csv(tmp_path):
    data = resources.files("feedback_triage.data").joinpath(
        "sample_reviews.csv").read_text(encoding="utf-8")
    p = tmp_path / "sample.csv"
    p.write_text(data, encoding="utf-8")
    return str(p)


@pytest.fixture
def sample_jsonl(tmp_path):
    data = resources.files("feedback_triage.data").joinpath(
        "sample_reviews.jsonl").read_text(encoding="utf-8")
    p = tmp_path / "sample.jsonl"
    p.write_text(data, encoding="utf-8")
    return str(p)


def test_report_text(sample_csv, capsys):
    rc = main(["report", sample_csv])
    assert rc == 0
    out = capsys.readouterr().out
    assert "FEEDBACK TRIAGE REPORT" in out
    assert "TOP ISSUES" in out
    assert "ASPECT BREAKDOWN" in out
    assert "VERSION TRENDS" in out


def test_report_json(sample_csv, capsys):
    rc = main(["report", sample_csv, "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["summary"]["total_reviews"] == 40
    assert report["issues"]
    assert report["aspects"]
    assert report["version_trends"]


def test_report_jsonl_input(sample_jsonl, capsys):
    rc = main(["report", sample_jsonl, "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["total_reviews"] == 40


def test_csv_and_jsonl_agree(sample_csv, sample_jsonl, capsys):
    main(["report", sample_csv, "--json"])
    csv_report = json.loads(capsys.readouterr().out)
    main(["report", sample_jsonl, "--json"])
    jsonl_report = json.loads(capsys.readouterr().out)
    assert csv_report["summary"] == jsonl_report["summary"]


def test_digest(sample_csv, capsys):
    rc = main(["digest", sample_csv])
    assert rc == 0
    out = capsys.readouterr().out
    assert "# Feedback triage digest" in out
    assert "Top issues" in out
    assert "leave your machine" in out


def test_sample_subcommand_csv(capsys):
    rc = main(["sample", "--kind", "csv"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "text,rating,date,version" in out


def test_sample_subcommand_jsonl(capsys):
    rc = main(["sample", "--kind", "jsonl"])
    assert rc == 0
    out = capsys.readouterr().out
    assert '"text"' in out


def test_output_to_file(sample_csv, tmp_path, capsys):
    out_path = tmp_path / "report.json"
    rc = main(["report", sample_csv, "--json", "-o", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["summary"]["total_reviews"] == 40


def test_no_rating_flag(sample_csv, capsys):
    rc = main(["report", sample_csv, "--json", "--no-rating"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["total_reviews"] == 40


def test_missing_file_returns_error_code(capsys):
    rc = main(["report", "no_such_file_98765.csv"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "error" in err.lower()


def test_bad_text_field_returns_error(sample_csv, capsys):
    rc = main(["report", sample_csv, "--text-field", "nonexistent"])
    assert rc == 2
