"""Load and normalize feedback records from CSV or JSONL.

Input may be App Store / Play Store exports, a support CSV, or any JSONL
dump. We only require a free-text field; ``rating``, ``date`` and ``version``
are optional and used for richer reporting when present.

Column names are matched case-insensitively against a set of common aliases,
so most real-world exports load without manual mapping. The text column can
be overridden explicitly.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# Candidate column names, in priority order, for each normalized field.
_TEXT_ALIASES = ("text", "review", "body", "content", "comment", "comments",
                 "feedback", "message", "review_text", "description")
_RATING_ALIASES = ("rating", "stars", "score", "star", "rate")
_DATE_ALIASES = ("date", "created_at", "timestamp", "time", "review_date",
                  "updated_at", "submitted_at")
_VERSION_ALIASES = ("version", "app_version", "build", "release", "ver")

_DATE_PREFIX_RE = re.compile(r"(\d{4}-\d{2})")


@dataclass
class Review:
    """One normalized feedback record."""

    text: str
    rating: float | None = None
    date: str | None = None
    version: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def month(self) -> str | None:
        """Year-month bucket (``YYYY-MM``) parsed from ``date``, if any."""
        if not self.date:
            return None
        m = _DATE_PREFIX_RE.match(self.date.strip())
        return m.group(1) if m else None


class LoaderError(Exception):
    """Raised when input cannot be parsed into reviews."""


def _coerce_rating(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        # Pull the first number out of strings like "4 stars".
        m = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(m.group()) if m else None


def _pick(keys_lower: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    """Return the original key whose lower-case form matches an alias."""
    for alias in aliases:
        if alias in keys_lower:
            return keys_lower[alias]
    return None


def _row_to_review(row: dict, text_key: str, rating_key: str | None,
                   date_key: str | None, version_key: str | None) -> Review | None:
    text = row.get(text_key)
    if text is None:
        return None
    text = str(text).strip()
    if not text:
        return None

    used = {text_key, rating_key, date_key, version_key}
    extra = {k: v for k, v in row.items() if k not in used and k is not None}

    return Review(
        text=text,
        rating=_coerce_rating(row.get(rating_key)) if rating_key else None,
        date=(str(row[date_key]).strip() if date_key and row.get(date_key) not in (None, "") else None),
        version=(str(row[version_key]).strip() if version_key and row.get(version_key) not in (None, "") else None),
        extra=extra,
    )


def _resolve_keys(fieldnames: list[str], text_field: str | None):
    keys_lower = {k.lower().strip(): k for k in fieldnames if k}
    if text_field:
        if text_field not in fieldnames:
            raise LoaderError(
                f"--text-field {text_field!r} not found. Columns: {fieldnames}"
            )
        text_key = text_field
    else:
        text_key = _pick(keys_lower, _TEXT_ALIASES)
        if text_key is None:
            raise LoaderError(
                "Could not find a text column. Looked for one of "
                f"{_TEXT_ALIASES}. Found columns: {fieldnames}. "
                "Pass --text-field to set it explicitly."
            )
    return (text_key,
            _pick(keys_lower, _RATING_ALIASES),
            _pick(keys_lower, _DATE_ALIASES),
            _pick(keys_lower, _VERSION_ALIASES))


def load_csv(path: Path, text_field: str | None = None) -> list[Review]:
    """Load reviews from a CSV file with a header row."""
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise LoaderError(f"{path} has no header row.")
        keys = _resolve_keys(list(reader.fieldnames), text_field)
        reviews = []
        for row in reader:
            review = _row_to_review(row, *keys)
            if review is not None:
                reviews.append(review)
    return reviews


def load_jsonl(path: Path, text_field: str | None = None) -> list[Review]:
    """Load reviews from a JSON Lines file (one object per line)."""
    reviews: list[Review] = []
    keys = None
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LoaderError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise LoaderError(f"{path}:{lineno}: expected a JSON object.")
            if keys is None:
                keys = _resolve_keys(list(obj.keys()), text_field)
            review = _row_to_review(obj, *keys)
            if review is not None:
                reviews.append(review)
    return reviews


def load_reviews(path: str | Path, text_field: str | None = None,
                 fmt: str | None = None) -> list[Review]:
    """Load reviews from ``path``, inferring CSV vs JSONL from the suffix.

    ``fmt`` may be ``"csv"`` or ``"jsonl"`` to override extension sniffing.
    """
    path = Path(path)
    if not path.exists():
        raise LoaderError(f"Input file not found: {path}")

    if fmt is None:
        suffix = path.suffix.lower()
        if suffix in (".jsonl", ".ndjson"):
            fmt = "jsonl"
        elif suffix in (".csv", ".tsv", ".txt"):
            fmt = "csv"
        else:
            raise LoaderError(
                f"Cannot infer format from {path.suffix!r}; pass --format."
            )

    if fmt == "jsonl":
        return load_jsonl(path, text_field)
    return load_csv(path, text_field)
