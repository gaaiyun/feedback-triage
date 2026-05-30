"""Command-line interface for feedback-triage.

Subcommands
-----------
report   Crunch a reviews file into a triage report (text or JSON).
digest   Emit a compact markdown digest meant to be pasted into Claude.
sample   Write the bundled sample reviews to a file so the CLI runs offline.

All heavy lifting happens locally; nothing is uploaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

from . import __version__
from .loader import LoaderError, load_reviews
from .report import build_report
from .sentiment import score_reviews
from .summary import render_digest, render_text


def _add_input_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("input", help="path to a reviews CSV or JSONL file")
    p.add_argument("--format", choices=["csv", "jsonl"], default=None,
                   help="override format detection (default: infer from extension)")
    p.add_argument("--text-field", default=None,
                   help="name of the free-text column (default: auto-detect)")
    p.add_argument("--backend", choices=["lexicon", "transformer"],
                   default="lexicon",
                   help="sentiment backend (default: lexicon, zero-dependency)")
    p.add_argument("--cluster-backend", choices=["lexicon", "keybert"],
                   default="lexicon",
                   help="topic clustering backend (default: lexicon)")
    p.add_argument("--no-rating", action="store_true",
                   help="ignore the rating column and label from text only")
    p.add_argument("--max-clusters", type=int, default=8,
                   help="maximum number of topic clusters (default: 8)")
    p.add_argument("--min-cluster-size", type=int, default=2,
                   help="minimum reviews for a cluster to be kept (default: 2)")


def _load_and_score(args) -> list:
    reviews = load_reviews(args.input, text_field=args.text_field,
                          fmt=args.format)
    if not reviews:
        raise LoaderError(f"No usable reviews found in {args.input}.")
    return score_reviews(reviews, backend=args.backend,
                         use_rating=not args.no_rating)


def _build(args) -> dict:
    scored = _load_and_score(args)
    return build_report(scored, max_clusters=args.max_clusters,
                        min_cluster_size=args.min_cluster_size,
                        cluster_backend=args.cluster_backend)


def cmd_report(args) -> int:
    report = _build(args)
    if args.json:
        text = json.dumps(report, ensure_ascii=False, indent=2)
    else:
        text = render_text(report)
    _emit(text, args.output)
    return 0


def cmd_digest(args) -> int:
    report = _build(args)
    text = render_digest(report, max_issues=args.max_issues)
    _emit(text, args.output)
    return 0


def cmd_sample(args) -> int:
    name = f"sample_reviews.{args.kind}"
    data = resources.files("feedback_triage.data").joinpath(name).read_text(
        encoding="utf-8")
    _emit(data, args.output)
    return 0


def _emit(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {output}", file=sys.stderr)
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feedback-triage",
        description="Turn raw reviews/tickets/survey responses into a "
                    "structured triage report. Runs locally.",
    )
    parser.add_argument("--version", action="version",
                        version=f"feedback-triage {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_report = sub.add_parser(
        "report", help="build a full triage report (text or JSON)")
    _add_input_args(p_report)
    p_report.add_argument("--json", action="store_true",
                          help="emit machine-readable JSON instead of text")
    p_report.add_argument("-o", "--output", default=None,
                          help="write to a file instead of stdout")
    p_report.set_defaults(func=cmd_report)

    p_digest = sub.add_parser(
        "digest", help="emit a compact markdown digest for pasting into Claude")
    _add_input_args(p_digest)
    p_digest.add_argument("--max-issues", type=int, default=5,
                          help="number of top issues to include (default: 5)")
    p_digest.add_argument("-o", "--output", default=None,
                          help="write to a file instead of stdout")
    p_digest.set_defaults(func=cmd_digest)

    p_sample = sub.add_parser(
        "sample", help="write bundled sample reviews so you can try it offline")
    p_sample.add_argument("--kind", choices=["csv", "jsonl"], default="csv",
                          help="sample format to emit (default: csv)")
    p_sample.add_argument("-o", "--output", default=None,
                          help="write to a file instead of stdout")
    p_sample.set_defaults(func=cmd_sample)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LoaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
