"""Render a report as human-readable text or a compact Claude prompt.

``render_text`` is the pretty console view. ``render_digest`` produces a small
markdown digest designed to be pasted into Claude: it keeps the ranked issues,
top aspects and a few quotes, and drops the long tail, so a 10k-review export
becomes a prompt of a few hundred tokens with no raw user data beyond the
hand-picked representative quotes.
"""

from __future__ import annotations

from .report import build_report  # noqa: F401  (re-exported convenience)


def _bar(split: dict[str, int]) -> str:
    total = sum(split.values()) or 1
    pos = round(split["positive"] / total * 100)
    neg = round(split["negative"] / total * 100)
    neu = 100 - pos - neg
    return f"+{pos}% / ~{neu}% / -{neg}%"


def render_text(report: dict) -> str:
    """Full, readable report for the terminal."""
    s = report["summary"]
    out: list[str] = []
    out.append("=" * 60)
    out.append("FEEDBACK TRIAGE REPORT")
    out.append("=" * 60)
    out.append(f"Reviews analyzed : {s['total_reviews']}")
    out.append(f"Sentiment split  : {_bar(s['sentiment'])}  "
               f"(pos/neu/neg)")
    out.append(f"Negative share   : {s['negative_share']:.0%}")
    if s["avg_rating"] is not None:
        out.append(f"Average rating   : {s['avg_rating']} "
                   f"({s['rated_reviews']} rated)")
    out.append(f"Topics / issues  : {s['topics_found']} topics, "
               f"{s['issues_found']} issues")

    out.append("")
    out.append("-" * 60)
    out.append("TOP ISSUES (ranked by volume x negativity)")
    out.append("-" * 60)
    if report["issues"]:
        for rank, issue in enumerate(report["issues"], 1):
            out.append(f"{rank}. {issue['issue']}  "
                       f"[{issue['count']} reviews, "
                       f"{issue['negative_share']:.0%} negative, "
                       f"priority {issue['priority']}]")
            for q in issue["quotes"]:
                out.append(f'     - "{q}"')
    else:
        out.append("(no negative issue clusters crossed the threshold)")

    out.append("")
    out.append("-" * 60)
    out.append("ASPECT BREAKDOWN")
    out.append("-" * 60)
    if report["aspects"]:
        for a in report["aspects"]:
            out.append(f"{a['aspect']:<14} {a['mentions']:>4} mentions  "
                       f"{_bar(a['sentiment'])}  "
                       f"(neg {a['negative_share']:.0%})")
    else:
        out.append("(no aspect keywords matched)")

    out.append("")
    out.append("-" * 60)
    out.append("TOPIC CLUSTERS")
    out.append("-" * 60)
    for t in report["topics"]:
        out.append(f"* {t['label']:<22} {t['count']:>4} reviews  "
                   f"{_bar(t['sentiment'])}")

    if report["version_trends"]:
        out.append("")
        out.append("-" * 60)
        out.append("VERSION TRENDS")
        out.append("-" * 60)
        for v in report["version_trends"]:
            out.append(f"{v['version']:<10} {v['count']:>4} reviews  "
                       f"{_bar(v['sentiment'])}  "
                       f"avg score {v['avg_score']:+.2f}")

    out.append("=" * 60)
    return "\n".join(out)


def render_digest(report: dict, max_issues: int = 5, max_aspects: int = 6,
                  quotes_per_issue: int = 2) -> str:
    """Compact markdown digest for handing to an LLM (token-frugal)."""
    s = report["summary"]
    lines: list[str] = ["# Feedback triage digest", ""]
    lines.append(f"- Reviews: {s['total_reviews']} "
                 f"(negative {s['negative_share']:.0%}"
                 + (f", avg rating {s['avg_rating']}" if s['avg_rating'] is not None else "")
                 + ")")
    lines.append(f"- Sentiment pos/neu/neg: {_bar(s['sentiment'])}")
    lines.append("")

    lines.append("## Top issues (volume x negativity)")
    if report["issues"]:
        for rank, issue in enumerate(report["issues"][:max_issues], 1):
            lines.append(f"{rank}. **{issue['issue']}** "
                         f"- {issue['count']} reviews, "
                         f"{issue['negative_share']:.0%} negative")
            for q in issue["quotes"][:quotes_per_issue]:
                lines.append(f"   - \"{q}\"")
    else:
        lines.append("- none above threshold")
    lines.append("")

    lines.append("## Aspect sentiment")
    for a in report["aspects"][:max_aspects]:
        lines.append(f"- {a['aspect']}: {a['mentions']} mentions, "
                     f"{a['negative_share']:.0%} negative")

    if report["version_trends"]:
        lines.append("")
        lines.append("## Version trend (negative share)")
        for v in report["version_trends"]:
            lines.append(f"- {v['version']}: {v['negative_share']:.0%} "
                         f"negative ({v['count']} reviews)")

    lines.append("")
    lines.append("_Crunched locally by feedback-triage; only this digest "
                 "and the quoted lines leave your machine._")
    return "\n".join(lines)
