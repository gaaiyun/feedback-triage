"""Assemble the structured triage report.

Takes scored reviews and produces a single report dict with:

* ``summary``        - counts and overall sentiment split
* ``aspects``        - per-aspect volume and sentiment breakdown
* ``topics``         - clustered themes with label, count, sentiment, quotes
* ``issues``         - clusters ranked by a ``volume x pain`` priority score
* ``version_trends`` - sentiment by app version (when versions are present)

The report is plain JSON-serializable data so it can be printed, written to
disk, or handed to ``summary.py`` to build a compact Claude prompt.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .aspects import aspect_names
from .clustering import Cluster, cluster_reviews
from .sentiment import ScoredReview


def _sentiment_split(labels: list[str]) -> dict[str, int]:
    c = Counter(labels)
    return {
        "positive": c.get("positive", 0),
        "neutral": c.get("neutral", 0),
        "negative": c.get("negative", 0),
    }


def _negative_share(scored: list[ScoredReview]) -> float:
    if not scored:
        return 0.0
    neg = sum(1 for s in scored if s.label == "negative")
    return neg / len(scored)


def _representative_quotes(members: list[ScoredReview], k: int,
                           polarity: str = "negative") -> list[str]:
    """Pick up to ``k`` representative quotes, most extreme first.

    For an issue we surface the most negative; for a positive topic, the most
    positive. Quotes are de-duplicated and trimmed.
    """
    if polarity == "negative":
        ordered = sorted(members, key=lambda s: s.score)
    else:
        ordered = sorted(members, key=lambda s: -s.score)

    quotes: list[str] = []
    seen: set[str] = set()
    for s in ordered:
        q = " ".join(s.text.split())
        key = q.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        if len(q) > 200:
            q = q[:197].rstrip() + "..."
        quotes.append(q)
        if len(quotes) >= k:
            break
    return quotes


def build_aspect_report(scored: list[ScoredReview]) -> list[dict]:
    """Per-aspect breakdown, sorted by mention volume then negativity."""
    buckets: dict[str, list[ScoredReview]] = defaultdict(list)
    for s in scored:
        for asp in s.aspects:
            buckets[asp].append(s)

    rows = []
    for name in aspect_names():
        members = buckets.get(name)
        if not members:
            continue
        labels = [m.label for m in members]
        split = _sentiment_split(labels)
        rows.append({
            "aspect": name,
            "mentions": len(members),
            "sentiment": split,
            "negative_share": round(_negative_share(members), 3),
            "avg_score": round(sum(m.score for m in members) / len(members), 3),
        })
    rows.sort(key=lambda r: (-r["mentions"], -r["negative_share"]))
    return rows


def _topic_record(cluster: Cluster, scored: list[ScoredReview],
                  quotes_per: int) -> dict:
    members = [scored[i] for i in cluster.indices]
    labels = [m.label for m in members]
    split = _sentiment_split(labels)
    neg_share = _negative_share(members)
    polarity = "negative" if neg_share >= 0.5 else "positive"
    avg_score = sum(m.score for m in members) / len(members) if members else 0.0
    return {
        "label": cluster.label,
        "count": cluster.size,
        "sentiment": split,
        "negative_share": round(neg_share, 3),
        "avg_score": round(avg_score, 3),
        "quotes": _representative_quotes(members, quotes_per, polarity),
    }


def build_topic_report(scored: list[ScoredReview], clusters: list[Cluster],
                       quotes_per: int) -> list[dict]:
    """Topic clusters with sentiment and representative quotes."""
    return [_topic_record(c, scored, quotes_per) for c in clusters]


def _priority(count: int, neg_share: float, total: int) -> float:
    """Issue priority = volume weight x pain.

    Volume weight is the cluster's share of all reviews; pain is its negative
    share. Multiplying favors issues that are both common and disliked, which
    is what a triage owner wants at the top of the list.
    """
    volume = count / total if total else 0.0
    return round(volume * neg_share, 4)


def build_issue_ranking(topics: list[dict], total: int,
                        min_negative_share: float = 0.34) -> list[dict]:
    """Rank topics as issues by ``volume x pain``.

    Topics whose negative share is below ``min_negative_share`` are not pain
    points and are excluded. The ``"other"`` bucket is never an issue.
    """
    issues = []
    for t in topics:
        if t["label"] == "other":
            continue
        if t["negative_share"] < min_negative_share:
            continue
        issues.append({
            "issue": t["label"],
            "count": t["count"],
            "negative_share": t["negative_share"],
            "priority": _priority(t["count"], t["negative_share"], total),
            "quotes": t["quotes"],
        })
    issues.sort(key=lambda i: (-i["priority"], -i["count"]))
    return issues


def build_version_trends(scored: list[ScoredReview]) -> list[dict]:
    """Sentiment split per app version (only if versions are present)."""
    buckets: dict[str, list[ScoredReview]] = defaultdict(list)
    for s in scored:
        if s.review.version:
            buckets[s.review.version].append(s)
    if not buckets:
        return []

    rows = []
    for version, members in buckets.items():
        split = _sentiment_split([m.label for m in members])
        rows.append({
            "version": version,
            "count": len(members),
            "sentiment": split,
            "negative_share": round(_negative_share(members), 3),
            "avg_score": round(sum(m.score for m in members) / len(members), 3),
        })
    rows.sort(key=_version_sort_key)
    return rows


def _version_sort_key(row: dict):
    """Sort versions numerically when they look like dotted numbers."""
    parts = row["version"].replace("v", "").split(".")
    key = []
    for p in parts:
        try:
            key.append(int(p))
        except ValueError:
            return (1, row["version"])  # non-numeric: sort after, by string
    return (0, key)


def build_report(scored: list[ScoredReview], *, max_clusters: int = 8,
                 min_cluster_size: int = 2, quotes_per: int = 3,
                 cluster_backend: str = "lexicon") -> dict:
    """Build the full triage report from scored reviews."""
    total = len(scored)
    clusters = cluster_reviews(
        [s.text for s in scored],
        max_clusters=max_clusters,
        min_cluster_size=min_cluster_size,
        backend=cluster_backend,
    )
    topics = build_topic_report(scored, clusters, quotes_per)
    issues = build_issue_ranking(topics, total)
    aspects = build_aspect_report(scored)
    trends = build_version_trends(scored)

    overall = _sentiment_split([s.label for s in scored])
    rated = [s.review.rating for s in scored if s.review.rating is not None]

    return {
        "summary": {
            "total_reviews": total,
            "sentiment": overall,
            "negative_share": round(_negative_share(scored), 3),
            "avg_rating": round(sum(rated) / len(rated), 2) if rated else None,
            "rated_reviews": len(rated),
            "topics_found": len([t for t in topics if t["label"] != "other"]),
            "issues_found": len(issues),
        },
        "issues": issues,
        "aspects": aspects,
        "topics": topics,
        "version_trends": trends,
    }
