"""Tests for report assembly: aspects, topics, issue ranking, version trends."""

from feedback_triage.loader import Review
from feedback_triage.report import build_report
from feedback_triage.sentiment import score_reviews


def _sample_scored():
    reviews = [
        Review("The app keeps crashing on launch, unusable.", 1, "2026-04-01", "1.0"),
        Review("Constant crashing after the update, lost my data.", 1, "2026-04-02", "1.0"),
        Review("It crashes every time I open the profile screen.", 1, "2026-04-03", "1.0"),
        Review("The subscription is way too expensive now.", 2, "2026-04-04", "1.0"),
        Review("Overpriced subscription, the paywall blocks everything.", 2, "2026-04-05", "1.0"),
        Review("Love the clean design and dark theme!", 5, "2026-04-06", "1.0"),
        Review("Fast, reliable and beautiful. Highly recommend.", 5, "2026-05-01", "1.1"),
        Review("No more crashing in the new version, very stable.", 5, "2026-05-02", "1.1"),
        Review("The interface is intuitive and easy to use.", 4, "2026-05-03", "1.1"),
    ]
    return score_reviews(reviews)


def test_summary_counts():
    report = build_report(_sample_scored())
    s = report["summary"]
    assert s["total_reviews"] == 9
    total = sum(s["sentiment"].values())
    assert total == 9
    assert s["avg_rating"] is not None
    assert s["rated_reviews"] == 9


def test_issues_ranked_by_priority():
    report = build_report(_sample_scored())
    issues = report["issues"]
    assert issues, "expected at least one issue cluster"
    priorities = [i["priority"] for i in issues]
    assert priorities == sorted(priorities, reverse=True)
    # The crashing theme is the most frequent negative cluster.
    assert "crash" in issues[0]["issue"]


def test_issues_have_quotes():
    report = build_report(_sample_scored())
    for issue in report["issues"]:
        assert issue["quotes"]
        assert all(isinstance(q, str) and q for q in issue["quotes"])


def test_aspect_report_present():
    report = build_report(_sample_scored())
    aspect_names = {a["aspect"] for a in report["aspects"]}
    assert "performance" in aspect_names
    assert "pricing" in aspect_names
    # mentions sorted descending
    mentions = [a["mentions"] for a in report["aspects"]]
    assert mentions == sorted(mentions, reverse=True)


def test_version_trends():
    report = build_report(_sample_scored())
    trends = report["version_trends"]
    versions = [t["version"] for t in trends]
    assert versions == ["1.0", "1.1"]
    # 1.1 should be less negative than 1.0 in this fixture.
    by_version = {t["version"]: t["negative_share"] for t in trends}
    assert by_version["1.1"] < by_version["1.0"]


def test_no_versions_yields_empty_trends():
    reviews = [Review("Great app", 5), Review("Bad app", 1)]
    report = build_report(score_reviews(reviews))
    assert report["version_trends"] == []


def test_positive_topic_not_an_issue():
    reviews = [
        Review("Love the clean design and theme!", 5),
        Review("The design and theme are beautiful.", 5),
        Review("Gorgeous design, lovely theme.", 5),
    ]
    report = build_report(score_reviews(reviews), min_cluster_size=2)
    issue_labels = {i["issue"] for i in report["issues"]}
    # A purely positive cluster must not appear as an issue.
    assert not any("design" in lbl or "theme" in lbl for lbl in issue_labels)


def test_report_is_json_serializable():
    import json
    report = build_report(_sample_scored())
    json.dumps(report)  # should not raise
