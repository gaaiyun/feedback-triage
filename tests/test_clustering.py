"""Tests for topic clustering."""

from feedback_triage.clustering import cluster_reviews


def test_groups_by_theme():
    texts = [
        "the app keeps crashing on launch",
        "constant crashing after the update",
        "crashing every time i open it",
        "the subscription price is too expensive",
        "subscription price doubled and is expensive",
        "the price of the subscription is too high",
    ]
    clusters = cluster_reviews(texts, max_clusters=5, min_cluster_size=2)
    labels = [c.label for c in clusters]
    # Two distinct themes should surface (crashing, price/subscription).
    assert any("crash" in lbl for lbl in labels)
    assert any("subscription" in lbl or "price" in lbl for lbl in labels)


def test_total_assignment_conserved():
    texts = [
        "crashing crash crash",
        "crashing again crash",
        "expensive subscription price",
        "expensive price subscription",
        "a totally unrelated sentence about nothing relevant",
    ]
    clusters = cluster_reviews(texts, max_clusters=5, min_cluster_size=2)
    assigned = sum(c.size for c in clusters)
    assert assigned == len(texts)


def test_respects_max_clusters():
    texts = [f"unique topic alpha{i} alpha{i}" for i in range(3)]
    texts += [f"shared crash crash report{i}" for i in range(4)]
    clusters = cluster_reviews(texts, max_clusters=2, min_cluster_size=1)
    non_other = [c for c in clusters if c.label != "other"]
    assert len(non_other) <= 2


def test_min_cluster_size_filters():
    texts = [
        "crashing crash crash",
        "crashing crash crash",
        "crashing crash crash",
        "lonely unique singleton phrase",
    ]
    clusters = cluster_reviews(texts, max_clusters=5, min_cluster_size=3)
    kept = [c for c in clusters if c.label != "other"]
    assert all(c.size >= 3 for c in kept)


def test_empty_input():
    assert cluster_reviews([], max_clusters=5) == []


def test_deterministic():
    texts = [
        "slow loading and laggy performance",
        "performance is slow and laggy",
        "expensive subscription paywall",
        "subscription paywall expensive",
    ]
    a = cluster_reviews(texts, max_clusters=4, min_cluster_size=2)
    b = cluster_reviews(texts, max_clusters=4, min_cluster_size=2)
    assert [(c.label, c.indices) for c in a] == [(c.label, c.indices) for c in b]


def test_clusters_sorted_by_size():
    texts = (["crash crash crashing"] * 4
             + ["expensive price subscription"] * 2)
    clusters = cluster_reviews(texts, max_clusters=4, min_cluster_size=2)
    sizes = [c.size for c in clusters if c.label != "other"]
    assert sizes == sorted(sizes, reverse=True)


def test_keybert_backend_falls_back(recwarn):
    texts = ["crash crash crashing", "crash crashing again"]
    clusters = cluster_reviews(texts, max_clusters=2, min_cluster_size=1,
                               backend="keybert")
    assert clusters  # still produced output via fallback
    assert any("KeyBERT" in str(w.message) for w in recwarn.list)
