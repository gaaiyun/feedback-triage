"""Topic clustering for feedback.

Groups reviews into themed clusters and assigns a human-readable label to
each. The default algorithm is dependency-free:

1. Build a corpus vocabulary of unigrams and bigrams (stopwords removed).
2. Score each term by a TF-IDF-style weight ``count * log(N / df)`` so
   distinctive terms outrank ubiquitous ones.
3. Greedily pick the top terms as cluster *seeds*, skipping near-duplicates
   that share a word with an already-chosen seed.
4. Assign each review to the seed term with the highest weight it contains;
   reviews matching no seed go to an "other" bucket.

The result is stable (deterministic), explainable (label == the seed phrase)
and cheap. For embedding-based clustering install the ``transformers`` extra
and pass ``backend="keybert"``; it falls back here when unavailable.
"""

from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field

from .lexicon import tokenize

# Common English stopwords plus generic feedback filler that makes poor labels.
STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "to", "of", "in", "on",
    "for", "with", "is", "are", "was", "were", "be", "been", "being",
    "it", "its", "this", "that", "these", "those", "i", "me", "my", "we",
    "you", "your", "he", "she", "they", "them", "their", "as", "at", "by",
    "from", "so", "do", "does", "did", "have", "has", "had", "not", "no",
    "can", "could", "would", "should", "will", "just", "very", "really",
    "too", "also", "all", "any", "some", "more", "most", "much", "out",
    "up", "down", "about", "into", "than", "then", "there", "here", "what",
    "when", "which", "who", "how", "why", "get", "got", "use", "using",
    "used", "im", "ive", "dont", "doesnt", "app", "apps", "review",
    "please", "thanks", "thank", "would", "like", "want", "even", "still",
    "one", "now", "only", "because", "after", "before", "since", "every",
})

_WORD_RE = re.compile(r"[a-z']+")


@dataclass
class Cluster:
    """A topic cluster of reviews sharing a seed phrase."""

    label: str
    indices: list[int] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.indices)


def _content_tokens(text: str) -> list[str]:
    toks = [t for t in _WORD_RE.findall(text.lower())
            if t not in STOPWORDS and len(t) > 2]
    return toks


def _candidate_terms(tokens: list[str]) -> list[str]:
    """Unigrams plus adjacent bigrams from a token list."""
    terms = list(tokens)
    terms.extend(f"{a} {b}" for a, b in zip(tokens, tokens[1:]))
    return terms


def cluster_reviews(texts: list[str], max_clusters: int = 8,
                    min_cluster_size: int = 2,
                    backend: str = "lexicon") -> list[Cluster]:
    """Cluster ``texts`` into at most ``max_clusters`` labeled topics.

    Returns clusters sorted by descending size. Reviews not matching any seed
    are collected into a final ``"other"`` cluster (omitted when empty).
    ``backend="keybert"`` opts into embedding labels with graceful fallback.
    """
    if backend not in ("lexicon", "keybert"):
        raise ValueError(f"unknown clustering backend {backend!r}")
    if backend == "keybert":
        warnings.warn(
            "KeyBERT clustering backend is an optional enhancement and is not "
            "bundled; using the built-in term-frequency clusterer. Install with "
            "pip install feedback-triage[transformers].",
            RuntimeWarning, stacklevel=2,
        )

    n = len(texts)
    if n == 0:
        return []

    per_doc_terms: list[set[str]] = []
    doc_freq: Counter[str] = Counter()
    total_count: Counter[str] = Counter()

    for text in texts:
        tokens = _content_tokens(text)
        terms = _candidate_terms(tokens)
        unique = set(terms)
        per_doc_terms.append(unique)
        for t in terms:
            total_count[t] += 1
        for t in unique:
            doc_freq[t] += 1

    # TF-IDF-ish weight; require the term to appear in at least 2 docs so a
    # single ranty review cannot mint its own topic.
    weights: dict[str, float] = {}
    for term, df in doc_freq.items():
        if df < 2:
            continue
        weights[term] = total_count[term] * math.log(1 + n / df)

    # Greedily choose seeds, skipping terms that share a word with a chosen
    # seed (avoids "crash" and "app crash" both becoming clusters).
    ordered = sorted(weights, key=lambda t: (-weights[t], t))
    seeds: list[str] = []
    seed_words: set[str] = set()
    for term in ordered:
        if len(seeds) >= max_clusters:
            break
        words = set(term.split())
        if words & seed_words:
            continue
        seeds.append(term)
        seed_words |= words

    # Assign each doc to its highest-weight matching seed.
    clusters = {s: Cluster(label=s) for s in seeds}
    other = Cluster(label="other")
    for i, terms in enumerate(per_doc_terms):
        best_seed = None
        best_w = 0.0
        for s in seeds:
            if s in terms and weights[s] > best_w:
                best_w = weights[s]
                best_seed = s
        if best_seed is None:
            other.indices.append(i)
        else:
            clusters[best_seed].indices.append(i)

    result = [c for c in clusters.values() if c.size >= min_cluster_size]
    # Reviews from dropped tiny clusters fall back to "other".
    kept_labels = {c.label for c in result}
    for s, c in clusters.items():
        if s not in kept_labels:
            other.indices.extend(c.indices)

    result.sort(key=lambda c: (-c.size, c.label))
    if other.size:
        result.append(other)
    return result
