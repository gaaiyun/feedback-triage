"""Self-contained lexicon sentiment scorer.

A compact, VADER-style rule-based scorer that needs no model download and no
third-party packages. It handles negation, intensifiers/dampeners, all-caps
emphasis and exclamation marks, then maps an aggregate valence to a
positive / neutral / negative label.

The goal is not to beat a fine-tuned transformer; it is to give a robust,
explainable baseline that runs anywhere ``python`` does, so the end-to-end
pipeline works out of the box. The optional transformer backend (see
``sentiment.py``) can be layered on top when accuracy matters more than
portability.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# --- Sentiment lexicon -------------------------------------------------------
# Valence on a roughly [-3, 3] scale (VADER convention). Hand-curated for the
# product-feedback domain (apps, support, surveys). Lower-cased lookup.
POSITIVE_WORDS: dict[str, float] = {
    "amazing": 2.6, "awesome": 2.6, "excellent": 2.7, "fantastic": 2.6,
    "great": 2.0, "good": 1.5, "love": 2.4, "loved": 2.3, "loves": 2.2,
    "perfect": 2.7, "wonderful": 2.5, "brilliant": 2.4, "superb": 2.6,
    "nice": 1.4, "happy": 1.9, "pleased": 1.8, "delighted": 2.3,
    "helpful": 1.7, "useful": 1.6, "intuitive": 1.6, "smooth": 1.5,
    "fast": 1.4, "quick": 1.3, "reliable": 1.7, "stable": 1.5,
    "responsive": 1.5, "clean": 1.2, "beautiful": 2.0, "gorgeous": 2.2,
    "recommend": 1.8, "recommended": 1.8, "best": 2.4, "favorite": 1.9,
    "easy": 1.5, "convenient": 1.5, "seamless": 1.8, "polished": 1.6,
    "impressive": 2.0, "solid": 1.4, "worth": 1.3, "enjoy": 1.8,
    "enjoyed": 1.8, "satisfied": 1.7, "glad": 1.6, "thanks": 1.2,
    "thank": 1.2, "appreciate": 1.6, "works": 1.0, "improved": 1.4,
}

NEGATIVE_WORDS: dict[str, float] = {
    "awful": -2.6, "terrible": -2.6, "horrible": -2.7, "bad": -1.8,
    "worst": -2.7, "hate": -2.4, "hated": -2.3, "useless": -2.3,
    "broken": -2.2, "buggy": -2.0, "bug": -1.6, "bugs": -1.6,
    "crash": -2.2, "crashes": -2.2, "crashed": -2.2, "crashing": -2.3,
    "slow": -1.7, "laggy": -1.8, "lag": -1.6, "freeze": -1.9,
    "freezes": -1.9, "frozen": -1.9, "annoying": -1.8, "frustrating": -2.1,
    "frustrated": -2.0, "confusing": -1.7, "complicated": -1.4,
    "disappointed": -1.9, "disappointing": -1.9, "poor": -1.7,
    "expensive": -1.3, "overpriced": -1.9, "scam": -2.6, "fraud": -2.6,
    "fail": -1.9, "fails": -1.9, "failed": -1.9, "failure": -2.0,
    "error": -1.5, "errors": -1.5, "glitch": -1.6, "glitchy": -1.8,
    "unusable": -2.4, "unreliable": -2.0, "unstable": -1.9,
    "stuck": -1.7, "missing": -1.3, "lacks": -1.3, "lacking": -1.3,
    "refund": -1.4, "cancel": -1.2, "cancelled": -1.3, "waste": -2.0,
    "garbage": -2.4, "junk": -2.0, "ridiculous": -1.6, "unacceptable": -2.2,
    "ugly": -1.7, "clunky": -1.6, "outdated": -1.3, "spam": -1.8,
    "ads": -0.9, "intrusive": -1.6, "deleted": -1.0, "uninstalled": -1.5,
    "issue": -1.0, "issues": -1.0, "problem": -1.2, "problems": -1.2,
}

# Words that flip the polarity of what follows.
NEGATIONS: frozenset[str] = frozenset({
    "not", "no", "never", "none", "cannot", "cant", "can't", "won't",
    "wont", "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
    "isn't", "isnt", "wasn't", "wasnt", "aren't", "arent", "without",
    "hardly", "barely", "neither", "nor", "nothing",
})

# Multipliers applied to the next sentiment word.
INTENSIFIERS: dict[str, float] = {
    "very": 1.35, "really": 1.3, "so": 1.3, "extremely": 1.5,
    "incredibly": 1.5, "absolutely": 1.4, "completely": 1.35,
    "totally": 1.3, "super": 1.35, "highly": 1.3, "too": 1.25,
    "such": 1.2, "particularly": 1.25, "especially": 1.25,
}
DAMPENERS: dict[str, float] = {
    "somewhat": 0.7, "slightly": 0.6, "kind": 0.7, "kinda": 0.7,
    "sort": 0.7, "a": 1.0, "little": 0.7, "bit": 0.7, "barely": 0.5,
    "marginally": 0.6, "fairly": 0.8, "mostly": 0.9,
}

NEGATION_FLIP = -0.74  # VADER's empirical negation scalar
ALL_CAPS_BOOST = 0.9
EXCLAIM_BOOST = 0.3
EXCLAIM_MAX = 3

_TOKEN_RE = re.compile(r"[A-Za-z']+")


@dataclass(frozen=True)
class SentimentResult:
    """Outcome of scoring one piece of text."""

    label: str          # "positive" | "neutral" | "negative"
    score: float        # normalized compound score in [-1, 1]
    positive: float     # share of positive valence [0, 1]
    negative: float     # share of negative valence [0, 1]


def _normalize(total: float) -> float:
    """Squash an unbounded valence sum into [-1, 1] (VADER's alpha=15)."""
    return total / math.sqrt(total * total + 15.0)


def tokenize(text: str) -> list[str]:
    """Split text into word tokens, preserving apostrophes."""
    return _TOKEN_RE.findall(text)


def score_text(text: str, pos_threshold: float = 0.05,
               neg_threshold: float = -0.05) -> SentimentResult:
    """Score ``text`` and return a :class:`SentimentResult`.

    The compound score aggregates per-token valence with negation and
    intensifier context, then normalizes to [-1, 1]. ``pos_threshold`` and
    ``neg_threshold`` set the neutral band.
    """
    if not text or not text.strip():
        return SentimentResult("neutral", 0.0, 0.0, 0.0)

    raw_tokens = tokenize(text)
    lowered = [t.lower() for t in raw_tokens]

    pos_sum = 0.0
    neg_sum = 0.0

    for i, tok in enumerate(lowered):
        valence = POSITIVE_WORDS.get(tok)
        if valence is None:
            valence = NEGATIVE_WORDS.get(tok)
        if valence is None:
            continue

        # All-caps emphasis (only meaningful when the doc is not all caps).
        if raw_tokens[i].isupper() and len(raw_tokens[i]) > 1:
            valence += ALL_CAPS_BOOST if valence > 0 else -ALL_CAPS_BOOST

        # Look back up to 3 tokens for intensifiers / dampeners / negation.
        for dist in range(1, 4):
            j = i - dist
            if j < 0:
                break
            prev = lowered[j]
            if prev in INTENSIFIERS:
                boost = (INTENSIFIERS[prev] - 1.0) * (1.0 - (dist - 1) * 0.05)
                valence *= 1.0 + boost
            elif prev in DAMPENERS and DAMPENERS[prev] != 1.0:
                valence *= DAMPENERS[prev]
            if prev in NEGATIONS:
                valence *= NEGATION_FLIP

        if valence > 0:
            pos_sum += valence
        else:
            neg_sum += -valence

    total = pos_sum - neg_sum

    # Exclamation emphasis amplifies the existing polarity.
    n_exclaim = min(text.count("!"), EXCLAIM_MAX)
    if n_exclaim and total != 0:
        emphasis = n_exclaim * EXCLAIM_BOOST
        total += emphasis if total > 0 else -emphasis

    score = _normalize(total)
    denom = pos_sum + neg_sum
    pos_share = pos_sum / denom if denom else 0.0
    neg_share = neg_sum / denom if denom else 0.0

    if score >= pos_threshold:
        label = "positive"
    elif score <= neg_threshold:
        label = "negative"
    else:
        label = "neutral"

    return SentimentResult(label, round(score, 4),
                           round(pos_share, 4), round(neg_share, 4))


def label_from_rating(rating: float, max_rating: float = 5.0) -> str:
    """Map a star rating to a sentiment label (rating-first when available).

    On a 5-star scale this gives the conventional split: 4-5 positive,
    3 neutral, 1-2 negative.
    """
    frac = rating / max_rating
    if frac >= 0.7:
        return "positive"
    if frac <= 0.5:
        return "negative"
    return "neutral"
