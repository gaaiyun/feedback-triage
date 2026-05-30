"""Aspect detection for product feedback.

An *aspect* is a recurring facet of a product that users comment on
(performance, pricing, UI, ...). Each aspect is defined by a set of trigger
keywords. Detection is keyword membership over the tokenized text, which is
fast, transparent and language-portable for the common English feedback case.

Aspect labels are intentionally coarse so per-aspect sentiment stays
interpretable. For finer, data-driven groupings use the topic clustering
module instead.
"""

from __future__ import annotations

from .lexicon import tokenize

# aspect name -> trigger keywords (lower-cased, matched on whole tokens)
ASPECT_KEYWORDS: dict[str, frozenset[str]] = {
    "performance": frozenset({
        "slow", "fast", "lag", "laggy", "speed", "performance", "freeze",
        "freezes", "frozen", "crash", "crashes", "crashed", "crashing",
        "loading", "load", "responsive", "snappy", "stutter", "battery",
    }),
    "reliability": frozenset({
        "bug", "bugs", "buggy", "glitch", "glitchy", "broken", "error",
        "errors", "stable", "unstable", "reliable", "unreliable", "fail",
        "fails", "failed", "failure", "works", "working",
    }),
    "ui_ux": frozenset({
        "ui", "ux", "design", "interface", "layout", "intuitive",
        "confusing", "cluttered", "clean", "ugly", "beautiful", "navigation",
        "navigate", "menu", "button", "buttons", "screen", "dark", "theme",
    }),
    "pricing": frozenset({
        "price", "pricing", "expensive", "cheap", "cost", "overpriced",
        "subscription", "subscribe", "paywall", "premium", "refund", "free",
        "trial", "money", "worth", "value", "billing", "charged",
    }),
    "support": frozenset({
        "support", "help", "customer", "service", "response", "reply",
        "email", "ticket", "agent", "contact", "unhelpful", "ignored",
    }),
    "features": frozenset({
        "feature", "features", "functionality", "option", "options",
        "missing", "lacks", "lacking", "add", "needs", "wish", "request",
        "update", "integration", "export", "import", "sync",
    }),
    "ads": frozenset({
        "ad", "ads", "advertisement", "advertising", "popup", "popups",
        "intrusive", "spam",
    }),
    "login_account": frozenset({
        "login", "log", "signin", "sign", "account", "password", "register",
        "registration", "authentication", "otp", "verification", "locked",
    }),
}


def detect_aspects(text: str) -> list[str]:
    """Return the sorted list of aspects mentioned in ``text``."""
    if not text:
        return []
    tokens = set(tokenize(text.lower()))
    found = [name for name, kws in ASPECT_KEYWORDS.items() if tokens & kws]
    return sorted(found)


def aspect_names() -> list[str]:
    """All known aspect names, in a stable order."""
    return list(ASPECT_KEYWORDS.keys())
