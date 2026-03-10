from __future__ import annotations

import re
from typing import Iterable, List, Set


_BUILTIN_STOPWORDS: Set[str] = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
    "you",
    "your",
}


def _get_stopwords() -> Set[str]:
    """Return a set of English stopwords.

    Uses NLTK stopwords if available. Falls back to a small built-in list.

    Note: this function intentionally does NOT auto-download NLTK corpora, to keep
    training/prediction scripts reliable in offline or restricted environments.
    """

    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        return set(_BUILTIN_STOPWORDS)


_STOPWORDS = _get_stopwords()


def normalize_text(text: str) -> str:
    """Basic cleaning: lowercase, keep letters/spaces, collapse whitespace."""

    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Tokenize on whitespace after normalization."""

    cleaned = normalize_text(text)
    if not cleaned:
        return []
    return cleaned.split()


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if t not in _STOPWORDS]


def preprocess_message(text: str) -> str:
    tokens = remove_stopwords(tokenize(text))
    return " ".join(tokens)
