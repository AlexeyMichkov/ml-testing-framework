"""Text preprocessing utilities for the mock ML service."""

from __future__ import annotations

import re
import unicodedata

MIN_TEXT_LENGTH = 1
MAX_TEXT_LENGTH = 1000

# Whitespace collapsing (Python re with str patterns is Unicode-aware).
_WHITESPACE_RE = re.compile(r"\s+", flags=re.UNICODE)


def clean_text(text: str) -> str:
    """Normalize raw input text for category matching.

    Steps:
      - ``None`` -> ``""``; non-string values are converted to ``str``
      - strip leading/trailing whitespace
      - lowercase
      - normalize Russian letter ``ё`` -> ``е``
      - replace punctuation with spaces
      - collapse repeated whitespace into a single space

    Returns a normalized string (possibly empty).
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    text = text.strip().lower()
    text = text.replace("ё", "е")

    # Remove punctuation (Unicode category P*) and currency symbols (Sc, e.g. "$"),
    # replacing them with a space. Letters, digits, emoji and other symbols (So/Sm/Sk)
    # are preserved. This lets punctuation-only text clean to "" while emoji-only
    # text (e.g. "🤒🤕") stays non-empty.
    normalized_chars = []
    for char in text:
        category = unicodedata.category(char)
        if category.startswith("P") or category == "Sc":
            normalized_chars.append(" ")
        else:
            normalized_chars.append(char)
    text = "".join(normalized_chars)

    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def validate_input(text: str, max_length: int = MAX_TEXT_LENGTH) -> bool:
    """Validate raw input text.

    Returns ``True`` when ``text`` is a string whose stripped length is within
    ``[MIN_TEXT_LENGTH, max_length]`` and which is not empty after cleaning.
    Returns ``False`` otherwise (empty string, whitespace-only, punctuation-only,
    too long, or not a string).

    Note: *missing* ``text`` (absent key / ``null``) is handled by the FastAPI
    request schema (HTTP 422); this function covers *present but empty* input.
    """
    if not isinstance(text, str):
        return False

    stripped = text.strip()
    if not stripped:
        return False
    if len(stripped) < MIN_TEXT_LENGTH:
        return False
    if len(text) > max_length:
        return False
    # Reject input that becomes empty after cleaning (e.g. only punctuation).
    if not clean_text(text):
        return False

    return True
