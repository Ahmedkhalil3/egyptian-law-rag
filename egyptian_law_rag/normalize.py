"""Text normalisation for Arabic legal text.

Two levels are provided:

``light``
    Safe for text that a model or a user will read. It removes characters that
    carry no meaning (diacritics, tatweel, zero-width and bidi controls),
    unifies digit shapes and presentation forms, and collapses whitespace.

``match``
    Used only to compare words, for keyword matching and keyword search. On
    top of ``light`` it folds letters that are spelling variants of each other,
    so "أن" and "ان", or "مادة" and "ماده", compare equal.
"""

from __future__ import annotations

import re
import unicodedata

# Arabic-Indic digits (used in Egypt) and extended Arabic-Indic digits -> ASCII.
DIGITS_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Letters folded only for matching. Each maps one letter to one letter.
_LETTER_FOLD = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ة": "ه",
        "ى": "ي",
        "ئ": "ي",
        "ؤ": "و",
    }
)

# Soft hyphen, zero-width and bidi control characters, byte-order mark.
_INVISIBLE = re.compile(r"[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")

# Some PDFs encode a space or a stretch mark as a glyph in a private-use area.
_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")

TATWEEL = "\u0640"


def normalize(text: str, level: str = "light") -> str:
    """Normalise ``text`` at ``level``, which is ``"light"`` or ``"match"``."""
    if level not in ("light", "match"):
        raise ValueError(f"unknown normalisation level: {level!r}")

    # NFKC turns presentation forms and ligatures into plain letters.
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch) and ch != TATWEEL)
    text = _PRIVATE_USE.sub(" ", text)
    text = _INVISIBLE.sub("", text.translate(DIGITS_TO_ASCII))
    if level == "match":
        text = text.translate(_LETTER_FOLD).casefold()
    return " ".join(text.split())
