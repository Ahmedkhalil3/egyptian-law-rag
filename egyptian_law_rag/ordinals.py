"""Convert the Arabic ordinal words used for article numbers into integers.

The first articles of a law are usually numbered with words rather than
digits: "المادة الأولى", "المادة السابعة", "المادة الحادية عشرة",
"المادة الثانية والعشرون".
"""

from __future__ import annotations

from egyptian_law_rag.normalize import normalize

# Masculine and feminine forms collapse to the same stem after normalisation,
# except "الأولى" and "إحدى", whose feminine ends in an alef maqsura.
_UNITS = {
    "اول": 1,
    "اولي": 1,
    "حادي": 1,
    "احد": 1,
    "احدي": 1,
    "ثاني": 2,
    "ثالث": 3,
    "رابع": 4,
    "خامس": 5,
    "سادس": 6,
    "سابع": 7,
    "ثامن": 8,
    "تاسع": 9,
    "عاشر": 10,
}

_TENS = {
    "عشر": 10,
    "عشرون": 20,
    "ثلاثون": 30,
    "اربعون": 40,
    "خمسون": 50,
    "ستون": 60,
    "سبعون": 70,
    "ثمانون": 80,
    "تسعون": 90,
}

_HUNDREDS = {"مئ": 100, "مائ": 100, "مي": 100}


def _stem(word: str, drop_conjunction: bool = False) -> str:
    """Reduce a word to the stem used in the tables above."""
    if drop_conjunction and word.startswith("و"):
        word = word[1:]
    return word.removeprefix("ال").removesuffix("ه")


def ordinal_to_int(words: str) -> int | None:
    """Return the number of an ordinal such as "الحادية عشرة" (11), or None."""
    # A stand-alone "و" ("and") between two words is not a number word.
    tokens = [token for token in normalize(words, "match").split() if token != "و"]
    if not tokens or len(tokens) > 2:
        return None

    first = _stem(tokens[0])
    if len(tokens) == 1:
        if first in _UNITS:
            return _UNITS[first]
        if first in _TENS:
            return _TENS[first]
        return _HUNDREDS.get(first)

    second = _stem(tokens[1], drop_conjunction=True)
    if second == "عشر":  # 11-19: unit + "عشرة"
        unit = _UNITS.get(first, 0)
        return 10 + unit if 1 <= unit <= 9 else None
    if second in _TENS:  # 21-29, 31-39, ...: unit + "و" + ten
        unit = _UNITS.get(first)
        return _TENS[second] + unit if unit is not None else None
    return None
