"""Keyword search: find the articles that use the words of a question.

Search by meaning is weak on a short article: one line has little for the
embedding model to compare a whole question with. Words do better there, so the
search by words stands next to the search by meaning: the best match by words
takes the last place of a search (see ``retrieval.Retriever.search``).

The ranking is BM25, the standard one of keyword search: a word counts for more
when few articles use it, and an article does not gain without end from
repeating a word.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.normalize import normalize

# A word is a run of letters and digits, in Latin or Arabic letters. Everything
# else separates words: punctuation, the Arabic comma, brackets, slashes.
_WORD = re.compile(r"\w+")

# BM25: how fast an article stops gaining from repeating a word, and how much
# a long article is held back for being long.
K1 = 1.5
B = 0.75


def words(text: str) -> list[str]:
    """The words of a text, folded so that spelling variants compare equal."""
    return _WORD.findall(normalize(text, "match"))


class KeywordIndex:
    """The articles by their words."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.ids: list[str] = []
        self.sections: list[str] = []
        self._lengths: list[int] = []
        # For every word, the articles that use it and how often: (place in the index, count).
        self._uses: dict[str, list[tuple[int, int]]] = {}
        for place, chunk in enumerate(chunks):
            counts = Counter(words(chunk.text))
            self.ids.append(chunk.id)
            self.sections.append(chunk.section)
            self._lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self._uses.setdefault(word, []).append((place, count))
        lengths = self._lengths
        self._average_length = sum(lengths) / len(lengths) if lengths else 0.0

    def search(self, text: str, k: int, section: str | None = None) -> list[tuple[str, float]]:
        """The ``k`` articles that use the words of ``text`` best, as (id, score). An article
        that shares no word with ``text`` scores nothing and is left out."""
        scores: dict[int, float] = {}
        for word in dict.fromkeys(words(text)):
            for place, count in self._uses.get(word, ()):
                if section is None or self.sections[place] == section:
                    scores[place] = scores.get(place, 0.0) + self._weight(word, place, count)
        best = sorted(scores, key=lambda place: (-scores[place], place))[:k]
        return [(self.ids[place], scores[place]) for place in best]

    def _weight(self, word: str, place: int, count: int) -> float:
        """What the ``count`` uses of ``word`` in one article are worth (BM25)."""
        articles = len(self.ids)
        using = len(self._uses[word])
        # Rare words count for more. The form keeps the value positive for very common words.
        rare = math.log(1 + (articles - using + 0.5) / (using + 0.5))
        length = self._lengths[place] / self._average_length if self._average_length else 0.0
        return rare * count * (K1 + 1) / (count + K1 * (1 - B + B * length))
