"""Read official law PDFs.

Egyptian laws are published as PDFs, and their text layers differ in quality
from one publisher to the next. pypdfium2 reads them correctly where other
readers return joined glyph shapes or reversed digits. Two kinds of dirt remain
once the text is out:

* every page carries a running header (the gazette name and the page number);
* printed lines are stretched to align both margins, and the stretch can split
  a word, leaving "وفق ا" where the word is "وفقًا".
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable

import pypdfium2 as pdfium
from pydantic import BaseModel, Field

from egyptian_law_rag.articles import find_article_marker
from egyptian_law_rag.normalize import normalize

# A line must appear on this many pages to count as a running header or footer.
MIN_PAGES_FOR_RUNNING_LINE = 5
# Only lines this close to the top or bottom of a page can be running lines.
EDGE_LINES = 2

_DIGITS = re.compile(r"\d+")
# A list number such as "1-" is sometimes extracted with its dash in front: "-1".
_DASH_IN_FRONT = re.compile(r"^[-–](\d+|[^\W\d_])\s+", re.UNICODE)
_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)

# The definite article is always written joined to its word.
_DEFINITE_ARTICLE = "ال"
# How many times a word must occur intact in a document to serve as evidence.
_MIN_EVIDENCE = 2

# Stray letters that are always the last letter of the word before them.
_WORD_FINAL = frozenset("اةى")
# Stray letters that are always the first letter of the word after them.
_WORD_INITIAL = frozenset("أإآي")
# Words that a stray "ي" can complete: when the word before it plus "ي" is one
# of these ("الت" + "ي" = "التي"), the "ي" belongs to the word before it.
_ENDS_IN_YA = frozenset(
    {"التي", "الذي", "على", "في", "حتى", "اللذين", "اللواتي", "اللتيا", "بقي", "لدي"}
)


class PdfText(BaseModel):
    pages: int
    text: str
    removed_lines: list[str] = Field(description="running headers and footers that were dropped")
    rejoined_letters: int = Field(description="stray letters that were put back into their word")


def extract_pages(pdf_bytes: bytes) -> list[str]:
    """Return the text of each page, in order."""
    with pdfium.PdfDocument(pdf_bytes) as document:
        return [page.get_textpage().get_text_range() for page in document]


def clean_line(line: str) -> str:
    """Normalise one extracted line and put a list number's dash back after it."""
    return _DASH_IN_FRONT.sub(r"\1- ", normalize(line))


def _is_article_marker(line: str) -> bool:
    return find_article_marker(line) is not None


def strip_running_lines(
    page_lines: list[list[str]], is_protected: Callable[[str], bool] = _is_article_marker
) -> tuple[list[str], list[str]]:
    """Drop the headers and footers repeated at the top or bottom of the pages.

    A line counts as running when it recurs near the page edge on several
    pages. Digits are ignored when comparing, so that page numbers do not hide
    the repetition. Lines for which ``is_protected`` is true are never dropped;
    by default these are article markers, which also repeat near page edges.
    """
    counts: Counter[str] = Counter()
    for lines in page_lines:
        for key in {_running_key(line) for line in lines[:EDGE_LINES] + lines[-EDGE_LINES:]}:
            counts[key] += 1
    running = {key for key, count in counts.items() if count >= MIN_PAGES_FOR_RUNNING_LINE}

    kept: list[str] = []
    removed: list[str] = []
    for lines in page_lines:
        for line in lines:
            if not is_protected(line) and _running_key(line) in running:
                removed.append(line)
            else:
                kept.append(line)
    return kept, removed


def _running_key(line: str) -> str:
    """What a line looks like once its digits are gone, so "page 5" equals "page 6"."""
    return _DIGITS.sub("", normalize(line, "match")).strip() or "<number>"


def repair_broken_words(line: str, vocabulary: Counter | None = None) -> tuple[str, int]:
    """Rejoin letters that a stretched line split off from their word.

    Return the repaired line and how many letters were rejoined.

    The first rules are fixed. They come from measuring the official Labour Law
    PDF: a stray "ا", "ة" or "ى" is the end of the word before it, a stray "ي"
    or "أ" is the start of the word after it, and "ال" joins the word after it.

    Any other stray letter is settled by ``vocabulary``, the words of the same
    document: it joins whichever neighbour forms a word that occurs there.
    Without a vocabulary such a letter is left as it is.
    """
    tokens = line.split()
    rejoined = _apply_fixed_rules(tokens)
    if vocabulary is not None:
        rejoined += _settle_by_vocabulary(tokens, vocabulary)
    return " ".join(tokens), rejoined


def build_vocabulary(lines: list[str]) -> Counter:
    """Count the intact words of a document, to be used as evidence later."""
    return Counter(token for line in lines for token in line.split() if len(token) >= 3)


def _apply_fixed_rules(tokens: list[str]) -> int:
    kept: list[str] = []
    rejoined = 0
    for token in tokens:
        if not kept:
            kept.append(token)
        elif token in _WORD_FINAL or (token == "ي" and kept[-1] + "ي" in _ENDS_IN_YA):
            kept[-1] += token
            rejoined += 1
        elif kept[-1] in _WORD_INITIAL or kept[-1] == _DEFINITE_ARTICLE:
            kept[-1] += token
            rejoined += 1
        else:
            kept.append(token)
    tokens[:] = kept
    return rejoined


def _settle_by_vocabulary(tokens: list[str], vocabulary: Counter) -> int:
    """Join each remaining stray letter to the neighbour that forms a known word."""
    rejoined = 0
    index = 0
    while index < len(tokens):
        token = tokens[index]
        is_stray = len(token) == 1 and _LETTER.match(token) and token != "و"
        if not is_stray:
            index += 1
            continue
        before = tokens[index - 1] + token if index else None
        after = token + tokens[index + 1] if index + 1 < len(tokens) else None
        evidence = {word: vocabulary[word] for word in (before, after) if word}
        best = max(evidence, key=evidence.get) if evidence else None
        if best is None or evidence[best] < _MIN_EVIDENCE:
            index += 1
            continue
        if best == before:
            tokens[index - 1] = before
        else:
            tokens[index + 1] = after
        del tokens[index]
        rejoined += 1
    return rejoined


def pdf_to_text(
    pdf_bytes: bytes, is_protected: Callable[[str], bool] = _is_article_marker
) -> PdfText:
    """Extract the text of a PDF and clean it enough for the article splitter."""
    pages = extract_pages(pdf_bytes)
    page_lines = [[clean_line(line) for line in page.split("\n") if line.strip()] for page in pages]
    lines, removed = strip_running_lines(page_lines, is_protected)

    first_pass = [repair_broken_words(line) for line in lines]
    vocabulary = build_vocabulary([line for line, _ in first_pass])
    second_pass = [repair_broken_words(line, vocabulary) for line, _ in first_pass]
    return PdfText(
        pages=len(pages),
        text="\n".join(line for line, _ in second_pass),
        removed_lines=sorted(set(removed)),
        rejoined_letters=sum(count for _, count in first_pass)
        + sum(count for _, count in second_pass),
    )
