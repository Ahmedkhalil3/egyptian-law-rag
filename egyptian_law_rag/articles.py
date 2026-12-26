"""Split the wikitext of a law into its numbered articles.

Wikisource marks articles in two ways, and one law can use both:

* as a heading of its own:  ``=== المادة ١٦ ===``
* at the start of a line:   ``; مادة 16:``  or  ``مادة (16)``

Numbers are written with Arabic-Indic digits, ASCII digits or ordinal words
(``المادة الرابعة عشرة``).  A code published together with a short issuing
law numbers its articles from 1 twice, so the two are kept apart as the
``issuance`` part and the ``annexed`` part.
"""

from __future__ import annotations

import html
import re
from typing import NamedTuple

from pydantic import BaseModel, Field

from egyptian_law_rag.normalize import DIGITS_TO_ASCII, normalize
from egyptian_law_rag.ordinals import ordinal_to_int


class Article(BaseModel):
    part: str = Field(
        description="'main', or 'issuance' / 'annexed' when a law numbers its articles twice"
    )
    number: int
    label: str = Field(description="the number as written in the source, e.g. 'الأولى' or '١٦'")
    context: list[str] = Field(
        default_factory=list, description="headings above the article, outermost first"
    )
    note: str = Field(default="", description="annotation next to the number, e.g. '(ملغاة)'")
    text: str = ""


class LawParse(BaseModel):
    articles: list[Article]
    preamble: str = Field(default="", description="text before the first article")
    stopped_at: str = Field(default="", description="heading where the law's own text ended")
    problems: list[str] = Field(
        default_factory=list, description="anything that looks wrong and needs a human look"
    )


class _Found(NamedTuple):
    """An article marker found in the page, with the lines that belong to it."""

    number: int
    label: str
    note: str
    context: list[str]
    line_no: int
    lines: list[str]
    bare: bool  # nothing follows the number on its line but punctuation
    raw: str = ""  # the line as it was written, kept in case the marker is not trusted


# What can precede "المادة" on a line, the word, then the number: Arabic-Indic,
# extended Arabic-Indic or ASCII digits, or one or two ordinal words, optionally
# wrapped in brackets: "( المادة الأولى )" or "مادة (113) :".
_MARKER = re.compile(
    r"^[\s;:*#\"'()]*"
    r"(?:المادة|مادة)\s*"
    r"[\(\[]?\s*"
    r"(?:(?P<num>[٠-٩۰-۹0-9]{1,4})|(?P<ord>[^\s:.\)\]]{1,8}(?:\s+[^\s:.\)\]]{1,8})?))"
    r"\s*[\)\]]?"
    r"(?P<tail>.*)$"
)

# A line that is only a category or interwiki link.
_SKIP_LINE = re.compile(r"^\[\[(?:تصنيف|Category|en|ملف|File|Media|ميديا):[^\]]*\]\]\s*$")

# A page separator such as "مواد القانون" in a <big> element; not law text.
_BIG_LABEL = re.compile(r"^['\"]*<big>.*</big>\s*['\"]*$")

_REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.S)
_TEMPLATE = re.compile(r"\{\{\s*([^|{}\s]+)[^{}]*\}\}", re.S)
_WIKI_LINK = re.compile(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]")
_EXT_LINK = re.compile(r"\[https?://\S+\s+([^\]]+)\]")
_BARE_URL_LINK = re.compile(r"\[https?://\S+\]")
_LINE_BREAK = re.compile(r"<br\s*/?>", re.I)
_TAG = re.compile(r"<[^>]+>")
_BOLD = re.compile("'{2,}")

# Templates that wrap law text: keep the content, drop the template.
_UNWRAP_TEMPLATES = {"حن"}

# Headings after which the law's own text has ended, or that carry no structure.
_STOP_HEADINGS = {
    "مصدر",
    "المصدر",
    "مراجع",
    "المراجع",
    "مصادر",
    "المصادر",
    "وصلات خارجية",
    "روابط خارجية",
    "انظر ايضا",
    "اقرأ ايضا",
    "source",
    "references",
    "external links",
}
_IGNORED_HEADINGS = {"نص القانون"}

# In plain text (PDFs) chapter titles are ordinary lines such as "الباب الثالث".
# The word gives the level, and the next word must be an ordinal.
_STRUCTURE_WORDS = {"كتاب": 1, "جزء": 1, "باب": 2, "قسم": 2, "فصل": 3, "فرع": 4}

_MAX_NOTE_LENGTH = 40
_MAX_SUBTITLE_LENGTH = 80
_MAX_STRUCTURE_TITLE_LENGTH = 60


def clean_wikitext(text: str) -> str:
    """Turn a piece of wikitext into plain, lightly normalised text."""
    text = _REF.sub(" ", text)
    text = _TEMPLATE.sub(_replace_template, text)
    text = _WIKI_LINK.sub(r"\1", text)
    text = _EXT_LINK.sub(r"\1", text)
    text = _BARE_URL_LINK.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _BOLD.sub("", text)
    return normalize(html.unescape(text), "light")


def _replace_template(match: re.Match[str]) -> str:
    name, _, content = match.group(0)[2:-2].partition("|")
    if name.strip() in _UNWRAP_TEMPLATES and content.strip():
        return f" {content.strip()} "
    return " "


def _heading(line: str) -> tuple[int, str] | None:
    """Return ``(level, title)`` if ``line`` is a heading, else ``None``."""
    if not line.startswith("=") or not line.endswith("=") or set(line) == {"="}:
        return None
    level = len(line) - len(line.lstrip("="))
    return level, line.strip("=").strip()


def _clean_heading(title: str) -> str:
    title = _LINE_BREAK.sub(" ", title)
    return normalize(html.unescape(_BOLD.sub("", _TAG.sub(" ", title))), "light")


def find_article_marker(text: str) -> tuple[int, str, str] | None:
    """Return ``(number, label, rest_of_line)`` if ``text`` starts with an article marker."""
    match = _MARKER.match(text)
    if not match:
        return None
    digits, ordinal = match.group("num"), match.group("ord")
    number = int(digits.translate(DIGITS_TO_ASCII)) if digits else ordinal_to_int(ordinal)
    if number is None:
        return None
    return number, (digits or ordinal).strip(), match.group("tail").strip()


def _is_stop(title: str, stop_at: str) -> bool:
    if normalize(title, "match").rstrip(":") in _STOP_HEADINGS:
        return True
    return bool(stop_at) and re.search(stop_at, title) is not None


def _structure_level(line: str) -> int | None:
    """Return the heading level of a plain-text chapter title such as "الباب الثالث"."""
    if len(line) > _MAX_STRUCTURE_TITLE_LENGTH:
        return None
    words = normalize(line, "match").split()
    if len(words) < 2:
        return None
    level = _STRUCTURE_WORDS.get(words[0].removeprefix("ال"))
    if level is None or ordinal_to_int(words[1]) is None:
        return None
    return level


def _group_into_parts(found: list[_Found], problems: list[str]) -> list[list[_Found]]:
    """Decide which markers really start an article, and group them into parts.

    The numbering starts over at article 1 when a short issuing law is followed
    by the code it enacts.

    In a PDF a wrapped sentence can begin a line with "المادة (143) من هذا
    القانون", which looks exactly like a marker. Where markers normally stand
    alone on their line, a marker that carries running text is only trusted
    when it continues the numbering exactly and no stand-alone marker claims
    the same number. A marker that is not trusted is kept as part of the
    article before it and reported.
    """
    stand_alone = [item for item in found if item.bare]
    mostly_bare = len(stand_alone) >= 0.5 * len(found)
    stand_alone_numbers = {item.number for item in stand_alone}

    parts: list[list[_Found]] = []
    ignored: list[int] = []
    for item in found:
        previous = parts[-1][-1].number if parts else None
        trusted = (
            previous is None
            or not mostly_bare
            or item.bare
            or (item.number not in stand_alone_numbers and item.number == previous + 1)
        )
        if not trusted:
            parts[-1][-1].lines.append(item.raw)
            ignored.append(item.line_no)
        elif item.number == 1 or not parts:
            parts.append([item])
        else:
            parts[-1].append(item)

    if ignored:
        numbers = ", ".join(str(number) for number in ignored)
        if len(ignored) == 1:
            problems.append(f"ignored 1 marker that looks like a cross-reference (line {numbers})")
        else:
            problems.append(
                f"ignored {len(ignored)} markers that look like cross-references (lines {numbers})"
            )
    return parts


def _name_parts(parts: list[list[_Found]], problems: list[str]) -> list[str]:
    if len(parts) == 1:
        return ["main"]
    if len(parts[0]) > 15:
        problems.append(f"first part holds {len(parts[0])} articles; expected a short issuing law")
    if len(parts) > 2:
        problems.append(f"numbering restarts {len(parts)} times; expected at most 2")
    return ["issuance", "annexed"] + [f"appendix-{i}" for i in range(1, len(parts) - 1)]


def _ranges(numbers: list[int]) -> str:
    """Format ``[1, 2, 3, 7]`` as ``1-3, 7``."""
    groups: list[str] = []
    for number in numbers:
        if groups and _last_number(groups[-1]) == number - 1:
            start, _, end = groups[-1].partition("-")
            groups[-1] = f"{start}-{number}"
        else:
            groups.append(str(number))
    return ", ".join(groups)


def _last_number(group: str) -> int:
    return int(group.rpartition("-")[2])


def _check_sequence(part: str, items: list[_Found], problems: list[str]) -> None:
    """Report articles that are missing, repeated or out of order inside one part."""
    seen: set[int] = set()
    highest = 0
    for item in items:
        if item.number in seen:
            problems.append(
                f"{part}: article {item.number} appears more than once (line {item.line_no})"
            )
        if item.number < highest:
            problems.append(
                f"{part}: article {item.number} comes after article {highest} (line {item.line_no})"
            )
        seen.add(item.number)
        highest = max(highest, item.number)
    missing = sorted(set(range(1, highest + 1)) - seen)
    if missing:
        problems.append(f"{part}: missing articles {_ranges(missing)}")


def split_articles(wikitext: str, stop_at: str = "") -> LawParse:
    """Split the wikitext of one law into articles.

    ``stop_at`` is a regular expression; parsing stops at the first heading
    that matches it, which is how appended material such as ministerial
    decrees is kept out of the law.
    """
    problems: list[str] = []
    structure: dict[int, str] = {}  # heading level -> title of the current book/part/chapter
    found: list[_Found] = []
    current: _Found | None = None
    preamble: list[str] = []
    after_heading = False  # the next short text line is the title of that heading
    stopped_at = ""

    for line_no, raw_line in enumerate(wikitext.split("\n"), start=1):
        line = raw_line.strip()
        if not line or _SKIP_LINE.match(line) or _BIG_LABEL.match(line):
            continue

        heading = _heading(line)
        if heading:
            level, title = heading
            marker = find_article_marker(title)
            if marker and len(marker[2]) <= _MAX_NOTE_LENGTH:
                number, label, note = marker
                current = _Found(
                    number,
                    label,
                    note,
                    [structure[k] for k in sorted(structure)],
                    line_no,
                    [],
                    True,
                )
                found.append(current)
                after_heading = False
            elif _is_stop(title, stop_at):
                stopped_at = _clean_heading(title)
                break
            elif normalize(title, "match") not in _IGNORED_HEADINGS:
                structure = {lvl: text for lvl, text in structure.items() if lvl < level}
                structure[level] = _clean_heading(title)
                after_heading = True
            continue

        marker = find_article_marker(line)
        if marker:
            number, label, rest = marker
            body = rest.lstrip(" :.-)")
            current = _Found(
                number,
                label,
                "",
                [structure[k] for k in sorted(structure)],
                line_no,
                [body],
                not body,
                line,
            )
            found.append(current)
            after_heading = False
            continue

        level = _structure_level(line)
        if level is not None:
            # Plain text such as a PDF has no "= =" around chapter titles.
            structure = {lvl: text for lvl, text in structure.items() if lvl < level}
            structure[level] = _clean_heading(line)
            after_heading = True
            continue

        if current is None:
            preamble.append(line)
        elif after_heading and len(line) <= _MAX_SUBTITLE_LENGTH:
            # Wikisource sometimes puts the title of a part on the line after its heading.
            deepest = max(structure)
            structure[deepest] = f"{structure[deepest]}: {_clean_heading(line)}"
        else:
            current.lines.append(line)
        after_heading = False

    parts = _group_into_parts(found, problems)
    names = _name_parts(parts, problems)
    articles: list[Article] = []
    for name, items in zip(names, parts, strict=True):
        _check_sequence(name, items, problems)
        for item in items:
            text = clean_wikitext(" ".join(item.lines))
            if not text:
                problems.append(f"{name}: article {item.number} has no text (line {item.line_no})")
            articles.append(
                Article(
                    part=name,
                    number=item.number,
                    label=item.label,
                    context=list(item.context),
                    note=item.note,
                    text=text,
                )
            )

    return LawParse(
        articles=articles,
        preamble=clean_wikitext(" ".join(preamble)),
        stopped_at=stopped_at,
        problems=problems,
    )
