"""The test set: questions with the article that a correct answer must cite.

Every base question exists in three languages, so that the same fact is asked in
English, in formal Arabic and in Egyptian Arabic. Part of the set is kept back as
an exam: it is used to measure the finished system and never to tune it.

    uv run python -m egyptian_law_rag.testset              # check it, and show it on a page
    uv run python -m egyptian_law_rag.testset --no-open    # the same, without the browser

The page is there because a terminal shows Arabic badly, and because the wording
of the questions is what a native speaker has to review.
"""

from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from egyptian_law_rag import report
from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.config import DATA_DIR, DATASET_FILE

TESTS_FILE = DATA_DIR / "evaluation" / "tests.jsonl"
SPLIT_FILE = DATA_DIR / "evaluation" / "split.json"
REVIEW_PAGE = DATA_DIR / "last_tests.html"

Language = Literal["en", "ar", "ar-eg"]
Category = Literal["fact", "number", "multi", "temporal", "unanswerable"]

LANGUAGES: tuple[Language, ...] = ("en", "ar", "ar-eg")
CATEGORIES: tuple[Category, ...] = ("fact", "number", "multi", "temporal", "unanswerable")
SIDES = ("dev", "test")

# How many articles a correct answer cites, by kind of question.
_GOLD_RANGE: dict[Category, tuple[int, int | None]] = {
    "fact": (1, 1),
    "number": (1, 1),
    "multi": (2, None),
    "temporal": (1, None),
    "unanswerable": (0, 0),
}


class Question(BaseModel):
    id: str
    # The question without its language; the three variants share it.
    base: str
    language: Language
    category: Category
    question: str = Field(min_length=1)
    # The articles a correct answer must cite.
    gold: list[str] = Field(default_factory=list)
    # Laws that must not be presented as the law in force.
    forbidden_laws: list[str] = Field(default_factory=list)
    # What a correct answer has to say.
    expected: str = ""


def load_tests(path: Path = TESTS_FILE) -> list[Question]:
    """Read the set. A line that is not a test case stops everything, with its number."""
    tests: list[Question] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            tests.append(Question.model_validate_json(line))
        except ValidationError as error:
            raise ValueError(f"{path.name}, line {number}, is not a test case:\n{error}") from None
    return tests


def load_split(path: Path = SPLIT_FILE) -> dict[str, str]:
    """For every base question, whether it is kept for tuning ("dev") or for the exam ("test")."""
    data = json.loads(path.read_text(encoding="utf-8"))
    sides: dict[str, str] = {}
    for side in SIDES:
        for base in data[side]:
            if base in sides:
                raise ValueError(f"{path.name}: {base!r} is in both sides")
            sides[base] = side
    return sides


def split_tests(
    tests: list[Question], split: dict[str, str] | None = None
) -> tuple[list[Question], list[Question]]:
    """The questions for tuning, then the questions of the exam."""
    sides = split if split is not None else load_split()
    return (
        [test for test in tests if sides.get(test.base) == "dev"],
        [test for test in tests if sides.get(test.base) == "test"],
    )


def base_questions(tests: list[Question]) -> list[str]:
    """The base questions, in the order they first appear."""
    return list(dict.fromkeys(test.base for test in tests))


def _wrong_gold_count(category: Category, count: int) -> bool:
    """A fact is in one article, a multi-article question in several, and a question that
    cannot be answered in none. An upper bound of None means there is none."""
    low, high = _GOLD_RANGE[category]
    return count < low or (high is not None and count > high)


def check(
    tests: list[Question],
    chunks: list[Chunk] | None = None,
    split: dict[str, str] | None = None,
) -> list[str]:
    """Problems found in the set, as readable sentences. An empty list means it is sound."""
    problems: list[str] = []
    if chunks is None:
        chunks = load_chunks() if DATASET_FILE.exists() else []
    known = {chunk.id: chunk for chunk in chunks}

    ids = Counter(test.id for test in tests)
    problems += [f"id {name!r} is used {count} times" for name, count in ids.items() if count > 1]
    questions = Counter(" ".join(test.question.split()).casefold() for test in tests)
    repeated = [name for name, count in questions.items() if count > 1]
    if repeated:
        problems.append(f"the same question is asked twice: {repeated[0][:60]!r}")

    for test in tests:
        if test.id != f"{test.base}:{test.language}":
            problems.append(f"{test.id}: the id should be {test.base}:{test.language}")
        if _wrong_gold_count(test.category, len(test.gold)):
            kind, count = test.category, len(test.gold)
            problems.append(f"{test.id}: a question of kind {kind} cites {count} articles")
        if len(test.gold) > 1 and len(set(test.gold)) < len(test.gold):
            problems.append(f"{test.id}: cites the same article twice")
        if test.category != "unanswerable" and not test.expected:
            problems.append(f"{test.id}: says what a correct answer has to say")
        for article in test.gold:
            if known and article not in known:
                problems.append(f"{test.id}: there is no article {article} in the dataset")
        gold_laws = {article.split("/")[0] for article in test.gold}
        for law in test.forbidden_laws:
            if law in gold_laws:
                problems.append(f"{test.id}: forbids {law}, which it also cites")
            if known and law not in {chunk.law_id for chunk in known.values()}:
                problems.append(f"{test.id}: forbids {law}, which is not a law in the dataset")

    for base in base_questions(tests):
        languages = sorted(test.language for test in tests if test.base == base)
        if languages != sorted(LANGUAGES):
            problems.append(f"{base}: exists in {languages}, not in all three languages")

    if split is not None:
        bases = set(base_questions(tests))
        for base in sorted(bases - set(split)):
            problems.append(f"{base}: is in neither side of the split")
        for base in sorted(set(split) - bases):
            problems.append(f"{split[base]} side: {base} is not a question in the set")
        if not any(side == "test" for side in split.values()):
            problems.append("the exam side of the split is empty")

    cited_sections = {
        known[article].section for test in tests for article in test.gold if article in known
    }
    missing = {chunk.section for chunk in known.values()} - cited_sections
    for section in sorted(missing):
        problems.append(f"no question cites an article of the section {section}")
    return problems


def summary(tests: list[Question]) -> dict[Category, dict[Language, int]]:
    """How many questions there are of each kind, in each language."""
    counted: dict[Category, dict[Language, int]] = {}
    for test in tests:
        counted.setdefault(test.category, {})
        counted[test.category][test.language] = counted[test.category].get(test.language, 0) + 1
    return counted


# ------------------------------------------------------------- the review page

# What the page shows that no other page does: a question in each language, each
# with a label in front of it, and the articles it cites closed until asked for.
_REVIEW_CSS = """
.law-question { font-size: 1.05rem; margin: 0.35rem 0; }
.law-label { margin-inline: 0 0.5rem; }
.law-card details { margin-top: 0.6rem; }
"""

# How each language is named on the page, and which way it reads.
_LABEL: dict[Language, str] = {"en": "English", "ar": "فصحى", "ar-eg": "مصري"}
_DIRECTION: dict[Language, str] = {"en": "ltr", "ar": "rtl", "ar-eg": "rtl"}

_CARD = """<article class="law-card">
<div class="law-latin law-line">#{number} &middot; {category} &middot; {side} &middot; {base}</div>
{questions}
<div class="law-latin law-line">{expected}</div>
{forbidden}
{sources}
</article>"""

_QUESTION = (
    '<p class="law-question" dir="{direction}">'
    '<span class="law-badge law-label">{label}</span>{question}</p>'
)

_SOURCE = """<details><summary class="law-latin">{citation_en}</summary>
<div>{citation_ar}</div>
<p>{text}</p>
<a href="{url}">افتح المادة في مصدرها</a></details>"""


def review_page(tests: list[Question], split: dict[str, str], chunks: list[Chunk]) -> str:
    """A page to read the whole set on: each base question in its three languages, what a
    correct answer has to say, and the articles it has to cite."""
    known = {chunk.id: chunk for chunk in chunks}
    laws = {chunk.law_id: chunk for chunk in chunks}
    cards = [
        _card(number, [test for test in tests if test.base == base], split.get(base), known, laws)
        for number, base in enumerate(base_questions(tests), start=1)
    ]
    intro = (
        f'<p class="law-latin law-line">{len(cards)} base questions, each asked in English, in '
        "formal Arabic and in Egyptian Arabic. The wording is what needs a native speaker's eye. "
        "Under each question is what a correct answer has to say, and the articles it has to cite."
        "</p>"
        '<p class="law-latin law-line">dev = may be used while improving the system. '
        "exam = kept back, for the final measurement only.</p>"
    )
    return report.page("مراجعة مجموعة الاختبار", intro + "".join(cards), css=_REVIEW_CSS)


def _card(
    number: int,
    variants: list[Question],
    side: str | None,
    known: dict[str, Chunk],
    laws: dict[str, Chunk],
) -> str:
    """One base question and its three languages. They share everything but the wording."""
    first = variants[0]
    questions = "".join(
        _QUESTION.format(
            direction=_DIRECTION[test.language],
            label=_LABEL[test.language],
            question=html.escape(test.question),
        )
        for test in sorted(variants, key=lambda test: LANGUAGES.index(test.language))
    )
    if first.category == "unanswerable":
        expected = "A correct answer says that the law does not cover this, and cites nothing."
    else:
        expected = f"A correct answer says: {html.escape(first.expected)}"
    forbidden = "".join(
        '<div class="law-latin law-line">It must not cite '
        f"{html.escape(_law_name(law, laws))} as the law in force.</div>"
        for law in first.forbidden_laws
    )
    sources = ""
    if first.gold:
        sources = '<div class="law-line law-latin">Articles a correct answer must cite:</div>'
        sources += "".join(_source(article, known) for article in first.gold)
    return _CARD.format(
        number=number,
        category=first.category,
        side=side or "no side",
        base=html.escape(first.base),
        questions=questions,
        expected=expected,
        forbidden=forbidden,
        sources=sources,
    )


def _law_name(law_id: str, laws: dict[str, Chunk]) -> str:
    """A law as it is named in English, taken from any article of it; its id when there is none."""
    chunk = laws.get(law_id)
    if chunk is None:
        return law_id
    number = f" No. {chunk.law_number} of {chunk.law_year}" if chunk.law_number is not None else ""
    return f"{chunk.law_title_en}{number}"


def _source(article: str, known: dict[str, Chunk]) -> str:
    """An article to cite, closed: its English citation shows, and the text waits to be opened."""
    chunk = known.get(article)
    if chunk is None:
        # The dataset was not built, or it names an article that is not there.
        return f'<details><summary class="law-latin">{html.escape(article)}</summary></details>'
    return _SOURCE.format(
        citation_en=html.escape(chunk.citation_en),
        citation_ar=html.escape(chunk.citation_ar),
        text=html.escape(chunk.text),
        url=html.escape(chunk.url, quote=True),
    )


def main(argv: list[str] | None = None) -> None:
    """Check the set, show its state, and write it to a page where it can be read."""
    parser = argparse.ArgumentParser(description="Check the test set and show it on a page.")
    parser.add_argument("--no-open", action="store_true", help="write the page but do not open it")
    args = parser.parse_args(argv)

    tests = load_tests()
    split = load_split()
    chunks = load_chunks() if DATASET_FILE.exists() else []
    problems = check(tests, chunks, split)
    dev, exam = split_tests(tests, split)
    print(f"{len(tests)} questions, from {len(base_questions(tests))} base questions.")
    print(f"For tuning: {len(dev)}. Exam: {len(exam)}.\n")
    print(f"{'kind':<13}" + "".join(f"{language:>8}" for language in LANGUAGES))
    counted = summary(tests)
    for category in CATEGORIES:
        row = counted.get(category, {})
        print(f"{category:<13}" + "".join(f"{row.get(language, 0):>8}" for language in LANGUAGES))

    page = report.write_page(review_page(tests, split, chunks), REVIEW_PAGE)
    report.finish_page(page, interactive=report.a_person_is_reading(), open_it=not args.no_open)

    if problems:
        print("\nProblems:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("\nThe set is sound.")


if __name__ == "__main__":
    main()
