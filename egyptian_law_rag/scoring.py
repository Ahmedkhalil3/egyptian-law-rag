"""Turn the records of a run into numbers: what the system got right, and where.

Everything here is a plain calculation on what was saved. Nothing calls a model,
so scoring a run again is free, and a change to the scoring can be tried on an
old run. The one thing it cannot decide is whether an answer says the right
thing in its own words: that needs a judge, which is a step of its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from egyptian_law_rag.runs import Record

# The laws that are no longer in force. An amended law still is: its text is only older.
NOT_IN_FORCE = ("repealed", "superseded")

_ARABIC_LETTER = re.compile(r"[\u0600-\u06ff]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")

# How an answer says that the text it used is older than the amendments of its law.
_OUTDATED = re.compile(
    r"before (?:the |later |its |any )?amendments?|pre-?amendment"
    r"|قبل التعديل|السابق\S* للتعديل|النسخة السابقة",
    re.IGNORECASE,
)

# The rows of the tables, in the order they are shown, and how each number is
# printed: "share" as a percentage, "rank" between 0 and 1, the others as they are.
ROWS: tuple[tuple[str, str], ...] = (
    ("every check passed", "share"),
    ("answer found when the law has it", "share"),
    ("said the law has no answer, when it has none", "share"),
    ("right article in the search (recall@k)", "share"),
    ("every right article in the search", "share"),
    ("first right article high in the list (MRR)", "rank"),
    ("right article cited", "share"),
    ("every right article cited", "share"),
    ("article of a law not in force, cited (lower is better)", "share"),
    ("law it must not cite, cited (lower is better)", "share"),
    ("answer in the letters of its language", "share"),
    ("calls a current text outdated (lower is better)", "share"),
    ("graded right by the judge", "share"),
    ("graded partly by the judge", "share"),
    ("graded wrong by the judge (lower is better)", "share"),
    ("tokens per answer, in and out", "count"),
    ("seconds per answer", "seconds"),
)
_KIND = dict(ROWS)


@dataclass(frozen=True)
class Scores:
    """How one question went. None wherever a number does not apply to it."""

    answerable: bool  # False for a question the law does not answer
    searched: bool
    answered: bool
    recall: float | None = None  # the share of the right articles that the search found
    first_rank: int | None = (
        None  # where the first right article is in the search; None when nowhere
    )
    all_found: bool | None = None  # the search found every right article
    found_ok: bool | None = None  # "found" was said exactly when the law has the answer
    cited_recall: float | None = None  # the share of the right articles that the answer cites
    all_cited: bool | None = None
    old_law_cited: bool | None = None  # an article of a law that is not in force is cited
    forbidden_cited: bool | None = None  # an article of a law the answer must not rely on is cited
    right_script: bool | None = None  # the answer is written in the letters of its language
    outdated_claim: bool | None = (
        None  # the answer calls its text outdated without relying on an amended article
    )
    every_check: bool | None = None  # nothing that can be checked went wrong


def says_outdated(answer: str) -> bool:
    """Whether an answer says that the text it used is the version before later amendments."""
    return bool(_OUTDATED.search(answer))


def score(record: Record, status: dict[str, str]) -> Scores:
    """Score one record. ``status`` says for every article whether its law is in force."""
    gold = set(record.gold)
    if not record.searched:
        return Scores(answerable=bool(gold), searched=False, answered=False)

    ranks = [rank for rank, article in enumerate(record.retrieved, start=1) if article in gold]
    first = ranks[0] if ranks else None
    recall = len(ranks) / len(gold) if gold else None
    all_found = gold <= set(record.retrieved) if gold else None
    if not record.answered:
        return Scores(
            answerable=bool(gold),
            searched=True,
            answered=False,
            recall=recall,
            first_rank=first if gold else None,
            all_found=all_found,
        )

    cited = set(record.cited)
    found_ok = (record.found is True) == bool(gold)
    all_cited = gold <= cited if gold else None
    forbidden = bool({article.split("/")[0] for article in cited} & set(record.forbidden_laws))
    right_script = in_the_right_script(record.answer, record.language)
    # Reading the answers of a run showed this: with an amended article among those given,
    # the answer called the text outdated although it relied on a current article only.
    relies_on_amended = any(status.get(article) == "amended" for article in cited)
    outdated_claim = says_outdated(record.answer) and not relies_on_amended
    if gold:
        every_check = (
            found_ok and all_cited and not forbidden and right_script and not outdated_claim
        )
    else:
        every_check = found_ok and not outdated_claim
    return Scores(
        answerable=bool(gold),
        searched=True,
        answered=True,
        recall=recall,
        first_rank=first if gold else None,
        all_found=all_found,
        found_ok=found_ok,
        cited_recall=len(gold & cited) / len(gold) if gold else None,
        all_cited=all_cited,
        old_law_cited=any(status.get(article, "in_force") in NOT_IN_FORCE for article in cited),
        forbidden_cited=forbidden if record.forbidden_laws else None,
        right_script=right_script,
        outdated_claim=outdated_claim,
        every_check=every_check,
    )


def in_the_right_script(answer: str, language: str) -> bool:
    """Whether an answer is written in the letters of its language: Arabic letters for a
    question in Arabic, Latin letters for one in English. It is decided by counting letters,
    so a short citation in the other script does not change the result. It cannot tell
    formal Arabic from Egyptian Arabic: that needs a reader."""
    arabic = len(_ARABIC_LETTER.findall(answer))
    latin = len(_LATIN_LETTER.findall(answer))
    return arabic >= latin if language != "en" else latin > arabic


def measures(record: Record, scores: Scores) -> dict[str, float | None]:
    """Every number this question adds to a table; None where a row is not about it."""
    values: dict[str, float | None] = dict.fromkeys(name for name, _ in ROWS)
    if not scores.searched:
        return values
    if scores.answerable:
        values["right article in the search (recall@k)"] = scores.recall
        values["every right article in the search"] = float(scores.all_found)
        values["first right article high in the list (MRR)"] = (
            1 / scores.first_rank if scores.first_rank else 0.0
        )
    if scores.answered:
        values["every check passed"] = float(scores.every_check)
        if scores.answerable:
            values["answer found when the law has it"] = float(scores.found_ok)
            values["right article cited"] = scores.cited_recall
            values["every right article cited"] = float(scores.all_cited)
        else:
            values["said the law has no answer, when it has none"] = float(scores.found_ok)
        values["article of a law not in force, cited (lower is better)"] = float(
            scores.old_law_cited
        )
        if record.forbidden_laws:
            values["law it must not cite, cited (lower is better)"] = float(scores.forbidden_cited)
        values["answer in the letters of its language"] = float(scores.right_script)
        values["calls a current text outdated (lower is better)"] = float(scores.outdated_claim)
        if record.grade:
            values["graded right by the judge"] = float(record.grade == "right")
            values["graded partly by the judge"] = float(record.grade == "partly")
            values["graded wrong by the judge (lower is better)"] = float(record.grade == "wrong")
        values["tokens per answer, in and out"] = record.prompt_tokens + record.completion_tokens
        values["seconds per answer"] = record.seconds
    return values


@dataclass(frozen=True)
class Table:
    """The scores of a run for groups of questions side by side, with "all" at the end."""

    columns: list[str]
    rows: list[tuple[str, list[float | None]]]


def table(records: list[Record], status: dict[str, str], group: str) -> Table:
    """One table of a run. ``group`` is the field the questions are grouped by:
    ``"language"``, ``"category"``, or ``"base"``."""
    scored = [(record, measures(record, score(record, status))) for record in records]
    names = list(dict.fromkeys(getattr(record, group) for record, _ in scored)) + ["all"]

    def in_column(record: Record, name: str) -> bool:
        return name == "all" or getattr(record, group) == name

    answered = [
        sum(record.answered and in_column(record, name) for record, _ in scored) for name in names
    ]
    rows: list[tuple[str, list[float | None]]] = [("questions answered", answered)]
    for row_name, _ in ROWS:
        rows.append(
            (
                row_name,
                [
                    _mean(values[row_name] for record, values in scored if in_column(record, name))
                    for name in names
                ],
            )
        )
    return Table(names, rows)


def outcome(records: list[Record]) -> str:
    """How the questions of a run ended, as one phrase that adds up to all of them:
    "4 answered, 1 searched only, 2 failed, 3 not run yet"."""
    parts = [f"{sum(record.answered for record in records)} answered"]
    searched_only = sum(record.searched and not record.answered for record in records)
    if searched_only:
        parts.append(f"{searched_only} searched only")
    parts.append(f"{sum(bool(record.error) for record in records)} failed")
    not_run = sum(record.pending for record in records)
    if not_run:
        parts.append(f"{not_run} not run yet")
    return ", ".join(parts)


def _mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def show(value: float | None, kind: str) -> str:
    """One number of a table, as it is printed."""
    if value is None:
        return "-"
    if kind == "share":
        return f"{value:.0%}"
    if kind == "rank":
        return f"{value:.2f}"
    if kind == "count":
        return f"{value:,.0f}"
    return f"{value:.1f}"


def cells(name: str, values: list[float | None]) -> list[str]:
    """One row of a table, every number as it is shown."""
    return [show(value, _KIND.get(name, "count")) for value in values]


def lines(of: Table) -> list[str]:
    """A table as lines for the terminal. Arabic is not among them: it shows badly there."""
    width = max(len(name) for name, _ in of.rows)
    column = max(9, max(len(name) for name in of.columns) + 1)
    text = [f"{'':<{width}}" + "".join(f"{name:>{column}}" for name in of.columns)]
    for name, values in of.rows:
        shown = "".join(f"{cell:>{column}}" for cell in cells(name, values))
        text.append(f"{name:<{width}}" + shown)
    return text
