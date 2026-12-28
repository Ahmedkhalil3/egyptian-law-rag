"""Grade the answers of a run: does each one say what a correct answer has to say?

    uv run python -m egyptian_law_rag.judge --run RUN.jsonl           # grade what is not graded yet
    uv run python -m egyptian_law_rag.judge --run RUN.jsonl --rejudge  # grade every answer again
    uv run python -m egyptian_law_rag.judge --run RUN.jsonl --check   # compare with hand labels

The automatic checks of the evaluate command see citations, refusals and the
language of an answer. Whether an answer says the right thing needs a reader.
The judge is a model used as that reader, with the articles a correct answer
must rely on in front of it. A model is lenient towards its own answers, so
its grades are compared with labels made by hand before they are trusted: the
page of a run lets labels be made, and --check compares them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from string import ascii_uppercase
from typing import Literal

from openai import APIError
from pydantic import BaseModel, Field

from egyptian_law_rag.answering import Answerer, RefusalError, law_status_text
from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.config import DATA_DIR, MissingApiKeyError, Settings, get_settings
from egyptian_law_rag.evaluate import finish
from egyptian_law_rag.runs import Record, load_run, save_run

LABELS_FILE = DATA_DIR / "evaluation" / "labels.jsonl"

# How much of an error is kept with an answer, and how much of it the terminal shows.
_ERROR_LENGTH = 300
_ERROR_SHOWN = 90

_JUDGE_SYSTEM = """You grade answers to questions about Egyptian law. With each answer you \
are given \
the question, the articles a correct answer must rely on, what a correct answer has to say, \
and the other articles the answer relies on.

Rules:
1. Grade "right" when the answer states what a correct answer has to say, and nothing in it \
contradicts the articles given. Extra detail that the articles support does not count \
against it.
2. Grade "partly" when the answer says only part of it, or adds a rule or a number that the \
articles given do not support.
3. Grade "wrong" when it says something else, gives another number or time limit, or says the \
law does not answer a question that the given articles answer.
4. When no article is given as required, the law does not answer the question: grade "right" \
only when the answer says so and invents no rule, and "wrong" otherwise.
5. The answer may be written in English, in formal Arabic or in Egyptian Arabic. Judge what \
it says, not how it says it, and ignore a closing note that the answer is not legal advice.
6. Give the grade and one short sentence in English saying why."""


class Verdict(BaseModel):
    """The shape the judge has to answer in."""

    grade: Literal["right", "partly", "wrong"] = Field(
        description='"right" when the answer says what a correct answer says, '
        '"partly" when it says part of it, "wrong" otherwise.'
    )
    because: str = Field(description="One short sentence, in English, saying why.")


def build_judge_messages(record: Record, chunks: dict[str, Chunk]) -> list[dict]:
    """What the judge is given: the rules, then the question with its articles and the answer."""
    required = [chunks[article] for article in record.gold if article in chunks]
    others = [
        chunks[article]
        for article in record.cited
        if article in chunks and article not in record.gold
    ]
    parts = [f"Question: {record.question}"]
    if required:
        parts += ["", "Articles a correct answer must rely on:", "", _shown(required)]
    else:
        parts += ["", "No article of the law answers this question."]
    if others:
        parts += ["", "Other articles the answer relies on:", "", _shown(others)]
    expected = record.expected or "that the law does not cover this question"
    parts += ["", f"A correct answer says: {expected}", "", "The answer to grade:", record.answer]
    return [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def _shown(articles: list[Chunk]) -> str:
    return "\n\n".join(
        f"[{ascii_uppercase[place]}] {chunk.citation_en}\n{chunk.citation_ar}\n"
        f"Law status: {law_status_text(chunk.law_status)}\n{chunk.text}"
        for place, chunk in enumerate(articles)
    )


def grade_records(
    records: list[Record], judge: Answerer, chunks: dict[str, Chunk], *, rejudge: bool = False
) -> Iterator[Record]:
    """Grade the answers of ``records`` one by one and give each record back once it was
    tried, with the grade written into it. An answer that is not graded yet is graded; one
    that already has a grade is left alone, unless ``rejudge``. A failed call is written down
    too, so that it can be tried again."""
    for record in records:
        if not record.answered or (record.grade and not rejudge):
            continue
        try:
            verdict, usage = judge.complete(build_judge_messages(record, chunks), Verdict)
        except (APIError, RefusalError) as error:
            record.grade, record.because = "", ""
            record.judge_error = f"{type(error).__name__}: {error}"[:_ERROR_LENGTH]
        else:
            record.grade, record.because, record.judge_error = verdict.grade, verdict.because, ""
            record.judge_model = usage.model
        yield record


def open_judge(settings: Settings | None = None) -> Answerer:
    """The judge the command uses: an answerer with the judging model, which is the chat
    model unless another one is set in the settings."""
    settings = settings or get_settings()
    judge = Answerer(settings)
    if settings.judge_model:
        judge.model = settings.judge_model
    return judge


def load_labels(path: Path = LABELS_FILE) -> dict[str, str]:
    """The grades made by hand, by question id."""
    labels: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            label = json.loads(line)
            labels[label["id"]] = label["grade"]
        except (ValueError, KeyError, TypeError):
            example = '{"id": "year-length:en", "grade": "right"}'
            raise ValueError(
                f"{path.name}, line {number}, is not a label such as {example}"
            ) from None
    return labels


def compare(records: list[Record], labels: dict[str, str]) -> None:
    """Print how far the grades of the judge are from the labels made by hand."""
    compared = [record for record in records if record.grade and record.id in labels]
    same = [record for record in compared if record.grade == labels[record.id]]
    print(
        f"{len(labels)} labels made by hand; {len(compared)} of them also have the judge's grade."
    )
    if compared:
        share = len(same) / len(compared)
        print(f"The judge agrees with {len(same)} of {len(compared)}: {share:.0%}.")
    for record in compared:
        if record.grade != labels[record.id]:
            print(f"  {record.id}: by hand {labels[record.id]}, by the judge {record.grade}.")
            print(f"      the judge's reason: {record.because}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grade the answers of a saved run.")
    parser.add_argument("--run", type=Path, required=True, help="the run whose answers are graded")
    parser.add_argument("--rejudge", action="store_true", help="grade every answer again")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the grades with labels made by hand, and grade nothing",
    )
    parser.add_argument(
        "--labels", type=Path, default=LABELS_FILE, help="where the labels made by hand are"
    )
    parser.add_argument("--no-open", action="store_true", help="write the page but do not open it")
    args = parser.parse_args(argv)
    if not args.run.exists():
        parser.error(f"there is no run at {args.run}")

    records = load_run(args.run)
    if args.check:
        if not args.labels.exists():
            parser.error(f"there are no labels at {args.labels}")
        compare(records, load_labels(args.labels))
        return

    chunks = {chunk.id: chunk for chunk in load_chunks()}
    try:
        judge = open_judge(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if args.rejudge:
        for record in records:
            record.grade = record.because = record.judge_error = ""
        save_run(args.run, records)
    todo = sum(record.answered and not record.grade for record in records)
    print(
        f"Grading {todo} answers of {args.run.name} with {judge.model}. "
        "Control + C stops; what is graded is kept in the file.\n"
    )
    for number, record in enumerate(grade_records(records, judge, chunks), start=1):
        save_run(args.run, records)
        said = record.because or record.judge_error
        grade = record.grade or "FAILED"
        print(f"{number:>4}/{todo}  {record.id:<34} {grade:<7} {said[:_ERROR_SHOWN]}", flush=True)

    finish(args.run, list(chunks.values()), open_it=not args.no_open)


if __name__ == "__main__":
    main()
