"""Run the test set through the system and score it.

    uv run python -m egyptian_law_rag.evaluate                    # the tuning side, every question
    uv run python -m egyptian_law_rag.evaluate --limit 6          # a few first: time and tokens
    uv run python -m egyptian_law_rag.evaluate --search-only      # the search alone, no chat calls
    uv run python -m egyptian_law_rag.evaluate --resume RUN.jsonl # finish a stopped or failed run
    uv run python -m egyptian_law_rag.evaluate --show RUN.jsonl   # score a saved run, no model

A run costs model calls, so it is kept: every question of the run is a line in
a file under data/evaluation/runs/, written again after each question. Scoring
is a plain calculation on that file, so looking at a run again is free.

The exam side is measured at the milestones only, the baseline and the end.
While improving the system, measure the dev side: an improvement chosen by
looking at the exam is no longer measured by it.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from openai import APIError

from egyptian_law_rag import report, scoring
from egyptian_law_rag.answering import Answerer, RefusalError, open_answerer
from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.config import MissingApiKeyError, get_settings
from egyptian_law_rag.retrieval import Retriever, open_retriever
from egyptian_law_rag.runs import RUNS_DIR, Record, load_run, save_run
from egyptian_law_rag.testset import Question, load_tests, split_tests

# How much of an error is kept with a question, and how much of it the terminal shows.
_ERROR_LENGTH = 300
_ERROR_SHOWN = 90


def questions_for(side: str) -> list[Question]:
    """The questions of one side of the split, in the order of the set."""
    tests = load_tests()
    if side == "all":
        return tests
    dev, exam = split_tests(tests)
    return dev if side == "dev" else exam


def run_path(side: str, search_only: bool) -> Path:
    """A file for a new run that no earlier run has: the time, the side, and what was run."""
    stem = f"{datetime.now():%Y-%m-%d-%H%M}-{side}{'-search' if search_only else ''}"
    path, copy = RUNS_DIR / f"{stem}.jsonl", 2
    while path.exists() or path.with_suffix(".html").exists():
        path, copy = RUNS_DIR / f"{stem}-{copy}.jsonl", copy + 1
    return path


def ask(
    retriever: Retriever, answerer: Answerer | None, record: Record, *, k: int | None = None
) -> None:
    """Search, and answer, one question of a run. What came out goes into its record, and
    so does an error: one failed question does not stop the run.

    Without an answerer only the search runs.
    """
    started = time.perf_counter()
    record.pending = False
    record.retrieved, record.scores, record.cited = [], [], []
    record.found, record.answer, record.model = None, "", ""
    record.prompt_tokens = record.completion_tokens = 0
    try:
        results = retriever.search(record.question, k=k)
        record.retrieved = [result.chunk.id for result in results]
        record.scores = [round(result.score, 4) for result in results]
        if answerer is not None:
            response = answerer.answer(record.question, results)
            record.found = response.found
            record.answer = response.answer
            record.cited = [source.chunk.id for source in response.sources]
            record.model = response.model
            record.prompt_tokens = response.prompt_tokens
            record.completion_tokens = response.completion_tokens
        record.error = ""
    except (APIError, RefusalError) as error:
        record.error = f"{type(error).__name__}: {error}"[:_ERROR_LENGTH]
    record.seconds = round(time.perf_counter() - started, 2)


def progress(record: Record, status: dict[str, str]) -> str:
    """One line about a question for the terminal: ids and numbers only, no Arabic."""
    if record.error:
        return "FAILED  " + record.error[:_ERROR_SHOWN]
    scores = scoring.score(record, status)
    gold, cited = set(record.gold), set(record.cited)
    words = []
    if scores.answerable:
        ranks = [
            str(rank) for rank, article in enumerate(record.retrieved, start=1) if article in gold
        ]
        found = (
            "right article at #" + ",#".join(ranks)
            if ranks
            else "! right article not in the search"
        )
        words.append(found)
    if record.answered:
        if scores.answerable:
            words.append("found" if record.found else "! not found")
            if scores.all_cited:
                words.append("every right article cited")
            else:
                words.append(f"! cited {len(gold & cited)} of {len(gold)} right articles")
        else:
            words.append("refused" if not record.found else "! gave an answer")
        if scores.old_law_cited:
            words.append("! cited a law not in force")
        if scores.forbidden_cited:
            words.append("! cited a law it must not")
        if not scores.right_script:
            words.append("! wrong language")
        words.append(f"{record.prompt_tokens + record.completion_tokens:,} tokens")
    else:
        words.append("search only")
    words.append(f"{record.seconds:.1f} s")
    return "   ".join(words)


def finish(path: Path, chunks: list[Chunk], *, open_it: bool) -> None:
    """Score a saved run: the tables in the terminal, and a page that shows every answer."""
    records = load_run(path)
    status = {chunk.id: chunk.law_status for chunk in chunks}
    print(f"\n{path.name}: {len(records)} questions: {scoring.outcome(records)}.")
    for group, title in (("language", "By language"), ("category", "By kind")):
        print(f"\n{title}:\n" + "\n".join(scoring.lines(scoring.table(records, status, group))))

    by_id = {chunk.id: chunk for chunk in chunks}
    text = report.evaluation_page(records, status, by_id, path.stem)
    page = report.write_page(text, path.with_suffix(".html"))
    report.finish_page(page, interactive=report.a_person_is_reading(), open_it=open_it)
    if any(record.error or record.pending for record in records):
        print(
            f"\nTo run what failed or was not reached, when the cause is fixed (quota, network):"
            f"\n  uv run python -m egyptian_law_rag.evaluate --resume {path}"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the test set through the system and score it."
    )
    parser.add_argument(
        "--side", choices=("dev", "exam", "all"), default="dev", help="which questions of the set"
    )
    parser.add_argument("--limit", type=int, help="only the first N questions; try a few first")
    parser.add_argument("--k", type=int, help="how many articles the search gives the answer")
    parser.add_argument(
        "--search-only", action="store_true", help="only the search: no chat calls, so almost free"
    )
    parser.add_argument(
        "--resume", type=Path, help="finish this saved run: its failed and unasked questions"
    )
    parser.add_argument(
        "--show",
        type=Path,
        nargs="+",
        help="score these saved runs again, without calling the model",
    )
    parser.add_argument("--no-open", action="store_true", help="write the page but do not open it")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")

    for path in [*(args.show or []), *([args.resume] if args.resume else [])]:
        if not path.exists():
            parser.error(f"there is no run at {path}")

    chunks = load_chunks()
    if args.show:
        for path in args.show:
            finish(path, chunks, open_it=False)
        return

    try:
        retriever = open_retriever(get_settings())
        answerer = None if args.search_only else open_answerer(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if retriever.store.count == 0:
        raise SystemExit(
            "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
        )

    if args.resume:
        path, records = args.resume, load_run(args.resume)
    else:
        chosen = questions_for(args.side)[: args.limit]
        records = [Record(**test.model_dump()) for test in chosen]
        path = run_path(args.side, args.search_only)
    save_run(path, records)

    todo = sum(record.pending or bool(record.error) for record in records)
    print(f"Run file: {path}")
    print(
        f"{todo} of {len(records)} questions to run, "
        + ("the search only." if args.search_only else "one search and one answer each.")
    )
    print("Control + C stops the run; what is finished is kept in the file.\n")

    status = {chunk.id: chunk.law_status for chunk in chunks}
    for number, record in enumerate(records, start=1):
        if not (record.pending or record.error):
            continue
        ask(retriever, answerer, record, k=args.k)
        save_run(path, records)
        print(f"{number:>4}/{len(records)}  {record.id:<34} {progress(record, status)}", flush=True)

    finish(path, chunks, open_it=not args.no_open)


if __name__ == "__main__":
    main()
