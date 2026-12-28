"""Answer a question from the law articles, and say which articles the answer relies on.

    uv run python -m egyptian_law_rag.answer "كم يوم الإجازة السنوية؟"
    uv run python -m egyptian_law_rag.answer "notice period" --section work --k 5

This is the whole of a simple RAG system: search, then answer from what was
found. When an answer is wrong, the page shows exactly what the model was
given, which tells you whether the search or the answering is to blame.
"""

from __future__ import annotations

import argparse

from egyptian_law_rag import report
from egyptian_law_rag.answering import open_answerer
from egyptian_law_rag.config import ANSWER_PAGE, MissingApiKeyError, get_settings
from egyptian_law_rag.retrieval import open_retriever
from egyptian_law_rag.search import add_search_arguments


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Answer a question from the law articles.")
    add_search_arguments(parser)
    args = parser.parse_args(argv)

    try:
        retriever = open_retriever(get_settings())
        answerer = open_answerer(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if retriever.store.count == 0:
        raise SystemExit(
            "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
        )
    results = retriever.search(args.question, section=args.section, k=args.k)
    response = answerer.answer(args.question, results)

    # The English part of the output stays readable even where Arabic does not.
    print("Found in the articles:", "yes" if response.found else "no")
    print(f"Tokens: {response.prompt_tokens:,} in, {response.completion_tokens:,} out")
    print(f"Articles given: {len(results)}. Articles cited: {len(response.sources)}")
    for result in response.sources:
        print(f"  #{result.rank}  {result.chunk.citation_en}")
        print(f"       {result.chunk.url}")
    print()
    print(response.answer)

    page = report.write_page(report.answer_page(args.question, response), ANSWER_PAGE)
    report.finish_page(page, interactive=report.a_person_is_reading(), open_it=not args.no_open)


if __name__ == "__main__":
    main()
