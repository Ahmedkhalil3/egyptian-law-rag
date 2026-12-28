"""Search the articles for a question, without answering it yet.

    uv run python -m egyptian_law_rag.search "إجازة سنوية" --k 5
    uv run python -m egyptian_law_rag.search "annual leave" --section work

This is the first half of a RAG system on its own: it shows what the answering
step will be given, which is the place to look when an answer goes wrong.

Terminals show Arabic badly, so the results are also written to a web page,
which is opened in the browser when a person runs the command.
"""

from __future__ import annotations

import argparse

from egyptian_law_rag import report
from egyptian_law_rag.config import SEARCH_PAGE, MissingApiKeyError, get_settings
from egyptian_law_rag.retrieval import SearchResult, open_retriever

_SNIPPET = 300


def print_results(results: list[SearchResult]) -> None:
    if not results:
        print("No articles found.")
        return
    for result in results:
        # The English citation comes first: it stays readable in any terminal.
        print(f"\n#{result.rank}  similarity {result.score:.3f}")
        print(f"     {result.chunk.citation_en}")
        print(f"     {result.chunk.citation_ar}")
        if result.chunk.chapter:
            print(f"     {result.chunk.chapter}")
        print(f"     {result.chunk.text[:_SNIPPET]}")
        print(f"     {result.chunk.url}")


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments ``search`` and ``answer`` have in common."""
    parser.add_argument("question")
    parser.add_argument("--k", type=int, help="how many articles to give the search")
    parser.add_argument("--section", help="only this section of the law, e.g. work")
    parser.add_argument(
        "--no-open", action="store_true", help="write the results page but do not open it"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search the law articles.")
    add_search_arguments(parser)
    args = parser.parse_args(argv)

    try:
        retriever = open_retriever(get_settings())
    except MissingApiKeyError as error:
        # One readable line instead of a traceback.
        raise SystemExit(str(error)) from None
    if retriever.store.count == 0:
        raise SystemExit(
            "The index is empty. Build it first: uv run python -m egyptian_law_rag.index"
        )
    results = retriever.search(args.question, section=args.section, k=args.k)
    print_results(results)

    page = report.write_page(report.search_page(args.question, results), SEARCH_PAGE)
    report.finish_page(page, interactive=report.a_person_is_reading(), open_it=not args.no_open)


if __name__ == "__main__":
    main()
