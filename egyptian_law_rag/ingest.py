"""Build the article-level dataset.

For every law in ``laws.toml``: get its text (a Wikisource page or an official
PDF, downloaded once and cached under ``data/raw``), split it into articles,
and write all articles to ``data/processed/articles.jsonl`` together with a
quality report.

Run from the project root:

    uv run python -m egyptian_law_rag.ingest
    uv run python -m egyptian_law_rag.ingest --refresh          # download the sources again
    uv run python -m egyptian_law_rag.ingest --law labour-14-2025
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from egyptian_law_rag.articles import Article, LawParse, split_articles
from egyptian_law_rag.registry import Law, load_registry
from egyptian_law_rag.sources import SourceText, load_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "articles.jsonl"
REPORT_FILE = ROOT / "data" / "processed" / "ingest_report.json"

_ELLIPSIS = ("...", "…")


def build_record(law: Law, article: Article, source: SourceText) -> dict:
    """Turn one parsed article into the flat record that is written to the dataset."""
    return {
        "id": f"{law.id}/{article.part}/{article.number}",
        "law_id": law.id,
        "law_title_ar": law.title_ar,
        "law_title_en": law.title_en,
        "law_number": law.number,
        "law_year": law.year,
        "section": law.section,
        "law_status": law.status,
        "part": article.part,
        "article": article.number,
        "article_label": article.label,
        "context": article.context,
        "text": article.text,
        "source": source.model_dump(include={"provider", "title", "url", "reference"}),
    }


def check_article_count(law: Law, parsed: LawParse, problems: list[str]) -> None:
    """Compare the highest article number that was parsed with the official count."""
    numbers = [a.number for a in parsed.articles if a.part in ("main", "annexed")]
    if law.article_count and numbers and max(numbers) != law.article_count:
        problems.append(
            f"parsed up to article {max(numbers)}, the official text has {law.article_count}"
        )


def count_abridged(parsed: LawParse) -> int:
    """Count articles that contain an ellipsis, which official law text never does.

    A volunteer transcription may shorten an article and mark the cut with "...".
    """
    return sum(1 for a in parsed.articles if any(mark in a.text for mark in _ELLIPSIS))


def build(law_ids: list[str], refresh: bool = False) -> dict:
    """Load, split and write every law in the registry (or only ``law_ids``)."""
    registry = load_registry()
    laws = [law for law in registry.laws if not law_ids or law.id in law_ids]
    unknown = sorted(set(law_ids) - {law.id for law in laws})
    if unknown:
        raise SystemExit(f"not in laws.toml: {', '.join(unknown)}")

    records: list[dict] = []
    report: dict = {"laws": []}
    for law in laws:
        source = load_text(law, RAW_DIR, refresh=refresh)
        parsed = split_articles(source.text, stop_at=law.stop_at)
        problems = list(parsed.problems)
        check_article_count(law, parsed, problems)
        abridged = count_abridged(parsed)
        if abridged:
            problems.append(f"{abridged} articles contain an ellipsis; the text may be shortened")

        records.extend(build_record(law, article, source) for article in parsed.articles)
        report["laws"].append(
            {
                "id": law.id,
                "source": source.model_dump(),
                "articles": dict(Counter(article.part for article in parsed.articles)),
                "characters": sum(len(article.text) for article in parsed.articles),
                "abridged_articles": abridged,
                "stopped_at": parsed.stopped_at,
                "problems": problems,
                "registry_note": law.note,
            }
        )

        parts = ", ".join(f"{name}: {len(items)}" for name, items in _group_by_part(parsed).items())
        print(f"{law.id}: {parts} | {source.provider}: {source.reference}")
        if source.removed_lines:
            print(f"  - dropped {len(source.removed_lines)} running header/footer line(s)")
        if source.rejoined_letters:
            print(f"  - rejoined {source.rejoined_letters} letters split off from their word")
        for problem in problems:
            print(f"  ! {problem}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    REPORT_FILE.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {len(records)} articles to {OUT_FILE.relative_to(ROOT)}")
    return report


def _group_by_part(parsed: LawParse) -> dict[str, list[Article]]:
    grouped: dict[str, list[Article]] = {}
    for article in parsed.articles:
        grouped.setdefault(article.part, []).append(article)
    return grouped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the article dataset from the law sources.")
    parser.add_argument("--law", action="append", default=[], help="only this law id (repeatable)")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="download the sources again instead of using the cache",
    )
    args = parser.parse_args(argv)
    build(args.law, args.refresh)


if __name__ == "__main__":
    main()
