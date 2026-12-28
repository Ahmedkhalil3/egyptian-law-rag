"""Build the article-level dataset.

For every law in ``laws.toml``: get its text (a Wikisource page or an official
PDF, downloaded once and cached under ``data/raw``), split it into articles,
and write them to a file of that law's own under ``data/processed/laws/``.
The dataset and the quality report are joined from those files, so that one
law can be built again without the others being lost.

Run from the project root:

    uv run python -m egyptian_law_rag.ingest
    uv run python -m egyptian_law_rag.ingest --refresh          # download the sources again
    uv run python -m egyptian_law_rag.ingest --law labour-14-2025
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from egyptian_law_rag.articles import Article, LawParse, split_articles
from egyptian_law_rag.registry import Law, load_registry
from egyptian_law_rag.sources import SourceText, load_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
# Each law's articles are kept in a file of their own.
LAWS_DIR = PROCESSED_DIR / "laws"
# Both of these are joined from the files of the laws.
OUT_FILE = PROCESSED_DIR / "articles.jsonl"
REPORT_FILE = PROCESSED_DIR / "ingest_report.json"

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


def law_file(law_id: str) -> Path:
    """The articles of one law, kept apart from the others."""
    return LAWS_DIR / f"{law_id}.jsonl"


def report_file(law_id: str) -> Path:
    """What building that law found."""
    return LAWS_DIR / f"{law_id}.report.json"


def write_lines(path: Path, lines: list[str]) -> None:
    """Write a whole file at once, so that a stop in the middle cannot leave it half done."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    os.replace(temporary, path)


def shown(path: Path) -> str:
    """A path as it is printed: from the project root where it is inside it."""
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def build_law(law: Law, refresh: bool = False) -> dict:
    """Get, split and check one law; write its articles and its report. Returns the report."""
    source = load_text(law, RAW_DIR, refresh=refresh)
    parsed = split_articles(source.text, stop_at=law.stop_at)
    problems = list(parsed.problems)
    check_article_count(law, parsed, problems)
    abridged = count_abridged(parsed)
    if abridged:
        problems.append(f"{abridged} articles contain an ellipsis; the text may be shortened")

    records = [build_record(law, article, source) for article in parsed.articles]
    report = {
        "id": law.id,
        "source": source.model_dump(),
        "articles": dict(Counter(article.part for article in parsed.articles)),
        "characters": sum(len(article.text) for article in parsed.articles),
        "abridged_articles": abridged,
        "stopped_at": parsed.stopped_at,
        "problems": problems,
        "registry_note": law.note,
    }
    write_lines(law_file(law.id), [json.dumps(record, ensure_ascii=False) for record in records])
    write_lines(report_file(law.id), [json.dumps(report, ensure_ascii=False, indent=1)])

    parts = ", ".join(f"{name}: {len(items)}" for name, items in _group_by_part(parsed).items())
    print(f"{law.id}: {parts} | {source.provider}: {source.reference}")
    if source.removed_lines:
        print(f"  - dropped {len(source.removed_lines)} running header/footer line(s)")
    if source.rejoined_letters:
        print(f"  - rejoined {source.rejoined_letters} letters split off from their word")
    for problem in problems:
        print(f"  ! {problem}")
    return report


def join(laws: list[Law]) -> tuple[int, dict]:
    """Write the dataset and the report from the files of ``laws``, in their order."""
    records: list[str] = []
    reports = []
    for law in laws:
        try:
            lines = law_file(law.id).read_text(encoding="utf-8")
            report = json.loads(report_file(law.id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise SystemExit(
                f"{law.id} has not been built. Run the ingest command once without --law."
            ) from None
        records.extend(line for line in lines.splitlines() if line)
        reports.append(report)
    whole = {"laws": reports}
    write_lines(OUT_FILE, records)
    write_lines(REPORT_FILE, [json.dumps(whole, ensure_ascii=False, indent=2)])
    return len(records), whole


def forget_laws_outside(laws: list[Law]) -> None:
    """Delete the files of laws that are no longer in the registry."""
    kept = {path for law in laws for path in (law_file(law.id), report_file(law.id))}
    if not LAWS_DIR.exists():
        return
    for path in LAWS_DIR.iterdir():
        if path not in kept:
            path.unlink()


def build(law_ids: list[str], refresh: bool = False) -> dict:
    """Load, split and write every law in the registry, or only ``law_ids``.

    The laws that are not built keep the files they already have, and the dataset
    is joined from all of them.
    """
    registry = load_registry()
    laws = registry.laws
    unknown = sorted(set(law_ids) - {law.id for law in laws})
    if unknown:
        raise SystemExit(f"not in laws.toml: {', '.join(unknown)}")

    todo = [law for law in laws if not law_ids or law.id in law_ids]
    others = [law for law in laws if law not in todo]
    if any(not law_file(law.id).exists() for law in others):
        # The other laws have no files of their own yet. Building only some would
        # leave them out of the dataset, so everything is built.
        if law_ids:
            print("Building every law: the others have no files of their own yet.")
        todo = laws
    else:
        forget_laws_outside(laws)

    for law in todo:
        build_law(law, refresh)
    written, report = join(laws)
    print(f"\nwrote {written} articles to {shown(OUT_FILE)}")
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
