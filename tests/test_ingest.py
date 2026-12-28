"""The ingest command: every law in files of its own, and the dataset joined from them."""

import json
from pathlib import Path

import pytest

from egyptian_law_rag import ingest
from egyptian_law_rag.registry import Law, Registry, Section
from egyptian_law_rag.sources import SourceText

TEXT = """'''قانون {title}'''
== نص القانون ==
=== المادة الأولى ===
يعمل بأحكام هذا القانون.
=== المادة الثانية ===
تسري أحكامه على العمال.
== المراجع ==
"""

FOUR_ARTICLES = ["law-1/main/1", "law-1/main/2", "law-2/main/1", "law-2/main/2"]


def a_law(number: int) -> Law:
    return Law(
        id=f"law-{number}",
        title_ar=f"قانون رقم {number}",
        title_en=f"Law {number}",
        number=number,
        year=2000 + number,
        section="work",
        status="in_force",
    )


def wire(tmp_path: Path, monkeypatch, *laws: Law) -> list[str]:
    """Point the command at an empty folder and at ``laws``, with no network. Returns the
    list that receives the id of every law whose text is loaded."""
    registry = Registry(
        sections=[Section(id="work", title_ar="العمل", title_en="Work")], laws=list(laws)
    )
    monkeypatch.setattr(ingest, "load_registry", lambda: registry)
    monkeypatch.setattr(ingest, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(ingest, "LAWS_DIR", tmp_path / "laws")
    monkeypatch.setattr(ingest, "OUT_FILE", tmp_path / "articles.jsonl")
    monkeypatch.setattr(ingest, "REPORT_FILE", tmp_path / "ingest_report.json")
    loaded: list[str] = []

    def load_text(law: Law, raw_dir: Path, refresh: bool = False) -> SourceText:
        loaded.append(law.id)
        return SourceText(
            provider="wikisource",
            title=law.title_ar,
            text=TEXT.format(title=law.title_ar),
            url="https://ar.wikisource.org/w/index.php?oldid=1",
            reference="revid 1",
        )

    monkeypatch.setattr(ingest, "load_text", load_text)
    return loaded


def ids_in(dataset: Path) -> list[str]:
    lines = dataset.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["id"] for line in lines if line]


def test_building_one_law_again_keeps_the_others_in_the_dataset(tmp_path, monkeypatch):
    loaded = wire(tmp_path, monkeypatch, a_law(1), a_law(2))
    dataset = tmp_path / "articles.jsonl"

    ingest.build([])
    assert ids_in(dataset) == FOUR_ARTICLES

    # Before, this rewrote the dataset with the one law and left the other out.
    loaded.clear()
    report = ingest.build(["law-2"])

    assert loaded == ["law-2"]
    assert ids_in(dataset) == FOUR_ARTICLES
    assert [entry["id"] for entry in report["laws"]] == ["law-1", "law-2"]
    kept = json.loads((tmp_path / "ingest_report.json").read_text(encoding="utf-8"))
    assert kept == report
    assert sorted(path.name for path in (tmp_path / "laws").iterdir()) == [
        "law-1.jsonl",
        "law-1.report.json",
        "law-2.jsonl",
        "law-2.report.json",
    ]


def test_building_one_law_before_the_others_have_files_builds_everything(tmp_path, monkeypatch):
    loaded = wire(tmp_path, monkeypatch, a_law(1), a_law(2))

    ingest.build(["law-2"])

    assert loaded == ["law-1", "law-2"]
    assert ids_in(tmp_path / "articles.jsonl") == FOUR_ARTICLES


def test_a_law_taken_out_of_the_registry_leaves_the_dataset(tmp_path, monkeypatch):
    wire(tmp_path, monkeypatch, a_law(1), a_law(2), a_law(3))
    ingest.build([])
    assert len(ids_in(tmp_path / "articles.jsonl")) == 6

    wire(tmp_path, monkeypatch, a_law(1), a_law(2))
    ingest.build([])

    assert ids_in(tmp_path / "articles.jsonl") == FOUR_ARTICLES
    assert not (tmp_path / "laws" / "law-3.jsonl").exists()
    assert not (tmp_path / "laws" / "law-3.report.json").exists()


def test_an_unknown_law_stops_with_its_name(tmp_path, monkeypatch):
    wire(tmp_path, monkeypatch, a_law(1))

    with pytest.raises(SystemExit) as exit_info:
        ingest.build(["law-9"])

    assert "law-9" in str(exit_info.value.code)
