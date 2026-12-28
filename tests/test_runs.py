"""A run on disk: nothing that was paid for may be lost or misread."""

import pytest

from egyptian_law_rag.runs import Record, load_run, save_run


def a_record(**fields) -> Record:
    values = dict(
        id="a:en",
        base="a",
        language="en",
        category="fact",
        question="What?",
        gold=["labour/1"],
        retrieved=["labour/1"],
        scores=[0.8],
        found=True,
        answer="Yes.",
        cited=["labour/1"],
        model="m",
        prompt_tokens=10,
        completion_tokens=2,
        seconds=0.5,
        pending=False,
    )
    values.update(fields)
    return Record(**values)


def test_a_run_round_trips_through_its_file(tmp_path):
    path = tmp_path / "runs" / "a-run.jsonl"
    refused = a_record(
        id="b:ar",
        language="ar",
        category="unanswerable",
        gold=[],
        found=False,
        cited=[],
        answer="لا يوجد.",
    )
    records = [a_record(), refused]

    assert save_run(path, records) == path
    assert load_run(path) == records
    # One line per question, from the moment the run starts.
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_saving_again_replaces_the_run_and_leaves_no_half_file_behind(tmp_path):
    path = tmp_path / "run.jsonl"
    save_run(path, [a_record(pending=True)])

    save_run(path, [a_record()])

    assert load_run(path) == [a_record()]
    assert [item.name for item in tmp_path.iterdir()] == ["run.jsonl"]


def test_a_record_says_whether_it_was_searched_and_answered():
    assert not a_record(pending=True).searched
    assert not a_record(pending=False, error="APIError: quota").searched
    searched_only = a_record(found=None)
    assert searched_only.searched and not searched_only.answered
    assert a_record().answered


def test_a_line_that_is_not_a_record_is_named_by_its_number(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(f"{a_record().model_dump_json()}\n{{not json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"run.jsonl, line 2, is not a record of a run"):
        load_run(path)
