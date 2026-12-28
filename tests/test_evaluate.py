"""The evaluate command: it must spend nothing twice, and lose nothing it paid for."""

from types import SimpleNamespace

import httpx2
import pytest
from conftest import FakeChat
from openai import APIError

from egyptian_law_rag import evaluate, report
from egyptian_law_rag.answering import Answerer
from egyptian_law_rag.chunks import Chunk
from egyptian_law_rag.config import Settings
from egyptian_law_rag.retrieval import SearchResult
from egyptian_law_rag.runs import Record, load_run, save_run
from egyptian_law_rag.testset import load_tests

# The article the first question of the set cites.
RIGHT = "labour-14-2025/annexed/2"

FOUND = {"found": True, "answer": "Yes (Article 2).", "cited": ["A"]}


class FakeRetriever:
    """Gives the same articles for every question, best first, and remembers the questions."""

    def __init__(self, *chunks: Chunk) -> None:
        self.chunks = chunks
        self.questions: list[str] = []
        self.store = SimpleNamespace(count=len(chunks))

    def search(self, query: str, section: str | None = None, k: int | None = None) -> list:
        self.questions.append(query)
        return [
            SearchResult(chunk, 1.0 - index / 10, index + 1)
            for index, chunk in enumerate(self.chunks[:k])
        ]


class FailingChat(FakeChat):
    """A chat side that cannot answer at all."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def _parse(self, model: str, messages: list[dict], response_format: type) -> SimpleNamespace:
        raise self.error


def an_answerer(chat: FakeChat) -> Answerer:
    return Answerer(Settings(openai_api_key="k"), client=chat)


def rate_limit() -> APIError:
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    return APIError("Rate limit reached for requests", request, body=None)


def the_question(number: int = 0) -> Record:
    """The record of a question of the set, before anything was run."""
    return Record(**load_tests()[number].model_dump())


def no_key() -> Settings:
    return Settings(openai_api_key="")


def wire(monkeypatch, tmp_path, retriever, chat, chunks) -> None:
    """Make the command use the fakes, a temporary folder and the given dataset."""
    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "load_chunks", lambda: chunks)
    monkeypatch.setattr(evaluate, "open_retriever", lambda settings: retriever)
    monkeypatch.setattr(
        evaluate, "open_answerer", lambda settings: an_answerer(chat) if chat else None
    )
    monkeypatch.setattr(report, "open_page", lambda page: None)


# ----------------------------------------------------------------- one question


def test_ask_writes_what_came_out_into_the_record(make_chunk):
    right, other = make_chunk(id=RIGHT, article=2), make_chunk(article=12)
    chat = FakeChat(answer=FOUND)
    record = the_question()

    evaluate.ask(FakeRetriever(other, right), an_answerer(chat), record)

    assert record.searched and record.answered and not record.pending
    assert record.error == ""
    assert record.retrieved == [other.id, right.id] and record.scores == [1.0, 0.9]
    assert record.found is True and record.answer == "Yes (Article 2)."
    # The answer cited label 1, which is the first article the search gave.
    assert record.cited == [other.id]
    assert (record.prompt_tokens, record.completion_tokens) == (1000, 50)
    assert record.seconds >= 0
    # The model was asked the question of the record, with what the search found.
    sent = chat.requests[0][1][1]["content"]
    assert sent.startswith(f"Question: {record.question}")
    assert right.text in sent and other.text in sent


def test_an_api_error_is_kept_with_its_question_and_does_not_stop_anything(make_chunk):
    record = the_question()

    evaluate.ask(FakeRetriever(make_chunk()), an_answerer(FailingChat(rate_limit())), record)

    assert not record.pending and not record.searched and not record.answered
    assert record.error.startswith("APIError: Rate limit reached for requests")
    assert record.found is None and record.answer == ""


def test_a_refusal_is_kept_the_same_way(make_chunk):
    record = the_question()
    chat = FakeChat(refusal="I cannot answer questions about law.")

    evaluate.ask(FakeRetriever(make_chunk()), an_answerer(chat), record)

    assert (
        not record.pending and record.error == "RefusalError: I cannot answer questions about law."
    )


def test_a_long_error_is_cut_short(make_chunk):
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    record = the_question()

    evaluate.ask(
        FakeRetriever(make_chunk()),
        an_answerer(FailingChat(APIError("x" * 1000, request, body=None))),
        record,
    )

    assert len(record.error) == 300


def test_without_an_answerer_only_the_search_runs(make_chunk):
    record = the_question()

    evaluate.ask(FakeRetriever(make_chunk(), make_chunk(article=12)), None, record, k=1)

    assert record.searched and not record.answered and record.error == ""
    assert len(record.retrieved) == 1
    assert record.found is None and record.answer == "" and record.cited == []


def test_a_question_tried_again_starts_from_nothing(make_chunk):
    """A failed answer may leave half a result behind; a second try must not mix with it."""
    record = the_question()
    evaluate.ask(FakeRetriever(make_chunk()), an_answerer(FailingChat(rate_limit())), record)
    assert record.retrieved

    evaluate.ask(FakeRetriever(), None, record, k=1)

    assert record.retrieved == [] and record.error == "" and record.searched


def test_the_progress_line_shows_ids_and_numbers_but_no_arabic(make_chunk):
    record = the_question(1)  # asked in Arabic
    status = {RIGHT: "in_force"}
    evaluate.ask(FakeRetriever(make_chunk(id=RIGHT, article=2)), None, record)
    line = evaluate.progress(record, status)
    assert line.startswith("right article at #1   search only   ")
    assert not any("\u0600" <= letter <= "\u06ff" for letter in line)

    record.found, record.answer, record.cited = False, "المقالات لا تقول.", []
    line = evaluate.progress(record, status)
    assert line.startswith("right article at #1   ! not found   ! cited 0 of 1 right articles")
    assert not any("\u0600" <= letter <= "\u06ff" for letter in line)

    record.error = "APIError: Rate limit reached"
    assert evaluate.progress(record, status) == "FAILED  APIError: Rate limit reached"


# ------------------------------------------------------------------- the command


def test_a_new_run_never_takes_the_name_of_an_earlier_run(monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path)
    first = evaluate.run_path("dev", search_only=False)
    first.with_suffix(".html").write_text("the page of an earlier run", encoding="utf-8")

    second = evaluate.run_path("dev", search_only=False)

    assert first.name.endswith("-dev.jsonl")
    assert second.name == f"{first.stem}-2.jsonl"
    assert evaluate.run_path("dev", search_only=True).stem.endswith("-dev-search")


def test_each_side_selects_its_own_questions():
    dev, exam, every = (evaluate.questions_for(side) for side in ("dev", "exam", "all"))

    assert (len(dev), len(exam), len(every)) == (108, 51, 159)
    assert not {test.id for test in dev} & {test.id for test in exam}


def test_a_run_keeps_every_question_from_the_start_and_after_each_one(
    monkeypatch, tmp_path, capsys, make_chunk
):
    right = make_chunk(id=RIGHT, article=2)
    retriever = FakeRetriever(right)
    wire(monkeypatch, tmp_path, retriever, FakeChat(answer=FOUND), [right])
    snapshots: list[list[Record]] = []
    real_save = evaluate.save_run

    def saving(path, records):
        snapshots.append([record.model_copy() for record in records])
        return real_save(path, records)

    monkeypatch.setattr(evaluate, "save_run", saving)

    evaluate.main(["--limit", "4", "--no-open"])

    # The file holds all four questions before the first call, and after every one.
    assert len(snapshots) == 5
    assert [len(snapshot) for snapshot in snapshots] == [4, 4, 4, 4, 4]
    assert [sum(not record.pending for record in snapshot) for snapshot in snapshots] == [
        0,
        1,
        2,
        3,
        4,
    ]
    (path,) = (tmp_path / "runs").glob("*.jsonl")
    final = load_run(path)
    assert [record.id for record in final] == [
        "year-length:en",
        "year-length:ar",
        "year-length:ar-eg",
        "annual-allowance:en",
    ]
    assert all(record.answered for record in final)
    # The page sits next to the run, and the terminal shows the tables.
    assert path.with_suffix(".html").exists()
    out = capsys.readouterr().out
    assert "4 of 4 questions to run" in out
    assert f"{path.name}: 4 questions: 4 answered, 0 failed." in out
    assert "By language:" in out and "By kind:" in out
    assert "every check passed" in out


def test_search_only_never_builds_an_answerer(monkeypatch, tmp_path, make_chunk):
    right = make_chunk(id=RIGHT, article=2)
    built = []

    def answerer(settings):
        built.append(settings)

    monkeypatch.setattr(evaluate, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(evaluate, "load_chunks", lambda: [right])
    monkeypatch.setattr(evaluate, "open_retriever", lambda settings: FakeRetriever(right))
    monkeypatch.setattr(evaluate, "open_answerer", answerer)
    monkeypatch.setattr(report, "open_page", lambda page: None)

    evaluate.main(["--limit", "3", "--search-only", "--no-open"])

    assert built == []
    (path,) = (tmp_path / "runs").glob("*-dev-search.jsonl")
    assert all(record.searched and not record.answered for record in load_run(path))


def test_resume_runs_only_what_failed_or_was_not_reached(monkeypatch, tmp_path, capsys, make_chunk):
    right = make_chunk(id=RIGHT, article=2)
    retriever = FakeRetriever(right)
    chat = FakeChat(answer=FOUND)
    wire(monkeypatch, tmp_path, retriever, chat, [right])
    # A run that stopped: the first question answered, the second failed, two never reached.
    stopped = [the_question(number) for number in range(4)]
    evaluate.ask(retriever, an_answerer(chat), stopped[0])
    evaluate.ask(retriever, an_answerer(FailingChat(rate_limit())), stopped[1])
    path = tmp_path / "runs" / "stopped.jsonl"
    save_run(path, stopped)

    evaluate.main(["--resume", str(path), "--no-open"])

    out = capsys.readouterr().out
    assert "3 of 4 questions to run" in out
    # Two searches before, three now: the question that was answered is left alone.
    assert len(retriever.questions) == 5
    assert len(chat.requests) == 4
    final = load_run(path)
    assert all(record.answered for record in final)
    assert not (tmp_path / "runs" / "stopped.jsonl").with_suffix(".tmp").exists()


def test_show_scores_a_saved_run_without_calling_the_model(
    monkeypatch, tmp_path, capsys, make_chunk
):
    chunks = [make_chunk(id=RIGHT, article=2)]
    monkeypatch.setattr(evaluate, "load_chunks", lambda: chunks)

    def never(settings):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(evaluate, "open_retriever", never)
    monkeypatch.setattr(evaluate, "open_answerer", never)
    record = the_question()
    evaluate.ask(FakeRetriever(*chunks), None, record)
    path = tmp_path / "run.jsonl"
    save_run(path, [record])

    evaluate.main(["--show", str(path)])

    out = capsys.readouterr().out
    assert "run.jsonl: 1 questions: 0 answered, 1 searched only, 0 failed." in out
    assert "By language:" in out
    assert path.with_suffix(".html").exists()


def test_what_failed_is_told_how_to_be_run_again(monkeypatch, tmp_path, capsys, make_chunk):
    right = make_chunk(id=RIGHT, article=2)
    wire(monkeypatch, tmp_path, FakeRetriever(right), FailingChat(rate_limit()), [right])

    evaluate.main(["--limit", "1", "--no-open"])

    out = capsys.readouterr().out
    assert "1 questions: 0 answered, 1 failed." in out
    assert "FAILED  APIError: Rate limit reached" in out
    (path,) = (tmp_path / "runs").glob("*.jsonl")
    assert f"--resume {path}" in out


def test_a_finished_run_is_left_alone_by_resume(monkeypatch, tmp_path, capsys, make_chunk):
    right = make_chunk(id=RIGHT, article=2)
    retriever = FakeRetriever(right)
    wire(monkeypatch, tmp_path, retriever, FakeChat(answer=FOUND), [right])
    record = the_question()
    evaluate.ask(retriever, an_answerer(FakeChat(answer=FOUND)), record)
    path = tmp_path / "runs" / "done.jsonl"
    save_run(path, [record])

    evaluate.main(["--resume", str(path), "--no-open"])

    assert retriever.questions == [record.question]
    assert "0 of 1 questions to run" in capsys.readouterr().out


def test_without_a_key_the_command_stops_with_one_readable_line(monkeypatch):
    monkeypatch.setattr(evaluate, "get_settings", no_key)

    with pytest.raises(SystemExit) as exit_info:
        evaluate.main([])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


def test_with_an_empty_index_the_command_says_how_to_fill_it(monkeypatch):
    monkeypatch.setattr(evaluate, "open_retriever", lambda settings: FakeRetriever())

    with pytest.raises(SystemExit) as exit_info:
        evaluate.main([])
    assert "The index is empty" in str(exit_info.value.code)


def test_a_limit_below_one_is_refused(capsys):
    with pytest.raises(SystemExit) as exit_info:
        evaluate.main(["--limit", "0"])
    assert exit_info.value.code == 2
    assert "--limit must be 1 or more" in capsys.readouterr().err


def test_a_run_that_is_not_there_is_named_instead_of_a_traceback(tmp_path, capsys):
    missing = tmp_path / "nowhere.jsonl"

    for option in ("--show", "--resume"):
        with pytest.raises(SystemExit) as exit_info:
            evaluate.main([option, str(missing)])
        assert exit_info.value.code == 2
    assert f"there is no run at {missing}" in capsys.readouterr().err
