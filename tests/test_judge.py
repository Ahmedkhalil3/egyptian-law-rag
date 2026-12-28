"""The judge: what it is given, what it writes down, and how far it is trusted."""

import pytest
from conftest import FailingChat, FakeChat, a_rate_limit

from egyptian_law_rag import judge, report
from egyptian_law_rag.answering import Answerer
from egyptian_law_rag.config import Settings
from egyptian_law_rag.judge import Verdict
from egyptian_law_rag.runs import Record, load_run, save_run
from egyptian_law_rag.testset import load_tests

RIGHT = "labour-14-2025/annexed/2"
RIGHT_BY_JUDGE = {"grade": "right", "because": "It states the length of the year and the month."}


def an_answered(number: int = 0, **fields) -> Record:
    """The record of a question of the set that was answered, citing the first article found."""
    record = Record(**{**load_tests()[number].model_dump(), "pending": False})
    record.found, record.answer, record.cited = True, "365 days (Article 2).", list(record.gold)
    for name, value in fields.items():
        setattr(record, name, value)
    return record


def a_judge(chat: FakeChat) -> Answerer:
    return Answerer(Settings(openai_api_key="k"), client=chat)


def test_the_judge_is_given_the_articles_a_correct_answer_relies_on(make_chunk):
    required, other = make_chunk(id=RIGHT, article=2), make_chunk(article=5)
    record = an_answered(cited=[RIGHT, other.id], expected="A year is 365 days.")
    chunks = {RIGHT: required, other.id: other}

    system, user = judge.build_judge_messages(record, chunks)

    rules = system["content"].lower()
    assert 'grade "right"' in rules
    assert "egyptian arabic" in rules
    assert "no article is given as required" in rules
    assert user["content"].startswith(
        f"Question: {record.question}\n\nArticles a correct answer must rely on:\n\n[A] "
    )
    # Each article comes with both citations, its law's status and its whole text.
    shown = (
        f"[A] {required.citation_en}\n{required.citation_ar}\nLaw status: in force\n{required.text}"
    )
    assert shown in user["content"]
    assert f"Other articles the answer relies on:\n\n[A] {other.citation_en}" in user["content"]
    assert "A correct answer says: A year is 365 days." in user["content"]
    assert user["content"].endswith("The answer to grade:\n365 days (Article 2).")


def test_a_question_the_law_does_not_answer_is_shown_as_such():
    number = next(i for i, test in enumerate(load_tests()) if test.category == "unanswerable")
    record = an_answered(number, found=False, cited=[], answer="The law does not cover this.")

    _, user = judge.build_judge_messages(record, {})

    assert "No article of the law answers this question." in user["content"]
    assert "A correct answer says: that the law does not cover this question" in user["content"]
    assert "Other articles" not in user["content"]


def test_each_answer_is_graded_and_the_grade_kept_with_it(fake_chat):
    fake_chat.by_schema[Verdict] = RIGHT_BY_JUDGE
    graded, already, refused = an_answered(0), an_answered(3), an_answered(4, found=None)
    already.grade, already.because = "partly", "Graded before."

    tried = list(judge.grade_records([graded, already, refused], a_judge(fake_chat), {}))

    # What has a grade is left alone; what has no answer is never graded.
    assert tried == [graded]
    assert (graded.grade, graded.because, graded.judge_model) == (
        "right",
        "It states the length of the year and the month.",
        "gpt-6-luna",
    )
    assert graded.judge_error == ""
    assert (already.grade, already.because) == ("partly", "Graded before.")
    assert refused.grade == ""


def test_grading_again_does_not_skip_what_has_a_grade(fake_chat):
    fake_chat.by_schema[Verdict] = RIGHT_BY_JUDGE
    records = [an_answered(0), an_answered(3)]

    tried = list(judge.grade_records(records, a_judge(fake_chat), {}, rejudge=True))

    assert tried == records


def test_an_answer_that_could_not_be_graded_says_so_and_is_tried_again():
    failing = a_judge(FailingChat(a_rate_limit()))
    record = an_answered()

    list(judge.grade_records([record], failing, {}))

    assert record.grade == "" and record.judge_error.startswith("APIError: Rate limit")
    chat = FakeChat(by_schema={Verdict: RIGHT_BY_JUDGE})
    list(judge.grade_records([record], a_judge(chat), {}))
    assert record.grade == "right" and record.judge_error == ""


def test_a_judge_can_be_another_model_than_the_one_that_answered():
    judge_model = judge.open_judge(Settings(openai_api_key="k", judge_model="a-stronger-model"))

    assert judge_model.model == "a-stronger-model"
    assert judge.open_judge(Settings(openai_api_key="k")).model == "gpt-6-luna"


# ------------------------------------------------------- labels made by hand


def test_labels_are_read_by_question_id(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(
        '{"id": "year-length:en", "grade": "right"}\n'
        '\n{"id": "year-length:ar", "grade": "partly"}\n',
        encoding="utf-8",
    )

    assert judge.load_labels(path) == {"year-length:en": "right", "year-length:ar": "partly"}


def test_a_line_that_is_not_a_label_is_named_by_its_number(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"grade": "right"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"labels.jsonl, line 1, is not a label such as"):
        judge.load_labels(path)


def test_the_judge_is_compared_with_the_hand_labels(capsys):
    agreeing = an_answered(0, grade="right", because="States both lengths.")
    disagreeing = an_answered(3, grade="wrong", because="Gives another percentage.")
    unlabelled = an_answered(6, grade="right")
    labels = {agreeing.id: "right", disagreeing.id: "right", "probation:en": "right"}

    judge.compare([agreeing, disagreeing, unlabelled], labels)

    out = capsys.readouterr().out
    assert "3 labels made by hand; 2 of them also have the judge's grade." in out
    assert "The judge agrees with 1 of 2: 50%." in out
    assert f"{disagreeing.id}: by hand right, by the judge wrong." in out
    assert "the judge's reason: Gives another percentage." in out


# ------------------------------------------------------------------- the command


def test_the_command_grades_what_is_not_graded_and_keeps_everything_else(
    monkeypatch, tmp_path, capsys
):
    graded, fresh = an_answered(0, grade="partly", because="Old grade."), an_answered(3)
    path = tmp_path / "runs" / "run.jsonl"
    save_run(path, [graded, fresh, an_answered(4, found=None)])
    chat = FakeChat(by_schema={Verdict: RIGHT_BY_JUDGE})
    monkeypatch.setattr(judge, "open_judge", lambda settings: a_judge(chat))
    monkeypatch.setattr(judge, "load_chunks", lambda: [])
    monkeypatch.setattr(report, "open_page", lambda page: None)

    judge.main(["--run", str(path), "--no-open"])

    assert [request[2] for request in chat.requests] == [Verdict]
    assert "Grading 1 answers of run.jsonl with gpt-6-luna." in capsys.readouterr().out
    after = {record.id: record for record in load_run(path)}
    assert after[fresh.id].grade == "right"
    assert (after[graded.id].grade, after[graded.id].because) == ("partly", "Old grade.")
    assert path.with_suffix(".html").exists()
    # Nothing is left to grade: a second call asks the model for nothing.
    judge.main(["--run", str(path), "--no-open"])
    assert len(chat.requests) == 1


def test_rejudging_grades_every_answer_again(monkeypatch, tmp_path, capsys):
    path = tmp_path / "runs" / "run.jsonl"
    save_run(path, [an_answered(0, grade="wrong", because="Before."), an_answered(3)])
    chat = FakeChat(by_schema={Verdict: RIGHT_BY_JUDGE})
    monkeypatch.setattr(judge, "open_judge", lambda settings: a_judge(chat))
    monkeypatch.setattr(judge, "load_chunks", lambda: [])
    monkeypatch.setattr(report, "open_page", lambda page: None)

    judge.main(["--run", str(path), "--rejudge", "--no-open"])

    assert "Grading 2 answers" in capsys.readouterr().out
    after = load_run(path)
    assert [(record.grade, record.because) for record in after] == [
        ("right", "It states the length of the year and the month."),
        ("right", "It states the length of the year and the month."),
    ]


def test_checking_compares_and_grades_nothing(monkeypatch, tmp_path, capsys):
    record = an_answered(0, grade="right", because="States both lengths.")
    path = tmp_path / "runs" / "run.jsonl"
    save_run(path, [record])
    labels = tmp_path / "labels.jsonl"
    labels.write_text(f'{{"id": "{record.id}", "grade": "wrong"}}\n', encoding="utf-8")

    def never(settings):
        raise AssertionError("the model must not be called")

    monkeypatch.setattr(judge, "open_judge", never)

    judge.main(["--run", str(path), "--check", "--labels", str(labels)])

    assert "The judge agrees with 0 of 1: 0%." in capsys.readouterr().out


def test_a_run_or_labels_that_are_not_there_are_named(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        judge.main(["--run", str(tmp_path / "nowhere.jsonl"), "--check"])
    assert exit_info.value.code == 2
    assert "there is no run at" in capsys.readouterr().err

    path = tmp_path / "run.jsonl"
    save_run(path, [an_answered()])
    with pytest.raises(SystemExit) as exit_info:
        judge.main(["--run", str(path), "--check", "--labels", str(tmp_path / "no-labels.jsonl")])
    assert "there are no labels at" in capsys.readouterr().err


def test_without_a_key_the_command_stops_with_one_readable_line(monkeypatch, tmp_path):
    path = tmp_path / "run.jsonl"
    save_run(path, [an_answered()])
    monkeypatch.setattr(judge, "get_settings", lambda: Settings(openai_api_key=""))
    monkeypatch.setattr(judge, "load_chunks", lambda: [])

    with pytest.raises(SystemExit) as exit_info:
        judge.main(["--run", str(path), "--no-open"])
    assert str(exit_info.value.code).startswith("No OpenAI key found")


# --------------------------------------------------------------- on the page


def test_the_page_shows_the_judges_grade_and_takes_hand_grades():
    right = an_answered(0, grade="right", because="States both lengths.")
    wrong = an_answered(3, grade="wrong", because="Gives another number.")
    failed = an_answered(6, judge_error="APIError: Rate limit")
    page = report.evaluation_page([right, wrong, failed, an_answered(9, found=None)], {}, {}, "run")

    assert '<span class="law-check good">judge: right</span>' in page
    assert "States both lengths." in page
    assert '<span class="law-check bad">judge: wrong</span>' in page
    assert "Not graded: APIError: Rate limit" in page
    # Every answered question can be graded by hand; one without an answer cannot.
    assert page.count('data-grade="right"') == 3
    assert f'data-id="{right.id}"' in page
    assert "Download labels.jsonl" in page
    # The script that takes the grades runs after the cards exist, or it finds no buttons.
    # On the first page it stood before them, and no grade could be given.
    assert page.rindex('<article class="law-card">') < page.index("<script>")


def test_a_run_without_answers_offers_no_hand_grades():
    page = report.evaluation_page([an_answered(0, found=None)], {}, {}, "run")

    assert "Download labels.jsonl" not in page
