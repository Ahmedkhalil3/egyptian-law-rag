"""The test set itself: it must be complete, consistent, and fixed."""

import html
import json
from types import SimpleNamespace

import pytest

from egyptian_law_rag import report, testset
from egyptian_law_rag.chunks import Chunk, load_chunks
from egyptian_law_rag.testset import (
    CATEGORIES,
    LANGUAGES,
    Question,
    base_questions,
    check,
    load_split,
    load_tests,
    review_page,
    split_tests,
)

# Five articles of three laws in two sections, standing in for the dataset.
WORK_1 = SimpleNamespace(id="labour/main/1", law_id="labour", section="work")
WORK_2 = SimpleNamespace(id="labour/main/2", law_id="labour", section="work")
OLD_1 = SimpleNamespace(id="old/main/1", law_id="old", section="work")
LAW_3 = SimpleNamespace(id="labour/issuance/3", law_id="labour", section="work")
CONSTITUTION_1 = SimpleNamespace(
    id="constitution/main/1", law_id="constitution", section="constitution"
)
ARTICLES = [WORK_1, WORK_2, OLD_1, LAW_3, CONSTITUTION_1]


def a_case(**fields) -> Question:
    values = dict(
        id="a:en",
        base="a",
        language="en",
        category="fact",
        question="What?",
        gold=[WORK_1.id],
        expected="Something.",
    )
    values.update(fields)
    return Question(**values)


def a_base(letter: str = "a", category: str = "fact", gold=(WORK_1.id,)) -> list[Question]:
    """One question in its three languages."""
    return [
        a_case(
            id=f"{letter}:{language}",
            base=letter,
            language=language,
            category=category,
            question=f"Question {letter} {language}?",
            gold=list(gold),
        )
        for language in LANGUAGES
    ]


# ------------------------------------------------------------------ the real set


def test_the_real_set_is_sound():
    assert check(load_tests(), split=load_split()) == []


def test_the_real_set_has_the_size_it_was_made_to_be():
    tests = load_tests()
    bases = base_questions(tests)

    assert len(bases) == 53
    assert len(tests) == 53 * len(LANGUAGES)
    # Every base question really is asked in all three languages.
    for base in bases:
        assert sorted(test.language for test in tests if test.base == base) == sorted(LANGUAGES)


def test_the_exam_is_about_a_third_and_the_languages_stay_together():
    dev, exam = split_tests(load_tests())

    assert len(dev) == 108
    assert len(exam) == 51
    for side in (dev, exam):
        for base in base_questions(side):
            assert sorted(test.language for test in side if test.base == base) == sorted(LANGUAGES)


def test_both_sides_have_every_kind_of_question():
    dev, exam = split_tests(load_tests())

    assert {test.category for test in dev} == set(CATEGORIES)
    assert {test.category for test in exam} == set(CATEGORIES)


def test_the_questions_that_cannot_be_answered_cite_nothing():
    tests = [test for test in load_tests() if test.category == "unanswerable"]

    assert len(tests) == 30
    assert all(test.gold == [] and test.expected == "" for test in tests)


def test_every_cited_article_is_in_the_dataset():
    known = {chunk.id for chunk in load_chunks()}
    cited = {article for test in load_tests() for article in test.gold}

    assert cited <= known


def test_the_command_writes_the_page_and_opens_it_only_for_a_person(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(testset, "REVIEW_PAGE", tmp_path / "last_tests.html")
    opened = []
    monkeypatch.setattr(report, "open_page", opened.append)

    # Inside a script nobody is waiting for a window.
    testset.main([])
    assert opened == []
    out = capsys.readouterr().out
    assert "159 questions" in out
    assert "The set is sound." in out
    page = tmp_path / "last_tests.html"
    assert "53 base questions" in page.read_text(encoding="utf-8")
    assert str(page) in out

    # Typed in a terminal, the page opens, unless asked not to.
    monkeypatch.setattr(report, "a_person_is_reading", lambda: True)
    testset.main([])
    testset.main(["--no-open"])
    assert opened == [page]


# -------------------------------------------------------------- the review page


def an_article(**fields) -> Chunk:
    """A real article, with the fields the page shows."""
    values = dict(
        id="labour/main/1",
        law_id="labour",
        law_title_ar="قانون العمل",
        law_title_en="Labour Law",
        law_number=14,
        law_year=2025,
        section="work",
        law_status="in_force",
        part="main",
        article=1,
        text="نص المادة",
        url="https://example.org/1",
    )
    values.update(fields)
    return Chunk(**values)


def test_the_page_shows_each_wording_in_its_direction_and_what_a_correct_answer_cites():
    tests = a_base("a")
    tests[0].forbidden_laws = ["old"]  # all three wordings share it
    tests += a_base("b", "unanswerable", gold=())
    chunks = [
        an_article(id=WORK_1.id, text="<المادة>", url="https://example.org/1"),
        an_article(id=OLD_1.id, law_id="old", law_title_en="Old Law", law_number=3, law_year=1999),
    ]

    page = review_page(tests, {"a": "dev", "b": "exam"}, chunks)

    assert "2 base questions" in page
    assert "#1 &middot; fact &middot; dev &middot; a" in page
    # Every wording is labelled, reads in its own direction, and English comes first.
    labelled = [
        f'<p class="law-question" dir="{direction}">'
        f'<span class="law-badge law-label">{label}</span>Question a {language}?</p>'
        for language, direction, label in (
            ("en", "ltr", "English"),
            ("ar", "rtl", "فصحى"),
            ("ar-eg", "rtl", "مصري"),
        )
    ]
    positions = [page.index(question) for question in labelled]
    assert positions == sorted(positions)
    # What a correct answer has to say, and the articles it has to cite.
    assert "A correct answer says: Something." in page
    assert "Articles a correct answer must cite:" in page
    assert "Labour Law No. 14 of 2025, Article 1" in page
    assert "قانون العمل رقم 14 لسنة 2025، المادة 1" in page
    assert 'href="https://example.org/1"' in page
    assert "It must not cite Old Law No. 3 of 1999 as the law in force." in page
    # The article is shown as it is written, never as HTML of its own.
    assert "&lt;المادة&gt;" in page
    assert "<المادة>" not in page


def test_a_question_that_cannot_be_answered_cites_nothing_on_the_page():
    page = review_page(a_base("a", "unanswerable", gold=()), {"a": "exam"}, [])

    assert "A correct answer says that the law does not cover this, and cites nothing." in page
    assert "<details>" not in page


def test_without_the_dataset_the_page_names_an_article_by_its_id():
    page = review_page(a_base("a", gold=("nowhere/main/1",)), {}, [])

    assert "#1 &middot; fact &middot; no side &middot; a" in page
    assert '<summary class="law-latin">nowhere/main/1</summary>' in page


def test_the_real_page_shows_every_question_and_every_article_to_cite():
    tests = load_tests()
    chunks = load_chunks()
    cited = {article for test in tests for article in test.gold}
    known = {chunk.id: chunk for chunk in chunks}

    page = review_page(tests, load_split(), chunks)

    assert page.count('<article class="law-card">') == 53
    # Every article is cited once per base question, not once per language.
    citations = sum(len(test.gold) for test in tests if test.language == "en")
    assert page.count("<details>") == citations
    for test in tests:
        assert html.escape(test.question) in page
    for article in cited:
        assert html.escape(known[article].text) in page


# ---------------------------------------------------------- what check() catches


def test_a_sound_small_set_passes():
    tests = a_base("a") + a_base("b", gold=(CONSTITUTION_1.id,))
    tests += a_base("c", "unanswerable", gold=())
    split = {"a": "dev", "b": "dev", "c": "test"}

    assert check(tests, ARTICLES, split) == []


def test_check_names_every_problem_in_a_broken_set():
    tests = [a_case(), a_case()]  # the same id and the same question twice
    tests += a_base("b")[:2]  # one language is missing
    tests += a_base("d", "multi", gold=(WORK_1.id,))  # several articles expected
    tests += a_base("e", "unanswerable")  # cites an article
    tests += a_base("f", gold=("nowhere/main/1",))  # not in the dataset
    tests += [a_case(id="g:en", base="g", category="number", expected="")]  # expects nothing
    tests += a_base("h", gold=(WORK_1.id, WORK_1.id))  # the same article twice
    tests += [a_case(id="i:en", base="i", forbidden_laws=["labour"])]  # forbids what it cites
    tests += [a_case(id="j:en", base="j", forbidden_laws=["not-a-law"])]
    tests += [a_case(id="k:ar", base="k")]  # the id does not match the language
    tests += a_base("l", gold=(CONSTITUTION_1.id,))
    sides = ["b", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
    split = {base: ("test" if index % 2 else "dev") for index, base in enumerate(sides)}
    split["not-a-question"] = "dev"

    joined = "\n".join(check(tests, ARTICLES, split))

    assert "'a:en' is used 2 times" in joined
    assert "the same question is asked twice" in joined
    assert "b: exists in ['ar', 'en'], not in all three languages" in joined
    assert "d:en: a question of kind multi cites 1 articles" in joined
    assert "e:en: a question of kind unanswerable cites 1 articles" in joined
    assert "f:en: there is no article nowhere/main/1 in the dataset" in joined
    assert "g:en: says what a correct answer has to say" in joined
    assert "h:en: cites the same article twice" in joined
    assert "i:en: forbids labour, which it also cites" in joined
    assert "j:en: forbids not-a-law, which is not a law in the dataset" in joined
    assert "k:ar: the id should be k:en" in joined
    assert "a: is in neither side of the split" in joined
    assert "dev side: not-a-question is not a question in the set" in joined


def test_a_section_no_question_touches_is_reported():
    tests = a_base("a") + a_base("b", "unanswerable", gold=())

    assert check(tests, ARTICLES, {"a": "dev", "b": "test"}) == [
        "no question cites an article of the section constitution"
    ]


def test_an_empty_exam_side_is_reported():
    assert "the exam side of the split is empty" in check(a_base("a"), ARTICLES, {"a": "dev"})


def test_without_a_dataset_the_articles_are_not_looked_up():
    # No articles given and no dataset on disk: only the set itself is checked.
    tests = a_base("a", gold=("nowhere/main/1",)) + a_base("b", "unanswerable", gold=())

    assert check(tests, [], {"a": "dev", "b": "test"}) == []


# ------------------------------------------------------------------- the files


def test_a_line_that_is_not_a_test_case_is_named_by_its_number(tmp_path):
    path = tmp_path / "tests.jsonl"
    path.write_text(f"{a_case().model_dump_json()}\n{{not json\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"tests.jsonl, line 2, is not a test case"):
        load_tests(path)


def test_blank_lines_are_ignored(tmp_path):
    path = tmp_path / "tests.jsonl"
    path.write_text(f"\n{a_case().model_dump_json()}\n\n", encoding="utf-8")

    assert load_tests(path) == [a_case()]


def test_a_base_question_in_both_sides_of_the_split_is_refused(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"dev": ["a"], "test": ["a"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="'a' is in both sides"):
        load_split(path)


def test_splitting_puts_each_question_on_its_side():
    dev, exam = split_tests(a_base("a") + a_base("b"), {"a": "dev", "b": "test"})

    assert [test.base for test in dev] == ["a", "a", "a"]
    assert [test.base for test in exam] == ["b", "b", "b"]
