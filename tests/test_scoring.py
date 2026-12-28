"""The scores: every number must mean what its name says."""

from egyptian_law_rag import scoring
from egyptian_law_rag.runs import Record
from egyptian_law_rag.scoring import (
    ROWS,
    in_the_right_script,
    says_outdated,
    score,
    table,
)

RIGHT = "labour-14-2025/annexed/2"
SECOND = "labour-14-2025/annexed/3"
OLD = "labour-12-2003/annexed/1"
STATUS = {RIGHT: "in_force", SECOND: "in_force", OLD: "repealed"}


def a_run(**fields) -> Record:
    """An answered question that got everything right."""
    values = dict(
        id="a:en",
        base="a",
        language="en",
        category="fact",
        question="What?",
        gold=[RIGHT],
        retrieved=[OLD, RIGHT],
        scores=[0.7, 0.6],
        found=True,
        answer="Yes (Article 2).",
        cited=[RIGHT],
        model="m",
        prompt_tokens=100,
        completion_tokens=20,
        seconds=1.0,
        pending=False,
    )
    values.update(fields)
    return Record(**values)


# ----------------------------------------------------------------- one question


def test_a_question_that_got_everything_right_passes_every_check():
    scores = score(a_run(), STATUS)

    assert (scores.answerable, scores.searched, scores.answered) == (True, True, True)
    assert scores.recall == 1.0 and scores.first_rank == 2 and scores.all_found
    assert scores.found_ok and scores.cited_recall == 1.0 and scores.all_cited
    assert scores.right_script and scores.every_check
    assert not scores.old_law_cited
    # Nothing was forbidden for this question, so that check does not apply.
    assert scores.forbidden_cited is None


def test_the_search_is_scored_on_its_own():
    # A run that only searched: what it found is known, the answer is not.
    scores = score(a_run(found=None, answer="", cited=[]), STATUS)

    assert scores.searched and not scores.answered
    assert scores.recall == 1.0 and scores.first_rank == 2 and scores.all_found
    assert scores.found_ok is None and scores.every_check is None


def test_a_question_spread_over_several_articles_is_scored_by_share():
    scores = score(
        a_run(category="multi", gold=[RIGHT, SECOND], retrieved=[OLD, SECOND], cited=[SECOND]),
        STATUS,
    )

    assert scores.recall == 0.5 and scores.first_rank == 2 and not scores.all_found
    assert scores.cited_recall == 0.5 and not scores.all_cited and not scores.every_check


def test_saying_not_found_where_the_law_has_the_answer_fails_the_question():
    scores = score(a_run(found=False, answer="Not in the articles.", cited=[]), STATUS)

    assert not scores.found_ok and scores.cited_recall == 0.0 and not scores.every_check


def test_a_question_the_law_does_not_answer():
    refused = score(a_run(gold=[], category="unanswerable", found=False, cited=[]), STATUS)
    assert not refused.answerable and refused.found_ok and refused.every_check
    assert refused.recall is None and refused.cited_recall is None

    guessed = score(a_run(gold=[], category="unanswerable", found=True, cited=[OLD]), STATUS)
    assert not guessed.found_ok and not guessed.every_check and guessed.old_law_cited


def test_citing_an_old_law_or_a_forbidden_law_is_seen():
    wrong_basis = score(a_run(cited=[OLD]), STATUS)
    assert wrong_basis.old_law_cited and wrong_basis.forbidden_cited is None
    assert not wrong_basis.all_cited

    forbidden = score(
        a_run(forbidden_laws=["labour-12-2003"], cited=[RIGHT, OLD]),
        STATUS,
    )
    assert forbidden.forbidden_cited and forbidden.all_cited and not forbidden.every_check


def test_an_answer_in_the_wrong_letters_fails_a_check():
    scores = score(a_run(answer="نعم (المادة 2)."), STATUS)

    assert not scores.right_script and not scores.every_check
    # Arabic letters for Arabic, whichever kind; a short citation in the other letters
    # does not change the result.
    assert in_the_right_script("نعم، كما تنص المادة (Article 2).", "ar-eg")
    assert not in_the_right_script("نعم (المادة 2).", "en")


def test_a_question_without_a_result_adds_nothing_to_the_tables():
    for record in (a_run(pending=True), a_run(pending=False, error="APIError: quota")):
        scores = score(record, STATUS)

        assert not scores.searched and not scores.answered
        assert set(scoring.measures(record, scores).values()) == {None}


# --------------------------------------------------------------------- the sums


def test_every_number_feeds_its_own_row():
    values = scoring.measures(a_run(), score(a_run(), STATUS))

    assert list(values) == [name for name, _ in ROWS]
    assert values["right article in the search (recall@k)"] == 1.0
    assert values["first right article high in the list (MRR)"] == 0.5
    assert values["said the law has no answer, when it has none"] is None
    assert values["law it must not cite, cited (lower is better)"] is None
    assert values["tokens per answer, in and out"] == 120
    assert values["seconds per answer"] == 1.0


def test_the_table_groups_the_questions_and_ends_with_all():
    records = [
        a_run(),
        a_run(id="a:ar", language="ar", answer="نعم (المادة 2)."),
        a_run(id="b:en", base="b", category="number", found=False, cited=[], answer="No."),
        a_run(id="c:en", base="c", pending=True),
    ]

    by_language = table(records, STATUS, "language")

    assert by_language.columns == ["en", "ar", "all"]
    assert by_language.rows[0] == ("questions answered", [2, 1, 3])
    rows = dict(by_language.rows)
    assert rows["every check passed"] == [0.5, 1.0, 2 / 3]
    assert rows["right article in the search (recall@k)"] == [1.0, 1.0, 1.0]
    assert rows["said the law has no answer, when it has none"] == [None, None, None]
    # The other grouping works the same way.
    assert table(records, STATUS, "category").columns == ["fact", "number", "all"]


def test_numbers_are_shown_as_what_they_are():
    assert scoring.show(0.928, "share") == "93%"
    assert scoring.show(0.4567, "rank") == "0.46"
    assert scoring.show(2465.0, "count") == "2,465"
    assert scoring.show(3.14, "seconds") == "3.1"
    assert scoring.show(None, "share") == "-"


def test_the_terminal_table_keeps_a_long_name_inside_its_column():
    unanswerable = a_run(
        id="b:en", base="b", category="unanswerable", gold=[], found=False, cited=[]
    )
    text = scoring.lines(table([unanswerable], STATUS, "category"))

    assert text[0].split() == ["unanswerable", "all"]
    assert text[1].split()[-2:] == ["1", "1"]


def test_citing_an_amended_law_is_not_citing_an_old_law():
    amended = "constitution-2014/main/52"

    scores = score(a_run(cited=[RIGHT, amended]), {**STATUS, amended: "amended"})

    assert not scores.old_law_cited


def test_calling_a_current_text_outdated_fails_the_question():
    # Reading the answers of a run showed this: with an amended article among those given,
    # the answer called the text outdated although it relied on a current article only.
    records = [
        a_run(answer="Yes (Article 2). This is the version before the amendments."),
        a_run(
            id="a:ar",
            language="ar",
            answer="نعم (المادة 2). وهذا هو النص الوارد في النسخة السابقة للتعديلات.",
        ),
    ]
    for record in records:
        scores = score(record, STATUS)

        assert scores.outdated_claim and not scores.every_check


def test_saying_so_of_an_amended_article_the_answer_relies_on_is_right():
    amended = "constitution-2014/main/52"
    record = a_run(
        gold=[amended],
        retrieved=[amended],
        cited=[amended],
        answer=(
            "No, it does not lapse by prescription (Article 52). "
            "This is the text before later amendments."
        ),
    )

    scores = score(record, {**STATUS, amended: "amended"})

    assert says_outdated(record.answer)
    assert not scores.outdated_claim and scores.every_check


def test_an_ordinary_answer_does_not_sound_outdated():
    assert not says_outdated("أقصى مدة ثلاثة أشهر (المادة 90). هذا شرح للنص وليس استشارة قانونية.")
    assert not says_outdated("Three months (Article 90). This is a legal explanation.")
