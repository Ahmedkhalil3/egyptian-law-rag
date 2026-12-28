"""The pages the commands write, and the answer command from the terminal."""

from egyptian_law_rag import answer, report, scoring, search
from egyptian_law_rag.answering import Answerer, Response, Usage
from egyptian_law_rag.config import Settings
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever, SearchResult
from egyptian_law_rag.runs import Record
from egyptian_law_rag.vector_store import VectorStore

LEAVE = dict(
    id="labour-14-2025/annexed/47", article=47, text="لكل عامل حق في إجازة سنوية بأجر كامل"
)
HOURS = dict(id="labour-14-2025/annexed/80", article=80, text="ساعات العمل ثماني ساعات في اليوم")


def results_from(*chunks) -> list[SearchResult]:
    return [
        SearchResult(chunk, score=1.0 - index / 10, rank=index + 1)
        for index, chunk in enumerate(chunks)
    ]


def a_response(sources: list[SearchResult], **overrides) -> Response:
    fields = dict(
        answer="واحد وعشرون يومًا (المادة 47).",
        found=True,
        sources=sources,
        messages=[{"role": "system", "content": "Rules"}, {"role": "user", "content": "Question"}],
        usage=Usage(model="gpt-6-luna", prompt_tokens=1234, completion_tokens=56),
    )
    fields.update(overrides)
    return Response(**fields)


# --- the search page -------------------------------------------------------------------


def test_the_search_page_shows_arabic_right_to_left_with_every_result(make_chunk):
    chunks = [
        make_chunk(),
        make_chunk(law_id="labour-12-2003", law_number=12, law_year=2003, law_status="repealed"),
    ]

    page = report.search_page("إجازة سنوية", results_from(*chunks))

    assert '<html lang="ar" dir="rtl">' in page
    assert "نتائج البحث عن: «إجازة سنوية»" in page
    for chunk in chunks:
        assert chunk.citation_ar in page
        assert chunk.citation_en in page
        assert chunk.text in page
        assert f'href="{chunk.url}"' in page
    assert "2 نتيجة" in page
    # The status of the law is spelled out in Arabic next to each article.
    assert "ساري" in page and "ملغى" in page
    assert "#1" in page and "similarity 1.00" in page
    assert "#2" in page and "similarity 0.90" in page


def test_the_page_treats_the_law_text_as_text_never_as_html(make_chunk):
    chunk = make_chunk(text='المادة <script>alert("x")</script> &amp; غيره')
    page = report.search_page("سؤال", results_from(chunk))
    assert "<script>" not in page
    assert "&lt;script&gt;" in page


def test_an_empty_search_explains_how_to_build_the_index():
    page = report.search_page("سؤال", [])
    assert "لا توجد نتائج" in page
    assert "egyptian_law_rag.index" in page


def test_write_page_writes_what_it_is_given(tmp_path, make_chunk):
    text = report.search_page("سؤال", results_from(make_chunk()))
    page = tmp_path / "pages" / "search.html"

    assert report.write_page(text, page) == page
    assert page.read_text(encoding="utf-8") == text


def test_the_shared_styles_are_plain_css():
    # Doubled braces belong to templates only. In these styles the browser would
    # silently drop every rule that has them, as it once did for the status label.
    assert "{{" not in report.CARD_CSS and "}}" not in report.CARD_CSS
    for selector in (".law-card", ".law-score", ".law-badge", ".law-answer"):
        rule = report.CARD_CSS.split(selector + " {", maxsplit=1)[1].split("}", maxsplit=1)[0]
        assert ":" in rule, f"{selector} has no declarations"


def test_a_page_can_add_styles_of_its_own_after_the_shared_ones():
    text = report.page("سؤال", "<p>نص</p>", css=".own { color: red; }")

    assert text.index(report.CARD_CSS) < text.index(".own { color: red; }") < text.index("</style>")


def test_search_writes_a_page_and_opens_it_only_for_a_person(
    monkeypatch, tmp_path, capsys, make_chunk, overlap_embedder
):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk(**LEAVE)], overlap_embedder, store)
    retriever = Retriever(overlap_embedder, store, k=3)
    monkeypatch.setattr(search, "open_retriever", lambda settings: retriever)
    page = tmp_path / "last_search.html"
    monkeypatch.setattr(search, "SEARCH_PAGE", page)
    opened = []
    monkeypatch.setattr(report, "open_page", opened.append)

    # Inside a script nobody is waiting for a window.
    search.main(["إجازة سنوية"])
    assert opened == []
    assert "المادة 47" in page.read_text(encoding="utf-8")
    assert str(page) in capsys.readouterr().out

    # Typed in a terminal, the page opens, unless asked not to.
    monkeypatch.setattr(report, "a_person_is_reading", lambda: True)
    search.main(["إجازة سنوية"])
    search.main(["إجازة سنوية", "--no-open"])
    assert opened == [page]


def test_the_terminal_output_starts_with_what_stays_readable(capsys, make_chunk):
    search.print_results(results_from(make_chunk()))

    # A blank line comes before every result, to separate them.
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ""
    assert lines[1] == "#1  similarity 1.000"
    assert lines[2] == "     Labour Law No. 14 of 2025, Article 113"
    assert lines[3] == "     قانون العمل رقم 14 لسنة 2025، المادة 113"


# --- the answer page -------------------------------------------------------------------


def test_the_answer_page_shows_the_answer_then_only_the_articles_it_relied_on(make_chunk):
    found = results_from(make_chunk(**LEAVE), make_chunk(**HOURS))
    relied_on = [found[1]]

    page = report.answer_page("سؤال", a_response(relied_on))

    assert "السؤال: «سؤال»" in page
    assert "واحد وعشرون يومًا (المادة 47)." in page
    assert "Tokens: 1,234 in, 56 out. Model: gpt-6-luna" in page
    assert "المصادر التي اعتمد عليها الجواب" in page
    assert page.count('class="law-card"') == 1
    assert found[1].chunk.citation_ar in page
    assert found[0].chunk.citation_ar not in page


def test_the_answer_keeps_its_markdown_and_each_block_takes_its_own_direction():
    page = report.answer_html("أول سطر.\n\n1. بند\n2. بند آخر\n\n**عريض**\n\nSecond line.")

    assert page.startswith('<div class="law-answer">')
    # Every block at the top level gets the attribute; the items inside a list inherit it.
    assert '<p dir="auto">أول سطر.</p>' in page
    assert '<ol dir="auto">\n<li>بند</li>\n<li>بند آخر</li>\n</ol>' in page
    assert '<p dir="auto"><strong>عريض</strong></p>' in page
    assert '<p dir="auto">Second line.</p>' in page


def test_raw_html_in_an_answer_is_shown_as_text_never_run():
    page = report.answer_html('<script>alert("x")</script> و [وصلة](javascript:alert(1))')
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert 'href="javascript' not in page


def test_an_answer_that_was_not_found_is_marked_as_such():
    assert 'class="law-answer law-missing"' in report.answer_html("غير موجود.", missing=True)
    assert "law-missing" not in report.answer_html("موجود.")


def test_a_question_without_an_answer_is_shown_as_such():
    page = report.answer_page("سؤال", a_response([], found=False, answer="غير موجود."))
    assert '<div class="answer"><div class="law-answer law-missing">' in page
    assert page.count('class="law-card"') == 0


def test_the_page_shows_exactly_what_the_model_was_given():
    messages = [
        {"role": "system", "content": "Rules <b>"},
        {"role": "user", "content": "Question: سؤال\n\n[1] نص المادة"},
    ]
    page = report.answer_page("سؤال", a_response([], messages=messages))
    assert "ما أُرسل إلى النموذج بالضبط" in page
    assert "<pre>Rules &lt;b&gt;</pre>" in page
    assert "<pre>Question: سؤال\n\n[1] نص المادة</pre>" in page
    assert "<b>" not in page


def test_the_answer_command_answers_writes_a_page_and_prints_a_summary(
    monkeypatch, tmp_path, capsys, make_chunk, overlap_embedder, fake_chat
):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk(**LEAVE), make_chunk(**HOURS)], overlap_embedder, store)
    retriever = Retriever(overlap_embedder, store, k=2)
    monkeypatch.setattr(answer, "open_retriever", lambda settings: retriever)
    monkeypatch.setattr(
        answer, "open_answerer", lambda settings: Answerer(Settings(openai_api_key="k"), fake_chat)
    )
    page = tmp_path / "last_answer.html"
    monkeypatch.setattr(answer, "ANSWER_PAGE", page)
    opened = []
    monkeypatch.setattr(report, "open_page", opened.append)

    answer.main(["إجازة سنوية"])

    text = page.read_text(encoding="utf-8")
    assert "السؤال: «إجازة سنوية»" in text
    assert "واحد وعشرون يومًا" in text
    assert text.count('class="law-card"') == 1
    assert "Law status: in force" in text
    # The model was asked once, with the articles found for the question.
    assert len(fake_chat.requests) == 1
    user = fake_chat.requests[0][1][1]["content"]
    assert user.startswith("Question: إجازة سنوية")
    assert "[B] " in user

    out = capsys.readouterr().out
    assert "Found in the articles: yes" in out
    assert "Tokens: 1,000 in, 50 out" in out
    assert "Articles given: 2. Articles cited: 1" in out
    assert "#1  Labour Law No. 14 of 2025, Article 47" in out
    assert opened == []


# --- the page of a run -----------------------------------------------------------------


def a_record(**fields) -> Record:
    """The record of one answered question that got everything right."""
    values = dict(
        id="a:en",
        base="a",
        language="en",
        category="fact",
        question="What?",
        gold=[LEAVE["id"]],
        expected="Twenty-one days.",
        retrieved=[LEAVE["id"]],
        scores=[0.8],
        found=True,
        answer="Twenty-one days (Article 47).",
        cited=[LEAVE["id"]],
        model="m",
        prompt_tokens=10,
        completion_tokens=2,
        seconds=0.5,
        pending=False,
    )
    values.update(fields)
    return Record(**values)


def test_the_run_page_shows_each_answer_with_what_it_should_say_and_what_was_found(make_chunk):
    chunk = make_chunk(**LEAVE)

    page = report.evaluation_page([a_record()], {}, {chunk.id: chunk}, "2026-01-01-dev")

    # The name of the run stands in an English line: in the Arabic title its parts would reverse.
    assert "<title>تقييم مجموعة الاختبار</title>" in page
    assert "Run 2026-01-01-dev. 1 questions: 1 answered, 0 failed." in page
    assert '<p class="law-question" dir="ltr">What?</p>' in page
    assert "Twenty-one days (Article 47)." in page
    assert "A correct answer says: Twenty-one days." in page
    assert f"#1 {chunk.citation_en}  (0.80)" in page
    assert (
        '<span class="law-badge">right article</span><span class="law-badge">cited</span>' in page
    )
    assert "every right article cited" in page
    assert "By language" in page and "By kind" in page
    assert "Tokens: 10 in, 2 out. 0.5 s. Model: m" in page


def test_what_went_wrong_comes_first_on_the_page():
    good = a_record(id="good:en", base="good")
    bad = a_record(id="bad:en", base="bad", found=False, cited=[], answer="Not here.")

    page = report.evaluation_page([good, bad], {}, {}, "run")

    assert page.index("bad:en") < page.index("good:en")
    assert "said not found, where the law has the answer" in page


def test_an_article_that_is_not_at_hand_is_shown_by_its_id_and_its_marks():
    page = report.evaluation_page([a_record()], {}, {}, "run")

    assert f"#1 {LEAVE['id']}  (0.80)" in page
    assert (
        '<span class="law-badge">right article</span><span class="law-badge">cited</span>' in page
    )


def test_a_run_that_only_searched_and_one_that_stopped_say_so_on_the_page():
    searched = a_record(found=None, answer="", cited=[])
    failed = a_record(id="failed:en", base="failed", pending=False, error="APIError: quota")
    later = a_record(id="later:en", base="later", pending=True)

    page = report.evaluation_page([searched, failed, later], {}, {}, "run")

    assert "Run run. 3 questions: 0 answered, 1 searched only, 1 failed, 1 not run yet." in page
    assert "This run only searched: the model was not asked to answer." in page
    assert "FAILED: APIError: quota" in page
    assert "not run yet" in page


def test_a_question_the_law_does_not_answer_says_what_a_correct_answer_does():
    guessed = a_record(gold=[], category="unanswerable", found=True, cited=[])
    refused = a_record(
        id="b:ar",
        base="b",
        language="ar",
        gold=[],
        category="unanswerable",
        found=False,
        cited=[],
        answer="لا يوجد.",
    )

    page = report.evaluation_page([guessed, refused], {}, {}, "run")

    assert "A correct answer says that the law does not cover this, and cites nothing." in page
    assert "gave an answer, where the law has none" in page
    assert "said the law has no answer" in page


def test_the_page_shows_an_answer_as_text_and_an_error_as_it_is(make_chunk):
    chunk = make_chunk()
    page = report.evaluation_page(
        [a_record(answer='<script>alert("x")</script>')], {}, {chunk.id: chunk}, "run"
    )
    # The answer is text; the page's own script is the one that takes hand-made grades.
    assert '<script>alert("x")</script>' not in page
    assert "&lt;script&gt;" in page

    failed = a_record(id="f:en", base="f", pending=False, error='<quota> "reached"')
    page = report.evaluation_page([failed], {}, {}, "run")
    assert "FAILED: &lt;quota&gt; &quot;reached&quot;" in page


def test_an_article_shows_its_heading_and_keeps_its_text_closed_until_opened(make_chunk):
    chunk = make_chunk(text="<المادة> & غيره")

    block = report.article_details(chunk, "#1 Labour Law", '<span class="law-badge">cited</span>')

    assert block.startswith(
        '<details><summary class="law-latin">#1 Labour Law'
        '<span class="law-badge">cited</span></summary>'
    )
    assert chunk.citation_ar in block
    assert f'href="{chunk.url}"' in block
    assert "&lt;المادة&gt; &amp; غيره" in block
    assert "<المادة>" not in block


def test_an_article_that_is_not_at_hand_shows_only_its_heading():
    block = report.article_details(None, "#1 nowhere/1")

    assert block == '<details><summary class="law-latin">#1 nowhere/1</summary></details>'


def test_outcome_adds_up_to_every_question():
    records = [
        a_record(),
        a_record(id="b:en", base="b", found=None, answer="", cited=[]),
        a_record(id="c:en", base="c", pending=False, error="APIError: quota"),
        a_record(id="d:en", base="d", pending=True),
    ]

    assert scoring.outcome(records) == "1 answered, 1 searched only, 1 failed, 1 not run yet"
    assert scoring.outcome([a_record()]) == "1 answered, 0 failed"


def test_the_status_of_an_amended_law_is_spelled_out_too(make_chunk):
    chunk = make_chunk(law_status="amended")

    assert "معدَّل" in report.search_page("سؤال", results_from(chunk))
