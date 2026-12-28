"""The pages the commands write, and the answer command from the terminal."""

from egyptian_law_rag import answer, report, search
from egyptian_law_rag.answering import Answerer, Response, Usage
from egyptian_law_rag.config import Settings
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever, SearchResult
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
    assert "[2] " in user

    out = capsys.readouterr().out
    assert "Found in the articles: yes" in out
    assert "Tokens: 1,000 in, 50 out" in out
    assert "Articles given: 2. Articles cited: 1" in out
    assert "#1  Labour Law No. 14 of 2025, Article 47" in out
    assert opened == []
