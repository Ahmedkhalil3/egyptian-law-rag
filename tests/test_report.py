from egyptian_law_rag import report, search
from egyptian_law_rag.index import fill_store
from egyptian_law_rag.retrieval import Retriever, SearchResult
from egyptian_law_rag.vector_store import VectorStore


def results_from(*chunks):
    return [
        SearchResult(chunk, score=1.0 - index / 10, rank=index + 1)
        for index, chunk in enumerate(chunks)
    ]


def test_the_page_shows_arabic_right_to_left_with_every_result(make_chunk):
    chunks = [
        make_chunk(),
        make_chunk(law_id="labour-12-2003", law_number=12, law_year=2003, law_status="repealed"),
    ]

    page = report.render("إجازة سنوية", results_from(*chunks))

    assert '<html lang="ar" dir="rtl">' in page
    assert "نتائج البحث عن: «إجازة سنوية»" in page
    for chunk in chunks:
        assert chunk.citation_ar in page
        assert chunk.citation_en in page
        assert chunk.text in page
        assert f'href="{chunk.url}"' in page
    assert "2 نتيجة" in page
    # The status of the law is spelled out in Arabic next to each article.
    assert page.count("ساري") >= 1 and "ملغى" in page
    assert "#1" in page and "similarity 1.00" in page
    assert "#2" in page and "similarity 0.90" in page


def test_the_page_treats_the_law_text_as_text_never_as_html(make_chunk):
    chunk = make_chunk(text='المادة <script>alert("x")</script> &amp; غيره')
    page = report.render("سؤال", results_from(chunk))
    assert "<script>" not in page
    assert "&lt;script&gt;" in page


def test_an_empty_search_explains_how_to_build_the_index():
    page = report.render("سؤال", [])
    assert "لا توجد نتائج" in page
    assert "egyptian_law_rag.index" in page


def test_write_page_writes_the_same_text_to_the_file(tmp_path, make_chunk):
    results = results_from(make_chunk())
    page = tmp_path / "page.html"
    written = report.write_page("سؤال", results, page)
    assert written == page
    assert page.read_text(encoding="utf-8") == report.render("سؤال", results)


def test_search_writes_a_page_and_opens_it_only_for_a_person(
    monkeypatch, tmp_path, capsys, make_chunk, overlap_embedder
):
    store = VectorStore(tmp_path / "db", "test")
    fill_store([make_chunk()], overlap_embedder, store)
    retriever = Retriever(overlap_embedder, store, k=3)
    monkeypatch.setattr(search, "open_retriever", lambda settings: retriever)
    page = tmp_path / "last_search.html"
    monkeypatch.setattr(report, "SEARCH_PAGE", page)
    opened = []
    monkeypatch.setattr(report, "open_page", opened.append)

    # Inside a script nobody is waiting for a window.
    search.main(["إجازة سنوية"])
    assert opened == []
    assert "المادة 113" in page.read_text(encoding="utf-8")

    # Typed in a terminal, the page opens, unless asked not to.
    monkeypatch.setattr(search, "a_person_is_reading", lambda: True)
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
